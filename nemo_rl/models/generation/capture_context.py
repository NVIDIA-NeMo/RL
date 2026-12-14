# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Framework-owned serving-prefix decisions, independent of capture storage."""

import logging
from collections.abc import Awaitable, Callable, Hashable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from nemo_gym.token_id_capture.staging.records import CaptureAdmission

LOGGER = logging.getLogger(__name__)


class SystemMessageReordered(ValueError):
    """A captured chat template cannot preserve a late system instruction."""

    code = "system_message_reordered"


@dataclass(frozen=True)
class CaptureInputDecision:
    """Commit a continuation link or start a new context segment."""

    storage: "CaptureAdmission"
    serving: "CaptureAdmission | None"
    verify_retained_media: bool
    rewritten_history: bool


def rewrites_history(admission: "CaptureAdmission | None") -> bool:
    """Whether Gym rooted a later call whose history holds assistant output.

    A new text root cannot establish the captured lineage of these assistant
    turns. An explicitly identified first call is not a rewrite.
    """
    return (
        admission is not None
        and admission.mode == "text"
        and admission.root_reason not in (None, "first_call")
        and admission.request_replay is not None
        and any(item.role == "assistant" for item in admission.request_replay.items)
    )


def decide_capture_input(
    admission: "CaptureAdmission",
    *,
    messages: list[dict[str, Any]],
    allow_empty_tool_content: bool = False,
    rendered_prefix_is_stable: bool = False,
) -> CaptureInputDecision:
    """Verify the converted boundary and renderer for a Gym-selected candidate.

    Gym proves source continuity and effective render-option equality. RL
    installs exact captured tokens only when conversion preserves the cut.
    Managed roots retain media validation; legacy admissions are unchanged.
    ``allow_empty_tool_content`` is a worker-proven rendering fact, not a
    harness option. It permits only null/empty Chat assistant tool content.
    System suffixes also require proof of a stable rendered historical prefix.
    """
    # Optional Gym contracts are required only on a captured serving request.
    from nemo_gym.token_id_capture.staging.records import CaptureAdmission

    if admission.mode != "candidate" and admission.request_replay is None:
        return CaptureInputDecision(admission, admission, False, False)
    root = CaptureAdmission(
        capture_key=admission.capture_key,
        model_call_id=admission.model_call_id,
        mode="text",
        generation_cut=admission.generation_cut,
    )
    # A restored cut must reach the worker's prefix splice; a plain new segment
    # still renders as text.
    root_serving = root if root.generation_cut is not None else None
    current = admission.request_replay
    previous = admission.candidate_replay
    if current is None or current.render_digest is None:
        raise ValueError("Missing current source/render evidence")
    rewritten_history = any(item.role == "assistant" for item in current.items)
    if admission.mode == "text":
        return CaptureInputDecision(
            root, root_serving, True, rewrites_history(admission)
        )
    if previous is None or admission.requires_empty_tool_content_equivalence is None:
        raise ValueError("Missing candidate source-match proof")
    if (
        admission.requires_empty_tool_content_equivalence
        and not allow_empty_tool_content
    ):
        return CaptureInputDecision(root, root_serving, True, rewritten_history)
    suffix = current.items[previous.item_count :]
    suffix_roles = [item.role for item in suffix]
    if "system" in suffix_roles and not rendered_prefix_is_stable:
        LOGGER.warning(
            "Call %s: the template renders the history differently once a system message follows it; starting a new segment.",
            admission.model_call_id,
        )
        return CaptureInputDecision(root, root_serving, True, rewritten_history)
    # The supported converter preserves these observations as separate messages.
    # Prove its cut explicitly; counting EOS tokens cannot establish this boundary.
    boundary = len(messages) - len(suffix)
    if (
        not suffix
        or boundary < 1
        or messages[boundary - 1].get("role") != "assistant"
        or [message.get("role") for message in messages[boundary:]] != suffix_roles
    ):
        # Without the boundary proof the exact prefix cannot be installed.
        LOGGER.warning(
            "Call %s does not preserve candidate %s's response boundary after "
            "conversion; rooting a new segment.",
            admission.model_call_id,
            admission.parent_call_id,
        )
        return CaptureInputDecision(root, root_serving, True, rewritten_history)
    serving = CaptureAdmission(
        capture_key=admission.capture_key,
        model_call_id=admission.model_call_id,
        mode="token_in",
        parent_call_id=admission.parent_call_id,
        prev_len=admission.prev_len,
        parent_chain_hash=admission.parent_chain_hash,
        staging_chain=admission.staging_chain,
        required_prefix_token_ids=admission.required_prefix_token_ids,
        generation_cut=admission.generation_cut,
    )
    return CaptureInputDecision(serving, serving, True, False)


def resolve_capture_input(
    admission: "CaptureAdmission",
    *,
    messages: list[dict[str, Any]],
    conversation: list[dict[str, Any]],
    renderer_is_hf: bool,
    rendered_prefix_is_stable: bool = False,
    empty_tool_content_proven: bool = False,
) -> CaptureInputDecision:
    """:func:`decide_capture_input` with the rendering fact the serving host proves.

    Shared by every host of the Gym chat path, which calls it after rendering
    the conversation. HF/string parsing maps null and empty tool content to
    identical template inputs; for structured content the host proves that the
    template renders them alike (:class:`EmptyToolContentProofs`). Other
    renderers cannot authorize that equivalence.

    Args:
        admission: The call's capture admission.
        messages: The request's messages, before rendering.
        conversation: The rendered conversation the template saw.
        renderer_is_hf: The host renders with vLLM's ``HfRenderer``.
        rendered_prefix_is_stable: The full render begins with its historical render.
        empty_tool_content_proven: The call's template renders null and empty
            assistant tool-call content alike.
    """
    return decide_capture_input(
        admission,
        messages=messages,
        rendered_prefix_is_stable=rendered_prefix_is_stable,
        allow_empty_tool_content=renderer_is_hf
        and (
            empty_tool_content_proven
            or (
                bool(conversation)
                and all(isinstance(item.get("content"), str) for item in conversation)
            )
        ),
    )


def empty_tool_content_probe(content: str | None) -> list[dict[str, Any]]:
    """A short conversation whose assistant tool calls all carry ``content``.

    The assistant turns sit before and after the last user turn, and one of
    them also carries reasoning, so a template that renders history
    differently by position or by reasoning is probed in each case.
    """

    def call(step: int) -> dict[str, Any]:
        return {
            "id": f"call_{step}",
            "type": "function",
            "function": {"name": "probe", "arguments": f'{{"step": {step}}}'},
        }

    def turn(step: int, **extra: Any) -> list[dict[str, Any]]:
        return [
            {"role": "assistant", "content": content, "tool_calls": [call(step)]}
            | extra,
            {"role": "tool", "tool_call_id": f"call_{step}", "content": f"{step}"},
        ]

    return [
        {"role": "system", "content": "probe"},
        {"role": "user", "content": "first"},
        *turn(0),
        {"role": "user", "content": "second"},
        *turn(1),
        *turn(2, reasoning="thought"),
    ]


class EmptyToolContentProofs:
    """Whether a chat template renders null and empty tool-call content alike.

    A harness may send back an assistant tool-call turn the server answered
    with ``content: null`` as ``content: ""``. Gym then asks the framework to
    prove that the renderer treats the two alike
    (``requires_empty_tool_content_equivalence``). A structured content format
    parses null to no parts and ``""`` to one empty text part, so the template
    sees different inputs. This renders :func:`empty_tool_content_probe` both
    ways and compares the prompts, once per key (the template, its content
    format and options), and remembers the answer for the worker's lifetime.
    """

    def __init__(self) -> None:
        self._proven: dict[Hashable, bool] = {}

    async def check(
        self,
        key: Hashable,
        render: Callable[[list[dict[str, Any]]], Awaitable[object]],
    ) -> bool:
        """Return the remembered answer for ``key``, rendering the probe on first use.

        ``render`` returns the prompt (token ids or text) for a conversation,
        or ``None`` when the template cannot render it; ``None`` proves nothing.
        """
        if key not in self._proven:
            null_prompt = await render(empty_tool_content_probe(None))
            empty_prompt = await render(empty_tool_content_probe(""))
            proven = null_prompt is not None and null_prompt == empty_prompt
            self._proven[key] = proven
            LOGGER.info(
                "The chat template renders null and empty assistant tool content %s.",
                "alike" if proven else "differently",
            )
        return self._proven[key]
