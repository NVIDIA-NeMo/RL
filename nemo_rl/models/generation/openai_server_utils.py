# Copyright (c) 2025, NVIDIA CORPORATION.  All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Shared helpers for the OpenAI-compatible HTTP generation servers.

These utilities are backend-agnostic: they operate on token-ID lists plus a
tokenizer, with no engine calls. They are shared by the vLLM async worker
(``vllm_worker_async.py``) and the TRT-LLM HTTP server (``trtllm_http_server.py``),
which both put a message-based ``/v1/chat/completions`` layer in front of a token
engine for the agentic NeMo-Gym path. SGLang does not use these — it is driven
token-in/token-out via ``generate(input_ids)`` and never re-templates messages,
so it has no retokenization drift to correct.
"""

from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from typing import Any


def turn_end_token_ids(
    stop_token_ids: Collection[int], tokenizer: Any
) -> frozenset[int]:
    """Every id a turn can end on, for :func:`splice_prefix_tokens`.

    vLLM stops on the generation config's EOS as well as the configured stops,
    and the chat template closes turns with the tokenizer's EOS, so a turn can
    end on any of them. ``stop_token_ids`` is vLLM's
    :func:`nemo_rl.models.generation.vllm.utils.model_stop_token_ids`.
    """
    return frozenset(stop_token_ids) | {tokenizer.eos_token_id}


@dataclass(frozen=True)
class PrefixSplice:
    """Exact token splice and its source coordinates for multimodal ranges."""

    token_ids: list[int]
    model_cut_end: int
    template_cut_start: int


@dataclass(frozen=True, kw_only=True)
class ThinkTagIds:
    """Single-token thinking tags and the optional ChatML end used for reward checks."""

    open: int
    close: int
    turn_end: int | None


def replace_prefix_tokens(
    tokenizer: Any,
    model_prefix_token_ids: list[int],
    template_prefix_token_ids: list[int],
    template_token_ids: list[int],
    *,
    eos_token_id: int | Collection[int],
    thinking_markers: ThinkTagIds | None = None,
) -> list[int]:
    """Replace a rendered history with the exact previously generated tokens.

    Thin wrapper over :func:`splice_prefix_tokens` for callers that only need
    the spliced ids; see that function for the algorithm and ``eos_token_id``.
    """
    return splice_prefix_tokens(
        tokenizer=tokenizer,
        model_prefix_token_ids=model_prefix_token_ids,
        template_prefix_token_ids=template_prefix_token_ids,
        template_token_ids=template_token_ids,
        eos_token_id=eos_token_id,
        thinking_markers=thinking_markers,
    ).token_ids


def thinking_marker_ids(
    tokenizer: Any, tags: Sequence[str] = ("<think>", "</think>")
) -> ThinkTagIds | None:
    """Resolve the configured opening and closing tags from the added vocabulary."""
    get_vocab = getattr(tokenizer, "get_added_vocab", None)
    if not callable(get_vocab):
        return None
    try:
        added = get_vocab()
    except NotImplementedError:
        return None
    if not isinstance(added, Mapping):
        return None
    if len(tags) != 2 or not all(tag in added for tag in tags):
        return None
    return ThinkTagIds(
        open=added[tags[0]], close=added[tags[1]], turn_end=added.get("<|im_end|>")
    )


def _needs_thinking_close(
    *,
    markers: ThinkTagIds | None,
    sampled: list[int],
    history: list[int],
    rendered: list[int],
    boundary: int,
    stops: Collection[int],
) -> bool:
    """Keep a template-supplied closing tag only for an open thinking block in the last turn."""
    if not markers or boundary < 1:
        return False
    if rendered[boundary - 1] != markers.close:
        return False
    # Compare at the last turn boundary, before any trailing template separators.
    history_end = next(
        (i for i in range(len(history) - 1, -1, -1) if history[i] in stops), -1
    )
    if history_end < 1 or history[history_end - 1 : history_end + 1] != [
        markers.close,
        rendered[boundary],
    ]:
        return False
    # A prior turn's opening tag cannot authorize a close in this one.
    for token in reversed(sampled):
        if token in stops or token == markers.close:
            return False
        if token == markers.open:
            return True
    return False


def splice_prefix_tokens(
    *,
    tokenizer: Any,
    model_prefix_token_ids: list[int],
    template_prefix_token_ids: list[int],
    template_token_ids: list[int],
    eos_token_id: int | Collection[int],
    thinking_markers: ThinkTagIds | None = None,
) -> PrefixSplice:
    """This is a subroutine used inside the OpenAI-compatible Chat Completion server.

    This function is for fixing up the chat template-tokenized messages history
    to match the model output tokenization up to the last assistant turn,
    in order to preserve the monotonic tokens property for optimized multi-turn
    training.

    Some environments (namely NeMo-Gym) require an OpenAI compatible server
    endpoint rather than an inference engine handle. This is fine for the most
    part, but it may cause issues when the environment is used as a part of
    training.

    RL training frameworks train models on token IDs, but the OpenAI compatible
    server communicates in what is basically de-tokenized text. When multiple
    model calls are made to the OpenAI compatible server in a single trajectory,
    model generations in previous model calls may be re-tokenized to something
    that is different than what was generated. This is not too big of an issue
    (that we know of) at inference time, but the log probs the model produces
    are different enough for the differently re-tokenized generation result that
    it causes the training to be off policy. Off policy isn't necessarily a bad
    thing in isolation, but this source of off-policyness may cause unexpected
    issues if not properly accounted for. It also mis-aligns the token ID
    sequences across model calls, which feels very strange during training.

    There are real cases where the model output string _does not match_ the chat
    template tokenization of the parsed model output. A concrete example is
    inconsistent whitespace tokens around tool call special tokens.

    TODO When NeMo RL supports training image generation models, we want to
    revisit and possibly update this function. This issue occurs when the model
    generates tokens that are de-tokenized into text or images, and then
    re-tokenized into tokens. So if there is a situation like that with images
    and image tokenization is non-unique, then we will need to uppdate this
    function.

    The splice boundary is located by EOS count, not position: count the EOS
    tokens in template_prefix_token_ids and cut at the N-th EOS in
    template_token_ids. This is robust to chat templates that strip reasoning
    (<think>) blocks from history when the last message is a user turn -- that
    shifts token positions but not the per-message EOS count, so counting still
    finds the same boundary (and reduces to the last EOS of the prefix when
    nothing is stripped).

    Example (turn-by-turn, concise; eos_token_id = 2):
        Turn 1:
            - prefill_T1 (template prefill) = [11,12,13,40,41]
            - model output = [220,17,2]  # decodes to " 4" + EOS
            - model_prefix_token_ids = prefill_T1 + model output
              => [11,12,13,40,41,220,17,2]

        Turn 2 (template retokenizes prior assistant text differently):
            - template_prefix_token_ids = [11,12,13,40,41,1001,2]  # 1001 decodes to " 4"
            - template_token_ids = [11,12,13,40,41,1001,2,21,22,40,41]

        replace_prefix_tokens keeps the exact prior model tokens up to EOS and
        resumes from the template after that EOS:
            output => [11,12,13,40,41,220,17,2,21,22,40,41]

    ``eos_token_id`` is every id a turn can end on (:func:`turn_end_token_ids`
    for vLLM); the tokenizer's own EOS alone misses a turn that ended on another
    stop (gpt-oss ``<|call|>``). ``tokenizer`` may be ``None`` (callers that only
    hold token ids, e.g. the Megatron prompt preparer); the failure message then
    skips the detokenized reprs. Any id in the set counts toward the boundary,
    and when the model's prefix ends on one of them that exact id is kept in
    place of the template's, so the spliced prompt still starts with the
    model's tokens verbatim.

    After a thinking cutoff, both renders must place the closing tag immediately
    before the same turn-end token. With intervening separators
    (as in qwen3_history.jinja) or no explicit thinking_markers, restore only
    the turn boundary. The tokenizer is used solely for error diagnostics.
    """
    if not model_prefix_token_ids:
        return PrefixSplice(template_token_ids, 0, 0)

    eos_token_ids = (
        frozenset([eos_token_id])
        if isinstance(eos_token_id, int)
        else frozenset(eos_token_id)
    )
    assert eos_token_ids, "EOS token id collection must not be empty"

    # The model isn't guaranteed to end on EOS (e.g. it hit max_tokens); chat
    # templates always add one, so cut the model input to just before its EOS.
    model_cut_end = len(model_prefix_token_ids)
    model_ended_on_eos = model_prefix_token_ids[-1] in eos_token_ids
    if model_ended_on_eos:
        model_cut_end -= 1

    # Locate the turn boundary by EOS count rather than token position. Qwen3
    # templates may strip prior reasoning blocks when re-rendering history;
    # EOS counting preserves the original generated reasoning tokens without
    # requiring a customized chat template.
    count_needed = sum(tid in eos_token_ids for tid in template_prefix_token_ids)
    count_seen = 0
    template_cut_start = -1
    for pos, tid in enumerate(template_token_ids):
        if tid in eos_token_ids:
            count_seen += 1
            if count_seen == count_needed:
                template_cut_start = pos
                break

    if template_cut_start < 0:
        message = (
            f"EOS token #{count_needed} not found in template_token_ids "
            f"(only found {count_seen} EOS tokens total)!\n"
            f"Template prefix token IDs (everything before the final assistant message): {template_prefix_token_ids}\n\n"
            f"Template token IDs (everything that was sent to the model endpoint): {template_token_ids}"
        )
        if tokenizer is not None:
            message += (
                f"\n\nTemplate prefix repr (detokenized): {repr(tokenizer.decode(template_prefix_token_ids))}\n\n"
                f"Template repr (detokenized): {repr(tokenizer.decode(template_token_ids))}"
            )
        raise AssertionError(message)

    if not model_ended_on_eos and _needs_thinking_close(
        markers=thinking_markers,
        sampled=model_prefix_token_ids,
        history=template_prefix_token_ids,
        rendered=template_token_ids,
        boundary=template_cut_start,
        stops=eos_token_ids,
    ):
        # Shift the source coordinate too, so later multimodal offsets stay aligned.
        template_cut_start -= 1

    boundary = (
        [model_prefix_token_ids[model_cut_end]]
        if model_ended_on_eos
        else [template_token_ids[template_cut_start]]
    )
    return PrefixSplice(
        model_prefix_token_ids[:model_cut_end]
        + boundary
        + template_token_ids[template_cut_start + 1 :],
        model_cut_end,
        template_cut_start,
    )
