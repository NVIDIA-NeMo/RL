# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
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

"""Producer-side payload helpers for the async-RL TQ path."""

from collections.abc import Collection, Mapping, Sequence
from typing import Any, Optional, cast

import numpy as np
import torch
from tensordict import TensorDict

from nemo_rl.data.interfaces import LLMMessageLogType, VLMMessageLogType
from nemo_rl.data.multimodal_utils import (
    encode_multimodal_for_wire,
    multimodal_row_tags,
)
from nemo_rl.data_plane.codec import pack_jagged_fields
from nemo_rl.data_plane.column_io import TOKEN_ALIGNED_FIELDS
from nemo_rl.data_plane.schema import (
    GROUP_ID_TAG,
    INVALID_TOOL_CALL_MASK,
    MALFORMED_THINKING_MASK,
    MASK_SAMPLE,
    PROMPT_IDX_TAG,
    ROLLOUT_CATEGORY_TAG,
    ROUTED_EXPERTS_FIELD,
    TRUNCATED,
)
from nemo_rl.distributed.batched_data_dict import BatchedDataDict
from nemo_rl.experience.interfaces import PromptGroupRecord

VIOLATION_TAG_KEYS = (
    "num_invalid_tool_calls",
    "num_malformed_thinking",
    "num_assistant_messages",
    "num_routed_experts_backfilled",
)
# Per-row violation counts ride ``tags`` rather than the tensor fields, so this
# key is carried on the train batch and consumed by pack_payload.
_VIOLATION_COUNTS_KEY = "violation_counts"


def _violation_counts(
    message_log: LLMMessageLogType | VLMMessageLogType,
) -> dict[str, int]:
    """Count invalid tool calls / malformed thinking over flagged assistant turns."""
    counts = dict.fromkeys(VIOLATION_TAG_KEYS, 0)
    for message in message_log:
        if message["role"] != "assistant" or "generation_logprobs" not in message:
            continue
        counts["num_assistant_messages"] += 1
        if message.get("is_invalid_tool_call", False):
            counts["num_invalid_tool_calls"] += 1
        if message.get("has_malformed_thinking", False):
            counts["num_malformed_thinking"] += 1
    return counts


def _add_message_violation_masks(
    message_logs: list[LLMMessageLogType | VLMMessageLogType],
) -> None:
    """Attach token-aligned masks for generated assistant violations.

    This must run before the generic message normalizer fills missing
    ``generation_logprobs`` on prompt and environment messages, because field
    presence distinguishes generated assistant turns.
    """
    for message_log in message_logs:
        for message in message_log:
            token_ids = cast(torch.Tensor, message["token_ids"])
            is_generated_assistant = (
                message["role"] == "assistant" and "generation_logprobs" in message
            )
            is_invalid = is_generated_assistant and bool(
                message.get("is_invalid_tool_call", False)
            )
            is_malformed = is_generated_assistant and bool(
                message.get("has_malformed_thinking", False)
            )
            message[INVALID_TOOL_CALL_MASK] = torch.full_like(
                token_ids, is_invalid, dtype=torch.bool
            )
            message[MALFORMED_THINKING_MASK] = torch.full_like(
                token_ids, is_malformed, dtype=torch.bool
            )


def reward_component_columns(
    reward_components: Sequence[Optional[dict[str, float]]],
) -> dict[str, torch.Tensor]:
    """Return one ``[N]`` column per reward component of a multi-reward prompt group.

    Args:
        reward_components: ``Completion.reward_components`` of each of the
            prompt group's completions, in row order.

    Returns:
        A float32 column per component name, or an empty dict for a
        single-reward group.

    Raises:
        ValueError: If the completions disagree on their component names, or a
            name lacks the ``reward/`` prefix that keeps it apart from the
            other payload fields.
    """
    if all(c is None for c in reward_components):
        return {}
    components = [c or {} for c in reward_components]
    names = sorted(components[0])
    if any(sorted(c) != names for c in components):
        raise ValueError(
            "Completions of one prompt group must share the same reward "
            f"components, got {[sorted(c) for c in components]}."
        )
    unprefixed = [name for name in names if not name.startswith("reward/")]
    if unprefixed:
        raise ValueError(
            f"Reward component names must start with 'reward/', got {unprefixed}."
        )
    return {
        name: torch.tensor([c[name] for c in components], dtype=torch.float32)
        for name in names
    }


def record_to_train_batch(
    record: PromptGroupRecord,
    *,
    pad_value_dict: Mapping[str, int],
    include_message_violation_fields: bool,
    per_token_multimodal_fields: tuple[str, ...] = (),
    policy_failure_kinds: Collection[str] | None = None,
) -> BatchedDataDict[Any]:
    """Convert one prompt group's record into a packed BatchedDataDict of N rows.

    Args:
        record: Rollout's PromptGroupRecord with N completions to flatten into rows.
        pad_value_dict: Field-name → pad value used by batched_message_log_to_flat_message.
        include_message_violation_fields: Whether to tensorize message violation
            flags for configured advantage penalties.
        per_token_multimodal_fields: Fixed per-token schema for a multimodal
            run. Missing message fields get text defaults before flattening.
        policy_failure_kinds: Under ``grpo.masked_reward_policy: exclude_infra``,
            the ``grpo.policy_failure_kinds``: every other env-masked completion
            gets a ``sample_mask`` (dataset weight) of 0, so it never votes in
            the advantage statistics (see ``rollouts.infra_failure_flags``).
            ``None`` leaves the weights alone.

    Returns:
        BatchedDataDict with input IDs and lengths, generation log probabilities,
        token and prompt-level sample masks, raw ``mask_sample`` and ``truncated``
        flags, prompt IDs for advantage computation, rewards, and violation
        counts. Optional fields include routed experts, message-violation masks,
        and any packed or per-token multimodal model inputs carried by the
        completions.
    """
    # Lazy imports: grpo and llm_message_utils transitively pull
    # experience.rollouts, so importing at module top risks a cycle.
    from nemo_rl.algorithms.grpo import (
        add_grpo_token_loss_masks_and_generation_logprobs,
        extract_initial_prompt_messages,
    )
    from nemo_rl.data.llm_message_utils import batched_message_log_to_flat_message
    from nemo_rl.experience.rollouts import (
        _mask_sample_flags,
        backfill_missing_routed_experts,
        infra_failure_flags,
    )

    completions = record.completions
    n = len(completions)
    assert n > 0, "PromptGroupRecord has no completions"

    message_logs = [c.message_log for c in completions]
    violation_counts = [_violation_counts(message_log) for message_log in message_logs]
    prompt_token_count = sum(len(m["token_ids"]) for m in record.prompt)
    if include_message_violation_fields:
        _add_message_violation_masks(message_logs)
    prompt_lengths = torch.full((n,), prompt_token_count, dtype=torch.long)

    # Must precede the prompt extraction: it reuses the same message dicts, so
    # backfilling here also covers the prompt flatten below. Doing it only inside
    # add_grpo_token_loss_masks_and_generation_logprobs would be too late.
    routed_experts_backfilled = backfill_missing_routed_experts(message_logs)
    for counts, backfilled in zip(violation_counts, routed_experts_backfilled):
        counts["num_routed_experts_backfilled"] = backfilled

    prompt_message_logs = extract_initial_prompt_messages(message_logs, prompt_lengths)
    prompt_flat, _ = batched_message_log_to_flat_message(
        prompt_message_logs,
        pad_value_dict=dict(pad_value_dict),  # type: ignore
    )

    add_grpo_token_loss_masks_and_generation_logprobs(
        message_logs, per_token_multimodal_fields
    )
    flat, input_lengths = batched_message_log_to_flat_message(
        message_logs,  # type: ignore
        pad_value_dict=dict(pad_value_dict),  # type: ignore
    )

    total_reward = torch.tensor(
        [float(c.reward) for c in completions], dtype=torch.float32
    )
    mask_sample = _mask_sample_flags(c.env_extras for c in completions)
    truncated = torch.tensor([c.truncated for c in completions], dtype=torch.bool)
    sample_mask = torch.full((n,), float(record.loss_multiplier), dtype=torch.float32)
    if policy_failure_kinds is not None:
        infra_failure = infra_failure_flags(
            (c.env_extras for c in completions), policy_failure_kinds
        )
        sample_mask[infra_failure] = 0

    train_data: dict[str, Any] = {
        "input_ids": flat["token_ids"],
        "input_lengths": input_lengths,
        "generation_logprobs": flat["generation_logprobs"],
        "token_mask": flat["token_loss_mask"],
        "sample_mask": sample_mask,
        "is_placeholder": torch.zeros(n, dtype=torch.bool),
        "prompt_ids_for_adv": prompt_flat["token_ids"],
        MASK_SAMPLE: mask_sample,
        TRUNCATED: truncated,
        "total_reward": total_reward,
        _VIOLATION_COUNTS_KEY: violation_counts,
        **reward_component_columns([c.reward_components for c in completions]),
    }
    if any("is_looping" in (c.env_extras or {}) for c in completions):
        train_data["is_looping"] = [
            (c.env_extras or {}).get("is_looping") for c in completions
        ]
        train_data["reasons"] = [
            (c.env_extras or {}).get("reasons", []) for c in completions
        ]
    if ROUTED_EXPERTS_FIELD in flat:
        train_data[ROUTED_EXPERTS_FIELD] = flat[ROUTED_EXPERTS_FIELD]
    if include_message_violation_fields:
        train_data[INVALID_TOOL_CALL_MASK] = flat[INVALID_TOOL_CALL_MASK]
        train_data[MALFORMED_THINKING_MASK] = flat[MALFORMED_THINKING_MASK]
    train_data.update(flat.get_multimodal_dict(as_tensors=False))
    return BatchedDataDict[Any](train_data)


def pack_payload(
    train_batch: Mapping[str, Any],
    *,
    weight_version: int,
    group_id: str,
    prompt_idx: int,
    rollout_category: str | None = None,
) -> tuple[list[str], TensorDict, list[dict[str, Any]]]:
    """Pack a producer batch into (sample_ids, fields, tags) for put_samples.

    Args:
        train_batch: Mapping with at least input_lengths plus the tensor/object fields to send.
        weight_version: Trainer weight version stamped on every row's tag.
        group_id: Per-group identifier used as the sample_id prefix and stamped
            on every row's tag; the caller owns uniqueness.
        prompt_idx: Stable dataset prompt index stamped on every row's tag.
        rollout_category: Optional telemetry category stamped on every row.

    Returns:
        Sample IDs of the form ``{group_id}_g{i}``, a jagged-packed TensorDict
        containing tensor fields and encoded multimodal wire fields, and
        per-row tags. Tags carry the weight version, prompt index, group id,
        violation counts, and ``<field>__row_shapes`` metadata required to
        reconstruct packed multimodal rows.
    """
    lengths = train_batch["input_lengths"]
    n = int(lengths.shape[0])
    tensor_fields: dict[str, torch.Tensor | np.ndarray] = {
        k: v
        for k, v in train_batch.items()
        if isinstance(v, torch.Tensor)
        or (isinstance(v, np.ndarray) and v.dtype == object)
    }
    multimodal = BatchedDataDict[Any](train_batch).get_multimodal_dict(as_tensors=False)
    for key, value in multimodal.items():
        wire_value = encode_multimodal_for_wire(key, value)
        if wire_value is not None:
            tensor_fields[key] = wire_value
    fields_td = pack_jagged_fields(
        tensor_fields, lengths=lengths, token_aligned_fields=TOKEN_ALIGNED_FIELDS
    )
    sample_ids = [f"{group_id}_g{i}" for i in range(n)]
    violations = train_batch.get(_VIOLATION_COUNTS_KEY, [{}] * n)
    multimodal_tags = multimodal_row_tags(multimodal, n) or [{} for _ in range(n)]
    tags = [
        {
            "weight_version": weight_version,
            PROMPT_IDX_TAG: prompt_idx,
            # Named per row rather than left implicit in the sample_id prefix:
            # the advantage stage groups rows by this to build its baseline,
            # and parsing it back out of "{group_id}_g{i}" would make the
            # numerics depend on a naming convention.
            GROUP_ID_TAG: group_id,
            **violations[i],
            **multimodal_tags[i],
        }
        for i in range(n)
    ]
    if rollout_category is not None:
        for tag in tags:
            tag[ROLLOUT_CATEGORY_TAG] = rollout_category
    for key in ("is_looping", "reasons"):
        if key in train_batch:
            for tag, value in zip(tags, train_batch[key], strict=True):
                tag[key] = value
    return sample_ids, fields_td, tags
