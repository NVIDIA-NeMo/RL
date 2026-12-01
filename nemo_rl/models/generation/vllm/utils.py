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

from collections import ChainMap, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import is_dataclass, replace
from typing import Any, Optional, cast

import numpy as np
import torch

from nemo_rl.data.multimodal_utils import (
    VLLM_CONTENT_KEY,
    VLLM_MULTI_MODAL_DATA_KEY,
)
from nemo_rl.distributed.batched_data_dict import BatchedDataDict
from nemo_rl.models.generation.interfaces import (
    ROUTED_EXPERTS_FALLBACK_DTYPE,
    ROUTED_EXPERTS_MISSING_ROUTE_SENTINEL,
    GenerationDatumSpec,
)
from nemo_rl.models.generation.openai_server_utils import PrefixSplice
from nemo_rl.models.generation.score_centering import (
    VLLM_LOGPROB_FLOOR,
    extract_flat_score_centering_samples,
    extract_score_centering_samples,
)
from nemo_rl.models.generation.vllm.config import VllmConfig
from nemo_rl.models.generation.vllm.metric_names import (
    FINISHED_REASON_LABEL,
    GENERATION_LENGTH_HISTOGRAMS,
    GENERATION_LENGTH_MEAN_KEY,
    GENERATION_TOKEN_COUNTERS,
    GENERATION_TOKENS_KEY,
    GENERATIONS_FAILED_KEY,
    GENERATIONS_OK_KEY,
    OK_FINISH_REASONS,
    PREEMPTION_COUNTERS,
    PREEMPTIONS_KEY,
    PREFIX_CACHE_HIT_COUNTERS,
    PREFIX_CACHE_HIT_RATE_KEY,
    PREFIX_CACHE_HITS_KEY,
    PREFIX_CACHE_QUERIES_KEY,
    PREFIX_CACHE_QUERY_COUNTERS,
    PROMPT_LENGTH_HISTOGRAMS,
    PROMPT_LENGTH_MEAN_KEY,
    PROMPT_TOKEN_COUNTERS,
    PROMPT_TOKENS_KEY,
    REQUEST_SUCCESS_COUNTERS,
)
from nemo_rl.utils.config import resolve_worker_cls
from nemo_rl.utils.routed_experts_codec import encode_routed_experts


def _format_refit_key_error(label: str, keys: set[str]) -> str:
    """Format a bounded refit-key diagnostic."""
    ordered = sorted(keys)
    suffix = " ..." if len(ordered) > 8 else ""
    return f"{label} ({len(ordered)}): {ordered[:8]}{suffix}"


R3_MISSING_ROUTE_SENTINEL = ROUTED_EXPERTS_MISSING_ROUTE_SENTINEL

# The expert-id range vs carry dtype is model-constant, so it is verified on the
# first non-empty routed-experts tensor per process and skipped afterwards.
G_ROUTED_EXPERTS_RANGE_CHECKED = False


def extract_generation_logprobs(
    token_ids: Sequence[int], logprobs: Any, *, start: int, where: str = ""
) -> list[float]:
    """Read the sampled log probabilities of the generated tokens from ``start`` on.

    ``logprobs`` may be vLLM's live, append-only container. Only the positions
    of ``token_ids`` are read, which the caller must have seen published (under
    vLLM's output lock, or in a finished output). ``FlatLogprobs`` (vLLM's
    ``flat_logprobs``) is read through its arrays, without building a mapping
    per position.

    Args:
        token_ids: The generated token IDs at positions ``start`` onward.
        logprobs: vLLM's per-position logprobs for the whole generation, or
            None if vLLM sent none.
        start: Generated position of ``token_ids[0]``.
        where: Context prepended to the token in a missing-token error.

    Returns:
        The sampled token's log probability at each of those positions.
    """
    if not token_ids:
        return []
    if logprobs is None:
        raise RuntimeError(
            "vLLM generation output with token IDs did not include logprobs"
        )
    end = start + len(token_ids)
    flat = _flat_logprob_arrays(logprobs)
    published = len(logprobs) if flat is None else min(len(flat[0]), len(flat[1]))
    if published < end:
        raise RuntimeError(
            "vLLM returned mismatched generation token IDs and log probabilities: "
            f"token_count={end}, logprob_count={published}"
        )
    if flat is not None:
        return _select_flat_logprobs(token_ids, flat, start=start, where=where)
    selected_logprobs: list[float] = []
    for position, token_id in enumerate(token_ids, start):
        selected = logprobs[position].get(token_id)
        if selected is None:
            raise RuntimeError(
                "vLLM generation log probabilities did not include the selected "
                f"token: {where}token_id={token_id}"
            )
        selected_logprobs.append(max(float(selected.logprob), VLLM_LOGPROB_FLOOR))
    return selected_logprobs


def _flat_logprob_arrays(
    logprobs: Any,
) -> tuple[list[int], list[int], list[int], list[float]] | None:
    """Return vLLM ``FlatLogprobs``' arrays, or ``None`` for per-position mappings.

    Indexing a ``FlatLogprobs`` position builds a dict of ``Logprob`` objects,
    one per stored candidate; reading the arrays builds none.
    """
    starts = getattr(logprobs, "start_indices", None)
    ends = getattr(logprobs, "end_indices", None)
    candidate_ids = getattr(logprobs, "token_ids", None)
    values = getattr(logprobs, "logprobs", None)
    if (
        isinstance(starts, list)
        and isinstance(ends, list)
        and isinstance(candidate_ids, list)
        and isinstance(values, list)
    ):
        return starts, ends, candidate_ids, values
    return None


def _select_flat_logprobs(
    token_ids: Sequence[int],
    flat: tuple[list[int], list[int], list[int], list[float]],
    *,
    start: int,
    where: str = "",
) -> list[float]:
    """Read each sampled token's log probability straight from flat arrays.

    vLLM's sampler writes the sampled token first at each position, then its
    top-k (the layout ``extract_flat_score_centering_samples`` also checks), so
    the sampled log probability is the slot at ``start_indices[p]``.
    """
    starts, _, candidate_ids, values = flat
    selected_logprobs: list[float] = []
    for position, token_id in enumerate(token_ids, start):
        index = starts[position]
        if candidate_ids[index] != token_id:
            raise RuntimeError(
                "vLLM generation log probabilities did not include the selected "
                f"token first: {where}token_id={token_id}"
            )
        selected_logprobs.append(max(float(values[index]), VLLM_LOGPROB_FLOOR))
    return selected_logprobs


_GROUPED_MOE_EXPERT_WEIGHT_SUFFIXES = (
    "mlp.experts.gate_up_proj",
    "mlp.experts.down_proj",
)


def model_stop_token_ids(model_config: Any, cfg: dict[str, Any]) -> frozenset[int]:
    """The configured stops plus the generation config's EOS, read once per server.

    ``model_config`` is vLLM's ``ModelConfig``; ``cfg`` is ``policy.generation``.
    """
    stop_token_ids = set(cfg.get("stop_token_ids") or ())
    generation_eos = model_config.try_get_generation_config().get("eos_token_id")
    if isinstance(generation_eos, int):
        generation_eos = [generation_eos]
    return frozenset(stop_token_ids | set(generation_eos or ()))


def assert_reload_refit_config_supported(config: VllmConfig) -> None:
    """Reject pure-config combinations unsupported by vLLM reload refit."""
    vllm_cfg = config.get("vllm_cfg")
    if not vllm_cfg or not vllm_cfg.get("refit_with_reload_api"):
        return

    assert not config["colocated"]["enabled"], (
        "policy.generation.vllm_cfg.refit_with_reload_api=true is not "
        "supported yet with colocated vLLM refit. Support for the "
        "colocated IPC/ZMQ reload-refit path will be added later. Set "
        "refit_with_reload_api=false for now."
    )
    refit_transport = config.get("refit_transport")
    if refit_transport == "nccl_reshard":
        raise AssertionError(
            "policy.generation.vllm_cfg.refit_with_reload_api=true is "
            "explicitly unsupported with "
            "policy.generation.refit_transport='nccl_reshard'. "
            "nccl_reshard_refit is its own refit path and does not use "
            "vLLM's reload_weights API."
        )
    if refit_transport == "nixl" or (
        isinstance(refit_transport, str) and ":" in refit_transport
    ):
        raise AssertionError(
            "policy.generation.vllm_cfg.refit_with_reload_api=true is not "
            "supported yet with checkpoint-engine refit "
            "(update_weights_from_checkpoint_engine). Support for using "
            "vLLM's reload_weights API with checkpoint-engine transports is "
            "future work. Set refit_transport=null or set "
            "refit_with_reload_api=false for now."
        )
    assert refit_transport is None, (
        "policy.generation.vllm_cfg.refit_with_reload_api=true is only "
        "supported with the default non-colocated collective refit path. "
        f"Got policy.generation.refit_transport={refit_transport!r}. Set "
        "refit_transport=null or set refit_with_reload_api=false."
    )
    assert config.get("quant_cfg") is None, (
        "policy.generation.vllm_cfg.refit_with_reload_api=true is "
        "explicitly unsupported with policy.generation.quant_cfg set. "
        "ModelOpt quantized refit requires the ModelOpt weight-loading path. "
        "Set quant_cfg=null or set refit_with_reload_api=false."
    )
    assert not config.get("_draft_weights_from_refit"), (
        "policy.generation.vllm_cfg.refit_with_reload_api=true is not "
        "supported yet when policy.draft.enabled=true. Support for Eagle "
        "draft-weight refit with vLLM's reload_weights API will be added "
        "later. Set policy.draft.enabled=false or set "
        "refit_with_reload_api=false for now."
    )
    vllm_kwargs = config.get("vllm_kwargs") or {}
    spec_cfg = vllm_kwargs.get("speculative_config")
    spec_method = None
    if isinstance(spec_cfg, dict) and spec_cfg.get("num_speculative_tokens") != 0:
        spec_method = spec_cfg.get("method")
    if spec_method in ("deepseek_mtp", "mtp") and config.get("_mtp_weights_from_refit"):
        raise AssertionError(
            "policy.generation.vllm_cfg.refit_with_reload_api=true is not "
            "supported yet when vLLM refit also updates MTP draft weights. "
            "Support for MTP speculative decoding with reload refit will be "
            "added later. Set refit_with_reload_api=false for now."
        )


def is_grouped_moe_expert_weight_name(name: str) -> bool:
    """Return whether a checkpoint key is a grouped MoE expert slab."""
    return name.endswith(_GROUPED_MOE_EXPERT_WEIGHT_SUFFIXES)


def _placeholder_range_bounds(placeholder_range: Any) -> tuple[int, int]:
    if isinstance(placeholder_range, Mapping):
        return int(placeholder_range["offset"]), int(placeholder_range["length"])
    return int(placeholder_range.offset), int(placeholder_range.length)


def remap_multimodal_placeholders(
    *,
    template_token_ids: list[int],
    final_token_ids: list[int],
    mm_placeholders: Mapping[str, list[Any]],
    splice: Optional[PrefixSplice] = None,
) -> dict[str, list[Any]]:
    """Move vLLM multimodal ranges into the final prompt coordinates.

    vLLM computes multimodal placeholder offsets while preprocessing the
    chat-template token sequence. NeMo-RL subsequently replaces the
    re-tokenized history with the exact model-generated token prefix
    (``splice_prefix_tokens``). Every media span that survives the splice must
    be relocated in the final sequence so its multimodal features stay aligned
    with the placeholder tokens the engine actually sees.

    When ``splice`` is given, ranges at or after ``splice.template_cut_start``
    are shifted arithmetically (the template suffix is copied verbatim, so
    their new offset is exact) and ranges entirely before the cut are located
    by search inside the exact prefix ``final_token_ids[:model_cut_end]``. A
    range straddling the cut cannot be represented and fails closed. Without a
    splice, every range is located by search in global prompt order.

    Ranges are matched in global prompt order because different media items can
    accumulate different shifts. Coincident ranges resolve to the same offset:
    Qwen2.5-Omni derives an audio range from its paired video range with an
    identical ``(offset, length)``, so a span is only consumed once.

    A span that cannot be located fails closed rather than submitting token IDs
    with incorrect multimodal positions.

    Args:
        template_token_ids: The chat-template token sequence vLLM used to
            compute ``mm_placeholders``.
        final_token_ids: The exact-token prompt produced by
            ``splice_prefix_tokens``, which will be submitted to the engine.
        mm_placeholders: vLLM's per-modality placeholder ranges, in
            ``template_token_ids`` coordinates.
        splice: The splice that produced ``final_token_ids``; enables the
            exact arithmetic remap for the template suffix.

    Returns:
        A new per-modality mapping with the same item ordering, whose ranges are
        expressed in ``final_token_ids`` coordinates.

    Raises:
        ValueError: If an input range is out of bounds for
            ``template_token_ids``, straddles the splice boundary, or cannot
            be relocated in ``final_token_ids``.
        TypeError: If a range is neither a mapping nor a dataclass instance.
    """
    if template_token_ids == final_token_ids or not mm_placeholders:
        return {modality: list(ranges) for modality, ranges in mm_placeholders.items()}

    entries: list[tuple[int, str, int, Any, int]] = []
    remapped = {modality: list(ranges) for modality, ranges in mm_placeholders.items()}
    for modality, ranges in mm_placeholders.items():
        for item_index, placeholder_range in enumerate(ranges):
            offset, length = _placeholder_range_bounds(placeholder_range)
            if offset < 0 or length <= 0 or offset + length > len(template_token_ids):
                raise ValueError(
                    f"Invalid {modality} placeholder range {item_index}: "
                    f"offset={offset}, length={length}, "
                    f"template_length={len(template_token_ids)}"
                )
            entries.append((offset, modality, item_index, placeholder_range, length))

    search_start = 0
    previous_old = previous_end = previous_new = 0
    resolved: dict[tuple[int, int], int] = {}
    for old_offset, modality, item_index, placeholder_range, length in sorted(
        entries, key=lambda entry: entry[0]
    ):
        # Two modalities can describe the same span, so a resolved offset is
        # reused instead of scanning past it. Only a newly located span
        # advances the cursor.
        new_offset = resolved.get((old_offset, length))
        if new_offset is None:
            expected = template_token_ids[old_offset : old_offset + length]
            search_end = len(final_token_ids)
            if splice is not None:
                if old_offset >= splice.template_cut_start:
                    # The template suffix is copied verbatim after the exact
                    # prefix, so this span moved by a known amount.
                    new_offset = (
                        splice.model_cut_end + old_offset - splice.template_cut_start
                    )
                    if final_token_ids[new_offset : new_offset + length] != expected:
                        raise ValueError(
                            f"{modality} placeholder range {item_index} at template "
                            f"offset {old_offset} does not match the final prompt at "
                            f"offset {new_offset} after the prefix splice"
                        )
                elif old_offset + length > splice.template_cut_start:
                    raise ValueError(
                        f"{modality} placeholder range {item_index} (offset "
                        f"{old_offset}, length {length}) crosses the prefix splice "
                        f"boundary at template offset {splice.template_cut_start}"
                    )
                else:
                    # Prefix-region media lives inside the exact model prefix.
                    search_end = splice.model_cut_end
            if new_offset is None:
                max_start = search_end - length
                candidates = range(search_start, max_start + 1)
                if old_offset < previous_end:
                    # Gemma can share a delimiter token between adjacent ranges.
                    # Preserve their overlap without reusing unrelated pad runs.
                    start = previous_new + old_offset - previous_old
                    candidates = (
                        range(start, start + 1) if 0 <= start <= max_start else range(0)
                    )
                new_offset = next(
                    (
                        candidate
                        for candidate in candidates
                        if final_token_ids[candidate] == expected[0]
                        and final_token_ids[candidate : candidate + length] == expected
                    ),
                    None,
                )
            if new_offset is None:
                raise ValueError(
                    f"Could not locate {modality} placeholder range {item_index} "
                    f"from template offset {old_offset} in the final exact-token prompt"
                )
            resolved[(old_offset, length)] = new_offset
            search_start = new_offset + length
            previous_old, previous_end = old_offset, old_offset + length
            previous_new = new_offset

        if isinstance(placeholder_range, Mapping):
            updated_range = dict(placeholder_range)
            updated_range["offset"] = new_offset
        elif is_dataclass(placeholder_range) and not isinstance(
            placeholder_range, type
        ):
            updated_range = replace(placeholder_range, offset=new_offset)
        else:
            raise TypeError(
                "Multimodal placeholder ranges must be mappings or dataclass "
                f"instances, got {type(placeholder_range).__name__}"
            )

        remapped[modality][item_index] = updated_range

    return remapped


def _as_routed_experts_tensor(
    value: Any, *, device: torch.device, dtype: torch.dtype
) -> torch.Tensor:
    """Convert backend routed-expert ids to the resolved carry dtype.

    Guards against expert ids overflowing ``dtype`` before the narrowing cast,
    which would otherwise wrap silently (e.g. if the expert count was
    mis-detected when resolving the dtype).
    """
    global G_ROUTED_EXPERTS_RANGE_CHECKED
    tensor = torch.as_tensor(value, device=device)
    if not G_ROUTED_EXPERTS_RANGE_CHECKED and tensor.numel() > 0:
        # Widen uint16 expert IDs because torch.max does not support narrow unsigned dtypes.
        max_id = int(tensor.to(torch.int64).max())
        limit = torch.iinfo(dtype).max
        if max_id > limit:
            raise ValueError(
                f"routed expert id {max_id} exceeds the resolved carry dtype "
                f"{dtype} (max {limit}); the model's expert count was likely "
                "mis-detected (see resolve_routed_experts_dtype in "
                "nemo_rl.models.generation.interfaces)."
            )
        G_ROUTED_EXPERTS_RANGE_CHECKED = True
    return tensor.to(dtype=dtype)


def check_sampling_param(
    *,
    temperature: Optional[float],
    top_p: Optional[float],
    top_k: Optional[int],
    generation_config: Any,
) -> int:
    """Reject an HTTP rollout request that would sample off-policy.

    Request sampling must match NeMo RL's exactly, or inference runs off-policy and
    destabilizes training. Validation rollouts are the one exception: they carry the
    validation profile (``val_temperature`` / ``val_top_p``), which is metric-only.
    Multi-turn agents issue their own requests, so the serving HTTP endpoint is the
    one chokepoint they all pass.

    Args:
        temperature: The request's temperature.
        top_p: The request's top_p. It must be explicit: vLLM resolves an unset top_p
            from the model's generation_config.json, not necessarily 1.0.
        top_k: The request's top_k, which must be unset or equal the matched
            profile's top_k (``top_k`` or ``val_top_k``; -1 when that is None).
        generation_config: ``policy.generation``, with the train and validation
            sampling parameters.

    Returns:
        The top_k to serve the request with: the matched profile's, as
        ``BaseVllmGenerationWorker._build_sampling_params`` sets it (-1 disables).

    Raises:
        ValueError: The request's top_p is unset, its temperature and top_p match
            neither sampling profile, or its top_k differs from the profile's.
    """
    if top_p is None:
        raise ValueError(
            "top_p must be set explicitly on NeMo-RL requests; an unset top_p is "
            "resolved by vLLM from the model's generation_config.json and would "
            "bypass the on-policy sampling check."
        )
    is_train_sampling = (
        temperature == generation_config["temperature"]
        and top_p == generation_config["top_p"]
    )
    is_val_sampling = (
        temperature == generation_config["val_temperature"]
        and top_p == generation_config["val_top_p"]
    )
    if not (is_train_sampling or is_val_sampling):
        raise ValueError(
            f"request sampling (temperature={temperature}, top_p={top_p}) matches "
            "neither the train sampling params "
            f"(temperature={generation_config['temperature']}, "
            f"top_p={generation_config['top_p']}) nor the validation sampling params "
            f"(val_temperature={generation_config['val_temperature']}, "
            f"val_top_p={generation_config['val_top_p']})"
        )
    # Train wins a tie: grpo.setup() rejects a val_top_k that differs from top_k
    # when the two profiles share temperature and top_p.
    profile_top_k = generation_config["top_k" if is_train_sampling else "val_top_k"]
    profile_top_k = -1 if profile_top_k is None else profile_top_k
    if top_k not in (None, profile_top_k):
        raise ValueError(
            f"request top_k={top_k} must be unset or match the configured top_k "
            f"({profile_top_k})"
        )
    return profile_top_k


class OffPolicySamplingError(ValueError):
    """A NeMo-Gym call that would sample off-policy; the trainer replays none of it."""


# Sampling a NeMo-Gym call may not change, and the value it is served with: vLLM
# would otherwise fill min_p and the repetition penalty from the model's
# generation_config.json, and the trainer replays none of these.
_FIXED_SAMPLING = {
    "min_p": 0.0,
    "repetition_penalty": 1.0,
    "presence_penalty": 0.0,
    "frequency_penalty": 0.0,
}


def _f32(value: Optional[float]) -> Optional[float]:
    return None if value is None else float(np.float32(value))


# SamplingParams.extra_args key: a native chat call's reasoning_ended, as
# NeMo RL read it from the call's template render.
REASONING_ENDED_ARG = "nemo_rl_reasoning_ended"


def take_reasoning_ended(sampling_params: Any, engine_kwargs: dict[str, Any]) -> None:
    """Hand the engine the ``reasoning_ended`` a call's SamplingParams carry.

    vLLM's chat serving reads its own value from the spliced prompt, whose
    earlier turns still hold their own end-of-reasoning tokens; this replaces
    it and takes the argument back out of ``extra_args``. A call that carries
    none is left as it is.
    """
    extra_args = sampling_params.extra_args
    if not extra_args or REASONING_ENDED_ARG not in extra_args:
        return
    engine_kwargs["reasoning_ended"] = extra_args.pop(REASONING_ENDED_ARG)
    if not extra_args:
        sampling_params.extra_args = None


def on_policy_sampling(
    *,
    temperature: Optional[float],
    top_p: Optional[float],
    top_k: Optional[int],
    min_p: Optional[float],
    repetition_penalty: Optional[float],
    presence_penalty: Optional[float],
    frequency_penalty: Optional[float],
    logit_bias: Optional[Mapping[Any, float]],
    generation_config: Any,
) -> dict[str, Any]:
    """The sampling a NeMo-Gym chat call is served with, on every serving path.

    The request must match the train or validation profile
    (:func:`check_sampling_param`) and set no sampling the trainer does not
    replay. Floats are compared at f32: Dynamo's frontend carries them as f32,
    so 0.7 arrives as 0.69999998.

    Args:
        temperature, top_p, top_k, min_p, repetition_penalty, presence_penalty,
            frequency_penalty, logit_bias:
            The request's values; None (or missing) when it did not set them.
        generation_config: ``policy.generation``.

    Returns:
        The ``SamplingParams`` fields to serve with: the matched profile's exact
        temperature, top_p and top_k, and the fixed min_p and penalties.

    Raises:
        OffPolicySamplingError: The request would sample off-policy.
    """
    # The profile's floats at f32; top_k and val_top_k as configured.
    profile = ChainMap(
        {
            key: _f32(generation_config[key])
            for key in ("temperature", "top_p", "val_temperature", "val_top_p")
        },
        generation_config,
    )
    try:
        served_top_k = check_sampling_param(
            temperature=_f32(temperature),
            top_p=_f32(top_p),
            top_k=top_k,
            generation_config=profile,
        )
    except ValueError as error:
        raise OffPolicySamplingError(str(error)) from error
    requested = {
        "min_p": min_p,
        "repetition_penalty": repetition_penalty,
        "presence_penalty": presence_penalty,
        "frequency_penalty": frequency_penalty,
    }
    for key, served in _FIXED_SAMPLING.items():
        if requested[key] not in (None, served):
            raise OffPolicySamplingError(
                f"request {key}={requested[key]} is not supported; leave it unset"
            )
    if logit_bias:
        raise OffPolicySamplingError("request logit_bias is not supported")
    is_train = (_f32(temperature), _f32(top_p)) == (
        profile["temperature"],
        profile["top_p"],
    )
    prefix = "" if is_train else "val_"
    return {
        "temperature": generation_config[f"{prefix}temperature"],
        "top_p": generation_config[f"{prefix}top_p"],
        "top_k": served_top_k,
        "min_p": _FIXED_SAMPLING["min_p"],
        "repetition_penalty": _FIXED_SAMPLING["repetition_penalty"],
    }


def validate_rollout_prompt(
    expected: list[int],
    actual: list[int] | None,
    *,
    expanded_placeholder_token_id: int | None = None,
) -> None:
    """Reject changed text, allowing an explicitly declared single media expansion.

    Some models keep one media placeholder token in the learner prompt and
    expand it inside their forward, while vLLM returns the expanded run of
    placeholder tokens. With ``expanded_placeholder_token_id`` set, only that
    one contiguous run may differ; the prefix and suffix must match exactly.
    Without it, the prompts must be token-identical.
    """
    if actual == expected:
        return
    if (
        actual is not None
        and expanded_placeholder_token_id is not None
        and expected.count(expanded_placeholder_token_id) == 1
    ):
        start = expected.index(expanded_placeholder_token_id)
        width = len(actual) - len(expected) + 1
        if (
            width > 1
            and actual[:start] == expected[:start]
            and all(
                token == expanded_placeholder_token_id
                for token in actual[start : start + width]
            )
            and actual[start + width :] == expected[start + 1 :]
        ):
            return
    actual_length = None if actual is None else len(actual)
    raise ValueError(
        "vLLM processed prompt differs from the learner prompt: "
        f"expected_length={len(expected)}, actual_length={actual_length}. "
        "Refusing to train on a different prompt."
    )


def format_prompt_for_vllm_generation(
    data: BatchedDataDict[GenerationDatumSpec], sample_idx: Optional[int] = None
) -> list[dict[str, Any]]:
    """Format a list of prompts for vllm generation (which requires a specific format for its own `generate` method).

    See https://docs.vllm.ai/en/v0.9.1/features/multimodal_inputs.html for prompt format for multimodal inputs.
    """
    # Prepare prompts for vLLM (removing padding)
    prompts = []

    input_ids = data["input_ids"]
    batch_size = input_ids.shape[0]
    input_lengths = data["input_lengths"]

    # if sample_idx is None, return list of all prompts for the entire batch
    # else, return the prompt for the single sample specified by sample_idx
    return_all = sample_idx is None
    if sample_idx is None:
        start_idx = 0
        end_idx = batch_size
    else:
        start_idx = sample_idx
        end_idx = sample_idx + 1

    def _get_regular_prompt(index: int):
        valid_length = input_lengths[index].item()
        valid_ids = (
            input_ids[index, :valid_length]
            if valid_length > 0
            else input_ids[index, :0]
        )
        token_ids = valid_ids.tolist()
        return {"prompt_token_ids": token_ids}

    content_rows = data.get(VLLM_CONTENT_KEY)
    multi_modal_rows = data.get(VLLM_MULTI_MODAL_DATA_KEY)

    def _get_multi_modal_data(index: int) -> dict[str, Any]:
        row = multi_modal_rows[index] if multi_modal_rows is not None else None
        if not row:
            return {}
        return {
            modality: value
            for modality, value in row.items()
            if value is not None
            and (not isinstance(value, (list, tuple)) or len(value) > 0)
        }

    # vLLM-ready content and modality data share this formatter path.
    if content_rows is not None or multi_modal_rows is not None:
        # VLM generation using content and multi_modal_data
        for i in range(start_idx, end_idx):
            msg = content_rows[i] if content_rows is not None else None
            multi_modal_data = _get_multi_modal_data(i)
            if not multi_modal_data:
                prompts.append(_get_regular_prompt(i))
                continue
            # Later native turns clear the initial content to avoid replaying
            # a stale prompt, sending updated token IDs with the same media.
            # vLLM may re-expand image placeholders on that path; the worker's
            # prompt validation rejects any resulting token-ID mismatch.
            prompt_dict = {"prompt": msg} if msg is not None else _get_regular_prompt(i)
            prompt_dict["multi_modal_data"] = multi_modal_data
            prompts.append(prompt_dict)
    else:
        # Regular LLM generation using token_ids (pre-tokenized).
        # Note: eval.py uses raw prompt strings instead of token IDs because its
        # collate function produces message_log dicts, not tokenized tensors.
        # Both are valid vLLM input formats but may tokenize slightly differently.
        for i in range(start_idx, end_idx):
            # Use input_lengths to get only valid tokens (not padding)
            prompts.append(_get_regular_prompt(i))

    return prompts if return_all else prompts[0]


def pad_and_align_routed_expert_indices(
    request_output: Any,
    completion_output: Any,
    *,
    valid_length: int,
    padded_length: int,
    device: torch.device,
    require_complete_routed_experts: bool = False,
    allow_missing_routed_experts_fallback: bool = True,
    return_stats: bool = False,
    routed_experts_dtype: torch.dtype = ROUTED_EXPERTS_FALLBACK_DTYPE,
) -> Optional[torch.Tensor] | tuple[Optional[torch.Tensor], dict[str, int]]:
    """Return full-sequence-aligned routed experts as ``[S, L, topk]`` in ``routed_experts_dtype``."""
    routed = getattr(completion_output, "routed_experts", None)
    prompt_routed = getattr(request_output, "prompt_routed_experts", None)

    if prompt_routed is not None:
        prompt_routed = _as_routed_experts_tensor(
            prompt_routed, device=device, dtype=routed_experts_dtype
        )
    if routed is not None:
        routed = _as_routed_experts_tensor(
            routed, device=device, dtype=routed_experts_dtype
        )

    if prompt_routed is not None and routed is not None:
        routed = torch.cat((prompt_routed, routed), dim=0)
    elif prompt_routed is not None:
        routed = prompt_routed

    expected_routes = min(max(valid_length - 1, 0), padded_length)
    stats = {
        "actual_routes": 0,
        "expected_routes": expected_routes,
        "missing_routes": 0,
        "surplus_routes": 0,
    }

    if routed is None:
        return (None, stats) if return_stats else None
    if routed.dim() != 3:
        raise ValueError(
            "vLLM routed_experts must have shape [tokens, num_moe_layers, topk], "
            f"got {tuple(routed.shape)}"
        )

    stats["actual_routes"] = int(routed.shape[0])
    stats["missing_routes"] = max(expected_routes - int(routed.shape[0]), 0)
    stats["surplus_routes"] = max(int(routed.shape[0]) - (expected_routes + 1), 0)
    if (
        require_complete_routed_experts
        and stats["missing_routes"] > 0
        and not allow_missing_routed_experts_fallback
    ):
        # This has only been observed rarely with vLLM prefix caching plus
        # chunked prefill: a small number of samples can omit routed-expert
        # rows even though most requests are complete. Keep
        # tools/model_diagnostics/6.vllm_routed_experts_completeness.py as a
        # standalone reproducer for upstream vLLM bug reports.
        num_cached_tokens = getattr(request_output, "num_cached_tokens", None)
        raise ValueError(
            "vLLM returned incomplete routed_experts for router replay: "
            f"routes={routed.shape[0]}, expected_at_least={expected_routes}, "
            f"valid_length={valid_length}, padded_length={padded_length}, "
            f"num_cached_tokens={num_cached_tokens}. This usually means the "
            "generation backend did not return routed experts for every "
            "non-final token in the prompt+response sequence."
        )
    max_allowed_routes = expected_routes + 1
    if require_complete_routed_experts and routed.shape[0] > max_allowed_routes:
        num_cached_tokens = getattr(request_output, "num_cached_tokens", None)
        raise ValueError(
            "vLLM returned too many routed_experts routes for router replay: "
            f"routes={routed.shape[0]}, expected={expected_routes}, "
            f"max_allowed={max_allowed_routes}, valid_length={valid_length}, "
            f"padded_length={padded_length}, num_cached_tokens={num_cached_tokens}. "
            "Router replay allows at most one surplus final-token route."
        )

    full = torch.full(
        (padded_length, routed.shape[1], routed.shape[2]),
        R3_MISSING_ROUTE_SENTINEL,
        dtype=routed_experts_dtype,
        device=device,
    )
    routes_to_copy = min(expected_routes, routed.shape[0])
    if routes_to_copy > 0:
        full[:routes_to_copy] = routed[:routes_to_copy].to(device=device)
    return (full, stats) if return_stats else full


def chat_routed_experts(
    final_request_output: Any,
    generation_details: Any,
    *,
    prompt_token_count: int,
    device: torch.device,
    logger: Any,
    routed_experts_dtype: torch.dtype,
    encode_for_wire: bool = True,
    routed_experts_prompt_start: int = 0,
) -> str | torch.Tensor:
    """The routes the chat endpoint attaches to one choice.

    The wire envelope, or the tensor itself when ``encode_for_wire`` is False.
    ``routed_experts_prompt_start`` is the request's: the engine returned no
    route for the prompt tokens before it, so the routes start at that token.
    """
    generation_token_count = len(getattr(generation_details, "token_ids", []) or [])
    route_token_count = (
        prompt_token_count - routed_experts_prompt_start + generation_token_count
    )
    # return_stats=True returns the (routes, stats) pair.
    routed_experts, r3_stats = cast(
        tuple[Optional[torch.Tensor], dict[str, int]],
        pad_and_align_routed_expert_indices(
            final_request_output,
            generation_details,
            valid_length=route_token_count,
            padded_length=route_token_count,
            device=device,
            require_complete_routed_experts=True,
            return_stats=True,
            routed_experts_dtype=routed_experts_dtype,
        ),
    )
    if routed_experts is None:
        raise RuntimeError(
            "vLLM was asked to return routed experts for the "
            "OpenAI-compatible chat endpoint but the generation "
            "output did not include routed_experts."
        )
    if r3_stats["missing_routes"] > 0 and logger is not None:
        logger.warning(
            "R3 router replay fallback: vLLM returned incomplete "
            "routed_experts for chat choice_idx=%d, "
            "missing_token_routes=%d, actual_routes=%d, "
            "expected_routes=%d. Megatron will use its own router "
            "for those missing token routes.",
            generation_details.index,
            r3_stats["missing_routes"],
            r3_stats["actual_routes"],
            r3_stats["expected_routes"],
        )
    routed_experts = routed_experts.to(dtype=routed_experts_dtype)
    # Capture stages the native tensor before the response leaves this worker.
    if not encode_for_wire:
        return routed_experts
    # Keep routes opaque across Gym HTTP hops to avoid nested-list validation.
    return encode_routed_experts(routed_experts)


def attach_routed_experts_to_chat_response_choices(
    response: Any,
    final_request_output: Any,
    *,
    device: torch.device,
    logger: Any = None,
    routed_experts_dtype: torch.dtype = ROUTED_EXPERTS_FALLBACK_DTYPE,
    encode_for_wire: bool = True,
    routed_experts_prompt_start: int = 0,
) -> Any:
    """Attach aligned routes, retaining tensors for worker-local capture."""
    outputs_by_index = {
        output.index: output for output in getattr(final_request_output, "outputs", [])
    }
    prompt_token_count = len(
        getattr(final_request_output, "prompt_token_ids", []) or []
    )

    choices = list(getattr(response, "choices", []))
    attached_choice_indices = set()
    for choice in choices:
        generation_details = outputs_by_index.get(choice.index)
        if generation_details is None:
            continue
        attached_choice_indices.add(choice.index)
        choice.message.routed_experts = chat_routed_experts(
            final_request_output,
            generation_details,
            prompt_token_count=prompt_token_count,
            device=device,
            logger=logger,
            routed_experts_dtype=routed_experts_dtype,
            encode_for_wire=encode_for_wire,
            routed_experts_prompt_start=routed_experts_prompt_start,
        )

    if len(attached_choice_indices) != len(choices):
        missing_choice_indices = sorted(
            choice.index
            for choice in choices
            if choice.index not in attached_choice_indices
        )
        raise RuntimeError(
            "vLLM was asked to return routed experts for the "
            "OpenAI-compatible chat endpoint but response choices could not be "
            "matched to generation outputs: "
            f"missing_choice_indices={missing_choice_indices}."
        )

    return response


def attach_token_information_to_chat_response_choices(
    response: Any,
    final_request_output: Any,
) -> Any:
    """Attach engine-native token information to OpenAI chat response choices."""
    prompt_token_ids = getattr(final_request_output, "prompt_token_ids", None)
    if prompt_token_ids is None:
        raise RuntimeError(
            "vLLM was asked to return token information for the "
            "OpenAI-compatible chat endpoint but the final request output did "
            "not include prompt_token_ids."
        )

    generation_outputs = list(getattr(final_request_output, "outputs", []))
    generation_output_indices = [output.index for output in generation_outputs]
    outputs_by_index = {output.index: output for output in generation_outputs}
    if len(outputs_by_index) != len(generation_outputs):
        raise RuntimeError(
            "vLLM returned duplicate generation output indices while attaching "
            "token information to the OpenAI-compatible chat response."
        )

    choices = list(getattr(response, "choices", []))
    choice_indices = [choice.index for choice in choices]
    if len(set(choice_indices)) != len(choice_indices):
        raise RuntimeError(
            "vLLM returned duplicate response choice indices while attaching "
            "token information to the OpenAI-compatible chat response."
        )

    choice_index_set = set(choice_indices)
    output_index_set = set(generation_output_indices)
    missing_choice_indices = sorted(choice_index_set - output_index_set)
    unexpected_output_indices = sorted(output_index_set - choice_index_set)
    if missing_choice_indices or unexpected_output_indices:
        raise RuntimeError(
            "vLLM was asked to return token information for the "
            "OpenAI-compatible chat endpoint but response choices could not be "
            "matched to generation outputs: "
            f"missing_choice_indices={missing_choice_indices}, "
            f"unexpected_output_indices={unexpected_output_indices}."
        )

    for choice in choices:
        generation_token_ids, generation_log_probs = chat_generation_tokens(
            outputs_by_index[choice.index]
        )
        choice.message.prompt_token_ids = list(prompt_token_ids)
        choice.message.generation_token_ids = generation_token_ids
        choice.message.generation_log_probs = generation_log_probs

    return response


def chat_generation_tokens(generation_details: Any) -> tuple[list[int], list[float]]:
    """One choice's generated token IDs and their sampled-token log probabilities.

    As the chat endpoint reports them in ``generation_token_ids`` and
    ``generation_log_probs``: each log probability is floored at
    ``VLLM_LOGPROB_FLOOR``.
    """
    choice_index = generation_details.index
    output_token_ids = getattr(generation_details, "token_ids", None)
    if output_token_ids is None:
        raise RuntimeError(
            "vLLM was asked to return token information for the "
            "OpenAI-compatible chat endpoint but generation output "
            f"choice_idx={choice_index} did not include token_ids."
        )
    generation_token_ids = list(output_token_ids)

    generation_logprob_details = getattr(generation_details, "logprobs", None)
    if generation_logprob_details is None:
        if generation_token_ids:
            raise RuntimeError(
                "vLLM was asked to return token information for the "
                "OpenAI-compatible chat endpoint but generation output "
                f"choice_idx={choice_index} did not include logprobs."
            )
        return generation_token_ids, []
    if len(generation_token_ids) != len(generation_logprob_details):
        raise RuntimeError(
            "vLLM returned mismatched generation token IDs and log "
            "probabilities for the OpenAI-compatible chat endpoint: "
            f"choice_idx={choice_index}, "
            f"token_count={len(generation_token_ids)}, "
            f"logprob_count={len(generation_logprob_details)}."
        )
    return generation_token_ids, extract_generation_logprobs(
        generation_token_ids,
        generation_logprob_details,
        start=0,
        where=f"choice_idx={choice_index}, ",
    )


def attach_sampler_topk_logprobs_to_chat_response_choices(
    response: Any,
    final_request_output: Any,
    *,
    top_k: int,
) -> Any:
    """Attach each generated position's ``top_k`` engine log-probs to the choice messages.

    The engine reports the sampled token plus the top ``top_k`` candidates per
    position, each with its rank; the ``top_k`` lowest ranks are the sampler's
    head. Sets ``sampler_topk_token_ids`` (int32) and ``sampler_topk_logprobs``
    (float32), both ``[generated_len, top_k]``, next to the fields attached by
    ``attach_token_information_to_chat_response_choices``, which already
    matched choices to generation outputs.
    """
    outputs_by_index = {
        output.index: output for output in getattr(final_request_output, "outputs", [])
    }
    for choice in getattr(response, "choices", []):
        output = outputs_by_index[choice.index]
        # vLLM stores sample logprobs as a list of per-position dicts, or as
        # FlatLogprobs when the request set flat_logprobs.
        extract = (
            extract_score_centering_samples
            if output.logprobs is None or isinstance(output.logprobs, list)
            else extract_flat_score_centering_samples
        )
        (
            choice.message.sampler_topk_token_ids,
            choice.message.sampler_topk_logprobs,
        ) = extract(output, num_candidates=top_k)

    return response


def model_dump_chat_response_with_dynamic_message_fields(
    response: Any,
) -> dict[str, Any]:
    """Dump a vLLM OpenAI chat response while preserving dynamic message fields."""
    response_dict = response.model_dump()
    for choice, choice_dict in zip(
        getattr(response, "choices", []), response_dict.get("choices", [])
    ):
        message = getattr(choice, "message", None)
        for field_name in (
            "routed_experts",
            "prompt_token_ids",
            "generation_token_ids",
            "generation_log_probs",
            "sampler_topk_token_ids",
            "sampler_topk_logprobs",
        ):
            field_value = getattr(message, field_name, None)
            if field_value is not None:
                choice_dict.setdefault("message", {})[field_name] = field_value
    return response_dict


# --- vLLM engine counters -------------------------------------------------
#
# Workers hand the driver a flat ``{str: float | list[float]}`` dict, which is
# all the aggregation below needs (it only ever sums). vLLM's reader, though,
# reports labelled series as several objects sharing one ``name``, and
# histograms as a ``count``/``sum``/``buckets`` triple with no scalar at all.
# Both are folded into that flat shape by encoding the extra dimension in the
# key, so a plain sum across workers still gives the right fleet total.
COUNTER_KEY_SEP = "|"
HISTOGRAM_SUM_PART = "sum"
HISTOGRAM_COUNT_PART = "count"

# Metric names kept from a worker's snapshot. The snapshot carries every series
# vLLM exposes (~40), and forwarding all of them would put unbounded,
# version-dependent cardinality on the step metrics.
#
# Matched exactly, not by prefix: vLLM ships close siblings of these names
# (``vllm:prompt_tokens_by_source``, ``vllm:prompt_tokens_cached``) that a
# prefix test would pull in as extra per-step payload nothing here reads.
_KEPT_COUNTER_NAMES: tuple[str, ...] = (
    PROMPT_TOKEN_COUNTERS
    + GENERATION_TOKEN_COUNTERS
    + PROMPT_LENGTH_HISTOGRAMS
    + GENERATION_LENGTH_HISTOGRAMS
    + REQUEST_SUCCESS_COUNTERS
    + PREFIX_CACHE_QUERY_COUNTERS
    + PREFIX_CACHE_HIT_COUNTERS
    + PREEMPTION_COUNTERS
)


def encode_counter_key(name: str, part: str) -> str:
    """Encode a histogram component or a label into a flat counter key."""
    return f"{name}{COUNTER_KEY_SEP}{part}"


def _is_kept(metric_name: str) -> bool:
    """Whether a snapshot key belongs to a family the driver consumes."""
    base = metric_name.split(COUNTER_KEY_SEP, 1)[0]
    return "spec_decode" in base or base in _KEPT_COUNTER_NAMES


def aggregate_spec_decode_counters(
    worker_metrics: list[dict[str, float | list[float]]],
) -> dict[str | tuple[str, int], float]:
    """Aggregate vLLM engine counters from multiple workers.

    Combines the metrics collected from DP leader workers into a single
    aggregated counter dictionary. Retains the spec-decode family and the engine
    series listed above; everything else in the snapshot is dropped.

    Args:
        worker_metrics: List of metric dictionaries from each worker.
            Each dict maps metric names to float values or lists of floats
            (for per-position metrics).

    Returns:
        Dictionary mapping metric names to their aggregated float values.
        Per-position metrics use (name, position) tuples as keys.

    Example:
        >>> metrics_from_workers = policy_generation.get_metrics()
        >>> counters = aggregate_spec_decode_counters(metrics_from_workers)
        >>> print(counters.get("vllm:spec_decode_num_drafts", 0))
        1234.0
    """
    counters: dict[str | tuple[str, int], float] = defaultdict(float)

    for report in worker_metrics:
        for metric_name, value in report.items():
            if not _is_kept(metric_name):
                continue
            if isinstance(value, list):
                # Per-position metrics (e.g., acceptance counts at each draft position)
                for position, pos_value in enumerate(value, 1):
                    counters[metric_name, position] += pos_value
            else:
                counters[metric_name] += value

    return dict(counters)


def _first_delta(
    delta: dict[str | tuple[str, int], float],
    candidates: tuple[str, ...],
    part: Optional[str] = None,
) -> Optional[float]:
    """Return the delta for the first candidate name present, else ``None``."""
    for name in candidates:
        key = encode_counter_key(name, part) if part is not None else name
        if key in delta:
            return delta[key]
    return None


def _mean_from_histogram(
    delta: dict[str | tuple[str, int], float], candidates: tuple[str, ...]
) -> Optional[float]:
    """Mean of a histogram over the step, from its ``sum``/``count`` delta.

    Exact rather than bucket-interpolated: vLLM tracks both, so the mean needs no
    approximation. ``None`` when the engine served no request in the step, which
    is a real state (a step spent entirely in training) and not a zero-length
    sequence.
    """
    total = _first_delta(delta, candidates, HISTOGRAM_SUM_PART)
    count = _first_delta(delta, candidates, HISTOGRAM_COUNT_PART)
    if total is None or count is None or count <= 0:
        return None
    return total / count


def compute_engine_step_metrics(
    start_counters: dict[str | tuple[str, int], float],
    end_counters: dict[str | tuple[str, int], float],
) -> dict[str, float]:
    """Compute per-step vLLM engine token, length, outcome, prefix-cache and preemption metrics.

    These are the engine's own accounting, which is why they are worth carrying
    even though the driver already derives token counts from the tensors a
    ``generate()`` call returns: sequence-length distributions and aborted
    requests leave no trace in the returned tensors at all.

    Args:
        start_counters: Counter snapshot taken before generation.
        end_counters: Counter snapshot taken after generation.

    Returns:
        Metrics for logging, keyed with a ``vllm/`` prefix. Absent series are
        omitted rather than reported as zero, so a vLLM release that renames one
        leaves a gap in the dashboard instead of a plausible-looking zero.
    """
    # Drop series that went backwards: an engine restart reset its counters.
    delta = {
        k: end - start_counters.get(k, 0.0)
        for k, end in end_counters.items()
        if end >= start_counters.get(k, 0.0)
    }

    metrics: dict[str, float] = {}

    prompt_tokens = _first_delta(delta, PROMPT_TOKEN_COUNTERS)
    if prompt_tokens is not None:
        metrics[PROMPT_TOKENS_KEY] = prompt_tokens
    generation_tokens = _first_delta(delta, GENERATION_TOKEN_COUNTERS)
    if generation_tokens is not None:
        metrics[GENERATION_TOKENS_KEY] = generation_tokens

    prompt_length = _mean_from_histogram(delta, PROMPT_LENGTH_HISTOGRAMS)
    if prompt_length is not None:
        metrics[PROMPT_LENGTH_MEAN_KEY] = prompt_length
    generation_length = _mean_from_histogram(delta, GENERATION_LENGTH_HISTOGRAMS)
    if generation_length is not None:
        metrics[GENERATION_LENGTH_MEAN_KEY] = generation_length

    ok, failed, saw_any = 0.0, 0.0, False
    for name in REQUEST_SUCCESS_COUNTERS:
        prefix = encode_counter_key(name, f"{FINISHED_REASON_LABEL}=")
        for key, value in delta.items():
            if not isinstance(key, str) or not key.startswith(prefix):
                continue
            saw_any = True
            reason = key[len(prefix) :]
            if reason in OK_FINISH_REASONS:
                ok += value
            else:
                failed += value
        if saw_any:
            break
    if saw_any:
        metrics[GENERATIONS_OK_KEY] = ok
        metrics[GENERATIONS_FAILED_KEY] = failed

    prefix_cache_queries = _first_delta(delta, PREFIX_CACHE_QUERY_COUNTERS)
    if prefix_cache_queries is not None:
        metrics[PREFIX_CACHE_QUERIES_KEY] = prefix_cache_queries
    prefix_cache_hits = _first_delta(delta, PREFIX_CACHE_HIT_COUNTERS)
    if prefix_cache_hits is not None:
        metrics[PREFIX_CACHE_HITS_KEY] = prefix_cache_hits
    # No queries is "no data", not a 0% hit rate. Hits above queries means a
    # restart dropped part of one series but not the other, so the pair is unusable.
    if (
        prefix_cache_queries
        and prefix_cache_hits is not None
        and prefix_cache_hits <= prefix_cache_queries
    ):
        metrics[PREFIX_CACHE_HIT_RATE_KEY] = prefix_cache_hits / prefix_cache_queries
    preemptions = _first_delta(delta, PREEMPTION_COUNTERS)
    if preemptions is not None:
        metrics[PREEMPTIONS_KEY] = preemptions

    return metrics


def compute_spec_decode_metrics(
    start_counters: dict[str | tuple[str, int], float],
    end_counters: dict[str | tuple[str, int], float],
) -> dict[str, float]:
    """Compute delta and derived metrics for speculative decoding.

    Calculates the difference between two counter snapshots and derives
    acceptance rate and acceptance length metrics for logging.

    Args:
        start_counters: Counter snapshot taken before generation.
        end_counters: Counter snapshot taken after generation.

    Returns:
        Dictionary of metrics suitable for logging to wandb/tensorboard.
        Keys are prefixed with "vllm/" for namespace consistency.
        Includes:
            - vllm/spec_num_drafts: Total number of draft batches
            - vllm/spec_num_draft_tokens: Total draft tokens generated
            - vllm/spec_num_accepted_tokens: Total tokens accepted
            - vllm/spec_acceptance_length: Average accepted tokens per draft + 1
            - vllm/spec_acceptance_rate: Ratio of accepted to draft tokens
            - vllm/{metric}-{position}: Per-position acceptance counts
            - vllm/spec_acceptance_rate-pos-{position}: Per-position acceptance rates
    """
    keys = set(start_counters) | set(end_counters)
    delta = {k: end_counters.get(k, 0.0) - start_counters.get(k, 0.0) for k in keys}

    num_drafts = delta.get("vllm:spec_decode_num_drafts", 0.0)
    num_draft_tokens = delta.get("vllm:spec_decode_num_draft_tokens", 0.0)
    num_accepted_tokens = delta.get("vllm:spec_decode_num_accepted_tokens", 0.0)

    # acceptance_length = 1 + (accepted / drafts) represents average tokens
    # generated per draft batch (1 target model token + accepted draft tokens)
    acceptance_length = (
        1.0 + (num_accepted_tokens / num_drafts) if num_drafts > 0 else 1.0
    )
    acceptance_rate = (
        num_accepted_tokens / num_draft_tokens if num_draft_tokens > 0 else 0.0
    )

    spec_metrics: dict[str, float] = {
        "vllm/spec_num_drafts": num_drafts,
        "vllm/spec_num_draft_tokens": num_draft_tokens,
        "vllm/spec_num_accepted_tokens": num_accepted_tokens,
        "vllm/spec_acceptance_length": acceptance_length,
        "vllm/spec_acceptance_rate": acceptance_rate,
    }

    # Add per-position metrics for detailed analysis
    for key, value in delta.items():
        if isinstance(key, tuple):
            metric_name, position = key
            spec_metrics[f"vllm/{metric_name}-{position}"] = value
            if num_drafts > 0:
                spec_metrics[f"vllm/spec_acceptance_rate-pos-{position}"] = (
                    value / num_drafts
                )

    return spec_metrics


# TODO: Replace this hard-coded map with a generic plugin-registration
# hook on ``VllmGeneration`` (e.g. a ``worker_cls_overrides`` registry populated
# by ``nemo_rl.modelopt`` on import) so core has no knowledge of ModelOpt-specific
# worker classes.
GENERATION_WORKER_OVERRIDES = {
    "nemo_rl.models.generation.vllm.vllm_worker.VllmGenerationWorker": "nemo_rl.modelopt.models.generation.vllm_quant_worker.VllmQuantGenerationWorker",
    "nemo_rl.models.generation.vllm.vllm_worker_async.VllmAsyncGenerationWorker": "nemo_rl.modelopt.models.generation.vllm_quant_worker.VllmQuantAsyncGenerationWorker",
}


def resolve_generation_worker_cls(default_cls: str, config: VllmConfig) -> str:
    """Resolve the configured generation worker without importing ModelOpt."""
    return resolve_worker_cls(
        default_cls,
        config,
        quantized_cls=(
            GENERATION_WORKER_OVERRIDES[default_cls]
            if config.get("quant_cfg") is not None or config.get("real_quant")
            else None
        ),
    )
