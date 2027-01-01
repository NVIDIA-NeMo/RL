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
"""Shared configuration for per-token NVFP4 rollout."""

import re
import warnings
from collections.abc import Iterable, Mapping
from typing import Annotated, Any

from pydantic import AfterValidator, BaseModel, Field

NVFP4_PERTOKEN_ZMQ_TIMEOUT_MS = 600_000
# Keep driver-side boundary normalization aligned with the defaults on MCore's
# TransformerConfig.  The trainer later reads the effective values directly
# from its instantiated model config.
MCORE_DEFAULT_NUM_LAYERS_AT_START_IN_BF16 = 1
MCORE_DEFAULT_NUM_LAYERS_AT_END_IN_BF16 = 1
# Ordinary linears are BF16 by construction in NvFp4PerTokenConfig. Only
# semantic BF16 decoder-layer boundaries belong in ModelOpt's ignore list.
DEFAULT_NVFP4_PERTOKEN_IGNORE: list[str] = []

_FULL_EXPERT_LAYER_IGNORE_RE = re.compile(r"^\*\.layers\.(\d+)\.mlp\.experts\*$")
# vLLM module prefixes for a decoder layer's routed experts always carry the
# layer index as ``layers.<index>``; the container name below it differs per
# model family (``mlp.experts``, ``block_sparse_moe.experts``, ...).
_MODULE_LAYER_INDEX_RE = re.compile(r"(?:^|\.)layers\.(\d+)(?:\.|$)")


def boundary_layer_indices(patterns: Iterable[str]) -> set[int]:
    """Recover the decoder-layer indices encoded in boundary ignore patterns.

    Read the index rather than requiring the shape this module emits: vLLM
    rewrites each ``module_path*`` entry into ``module_path`` plus
    ``module_path.*`` before storing it on the quant config (its workaround for
    vllm-project/vllm#28072), so the runtime list no longer matches the pattern
    that was written. The exact user-facing shape is enforced separately by
    ``_require_full_expert_layer_ignores``.
    """
    indices: set[int] = set()
    for pattern in patterns:
        match = _MODULE_LAYER_INDEX_RE.search(pattern)
        if match is None:
            raise ValueError(
                "NVFP4 boundary verification requires expert-layer ignore "
                f"patterns; cannot read a layer index from {pattern!r}"
            )
        indices.add(int(match.group(1)))
    return indices


def module_layer_index(module_name: str) -> int:
    """Return the decoder-layer index for a routed-expert module path."""
    match = _MODULE_LAYER_INDEX_RE.search(module_name)
    if match is None:
        raise ValueError(
            "NVFP4 boundary verification requires a 'layers.<index>' segment in "
            f"the routed-expert module path, got {module_name!r}"
        )
    return int(match.group(1))


def _require_full_expert_layer_ignores(value: list[str]) -> list[str]:
    invalid = [
        pattern
        for pattern in value
        if _FULL_EXPERT_LAYER_IGNORE_RE.fullmatch(pattern) is None
    ]
    if invalid:
        raise ValueError(
            "additional_ignore may only exclude complete expert layers using "
            "'*.layers.<index>.mlp.experts*'; invalid patterns: "
            f"{invalid}"
        )
    return value


def resolve_boundary_ignore_patterns(
    *,
    num_hidden_layers: int,
    first_last_layers_bf16: bool,
    num_layers_at_start_in_bf16: int,
    num_layers_at_end_in_bf16: int,
    expected_additional_ignore: list[str] | None = None,
) -> list[str]:
    """Resolve semantic Megatron BF16 boundaries to rollout layer patterns.

    The Megatron boundary is the only source of truth for rollout precision.
    When ``expected_additional_ignore`` is supplied it is cross-checked against
    the derived set rather than establishing a boundary of its own, so a config
    that never reached driver-side normalization fails here instead of running
    with a rollout precision boundary the trainer does not share.
    """
    counts = (num_layers_at_start_in_bf16, num_layers_at_end_in_bf16)
    if any(
        isinstance(value, bool) or not isinstance(value, int) or value < 0
        for value in counts
    ):
        raise ValueError(
            "NVFP4 BF16 boundary layer counts must be non-negative integers"
        )
    if not isinstance(num_hidden_layers, int) or num_hidden_layers <= 0:
        raise ValueError(
            "NVFP4 BF16 boundary resolution requires num_hidden_layers > 0"
        )
    if not first_last_layers_bf16:
        # MCore keeps non-zero count defaults even while the feature is off.
        # They become effective only when first_last_layers_bf16 is enabled.
        indices: set[int] = set()
    else:
        if sum(counts) > num_hidden_layers:
            raise ValueError(
                "NVFP4 BF16 boundary counts exceed the model's decoder layer count"
            )
        indices = set(range(num_layers_at_start_in_bf16))
        indices.update(
            range(num_hidden_layers - num_layers_at_end_in_bf16, num_hidden_layers)
        )
    # The mlp.experts spelling only carries the decoder-layer index:
    # get_quant_method and _verify_boundary read the index, so other container
    # names (mixer.experts, block_sparse_moe.experts) need no change here.
    resolved = [f"*.layers.{index}.mlp.experts*" for index in sorted(indices)]

    if expected_additional_ignore is not None:
        _require_full_expert_layer_ignores(expected_additional_ignore)
        if set(expected_additional_ignore) != set(resolved):
            raise ValueError(
                "generation.nvfp4_pertoken_rollout.additional_ignore does not "
                "match the effective Megatron first/last BF16 layer boundary. "
                f"Expected {resolved}, got {expected_additional_ignore}. An "
                "empty value usually means normalize_nvfp4_pertoken_policy_config "
                "did not run for this entry point."
            )
    return resolved


class NvFp4PerTokenRolloutConfig(BaseModel, extra="forbid"):
    """User configuration for the constrained per-token NVFP4 rollout."""

    enabled: bool = False
    additional_ignore: Annotated[
        list[str], AfterValidator(_require_full_expert_layer_ignores)
    ] = Field(default_factory=list)

    def resolved_ignore(self) -> list[str]:
        return [*DEFAULT_NVFP4_PERTOKEN_IGNORE, *self.additional_ignore]


# Entry points with end-to-end coverage for vLLM per-token NVFP4 rollout.
# Every other entry point shares the same Megatron training worker and vLLM
# refit path, so the mode is expected to work there, but is unvalidated.
NVFP4_PERTOKEN_VALIDATED_ENTRY_POINTS = frozenset({"grpo", "single_controller"})


def parse_nvfp4_pertoken_rollout(
    config: Mapping[str, Any],
) -> NvFp4PerTokenRolloutConfig | None:
    """Parse the optional per-token rollout block under its strict schema."""
    raw = config.get("nvfp4_pertoken_rollout")
    if raw is None:
        return None
    parsed = NvFp4PerTokenRolloutConfig.model_validate(raw)
    return parsed if parsed.enabled else None


def normalize_nvfp4_pertoken_policy_config(
    policy_config: Mapping[str, Any],
    *,
    entry_point: str = "grpo",
) -> None:
    """Derive rollout BF16 exclusions from the policy's Megatron boundary.

    This runs on the driver before generation workers are created so trainer
    and rollout actors receive one normalized precision contract.

    ``entry_point`` names the calling algorithm so an unvalidated one warns
    instead of appearing supported; see
    ``NVFP4_PERTOKEN_VALIDATED_ENTRY_POINTS``.
    """
    generation_config = policy_config.get("generation") or {}
    backend = generation_config.get("backend")
    if backend not in ("vllm", "sglang"):
        return
    rollout = parse_nvfp4_pertoken_rollout(generation_config)
    if rollout is None:
        return
    if backend == "sglang":
        warnings.warn(
            "SGLang per-token NVFP4 rollout is experimental. Verify refit and "
            "CUDA graph replay on Blackwell before training.",
            UserWarning,
            stacklevel=2,
        )
    elif entry_point not in NVFP4_PERTOKEN_VALIDATED_ENTRY_POINTS:
        warnings.warn(
            "generation.nvfp4_pertoken_rollout has end-to-end coverage on "
            f"{sorted(NVFP4_PERTOKEN_VALIDATED_ENTRY_POINTS)} only. {entry_point} "
            "reuses the same Megatron training worker and vLLM refit path, so the "
            "mode is expected to work, but it has not been validated there.",
            UserWarning,
            stacklevel=2,
        )

    from transformers import AutoConfig

    model_name = policy_config.get("model_name")
    if not model_name:
        raise ValueError(
            "NVFP4 per-token boundary resolution requires policy.model_name"
        )
    # Inspect the same source metadata as the engine. SGLang opens the
    # checkpoint directly, so policy overrides could mask quantization.
    overrides = (
        (policy_config.get("hf_config_overrides") or {}) if backend == "vllm" else {}
    )
    hf_config = AutoConfig.from_pretrained(
        model_name, trust_remote_code=True, **overrides
    )
    text_config = getattr(hf_config, "text_config", None)
    num_hidden_layers = overrides.get("num_hidden_layers")
    if num_hidden_layers is None:
        num_hidden_layers = getattr(hf_config, "num_hidden_layers", None)
    if num_hidden_layers is None and text_config is not None:
        num_hidden_layers = getattr(text_config, "num_hidden_layers", None)
    if num_hidden_layers is None:
        raise ValueError(
            "NVFP4 per-token boundary resolution requires num_hidden_layers "
            "in the HF config"
        )

    megatron_cfg = policy_config.get("megatron_cfg") or {}
    first_last_layers_bf16 = bool(megatron_cfg.get("first_last_layers_bf16", False))
    num_start = int(
        megatron_cfg.get(
            "num_layers_at_start_in_bf16",
            MCORE_DEFAULT_NUM_LAYERS_AT_START_IN_BF16,
        )
        or 0
    )
    num_end = int(
        megatron_cfg.get(
            "num_layers_at_end_in_bf16",
            MCORE_DEFAULT_NUM_LAYERS_AT_END_IN_BF16,
        )
        or 0
    )
    raw_rollout = generation_config["nvfp4_pertoken_rollout"]
    # A user-written value is only cross-checked; the Megatron boundary below
    # is what the rollout ends up using.
    expected_ignore = (
        rollout.additional_ignore
        if "additional_ignore" in rollout.model_fields_set
        else None
    )
    resolved = resolve_boundary_ignore_patterns(
        num_hidden_layers=int(num_hidden_layers),
        first_last_layers_bf16=first_last_layers_bf16,
        num_layers_at_start_in_bf16=num_start,
        num_layers_at_end_in_bf16=num_end,
        expected_additional_ignore=expected_ignore,
    )
    if backend == "sglang":
        _validate_sglang_nvfp4_model(
            hf_config,
            num_hidden_layers=int(num_hidden_layers),
            ignored_layers=boundary_layer_indices(resolved),
            tp_size=generation_config["sglang_cfg"]["tp_size"],
        )
    if isinstance(raw_rollout, NvFp4PerTokenRolloutConfig):
        raw_rollout.additional_ignore = resolved
    else:
        raw_rollout["additional_ignore"] = resolved
    print(
        "[nvfp4_pertoken] derived rollout BF16 decoder layers from Megatron: "
        f"{resolved}",
        flush=True,
    )


def validate_nvfp4_pertoken_model(hf_config: Any) -> None:
    """Reject dense checkpoints before constructing the rollout engine."""
    from nemo_rl.models.generation.interfaces import get_num_routed_experts

    if get_num_routed_experts(hf_config) is None:
        architectures = getattr(hf_config, "architectures", []) or []
        raise ValueError(
            "generation.nvfp4_pertoken_rollout requires a model with routed "
            f"experts; no routed-expert count was found for {architectures or 'the HF config'}."
        )


def _validate_sglang_nvfp4_model(
    hf_config: Any, *, num_hidden_layers: int, ignored_layers: set[int], tp_size: int
) -> None:
    """Check that the source has at least one loadable, gated NVFP4 expert layer."""
    validate_nvfp4_pertoken_model(hf_config)
    text_config = getattr(hf_config, "text_config", None)
    for owner in (hf_config, text_config):
        for key in ("quantization_config", "compression_config"):
            if getattr(owner, key, None):
                raise ValueError(
                    "SGLang nvfp4_online requires a BF16 source checkpoint. "
                    f"The checkpoint declares {key}."
                )

    # Nemotron-H exports up and down only. The online loader waits for a
    # paired gate and up projection before it quantizes either one.
    expert = text_config if text_config is not None else hf_config
    if (
        getattr(expert, "model_type", None) == "nemotron_h"
        or getattr(expert, "hidden_act", None) == "relu2"
        or getattr(expert, "mlp_hidden_act", None) == "relu2"
        or getattr(expert, "is_gated", True) is False
    ):
        raise ValueError(
            "SGLang nvfp4_online requires gated routed experts with paired gate and up projections."
        )

    # FlashInfer shuffles W2 scale rows in groups of 128 and pads each
    # intermediate partition to 128. Refit must overwrite the entire layout.
    hidden_size = getattr(expert, "hidden_size", None)
    intermediate = getattr(expert, "moe_intermediate_size", None)
    if (
        tp_size <= 0
        or (intermediate and intermediate % (128 * tp_size))
        or (hidden_size and hidden_size % 128)
    ):
        raise ValueError(
            "SGLang nvfp4_online requires hidden_size divisible by 128 and "
            "moe_intermediate_size divisible by 128 * tp_size for unpadded refit. "
            f"Got hidden_size={hidden_size}, moe_intermediate_size={intermediate}, tp_size={tp_size}."
        )

    if not _routed_layer_indices(expert, num_hidden_layers) - ignored_layers:
        raise ValueError(
            "SGLang nvfp4_online has no routed expert layers outside the BF16 boundary. "
            "Reduce the Megatron BF16 boundary counts."
        )


def _routed_layer_indices(expert: Any, num_hidden_layers: int) -> set[int]:
    """Exclude dense layers when checking which experts can be quantized."""
    mlp_types = getattr(expert, "mlp_layer_types", None)
    if mlp_types is not None:
        if len(mlp_types) != num_hidden_layers:
            raise ValueError(
                f"Expected one mlp_layer_types entry per decoder layer, got "
                f"{len(mlp_types)} entries for {num_hidden_layers} layers."
            )
        return {i for i, kind in enumerate(mlp_types) if kind == "sparse"}

    dense_prefix = getattr(expert, "first_k_dense_replace", None) or 0
    dense_layers = set(getattr(expert, "mlp_only_layers", None) or ())
    # DeepSeek counts from layer zero, Qwen's sparse step from layer one.
    frequency = getattr(expert, "moe_layer_freq", 1)
    step = getattr(expert, "decoder_sparse_step", 1)
    if frequency <= 0 or step <= 0:
        raise ValueError(
            f"Expected positive layer intervals, got moe_layer_freq={frequency} "
            f"and decoder_sparse_step={step}."
        )
    return {
        i
        for i in range(num_hidden_layers)
        if i >= dense_prefix
        and i not in dense_layers
        and i % frequency == 0
        and (i + 1) % step == 0
    }
