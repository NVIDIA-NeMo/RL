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

"""Lightweight ModelOpt helpers shared by Megatron and vLLM workers."""

from __future__ import annotations

import copy
from typing import TYPE_CHECKING, Any, cast

if TYPE_CHECKING:
    from nemo_rl.models.generation.vllm.config import VllmConfig
    from nemo_rl.models.policy import PolicyConfig

MODELOPT_REAL_QUANT_REFIT_TIMEOUT_MS = 600_000


def modelopt_kv_cache_format(config: dict[str, Any]) -> str | None:
    """Read the symmetric KV format from canonical ModelOpt metadata.

    The input is what ModelOpt's ``build_hf_quantization_config`` exports;
    ``test_policy_export_selects_native_kv_dtype`` checks that contract.
    """
    # ModelOpt writes kv_cache_quant_algo instead of kv_cache_scheme for per-layer
    # formats; reading only the scheme would silently fall back to a BF16 cache.
    if (algo := config.get("kv_cache_quant_algo")) is not None:
        raise NotImplementedError(
            "ModelOpt real-quant refit does not yet support per-layer KV-cache formats, "
            f"got kv_cache_quant_algo={algo!r}"
        )
    scheme = config.get("kv_cache_scheme")
    if scheme is None:
        return None
    if scheme == "NVFP4":
        return "NVFP4"
    if isinstance(scheme, dict) and (
        scheme.get("type") == "float"
        and scheme.get("num_bits") == 8
        and scheme.get("dynamic") is False
        and scheme.get("strategy") in (None, "tensor")
    ):
        return "FP8"
    raise ValueError(
        "ModelOpt real-quant refit supports symmetric per-tensor FP8 or NVFP4 KV caches, "
        f"got kv_cache_scheme={scheme!r}"
    )


def validate_real_quant_policy_config(policy_config: PolicyConfig) -> None:
    """Reject unsupported real-quant combinations before any worker is allocated."""
    if not (
        "megatron_cfg" in policy_config and policy_config["megatron_cfg"]["enabled"]
    ):
        raise ValueError(
            "policy.generation.real_quant=true requires "
            "policy.megatron_cfg.enabled=true; DTensor real-quant export is unsupported"
        )
    if not policy_config.get("quant_cfg"):
        raise ValueError(
            "policy.quant_cfg must be set when policy.generation.real_quant=true"
        )
    generation_config = cast("VllmConfig", policy_config["generation"])
    if generation_config.get("quant_cfg") is not None:
        raise ValueError(
            "policy.generation.quant_cfg must be null when "
            "policy.generation.real_quant=true; policy.quant_cfg alone selects "
            "the rollout format"
        )
    vllm_cfg = generation_config["vllm_cfg"]
    vllm_kwargs = generation_config.get("vllm_kwargs") or {}
    speculative_config = vllm_kwargs.get("speculative_config") or {}
    if speculative_config.get("num_speculative_tokens", 0):
        raise ValueError(
            "policy.generation.real_quant=true does not support speculative "
            "decoding: native real-quant refit never refits the drafter"
        )
    if vllm_cfg["kv_cache_dtype"] != "auto":
        raise ValueError(
            "policy.generation.real_quant=true requires "
            "generation.vllm_cfg.kv_cache_dtype=auto"
        )
    if vllm_cfg.get("precision") == "fp8":
        raise ValueError(
            "policy.generation.real_quant=true cannot use "
            "generation.vllm_cfg.precision=fp8; the policy-produced "
            "quantization_config is the only quantization source"
        )
    if generation_config.get("refit_transport") is not None:
        raise ValueError(
            "policy.generation.real_quant=true requires the default CUDA-IPC or "
            "collective refit; generation.refit_transport must be null"
        )
    if vllm_cfg.get("load_format", "dummy") != "dummy":
        raise ValueError(
            "policy.generation.real_quant=true requires "
            "generation.vllm_cfg.load_format=dummy"
        )


def prepare_real_quant_generation_config(
    generation_config: VllmConfig, quantization_config: dict[str, Any]
) -> None:
    """Inject the policy-produced canonical ModelOpt config into vLLM config."""
    hf_overrides = generation_config.setdefault("vllm_kwargs", {}).setdefault(
        "hf_overrides", {}
    )
    existing = hf_overrides.get("quantization_config")
    if existing is not None and existing != quantization_config:
        raise ValueError(
            "generation.vllm_kwargs.hf_overrides.quantization_config conflicts "
            "with the policy-produced ModelOpt config"
        )
    hf_overrides["quantization_config"] = copy.deepcopy(quantization_config)


def resolve_quant_cfg(quant_cfg: str) -> dict[str, Any]:
    """Resolve a quantization config string into a dict consumable by ``mtq.quantize``.

    Resolution order:

    1. Built-in ModelOpt config constant exposed on ``modelopt.torch.quantization``
       (e.g. ``"NVFP4_DEFAULT_CFG"``, ``"FP8_DEFAULT_CFG"``).
    2. A ModelOpt PTQ recipe — either the name of a built-in recipe shipped under
       ``modelopt_recipes/`` (e.g. ``"general/ptq/nvfp4_default-fp8_kv"``; the
       ``.yml`` / ``.yaml`` suffix is optional) or the path to a user-authored
       YAML recipe. Resolution is performed by ``modelopt.recipe.load_config``,
       which searches the filesystem first and then the built-in recipe library.
       For Ray/container workers, use an absolute path for user-authored recipe
       files; NeMo-RL repo-relative recipe paths are not resolved here.

    YAML recipes are expected to follow the standard ModelOpt PTQ recipe layout
    with a top-level ``quantize:`` section in the ``{"quant_cfg": [...],
    "algorithm": ...}`` shape that ``mtq.quantize`` expects. A bare
    ``{"quant_cfg": [...], "algorithm": ...}`` document (without a wrapping
    ``quantize:`` key) is also accepted for convenience. If ``algorithm`` is
    omitted, it defaults to ``"max"`` so ModelOpt's calibration helpers see the
    same normalized config as ``mtq.quantize``. The extracted dict — not the full
    recipe — is returned.

    See ``modelopt_recipes/general/ptq/`` in the NVIDIA/Model-Optimizer repo
    (https://github.com/NVIDIA/Model-Optimizer) for the canonical format and
    ``examples/modelopt/quant_configs/`` for a user-authored example.
    """
    import modelopt.torch.quantization as mtq
    from modelopt.recipe import load_config

    def _normalize_mtq_cfg(config: dict[str, Any]) -> dict[str, Any]:
        if not isinstance(config, dict):
            raise ValueError(
                f"Quantization recipe '{quant_cfg}' must resolve to a dict."
            )
        mtq_cfg = config.get("quantize", config)
        if not isinstance(mtq_cfg, dict) or "quant_cfg" not in mtq_cfg:
            raise ValueError(
                f"Quantization recipe '{quant_cfg}' must contain a 'quant_cfg' "
                f"entry (optionally nested under a top-level 'quantize:' section)."
            )
        if "algorithm" not in mtq_cfg:
            mtq_cfg = {**mtq_cfg, "algorithm": "max"}
        return mtq_cfg

    builtin = getattr(mtq, quant_cfg, None)
    if builtin is not None:
        return _normalize_mtq_cfg(builtin)

    try:
        loaded = load_config(quant_cfg)
    except (ValueError, FileNotFoundError) as e:
        raise ValueError(
            f"Unknown quant_cfg '{quant_cfg}'. Must be either a built-in "
            f"ModelOpt config name (e.g. 'NVFP4_DEFAULT_CFG'), a built-in "
            f"ModelOpt PTQ recipe name (e.g. "
            f"'general/ptq/nvfp4_default-fp8_kv'), or an absolute path to a "
            f"YAML quantization recipe."
        ) from e

    return _normalize_mtq_cfg(loaded)
