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

from __future__ import annotations

from typing import TYPE_CHECKING, cast

from pydantic import BaseModel

from nemo_rl.config.constants import VLLM_SPARSE_REFIT_TRANSPORTS
from nemo_rl.config.interfaces import EntryPoint
from nemo_rl.config.utils import (
    get_env_config,
    get_generation_config,
    get_policy_config,
    is_megatron_enabled,
)

if TYPE_CHECKING:
    from nemo_rl.models.generation.interfaces import GenerationConfig
    from nemo_rl.models.generation.vllm.config import VllmConfig


def _check_vllm_generation(config: BaseModel, *, entrypoint: EntryPoint) -> None:
    """Check vLLM generation prerequisites."""
    generation = cast("VllmConfig", get_generation_config(config))
    if generation.get("vllm_cfg") is None:
        raise ValueError("vLLM generation requires generation.vllm_cfg.")

    if entrypoint not in (EntryPoint.GRPO, EntryPoint.PPO, EntryPoint.DISTILLATION):
        return

    # resolve config
    vllm = generation["vllm_cfg"]
    kv_cache_dtype = vllm.get("kv_cache_dtype", "auto")
    policy = get_policy_config(config)
    megatron = policy.get("megatron_cfg") if policy else None
    megatron_enabled = is_megatron_enabled(megatron)
    transport = generation.get("refit_transport")

    # grpo and ppo (legacy only)
    if entrypoint in (EntryPoint.GRPO, EntryPoint.PPO):
        # fp8 importance sampling
        if (
            vllm.get("precision") == "fp8"
            and not config.loss_fn.use_importance_sampling_correction
        ):
            raise ValueError(
                "vLLM FP8 generation requires loss_fn.use_importance_sampling_correction=true."
            )

        # fp8 kv cache
        if kv_cache_dtype.startswith("fp8") and vllm.get("precision") != "fp8":
            raise ValueError(
                f"kv_cache_dtype='{kv_cache_dtype}' requires precision='fp8'."
            )

    # real quantization
    if (
        entrypoint in (EntryPoint.GRPO, EntryPoint.DISTILLATION)
        and generation.get("real_quant")
        and policy is not None
    ):
        from nemo_rl.modelopt.utils import validate_real_quant_policy_config

        validate_real_quant_policy_config(policy)

    # remote sparse refit
    if entrypoint == EntryPoint.GRPO and transport in VLLM_SPARSE_REFIT_TRANSPORTS:
        from nemo_rl.models.generation.vllm.config import normalize_vllm_refit_config

        # transport requirements
        if (
            generation["colocated"]["enabled"]
            or not megatron_enabled
            or vllm.get("precision") == "fp8"
            or kv_cache_dtype.startswith("fp8")
            or generation.get("quant_cfg")
            or generation.get("real_quant")
        ):
            raise ValueError(
                f"{transport} requires a non-colocated Megatron policy, BF16/FP16 "
                "vLLM, and an unquantized rollout."
            )

        # sparse storage
        refit = normalize_vllm_refit_config(generation.copy())
        if transport == "vllm_s3_sparse" and refit is not None:
            bucket = refit.sparse.storage.s3_bucket
            if not bucket or not bucket.strip():
                raise ValueError(
                    "vllm_s3_sparse requires policy.generation.refit_cfg.sparse.storage.s3_bucket."
                )


def _check_megatron_generation(
    generation: GenerationConfig, *, entrypoint: EntryPoint
) -> None:
    """Check Megatron generation prerequisites."""
    if generation.get("mcore_generation_config") is None:
        raise ValueError(
            "Megatron generation requires generation.mcore_generation_config."
        )

    # megatron engine layouts
    if entrypoint in (EntryPoint.GRPO, EntryPoint.DISTILLATION) and not generation.get(
        "dynamo"
    ):
        from nemo_rl.models.generation.megatron.dynamo_config import (
            reject_role_layouts_without_dynamo,
        )

        reject_role_layouts_without_dynamo(generation)


def _check_trtllm_generation(generation: GenerationConfig) -> None:
    """Check TRT-LLM generation prerequisites."""
    if generation.get("trtllm_cfg") is None:
        raise ValueError("TRT-LLM generation requires generation.trtllm_cfg.")


def check_generation(config: BaseModel, *, entrypoint: EntryPoint) -> None:
    """Check generation settings and backend prerequisites."""
    generation = get_generation_config(config)
    if generation is None or not generation.get("backend"):
        if entrypoint == EntryPoint.EVAL:
            raise ValueError("generation.backend is required.")
        if entrypoint in (
            EntryPoint.GRPO,
            EntryPoint.PPO,
            EntryPoint.DISTILLATION,
            EntryPoint.SINGLE_CONTROLLER,
        ):
            raise ValueError("policy.generation.backend is required.")
        return

    # resolve config
    backend = generation["backend"]
    policy = get_policy_config(config)
    env = get_env_config(config)

    # dispatch checks
    if backend == "megatron":
        _check_megatron_generation(generation, entrypoint=entrypoint)
    elif backend == "trtllm":
        _check_trtllm_generation(generation)
    elif backend == "vllm":
        _check_vllm_generation(config, entrypoint=entrypoint)

    # nccl reshard refit
    if (
        entrypoint in (EntryPoint.GRPO, EntryPoint.SINGLE_CONTROLLER)
        and generation.get("refit_transport") == "nccl_reshard"
    ):
        from nemo_rl.weight_sync.nccl_reshard_utils import (
            check_nccl_reshard_refit_support,
        )

        check_nccl_reshard_refit_support(config)

    # offload before refit
    if (
        entrypoint
        in (
            EntryPoint.GRPO,
            EntryPoint.PPO,
            EntryPoint.DISTILLATION,
            EntryPoint.SINGLE_CONTROLLER,
        )
        and policy
        and policy.get("offload_policy_before_refit")
    ):
        # resolve config
        megatron_enabled = is_megatron_enabled(policy.get("megatron_cfg"))
        transport = generation.get("refit_transport")

        # policy backend
        if not megatron_enabled:
            raise ValueError(
                "offload_policy_before_refit requires the Megatron policy backend."
            )

        # colocation
        if generation["colocated"]["enabled"]:
            raise ValueError(
                "offload_policy_before_refit applies only to non-colocated refit."
            )

        # transport
        if backend not in ("megatron", "vllm", "trtllm") or (
            transport not in (None, "nccl_reshard")
            and not (backend == "megatron" and transport == "mcore")
        ):
            raise ValueError(
                "offload_policy_before_refit requires non-colocated vLLM or Megatron "
                "generation with a collective, mcore, or nccl_reshard refit transport, "
                "or non-colocated TensorRT-LLM generation with a collective or "
                "nccl_reshard refit transport."
            )

    # turn priority
    if entrypoint in (
        EntryPoint.GRPO,
        EntryPoint.DISTILLATION,
        EntryPoint.SINGLE_CONTROLLER,
    ) and (generation.get("vllm_cfg") or {}).get("prioritize_later_turns"):
        if not env or not env.get("should_use_nemo_gym"):
            raise ValueError(
                "policy.generation.vllm_cfg.prioritize_later_turns requires NeMo-Gym rollouts (env.should_use_nemo_gym=true)."
            )
