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
    is_async_grpo_enabled,
    is_async_ppo_enabled,
    uses_async_rollouts,
)
from nemo_rl.modelopt.utils import validate_real_quant_policy_config

if TYPE_CHECKING:
    from nemo_rl.models.generation.interfaces import GenerationConfig
    from nemo_rl.models.generation.megatron.config import MCoreGenerationConfig
    from nemo_rl.models.generation.vllm.config import VllmConfig


def _check_vllm(config: BaseModel, *, entrypoint: EntryPoint) -> None:
    """Check vLLM generation prerequisites."""
    generation = cast("VllmConfig", get_generation_config(config))
    if generation.get("vllm_cfg") is None:
        raise ValueError("vLLM generation requires generation.vllm_cfg.")

    # resolve config
    vllm = generation["vllm_cfg"]
    kv_cache_dtype = vllm.get("kv_cache_dtype", "auto")
    policy = get_policy_config(config)
    env = get_env_config(config)
    transport = generation.get("refit_transport")
    async_ppo_enabled = is_async_ppo_enabled(config, entrypoint=entrypoint)

    # async ppo generation
    if async_ppo_enabled and not uses_async_rollouts(config, generation):
        raise ValueError(
            "Async PPO with vLLM requires policy.generation.vllm_cfg.async_engine=true."
        )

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
        validate_real_quant_policy_config(policy)

    # turn priority
    if entrypoint in (
        EntryPoint.GRPO,
        EntryPoint.DISTILLATION,
        EntryPoint.SINGLE_CONTROLLER,
    ) and vllm.get("prioritize_later_turns"):
        if not env or not env.get("should_use_nemo_gym"):
            raise ValueError(
                "policy.generation.vllm_cfg.prioritize_later_turns requires NeMo-Gym rollouts (env.should_use_nemo_gym=true)."
            )

    # sparse refit
    if (
        entrypoint in (EntryPoint.GRPO, EntryPoint.SINGLE_CONTROLLER)
        and transport in VLLM_SPARSE_REFIT_TRANSPORTS
    ):
        # vllm.config imports config.constants before defining the refit helper
        from nemo_rl.models.generation.vllm.config import normalize_vllm_refit_config

        refit = normalize_vllm_refit_config(generation.copy())
        if transport == "vllm_s3_sparse" and refit is not None:
            bucket = refit.sparse.storage.s3_bucket
            if not bucket or not bucket.strip():
                raise ValueError(
                    "vllm_s3_sparse requires policy.generation.refit_cfg.sparse.storage.s3_bucket."
                )

        # The sync engine starts its own refit server; the async engine (also
        # turned on by Dynamo) serves the refit endpoints on its HTTP server.
        # NeMo-Gym setup turns the HTTP server on itself.
        if (
            (vllm.get("async_engine") or generation.get("dynamo"))
            and not vllm.get("expose_http_server")
            and not (env and env.get("should_use_nemo_gym"))
        ):
            raise ValueError(
                f"policy.generation.refit_transport={transport} with the async vLLM "
                "engine requires policy.generation.vllm_cfg.expose_http_server=true."
            )


def _check_megatron_generation(config: BaseModel, *, entrypoint: EntryPoint) -> None:
    """Check Megatron generation prerequisites."""
    generation = cast("MCoreGenerationConfig", get_generation_config(config))
    if generation.get("mcore_generation_config") is None:
        raise ValueError(
            "Megatron generation requires generation.mcore_generation_config."
        )

    # resolve config
    mcore = generation["mcore_generation_config"]
    async_grpo_enabled = is_async_grpo_enabled(config, entrypoint=entrypoint)

    # kv cache recomputation
    if async_grpo_enabled:
        recompute_kv_cache = (
            config.grpo.async_grpo.recompute_kv_cache_after_weight_updates
        )
        kv_cache_mode = mcore["kv_cache_management_mode"]
        if recompute_kv_cache != (kv_cache_mode == "recompute"):
            raise ValueError(
                "grpo.async_grpo.recompute_kv_cache_after_weight_updates="
                f"{recompute_kv_cache} conflicts with policy.generation."
                f"mcore_generation_config.kv_cache_management_mode={kv_cache_mode!r}: "
                "with policy.generation.backend='megatron' the two must agree. "
                "Either set the flag to true with kv_cache_management_mode="
                "'recompute', or leave the flag false with 'persist'/'offload'."
            )

    # megatron engine layouts
    if entrypoint in (EntryPoint.GRPO, EntryPoint.DISTILLATION) and not generation.get(
        "dynamo"
    ):
        # megatron generation imports PolicyConfig while policy imports config
        from nemo_rl.models.generation.megatron.dynamo_config import (
            reject_role_layouts_without_dynamo,
        )

        reject_role_layouts_without_dynamo(generation)


def _check_sglang(generation: GenerationConfig) -> None:
    """Check SGLang generation prerequisites."""
    if generation.get("sglang_cfg") is None:
        raise ValueError("SGLang generation requires generation.sglang_cfg.")


def _check_trtllm(generation: GenerationConfig) -> None:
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
    enable_nemo_gym = bool(env and env.get("should_use_nemo_gym"))
    disaggregation = generation.get("disaggregation")
    async_grpo_enabled = is_async_grpo_enabled(config, entrypoint=entrypoint)

    # dispatch checks
    if backend == "megatron":
        _check_megatron_generation(config, entrypoint=entrypoint)
    elif backend == "sglang":
        _check_sglang(generation)
    elif backend == "trtllm":
        _check_trtllm(generation)
    elif backend == "vllm":
        _check_vllm(config, entrypoint=entrypoint)

    # async grpo generation
    if (
        async_grpo_enabled
        and backend in ("vllm", "trtllm")
        and not uses_async_rollouts(config, generation)
    ):
        raise ValueError(
            "Async GRPO requires Megatron, or an async vLLM or TRT-LLM generation engine. Set async_engine=true."
        )

    # only NeMo-Gym reaches disaggregated frontends over HTTP
    if (
        entrypoint == EntryPoint.GRPO
        and disaggregation is not None
        and disaggregation.enabled
        and not enable_nemo_gym
    ):
        raise ValueError(
            "policy.generation.disaggregation.enabled requires NeMo-Gym rollouts (env.should_use_nemo_gym=true)."
        )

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
        and generation["colocated"]["enabled"]
    ):
        raise ValueError(
            "offload_policy_before_refit applies only to non-colocated refit."
        )
