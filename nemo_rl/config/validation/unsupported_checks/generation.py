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

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, cast

from pydantic import BaseModel

from nemo_rl.config.constants import (
    DYNAMO_MCORE_REFIT_BACKENDS,
    DYNAMO_REFIT_TRANSPORTS,
    MTP_SPECULATIVE_METHODS,
    NATIVE_MXFP8_LINEAR_KERNELS,
    REFITTABLE_FP8_KV_CACHE_DTYPES,
    VLLM_SPARSE_REFIT_TRANSPORTS,
)
from nemo_rl.config.interfaces import EntryPoint
from nemo_rl.config.utils import (
    get_env_config,
    get_generation_config,
    get_policy_config,
    is_async_grpo_enabled,
    is_async_ppo_enabled,
    is_automodel_enabled,
    is_megatron_enabled,
    uses_async_rollouts,
)
from nemo_rl.config.validation.unsupported_checks.utils import (
    raise_unsupported_feature,
)
from nemo_rl.models.generation.disagg_layout import ROLES
from nemo_rl.models.generation.sglang.config import SGLangFaultToleranceConfig

if TYPE_CHECKING:
    from nemo_rl.algorithms.single_controller_utils.config import (
        MasterConfig as SingleControllerMasterConfig,
    )
    from nemo_rl.models.generation.interfaces import GenerationConfig
    from nemo_rl.models.generation.megatron.config import MCoreGenerationConfig
    from nemo_rl.models.generation.sglang.config import SGLangConfig
    from nemo_rl.models.generation.trtllm.config import TrtllmConfig
    from nemo_rl.models.generation.vllm.config import VllmConfig


def _check_vllm(config: BaseModel, *, entrypoint: EntryPoint) -> None:
    """Reject unsupported vLLM generation configurations."""
    # resolve config
    generation = cast("VllmConfig", get_generation_config(config))
    vllm = generation["vllm_cfg"]
    policy = get_policy_config(config)
    vllm_kwargs = generation.get("vllm_kwargs") or {}
    megatron = policy.get("megatron_cfg") if policy else None
    megatron_enabled = is_megatron_enabled(megatron)
    kv_cache_dtype = vllm.get("kv_cache_dtype", "auto")
    refit_transport = generation.get("refit_transport")
    colocated = generation.get("colocated")
    colocated_enabled = bool(colocated and colocated["enabled"])
    checkpoint_engine = refit_transport == "nixl" or (
        refit_transport is not None and ":" in refit_transport
    )
    if entrypoint == EntryPoint.EVAL:
        path = "generation"
    else:
        path = "policy.generation"

    # multiple http api servers
    api_server_count = vllm.get("http_api_server_count", 1)
    if api_server_count > 1:
        # sparse refit
        if refit_transport in VLLM_SPARSE_REFIT_TRANSPORTS:
            raise_unsupported_feature(
                feature="multiple HTTP API servers",
                condition="using sparse refit",
                suggestion=f"set {path}.vllm_cfg.http_api_server_count=1.",
            )

        # data parallelism
        tp_size = vllm.get("tensor_parallel_size")
        ep_size = vllm.get("expert_parallel_size")
        data_parallel_size = vllm_kwargs.get("data_parallel_size")
        if (
            (data_parallel_size is not None and data_parallel_size != 1)
            or vllm_kwargs.get("data_parallel_backend") == "ray"
            or (tp_size is not None and ep_size is not None and ep_size > tp_size)
        ):
            raise_unsupported_feature(
                feature="multiple HTTP API servers",
                condition="using vLLM DP other than 1 or the Ray data parallel backend",
                suggestion=f"use local vLLM DP=1 or set {path}.vllm_cfg.http_api_server_count=1.",
            )

    # router replay
    router_replay = policy.get("router_replay") if policy is not None else None
    if (
        router_replay
        and router_replay["enabled"]
        and vllm.get("enable_prefix_caching") is False
    ):
        raise_unsupported_feature(
            feature=f"{path}.vllm_cfg.enable_prefix_caching=false",
            condition="using router replay with vLLM generation",
            suggestion=f"set {path}.vllm_cfg.enable_prefix_caching=true.",
        )

    # fleet health probes
    if (
        entrypoint == EntryPoint.SINGLE_CONTROLLER
        and vllm.get("http_api_server_count", 1) > 1
        and config.async_rl.generation_fleet_health.enabled
    ):
        raise_unsupported_feature(
            feature="multiple HTTP API servers",
            condition="using async_rl.generation_fleet_health.enabled=true",
            suggestion="set policy.generation.vllm_cfg.http_api_server_count=1.",
            tracking_url="https://github.com/NVIDIA-NeMo/RL/pull/5075",
        )

    # worker profiling
    if "ray_workers_use_nsight" in vllm_kwargs:
        raise_unsupported_feature(
            feature=f"{path}.vllm_kwargs.ray_workers_use_nsight",
            suggestion="set NRL_NSYS_WORKER_PATTERNS and NRL_NSYS_PROFILE_STEP_RANGE instead.",
        )

    # worker extension
    if "worker_extension_cls" in vllm_kwargs:
        raise_unsupported_feature(
            feature=f"{path}.vllm_kwargs.worker_extension_cls",
            suggestion="remove the override so NeMo RL can select the refit worker extension.",
        )

    # mxfp8 scaling
    if vllm.get("is_mx"):
        for key in ("pow2_weight_scaling_factors", "pow2_activation_scaling_factors"):
            if vllm.get(key) is False:
                raise_unsupported_feature(
                    feature=f"{path}.vllm_cfg.{key}=false",
                    condition="using MXFP8",
                    suggestion=f"set {path}.vllm_cfg.{key}=true or omit it.",
                )

    # per-token fp8 kv cache
    if kv_cache_dtype == "fp8_per_token_head" and generation.get("real_quant"):
        raise_unsupported_feature(
            feature=f"{path}.vllm_cfg.kv_cache_dtype=fp8_per_token_head",
            condition=f"using {path}.real_quant=true",
            suggestion=f"set {path}.vllm_cfg.kv_cache_dtype=auto.",
        )

    # fp8 kv-scale synchronization
    async_ppo_enabled = is_async_ppo_enabled(config, entrypoint=entrypoint)
    if (
        async_ppo_enabled
        and vllm.get("kv_cache_dtype") in REFITTABLE_FP8_KV_CACHE_DTYPES
    ):
        raise_unsupported_feature(
            feature="FP8 KV-scale synchronization",
            condition="using async PPO",
            suggestion="set policy.generation.vllm_cfg.kv_cache_dtype=auto.",
        )

    # fp8 kv cache
    if (
        entrypoint in (EntryPoint.GRPO, EntryPoint.SINGLE_CONTROLLER)
        and kv_cache_dtype in REFITTABLE_FP8_KV_CACHE_DTYPES
    ) or (entrypoint == EntryPoint.PPO and kv_cache_dtype.startswith("fp8")):
        # automodel
        automodel = policy.get("automodel_cfg") if policy else None
        automodel_enabled = is_automodel_enabled(automodel)
        if automodel_enabled:
            raise_unsupported_feature(
                feature="the Automodel backend",
                condition="using FP8 KV cache",
                suggestion="use Megatron or set policy.generation.vllm_cfg.kv_cache_dtype=auto.",
            )

        # Retained blocks were encoded with the previous refit's scales.
        if entrypoint == EntryPoint.SINGLE_CONTROLLER:
            sc = cast("SingleControllerMasterConfig", config)
            if not sc.async_rl.recompute_kv_cache_after_weight_updates:
                raise_unsupported_feature(
                    feature="retaining KV blocks across weight updates",
                    condition="recalibrating per-tensor FP8 KV scales",
                    suggestion="set async_rl.recompute_kv_cache_after_weight_updates=true.",
                )
        elif uses_async_rollouts(generation):
            raise_unsupported_feature(
                feature="async rollouts",
                condition="using FP8 KV cache",
                suggestion="set policy.generation.vllm_cfg.kv_cache_dtype=auto.",
            )

        # Calibration hooks use stage-local names, but Bridge exports global names.
        if megatron_enabled and megatron["pipeline_model_parallel_size"] != 1:
            raise_unsupported_feature(
                feature="pipeline parallelism",
                condition="using FP8 KV cache",
                suggestion="set policy.megatron_cfg.pipeline_model_parallel_size=1.",
            )

    # native reload cannot read prequantized receiver scale names
    if vllm.get("refit_prequantize") and vllm.get("refit_with_reload_api"):
        raise_unsupported_feature(
            feature=f"{path}.vllm_cfg.refit_prequantize",
            condition=f"using {path}.vllm_cfg.refit_with_reload_api=true",
            suggestion=f"set {path}.vllm_cfg.refit_prequantize=false.",
        )

    # reload refit
    if vllm.get("refit_with_reload_api"):
        if (
            colocated_enabled
            or refit_transport is not None
            or generation.get("quant_cfg") is not None
        ):
            if colocated_enabled:
                condition = "using colocated vLLM refit"
            elif checkpoint_engine:
                condition = "using checkpoint-engine refit"
            elif refit_transport is not None:
                condition = f"using refit_transport={refit_transport!r}"
            else:
                condition = "using quant_cfg"
            raise_unsupported_feature(
                feature=f"{path}.vllm_cfg.refit_with_reload_api=true",
                condition=condition,
                suggestion="use default non-colocated collective refit without quant_cfg or set refit_with_reload_api=false.",
            )

    # native mxfp8 linear kernels
    if (
        refit_transport is not None
        and vllm.get("precision") == "fp8"
        and vllm.get("is_mx") is True
    ):
        linear_backend = vllm_kwargs.get("linear_backend")
        kernel = vllm_kwargs.get("kernel_config")
        if isinstance(linear_backend, str):
            linear_backend = linear_backend.lower()
        if linear_backend in (None, "auto") and isinstance(kernel, Mapping):
            linear_backend = kernel.get("linear_backend")

        if isinstance(linear_backend, str):
            linear_backend = linear_backend.lower().replace("-", "_")
            if linear_backend in NATIVE_MXFP8_LINEAR_KERNELS:
                raise_unsupported_feature(
                    feature=f"native MXFP8 linear kernels (linear_backend={linear_backend!r})",
                    condition=f"using refit_transport={refit_transport!r}",
                    suggestion="set refit_transport=null or use a non-native linear backend.",
                )

    # encoder cache reset
    if refit_transport not in (None, "nccl_reshard") and vllm.get(
        "reset_encoder_cache_after_weight_update"
    ):
        raise_unsupported_feature(
            feature=f"{path}.vllm_cfg.reset_encoder_cache_after_weight_update",
            condition=f"using refit_transport={refit_transport!r}",
            suggestion="set refit_transport=null or use nccl_reshard to avoid stale multimodal embeddings.",
        )

    # checkpoint-engine refit
    if checkpoint_engine and colocated_enabled:
        raise_unsupported_feature(
            feature="checkpoint-engine refit",
            condition="using colocated generation",
            suggestion=f"set {path}.colocated.enabled=false or {path}.refit_transport=null.",
        )

    # remote sparse refit
    if refit_transport in VLLM_SPARSE_REFIT_TRANSPORTS:
        # distillation
        if entrypoint == EntryPoint.DISTILLATION:
            raise_unsupported_feature(
                feature="remote sparse refit",
                condition="using distillation",
                suggestion="set policy.generation.refit_transport=null.",
                tracking_url="https://github.com/NVIDIA-NeMo/RL/issues/3275",
            )

        # grpo
        if entrypoint == EntryPoint.GRPO and (
            generation["colocated"]["enabled"]
            or not megatron_enabled
            or vllm.get("precision") == "fp8"
            or generation.get("quant_cfg")
            or generation.get("real_quant")
        ):
            raise_unsupported_feature(
                feature=f"policy.generation.refit_transport={refit_transport}",
                condition="using colocated generation, a non-Megatron policy or quantized vLLM rollouts",
                suggestion="use non-colocated BF16/FP16 vLLM without quantization and a Megatron policy, or set policy.generation.refit_transport=null.",
            )

    # ppo refit
    if entrypoint == EntryPoint.PPO and refit_transport not in (None, "nccl_reshard"):
        raise_unsupported_feature(
            feature=f"policy.generation.refit_transport={refit_transport}",
            condition="using legacy PPO",
            suggestion="set policy.generation.refit_transport=null.",
            tracking_url="https://github.com/NVIDIA-NeMo/RL/issues/3275",
        )

    # real_quant
    if generation.get("real_quant") and entrypoint == EntryPoint.PPO:
        raise_unsupported_feature(
            feature="ModelOpt real-quant rollout",
            condition="using legacy PPO",
            suggestion=(
                "use GRPO or distillation, or run PPO with "
                "examples/run_single_controller.py."
            ),
        )

    # discard_weights_on_sleep
    if vllm.get("discard_weights_on_sleep") is True:
        async_grpo_enabled = is_async_grpo_enabled(config, entrypoint=entrypoint)
        if async_grpo_enabled or entrypoint in (
            EntryPoint.PPO,
            EntryPoint.DISTILLATION,
            EntryPoint.EVAL,
            EntryPoint.SINGLE_CONTROLLER,
        ):
            if async_grpo_enabled:
                condition = "using async GRPO"
            else:
                condition = f"using {entrypoint.value}"
            raise_unsupported_feature(
                feature=f"{path}.vllm_cfg.discard_weights_on_sleep",
                condition=condition,
                suggestion=f"set {path}.vllm_cfg.discard_weights_on_sleep=false.",
                tracking_url="https://github.com/NVIDIA-NeMo/RL/issues/4659",
            )

        # speculative weights must be restored after wake-up
        speculative = vllm_kwargs.get("speculative_config")
        if speculative and speculative.get("num_speculative_tokens") != 0:
            method = speculative.get("method")
            if method in MTP_SPECULATIVE_METHODS:
                full_refit = generation.get("_mtp_weights_from_refit") is True
            else:
                # Partial streams can omit draft-private weights such as embeddings.
                full_refit = (
                    generation.get("_draft_weights_from_refit") is True
                    and generation.get("_draft_full_refit") is True
                )
            if not full_refit:
                raise_unsupported_feature(
                    feature=f"{path}.vllm_cfg.discard_weights_on_sleep",
                    condition="using speculative decoding without refitting all draft weights",
                    suggestion=f"set {path}.vllm_cfg.discard_weights_on_sleep=false.",
                    tracking_url="https://github.com/NVIDIA-NeMo/RL/issues/2646",
                )


def _check_megatron_generation(config: BaseModel, *, entrypoint: EntryPoint) -> None:
    """Reject unsupported Megatron generation configurations."""
    # resolve config
    generation = cast("MCoreGenerationConfig", get_generation_config(config))
    policy = get_policy_config(config)
    mcore_generation: Mapping[str, Any] = (
        generation.get("mcore_generation_config") or {}
    )

    # native mcore refit
    colocated = generation.get("colocated")
    if (
        generation.get("refit_transport") == "mcore"
        and mcore_generation.get("refit_backend") == "nccl_m2n"
        and colocated
        and colocated["enabled"]
    ):
        raise_unsupported_feature(
            feature="policy.generation.mcore_generation_config.refit_backend=nccl_m2n",
            condition="using colocated Megatron generation",
            suggestion="set policy.generation.colocated.enabled=false or use refit_backend=nccl.",
        )

    # context parallelism
    if mcore_generation.get("context_parallel_size") not in (None, 1):
        raise_unsupported_feature(
            feature="context parallelism",
            condition="using Megatron generation",
            suggestion="set policy.generation.mcore_generation_config.context_parallel_size=1.",
        )

    # inference-optimized layers
    if mcore_generation.get("transformer_impl") == "inference_optimized":
        path = "policy.generation.mcore_generation_config"
        etp_size = mcore_generation.get("expert_tensor_parallel_size") or 1
        layouts = {path: etp_size}
        if generation.get("dynamo"):
            layouts = {
                f"{path}.{role}_engine": (
                    mcore_generation.get(f"{role}_engine") or {}
                ).get("expert_tensor_parallel_size", etp_size)
                for role in ROLES
            }
        for engine, size in layouts.items():
            if size > 1:
                raise_unsupported_feature(
                    feature="expert tensor parallelism",
                    condition="using transformer_impl=inference_optimized for Megatron generation",
                    suggestion=f"set {engine}.expert_tensor_parallel_size=1.",
                )

    # router_replay
    router_replay = policy.get("router_replay") if policy is not None else None
    if (
        router_replay
        and router_replay.get("enabled")
        and entrypoint != EntryPoint.SINGLE_CONTROLLER
    ):
        raise_unsupported_feature(
            feature="Megatron-generation router replay outside SingleController",
            suggestion="use the SingleController token-capture path.",
        )


def _check_sglang(config: BaseModel, *, entrypoint: EntryPoint) -> None:
    """Reject unsupported SGLang generation configurations."""
    if entrypoint == EntryPoint.SINGLE_CONTROLLER:
        # rollout health monitor
        generation = cast("SGLangConfig", get_generation_config(config))
        sglang = generation["sglang_cfg"]
        fault_tolerance = SGLangFaultToleranceConfig.model_validate(
            sglang.get("sglang_fault_tolerance_config", {})
        )
        if fault_tolerance.use_fault_tolerance:
            raise_unsupported_feature(
                feature="SGLang fault tolerance",
                condition="using SingleController",
                suggestion="set policy.generation.sglang_cfg.sglang_fault_tolerance_config.use_fault_tolerance=false.",
                tracking_url="https://github.com/NVIDIA-NeMo/RL/issues/5354",
            )

        # refit deadline
        if config.async_rl.generation_fleet_health.refit_timeout_s is not None:
            raise_unsupported_feature(
                feature="a refit deadline",
                condition="using SingleController with SGLang",
                suggestion="set async_rl.generation_fleet_health.refit_timeout_s=null.",
            )


def _check_trtllm(config: BaseModel, *, entrypoint: EntryPoint) -> None:
    """Reject unsupported TRT-LLM generation configurations."""
    # resolve config
    generation = cast("TrtllmConfig", get_generation_config(config))

    # pipeline parallelism
    trtllm = generation["trtllm_cfg"]
    if trtllm.get("pipeline_parallel_size", 1) > 1:
        raise_unsupported_feature(
            feature="pipeline parallelism",
            condition="using TRT-LLM generation",
            suggestion="set policy.generation.trtllm_cfg.pipeline_parallel_size=1.",
        )

    if entrypoint == EntryPoint.SINGLE_CONTROLLER:
        sc_config = cast("SingleControllerMasterConfig", config)

        # generation_fleet_health
        fleet = sc_config.async_rl.generation_fleet_health
        if fleet.enabled or fleet.restart_dead_shards:
            raise_unsupported_feature(
                feature="async_rl.generation_fleet_health",
                condition="using TRT-LLM generation in SingleController",
                suggestion=(
                    "disable async_rl.generation_fleet_health.enabled and "
                    "async_rl.generation_fleet_health.restart_dead_shards."
                ),
            )
        if fleet.refit_timeout_s is not None:
            raise_unsupported_feature(
                feature="async_rl.generation_fleet_health.refit_timeout_s",
                condition="using TRT-LLM generation in SingleController",
                suggestion="set async_rl.generation_fleet_health.refit_timeout_s=null.",
            )

        # router_replay
        policy = get_policy_config(config)
        router_replay = policy.get("router_replay") if policy is not None else None
        if router_replay and router_replay.get("enabled"):
            raise_unsupported_feature(
                feature="policy.router_replay",
                condition="using TRT-LLM generation in SingleController",
                suggestion="disable policy.router_replay.",
            )

        # disaggregation
        disagg = generation.get("disaggregation")
        if isinstance(disagg, Mapping):
            disagg_enabled = bool(disagg.get("enabled"))
            frontend_tokenize = bool(disagg.get("frontend_tokenize"))
        else:
            disagg_enabled = bool(getattr(disagg, "enabled", False))
            frontend_tokenize = bool(getattr(disagg, "frontend_tokenize", False))

        # token_capture
        if sc_config.token_capture.enabled:
            if not (disagg_enabled and frontend_tokenize):
                raise_unsupported_feature(
                    feature="token_capture.enabled without tokenizing PD disagg frontends",
                    condition="using TRT-LLM generation in SingleController",
                    suggestion=(
                        "set policy.generation.disaggregation.enabled=true and "
                        "policy.generation.disaggregation.frontend_tokenize=true."
                    ),
                )
            if generation.get("top_logprobs"):
                raise_unsupported_feature(
                    feature="policy.generation.top_logprobs with token_capture.enabled",
                    condition="using TRT-LLM generation in SingleController",
                    suggestion="set policy.generation.top_logprobs=0.",
                )

        # generation_router
        if sc_config.async_rl.generation_router.enabled:
            raise_unsupported_feature(
                feature="async_rl.generation_router",
                condition="using TRT-LLM generation in SingleController",
                suggestion="disable async_rl.generation_router.",
            )

        # nemo_gym & disaggregation
        env = get_env_config(config)
        enable_nemo_gym = bool(env and env.get("should_use_nemo_gym"))
        if disagg_enabled and not enable_nemo_gym:
            raise_unsupported_feature(
                feature="TRT-LLM PD disaggregation without NeMo-Gym",
                condition="using SingleController",
                suggestion="set env.should_use_nemo_gym=true.",
            )


def _check_dynamo(config: BaseModel, *, entrypoint: EntryPoint) -> None:
    """Reject unsupported Dynamo generation configurations."""
    # resolve config
    generation = cast("GenerationConfig", get_generation_config(config))
    backend = generation["backend"]

    # generation backend
    if backend not in ("vllm", "megatron"):
        raise_unsupported_feature(
            feature="Dynamo",
            condition=f"using backend={backend}",
            suggestion="use vLLM or Megatron, or disable Dynamo.",
        )

    if entrypoint == EntryPoint.SINGLE_CONTROLLER:
        if backend == "vllm":
            # fleet health
            if config.async_rl.generation_fleet_health.enabled:
                raise_unsupported_feature(
                    feature="async_rl.generation_fleet_health.enabled=true",
                    condition="using vLLM with policy.generation.dynamo=true",
                    suggestion="disable fleet health because restarted shards do not register with Dynamo.",
                )
        elif backend == "megatron":
            # resolve config
            policy = get_policy_config(config)
            refit_transport = generation.get("refit_transport")

            # refit transport
            if refit_transport not in DYNAMO_REFIT_TRANSPORTS:
                raise_unsupported_feature(
                    feature=f"policy.generation.refit_transport={refit_transport}",
                    condition="using Megatron with policy.generation.dynamo=true",
                    suggestion="set policy.generation.refit_transport to null (packed collective) or 'mcore' (native refit).",
                )

            # native refit
            if refit_transport == "mcore":
                mcore_generation = cast("MCoreGenerationConfig", generation)[
                    "mcore_generation_config"
                ]
                refit_backend = mcore_generation.get("refit_backend")
                # nccl_m2n and nvshmem are untested across engine widths.
                # nvshmem also requires initialization before the first transfer.
                if refit_backend not in DYNAMO_MCORE_REFIT_BACKENDS:
                    raise_unsupported_feature(
                        feature=f"policy.generation.mcore_generation_config.refit_backend={refit_backend}",
                        condition="using Megatron with policy.generation.dynamo=true and refit_transport='mcore'",
                        suggestion="set policy.generation.mcore_generation_config.refit_backend to 'nccl' or 'gloo'.",
                    )

            # router replay
            router_replay = policy.get("router_replay") if policy else None
            if router_replay and router_replay.get("enabled"):
                raise_unsupported_feature(
                    feature="policy.router_replay.enabled=true",
                    condition="using Megatron with policy.generation.dynamo=true",
                    suggestion="disable router replay because the KV handoff does not transfer replay buffers.",
                )

            # quantization
            for field in ("quant_cfg", "real_quant"):
                if generation.get(field):
                    raise_unsupported_feature(
                        feature=f"policy.generation.{field}",
                        condition="using Megatron with policy.generation.dynamo=true",
                        suggestion=f"remove policy.generation.{field}.",
                    )
            if policy and policy.get("quant_cfg") is not None:
                raise_unsupported_feature(
                    feature="policy.quant_cfg",
                    condition="using Megatron with policy.generation.dynamo=true",
                    suggestion="remove policy.quant_cfg.",
                )

            # rollout serving
            raise_unsupported_feature(
                feature="policy.generation.dynamo=true",
                condition="using Megatron generation for SingleController rollouts",
                suggestion="disable Dynamo until rollouts can be sent to the frontend.",
            )

    # megatron generation
    if backend == "megatron" and entrypoint in (
        EntryPoint.GRPO,
        EntryPoint.DISTILLATION,
    ):
        raise_unsupported_feature(
            feature="policy.generation.dynamo=true with backend=megatron",
            condition=f"using legacy {entrypoint.value}",
            suggestion="disable Dynamo.",
        )


def check_generation(config: BaseModel, *, entrypoint: EntryPoint) -> None:
    """Reject unsupported generation configurations."""
    generation = get_generation_config(config)
    if generation is None or not generation.get("backend"):
        return

    # resolve config
    backend = generation["backend"]
    colocated = generation.get("colocated")
    refit_transport = generation.get("refit_transport")
    replay = generation.get("sampler_replay")
    replay_enabled = replay is not None and replay.enabled
    top_logprobs = generation.get("top_logprobs", 0)
    async_grpo_enabled = is_async_grpo_enabled(config, entrypoint=entrypoint)
    async_ppo_enabled = is_async_ppo_enabled(config, entrypoint=entrypoint)
    policy = get_policy_config(config)
    env = get_env_config(config)
    enable_nemo_gym = bool(env and env.get("should_use_nemo_gym"))

    # dispatch checks
    dynamo = generation.get("dynamo")
    if dynamo:
        _check_dynamo(config, entrypoint=entrypoint)
    if backend == "megatron":
        _check_megatron_generation(config, entrypoint=entrypoint)
    elif backend == "sglang":
        _check_sglang(config, entrypoint=entrypoint)
    elif backend == "trtllm":
        _check_trtllm(config, entrypoint=entrypoint)
    elif backend == "vllm":
        _check_vllm(config, entrypoint=entrypoint)

    # worker extensions
    if backend != "vllm" and generation.get("worker_extension_cls_fqn") is not None:
        raise_unsupported_feature(
            feature="generation.worker_extension_cls_fqn",
            condition=f"using the {backend} backend",
            suggestion="use vLLM or remove generation.worker_extension_cls_fqn. "
            "Use policy.worker_extension_cls_fqn to extend the training worker.",
        )

    # single controller with automodel
    automodel = policy.get("automodel_cfg") if policy else None
    automodel_enabled = is_automodel_enabled(automodel)
    if entrypoint == EntryPoint.SINGLE_CONTROLLER and automodel_enabled:
        # generation backend
        if backend not in ("vllm", "sglang"):
            raise_unsupported_feature(
                feature=f"policy.generation.backend={backend}",
                condition="using SingleController with Automodel",
                suggestion="set policy.generation.backend to vllm or sglang.",
            )

        # async engine
        if backend == "vllm" and not uses_async_rollouts(generation):
            raise_unsupported_feature(
                feature="policy.generation.vllm_cfg.async_engine=false",
                condition="using SingleController with Automodel",
                suggestion="set policy.generation.vllm_cfg.async_engine=true.",
            )

    # deduplicate_multimodal_data
    grpo = getattr(config, "grpo", None)
    if (
        entrypoint == EntryPoint.GRPO
        and backend != "vllm"
        and getattr(grpo, "deduplicate_multimodal_data", False)
    ):
        raise_unsupported_feature(
            feature="grpo.deduplicate_multimodal_data",
            condition=f"using {backend} generation",
            suggestion="set policy.generation.backend=vllm.",
        )

    # async grpo backend
    if async_grpo_enabled and backend not in ("vllm", "megatron", "trtllm"):
        raise_unsupported_feature(
            feature=f"{backend} generation",
            condition="using async GRPO",
            suggestion="use vLLM, Megatron or TRT-LLM.",
        )

    # async ppo backend
    if async_ppo_enabled and backend != "vllm":
        raise_unsupported_feature(
            feature=f"{backend} generation",
            condition="using async PPO",
            suggestion="set policy.generation.backend=vllm.",
        )

    # legacy ppo backend
    if entrypoint == EntryPoint.PPO and backend not in ("vllm", "sglang"):
        raise_unsupported_feature(
            feature=f"{backend} generation",
            condition="using legacy PPO",
            suggestion="use vLLM or SGLang.",
        )

    # distillation backend
    if entrypoint == EntryPoint.DISTILLATION and backend not in ("vllm", "megatron"):
        if enable_nemo_gym:
            suggestion = "use vLLM."
        else:
            suggestion = "use vLLM or colocated Megatron generation."
        raise_unsupported_feature(
            feature=f"{backend} generation",
            condition="using distillation",
            suggestion=suggestion,
        )

    # nemo gym generation backends
    if enable_nemo_gym and entrypoint in (
        EntryPoint.GRPO,
        EntryPoint.DISTILLATION,
        EntryPoint.SINGLE_CONTROLLER,
    ):
        if backend not in ("vllm", "megatron", "trtllm"):
            condition = "using NeMo Gym"
            if entrypoint == EntryPoint.SINGLE_CONTROLLER:
                condition = "using SingleController with NeMo Gym"
            raise_unsupported_feature(
                feature=f"{backend} generation",
                condition=condition,
                suggestion="use vLLM, Megatron or TRT-LLM generation.",
            )

        # gym omits top_k from requests, so the server must apply it
        if (
            entrypoint == EntryPoint.SINGLE_CONTROLLER
            and generation.get("top_k")
            and backend not in ("vllm", "trtllm")
        ):
            raise_unsupported_feature(
                feature="policy.generation.top_k",
                condition=f"using SingleController with NeMo-Gym and {backend} generation",
                suggestion="set policy.generation.top_k=null or use vLLM or TRT-LLM generation.",
            )

    # single controller generation backends
    if entrypoint == EntryPoint.SINGLE_CONTROLLER and backend not in (
        "vllm",
        "megatron",
        "sglang",
        "trtllm",
    ):
        raise_unsupported_feature(
            feature=f"{backend} generation",
            condition="using SingleController",
            suggestion="use vLLM, Megatron, SGLang or TRT-LLM generation.",
        )

    # refit actor transport
    if (
        entrypoint == EntryPoint.SINGLE_CONTROLLER
        and config.async_rl.refit_actor.enabled
        and (
            backend not in ("vllm", "trtllm")
            or refit_transport not in (None, "nccl_reshard")
        )
    ):
        raise_unsupported_feature(
            feature="async_rl.refit_actor.enabled",
            condition=f"using {backend} generation with refit_transport={refit_transport}",
            suggestion="use vLLM or TRT-LLM with refit_transport=null or nccl_reshard, or disable the refit actor.",
        )

    # fleet health
    if (
        entrypoint == EntryPoint.SINGLE_CONTROLLER
        and backend in ("megatron", "sglang")
        and config.async_rl.generation_fleet_health.enabled
    ):
        raise_unsupported_feature(
            feature="async_rl.generation_fleet_health.enabled=true",
            condition=f"using policy.generation.backend={backend!r}",
            suggestion="disable fleet health.",
        )

    # evaluation backend
    if entrypoint == EntryPoint.EVAL and backend != "vllm":
        raise_unsupported_feature(
            feature=f"{backend} generation",
            condition="running evaluation",
            suggestion="set generation.backend=vllm.",
        )

    # disaggregated generation
    disaggregation = generation.get("disaggregation")
    if (
        entrypoint == EntryPoint.GRPO
        and disaggregation is not None
        and disaggregation.enabled
        and backend != "trtllm"
    ):
        raise_unsupported_feature(
            feature="policy.generation.disaggregation.enabled",
            condition=f"using {backend} generation",
            suggestion="use TRT-LLM or disable disaggregation.",
        )

    # colocated generation
    async_rl_enabled = async_grpo_enabled or async_ppo_enabled
    if (
        (async_rl_enabled or entrypoint == EntryPoint.SINGLE_CONTROLLER)
        and backend != "megatron"
        and colocated
        and colocated["enabled"]
    ):
        if async_ppo_enabled:
            condition = "using async PPO"
        elif async_grpo_enabled:
            condition = "using async GRPO without Megatron generation"
        else:
            condition = "using SingleController without Megatron generation"
        raise_unsupported_feature(
            feature="colocated generation",
            condition=condition,
            suggestion="set policy.generation.colocated.enabled=false.",
        )

    # non-colocated generation
    if colocated is not None and not colocated["enabled"]:
        # legacy ppo without vllm
        if entrypoint == EntryPoint.PPO and backend != "vllm":
            raise_unsupported_feature(
                feature="non-colocated generation",
                condition="using legacy PPO without vLLM",
                suggestion="use vLLM or set policy.generation.colocated.enabled=true.",
            )

        # megatron distillation
        if entrypoint == EntryPoint.DISTILLATION and backend == "megatron":
            if enable_nemo_gym:
                suggestion = "use vLLM."
            else:
                suggestion = "set policy.generation.colocated.enabled=true or use vLLM."
            raise_unsupported_feature(
                feature="non-colocated Megatron generation",
                condition="using distillation",
                suggestion=suggestion,
            )

    # sampler head backend
    if (
        entrypoint == EntryPoint.SINGLE_CONTROLLER
        and top_logprobs > 0
        and backend != "vllm"
    ):
        raise_unsupported_feature(
            feature="policy.generation.top_logprobs > 0",
            condition=f"using {backend} generation in SingleController",
            suggestion="set policy.generation.backend=vllm.",
        )

    # sampler replay backend
    if replay_enabled and entrypoint != EntryPoint.EVAL and backend != "vllm":
        raise_unsupported_feature(
            feature="policy.generation.sampler_replay.enabled",
            condition=f"using {backend} generation",
            suggestion="use the vLLM generation backend.",
        )

    # sampler head capture
    if entrypoint in (EntryPoint.GRPO, EntryPoint.PPO, EntryPoint.DISTILLATION):
        if entrypoint == EntryPoint.DISTILLATION:
            condition = "using distillation"
        else:
            condition = f"using legacy {entrypoint.value.upper()}"

        # sampler replay
        if replay_enabled:
            raise_unsupported_feature(
                feature="policy.generation.sampler_replay.enabled",
                condition=condition,
                suggestion="use SingleController with NeMo-Gym and vLLM.",
            )

        # unused sampler candidates
        if top_logprobs > 0:
            raise_unsupported_feature(
                feature="policy.generation.top_logprobs > 0",
                condition=condition,
                suggestion="set policy.generation.top_logprobs=0.",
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
    ):
        # policy backend
        megatron = policy.get("megatron_cfg") if policy else None
        megatron_enabled = is_megatron_enabled(megatron)
        if not megatron_enabled:
            raise_unsupported_feature(
                feature="policy.offload_policy_before_refit",
                condition="using a non-Megatron policy",
                suggestion="use Megatron or set policy.offload_policy_before_refit=false.",
            )

        # generation backend and transport
        if backend not in ("megatron", "vllm", "trtllm") or (
            refit_transport not in (None, "nccl_reshard")
            and not (backend == "megatron" and refit_transport == "mcore")
        ):
            raise_unsupported_feature(
                feature="policy.offload_policy_before_refit",
                condition=f"using {backend} generation with refit_transport={refit_transport}",
                suggestion="use vLLM, Megatron or TRT-LLM with collective or nccl_reshard refit, or use Megatron with mcore refit.",
            )

    # refit_transport
    if refit_transport not in (None, "nccl_reshard") and not (
        backend == "vllm" or (backend == "megatron" and refit_transport == "mcore")
    ):
        raise_unsupported_feature(
            feature=f"refit_transport={refit_transport!r}",
            condition=f"using generation backend={backend!r}",
            suggestion="set policy.generation.refit_transport=null, or use vLLM, TRT-LLM (nccl_reshard) or Megatron (mcore/nccl_reshard).",
        )
