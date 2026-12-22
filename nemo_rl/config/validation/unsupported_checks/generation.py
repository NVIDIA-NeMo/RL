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
from nemo_rl.models.generation.vllm.config import parse_nvfp4_pertoken_rollout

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
    router_replay = policy.get("router_replay") if policy is not None else None
    vllm_kwargs = generation.get("vllm_kwargs") or {}
    async_grpo_enabled = is_async_grpo_enabled(config, entrypoint=entrypoint)
    async_ppo_enabled = is_async_ppo_enabled(config, entrypoint=entrypoint)
    megatron = policy.get("megatron_cfg") if policy else None
    automodel = policy.get("automodel_cfg") if policy else None
    megatron_enabled = is_megatron_enabled(megatron)
    automodel_enabled = is_automodel_enabled(automodel)
    kv_cache_dtype = vllm.get("kv_cache_dtype", "auto")
    rollout = parse_nvfp4_pertoken_rollout(generation)
    api_server_count = vllm.get("http_api_server_count", 1)
    tp_size = vllm.get("tensor_parallel_size")
    ep_size = vllm.get("expert_parallel_size")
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

    # per-token nvfp4 rollout
    if rollout is not None:
        if entrypoint == EntryPoint.EVAL:
            raise_unsupported_feature(
                feature=f"{path}.nvfp4_pertoken_rollout",
                condition="running standalone evaluation",
                suggestion=f"disable {path}.nvfp4_pertoken_rollout.",
            )

        # a stage cannot refit expert weights owned by another stage
        if vllm.get("pipeline_parallel_size", 1) > 1 or ep_size != 1:
            raise_unsupported_feature(
                feature=f"{path}.nvfp4_pertoken_rollout",
                condition="using vLLM pipeline or expert parallelism",
                suggestion=f"set {path}.vllm_cfg.pipeline_parallel_size=1 and {path}.vllm_cfg.expert_parallel_size=1.",
            )

        # speculative decoding
        speculative = vllm_kwargs.get("speculative_config")
        if speculative and not (
            isinstance(speculative, dict)
            and speculative.get("num_speculative_tokens") == 0
        ):
            raise_unsupported_feature(
                feature=f"{path}.nvfp4_pertoken_rollout",
                condition="using speculative decoding",
                suggestion=f"remove {path}.vllm_kwargs.speculative_config.",
            )

    # multiple http api servers
    if api_server_count > 1:
        # sparse refit
        if refit_transport in VLLM_SPARSE_REFIT_TRANSPORTS:
            raise_unsupported_feature(
                feature="multiple HTTP API servers",
                condition="using sparse refit",
                suggestion=f"set {path}.vllm_cfg.http_api_server_count=1.",
            )

        # data parallelism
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
        elif uses_async_rollouts(config, generation):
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

    # prequantized refit
    if vllm.get("refit_prequantize"):
        # nccl_reshard handles weight conversion itself
        if refit_transport == "nccl_reshard":
            raise_unsupported_feature(
                feature=f"{path}.vllm_cfg.refit_prequantize",
                condition=f"using {path}.refit_transport=nccl_reshard",
                suggestion=f"set {path}.vllm_cfg.refit_prequantize=false.",
            )

        # native reload cannot read prequantized receiver scale names
        if vllm.get("refit_with_reload_api"):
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
        # resolve config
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

        # grpo and single controller
        # The sparse synchronizer does not send KV scales, so an FP8 KV cache is
        # refused along with FP8 weights.
        if entrypoint in (EntryPoint.GRPO, EntryPoint.SINGLE_CONTROLLER) and (
            generation["colocated"]["enabled"]
            or not megatron_enabled
            or vllm.get("precision") == "fp8"
            or kv_cache_dtype.startswith("fp8")
            or generation.get("quant_cfg")
            or generation.get("real_quant")
        ):
            raise_unsupported_feature(
                feature=f"policy.generation.refit_transport={refit_transport}",
                condition="using colocated generation, a non-Megatron policy, an FP8 KV cache or quantized vLLM rollouts",
                suggestion="use non-colocated BF16/FP16 vLLM without quantization or an FP8 KV cache and a Megatron policy, or set policy.generation.refit_transport=null.",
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


def _check_megatron_generation(config: BaseModel, *, entrypoint: EntryPoint) -> None:
    """Reject unsupported Megatron generation configurations."""
    # megatron generation imports PolicyConfig while policy imports config
    from nemo_rl.models.generation.megatron.dynamo_config import role_overrides

    # resolve config
    generation = cast("MCoreGenerationConfig", get_generation_config(config))
    policy = get_policy_config(config)
    router_replay = policy.get("router_replay") if policy is not None else None
    megatron = policy.get("megatron_cfg") if policy else None
    mcore: dict[str, Any] = dict(generation.get("mcore_generation_config") or {})
    transformer_impl = mcore.get(
        "transformer_impl", (megatron or {}).get("transformer_impl")
    )
    colocated = generation.get("colocated")

    # native mcore refit
    if (
        generation.get("refit_transport") == "mcore"
        and mcore.get("refit_backend") == "nccl_m2n"
        and colocated
        and colocated["enabled"]
    ):
        raise_unsupported_feature(
            feature="policy.generation.mcore_generation_config.refit_backend=nccl_m2n",
            condition="using colocated Megatron generation",
            suggestion="set policy.generation.colocated.enabled=false or use refit_backend=nccl.",
        )

    # context parallelism
    if mcore.get("context_parallel_size") not in (None, 1):
        raise_unsupported_feature(
            feature="context parallelism",
            condition="using Megatron generation",
            suggestion="set policy.generation.mcore_generation_config.context_parallel_size=1.",
        )

    # inference-optimized layers
    if transformer_impl == "inference_optimized":
        path = "policy.generation.mcore_generation_config"
        etp_size = mcore.get("expert_tensor_parallel_size") or 1
        layouts = {path: etp_size}
        if generation.get("dynamo"):
            layouts = {
                f"{path}.{role}_engine": role_overrides(generation, role).get(
                    "expert_tensor_parallel_size", etp_size
                )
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
    # resolve config
    generation = cast("SGLangConfig", get_generation_config(config))
    sglang = generation["sglang_cfg"]

    if entrypoint == EntryPoint.SINGLE_CONTROLLER:
        # rollout health monitor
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
    trtllm = generation["trtllm_cfg"]

    # pipeline parallelism
    if trtllm.get("pipeline_parallel_size", 1) > 1:
        raise_unsupported_feature(
            feature="pipeline parallelism",
            condition="using TRT-LLM generation",
            suggestion="set policy.generation.trtllm_cfg.pipeline_parallel_size=1.",
        )

    if entrypoint == EntryPoint.SINGLE_CONTROLLER:
        sc_config = cast("SingleControllerMasterConfig", config)
        env = get_env_config(config)
        enable_nemo_gym = bool(env and env.get("should_use_nemo_gym"))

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
    policy = get_policy_config(config)
    router_replay = policy.get("router_replay") if policy else None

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
            # router replay
            if router_replay and router_replay.get("enabled"):
                raise_unsupported_feature(
                    feature="policy.router_replay.enabled=true",
                    condition="using Megatron with policy.generation.dynamo=true",
                    suggestion="disable router replay because the KV handoff does not transfer replay buffers.",
                )

            # quantization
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


def _check_remote_generation(config: BaseModel, *, entrypoint: EntryPoint) -> None:
    """Reject what a generator served by another job cannot do yet.

    Each rejected feature still needs the generator object in the controller's
    process (or is untested across jobs).
    """
    # resolve config
    generation = get_generation_config(config)
    if generation is None or generation.get("remote") is None:
        return
    remote = "using policy.generation.remote"

    # entrypoint: only the SingleController reaches a remote generator; any other
    # would build a local one and leave the served generator idle.
    if entrypoint != EntryPoint.SINGLE_CONTROLLER:
        raise_unsupported_feature(
            feature="policy.generation.remote",
            condition=f"using the {entrypoint.value} entrypoint",
            suggestion="use examples/run_single_controller.py, or remove "
            "policy.generation.remote.",
        )
    sc = cast("SingleControllerMasterConfig", config)

    # backend: the other backends' weight synchronizers need the generator in this
    # process.
    backend = generation["backend"]
    if backend not in ("vllm", "trtllm"):
        raise_unsupported_feature(
            feature=f"policy.generation.backend={backend}",
            condition=remote,
            suggestion="serve a vllm or trtllm generator, or run it in this job.",
        )

    # inference resources: unused, every node of this job trains.
    resources = generation["colocated"].get("resources") or {}
    reserved = [
        f"policy.generation.colocated.resources.{name}"
        for name in ("num_nodes", "gpus_per_node")
        if resources.get(name) is not None
    ]
    if reserved:
        raise_unsupported_feature(
            feature=", ".join(reserved),
            condition=remote,
            suggestion="set them to null: the generator's GPUs belong to its own "
            "job, and cluster.* sizes this trainer job.",
        )

    # features
    env = get_env_config(config)
    vllm_cfg = cast("dict[str, Any]", generation.get("vllm_cfg") or {})
    unsupported = {
        "generation.colocated.enabled": generation["colocated"]["enabled"],
        "refit_transport other than collective or sparse delta": generation.get(
            "refit_transport"
        )
        not in (None, *VLLM_SPARSE_REFIT_TRANSPORTS),
        "async_rl.generation_fleet_health": (
            sc.async_rl.generation_fleet_health.enabled
        ),
        "async_rl.refit_actor": sc.async_rl.refit_actor.enabled,
        "checkpointing": sc.checkpointing.enabled,
        "rollout snapshots": (
            sc.rollout_checkpointing.snapshot_attempt_interval_s is not None
        ),
        "rollouts without NeMo-Gym": not (env and env.get("should_use_nemo_gym")),
        "token capture with a data plane other than simple TQ": (
            sc.token_capture.enabled and sc.data_plane["backend"] != "simple"
        ),
        "VLM generation": bool(sc.policy.get("is_vlm")),
        "PPO": sc.ppo is not None,
        "on-policy distillation": sc.on_policy_distillation is not None,
        "a key-protected generation HTTP server": bool(
            vllm_cfg.get("http_server_api_key_required")
        ),
        # Its quantization config comes from the trainer, and nothing sends it to
        # the generator's host.
        "policy.generation.real_quant": bool(generation.get("real_quant")),
    }
    rejected = [name for name, present in unsupported.items() if present]
    if rejected:
        raise_unsupported_feature(
            feature=", ".join(rejected),
            condition=remote,
            suggestion="turn them off, or run the generator in this job.",
        )


def check_generation(config: BaseModel, *, entrypoint: EntryPoint) -> None:
    """Reject unsupported generation configurations."""
    generation = get_generation_config(config)
    if generation is None or not generation.get("backend"):
        return

    # resolve config
    backend = generation["backend"]
    dynamo = generation.get("dynamo")
    colocated = generation.get("colocated")
    refit_transport = generation.get("refit_transport")
    replay = generation.get("sampler_replay")
    replay_enabled = replay is not None and replay.enabled
    top_logprobs = generation.get("top_logprobs", 0)
    async_grpo_enabled = is_async_grpo_enabled(config, entrypoint=entrypoint)
    async_ppo_enabled = is_async_ppo_enabled(config, entrypoint=entrypoint)
    async_rl_enabled = async_grpo_enabled or async_ppo_enabled
    grpo = getattr(config, "grpo", None)
    disaggregation = generation.get("disaggregation")
    policy = get_policy_config(config)
    megatron = policy.get("megatron_cfg") if policy else None
    automodel = policy.get("automodel_cfg") if policy else None
    megatron_enabled = is_megatron_enabled(megatron)
    automodel_enabled = is_automodel_enabled(automodel)
    env = get_env_config(config)
    enable_nemo_gym = bool(env and env.get("should_use_nemo_gym"))

    # dispatch checks
    _check_remote_generation(config, entrypoint=entrypoint)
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
    if entrypoint == EntryPoint.SINGLE_CONTROLLER and automodel_enabled:
        # generation backend
        if backend not in ("vllm", "sglang"):
            raise_unsupported_feature(
                feature=f"policy.generation.backend={backend}",
                condition="using SingleController with Automodel",
                suggestion="set policy.generation.backend to vllm or sglang.",
            )

        # gym and dynamo enable the async engine during setup
        if backend == "vllm" and not uses_async_rollouts(config, generation):
            raise_unsupported_feature(
                feature="policy.generation.vllm_cfg.async_engine=false",
                condition="using SingleController with Automodel",
                suggestion="set policy.generation.vllm_cfg.async_engine=true.",
            )

    # deduplicate_multimodal_data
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

    # single controller with nemo gym
    if entrypoint == EntryPoint.SINGLE_CONTROLLER and enable_nemo_gym:
        if backend not in ("vllm", "megatron", "trtllm"):
            raise_unsupported_feature(
                feature=f"{backend} generation",
                condition="using SingleController with NeMo Gym",
                suggestion="use vLLM, Megatron or TRT-LLM generation.",
            )

        # gym omits top_k from requests, so the server must apply it
        if generation.get("top_k") and backend not in ("vllm", "trtllm"):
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
