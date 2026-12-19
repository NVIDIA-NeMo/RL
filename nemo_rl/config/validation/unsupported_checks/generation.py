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

from nemo_rl.config.interfaces import EntryPoint
from nemo_rl.config.utils import (
    get_env_config,
    get_generation_config,
    get_policy_config,
    is_async_grpo_enabled,
    is_automodel_enabled,
)
from nemo_rl.config.validation.unsupported_checks.utils import (
    raise_unsupported_feature,
)

if TYPE_CHECKING:
    from nemo_rl.algorithms.single_controller_utils.config import (
        MasterConfig as SingleControllerMasterConfig,
    )
    from nemo_rl.models.generation.trtllm.config import TrtllmConfig
    from nemo_rl.models.generation.vllm.config import VllmConfig


def _check_vllm_generation(config: BaseModel, *, entrypoint: EntryPoint) -> None:
    """Reject unsupported vLLM generation configurations."""
    generation = get_generation_config(config)
    if generation is None or generation.get("vllm_cfg") is None:
        raise ValueError("vLLM generation requires generation.vllm_cfg.")

    # resolve config
    generation = cast("VllmConfig", generation)
    vllm = generation["vllm_cfg"]
    async_grpo_enabled = is_async_grpo_enabled(config, entrypoint=entrypoint)
    if entrypoint == EntryPoint.EVAL:
        path = "generation"
    else:
        path = "policy.generation"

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
    generation = get_generation_config(config)
    if generation is None or generation.get("mcore_generation_config") is None:
        raise ValueError(
            "Megatron generation requires generation.mcore_generation_config."
        )

    # resolve config
    policy = get_policy_config(config)
    router_replay = policy.get("router_replay") if policy is not None else None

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


def _check_trtllm_generation(config: BaseModel) -> None:
    """Reject unsupported TRT-LLM generation configurations."""
    generation = get_generation_config(config)
    if generation is None or generation.get("trtllm_cfg") is None:
        raise ValueError("TRT-LLM generation requires generation.trtllm_cfg.")

    # resolve config
    trtllm = cast("TrtllmConfig", generation)["trtllm_cfg"]

    # pipeline parallelism
    if trtllm.get("pipeline_parallel_size", 1) > 1:
        raise_unsupported_feature(
            feature="pipeline parallelism",
            condition="using TRT-LLM generation",
            suggestion="set policy.generation.trtllm_cfg.pipeline_parallel_size=1.",
        )


def check_generation(config: BaseModel, *, entrypoint: EntryPoint) -> None:
    """Reject unsupported generation configurations."""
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
    colocated = generation.get("colocated")
    refit_transport = generation.get("refit_transport")
    replay = generation.get("sampler_replay")
    replay_enabled = replay is not None and replay.enabled
    async_grpo_enabled = is_async_grpo_enabled(config, entrypoint=entrypoint)
    policy = get_policy_config(config)
    automodel = policy.get("automodel_cfg") if policy else None
    automodel_enabled = is_automodel_enabled(automodel)
    env = get_env_config(config)
    enable_nemo_gym = bool(env and env.get("should_use_nemo_gym"))

    # dispatch checks
    if backend == "megatron":
        _check_megatron_generation(config, entrypoint=entrypoint)
    elif backend == "trtllm":
        _check_trtllm_generation(config)
    elif backend == "vllm":
        _check_vllm_generation(config, entrypoint=entrypoint)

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
        if (
            backend == "vllm"
            and not enable_nemo_gym
            and not generation.get("dynamo")
            and not cast("VllmConfig", generation)["vllm_cfg"]["async_engine"]
        ):
            raise_unsupported_feature(
                feature="policy.generation.vllm_cfg.async_engine=false",
                condition="using SingleController with Automodel",
                suggestion="set policy.generation.vllm_cfg.async_engine=true.",
            )

    # async grpo backend
    if async_grpo_enabled and backend not in ("vllm", "megatron", "trtllm"):
        raise_unsupported_feature(
            feature=f"{backend} generation",
            condition="using async GRPO",
            suggestion="use vLLM, Megatron or TRT-LLM.",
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
    if (
        entrypoint == EntryPoint.SINGLE_CONTROLLER
        and enable_nemo_gym
        and backend not in ("vllm", "megatron")
    ):
        raise_unsupported_feature(
            feature=f"{backend} generation",
            condition="using SingleController with NeMo Gym",
            suggestion="use vLLM or Megatron generation.",
        )

    # single controller sglang kv cache
    if entrypoint == EntryPoint.SINGLE_CONTROLLER and backend == "sglang":
        # Every SGLang refit invalidates the KV cache (_SGLangWeightSynchronizer._refit).
        async_rl = cast("SingleControllerMasterConfig", config).async_rl
        if not async_rl.recompute_kv_cache_after_weight_updates:
            raise_unsupported_feature(
                feature="async_rl.recompute_kv_cache_after_weight_updates=false",
                condition="using SGLang generation",
                suggestion=(
                    "set async_rl.recompute_kv_cache_after_weight_updates=true: every "
                    "SGLang refit invalidates the KV cache, so KV entries from the "
                    "previous weights are never kept."
                ),
            )

    # evaluation backend
    if entrypoint == EntryPoint.EVAL and backend != "vllm":
        raise_unsupported_feature(
            feature=f"{backend} generation",
            condition="running evaluation",
            suggestion="set generation.backend=vllm.",
        )

    # colocated generation
    if (
        (async_grpo_enabled or entrypoint == EntryPoint.SINGLE_CONTROLLER)
        and backend != "megatron"
        and colocated
        and colocated["enabled"]
    ):
        if async_grpo_enabled:
            condition = "using async GRPO"
        else:
            condition = "using SingleController"
        raise_unsupported_feature(
            feature="colocated generation",
            condition=f"{condition} without Megatron generation",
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

    # sampler_replay
    if replay_enabled and entrypoint in (
        EntryPoint.GRPO,
        EntryPoint.PPO,
        EntryPoint.DISTILLATION,
    ):
        if entrypoint == EntryPoint.DISTILLATION:
            condition = "using distillation"
        else:
            condition = f"using legacy {entrypoint.value.upper()}"
        raise_unsupported_feature(
            feature="policy.generation.sampler_replay.enabled",
            condition=condition,
            suggestion="use SingleController with NeMo-Gym and vLLM.",
        )

    # refit_transport
    if refit_transport is not None and not (
        backend == "vllm"
        or (backend == "trtllm" and refit_transport == "nccl_reshard")
        or (backend == "megatron" and refit_transport in ("mcore", "nccl_reshard"))
    ):
        raise_unsupported_feature(
            feature=f"refit_transport={refit_transport!r}",
            condition=f"using generation backend={backend!r}",
            suggestion="set policy.generation.refit_transport=null, or use vLLM, TRT-LLM (nccl_reshard) or Megatron (mcore/nccl_reshard).",
        )
