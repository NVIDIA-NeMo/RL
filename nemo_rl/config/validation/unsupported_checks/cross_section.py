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

from nemo_rl.config.constants import VLLM_SPARSE_REFIT_TRANSPORTS
from nemo_rl.config.interfaces import EntryPoint
from nemo_rl.config.utils import (
    get_draft_config,
    get_env_config,
    get_generation_config,
    get_policy_config,
    get_policy_configs,
    is_automodel_enabled,
    is_lora_enabled,
    is_megatron_enabled,
    is_validation_sampling_overridden,
    uses_async_rollouts,
)
from nemo_rl.config.validation.unsupported_checks.utils import (
    raise_unsupported_feature,
)
from nemo_rl.models.generation.vllm.config import parse_nvfp4_pertoken_rollout

if TYPE_CHECKING:
    from nemo_rl.models.generation.interfaces import GenerationConfig
    from nemo_rl.models.generation.vllm.config import VllmConfig
    from nemo_rl.models.policy import PolicyConfig


def _check_validation_sampling(
    generation: GenerationConfig | None,
    env: dict[str, Any] | None,
    *,
    entrypoint: EntryPoint,
) -> None:
    """Reject validation sampling overrides that the selected backend cannot support."""
    if generation is None or not is_validation_sampling_overridden(generation):
        return

    # resolve config
    backend = generation["backend"]
    enable_nemo_gym = bool(env and env.get("should_use_nemo_gym"))

    # native singlecontroller validation supports validation sampling
    if (
        entrypoint == EntryPoint.SINGLE_CONTROLLER
        and backend == "vllm"
        and not generation["colocated"]["enabled"]
        and not generation.get("dynamo")
        and not enable_nemo_gym
    ):
        return

    # backend, should_use_nemo_gym
    if backend not in ("vllm", "trtllm") or not enable_nemo_gym:
        raise_unsupported_feature(
            feature="validation sampling overrides without vLLM or TRT-LLM NeMo-Gym rollouts",
            suggestion="match validation sampling parameters to training or use vLLM or TRT-LLM NeMo-Gym rollouts.",
        )

    # val_top_k
    # Gym servers use temperature and top_p to select the top_k profile.
    if not any(
        val_key in generation and generation.get(val_key) != generation.get(key)
        for val_key, key in (
            ("val_temperature", "temperature"),
            ("val_top_p", "top_p"),
        )
    ):
        raise_unsupported_feature(
            feature="generation.val_top_k overrides",
            condition="using NeMo-Gym",
            suggestion="match val_top_k to top_k or change val_temperature or val_top_p too.",
        )


def _check_draft_refit(config: BaseModel) -> None:
    """Reject transports that cannot stream draft weights during refit."""
    for path, policy in get_policy_configs(config):
        draft = get_draft_config(policy)
        if draft is None or not draft.enabled:
            continue

        # resolve config
        generation = policy.get("generation")
        refit_transport = generation.get("refit_transport") if generation else None

        # sparse refits skip draft weights and nccl_reshard misroutes draft FFN
        # weights, leaving the serving draft stale
        if (
            refit_transport == "nccl_reshard"
            or refit_transport in VLLM_SPARSE_REFIT_TRANSPORTS
        ):
            raise_unsupported_feature(
                feature=f"{path}.generation.refit_transport={refit_transport}",
                condition="co-training a draft model",
                suggestion=f"set {path}.generation.refit_transport=null to refit all draft weights.",
            )


def _check_lora_refit(
    config: BaseModel, policy: PolicyConfig | None, generation: GenerationConfig | None
) -> None:
    """Check whether the rollout engine can apply the trainer's adapters."""
    if policy is None or generation is None or not is_lora_enabled(policy):
        return

    # resolve config
    automodel = policy.get("automodel_cfg")
    lora = automodel.get("lora_cfg") if is_automodel_enabled(automodel) else None
    mode = generation.get("lora_refit_mode")

    # native refit
    if mode == "native":
        # generation backend
        if generation["backend"] != "vllm":
            raise_unsupported_feature(
                feature="native LoRA refit",
                condition=f"using {generation['backend']} generation",
                suggestion="set policy.generation.backend=vllm or use lora_refit_mode=merged.",
            )

        # automodel lora
        if not lora or not lora["enabled"]:
            raise_unsupported_feature(
                feature="native LoRA refit",
                condition="training without Automodel LoRA",
                suggestion="set policy.generation.lora_refit_mode=merged.",
            )

        # adapter options
        if lora.get("use_dora"):
            raise_unsupported_feature(
                feature="native LoRA refit",
                condition="using use_dora=true",
                suggestion="disable DoRA or use merged refit to apply the magnitude vector.",
            )

        # moe rank scaling
        if lora.get("moe_rank_scaling"):
            raise_unsupported_feature(
                feature="native LoRA refit",
                condition="using moe_rank_scaling=true",
                suggestion="disable MoE rank scaling or use merged refit.",
            )

        # training precision
        if policy["precision"] not in ("bfloat16", "bf16", "float16", "fp16"):
            raise_unsupported_feature(
                feature="native LoRA refit",
                condition=f"using policy.precision={policy['precision']}",
                suggestion="use bfloat16 or float16.",
            )

        # refit transport
        if generation.get("refit_transport") is not None:
            raise_unsupported_feature(
                feature="native LoRA refit",
                condition="using an explicit refit transport",
                suggestion="set policy.generation.refit_transport=null or use merged refit.",
            )

        # rollout engine
        generation = cast("VllmConfig", generation)
        vllm = generation["vllm_cfg"]
        if uses_async_rollouts(config, generation):
            raise_unsupported_feature(
                feature="native LoRA refit",
                condition="using vllm_cfg.async_engine=true",
                suggestion="use synchronous generation or merged refit.",
            )

        # http server
        if vllm.get("expose_http_server"):
            raise_unsupported_feature(
                feature="native LoRA refit",
                condition="using the exposed vLLM HTTP server",
                suggestion="use merged refit so requests do not need an in-memory LoRARequest.",
            )

        # adapter-only updates cannot restore discarded base weights
        if vllm.get("discard_weights_on_sleep") is True:
            raise_unsupported_feature(
                feature="native LoRA refit",
                condition="using vllm_cfg.discard_weights_on_sleep=true",
                suggestion="set policy.generation.vllm_cfg.discard_weights_on_sleep=false.",
            )

        # quantized rollouts
        if generation.get("real_quant") or generation.get("quant_cfg"):
            raise_unsupported_feature(
                feature="native LoRA refit",
                condition="using quantized rollout models",
                suggestion="disable rollout quantization or use merged refit.",
            )

        # speculative decoding
        speculative = (generation.get("vllm_kwargs") or {}).get("speculative_config")
        if speculative is not None and not (
            isinstance(speculative, Mapping)
            and int(speculative.get("num_speculative_tokens", 0)) == 0
        ):
            raise_unsupported_feature(
                feature="native LoRA refit",
                condition="using speculative decoding",
                suggestion="disable speculative decoding or use merged refit.",
            )


def _check_fp32_lm_head(
    policy: PolicyConfig | None, generation: GenerationConfig | None
) -> None:
    """Check whether the trainer can match the vLLM head precision."""
    if policy is None or generation is None or generation.get("backend") != "vllm":
        return

    # resolve config
    automodel = policy.get("automodel_cfg")
    automodel_enabled = is_automodel_enabled(automodel)
    vllm = cast("VllmConfig", generation).get("vllm_cfg")

    # fp32 lm head
    if automodel_enabled and vllm and vllm.get("fp32_lm_head"):
        raise_unsupported_feature(
            feature="policy.generation.vllm_cfg.fp32_lm_head=true",
            condition="training with Automodel",
            suggestion="use Megatron or disable the vLLM FP32 LM head.",
        )


def _check_nvfp4_rollout(
    policy: PolicyConfig | None, generation: GenerationConfig | None
) -> None:
    """Check trainer support for per-token NVFP4 rollout."""
    if (
        policy is None
        or generation is None
        or not generation.get("nvfp4_pertoken_rollout")
    ):
        return

    # resolve config
    rollout = parse_nvfp4_pertoken_rollout(cast("VllmConfig", generation))
    megatron = policy.get("megatron_cfg")
    megatron_enabled = is_megatron_enabled(megatron)

    # training backend
    if rollout is not None and not megatron_enabled:
        raise_unsupported_feature(
            feature="policy.generation.nvfp4_pertoken_rollout",
            condition="training without Megatron",
            suggestion="use the Megatron training backend or disable per-token NVFP4 rollout.",
        )


def check_cross_section(config: BaseModel, *, entrypoint: EntryPoint) -> None:
    """Check shared features whose support depends on multiple config sections.

    Use one private helper per feature and call it once under # dispatch checks.
    Resolve common sections here. Pass config to helpers that need to read
    feature-specific settings. Keep entrypoint-specific features in algo.py.
    """
    # resolve config
    generation = get_generation_config(config)
    policy = get_policy_config(config)
    env = get_env_config(config)

    # dispatch checks
    _check_validation_sampling(generation, env, entrypoint=entrypoint)
    _check_draft_refit(config)
    _check_lora_refit(config, policy, generation)
    _check_fp32_lm_head(policy, generation)
    _check_nvfp4_rollout(policy, generation)
