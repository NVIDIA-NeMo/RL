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
    NATIVE_LORA_DTYPE_BY_PRECISION,
    VLLM_SPARSE_REFIT_TRANSPORTS,
)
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
    is_speculator_type,
    is_validation_sampling_overridden,
    uses_async_rollouts,
)
from nemo_rl.config.validation.unsupported_checks.utils import (
    raise_unsupported_feature,
)
from nemo_rl.models.generation.sglang.config import SGLangFaultToleranceConfig
from nemo_rl.models.generation.vllm.config import parse_nvfp4_pertoken_rollout

if TYPE_CHECKING:
    from nemo_rl.models.generation.interfaces import GenerationConfig
    from nemo_rl.models.generation.megatron.config import MCoreGenerationConfig
    from nemo_rl.models.generation.sglang.config import SGLangConfig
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
        and backend in ("vllm", "sglang")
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
        if policy["precision"] not in NATIVE_LORA_DTYPE_BY_PRECISION:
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
                condition="using async rollouts",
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

    vllm = cast("VllmConfig", generation).get("vllm_cfg")
    if not (vllm and vllm.get("fp32_lm_head")):
        return

    # resolve config
    automodel = policy.get("automodel_cfg")
    automodel_enabled = is_automodel_enabled(automodel)

    # fp32 lm head
    if automodel_enabled:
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

    if parse_nvfp4_pertoken_rollout(cast("VllmConfig", generation)) is None:
        return

    # resolve config
    megatron = policy.get("megatron_cfg")
    megatron_enabled = is_megatron_enabled(megatron)

    # training backend
    if not megatron_enabled:
        raise_unsupported_feature(
            feature="policy.generation.nvfp4_pertoken_rollout",
            condition="training without Megatron",
            suggestion="use the Megatron training backend or disable per-token NVFP4 rollout.",
        )


def _check_nccl_reshard_refit(
    policy: PolicyConfig | None,
    generation: GenerationConfig | None,
    *,
    entrypoint: EntryPoint,
) -> None:
    """Reject unsupported training and generation features for nccl_reshard refit."""
    if generation is None or generation.get("refit_transport") != "nccl_reshard":
        return

    # resolve config
    path = "generation" if entrypoint == EntryPoint.EVAL else "policy.generation"
    megatron = policy.get("megatron_cfg") if policy else None
    automodel = policy.get("automodel_cfg") if policy else None
    megatron_enabled = is_megatron_enabled(megatron)
    automodel_enabled = is_automodel_enabled(automodel)
    backend = generation.get("backend")
    colocated = generation.get("colocated")
    vllm_kwargs = cast("VllmConfig", generation).get("vllm_kwargs") or {}
    speculative = vllm_kwargs.get("speculative_config")

    # legacy ppo
    if entrypoint == EntryPoint.PPO:
        raise_unsupported_feature(
            feature="policy.generation.refit_transport=nccl_reshard",
            condition="using legacy PPO",
            suggestion="set policy.generation.refit_transport=null.",
            tracking_url="https://github.com/NVIDIA-NeMo/RL/issues/3275",
        )

    # entrypoints without policy refits
    if policy is None or entrypoint not in (
        EntryPoint.NONE,
        EntryPoint.GRPO,
        EntryPoint.SINGLE_CONTROLLER,
        EntryPoint.DISTILLATION,
    ):
        raise_unsupported_feature(
            feature="nccl_reshard refit",
            condition=f"using {entrypoint.value}",
            suggestion=f"set {path}.refit_transport=null.",
        )

    # colocation
    if colocated and colocated["enabled"]:
        raise_unsupported_feature(
            feature="nccl_reshard refit",
            condition="using colocated generation",
            suggestion="set policy.generation.colocated.enabled=false.",
        )

    # generation backend
    if backend not in ("vllm", "megatron", "trtllm", "sglang"):
        raise_unsupported_feature(
            feature="nccl_reshard refit",
            condition=f"using policy.generation.backend={backend}",
            suggestion="set policy.generation.backend to vllm, megatron, trtllm or sglang.",
        )

    # distillation only creates a weight synchronizer for managed vLLM refits
    if entrypoint == EntryPoint.DISTILLATION and (
        backend != "vllm" or not policy.get("offload_policy_before_refit")
    ):
        raise_unsupported_feature(
            feature="nccl_reshard refit",
            condition="using distillation without both vLLM and policy offloading",
            suggestion="use vLLM with policy.offload_policy_before_refit=true or set policy.generation.refit_transport=null.",
        )

    # training backend
    if not megatron_enabled or automodel_enabled:
        raise_unsupported_feature(
            feature="nccl_reshard refit",
            condition="training without Megatron",
            suggestion="set policy.megatron_cfg.enabled=true and policy.automodel_cfg.enabled=false.",
        )

    # expert placement is fixed during refit setup
    if backend == "vllm" and vllm_kwargs.get("enable_eplb"):
        raise_unsupported_feature(
            feature="dynamic expert load balancing",
            condition="using nccl_reshard refit",
            suggestion="set policy.generation.vllm_kwargs.enable_eplb=false.",
        )

    # refit finalizes only the target model
    if isinstance(speculative, dict):
        # vLLM can infer the method from the draft checkpoint
        method = speculative.get("method")
        num_tokens = speculative.get("num_speculative_tokens")
        carries_draft_weights = is_speculator_type(method) or (
            method is None and speculative.get("model") is not None
        )
        if carries_draft_weights and (num_tokens is None or num_tokens > 0):
            raise_unsupported_feature(
                feature="co-trained draft weights",
                condition="using nccl_reshard refit",
                suggestion="set policy.generation.vllm_kwargs.speculative_config.num_speculative_tokens=0 or use collective refit.",
            )

    # bulk transfers bypass the modelopt weight loaders
    if generation.get("real_quant"):
        raise_unsupported_feature(
            feature="policy.generation.real_quant",
            condition="using nccl_reshard refit",
            suggestion="set policy.generation.real_quant=false.",
        )

    # simulated quantization
    for key, quant in (
        ("policy.quant_cfg", policy.get("quant_cfg")),
        ("policy.generation.quant_cfg", generation.get("quant_cfg")),
    ):
        if quant is not None:
            raise_unsupported_feature(
                feature=key,
                condition="using nccl_reshard refit",
                suggestion=f"set {key}=null.",
            )

    # expert tensor parallelism
    etp = megatron.get("expert_tensor_parallel_size", 1)
    if (backend == "vllm" and etp != 1) or (
        backend == "trtllm" and etp not in (1, None)
    ):
        raise_unsupported_feature(
            feature=f"policy.megatron_cfg.expert_tensor_parallel_size={etp}",
            condition=f"using nccl_reshard refit with {backend} generation",
            suggestion="set policy.megatron_cfg.expert_tensor_parallel_size=1.",
        )

    # custom pipeline layout
    if megatron.get("pipeline_model_parallel_layout") is not None:
        raise_unsupported_feature(
            feature="custom pipeline layouts",
            condition="using nccl_reshard refit",
            suggestion="unset policy.megatron_cfg.pipeline_model_parallel_layout.",
        )

    # virtual pipeline parallelism
    if megatron.get("virtual_pipeline_model_parallel_size") not in (None, 1):
        raise_unsupported_feature(
            feature="virtual pipeline parallelism",
            condition="using nccl_reshard refit",
            suggestion="set policy.megatron_cfg.virtual_pipeline_model_parallel_size=1.",
        )

    # pipeline stage accounting
    for key in (
        "account_for_embedding_in_pipeline_split",
        "account_for_loss_in_pipeline_split",
    ):
        if megatron.get(key):
            raise_unsupported_feature(
                feature=f"policy.megatron_cfg.{key}",
                condition="using nccl_reshard refit",
                suggestion=f"set policy.megatron_cfg.{key}=false.",
            )

    # vllm destination
    if backend == "vllm":
        # resolve config
        vllm = cast("VllmConfig", generation).get("vllm_cfg") or {}
        precision = vllm.get("precision")

        # weight precision
        if precision not in (
            None,
            "auto",
            "bf16",
            "bfloat16",
            "fp8",
            "half",
            "float16",
            "float",
            "float32",
        ):
            raise_unsupported_feature(
                feature=f"policy.generation.vllm_cfg.precision={precision}",
                condition="using nccl_reshard refit",
                suggestion="set policy.generation.vllm_cfg.precision to auto, bf16, float16, float32 or fp8.",
            )

        # pipeline parallelism
        if vllm.get("pipeline_parallel_size", 1) != 1:
            raise_unsupported_feature(
                feature="vLLM generation pipeline parallelism",
                condition="using nccl_reshard refit",
                suggestion="set policy.generation.vllm_cfg.pipeline_parallel_size=1.",
            )

    # megatron destination
    elif backend == "megatron":
        # resolve config
        mcore = cast("MCoreGenerationConfig", generation)
        mcore_generation = {**megatron, **(mcore.get("mcore_generation_config") or {})}
        gen_fp8 = mcore_generation.get("fp8_cfg") or {}

        # pipeline parallelism
        if mcore_generation.get("pipeline_model_parallel_size", 1) != 1:
            raise_unsupported_feature(
                feature="Megatron generation pipeline parallelism",
                condition="using nccl_reshard refit",
                suggestion="set policy.generation.mcore_generation_config.pipeline_model_parallel_size=1.",
            )

        # fp8 recipe
        if gen_fp8.get("enabled") and gen_fp8.get("fp8_recipe") not in (
            "mxfp8",
            "blockwise",
        ):
            raise_unsupported_feature(
                feature=f"Megatron generation with fp8_recipe={gen_fp8.get('fp8_recipe')}",
                condition="using nccl_reshard refit",
                suggestion="set policy.generation.mcore_generation_config.fp8_cfg.fp8_recipe to mxfp8 or blockwise.",
            )

    # trtllm shares the pipeline layout across prefill and decode
    elif backend == "trtllm":
        trtllm = generation.get("trtllm_cfg") or {}
        if int(trtllm.get("pipeline_parallel_size", 1) or 1) != 1:
            raise_unsupported_feature(
                feature="TRT-LLM generation pipeline parallelism",
                condition="using nccl_reshard refit",
                suggestion="set policy.generation.trtllm_cfg.pipeline_parallel_size=1.",
            )

    # sglang destination supports dense bf16 weights on one engine
    elif backend == "sglang":
        # resolve config
        sglang = cast("SGLangConfig", generation)["sglang_cfg"]
        server = sglang["sglang_server_config"]
        condition = "using nccl_reshard refit with SGLang generation"

        # training precision
        if policy.get("precision") != "bfloat16" or (megatron.get("fp8_cfg") or {}).get(
            "enabled"
        ):
            raise_unsupported_feature(
                feature="non-BF16 or FP8 training",
                condition=condition,
                suggestion="set policy.precision=bfloat16 and policy.megatron_cfg.fp8_cfg.enabled=false.",
            )

        # the bulk path sends frozen base FFN shards, not the merged lora export
        if is_lora_enabled(policy):
            raise_unsupported_feature(
                feature="Megatron PEFT/LoRA",
                condition=condition,
                suggestion="set policy.generation.refit_transport=null.",
            )

        # generation dtype
        if sglang.get("dtype") != "bfloat16":
            raise_unsupported_feature(
                feature=f"policy.generation.sglang_cfg.dtype={sglang.get('dtype')}",
                condition=condition,
                suggestion="set policy.generation.sglang_cfg.dtype=bfloat16.",
            )

        # kv cache quantization
        if sglang.get("kv_cache_dtype") not in (None, "auto", "bf16", "bfloat16"):
            raise_unsupported_feature(
                feature="a quantized KV cache",
                condition=condition,
                suggestion="set policy.generation.sglang_cfg.kv_cache_dtype=auto.",
            )

        # generation parallelism
        for key in ("pp_size", "ep_size", "dp_size"):
            if sglang.get(key, 1) != 1:
                raise_unsupported_feature(
                    feature=f"policy.generation.sglang_cfg.{key}={sglang.get(key)}",
                    condition=condition,
                    suggestion=f"set policy.generation.sglang_cfg.{key}=1.",
                )

        # multiple engines
        if server.get("num_gpus") not in (None, sglang["tp_size"]):
            raise_unsupported_feature(
                feature="multiple SGLang engines",
                condition=condition,
                suggestion="set policy.generation.sglang_cfg.sglang_server_config.num_gpus to tp_size.",
            )

        # in-place pause keeps requests running against the weights being replaced
        if server["pause_generation_mode"] == "in_place":
            raise_unsupported_feature(
                feature="pause_generation_mode=in_place",
                condition=condition,
                suggestion="set policy.generation.sglang_cfg.sglang_server_config.pause_generation_mode to abort or retract.",
            )

        # memory offload
        if server["needs_offload"]:
            raise_unsupported_feature(
                feature="SGLang memory offload",
                condition=condition,
                suggestion="set policy.generation.sglang_cfg.sglang_server_config.needs_offload=false.",
            )

        # cpu weight offload
        if (sglang.get("cpu_offload_gb") or 0) > 0:
            raise_unsupported_feature(
                feature="SGLang CPU weight offload",
                condition=condition,
                suggestion="set policy.generation.sglang_cfg.cpu_offload_gb=0.",
            )

        # engine recovery
        fault_tolerance = SGLangFaultToleranceConfig.model_validate(
            sglang.get("sglang_fault_tolerance_config", {})
        )
        if fault_tolerance.use_fault_tolerance:
            raise_unsupported_feature(
                feature="SGLang fault tolerance",
                condition=condition,
                suggestion="set policy.generation.sglang_cfg.sglang_fault_tolerance_config.use_fault_tolerance=false.",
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
    _check_nccl_reshard_refit(policy, generation, entrypoint=entrypoint)
