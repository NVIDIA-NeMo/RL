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

import math
from typing import TYPE_CHECKING, cast

from pydantic import BaseModel

from nemo_rl.config.constants import NATIVE_LORA_DTYPE_BY_PRECISION
from nemo_rl.config.interfaces import EntryPoint
from nemo_rl.config.utils import (
    get_generation_config,
    get_policy_config,
    get_policy_configs,
    get_reward_model_config,
    get_reward_model_reservation,
    is_automodel_enabled,
    is_blockwise_fp8_param_storage,
    is_lora_enabled,
    is_megatron_enabled,
    is_validation_enabled,
    is_validation_sampling_overridden,
    uses_async_rollouts,
    uses_reward_model,
)
from nemo_rl.models import policy as policy_schema
from nemo_rl.models.generation.disagg_layout import resolve_disagg_layout
from nemo_rl.models.generation.trtllm.config import (
    resolve_role_overrides,
    role_engine_config,
)
from nemo_rl.models.generation.vllm.config import parse_nvfp4_pertoken_rollout

if TYPE_CHECKING:
    from nemo_rl.models.generation.interfaces import GenerationConfig
    from nemo_rl.models.generation.megatron.config import MCoreGenerationConfig
    from nemo_rl.models.generation.trtllm.config import TrtllmConfig
    from nemo_rl.models.generation.vllm.config import VllmConfig
    from nemo_rl.models.policy import Fp8Config, PolicyConfig


def _check_validation_sampling(
    config: BaseModel,
    generation: GenerationConfig | None,
    *,
    entrypoint: EntryPoint,
) -> None:
    """Check validation sampling settings for the selected rollout path."""
    if generation is None:
        return

    # resolve config
    grpo = getattr(config, "grpo", None)
    validation_sampling_enabled = (
        entrypoint in (EntryPoint.GRPO, EntryPoint.SINGLE_CONTROLLER)
        and grpo is not None
        and is_validation_enabled(grpo)
    )

    # unused validation sampling overrides
    if not validation_sampling_enabled and is_validation_sampling_overridden(
        generation
    ):
        if entrypoint == EntryPoint.EVAL:
            path = "generation"
        else:
            path = "policy.generation"
        raise ValueError(
            f"This run does not use {path}.val_temperature, val_top_p or val_top_k, "
            "so set them equal to temperature, top_p and top_k, respectively."
        )

    # sglang validation sampling
    if (
        entrypoint == EntryPoint.SINGLE_CONTROLLER
        and validation_sampling_enabled
        and generation["backend"] == "sglang"
    ):
        val_temperature = generation["val_temperature"]
        val_top_k = generation["val_top_k"]
        if not math.isfinite(val_temperature) or val_temperature < 0:
            raise ValueError("SGLang val_temperature must be finite and nonnegative")
        if not 0 < generation["val_top_p"] <= 1:
            raise ValueError("SGLang val_top_p must be in (0, 1]")
        # SGLang normalizes temperatures below its sampling epsilon to top_k=1.
        if (
            val_temperature >= 1e-6
            and val_top_k is not None
            and val_top_k != -1
            and val_top_k < 1
        ):
            raise ValueError("SGLang val_top_k must be null, -1 or positive")


def _check_resources(
    config: BaseModel, generation: GenerationConfig | None, *, entrypoint: EntryPoint
) -> None:
    """Check the node and GPU budget for training, generation and auxiliary models."""
    if generation is None or entrypoint not in (
        EntryPoint.GRPO,
        EntryPoint.PPO,
        EntryPoint.DISTILLATION,
        EntryPoint.SINGLE_CONTROLLER,
    ):
        return

    cluster = getattr(config, "cluster", None)
    if cluster is None:
        return

    # resolve config
    opd = getattr(config, "on_policy_distillation", None)
    value = getattr(config, "value", None)
    teachers = opd.non_colocated_teachers if opd is not None and opd.enabled else None
    teachers_enabled = teachers is not None and teachers.enabled
    dedicated_value = bool(value and value.get("dedicated"))
    reward_model_enabled = uses_reward_model(config, entrypoint=entrypoint)
    reward_model = get_reward_model_config(config) if reward_model_enabled else None
    colocated = generation["colocated"]
    reward_nodes, reward_gpus = get_reward_model_reservation(
        reward_model, cluster.num_nodes
    )
    policy_nodes = cluster.num_nodes - reward_nodes
    policy_gpus = cluster.gpus_per_node - reward_gpus
    grpo_teachers = entrypoint == EntryPoint.GRPO and teachers_enabled

    # reward model
    if reward_model_enabled:
        if reward_model is None:
            raise ValueError("A reward_model dataset requires env.reward_model.")
        reward = reward_model["resources"]
        rm_nodes = reward["num_nodes"]
        rm_gpus = reward["gpus_per_node"]

        # reward model placement
        if rm_nodes <= 0 or rm_gpus <= 0:
            raise ValueError(
                "env.reward_model.resources requires positive num_nodes and "
                f"gpus_per_node; got num_nodes={rm_nodes}, gpus_per_node={rm_gpus}."
            )
        if rm_gpus > cluster.gpus_per_node:
            raise ValueError(
                f"env.reward_model.resources.gpus_per_node={rm_gpus} exceeds "
                f"cluster.gpus_per_node={cluster.gpus_per_node}."
            )
        if cluster.num_nodes == 1 and rm_nodes != 1:
            raise ValueError(
                f"env.reward_model.resources.num_nodes={rm_nodes} exceeds cluster.num_nodes=1."
            )

        # single controller scores one sample at a time
        if entrypoint == EntryPoint.SINGLE_CONTROLLER:
            automodel = reward_model.get("automodel_cfg") or {}
            tp = automodel.get("tensor_parallel_size", 1)
            cp = automodel.get("context_parallel_size", 1)
            pp = automodel.get("pipeline_parallel_size", 1)
            if min(tp, cp, pp) <= 0:
                raise ValueError(
                    "env.reward_model.automodel_cfg parallel sizes must be positive. "
                    f"Got tensor_parallel_size={tp}, context_parallel_size={cp}, "
                    f"pipeline_parallel_size={pp}."
                )
            model_parallel_size = tp * cp * pp
            rm_dp_size = rm_nodes * rm_gpus // model_parallel_size
            if rm_dp_size > 1:
                raise ValueError(
                    f"env.reward_model would run {rm_dp_size} data-parallel copies "
                    f"({rm_nodes * rm_gpus} GPUs / tensor x context x pipeline "
                    f"parallel size {model_parallel_size}). SingleController scores one "
                    "sample at a time, so extra copies add no throughput. Give the reward "
                    "model one GPU, or spread it with automodel_cfg.tensor_parallel_size, "
                    "context_parallel_size or pipeline_parallel_size."
                )

        # remaining policy resources
        if policy_nodes <= 0 or policy_gpus <= 0:
            raise ValueError(
                "The reward model must leave nodes and GPUs for the policy. "
                f"Got policy_nodes={policy_nodes}, policy_gpus={policy_gpus}, "
                f"cluster.num_nodes={cluster.num_nodes}, cluster.gpus_per_node={cluster.gpus_per_node}, "
                f"reward_nodes={reward_nodes}, "
                f"reward_gpus_on_shared_node={reward_gpus}."
            )

    # non-colocated teachers
    if grpo_teachers and not uses_async_rollouts(config, generation):
        raise ValueError("Non-colocated OPD teachers require async rollouts.")
    if entrypoint == EntryPoint.SINGLE_CONTROLLER and teachers_enabled:
        nodes_before_teachers = policy_nodes

        # teacher_worker_group imports the policy schema through the loss modules
        from nemo_rl.models.policy.teacher_worker_group import (
            create_teacher_configs_from_opd_config,
        )

        # teacher placement
        for teacher in create_teacher_configs_from_opd_config(
            opd.model_dump(exclude_none=True)
        ):
            if teacher.gpus_per_node > cluster.gpus_per_node:
                raise ValueError(
                    f"OPD teacher '{teacher.alias}' requests gpus_per_node={teacher.gpus_per_node} > "
                    f"cluster.gpus_per_node={cluster.gpus_per_node}. Each teacher placement group must fit on one node."
                )
            policy_nodes -= teacher.num_nodes

        # training nodes
        if policy_nodes <= 0:
            raise ValueError(
                "policy_nodes must be > 0 after reserving OPD teacher nodes. "
                f"Got policy_nodes={policy_nodes}, cluster.num_nodes={cluster.num_nodes}, "
                f"reward_nodes={cluster.num_nodes - nodes_before_teachers}, "
                f"teacher_nodes={nodes_before_teachers - policy_nodes}."
            )

    # dedicated critic
    if entrypoint == EntryPoint.SINGLE_CONTROLLER and dedicated_value:
        # resolve config
        resources = value.get("resources")
        value_nodes = resources.num_nodes if resources is not None else None

        # generation placement
        if colocated["enabled"]:
            raise ValueError("value.dedicated=true requires non-colocated generation")

        # critic nodes
        if value_nodes is None or value_nodes < 1:
            raise ValueError(
                f"value.dedicated=true requires value.resources.num_nodes >= 1, got {value_nodes}."
            )

        # generation nodes
        inference = colocated.get("resources") or {}
        inference_gpus = inference.get("gpus_per_node")
        if inference_gpus != cluster.gpus_per_node:
            raise ValueError(
                "value.dedicated=true requires generation to use full nodes. "
                f"Got policy.generation.colocated.resources.gpus_per_node={inference_gpus}, "
                f"cluster.gpus_per_node={cluster.gpus_per_node}."
            )

        # policy nodes
        inference_nodes = inference.get("num_nodes") or 1
        remaining_policy_nodes = policy_nodes - value_nodes - inference_nodes
        if remaining_policy_nodes < 1:
            raise ValueError(
                "cluster.num_nodes must leave at least one full policy node after "
                "reserving nodes for generation, the dedicated critic and any reward model. "
                f"Got cluster.num_nodes={cluster.num_nodes}, remaining_policy_nodes={remaining_policy_nodes}, "
                f"value_nodes={value_nodes}, inference_nodes={inference_nodes}, reward_nodes={reward_nodes}."
            )

    # non-colocated generation
    # GRPO setup checks the remaining nodes after resolving teacher overrides and shared checkpoints.
    if not colocated["enabled"] and not grpo_teachers:
        # resolve config
        resources = colocated.get("resources") or {}
        nodes = resources.get("num_nodes")
        gpus = resources.get("gpus_per_node")
        path = "policy.generation.colocated.resources"

        # the single controller simulator can use every node for inference
        if entrypoint == EntryPoint.SINGLE_CONTROLLER:
            if gpus is None:
                raise ValueError(
                    f"Non-colocated generation requires {path}.gpus_per_node."
                )
        elif policy_nodes == 1:
            # shared node
            if gpus is None or gpus <= 0:
                raise ValueError(
                    f"{path}.gpus_per_node must be explicitly set to a value > 0 "
                    f"when policy_nodes = 1, got {gpus}."
                )

            # inference nodes
            if nodes not in (None, 1):
                raise ValueError(
                    f"{path}.num_nodes must be 1 or set to null when policy_nodes = 1, got {nodes}."
                )

            # training gpus
            if gpus >= policy_gpus:
                raise ValueError(
                    "Not enough GPUs for training after reserving non-colocated generation resources. "
                    f"Got cluster.gpus_per_node={cluster.gpus_per_node}, "
                    f"reward_gpus={reward_gpus}, "
                    f"{path}.gpus_per_node={gpus}, training_gpus={policy_gpus - gpus}."
                )
        else:
            # dedicated inference nodes
            if nodes is None or nodes <= 0:
                raise ValueError(
                    f"{path}.num_nodes must be > 0 for multi-node generation, got {nodes}."
                )

            # full-node allocation
            if gpus != cluster.gpus_per_node:
                raise ValueError(
                    f"{path}.gpus_per_node must be explicitly set and equal to "
                    f"cluster.gpus_per_node={cluster.gpus_per_node}, got {gpus}."
                )

            # training nodes
            if nodes >= policy_nodes:
                raise ValueError(
                    "Non-colocated generation requires both training and inference resources. "
                    f"Got policy_nodes={policy_nodes}, {path}.num_nodes={nodes}, "
                    f"training_nodes={policy_nodes - nodes}."
                )


def _check_lora_refit(
    policy: PolicyConfig | None, generation: GenerationConfig | None
) -> None:
    """Check how the rollout engine receives the trainer's adapters."""
    if policy is None or generation is None or not is_lora_enabled(policy):
        return

    # resolve config
    automodel = policy.get("automodel_cfg")
    lora = automodel.get("lora_cfg") if is_automodel_enabled(automodel) else None
    mode = generation.get("lora_refit_mode")

    # refit mode
    if "lora_refit_mode" not in generation:
        raise ValueError(
            "LoRA training with rollout requires policy.generation.lora_refit_mode."
        )
    if mode not in ("native", "merged"):
        raise ValueError(
            "policy.generation.lora_refit_mode must be 'native' or 'merged'."
        )

    # native refit
    if (
        mode == "native"
        and generation["backend"] == "vllm"
        and lora is not None
        and lora["enabled"] is True
    ):
        generation = cast("VllmConfig", generation)
        vllm = generation["vllm_cfg"]
        vllm_kwargs = generation.get("vllm_kwargs") or {}

        # adapter loading
        if vllm_kwargs.get("enable_lora") is False:
            raise ValueError(
                "Native LoRA refit requires policy.generation.vllm_kwargs.enable_lora=true."
            )

        # target modules
        if lora.get("match_all_linear") and (
            lora.get("target_modules") or lora.get("exclude_modules")
        ):
            raise ValueError(
                "Automodel LoRA match_all_linear=true cannot be combined with "
                "target_modules or exclude_modules."
            )

        # adapter rank
        rank = int(lora["dim"])
        max_lora_rank = vllm_kwargs.get("max_lora_rank")
        if max_lora_rank is not None and int(max_lora_rank) < rank:
            raise ValueError(
                f"vllm_kwargs.max_lora_rank={max_lora_rank} is smaller than the "
                f"trainer LoRA rank {rank}."
            )

        # adapter precision
        precision = policy["precision"]
        lora_dtype = NATIVE_LORA_DTYPE_BY_PRECISION.get(precision)
        rollout_precision = vllm.get("precision")
        if lora_dtype is not None and (
            not isinstance(rollout_precision, str)
            or NATIVE_LORA_DTYPE_BY_PRECISION.get(rollout_precision) != lora_dtype
        ):
            raise ValueError(
                "Native LoRA refit requires matching policy and vLLM precision, got "
                f"policy={precision!r} and vLLM={rollout_precision!r}."
            )
        configured_lora_dtype = vllm_kwargs.get("lora_dtype")
        if lora_dtype is not None and configured_lora_dtype not in (
            None,
            "auto",
            lora_dtype,
        ):
            raise ValueError(
                f"vllm_kwargs.lora_dtype={configured_lora_dtype!r} does not match "
                f"policy precision {precision!r}."
            )

        # adapter capacity
        max_loras = int(vllm_kwargs.get("max_loras", 1))
        if max_loras < 1:
            raise ValueError(
                "vllm_kwargs.max_loras must be at least 1 for native LoRA."
            )
        max_cpu_loras = int(vllm_kwargs.get("max_cpu_loras", max_loras))
        if max_cpu_loras < max_loras:
            raise ValueError(
                "vllm_kwargs.max_cpu_loras must be greater than or equal to "
                "vllm_kwargs.max_loras."
            )


def _check_fp32_lm_head(
    config: BaseModel, policy: PolicyConfig | None, generation: GenerationConfig | None
) -> None:
    """Check Megatron head precision and its agreement with vLLM."""
    # resolve config
    vllm_generation = (
        cast("VllmConfig", generation)
        if generation is not None and generation.get("backend") == "vllm"
        else None
    )
    vllm = vllm_generation.get("vllm_cfg") if vllm_generation else None
    vllm_kwargs = vllm_generation.get("vllm_kwargs") if vllm_generation else None
    hf_overrides = (vllm_kwargs or {}).get("hf_overrides")

    # megatron training
    for path, block in get_policy_configs(config):
        megatron = block.get("megatron_cfg")
        if not is_megatron_enabled(megatron):
            continue

        # fp32 lm head
        if megatron.get("fp32_lm_head") not in (None, True, False):
            raise ValueError(f"{path}.megatron_cfg.fp32_lm_head must be true or false.")

        # fused linear logprobs
        if megatron.get("fp32_lm_head") and megatron.get("use_fused_linear_logprobs"):
            raise ValueError(
                f"{path}.megatron_cfg.fp32_lm_head has no effect with "
                "use_fused_linear_logprobs=true because the fused kernel bypasses "
                "the output layer. Disable one of them."
            )

    # standalone fp32 lm head
    if (
        policy is None
        and vllm is not None
        and vllm.get("fp32_lm_head")
        and isinstance(hf_overrides, dict)
        and hf_overrides.get("head_dtype", "float32") != "float32"
    ):
        raise ValueError(
            "generation.vllm_cfg.fp32_lm_head=true conflicts with hf_overrides.head_dtype="
            f"{hf_overrides['head_dtype']!r}. Remove generation.vllm_kwargs.hf_overrides.head_dtype."
        )

    # training with vllm rollouts
    if policy is not None and vllm is not None:
        # resolve config
        megatron = policy.get("megatron_cfg")
        megatron_enabled = is_megatron_enabled(megatron)
        megatron_fp32_value = megatron.get("fp32_lm_head") if megatron_enabled else None
        megatron_fp32 = bool(megatron_fp32_value)
        vllm_fp32 = bool(vllm.get("fp32_lm_head"))

        # head dtype overrides
        for name, overrides in (
            ("policy.hf_config_overrides", policy.get("hf_config_overrides")),
            ("policy.generation.vllm_kwargs.hf_overrides", hf_overrides),
        ):
            if isinstance(overrides, dict) and "head_dtype" in overrides:
                raise ValueError(
                    f"{name}.head_dtype is not supported; set "
                    "policy.generation.vllm_cfg.fp32_lm_head instead."
                )

        # matching the trainer and rollout LM-head dtypes reduces logprob drift
        if megatron_enabled and megatron_fp32 != vllm_fp32:
            raise ValueError(
                "fp32 LM head must be enabled on both Megatron training and vLLM "
                "generation or neither: "
                f"policy.megatron_cfg.fp32_lm_head={megatron_fp32_value!r} but "
                f"policy.generation.vllm_cfg.fp32_lm_head="
                f"{vllm.get('fp32_lm_head')!r}. "
                "A one-sided fp32 head increases the generation/training logprob "
                "mismatch instead of reducing it."
            )


def _check_nvfp4_rollout(
    policy: PolicyConfig | None, generation: GenerationConfig | None
) -> None:
    """Check training and generation settings for per-token NVFP4 rollout."""
    if generation is None or generation.get("nvfp4_pertoken_rollout") is None:
        return
    generation = cast("VllmConfig", generation)
    if parse_nvfp4_pertoken_rollout(generation) is None:
        return

    # resolve config
    megatron = policy.get("megatron_cfg") if policy else None
    megatron_enabled = is_megatron_enabled(megatron)
    vllm = generation.get("vllm_cfg") if generation.get("backend") == "vllm" else None
    transport = generation.get("refit_transport")

    # vllm rollout
    if vllm is not None:
        # quantization
        if generation.get("quant_cfg") is not None or generation.get("real_quant"):
            raise ValueError(
                "generation.nvfp4_pertoken_rollout is mutually exclusive with "
                "generation.quant_cfg and generation.real_quant"
            )

        # refit transport
        if transport is not None:
            raise ValueError(
                "generation.nvfp4_pertoken_rollout requires refit_transport=null"
            )

        # kv cache
        if vllm.get("kv_cache_dtype") != "auto":
            raise ValueError(
                "generation.nvfp4_pertoken_rollout requires kv_cache_dtype=auto"
            )

        # rollout precision
        if vllm.get("precision") != "bfloat16":
            raise ValueError(
                "generation.nvfp4_pertoken_rollout requires vLLM precision=bfloat16"
            )

    # transformer engine precision settings
    if policy is not None and megatron_enabled:
        fp4 = megatron.get("fp4_cfg")
        if isinstance(fp4, dict):
            fp4 = policy_schema.Fp4Config.model_validate(fp4)
        required_env = {
            "NVTE_NVFP4_ROW_SCALED_ACTIVATION": "1",
            "NVTE_NVFP4_DISABLE_RHT": "1",
            "NVTE_NVFP4_DISABLE_2D_QUANTIZATION": "1",
            "NVTE_BACKWARD_OVERRIDE": "dequantized",
        }
        env_vars = megatron.get("env_vars") or {}
        invalid_env = {
            key: env_vars.get(key)
            for key, expected in required_env.items()
            if str(env_vars.get(key)) != expected
        }
        if (
            fp4 is None
            or not fp4.enabled
            or fp4.fp4 != "e2m1"
            or fp4.fp4_recipe != "nvfp4"
            or fp4.fp4_param is not False
            or policy.get("precision") != "bfloat16"
            or policy.get("quant_cfg") is not None
            or invalid_env
            or not megatron.get("te_precision_config_file")
        ):
            raise ValueError(
                "generation.nvfp4_pertoken_rollout requires policy.precision="
                "bfloat16, policy.quant_cfg=null (TE-only training), "
                "megatron_cfg.fp4_cfg={enabled: true, fp4: e2m1, "
                "fp4_recipe: nvfp4, fp4_param: false}, a routed-expert TE "
                "precision recipe, and env_vars "
                f"{', '.join(f'{key}={value}' for key, value in required_env.items())}; "
                f"invalid env values: {invalid_env}"
            )


def _check_nccl_reshard_refit(
    policy: PolicyConfig | None,
    generation: GenerationConfig | None,
) -> None:
    """Check storage and parallelism requirements for nccl_reshard refit."""
    if (
        policy is None
        or generation is None
        or generation.get("refit_transport") != "nccl_reshard"
    ):
        return

    # resolve config
    megatron = policy.get("megatron_cfg")
    megatron_enabled = is_megatron_enabled(megatron)
    backend = generation.get("backend")

    # megatron training
    if megatron_enabled:
        # resolve config
        fp8 = megatron.get("fp8_cfg") or {}
        fp8_param = fp8.get("fp8_param", False)

        # training storage
        if fp8_param and not fp8.get("enabled", False):
            raise ValueError(
                "policy.megatron_cfg.fp8_cfg.fp8_param=True requires "
                "policy.megatron_cfg.fp8_cfg.enabled=True."
            )

        # vllm destination precision
        if backend == "vllm":
            vllm = cast("VllmConfig", generation).get("vllm_cfg") or {}
            gen_precision = vllm.get("precision")

            # mxfp8 wire precision
            if (
                gen_precision == "fp8"
                and vllm.get("is_mx", False)
                and not fp8_param
                and policy.get("precision") not in ("bfloat16", "float16")
            ):
                raise ValueError(
                    "policy.generation.vllm_cfg.is_mx=True with unquantized training "
                    "storage requires policy.precision='bfloat16' or 'float16' "
                    f"(got {policy.get('precision')!r}); vLLM's MXFP8 quantizer "
                    "rejects FP32 wire buffers."
                )

            # blockwise fp8 weights and scales
            if is_blockwise_fp8_param_storage(cast("Fp8Config", fp8)) and (
                gen_precision != "fp8" or vllm.get("is_mx", False)
            ):
                raise ValueError(
                    "Blockwise FP8 training storage requires "
                    "policy.generation.vllm_cfg.precision='fp8' and is_mx=False "
                    "because the unchanged misc refit stream contains physical "
                    "FP8 weights and scale_inv tensors."
                )

        # megatron destination storage
        elif backend == "megatron":
            mcore = cast("MCoreGenerationConfig", generation)
            mcore_generation = {
                **megatron,
                **(mcore.get("mcore_generation_config") or {}),
            }
            gen_fp8 = mcore_generation.get("fp8_cfg") or {}

            # blockwise fp8 storage
            if (
                gen_fp8.get("enabled")
                and gen_fp8.get("fp8_recipe") == "blockwise"
                and mcore_generation.get("transformer_impl") == "inference_optimized"
            ):
                raise ValueError(
                    "Blockwise FP8 Megatron destinations require Transformer Engine "
                    "storage. Set policy.generation.mcore_generation_config."
                    "transformer_impl='transformer_engine'."
                )

            # refits do not reset the first-microbatch flag that refreshes the TE FP8 cache
            if (
                gen_fp8.get("enabled")
                and gen_fp8.get("fp8_recipe") in ("mxfp8", "blockwise")
                and not gen_fp8.get("fp8_param")
                and mcore_generation.get("transformer_impl") != "inference_optimized"
                and not (mcore_generation.get("model_overrides") or {}).get(
                    "disable_parameter_transpose_cache"
                )
            ):
                raise ValueError(
                    "FP8 Megatron generation with Transformer Engine layers requires "
                    "fp8_cfg.fp8_param=True or "
                    "model_overrides.disable_parameter_transpose_cache=True in "
                    "policy.generation.mcore_generation_config for nccl_reshard "
                    "refit, so inference does not reuse stale cached FP8 weights. "
                    "A generation-side model_overrides replaces "
                    "policy.megatron_cfg.model_overrides, so copy those keys into it."
                )

    # each trtllm role needs full ep-local experts
    if backend == "trtllm":
        trtllm_generation = cast("TrtllmConfig", generation)
        if resolve_disagg_layout(trtllm_generation).enabled:
            # resolve per-role engine settings
            resolved = resolve_role_overrides(trtllm_generation)
            roles = {
                f"trtllm_cfg.{role}_engine": role_engine_config(resolved, role)
                for role in ("prefill", "decode")
            }
        else:
            roles = {"trtllm_cfg": generation.get("trtllm_cfg", {}) or {}}
        for label, kwargs in roles.items():
            tp = int(kwargs.get("tensor_parallel_size", 1) or 1)
            ep = int(kwargs.get("moe_expert_parallel_size", 1) or 1)
            if ep != tp:
                raise ValueError(
                    f"policy.generation.{label}: "
                    f"moe_expert_parallel_size ({ep}) must equal tensor_parallel_size "
                    f"({tp}) for nccl_reshard_refit (pure expert parallelism)."
                )


def check_cross_section(config: BaseModel, *, entrypoint: EntryPoint) -> None:
    """Check shared features whose compatibility depends on multiple config sections.

    Use one private helper per feature and call it once under # dispatch checks.
    Resolve common sections here. Pass config to helpers that need to read
    feature-specific settings. Keep entrypoint-specific features in algo.py.
    """
    # resolve config
    generation = get_generation_config(config)
    policy = get_policy_config(config)

    # dispatch checks
    _check_validation_sampling(config, generation, entrypoint=entrypoint)
    _check_resources(config, generation, entrypoint=entrypoint)
    _check_lora_refit(policy, generation)
    _check_fp32_lm_head(config, policy, generation)
    _check_nvfp4_rollout(policy, generation)
    _check_nccl_reshard_refit(policy, generation)
