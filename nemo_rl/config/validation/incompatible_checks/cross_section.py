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
from typing import TYPE_CHECKING, cast

from pydantic import BaseModel

from nemo_rl.config.constants import LEGACY_VLLM_FP32_LM_HEAD_ENV_VAR
from nemo_rl.config.interfaces import EntryPoint
from nemo_rl.config.utils import (
    get_generation_config,
    get_policy_config,
    get_required_env_names,
    is_automodel_enabled,
    is_lora_enabled,
    is_megatron_enabled,
    is_validation_enabled,
    is_validation_sampling_overridden,
    uses_async_rollouts,
)
from nemo_rl.models import policy as policy_schema
from nemo_rl.models.generation.disagg_layout import resolve_disagg_layout
from nemo_rl.models.generation.trtllm.config import (
    resolve_role_overrides,
    role_engine_config,
)
from nemo_rl.models.generation.vllm.config import parse_nvfp4_pertoken_rollout
from nemo_rl.weight_sync.nccl_reshard_utils import (
    _speculative_config_carries_draft_weights,
    is_blockwise_fp8_param_storage,
)

if TYPE_CHECKING:
    from nemo_rl.algorithms.distillation import MasterConfig as DistillationMasterConfig
    from nemo_rl.algorithms.grpo import MasterConfig as GRPOMasterConfig
    from nemo_rl.algorithms.ppo import MasterConfig as PPOMasterConfig
    from nemo_rl.models.generation.interfaces import GenerationConfig
    from nemo_rl.models.generation.megatron.config import MCoreGenerationConfig
    from nemo_rl.models.generation.trtllm.config import TrtllmConfig
    from nemo_rl.models.generation.vllm.config import VllmConfig
    from nemo_rl.models.policy import PolicyConfig


def _check_validation_sampling(
    config: BaseModel,
    generation: GenerationConfig | None,
    *,
    entrypoint: EntryPoint,
) -> None:
    """Require a validation path that consumes the sampling overrides."""
    if generation is None or not is_validation_sampling_overridden(generation):
        return

    # resolve config
    validation_sampling_enabled = (
        entrypoint in (EntryPoint.GRPO, EntryPoint.SINGLE_CONTROLLER)
        and getattr(config, "ppo", None) is None
        and is_validation_enabled(config.grpo)
    )

    # unused validation sampling overrides
    if not validation_sampling_enabled:
        if entrypoint == EntryPoint.EVAL:
            path = "generation"
        else:
            path = "policy.generation"
        raise ValueError(
            f"This run does not use {path}.val_temperature, val_top_p or val_top_k, "
            "so set them equal to temperature, top_p and top_k, respectively."
        )


def _check_resources(
    config: BaseModel, generation: GenerationConfig | None, *, entrypoint: EntryPoint
) -> None:
    """Check the node and GPU budget for training, generation and auxiliary models."""
    if generation is None or entrypoint not in (
        EntryPoint.GRPO,
        EntryPoint.PPO,
        EntryPoint.DISTILLATION,
    ):
        return

    # resolve config
    legacy = cast(
        "GRPOMasterConfig | PPOMasterConfig | DistillationMasterConfig", config
    )
    cluster = legacy.cluster
    colocated = generation["colocated"]
    policy_nodes = cluster.num_nodes
    policy_gpus = cluster.gpus_per_node
    opd = getattr(config, "on_policy_distillation", None)
    enable_opd_teachers = (
        entrypoint == EntryPoint.GRPO
        and opd is not None
        and opd.enabled
        and opd.non_colocated_teachers is not None
        and opd.non_colocated_teachers.enabled
    )

    # reward model
    if entrypoint in (
        EntryPoint.GRPO,
        EntryPoint.PPO,
    ) and "reward_model" in get_required_env_names(legacy.data):
        reward = legacy.env["reward_model"]["resources"]
        if cluster.num_nodes == 1:
            policy_gpus -= reward["gpus_per_node"]
        else:
            policy_nodes -= reward["num_nodes"]
        if policy_nodes <= 0 or policy_gpus <= 0:
            raise ValueError(
                "The reward model must leave nodes and GPUs for the policy. "
                f"Got policy_nodes={policy_nodes}, policy_gpus={policy_gpus}, "
                f"cluster.num_nodes={cluster.num_nodes}, cluster.gpus_per_node={cluster.gpus_per_node}, "
                f"reward_nodes={cluster.num_nodes - policy_nodes}, "
                f"reward_gpus_on_shared_node={cluster.gpus_per_node - policy_gpus}."
            )

    # non-colocated teachers
    if enable_opd_teachers and not uses_async_rollouts(config, generation):
        raise ValueError("Non-colocated OPD teachers require async rollouts.")

    # non-colocated generation
    # GRPO setup checks the remaining nodes after resolving teacher overrides and shared checkpoints.
    if not colocated["enabled"] and not enable_opd_teachers:
        # resolve config
        resources = colocated.get("resources") or {}
        nodes = resources.get("num_nodes")
        gpus = resources.get("gpus_per_node")
        path = "policy.generation.colocated.resources"

        # shared node
        if policy_nodes == 1:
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
                    f"reward_gpus={cluster.gpus_per_node - policy_gpus}, "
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
    config: BaseModel, policy: PolicyConfig | None, generation: GenerationConfig | None
) -> None:
    """Check how the rollout engine receives the trainer's adapters."""
    if policy is None or generation is None or not is_lora_enabled(policy):
        return

    # resolve config
    automodel = policy.get("automodel_cfg")
    lora = automodel.get("lora_cfg") if is_automodel_enabled(automodel) else None
    mode = generation.get("lora_refit_mode")
    async_engine = uses_async_rollouts(config, generation)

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
    if mode == "native":
        if generation["backend"] != "vllm":
            raise ValueError(
                "Native LoRA refit requires policy.generation.backend=vllm. "
                "Use lora_refit_mode=merged with other rollout backends."
            )

        generation = cast("VllmConfig", generation)
        vllm = generation["vllm_cfg"]
        vllm_kwargs = generation.get("vllm_kwargs") or {}

        # training backend
        if lora is None or lora["enabled"] is not True:
            raise ValueError(
                "Native LoRA refit currently requires the Automodel LoRA policy. "
                "Set policy.generation.lora_refit_mode=merged for Megatron LoRA."
            )

        # adapter options
        if lora.get("use_dora"):
            raise ValueError(
                "Native LoRA refit does not support use_dora=true because vLLM "
                "cannot apply the additional trainable magnitude vector."
            )
        if lora.get("moe_rank_scaling"):
            raise ValueError(
                "Native LoRA refit does not support moe_rank_scaling=true because "
                "vLLM currently accepts one adapter rank and scaling factor."
            )

        # training precision
        if policy["precision"] not in (
            "bfloat16",
            "bf16",
            "float16",
            "fp16",
        ):
            raise ValueError(
                "Native LoRA refit currently supports bfloat16 or float16 policy "
                f"precision, got {policy['precision']!r}."
            )

        # refit transport
        if generation.get("refit_transport") is not None:
            raise ValueError(
                "Native LoRA refit currently supports only the topology-default "
                "collective/non-colocated or CUDA-IPC/colocated transport. Set "
                "policy.generation.refit_transport=null, or opt into merged refit."
            )

        # rollout engine
        if async_engine:
            raise ValueError(
                "Native LoRA refit does not yet support vllm_cfg.async_engine=true."
            )
        if vllm.get("expose_http_server"):
            raise ValueError(
                "Native LoRA refit does not yet support vLLM's exposed HTTP server "
                "because every request must carry the in-memory LoRARequest."
            )

        # discard weights on sleep
        if vllm.get("discard_weights_on_sleep") is True:
            raise ValueError(
                "Native LoRA refit does not support vllm_cfg.discard_weights_on_sleep=true "
                "because it streams only adapter tensors and cannot restore discarded "
                "base weights."
            )

        # quantized rollouts
        if generation.get("real_quant") or generation.get("quant_cfg"):
            raise ValueError(
                "Native LoRA refit does not yet support quantized rollout models."
            )

        # speculative decoding
        speculative = vllm_kwargs.get("speculative_config")
        speculative_decoding_enabled = speculative is not None and not (
            isinstance(speculative, Mapping)
            and int(speculative.get("num_speculative_tokens", 0)) == 0
        )
        if speculative_decoding_enabled:
            raise ValueError(
                "Native LoRA refit does not yet support speculative decoding."
            )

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
        lora_dtype_by_precision = {
            "bfloat16": "bfloat16",
            "bf16": "bfloat16",
            "float16": "float16",
            "fp16": "float16",
        }
        lora_dtype = lora_dtype_by_precision[precision]
        rollout_precision = vllm.get("precision")
        if (
            not isinstance(rollout_precision, str)
            or lora_dtype_by_precision.get(rollout_precision) != lora_dtype
        ):
            raise ValueError(
                "Native LoRA refit requires matching policy and vLLM precision, got "
                f"policy={precision!r} and vLLM={rollout_precision!r}."
            )
        configured_lora_dtype = vllm_kwargs.get("lora_dtype")
        if configured_lora_dtype not in (None, "auto", lora_dtype):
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
    policy: PolicyConfig | None, generation: GenerationConfig | None
) -> None:
    """Require the trainer and rollout engine to use matching head precision."""
    if policy is None or generation is None or generation.get("backend") != "vllm":
        return
    generation = cast("VllmConfig", generation)
    vllm = generation.get("vllm_cfg")
    if vllm is None:
        return

    # resolve config
    megatron = policy.get("megatron_cfg")
    megatron_enabled = is_megatron_enabled(megatron)
    automodel = policy.get("automodel_cfg")
    automodel_enabled = is_automodel_enabled(automodel)
    megatron_fp32_value = megatron.get("fp32_lm_head") if megatron_enabled else None
    megatron_fp32 = bool(megatron_fp32_value)
    vllm_fp32 = bool(vllm.get("fp32_lm_head"))
    env_vars = vllm.get("env_vars") or {}

    # legacy environment override
    if LEGACY_VLLM_FP32_LM_HEAD_ENV_VAR in env_vars:
        raise ValueError(
            f"{LEGACY_VLLM_FP32_LM_HEAD_ENV_VAR} is no longer read; configure "
            "the fp32 LM head with policy.generation.vllm_cfg.fp32_lm_head "
            "instead."
        )

    # head dtype overrides
    for name, overrides in (
        ("policy.hf_config_overrides", policy.get("hf_config_overrides")),
        (
            "policy.generation.vllm_kwargs.hf_overrides",
            (generation.get("vllm_kwargs") or {}).get("hf_overrides"),
        ),
    ):
        if isinstance(overrides, dict) and "head_dtype" in overrides:
            raise ValueError(
                f"{name}.head_dtype is not supported; set "
                "policy.generation.vllm_cfg.fp32_lm_head instead."
            )

    # matching the trainer and rollout LM-head dtypes reduces logprob drift
    if automodel_enabled and vllm_fp32:
        raise ValueError(
            "policy.generation.vllm_cfg.fp32_lm_head=true is only supported "
            "with the Megatron trainer because Automodel has no matching "
            "policy.automodel_cfg fp32 LM-head implementation."
        )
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
    """Check the training backend for per-token NVFP4 rollout."""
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
    if rollout is not None:
        if not megatron_enabled:
            raise ValueError(
                "generation.nvfp4_pertoken_rollout requires the Megatron "
                "training backend (policy.megatron_cfg.enabled=true)."
            )

        # transformer engine precision settings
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


def _check_nccl_reshard_refit_support(
    policy: PolicyConfig | None,
    generation: GenerationConfig | None,
    *,
    entrypoint: EntryPoint,
) -> None:
    """Report all incompatible source and destination settings in one error."""
    if (
        entrypoint not in (EntryPoint.GRPO, EntryPoint.SINGLE_CONTROLLER)
        or policy is None
        or generation is None
        or generation.get("refit_transport") != "nccl_reshard"
    ):
        return

    # resolve config
    megatron = policy.get("megatron_cfg")
    automodel = policy.get("automodel_cfg")
    megatron_enabled = is_megatron_enabled(megatron)
    automodel_enabled = is_automodel_enabled(automodel)
    vllm = generation.get("vllm_cfg") or {}
    vllm_kwargs = generation.get("vllm_kwargs") or {}
    backend = generation.get("backend")
    violations: list[str] = []

    # colocation
    if generation.get("colocated", {}).get("enabled", False):
        violations.append(
            "policy.generation.colocated.enabled must be False "
            "(nccl_reshard_refit is only for disaggregated train/gen)."
        )

    # destination backend
    if backend not in ("vllm", "megatron", "trtllm"):
        violations.append(
            f"policy.generation.backend must be 'vllm', 'megatron' or 'trtllm' (got {backend!r})."
        )

    # dynamic expert load balancing
    if backend == "vllm" and vllm_kwargs.get("enable_eplb"):
        violations.append(
            "policy.generation.vllm_kwargs.enable_eplb must be False "
            "(nccl_reshard_refit fixes the expert->rank mapping at setup; "
            "dynamic expert load balancing can change ownership afterwards)."
        )

    # reload refit
    if vllm.get("refit_with_reload_api"):
        violations.append(
            "policy.generation.vllm_cfg.refit_with_reload_api=true is "
            "explicitly unsupported with refit_transport='nccl_reshard' "
            "(nccl_reshard_refit is its own refit path and does not use "
            "vLLM's reload_weights API)."
        )

    # draft weight finalization
    speculative = vllm_kwargs.get("speculative_config")
    if _speculative_config_carries_draft_weights(speculative):
        assert isinstance(speculative, dict)
        violations.append(
            "policy.generation.vllm_kwargs.speculative_config.method must not be "
            f"{speculative.get('method')!r} "
            "(nccl_reshard_refit finalizes the target model only; co-trained "
            "drafter weights would stay partially finalized after every refit)."
        )

    # real quantization
    if generation.get("real_quant"):
        violations.append(
            "policy.generation.real_quant must be False "
            "(nccl_reshard_refit's bulk xferdtensor writes bypass the "
            "layerwise-reload weight loaders that ModelOpt real quant requires)."
        )

    # simulated quantization
    for key, quant in (
        ("policy.quant_cfg", policy.get("quant_cfg")),
        ("policy.generation.quant_cfg", generation.get("quant_cfg")),
    ):
        if quant is not None:
            violations.append(
                f"{key} must be null (nccl_reshard_refit's bulk xferdtensor "
                "writes skip ModelOpt weight folding and amax export)."
            )

    # training backend
    if not megatron_enabled:
        violations.append(
            "policy.megatron_cfg.enabled must be True "
            "(this initial version supports the Megatron train backend only)."
        )
    if automodel_enabled:
        violations.append(
            "policy.automodel_cfg.enabled must be False "
            "(this initial version supports the Megatron train backend only)."
        )

    if megatron_enabled:
        etp = megatron.get("expert_tensor_parallel_size", 1)

        # expert tensor parallelism
        if (backend == "vllm" and etp != 1) or (
            backend == "trtllm" and etp not in (1, None)
        ):
            backend_name = "vLLM" if backend == "vllm" else "TRT-LLM"
            violations.append(
                "policy.megatron_cfg.expert_tensor_parallel_size must be 1 "
                f"for {backend_name} generation until ETP is fully tested (got {etp})."
            )

        # pipeline layout
        if megatron.get("pipeline_model_parallel_layout") is not None:
            violations.append(
                "policy.megatron_cfg.pipeline_model_parallel_layout must be unset."
            )
        vpp = megatron.get("virtual_pipeline_model_parallel_size")
        if vpp not in (None, 1):
            violations.append(
                "policy.megatron_cfg.virtual_pipeline_model_parallel_size must be "
                f"None or 1 (got {vpp})."
            )
        if megatron.get("account_for_embedding_in_pipeline_split", False):
            violations.append(
                "policy.megatron_cfg.account_for_embedding_in_pipeline_split must be False."
            )
        if megatron.get("account_for_loss_in_pipeline_split", False):
            violations.append(
                "policy.megatron_cfg.account_for_loss_in_pipeline_split must be False."
            )

        # training storage
        fp8 = megatron.get("fp8_cfg", {}) or {}
        fp8_param = fp8.get("fp8_param", False)
        if fp8_param and not fp8.get("enabled", False):
            violations.append(
                "policy.megatron_cfg.fp8_cfg.fp8_param=True requires "
                "policy.megatron_cfg.fp8_cfg.enabled=True."
            )

        # vllm destination precision
        if backend == "vllm":
            gen_precision = vllm.get("precision", None)
            if gen_precision not in (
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
                violations.append(
                    f"policy.generation.vllm_cfg.precision={gen_precision!r} is not "
                    "supported by nccl_reshard_refit (use 'auto', 'bf16'/'bfloat16', "
                    "'half'/'float16', 'float'/'float32', 'fp8', or leave unset)."
                )
            # mxfp8 wire precision
            if (
                gen_precision == "fp8"
                and vllm.get("is_mx", False)
                and not fp8_param
                and policy.get("precision") not in ("bfloat16", "float16")
            ):
                violations.append(
                    "policy.generation.vllm_cfg.is_mx=True with unquantized training "
                    "storage requires policy.precision='bfloat16' or 'float16' "
                    f"(got {policy.get('precision')!r}); vLLM's MXFP8 quantizer "
                    "rejects FP32 wire buffers."
                )
            if is_blockwise_fp8_param_storage(dict(fp8)) and (
                gen_precision != "fp8" or vllm.get("is_mx", False)
            ):
                # the misc refit stream still carries physical fp8 weights
                violations.append(
                    "Blockwise FP8 training storage requires "
                    "policy.generation.vllm_cfg.precision='fp8' and is_mx=False "
                    "because the unchanged misc refit stream contains physical "
                    "FP8 weights and scale_inv tensors."
                )

        # megatron destination layout
        if backend == "megatron":
            mcore = cast("MCoreGenerationConfig", generation)
            mcore_generation = {
                **megatron,
                **(mcore.get("mcore_generation_config") or {}),
            }
            gen_pp = mcore_generation.get("pipeline_model_parallel_size", 1)
            if gen_pp != 1:
                violations.append(
                    "policy.generation.mcore_generation_config."
                    "pipeline_model_parallel_size must be 1 for nccl_reshard refit "
                    f"(got {gen_pp})."
                )

            gen_fp8 = mcore_generation.get("fp8_cfg", {}) or {}
            if gen_fp8.get("enabled") and gen_fp8.get("fp8_recipe") not in (
                "mxfp8",
                "blockwise",
            ):
                violations.append(
                    "Megatron-generation nccl_reshard refit supports BF16, MXFP8, or blockwise FP8 "
                    "inference weights; policy.generation.mcore_generation_config."
                    "fp8_cfg.fp8_recipe must be 'mxfp8' or 'blockwise' when FP8 is enabled."
                )

            if (
                gen_fp8.get("enabled")
                and gen_fp8.get("fp8_recipe") == "blockwise"
                and mcore_generation.get("transformer_impl") == "inference_optimized"
            ):
                violations.append(
                    "Blockwise FP8 Megatron destinations require Transformer Engine "
                    "storage, not transformer_impl='inference_optimized'."
                )

            # refits do not reset the first-microbatch flag that refreshes the TE FP8 cache
            if (
                gen_fp8.get("enabled")
                and not gen_fp8.get("fp8_param")
                and mcore_generation.get("transformer_impl") != "inference_optimized"
                and not (mcore_generation.get("model_overrides") or {}).get(
                    "disable_parameter_transpose_cache"
                )
            ):
                violations.append(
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
            # Idempotent, so an already-resolved config passes through as is.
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
                violations.append(
                    f"policy.generation.{label}: "
                    f"moe_expert_parallel_size ({ep}) must equal tensor_parallel_size "
                    f"({tp}) for nccl_reshard_refit (pure expert parallelism)."
                )
            if int(kwargs.get("pipeline_parallel_size", 1) or 1) != 1:
                violations.append(
                    f"policy.generation.{label}: pipeline_parallel_size must be 1 "
                    "for nccl_reshard_refit (this initial version)."
                )

    # vllm parallelism
    if backend == "vllm":
        gen_tp = vllm.get("tensor_parallel_size", 1)
        gen_ep = vllm.get("expert_parallel_size", 1)
        gen_pp = vllm.get("pipeline_parallel_size", 1)
        if gen_ep > 1 and (gen_tp < 1 or gen_ep % gen_tp != 0):
            violations.append(
                "policy.generation.vllm_cfg.expert_parallel_size must be a multiple "
                f"of tensor_parallel_size (got ep={gen_ep}, tp={gen_tp})."
            )
        if gen_pp != 1:
            violations.append(
                f"policy.generation.vllm_cfg.pipeline_parallel_size must be 1 (got {gen_pp})."
            )

    if violations:
        raise ValueError(
            "nccl_reshard_refit cannot be enabled with the current config:\n"
            + "\n".join(f"  - {v}" for v in violations)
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
    _check_lora_refit(config, policy, generation)
    _check_fp32_lm_head(policy, generation)
    _check_nvfp4_rollout(policy, generation)
    _check_nccl_reshard_refit_support(policy, generation, entrypoint=entrypoint)
