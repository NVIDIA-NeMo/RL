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
from typing import Any

from pydantic import BaseModel

from nemo_rl.config.interfaces import EntryPoint
from nemo_rl.config.utils import (
    get_algo_config,
    get_draft_config,
    get_policy_configs,
    is_automodel_enabled,
    is_hybridep_prepadding_enabled,
    is_megatron_enabled,
    skip_policy_logprob,
    skip_reference_logprob,
)
from nemo_rl.models import policy as policy_schema


def _check_automodel(
    config: BaseModel,
    policy: policy_schema.PolicyConfig,
    *,
    path: str,
    entrypoint: EntryPoint,
) -> None:
    """Check Automodel pipeline, packing and adapter requirements."""
    automodel = policy["automodel_cfg"]
    assert is_automodel_enabled(automodel)

    # resolve config
    pp_size = automodel.get("pipeline_parallel_size", 1)
    pipeline = automodel.get("pipeline")
    if isinstance(pipeline, dict):
        pipeline = policy_schema.AutomodelPipelineConfig.model_validate(pipeline)
    packing = policy.get("sequence_packing")
    packing_enabled = bool(packing and packing["enabled"])
    automodel_kwargs = automodel.get("automodel_kwargs") or {}
    attn_implementation = automodel_kwargs.get(
        "attn_implementation", "flash_attention_2"
    )
    precision = policy.get("precision")
    fsdp_output_dtype = automodel.get("fsdp_output_dtype", "float32")
    lora = automodel.get("lora_cfg")
    draft = get_draft_config(policy)
    reward_model = policy.get("reward_model_cfg")
    dynamic_batching = policy.get("dynamic_batching")
    chunk_size = policy.get("logprob_chunk_size")
    generation = policy.get("generation")

    # value head
    if path == "value" and (
        not reward_model
        or not reward_model["enabled"]
        or reward_model["reward_model_type"] != "regression"
    ):
        raise ValueError(
            "Automodel value models require value.reward_model_cfg.enabled=true "
            "and value.reward_model_cfg.reward_model_type='regression'."
        )

    # precision
    supported_dtypes = ("float32", "float16", "bfloat16")
    if precision is not None and precision not in supported_dtypes:
        raise ValueError(f"Unknown precision for {path}: {precision}")

    # fsdp output dtype
    if fsdp_output_dtype not in supported_dtypes:
        raise ValueError(
            f"Unknown FSDP output dtype for {path}.automodel_cfg.fsdp_output_dtype: {fsdp_output_dtype}"
        )

    # pipeline parallelism
    if pp_size < 1:
        raise ValueError(
            f"{path}.automodel_cfg.pipeline_parallel_size must be >= 1, got {pp_size}."
        )

    # pipeline schedule
    if pp_size > 1 and path != "value":
        if pipeline is None:
            raise ValueError(
                f"PP > 1 requires {path}.automodel_cfg.pipeline.microbatches_per_step."
            )
        if pipeline.microbatches_per_step < pp_size:
            raise ValueError(
                f"{path}.automodel_cfg.pipeline.microbatches_per_step="
                f"{pipeline.microbatches_per_step} must be >= pipeline_parallel_size={pp_size}."
            )

        # gradient synchronization
        if "defer_fsdp_grad_sync" not in automodel:
            raise ValueError(
                f"PP > 1 requires {path}.automodel_cfg.defer_fsdp_grad_sync to be set "
                "explicitly (false is recommended)."
            )

        # logprob microbatch size
        if (
            "logprob_batch_size" in policy
            and "train_micro_batch_size" in policy
            and policy["logprob_batch_size"] != policy["train_micro_batch_size"]
        ):
            raise ValueError(
                f"PP > 1 requires {path}.logprob_batch_size ({policy['logprob_batch_size']}) "
                f"to equal {path}.train_micro_batch_size ({policy['train_micro_batch_size']})."
            )

    # automodel pipeline buffers use the training microbatch size
    if entrypoint == EntryPoint.SFT and path == "policy" and pp_size > 1:
        if config.sft.val_micro_batch_size != policy["train_micro_batch_size"]:
            raise ValueError(
                "policy.automodel_cfg.pipeline_parallel_size > 1 requires "
                "sft.val_micro_batch_size to equal policy.train_micro_batch_size, got "
                f"{config.sft.val_micro_batch_size} and {policy['train_micro_batch_size']}."
            )

    # sequence packing
    if packing_enabled:
        if precision is not None and precision not in ("float16", "bfloat16"):
            raise ValueError(
                f"{path}.sequence_packing requires precision='float16' or 'bfloat16' "
                "because FlashAttention does not support float32 inputs."
            )

        # packing relies on FlashAttention 2 honoring cu_seqlens at document boundaries
        if attn_implementation != "flash_attention_2":
            raise ValueError(
                f"{path}.sequence_packing requires attn_implementation='flash_attention_2', "
                f"but the recipe set automodel_kwargs.attn_implementation={attn_implementation}."
            )

    # single controller dynamic batching
    if (
        entrypoint == EntryPoint.SINGLE_CONTROLLER
        and path == "policy"
        and dynamic_batching is not None
        and dynamic_batching["enabled"] is True
    ):
        # resolve config
        sequence_round = dynamic_batching["sequence_length_round"]
        alignment = policy["make_sequence_length_divisible_by"]
        algo = get_algo_config(config)
        logprobs_required = not (
            skip_policy_logprob(config.loss_fn, algo)
            and skip_reference_logprob(config.loss_fn, algo)
        )

        # sequence alignment
        if sequence_round <= 0 or alignment <= 0 or sequence_round % alignment:
            raise ValueError(
                "AutoModel SC dynamic sequence_length_round must be positive and "
                "divisible by make_sequence_length_divisible_by, got "
                f"sequence_length_round={sequence_round} and make_sequence_length_divisible_by={alignment}"
            )

        # padded token budgets
        length = policy["max_total_sequence_length"]
        padded_max = (length + sequence_round - 1) // sequence_round * sequence_round
        budgets: dict[str, int | None] = {
            "train_mb_tokens": dynamic_batching.get("train_mb_tokens")
        }
        if logprobs_required:
            budgets["logprob_mb_tokens"] = dynamic_batching.get("logprob_mb_tokens")
        for key, budget in budgets.items():
            if budget is None or budget <= 0 or budget < padded_max:
                raise ValueError(
                    f"AutoModel SC dynamic {key} must fit the padded "
                    f"max_total_sequence_length ({padded_max}), got {budget}"
                )

    # lora warm start
    if lora and lora.get("restore_from") and not lora["enabled"]:
        raise ValueError(
            f"{path}.automodel_cfg.lora_cfg.restore_from is set but "
            f"{path}.automodel_cfg.lora_cfg.enabled is false. Enable LoRA to warm start from an adapter checkpoint."
        )

    # dflash has no confidence head
    if (
        draft
        and draft.enabled
        and draft.speculator_type == "dflash"
        and draft.confidence_loss_alpha != 0
    ):
        raise ValueError(
            f"{path}.draft.speculator_type=dflash requires {path}.draft.confidence_loss_alpha=0, "
            f"got {draft.confidence_loss_alpha}."
        )

    # draft initialization
    if draft and draft.enabled and draft.model_name is None:
        raise ValueError(
            f"{path}.draft.speculator_type={draft.speculator_type} requires a "
            f"pretrained draft checkpoint. Set {path}.draft.model_name."
        )

    # logits storage reuse
    if automodel.get("reuse_logits_storage"):
        # training loss: only log-prob losses run the chunked kernel
        if path == "value" or (
            path == "policy"
            and entrypoint
            in (
                EntryPoint.RM,
                EntryPoint.DISTILLATION,
                EntryPoint.XTOKEN_OFF_POLICY_DISTILLATION,
            )
        ):
            raise ValueError(
                f"{path}.automodel_cfg.reuse_logits_storage=true needs a log-prob "
                f"training loss, which the {path} loss of {entrypoint.value} is not. "
                f"Set {path}.automodel_cfg.reuse_logits_storage=false."
            )

        if chunk_size is None or chunk_size <= 0:
            raise ValueError(
                f"{path}.automodel_cfg.reuse_logits_storage=true requires a positive "
                f"{path}.logprob_chunk_size"
            )

        # sampling filters
        if generation and (
            (generation["top_k"] is not None and generation["top_k"] > 0)
            or (generation["top_p"] is not None and generation["top_p"] != 1.0)
        ):
            raise ValueError(
                f"{path}.automodel_cfg.reuse_logits_storage=true does not apply with "
                f"training top-k/top-p filtering. Set {path}.generation.top_k=null "
                f"and {path}.generation.top_p=1.0, or disable the reuse."
            )

        # score centering
        if (
            entrypoint == EntryPoint.SINGLE_CONTROLLER
            and path == "policy"
            and config.loss_fn.score_centering
        ):
            raise ValueError(
                "loss_fn.score_centering needs the original logits. Disable "
                "policy.automodel_cfg.reuse_logits_storage"
            )


def check_megatron_model(megatron: Mapping[str, Any], *, path: str) -> None:
    """Check model overrides and precision for training and inference models.

    TODO: Remove the call in merged_inference_megatron_cfg once startup
    resolves generation overrides.
    Temporary WAR until startup applies overrides before validation. Once it
    does, inline these checks in _check_megatron and remove this helper.
    Do not copy this pattern. Follow the contributing skill and add checks
    to the existing backend function without creating standalone helpers.
    """
    # resolve config
    overrides = megatron.get("model_overrides")
    fp8 = megatron.get("fp8_cfg")
    fp4 = megatron.get("fp4_cfg")
    if isinstance(fp4, dict):
        fp4 = policy_schema.Fp4Config.model_validate(fp4)

    # model overrides
    if overrides:
        first_class_fields = (
            set(policy_schema.MegatronConfig.__annotations__) | set(megatron)
        ) - {"model_overrides"}
        conflicts = sorted(set(overrides) & first_class_fields)
        if conflicts:
            conflict_paths = ", ".join(
                f"{path}.model_overrides.{name} conflicts with {path}.{name}"
                for name in conflicts
            )
            raise ValueError(
                f"{conflict_paths}. Set the first-class field directly instead."
            )

    # low precision
    if fp4 and fp4.enabled:
        if fp8 and fp8["enabled"]:
            raise ValueError(f"{path}.fp8_cfg and fp4_cfg cannot both be enabled.")

        # fp4 format
        if fp4.fp4 is None:
            raise ValueError(f"Set {path}.fp4_cfg.fp4 when FP4 is enabled.")


def check_megatron_settings(policy: policy_schema.PolicyConfig, *, path: str) -> None:
    """Check Megatron settings shared by policies and non-colocated teachers.

    TODO: Remove the check_megatron_settings call in TeacherWorkerGroup
    once startup resolves teacher overrides.
    Temporary WAR until startup applies overrides before validation. Once it
    does, inline these checks in _check_megatron and remove this helper.
    Do not copy this pattern. Follow the contributing skill and add checks
    to the existing backend function without creating standalone helpers.
    """
    megatron = policy["megatron_cfg"]
    assert is_megatron_enabled(megatron)

    # resolve config
    packing = policy.get("sequence_packing")
    packing_enabled = bool(packing and packing["enabled"])
    chunk_size = policy.get("logprob_chunk_size")
    chunking_enabled = chunk_size is not None and chunk_size > 0
    generation = policy.get("generation")
    tp_enabled = megatron.get("tensor_model_parallel_size", 1) > 1
    cp_enabled = megatron.get("context_parallel_size", 1) > 1
    offload_modules = megatron.get("offload_modules")
    hybridep_prepadding_enabled = is_hybridep_prepadding_enabled(megatron)

    # dispatch checks
    check_megatron_model(megatron, path=f"{path}.megatron_cfg")

    # hybridep input prepadding
    if hybridep_prepadding_enabled:
        if megatron.get("moe_token_dispatcher_type") != "flex":
            raise ValueError(
                f"HybridEP input prepadding requires {path}.megatron_cfg.moe_token_dispatcher_type=flex."
            )

        # sequence packing
        if not packing_enabled:
            raise ValueError(
                f"HybridEP input prepadding requires {path}.sequence_packing.enabled=true."
            )

    # context parallelism splits and reassembles shards per packed sequence
    if cp_enabled and not packing_enabled:
        raise ValueError(
            f"Megatron context parallelism requires {path}.sequence_packing.enabled=true."
        )

    # inference-optimized layers
    if (
        megatron.get("transformer_impl") == "inference_optimized"
        and tp_enabled
        and not megatron.get("sequence_parallel")
    ):
        raise ValueError(
            "transformer_impl=inference_optimized requires sequence parallelism "
            f"with TP>1. Set {path}.megatron_cfg.sequence_parallel=true."
        )

    # activation offloading
    if megatron.get("fine_grained_activation_offloading") and (
        not isinstance(offload_modules, list) or not offload_modules
    ):
        raise ValueError(
            f"{path}.megatron_cfg.offload_modules must be a non-empty list when "
            "fine_grained_activation_offloading is true."
        )

    # logprob chunking
    if chunking_enabled and not megatron.get("defer_fp32_logits"):
        raise ValueError(
            f"{path}.megatron_cfg.defer_fp32_logits must be True if logprob_chunk_size is set"
        )

    # logits storage reuse
    if megatron.get("reuse_logits_storage"):
        if not (
            packing
            and packing["enabled"]
            and packing.get("fuse_loss")
            and chunking_enabled
        ):
            raise ValueError(
                f"{path}.megatron_cfg.reuse_logits_storage=true requires "
                "sequence_packing.enabled=true, sequence_packing.fuse_loss=true and "
                f"a positive {path}.logprob_chunk_size"
            )

        # sampling filters
        if generation and (
            (generation["top_k"] is not None and generation["top_k"] > 0)
            or (generation["top_p"] is not None and generation["top_p"] != 1.0)
        ):
            raise ValueError(
                f"{path}.megatron_cfg.reuse_logits_storage=true does not apply with "
                f"training top-k/top-p filtering. Set {path}.generation.top_k=null "
                f"and {path}.generation.top_p=1.0, or disable the reuse."
            )


def _check_megatron(
    config: BaseModel,
    policy: policy_schema.PolicyConfig,
    *,
    path: str,
    entrypoint: EntryPoint,
) -> None:
    """Check Megatron training settings before building the model."""
    megatron = policy["megatron_cfg"]
    assert is_megatron_enabled(megatron)

    # resolve config
    rope_scaling = (policy.get("hf_config_overrides") or {}).get("rope_scaling") or {}
    optimizer = megatron.get("optimizer")
    use_fused_linear_logprobs = megatron.get("use_fused_linear_logprobs")
    peft = megatron.get("peft")

    # dispatch checks
    check_megatron_settings(policy, path=path)

    # yarn
    if rope_scaling.get("rope_type") == "yarn":
        required_fields = (
            "factor",
            "rope_theta",
            "original_max_position_embeddings",
            "truncate",
            "beta_fast",
            "beta_slow",
            "mscale",
            "mscale_all_dim",
        )
        missing = [field for field in required_fields if field not in rope_scaling]
        if missing:
            raise ValueError(
                f"YaRN requires the following fields in {path}.hf_config_overrides.rope_scaling: {missing}."
            )

    # peft warm start
    if peft and peft.get("restore_from") and not peft["enabled"]:
        raise ValueError(
            f"{path}.megatron_cfg.peft.restore_from is set but {path}.megatron_cfg.peft.enabled "
            "is false. Enable PEFT to warm start from an adapter checkpoint."
        )

    # fp32 lm head
    if megatron.get("fp32_lm_head") not in (None, True, False):
        raise ValueError(f"{path}.megatron_cfg.fp32_lm_head must be true or false.")

    # fused linear logprobs
    if megatron.get("fp32_lm_head") and use_fused_linear_logprobs:
        raise ValueError(
            f"{path}.megatron_cfg.fp32_lm_head has no effect with "
            "use_fused_linear_logprobs=true because the fused kernel bypasses "
            "the output layer. Disable one of them."
        )

    # optimizer cpu offloading
    if optimizer and optimizer.get("optimizer_cpu_offload"):
        # offload fraction
        if not 0 < optimizer["optimizer_offload_fraction"] <= 1:
            raise ValueError(
                f"{path}.megatron_cfg.optimizer.optimizer_cpu_offload=True requires 0 < optimizer_offload_fraction <= 1"
            )

        # distributed optimizer
        if not optimizer["use_distributed_optimizer"]:
            raise ValueError(
                f"{path}.megatron_cfg.optimizer.optimizer_cpu_offload=True requires use_distributed_optimizer=True"
            )

        # optimizer type
        if optimizer["optimizer"] not in {"adam", "sgd"}:
            raise ValueError(
                f"{path}.megatron_cfg.optimizer.optimizer_cpu_offload=True requires optimizer to be adam or sgd"
            )
    elif optimizer and optimizer.get("overlap_cpu_optimizer_d2h_h2d"):
        raise ValueError(
            f"{path}.megatron_cfg.optimizer.overlap_cpu_optimizer_d2h_h2d=True requires optimizer_cpu_offload=True"
        )

    # single controller policy logits
    if entrypoint == EntryPoint.SINGLE_CONTROLLER and path == "policy":
        # resolve config
        generation = policy.get("generation")
        replay = generation.get("sampler_replay") if generation else None
        replay_enabled = replay is not None and replay.enabled
        needs_logits = config.loss_fn.score_centering or replay_enabled

        # fused linear logprobs
        if needs_logits and use_fused_linear_logprobs:
            raise ValueError(
                "loss_fn.score_centering and policy.generation.sampler_replay.enabled "
                "need vocabulary logits; disable "
                "policy.megatron_cfg.use_fused_linear_logprobs"
            )

        # logits storage reuse
        if needs_logits and megatron.get("reuse_logits_storage"):
            raise ValueError(
                "loss_fn.score_centering and sampler replay need the original packed logits. Disable "
                "policy.megatron_cfg.reuse_logits_storage"
            )

    # zero train-gen mismatch
    if (
        entrypoint == EntryPoint.GRPO
        and path == "policy"
        and (
            megatron.get("zero_train_gen_mismatch")
            or megatron.get("batch_invariant_mode")
        )
    ):
        # zero_train_gen_mismatch imports config through generation
        from nemo_rl.models.megatron.zero_train_gen_mismatch import (
            validate_zero_train_gen_kl,
        )

        validate_zero_train_gen_kl(policy, check_environment=False)


def check_policy(config: BaseModel, *, entrypoint: EntryPoint) -> None:
    """Check training policy and backend settings for conflicts."""
    for path, policy in get_policy_configs(config):
        megatron = policy.get("megatron_cfg")
        automodel = policy.get("automodel_cfg")
        if megatron is None and automodel is None:
            continue

        # resolve config
        megatron_enabled = is_megatron_enabled(megatron)
        dynamic_batching = policy.get("dynamic_batching")
        packing = policy.get("sequence_packing")
        draft = get_draft_config(policy)

        # dispatch checks
        if megatron_enabled:
            _check_megatron(config, policy, path=path, entrypoint=entrypoint)
        else:
            _check_automodel(config, policy, path=path, entrypoint=entrypoint)

        # dynamic batching and sequence packing
        if (
            dynamic_batching
            and dynamic_batching["enabled"]
            and packing
            and packing["enabled"]
        ):
            raise ValueError(
                f"{path}.dynamic_batching and {path}.sequence_packing cannot both be enabled."
            )

        # fused packing loss
        if (
            entrypoint == EntryPoint.SINGLE_CONTROLLER
            and path == "policy"
            and packing
            and packing["enabled"]
            and packing.get("fuse_loss")
        ):
            opd = config.on_policy_distillation
            full = opd.full if opd is not None and opd.enabled else None
            if full is not None and full.enabled:
                raise ValueError(
                    "on_policy_distillation.full is incompatible with policy.sequence_packing.fuse_loss. "
                    "Set policy.sequence_packing.fuse_loss=false to preserve student logits."
                )

        # draft optimizer
        if draft and draft.speculator_type == "eagle3" and draft.optimizer:
            optimizer = draft.optimizer
            if optimizer.min_lr is not None and optimizer.min_lr > optimizer.lr:
                raise ValueError(f"{path}.draft.optimizer.min_lr must not exceed lr.")
