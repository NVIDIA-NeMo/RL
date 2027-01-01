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

from typing import TYPE_CHECKING

from pydantic import BaseModel

from nemo_rl.config.interfaces import EntryPoint
from nemo_rl.config.utils import (
    get_algo_config,
    get_draft_config,
    get_policy_config,
    is_async_grpo_enabled,
    is_async_ppo_enabled,
    is_automodel_enabled,
    is_megatron_enabled,
    is_validation_enabled,
    windowed_can_close_short,
)
from nemo_rl.config.validation.unsupported_checks.utils import (
    raise_unsupported_feature,
)
from nemo_rl.experience.reward_penalties import effort_shaping_enabled

if TYPE_CHECKING:
    from nemo_rl.algorithms.distillation import MasterConfig as DistillationMasterConfig
    from nemo_rl.algorithms.dpo import MasterConfig as DPOMasterConfig
    from nemo_rl.algorithms.grpo import MasterConfig as GRPOMasterConfig
    from nemo_rl.algorithms.mpo import MasterConfig as MPOMasterConfig
    from nemo_rl.algorithms.ppo import MasterConfig as PPOMasterConfig
    from nemo_rl.algorithms.rm import MasterConfig as RMMasterConfig
    from nemo_rl.algorithms.sft import MasterConfig as SFTMasterConfig
    from nemo_rl.algorithms.sft_v2 import MasterConfig as SFTV2MasterConfig
    from nemo_rl.algorithms.single_controller_utils.config import (
        MasterConfig as SingleControllerMasterConfig,
    )


def check_common(config: BaseModel, *, entrypoint: EntryPoint) -> None:
    """Check feature support across algorithms."""
    # resolve config
    grpo = getattr(config, "grpo", None)
    ppo = getattr(config, "ppo", None)
    opd = getattr(config, "on_policy_distillation", None)
    opd_enabled = opd is not None and opd.enabled
    policy = get_policy_config(config)
    megatron = policy.get("megatron_cfg") if policy else None
    megatron_enabled = is_megatron_enabled(megatron)

    # grpo and ppo (legacy and single controller)
    if entrypoint in (EntryPoint.GRPO, EntryPoint.PPO, EntryPoint.SINGLE_CONTROLLER):
        # resolve config
        loss_fn = config.loss_fn

        # group token mean
        if loss_fn.resolved_normalization == "group_token_mean":
            if (
                entrypoint != EntryPoint.SINGLE_CONTROLLER
                or ppo is not None
                or not megatron_enabled
                or opd_enabled
            ):
                raise_unsupported_feature(
                    feature="group_token_mean",
                    suggestion="use SingleController GRPO with policy.megatron_cfg.enabled=true and on_policy_distillation.enabled=false.",
                )

    # grpo and ppo (legacy only)
    if entrypoint in (EntryPoint.GRPO, EntryPoint.PPO):
        # resolve config
        loss_fn = config.loss_fn
        path = entrypoint.value
        algo = get_algo_config(config)
        async_grpo_enabled = is_async_grpo_enabled(config, entrypoint=entrypoint)
        async_ppo_enabled = is_async_ppo_enabled(config, entrypoint=entrypoint)
        async_rl_enabled = async_grpo_enabled or async_ppo_enabled

        # score_centering
        if loss_fn.score_centering:
            raise_unsupported_feature(
                feature="score centering",
                condition=f"using legacy {path.upper()}",
                suggestion="use SingleController with NeMo-Gym, vLLM and policy.generation.top_logprobs > 0.",
            )

        # sampling and rewards
        if async_rl_enabled:
            unsupported = [
                name
                for name, enabled in (
                    (f"{path}.use_dynamic_sampling", algo.use_dynamic_sampling),
                    (f"{path}.reward_scaling", algo.reward_scaling.enabled),
                    (f"{path}.reward_shaping", algo.reward_shaping.enabled),
                )
                if enabled
            ]
            if unsupported:
                raise_unsupported_feature(
                    feature=", ".join(unsupported),
                    condition=f"using async {path.upper()}",
                    suggestion="disable these options.",
                )

    # grpo (legacy and single controller) and ppo (single controller only)
    if entrypoint in (EntryPoint.GRPO, EntryPoint.SINGLE_CONTROLLER):
        # resolve config
        loss_fn = config.loss_fn
        teachers = opd.non_colocated_teachers if opd_enabled else None
        automodel = policy.get("automodel_cfg") if policy else None
        automodel_enabled = is_automodel_enabled(automodel)

        # non-colocated opd teachers
        if (
            teachers is not None
            and teachers.enabled
            and opd.teacher_model_by_agent_name
            and automodel_enabled
        ):
            raise_unsupported_feature(
                feature="non-colocated OPD teachers",
                condition="using Automodel",
                suggestion="use a Megatron policy.",
            )

        # in-loss filtering
        if loss_fn.seq_logprob_error_in_loss:
            # resolve config
            draft = get_draft_config(policy) if policy else None

            # training backend
            if not megatron_enabled:
                raise_unsupported_feature(
                    feature="loss_fn.seq_logprob_error_in_loss",
                    condition="using Automodel",
                    suggestion="use the Megatron backend.",
                )

            # auxiliary losses
            if (
                megatron.get("mtp_num_layers")
                or (draft is not None and draft.enabled)
                or loss_fn.positive_example_nll_weight != 0
                or opd_enabled
            ):
                raise_unsupported_feature(
                    feature="MTP, draft, positive-example NLL or distillation losses",
                    condition="using loss_fn.seq_logprob_error_in_loss",
                    suggestion="set loss_fn.seq_logprob_error_in_loss=false.",
                )

    # grpo (legacy and single controller)
    if entrypoint == EntryPoint.GRPO or (
        entrypoint == EntryPoint.SINGLE_CONTROLLER and grpo is not None
    ):
        # resolve config
        loss_fn = config.loss_fn

        # gdpo uses per-objective rewards
        if grpo.adv_estimator.name == "gdpo":
            # reward-side kl
            if loss_fn.use_kl_in_reward and loss_fn.reference_policy_kl_penalty > 0:
                raise_unsupported_feature(
                    feature="reward-side KL",
                    condition="using GDPO",
                    suggestion="set loss_fn.use_kl_in_reward=false to apply the KL penalty in the loss.",
                )

            # reward shaping
            if grpo.reward_shaping.enabled:
                raise_unsupported_feature(
                    feature="scalar reward shaping",
                    condition="using GDPO",
                    suggestion="set grpo.reward_shaping.enabled=false.",
                )

            # length penalty
            if grpo.length_penalty is not None:
                raise_unsupported_feature(
                    feature="grpo.length_penalty",
                    condition="using GDPO",
                    suggestion="remove grpo.length_penalty.",
                )

            # reward penalties
            if config.reward_penalties.any_enabled:
                raise_unsupported_feature(
                    feature="scalar reward penalties",
                    condition="using GDPO",
                    suggestion="disable every reward_penalties.penalize_* flag.",
                )

            # rollouts imports models.policy through algorithms.utils
            from nemo_rl.experience.rollouts import get_effort_config

            if effort_shaping_enabled(get_effort_config(config.env)):
                raise_unsupported_feature(
                    feature="effort shaping",
                    condition="using GDPO",
                    suggestion="remove env.nemo_gym.effort_levels.",
                )


def check_distillation(config: DistillationMasterConfig) -> None:
    """Reject unsupported configurations for distillation."""
    pass


def check_dpo(config: DPOMasterConfig) -> None:
    """Reject unsupported configurations for dpo."""
    pass


def check_eval(config: BaseModel) -> None:
    """Reject unsupported configurations for eval."""
    pass


def check_grpo(config: GRPOMasterConfig) -> None:
    """Reject unsupported configurations for grpo."""
    # resolve config
    grpo = config.grpo
    opd = config.on_policy_distillation
    packing = config.policy.get("sequence_packing")

    # full-vocabulary distillation
    if opd is not None and opd.enabled and opd.full is not None and opd.full.enabled:
        raise_unsupported_feature(
            feature="on_policy_distillation.full",
            condition="using legacy GRPO",
            suggestion="use SingleController.",
        )

    # agent_overrides
    if grpo.agent_overrides:
        raise_unsupported_feature(
            feature="grpo.agent_overrides",
            condition="using legacy GRPO",
            suggestion="use SingleController or configure overlong filtering and reward normalization for the entire run.",
        )

    # share prefixes
    if packing and packing.get("share_prefixes"):
        raise_unsupported_feature(
            feature="policy.sequence_packing.share_prefixes",
            condition="using legacy GRPO",
            suggestion="set policy.sequence_packing.share_prefixes=false or use SingleController with token_capture.enabled=true.",
        )


def check_mpo(config: MPOMasterConfig) -> None:
    """Reject unsupported configurations for mpo."""
    pass


def check_ppo(config: PPOMasterConfig) -> None:
    """Reject unsupported configurations for ppo."""
    # resolve config
    ppo = config.ppo
    loss_fn = config.loss_fn
    packing = config.policy.get("sequence_packing")
    privileged_value = config.value.get("privileged_value")
    async_ppo_enabled = ppo.async_ppo is not None and ppo.async_ppo.enabled

    # dedicated critic
    if config.value.get("dedicated"):
        raise_unsupported_feature(
            feature="value.dedicated=true",
            condition="using legacy PPO",
            suggestion="use SingleController PPO.",
        )

    # adaptive clipping
    if loss_fn.truncated_importance_sampling_type == "adaptive-ppo-clip":
        raise_unsupported_feature(
            feature="loss_fn.truncated_importance_sampling_type='adaptive-ppo-clip'",
            condition="using the legacy PPO trainer",
            suggestion="use GRPO or SingleController to advance the entropy controller.",
        )

    # value training mode
    if ppo.value_training_mode != "whole_batch":
        raise_unsupported_feature(
            feature="ppo.value_training_mode=split",
            condition="using legacy PPO",
            suggestion="set ppo.value_training_mode=whole_batch or use SingleController.",
        )

    # masked rewards
    if ppo.masked_reward_policy != "exclude":
        raise_unsupported_feature(
            feature="ppo.masked_reward_policy=include",
            condition="using legacy PPO",
            suggestion="set ppo.masked_reward_policy=exclude or use SingleController.",
        )

    # privileged value
    if privileged_value is not None and privileged_value.enabled:
        raise_unsupported_feature(
            feature="value.privileged_value",
            condition="using legacy PPO",
            suggestion="use SingleController to train a privileged critic.",
        )

    # seq_logprob_error_in_loss
    if loss_fn.seq_logprob_error_in_loss:
        raise_unsupported_feature(
            feature="loss_fn.seq_logprob_error_in_loss",
            condition="using legacy PPO",
            suggestion="disable it or use SingleController with ppo.ppo_epochs=1.",
        )

    # async ppo
    if async_ppo_enabled:
        # epoch limit
        if ppo.max_num_epochs != -1:
            raise_unsupported_feature(
                feature="an epoch limit",
                condition="using async PPO",
                suggestion="set ppo.max_num_epochs=-1 and use ppo.max_num_steps to control training length.",
            )

        # nemo gym
        if config.env.get("should_use_nemo_gym"):
            raise_unsupported_feature(
                feature="NeMo Gym rollouts",
                condition="using async PPO",
                suggestion="set env.should_use_nemo_gym=false.",
            )

    # share prefixes
    if packing and packing.get("share_prefixes"):
        raise_unsupported_feature(
            feature="policy.sequence_packing.share_prefixes",
            condition="using legacy PPO",
            suggestion="set policy.sequence_packing.share_prefixes=false or use SingleController with token_capture.enabled=true.",
        )


def check_rm(config: RMMasterConfig) -> None:
    """Reject unsupported configurations for rm."""
    pass


def check_sft(config: SFTMasterConfig) -> None:
    """Reject unsupported configurations for sft."""
    # resolve config
    sft = config.sft
    policy = config.policy
    draft = get_draft_config(policy)
    draft_enabled = draft is not None and draft.enabled
    dynamic_batching_enabled = policy["dynamic_batching"]["enabled"]
    router_replay = policy.get("router_replay")
    router_replay_enabled = bool(router_replay and router_replay["enabled"])
    packing = policy.get("sequence_packing")
    fuse_loss = bool(packing and packing.get("fuse_loss"))
    megatron = policy.get("megatron_cfg")
    megatron_enabled = is_megatron_enabled(megatron)
    use_fused_linear_logprobs = bool(
        megatron_enabled and megatron.get("use_fused_linear_logprobs")
    )
    # data
    data = config.data
    data_default = data.get("default")
    default_dataset_name = data_default.get("dataset_name") if data_default else None
    direct_packing = any(
        dict(dataset).get("dataset_name", default_dataset_name) == "megatron_sft_packed"
        for split in (data["train"], data.get("validation"))
        if split is not None
        for dataset in (split if isinstance(split, list) else [split])
    )

    # direct megatron-lm prepacked sft
    if direct_packing:
        unsupported = [
            name
            for name, enabled in (
                ("policy.draft.enabled", draft_enabled),
                ("policy.dynamic_batching.enabled", dynamic_batching_enabled),
                ("policy.router_replay.enabled", router_replay_enabled),
                # Offline packing has already materialized assistant-token loss masks.
                ("sft.only_unmask_final", sft.only_unmask_final),
                ("policy.sequence_packing.fuse_loss", fuse_loss),
                (
                    "policy.megatron_cfg.use_fused_linear_logprobs",
                    use_fused_linear_logprobs,
                ),
            )
            if enabled
        ]
        if unsupported:
            raise_unsupported_feature(
                feature=", ".join(unsupported),
                condition="using direct Megatron-LM prepacked SFT",
                suggestion="disable these options or use online SFT data processing.",
            )


def check_sft_v2(config: SFTV2MasterConfig) -> None:
    """Reject unsupported configurations for sft_v2."""
    # resolve config
    sft = config.sft
    policy = config.policy
    dynamic_batching = policy["dynamic_batching"]
    megatron = policy.get("megatron_cfg")
    megatron_enabled = is_megatron_enabled(megatron)
    data = config.data
    energon = data.get("energon")
    data_validation = data.get("validation")
    metric_name = config.checkpointing.metric_name

    # energon packing
    if energon is not None and energon.task_encoder.packing is not None:
        # dynamic_batching
        if dynamic_batching["enabled"]:
            raise_unsupported_feature(
                feature="dynamic batching",
                condition="using Energon packing",
                suggestion="set policy.dynamic_batching.enabled=false.",
            )

        # hybridep
        if (
            megatron_enabled
            and megatron.get("moe_token_dispatcher_type") == "flex"
            and megatron.get("moe_flex_dispatcher_backend") == "hybridep"
        ):
            raise_unsupported_feature(
                feature="hybridep flex dispatch",
                condition="using Energon packing",
                suggestion="disable Energon packing or use a different MoE dispatcher.",
            )

    # validation
    if sft.val_period != 0 or sft.val_at_start or sft.val_at_end:
        raise_unsupported_feature(
            feature="validation",
            condition="using SFT v2",
            suggestion="set sft.val_period=0, sft.val_at_start=false and sft.val_at_end=false.",
        )

    # data.validation
    if data_validation is not None:
        raise_unsupported_feature(
            feature="validation data",
            condition="using SFT v2",
            suggestion="set data.validation=null.",
        )

    # checkpointing.metric_name
    if metric_name is not None and metric_name.startswith("val:"):
        raise_unsupported_feature(
            feature=f"checkpointing.metric_name={metric_name!r}",
            condition="using SFT v2",
            suggestion="use 'train:<metric>' or null.",
        )


def check_single_controller(config: SingleControllerMasterConfig) -> None:
    """Reject unsupported configurations for SingleController.

    Keep only algorithm checks specific to SingleController here. Put checks
    shared with legacy GRPO or PPO in check_common.

    Once the legacy entrypoints are removed, keep checks shared by GRPO and
    PPO here and dispatch to _check_grpo or _check_ppo for algorithm-specific
    checks.
    """
    # resolve config
    grpo = config.grpo
    ppo = config.ppo
    algo = get_algo_config(config)
    loss_fn = config.loss_fn
    section = "ppo" if ppo is not None else "grpo"
    token_capture = config.token_capture
    forest = token_capture.forest
    on_policy_distillation = config.on_policy_distillation
    ppo_length_penalty = getattr(ppo, "length_penalty", None)
    policy = config.policy
    automodel = policy.get("automodel_cfg")
    automodel_enabled = is_automodel_enabled(automodel)
    value = config.value
    value_automodel = value.get("automodel_cfg") if value else None
    value_automodel_enabled = is_automodel_enabled(value_automodel)
    megatron = policy.get("megatron_cfg")
    megatron_enabled = is_megatron_enabled(megatron)
    generation = policy["generation"]
    backend = generation["backend"]
    router_replay = policy.get("router_replay")
    packing = policy.get("sequence_packing")
    value_packing = value.get("sequence_packing") if value is not None else None
    async_rl = config.async_rl
    sampler = async_rl.sampler
    failure = async_rl.rollout_failure
    streaming = async_rl.min_groups_for_streaming_train < algo.num_prompts_per_step
    validation_enabled = is_validation_enabled(algo)

    # multimodal deduplication
    if grpo is not None and grpo.deduplicate_multimodal_data:
        raise_unsupported_feature(
            feature="grpo.deduplicate_multimodal_data",
            condition="using SingleController, which stores media per completion",
            suggestion="set grpo.deduplicate_multimodal_data=false.",
        )

    # dedicated critic
    if value and value.get("dedicated") and not megatron_enabled:
        raise_unsupported_feature(
            feature="value.dedicated=true",
            condition="using SingleController without a Megatron policy",
            suggestion="set policy.megatron_cfg.enabled=true or value.dedicated=false.",
        )

    # only the Megatron critic implements setup_data_plane via TQWorkerMixin
    if value_automodel_enabled:
        raise_unsupported_feature(
            feature="an Automodel critic",
            condition="using SingleController PPO",
            suggestion="set value.automodel_cfg.enabled=false and value.megatron_cfg.enabled=true.",
        )

    # automodel training
    if automodel_enabled:
        # resolve config
        pp_enabled = automodel.get("pipeline_parallel_size", 1) > 1
        sp_enabled = automodel.get("sequence_parallel", False)
        packing = policy.get("sequence_packing")
        packing_enabled = bool(packing and packing["enabled"])
        lora = automodel.get("lora_cfg")
        lora_enabled = bool(lora and lora["enabled"])
        draft = get_draft_config(policy)
        is_vlm = policy.get("is_vlm")
        dapo = grpo is not None and grpo.use_dynamic_sampling
        supported_samplers = (
            ("in_order",)
            if is_vlm
            else ("in_order", "ready_first", "weight_fifo", "windowed")
        )

        # streaming training
        if grpo is not None and streaming and is_vlm:
            raise_unsupported_feature(
                feature="policy.is_vlm with streaming",
                condition="using SingleController with Automodel",
                suggestion="set async_rl.min_groups_for_streaming_train to grpo.num_prompts_per_step.",
            )

        if pp_enabled and grpo is not None and streaming:
            raise_unsupported_feature(
                feature="streaming training with Automodel pipeline parallelism",
                condition="using SingleController",
                suggestion="set async_rl.min_groups_for_streaming_train to grpo.num_prompts_per_step or set policy.automodel_cfg.pipeline_parallel_size=1.",
            )
        if (
            grpo is not None
            and streaming
            and sampler.name in supported_samplers
            and sampler.name != "in_order"
        ):
            raise_unsupported_feature(
                feature=f"async_rl.sampler.name='{sampler.name}' with Automodel streaming",
                condition="using SingleController",
                suggestion=(
                    "use async_rl.sampler.name=in_order, or switch to full-batch dispatch "
                    "by setting async_rl.min_groups_for_streaming_train to grpo.num_prompts_per_step."
                ),
            )

        if pp_enabled and windowed_can_close_short(config):
            raise_unsupported_feature(
                feature=f"policy.automodel_cfg.pipeline_parallel_size={automodel['pipeline_parallel_size']} with windowed sampling",
                condition="using SingleController with Automodel and finite epochs",
                suggestion="set grpo.max_num_epochs=null to cycle the data or set policy.automodel_cfg.pipeline_parallel_size=1.",
            )

        unsupported = {
            # policy
            "policy.sequence_packing.enabled": packing_enabled,
            "policy.automodel_cfg.tensor_parallel_size": (
                automodel["tensor_parallel_size"] != 1
            ),
            "policy.automodel_cfg.dp_replicate_size": (
                automodel.get("dp_replicate_size") not in (None, 1)
            ),
            "policy.automodel_cfg.cpu_offload": automodel["cpu_offload"],
            "policy.automodel_cfg.custom_parallel_plan": (
                automodel.get("custom_parallel_plan") is not None
            ),
            "policy.automodel_cfg.sequence_parallel": sp_enabled,
            "policy.automodel_cfg.lora_cfg.use_dora": (
                lora_enabled and lora.get("use_dora")
            ),
            "policy.automodel_cfg.lora_cfg.expert_weight_format": (
                lora is not None
                and lora["enabled"]
                and "expert_weight_format" in lora
                and lora.get("expert_weight_format") != "unquantized"
            ),
            "policy.is_vlm with LoRA": is_vlm and lora_enabled,
            "policy.is_vlm with non-vLLM generation": is_vlm and backend != "vllm",
            "policy.is_vlm with context_parallel_size > 1": (
                is_vlm and automodel["context_parallel_size"] > 1
            ),
            "policy.tokenizer.use_processor": (
                policy["tokenizer"].get("use_processor") and not is_vlm
            ),
            "policy.draft.enabled": draft is not None and draft.enabled,
            "policy.quant_cfg": policy.get("quant_cfg") is not None,
            "policy.precision": policy["precision"] not in ("bfloat16", "float32"),
            # algorithm and rollouts
            "ppo": ppo is not None,
            "loss_fn.positive_example_nll_weight": (
                loss_fn.positive_example_nll_weight != 0
            ),
            "on_policy_distillation.enabled": (
                on_policy_distillation is not None and on_policy_distillation.enabled
            ),
            # Even full-batch DAPO can exhaust the data and defer normalization
            # for a short step, which pipeline parallelism does not support.
            "policy.automodel_cfg.pipeline_parallel_size": (
                dapo and automodel["pipeline_parallel_size"] != 1
            ),
            "token_capture.enabled": token_capture.enabled,
            "async_rl.sampler.name": sampler.name not in supported_samplers,
            "async_rl.rollout_failure.max_skipped_prompts": failure.max_skipped_prompts,
            "async_rl.rollout_failure.max_consecutive_dropped_prompts": (
                failure.max_consecutive_dropped_prompts
            ),
        }
        enabled = [name for name, active in unsupported.items() if active]
        if enabled:
            raise_unsupported_feature(
                feature=", ".join(enabled),
                condition="using SingleController with Automodel",
                suggestion=(
                    "use full-parameter or LoRA GRPO on text in bf16 or fp32 with TP=1, "
                    f"a supported async_rl.sampler.name ({', '.join(supported_samplers)}), "
                    "and no prompt drops, or switch to Megatron. "
                    "For VLM, use full-batch, full-parameter GRPO with in_order sampling, CP=1 and vLLM. "
                    "For LoRA, set policy.automodel_cfg.lora_cfg.expert_weight_format=unquantized. "
                    "AutoModel DAPO requires PP=1."
                ),
                tracking_url=(
                    "https://github.com/NVIDIA-NeMo/RL/issues/5090"
                    if "async_rl.sampler.name" in enabled
                    else None
                ),
            )

    # non-colocated teachers
    if on_policy_distillation is not None and on_policy_distillation.enabled:
        teachers = on_policy_distillation.non_colocated_teachers
        if teachers is None or not teachers.enabled:
            raise_unsupported_feature(
                feature="MOPD without non-colocated teachers",
                condition="using SingleController",
                suggestion="set on_policy_distillation.non_colocated_teachers.enabled=true.",
            )

    # ppo critic batch size
    if (
        ppo is not None
        and not forest.enabled
        and (failure.max_skipped_prompts or failure.max_consecutive_dropped_prompts)
    ):
        raise_unsupported_feature(
            feature="shortened PPO steps",
            condition="using SingleController PPO without Forest training",
            suggestion="set async_rl.rollout_failure.max_skipped_prompts=0 and max_consecutive_dropped_prompts=0 so each critic epoch receives a full batch.",
        )

    # ppo sampler
    if ppo is not None and sampler.name not in ("in_order", "ready_first"):
        raise_unsupported_feature(
            feature=f"async_rl.sampler.name='{sampler.name}'",
            condition="using SingleController PPO",
            suggestion="use in_order or ready_first.",
            tracking_url="https://github.com/NVIDIA-NeMo/RL/issues/2625",
        )

    # streaming ppo
    if ppo is not None and streaming and megatron_enabled:
        # resolve config
        ddp = megatron.get("distributed_data_parallel_config")
        fp8 = megatron.get("fp8_cfg")

        # megatron fsdp
        if ddp and (ddp.get("use_custom_fsdp") or ddp.get("use_megatron_fsdp")):
            raise_unsupported_feature(
                feature="Megatron FSDP",
                condition="using streaming PPO",
                suggestion="use classic Megatron DDP or full-batch PPO.",
            )

        # mxfp8 parameters share storage with accumulated gradients
        if (
            fp8
            and fp8.get("enabled")
            and fp8.get("fp8_param")
            and fp8.get("fp8_recipe") == "mxfp8"
            and megatron["optimizer"]["use_distributed_optimizer"]
        ):
            raise_unsupported_feature(
                feature="MXFP8 parameters with the distributed optimizer",
                condition="using streaming PPO",
                suggestion="set policy.megatron_cfg.fp8_cfg.fp8_param=false or use full-batch PPO.",
            )

    # validation
    if validation_enabled and (
        grpo is None
        or backend not in ("vllm", "sglang")
        or (backend == "sglang" and config.env.get("should_use_nemo_gym"))
        or generation["colocated"]["enabled"]
        or generation.get("dynamo")
    ):
        raise_unsupported_feature(
            feature="SingleController validation",
            condition="using PPO, colocated generation, Dynamo, SGLang with Gym or an unsupported generation backend",
            suggestion="use GRPO with direct, non-colocated vLLM generation or non-colocated SGLang with native environments.",
        )

    # token capture
    if token_capture.enabled:
        # generation backend
        if backend not in ("vllm", "megatron", "trtllm"):
            raise_unsupported_feature(
                feature="token capture",
                condition=f"using {backend} generation",
                suggestion="use vLLM, Megatron or TRT-LLM generation.",
            )

        # deferred routed experts
        if token_capture.defer_routed_experts_to_policy:
            # policy backend
            if not megatron_enabled:
                raise_unsupported_feature(
                    feature="token_capture.defer_routed_experts_to_policy",
                    condition="using a non-Megatron policy",
                    suggestion="use a Megatron policy or disable deferred route assembly.",
                )

            # megatron generation assembles routes in the stager
            if backend == "megatron" and router_replay and router_replay["enabled"]:
                raise_unsupported_feature(
                    feature="token_capture.defer_routed_experts_to_policy",
                    condition="using Megatron generation with router replay",
                    suggestion="set token_capture.defer_routed_experts_to_policy=false.",
                )

        # message-level advantage overrides
        if (
            algo.invalid_tool_call_advantage is not None
            or algo.malformed_thinking_advantage is not None
        ):
            raise_unsupported_feature(
                feature="message-level advantage overrides",
                condition="using token capture, which does not emit per-message masks",
                suggestion=f"set {section}.invalid_tool_call_advantage and {section}.malformed_thinking_advantage to null.",
            )

        # replacement of a dropped prompt
        if failure.on_dropped_prompt == "replace" and (
            failure.max_skipped_prompts or failure.max_consecutive_dropped_prompts
        ):
            raise_unsupported_feature(
                feature="async_rl.rollout_failure.on_dropped_prompt='replace' with a nonzero drop budget",
                condition="using token capture, where the controller substitutes no spare for a prompt that the dispatch gives up on",
                suggestion="set on_dropped_prompt='shrink', or set max_skipped_prompts and max_consecutive_dropped_prompts to 0.",
                tracking_url="https://github.com/NVIDIA-NeMo/RL/issues/4073",
            )

    # share prefixes on the value model
    if value_packing and value_packing.get("share_prefixes"):
        raise_unsupported_feature(
            feature="value.sequence_packing.share_prefixes",
            suggestion="set it to false or remove it: the value model packs without sharing.",
        )

    # share prefixes
    if packing and packing.get("share_prefixes"):
        # resolve config
        draft = get_draft_config(policy)

        # a setting without a comment has not run on a model with the option
        unsupported = {
            # The prompt digest covers token ids only. Media is not shifted with a row.
            "policy.is_vlm": policy.get("is_vlm"),
            # Nothing compares a dependent row's dropped head routes with its holder's.
            "policy.router_replay.enabled": router_replay and router_replay["enabled"],
            # The teacher payload columns are not shifted with the tokens of a row.
            "on_policy_distillation.full.enabled": (
                on_policy_distillation is not None
                and on_policy_distillation.enabled
                and on_policy_distillation.full is not None
                and on_policy_distillation.full.enabled
            ),
            "policy.draft.enabled": draft is not None and draft.enabled,
            "policy.quant_cfg": policy.get("quant_cfg") is not None,
            "loss_fn.score_centering": loss_fn.score_centering,
            "loss_fn.seq_logprob_error_in_loss": loss_fn.seq_logprob_error_in_loss,
            "loss_fn.positive_example_nll_weight": (
                loss_fn.positive_example_nll_weight != 0
            ),
        }
        if megatron_enabled:
            peft = megatron.get("peft")
            unsupported |= {
                # A dependent row does not start on a Mamba chunk boundary.
                "policy.megatron_cfg.zero_train_gen_mismatch": megatron.get(
                    "zero_train_gen_mismatch"
                ),
                # Megatron-LM refuses it in the first forward that has a dependent row.
                "policy.megatron_cfg.batch_invariant_mode": megatron.get(
                    "batch_invariant_mode"
                ),
                # It counts the tokens of a microbatch with a dependent row differently.
                "global_aux_loss in policy.megatron_cfg.moe_router_load_balancing_type": (
                    "global_aux_loss" in megatron["moe_router_load_balancing_type"]
                ),
                "policy.megatron_cfg.peft.enabled": (
                    peft is not None and peft["enabled"]
                ),
                "policy.megatron_cfg.pipeline_model_parallel_size > 1": (
                    megatron["pipeline_model_parallel_size"] != 1
                ),
                # Rejected until the wrong gradients of a HybridEP check are explained.
                # uses_hybridep_flex_dispatcher is inlined: a driver lacks Megatron-LM.
                "hybridep flex dispatch": (
                    megatron["moe_token_dispatcher_type"] == "flex"
                    and megatron.get("moe_flex_dispatcher_backend") == "hybridep"
                ),
            }
        enabled = [name for name, active in unsupported.items() if active]
        if enabled:
            raise_unsupported_feature(
                feature=", ".join(enabled),
                condition="using policy.sequence_packing.share_prefixes",
                suggestion="turn these settings off or set policy.sequence_packing.share_prefixes=false.",
            )

    # forest
    if forest.enabled:
        # rewritten history invalidation
        if forest.invalidate_rewritten_history and backend != "vllm":
            raise_unsupported_feature(
                feature="token_capture.forest.invalidate_rewritten_history",
                condition=f"using {backend} generation",
                suggestion="use vLLM generation.",
            )

        # length_penalty
        if grpo is not None and grpo.length_penalty is not None:
            raise_unsupported_feature(
                feature="grpo.length_penalty",
                condition="using Forest training",
                suggestion="set grpo.length_penalty=null.",
            )

        # on_policy_distillation
        if on_policy_distillation is not None and on_policy_distillation.enabled:
            raise_unsupported_feature(
                feature="on-policy distillation",
                condition="using Forest training",
                suggestion="set on_policy_distillation.enabled=false.",
            )

        # direct route assembly
        if token_capture.defer_routed_experts_to_policy:
            raise_unsupported_feature(
                feature="token_capture.defer_routed_experts_to_policy",
                condition="using Forest training",
                suggestion="set token_capture.defer_routed_experts_to_policy=false for direct routed-expert assembly.",
            )

        # critic training mode
        if ppo is not None and ppo.value_training_mode != "whole_batch":
            raise_unsupported_feature(
                feature="split critic training",
                condition="using Forest training",
                suggestion="set ppo.value_training_mode=whole_batch.",
            )

        # policy and critic execution
        for path, model in (("policy", policy), ("value", config.value)):
            if model is None:
                continue
            megatron = model.get("megatron_cfg")
            megatron_enabled = is_megatron_enabled(megatron)
            dynamic_batching = model.get("dynamic_batching")
            if (
                not megatron_enabled
                or (dynamic_batching and dynamic_batching["enabled"])
                or megatron.get("virtual_pipeline_model_parallel_size") is not None
            ):
                raise_unsupported_feature(
                    feature=f"Forest training with the configured {path} backend",
                    condition="using Automodel, dynamic batching or interleaved pipeline parallelism",
                    suggestion=f"use fixed or packed, non-interleaved Megatron for {path}.",
                )

        # forest objective
        supported_estimators = (
            ("gae",) if ppo is not None else ("grpo", "reinforce_plus_plus")
        )
        reinforce_pp = (
            grpo is not None and grpo.adv_estimator.name == "reinforce_plus_plus"
        )
        seq_mask_tis = loss_fn.truncated_importance_sampling_type == "seq-mask-tis"
        unsupported = {
            f"{section}.adv_estimator.name": algo.adv_estimator.name
            not in supported_estimators,
            "loss_fn.normalization": loss_fn.resolved_normalization
            != "global_token_mean",
            "loss_fn.sequence_level_importance_ratios": loss_fn.sequence_level_importance_ratios,
            "loss_fn.truncated_importance_sampling_type": seq_mask_tis != reinforce_pp,
            "loss_fn.use_kl_in_reward": loss_fn.use_kl_in_reward,
            "loss_fn.positive_example_nll_weight": loss_fn.positive_example_nll_weight
            != 0,
            "loss_fn.seq_logprob_error_in_loss": loss_fn.seq_logprob_error_in_loss,
            f"{section}.use_dynamic_sampling": algo.use_dynamic_sampling,
            f"{section}.reward_shaping.enabled": algo.reward_shaping.enabled,
        }
        if grpo is not None:
            unsupported["grpo.calculate_advantages_on_gpu"] = bool(
                grpo.calculate_advantages_on_gpu
            )

        # reinforce++ objective
        if grpo is not None and reinforce_pp:
            ratio_min = loss_fn.truncated_importance_sampling_ratio_min
            ratio_max = loss_fn.truncated_importance_sampling_ratio
            unsupported |= {
                "grpo.adv_estimator.minus_baseline": not grpo.adv_estimator.minus_baseline,
                "grpo.masked_reward_policy": grpo.masked_reward_policy != "include",
                "loss_fn.use_importance_sampling_correction": not loss_fn.use_importance_sampling_correction,
                "loss_fn.truncated_importance_sampling_ratio_min/ratio": ratio_min
                is None
                or ratio_max is None
                or not 0 < ratio_min <= ratio_max,
                "loss_fn.force_on_policy_ratio": not loss_fn.force_on_policy_ratio,
                "loss_fn.disable_ppo_ratio": loss_fn.disable_ppo_ratio,
                "loss_fn.use_cispo": loss_fn.use_cispo,
                "loss_fn.use_on_policy_kl_approximation": loss_fn.use_on_policy_kl_approximation,
            }

        enabled = [name for name, active in unsupported.items() if active]
        if enabled:
            raise_unsupported_feature(
                feature=", ".join(enabled),
                condition="using Forest training",
                suggestion="use token-level GRPO, Reinforce++ with minus_baseline=true, token-level importance sampling and seq-mask-tis, or PPO with GAE.",
            )

    # ppo length penalty
    if ppo_length_penalty is not None:
        raise_unsupported_feature(
            feature="ppo.length_penalty",
            condition="using SingleController",
            suggestion="remove ppo.length_penalty.",
        )


def check_xtoken_off_policy_distillation(config: BaseModel) -> None:
    """Reject unsupported configurations for xtoken_off_policy_distillation."""
    pass
