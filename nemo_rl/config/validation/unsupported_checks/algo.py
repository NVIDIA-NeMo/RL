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

from nemo_rl.config.utils import (
    get_draft_config,
    get_generation_config,
    is_automodel_enabled,
    is_megatron_enabled,
)
from nemo_rl.config.validation.unsupported_checks.utils import (
    raise_unsupported_feature,
)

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
    from nemo_rl.models.generation.interfaces import GenerationConfig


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
    loss_fn = config.loss_fn
    generation = cast("GenerationConfig", get_generation_config(config))
    backend = generation["backend"]
    packing = config.policy.get("sequence_packing")

    # deduplicate_multimodal_data
    if grpo.deduplicate_multimodal_data and backend != "vllm":
        raise_unsupported_feature(
            feature="grpo.deduplicate_multimodal_data",
            condition=f"using {backend} generation",
            suggestion="set policy.generation.backend=vllm.",
        )

    # agent_overrides
    if grpo.agent_overrides:
        raise_unsupported_feature(
            feature="grpo.agent_overrides",
            condition="using legacy GRPO",
            suggestion="use SingleController or configure overlong filtering and reward normalization for the entire run.",
        )

    # score_centering
    if loss_fn.score_centering:
        raise_unsupported_feature(
            feature="score centering",
            condition="using legacy GRPO",
            suggestion="use SingleController with NeMo-Gym, vLLM and policy.generation.top_logprobs > 0.",
        )

    # share prefixes
    if packing and packing.get("share_prefixes"):
        raise_unsupported_feature(
            feature="policy.sequence_packing.share_prefixes",
            condition="using legacy GRPO",
            suggestion="set policy.sequence_packing.share_prefixes=false or use SingleController with token_capture.enabled=true.",
        )

    # async grpo
    if grpo.async_grpo.enabled:
        # sampling and rewards
        unsupported = [
            name
            for name, enabled in (
                ("grpo.use_dynamic_sampling", grpo.use_dynamic_sampling),
                ("grpo.reward_scaling", grpo.reward_scaling.enabled),
                ("grpo.reward_shaping", grpo.reward_shaping.enabled),
            )
            if enabled
        ]
        if unsupported:
            raise_unsupported_feature(
                feature=", ".join(unsupported),
                condition="using async GRPO",
                suggestion="disable these options.",
            )


def check_mpo(config: MPOMasterConfig) -> None:
    """Reject unsupported configurations for mpo."""
    pass


def check_ppo(config: PPOMasterConfig) -> None:
    """Reject unsupported configurations for ppo."""
    # resolve config
    loss_fn = config.loss_fn
    packing = config.policy.get("sequence_packing")

    # seq_logprob_error_in_loss
    if loss_fn.seq_logprob_error_in_loss:
        raise_unsupported_feature(
            feature="loss_fn.seq_logprob_error_in_loss",
            condition="using legacy PPO",
            suggestion="disable it or use SingleController with ppo.ppo_epochs=1.",
        )

    # score_centering
    if loss_fn.score_centering:
        raise_unsupported_feature(
            feature="score centering",
            condition="using legacy PPO",
            suggestion="use SingleController with NeMo-Gym, vLLM and policy.generation.top_logprobs > 0.",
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

    # defer_async_checkpoint_finalize
    if sft.defer_async_checkpoint_finalize:
        raise_unsupported_feature(
            feature="sft.defer_async_checkpoint_finalize",
            condition="using SFT v1",
            suggestion="disable it or use SFT v2.",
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
    """Reject unsupported configurations for SingleController."""
    # resolve config
    grpo = config.grpo
    ppo = config.ppo
    algo = ppo if ppo is not None else grpo
    token_capture = config.token_capture
    on_policy_distillation = config.on_policy_distillation
    ppo_length_penalty = getattr(ppo, "length_penalty", None)
    policy = config.policy
    automodel = policy.get("automodel_cfg")
    automodel_enabled = is_automodel_enabled(automodel)
    megatron = policy.get("megatron_cfg")
    megatron_enabled = is_megatron_enabled(megatron)
    generation = policy["generation"]
    backend = generation["backend"]
    router_replay = policy.get("router_replay")
    packing = policy.get("sequence_packing")
    value = config.value
    value_packing = value.get("sequence_packing") if value is not None else None
    async_rl = config.async_rl
    failure = async_rl.rollout_failure
    streaming = (
        algo is not None
        and async_rl.min_groups_for_streaming_train < algo.num_prompts_per_step
    )
    validation_enabled = algo is not None and (
        algo.val_period > 0 or algo.val_at_start or algo.val_at_end
    )

    # automodel training
    if automodel_enabled:
        unsupported = {
            "ppo": ppo is not None,
            "loss_fn.positive_example_nll_weight": (
                streaming and config.loss_fn.positive_example_nll_weight != 0
            ),
            "on_policy_distillation.enabled": (
                on_policy_distillation is not None and on_policy_distillation.enabled
            ),
            "grpo.use_dynamic_sampling": grpo is not None and grpo.use_dynamic_sampling,
            "token_capture.enabled": token_capture.enabled,
            "async_rl.sampler.name": async_rl.sampler.name != "in_order",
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
                suggestion="use GRPO with in_order sampling and no prompt drops, or switch to Megatron.",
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
        or backend != "vllm"
        or generation["colocated"]["enabled"]
        or generation.get("dynamo")
    ):
        raise_unsupported_feature(
            feature="SingleController validation",
            condition="using PPO, colocated generation, Dynamo or a non-vLLM backend",
            suggestion="use GRPO with direct, non-colocated vLLM generation or disable validation.",
        )

    # token capture
    if token_capture.enabled and algo is not None:
        # generation backend
        if backend not in ("vllm", "megatron"):
            raise_unsupported_feature(
                feature="token capture",
                condition=f"using {backend} generation",
                suggestion="use vLLM or Megatron generation.",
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

        # gdpo
        if algo.adv_estimator.name == "gdpo":
            raise_unsupported_feature(
                feature="GDPO",
                condition="using token capture, which does not preserve per-component rewards",
                suggestion="set token_capture.enabled=false.",
            )

        # message-level advantage overrides
        if (
            algo.invalid_tool_call_advantage is not None
            or algo.malformed_thinking_advantage is not None
        ):
            raise_unsupported_feature(
                feature="message-level advantage overrides",
                condition="using token capture, which does not emit per-message masks",
                suggestion="set invalid_tool_call_advantage and malformed_thinking_advantage to null in the active algorithm block.",
            )

    # forest
    if token_capture.forest.enabled:
        # rewritten history invalidation
        if token_capture.forest.invalidate_rewritten_history and backend != "vllm":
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

    # share prefixes on the value model
    if value_packing and value_packing.get("share_prefixes"):
        raise_unsupported_feature(
            feature="value.sequence_packing.share_prefixes",
            suggestion="set it to false or remove it: the value model packs without sharing.",
        )

    # share prefixes
    if packing and packing.get("share_prefixes"):
        # resolve config
        loss_fn = config.loss_fn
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
