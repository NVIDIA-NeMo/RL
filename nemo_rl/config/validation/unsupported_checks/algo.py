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
"""Check feature support for each algorithm."""

from __future__ import annotations

from typing import TYPE_CHECKING

from pydantic import BaseModel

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


def check_distillation(config: DistillationMasterConfig) -> None:
    """Reject unsupported configurations for distillation."""
    # resolve config
    backends = (
        ("policy", "student", config.policy),
        ("teacher", "teacher", config.teacher),
    )
    generation = config.policy.get("generation")

    for section, who, backend in backends:
        # resolve config
        automodel = backend.get("automodel_cfg")
        packing = backend.get("sequence_packing")

        # sequence parallel + sequence packing
        if (
            automodel
            and automodel["enabled"]
            and automodel["sequence_parallel"]
            and packing
            and packing["enabled"]
        ):
            raise_unsupported_feature(
                feature="sequence parallel + sequence packing",
                condition=f"distilling with an Automodel {who}",
                suggestion=f"set {section}.automodel_cfg.sequence_parallel=false.",
                tracking_url="https://github.com/NVIDIA-NeMo/RL/issues/1178",
            )

    # non-colocated megatron generation
    if (
        generation is not None
        and generation["backend"] == "megatron"
        and not generation["colocated"]["enabled"]
    ):
        raise_unsupported_feature(
            feature="non-colocated Megatron generation",
            condition="using distillation",
            suggestion="set policy.generation.colocated.enabled=true or use vLLM.",
        )


def check_dpo(config: DPOMasterConfig) -> None:
    """Reject unsupported configurations for dpo."""
    # resolve config
    policy = config.policy
    dynamic_batching = policy["dynamic_batching"]
    packing = policy.get("sequence_packing")

    # dynamic_batching
    if dynamic_batching["enabled"]:
        raise_unsupported_feature(
            feature="dynamic batching",
            condition="using DPO",
            suggestion="set policy.dynamic_batching.enabled=false.",
            tracking_url="https://github.com/NVIDIA-NeMo/RL/issues/719",
        )

    # sequence_packing
    if packing and packing["enabled"]:
        raise_unsupported_feature(
            feature="sequence packing",
            condition="using DPO",
            suggestion="set policy.sequence_packing.enabled=false.",
            tracking_url="https://github.com/NVIDIA-NeMo/RL/issues/719",
        )


def check_eval(config: BaseModel) -> None:
    """Reject unsupported configurations for eval."""
    pass


def check_grpo(config: GRPOMasterConfig) -> None:
    """Reject unsupported configurations for grpo."""
    # resolve config
    grpo = config.grpo

    # async grpo
    if grpo.async_grpo.enabled:
        unsupported = [
            name
            for name, enabled in (
                ("grpo.use_dynamic_sampling", grpo.use_dynamic_sampling),
                ("grpo.reward_scaling", grpo.reward_scaling.enabled),
                ("grpo.reward_shaping", grpo.reward_shaping.enabled),
                (
                    "data.use_multiple_dataloader",
                    config.data["use_multiple_dataloader"],
                ),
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
    # resolve config
    policy = config.policy
    dynamic_batching = policy["dynamic_batching"]
    packing = policy.get("sequence_packing")
    megatron = policy.get("megatron_cfg")

    # dynamic_batching
    if dynamic_batching["enabled"]:
        raise_unsupported_feature(
            feature="dynamic batching",
            condition="using MPO",
            suggestion="set policy.dynamic_batching.enabled=false.",
        )

    # sequence_packing
    if packing and packing["enabled"]:
        if not megatron or not megatron["enabled"]:
            raise_unsupported_feature(
                feature="sequence packing without Megatron",
                condition="using MPO",
                suggestion="use the Megatron backend or disable sequence packing.",
            )


def check_ppo(config: PPOMasterConfig) -> None:
    """Reject unsupported configurations for ppo."""
    # seq_logprob_error_in_loss
    if config.loss_fn.seq_logprob_error_in_loss:
        raise_unsupported_feature(
            feature="loss_fn.seq_logprob_error_in_loss",
            condition="using legacy PPO",
            suggestion="disable it or use SingleController with ppo.ppo_epochs=1.",
        )


def check_rm(config: RMMasterConfig) -> None:
    """Reject unsupported configurations for rm."""
    # resolve config
    policy = config.policy
    automodel = policy.get("automodel_cfg")

    # context_parallel_size
    if not automodel or not automodel["enabled"]:
        return
    if automodel["context_parallel_size"] > 1:
        raise_unsupported_feature(
            feature="context parallelism",
            condition="using Automodel RM",
            suggestion="set policy.automodel_cfg.context_parallel_size=1.",
            tracking_url="https://github.com/NVIDIA-NeMo/RL/issues/2482",
        )


def check_sft(config: SFTMasterConfig) -> None:
    """Reject unsupported configurations for sft."""
    # resolve config
    data = config.data
    sft = config.sft

    # energon
    if data.get("backend") == "energon":
        raise_unsupported_feature(
            feature="energon",
            condition="using SFT v1",
            suggestion="use SFT v2.",
        )

    # defer_async_checkpoint_finalize
    if sft.defer_async_checkpoint_finalize:
        raise_unsupported_feature(
            feature="sft.defer_async_checkpoint_finalize",
            condition="using SFT v1",
            suggestion="disable it or use SFT v2.",
        )


def check_sft_v2(config: SFTV2MasterConfig) -> None:
    """Reject unsupported configurations for sft_v2."""
    # resolve config
    policy = config.policy
    data = config.data
    sft = config.sft
    energon = data.get("energon")
    packing = energon.task_encoder.packing if energon is not None else None
    dynamic_batching = policy["dynamic_batching"]
    metric_name = config.checkpointing.metric_name
    megatron = policy.get("megatron_cfg")

    # dynamic_batching
    if packing is not None and dynamic_batching["enabled"]:
        raise_unsupported_feature(
            feature="dynamic batching",
            condition="using Energon packing",
            suggestion="set policy.dynamic_batching.enabled=false.",
        )

    # validation
    if sft.val_period != 0 or sft.val_at_start or sft.val_at_end:
        raise_unsupported_feature(
            feature="validation",
            condition="using SFT v2",
            suggestion="set sft.val_period=0, sft.val_at_start=false and sft.val_at_end=false.",
        )

    # data.validation
    if data.get("validation") is not None:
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

    # hybridep
    if (
        packing is not None
        and megatron
        and megatron["enabled"]
        and megatron.get("moe_token_dispatcher_type") == "flex"
        and megatron.get("moe_flex_dispatcher_backend") == "hybridep"
    ):
        raise_unsupported_feature(
            feature="hybridep flex dispatch",
            condition="using Energon packing",
            suggestion="disable Energon packing or use a different MoE dispatcher.",
        )


def check_single_controller(config: SingleControllerMasterConfig) -> None:
    """Reject unsupported configurations for SingleController."""
    # resolve config
    ppo = config.ppo
    if ppo is None:
        return
    value = config.value

    # length_penalty
    if getattr(ppo, "length_penalty", None) is not None:
        raise_unsupported_feature(
            feature="ppo.length_penalty",
            condition="using SingleController",
            suggestion="remove ppo.length_penalty.",
        )

    # automodel critic
    if value is not None and not (value.get("megatron_cfg") or {}).get("enabled"):
        raise_unsupported_feature(
            feature="an Automodel critic",
            condition="using SingleController PPO",
            suggestion="set value.megatron_cfg.enabled=true.",
        )


def check_xtoken_off_policy_distillation(config: BaseModel) -> None:
    """Reject unsupported configurations for xtoken_off_policy_distillation."""
    pass
