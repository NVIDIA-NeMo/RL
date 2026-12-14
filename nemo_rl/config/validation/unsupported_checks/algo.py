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

from typing import TYPE_CHECKING, cast

from pydantic import BaseModel

from nemo_rl.config.validation.interfaces import EntryPoint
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


def _check_algo_distillation(config: DistillationMasterConfig) -> None:
    """Reject unsupported configurations for distillation."""
    # resolve config
    backend_configs = (
        ("policy", "student", config.policy),
        ("teacher", "teacher", config.teacher),
    )
    generation = config.policy.get("generation")

    # sequence parallel + sequence packing
    for section, who, backend_config in backend_configs:
        automodel_cfg = backend_config.get("automodel_cfg")
        packing = backend_config.get("sequence_packing")
        if (
            automodel_cfg
            and automodel_cfg["enabled"]
            and automodel_cfg["sequence_parallel"]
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


def _check_algo_dpo(config: DPOMasterConfig) -> None:
    """Reject unsupported configurations for dpo."""
    # resolve config
    policy_config = config.policy
    dynamic_batching = policy_config["dynamic_batching"]
    packing = policy_config.get("sequence_packing")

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


def _check_algo_eval(config: BaseModel) -> None:
    """Reject unsupported configurations for eval."""
    pass


def _check_algo_grpo(config: GRPOMasterConfig) -> None:
    """Reject unsupported configurations for grpo."""
    # resolve config
    grpo_config = config.grpo

    # async grpo
    if grpo_config.async_grpo.enabled:
        unsupported = [
            name
            for name, enabled in (
                ("grpo.use_dynamic_sampling", grpo_config.use_dynamic_sampling),
                ("grpo.reward_scaling", grpo_config.reward_scaling.enabled),
                ("grpo.reward_shaping", grpo_config.reward_shaping.enabled),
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


def _check_algo_mpo(config: MPOMasterConfig) -> None:
    """Reject unsupported configurations for mpo."""
    # resolve config
    policy_config = config.policy
    dynamic_batching = policy_config["dynamic_batching"]
    packing = policy_config.get("sequence_packing")
    megatron_cfg = policy_config.get("megatron_cfg")

    # dynamic_batching
    if dynamic_batching["enabled"]:
        raise_unsupported_feature(
            feature="dynamic batching",
            condition="using MPO",
            suggestion="set policy.dynamic_batching.enabled=false.",
        )

    if packing and packing["enabled"]:
        # sequence_packing
        if not megatron_cfg or not megatron_cfg["enabled"]:
            raise_unsupported_feature(
                feature="sequence packing without Megatron",
                condition="using MPO",
                suggestion="use the Megatron backend or disable sequence packing.",
            )


def _check_algo_ppo(config: PPOMasterConfig) -> None:
    """Reject unsupported configurations for ppo."""
    if config.loss_fn.seq_logprob_error_in_loss:
        raise_unsupported_feature(
            feature="loss_fn.seq_logprob_error_in_loss",
            condition="using legacy PPO",
            suggestion="disable it or use SingleController with ppo.ppo_epochs=1.",
        )


def _check_algo_rm(config: RMMasterConfig) -> None:
    """Reject unsupported configurations for rm."""
    # resolve config
    policy_config = config.policy
    automodel_cfg = policy_config.get("automodel_cfg")

    # context_parallel_size
    if not automodel_cfg or not automodel_cfg["enabled"]:
        return
    if automodel_cfg["context_parallel_size"] > 1:
        raise_unsupported_feature(
            feature="context parallelism",
            condition="using Automodel RM",
            suggestion="set policy.automodel_cfg.context_parallel_size=1.",
            tracking_url="https://github.com/NVIDIA-NeMo/RL/issues/2482",
        )


def _check_algo_sft(config: SFTMasterConfig) -> None:
    """Reject unsupported configurations for sft."""
    # resolve config
    data_config = config.data
    sft_config = config.sft

    # energon
    if data_config.get("backend") == "energon":
        raise_unsupported_feature(
            feature="energon",
            condition="using SFT v1",
            suggestion="use SFT v2.",
        )

    # defer_async_checkpoint_finalize
    if sft_config.defer_async_checkpoint_finalize:
        raise_unsupported_feature(
            feature="sft.defer_async_checkpoint_finalize",
            condition="using SFT v1",
            suggestion="disable it or use SFT v2.",
        )


def _check_algo_sft_v2(config: SFTV2MasterConfig) -> None:
    """Reject unsupported configurations for sft_v2."""
    # resolve config
    policy_config = config.policy
    data_config = config.data
    sft_config = config.sft
    energon = data_config.get("energon")
    packing = energon.task_encoder.packing if energon is not None else None
    dynamic_batching = policy_config["dynamic_batching"]
    metric_name = config.checkpointing.metric_name
    megatron_cfg = policy_config.get("megatron_cfg")

    # dynamic_batching
    if packing is not None and dynamic_batching["enabled"]:
        raise_unsupported_feature(
            feature="dynamic batching",
            condition="using Energon packing",
            suggestion="set policy.dynamic_batching.enabled=false.",
        )

    # validation
    if sft_config.val_period != 0 or sft_config.val_at_start or sft_config.val_at_end:
        raise_unsupported_feature(
            feature="validation",
            condition="using SFT v2",
            suggestion="set sft.val_period=0, sft.val_at_start=false and sft.val_at_end=false.",
        )

    # data.validation
    if data_config.get("validation") is not None:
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
        and megatron_cfg
        and megatron_cfg["enabled"]
        and megatron_cfg.get("moe_token_dispatcher_type") == "flex"
        and megatron_cfg.get("moe_flex_dispatcher_backend") == "hybridep"
    ):
        raise_unsupported_feature(
            feature="hybridep flex dispatch",
            condition="using Energon packing",
            suggestion="disable Energon packing or use a different MoE dispatcher.",
        )


def _check_algo_single_controller(config: SingleControllerMasterConfig) -> None:
    """Reject unsupported configurations for SingleController."""
    if config.ppo is None:
        return

    # length_penalty
    if getattr(config.ppo, "length_penalty", None) is not None:
        raise_unsupported_feature(
            feature="ppo.length_penalty",
            condition="using SingleController",
            suggestion="remove ppo.length_penalty.",
        )

    # Automodel critic
    if config.value is not None and not (config.value.get("megatron_cfg") or {}).get(
        "enabled"
    ):
        raise_unsupported_feature(
            feature="an Automodel critic",
            condition="using SingleController PPO",
            suggestion="set value.megatron_cfg.enabled=true.",
        )


def _check_algo_xtoken_off_policy_distillation(config: BaseModel) -> None:
    """Reject unsupported configurations for xtoken_off_policy_distillation."""
    pass


def check_algo(config: BaseModel, *, entrypoint: EntryPoint) -> None:
    """Reject unsupported configurations for the selected algorithm path.

    Args:
        config: The validated MasterConfig for the selected algorithm.
        entrypoint: The execution entrypoint selecting the algorithm checks.
    """
    if entrypoint == EntryPoint.DISTILLATION:
        _check_algo_distillation(cast("DistillationMasterConfig", config))
    elif entrypoint == EntryPoint.DPO:
        _check_algo_dpo(cast("DPOMasterConfig", config))
    elif entrypoint == EntryPoint.EVAL:
        _check_algo_eval(config)
    elif entrypoint == EntryPoint.GRPO:
        _check_algo_grpo(cast("GRPOMasterConfig", config))
    elif entrypoint == EntryPoint.MPO:
        _check_algo_mpo(cast("MPOMasterConfig", config))
    elif entrypoint == EntryPoint.PPO:
        _check_algo_ppo(cast("PPOMasterConfig", config))
    elif entrypoint == EntryPoint.RM:
        _check_algo_rm(cast("RMMasterConfig", config))
    elif entrypoint == EntryPoint.SFT:
        _check_algo_sft(cast("SFTMasterConfig", config))
    elif entrypoint == EntryPoint.SFT_V2:
        _check_algo_sft_v2(cast("SFTV2MasterConfig", config))
    elif entrypoint == EntryPoint.SINGLE_CONTROLLER:
        _check_algo_single_controller(cast("SingleControllerMasterConfig", config))
    elif entrypoint == EntryPoint.XTOKEN_OFF_POLICY_DISTILLATION:
        _check_algo_xtoken_off_policy_distillation(config)
    elif entrypoint == EntryPoint.NONE:
        pass
    else:
        raise ValueError(f"Unknown entrypoint: {entrypoint}")
