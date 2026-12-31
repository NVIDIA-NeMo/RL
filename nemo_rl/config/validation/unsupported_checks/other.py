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

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, cast

from pydantic import BaseModel

from nemo_rl.config.interfaces import EntryPoint
from nemo_rl.config.utils import (
    get_data_config,
    get_env_config,
    get_reward_model_config,
    is_async_grpo_enabled,
    is_async_ppo_enabled,
    rollout_snapshots_enabled,
    uses_vllm_reward_model,
)
from nemo_rl.config.validation.unsupported_checks.utils import (
    raise_unsupported_feature,
)
from nemo_rl.data_plane.interfaces import data_plane_supports_checkpointing
from nemo_rl.utils.path_utils import is_msc_path

if TYPE_CHECKING:
    from nemo_rl.algorithms.single_controller_utils.config import (
        MasterConfig as SingleControllerMasterConfig,
    )


def _check_checkpointing(config: BaseModel, *, entrypoint: EntryPoint) -> None:
    checkpointing = getattr(config, "checkpointing", None)
    sft = getattr(config, "sft", None)
    if checkpointing is None and sft is None:
        return

    # resolve config
    is_msc = checkpointing is not None and is_msc_path(checkpointing.checkpoint_dir)
    snapshot_cause = None
    if entrypoint == EntryPoint.SINGLE_CONTROLLER:
        config = cast("SingleControllerMasterConfig", config)
        recovery = config.rollout_recovery
        if recovery.turn_checkpointing_enabled:
            snapshot_cause = (
                f"rollout_recovery.target_level='{recovery.target_level.value}'"
            )
        elif config.rollout_checkpointing.snapshot_attempt_interval_s is not None:
            snapshot_cause = "rollout_checkpointing.snapshot_attempt_interval_s"

    # defer_async_checkpoint_finalize
    if (
        entrypoint == EntryPoint.SFT
        and sft is not None
        and sft.defer_async_checkpoint_finalize
    ):
        raise_unsupported_feature(
            feature="sft.defer_async_checkpoint_finalize",
            condition="using SFT v1",
            suggestion="disable it or use SFT v2.",
        )

    # rollout snapshots
    if is_msc and snapshot_cause:
        raise_unsupported_feature(
            feature=f"rollout snapshots required by {snapshot_cause}",
            condition="using an msc:// checkpointing.checkpoint_dir",
            suggestion="use a local or shared filesystem for checkpointing.checkpoint_dir.",
        )

    # data-plane snapshots
    if is_msc and checkpointing.save_data_plane:
        raise_unsupported_feature(
            feature="checkpointing.save_data_plane=true",
            condition="using an msc:// checkpointing.checkpoint_dir",
            suggestion="set checkpointing.save_data_plane=false or use a local or shared filesystem.",
        )


def _check_data(config: BaseModel, *, entrypoint: EntryPoint) -> None:
    data = get_data_config(config)
    if data is None:
        return

    # resolve config
    data_backend = data.get("backend")
    async_grpo_enabled = is_async_grpo_enabled(config, entrypoint=entrypoint)
    async_ppo_enabled = is_async_ppo_enabled(config, entrypoint=entrypoint)
    use_multiple_dataloader = data.get("use_multiple_dataloader")

    # use_multiple_dataloader
    if use_multiple_dataloader and (async_grpo_enabled or async_ppo_enabled):
        if async_grpo_enabled:
            condition = "using async GRPO"
        else:
            condition = "using async PPO"
        raise_unsupported_feature(
            feature="data.use_multiple_dataloader",
            condition=condition,
            suggestion="set data.use_multiple_dataloader=false.",
        )
    if use_multiple_dataloader and entrypoint == EntryPoint.SINGLE_CONTROLLER:
        single_controller = cast("SingleControllerMasterConfig", config)
        grpo = single_controller.grpo
        env = get_env_config(config)
        opd = single_controller.on_policy_distillation
        unsupported = [
            name
            for name, active in (
                ("PPO", single_controller.ppo is not None),
                (
                    "env.should_use_nemo_gym=true",
                    env and env.get("should_use_nemo_gym"),
                ),
                (
                    "on_policy_distillation.enabled=true",
                    opd is not None and opd.enabled,
                ),
                (
                    "grpo.use_dynamic_sampling=true",
                    grpo is not None and grpo.use_dynamic_sampling,
                ),
            )
            if active
        ]
        if unsupported:
            raise_unsupported_feature(
                feature="data.use_multiple_dataloader",
                condition=f"using SingleController with {', '.join(unsupported)}",
                suggestion="use native GRPO without distillation or dynamic sampling, or set data.use_multiple_dataloader=false.",
            )
        sampler = single_controller.async_rl.sampler
        if sampler.name != "in_order" or sampler.max_lookahead_versions != 0:
            raise_unsupported_feature(
                feature="data.use_multiple_dataloader",
                condition="using SingleController with a non-in_order sampler or nonzero lookahead",
                suggestion="set async_rl.sampler.name=in_order and async_rl.sampler.max_lookahead_versions=0.",
            )
        if grpo is not None and grpo.max_num_epochs is not None:
            raise_unsupported_feature(
                feature="data.use_multiple_dataloader",
                condition="using epoch-based training in SingleController",
                suggestion="set grpo.max_num_epochs=null and bound training with grpo.max_num_steps.",
            )
        train = data["train"]
        if isinstance(train, list) and len(train) > 2:
            raise_unsupported_feature(
                feature="data.use_multiple_dataloader",
                condition="using more than two data.train sources in SingleController",
                suggestion="list exactly two task sources in data.train.",
            )
        checkpointing = single_controller.checkpointing
        if checkpointing.enabled and is_msc_path(checkpointing.checkpoint_dir):
            raise_unsupported_feature(
                feature="data.use_multiple_dataloader",
                condition="saving SingleController checkpoints to an msc:// checkpointing.checkpoint_dir",
                suggestion="use a local or shared filesystem for checkpointing.checkpoint_dir.",
            )
        if checkpointing.enabled and (
            not checkpointing.save_data_plane or not checkpointing.load_replay_buffer
        ):
            raise_unsupported_feature(
                feature="data.use_multiple_dataloader",
                condition="saving SingleController checkpoints without replay restoration",
                suggestion="set checkpointing.save_data_plane=true and checkpointing.load_replay_buffer=true to restore prompt ownership with the dataloader cursors.",
            )

    # energon
    if entrypoint == EntryPoint.SFT and data_backend == "energon":
        raise_unsupported_feature(
            feature="energon",
            condition="using SFT v1",
            suggestion="use SFT v2.",
        )


def _check_data_plane(config: BaseModel, *, entrypoint: EntryPoint) -> None:
    if entrypoint not in (EntryPoint.GRPO, EntryPoint.SINGLE_CONTROLLER):
        return

    data_plane = getattr(config, "data_plane", None)
    if not (data_plane and data_plane.get("enabled")):
        return

    # resolve config
    simple = data_plane.get("simple")

    # legacy grpo
    if entrypoint == EntryPoint.GRPO:
        raise_unsupported_feature(
            feature="data_plane.enabled=true",
            condition="using legacy GRPO",
            suggestion="use SingleController or set data_plane.enabled=false.",
        )

    # single controller
    if entrypoint == EntryPoint.SINGLE_CONTROLLER:
        # async checkpointing
        if simple and simple.async_checkpoint and simple.ssd_offload.enabled:
            raise_unsupported_feature(
                feature="SimpleStorage async checkpointing",
                condition="using SSD offload",
                suggestion="set data_plane.simple.async_checkpoint=false or data_plane.simple.ssd_offload.enabled=false.",
            )

        # data plane snapshots
        if (
            config.checkpointing.save_data_plane or rollout_snapshots_enabled(config)
        ) and not data_plane_supports_checkpointing(data_plane):
            raise_unsupported_feature(
                feature="SingleController data-plane checkpointing",
                condition=f"using data_plane.backend={data_plane['backend']!r}",
                suggestion="use data_plane.backend='simple', 'mooncake_cpu' or 'nixl'.",
            )


def check_vllm_reward_model(reward: Mapping[str, Any]) -> None:
    """Each vLLM replica loads a complete Hugging Face model on one GPU."""
    if reward.get("checkpoint_path") is not None:
        raise_unsupported_feature(
            feature="env.reward_model.checkpoint_path",
            condition="using env.reward_model.backend=vllm",
            suggestion="set env.reward_model.checkpoint_path=null and point "
            "env.reward_model.model_name to a Hugging Face model or directory.",
        )
    if reward.get("hf_config_overrides"):
        raise_unsupported_feature(
            feature="env.reward_model.hf_config_overrides",
            condition="using env.reward_model.backend=vllm",
            suggestion="apply the overrides to the saved model and remove this setting.",
        )
    automodel = reward.get("automodel_cfg")
    if not automodel:
        return
    lora = automodel.get("lora_cfg")
    if lora and (lora.get("enabled") or lora.get("restore_from") is not None):
        raise_unsupported_feature(
            feature="env.reward_model.automodel_cfg.lora_cfg",
            condition="using env.reward_model.backend=vllm",
            suggestion="merge the adapter into the Hugging Face model and remove the LoRA settings.",
        )
    for key in (
        "tensor_parallel_size",
        "context_parallel_size",
        "pipeline_parallel_size",
        "expert_parallel_size",
        "dp_replicate_size",
    ):
        if automodel.get(key) not in (None, 1):
            raise_unsupported_feature(
                feature=f"env.reward_model.automodel_cfg.{key}={automodel[key]}",
                condition="using env.reward_model.backend=vllm",
                suggestion="set the parallel sizes to 1. Each scoring GPU runs a full model.",
            )


def _check_nemogym(config: BaseModel, *, entrypoint: EntryPoint) -> None:
    env = get_env_config(config)
    if not (env and env.get("should_use_nemo_gym")):
        return

    # resolve config
    mask_sample_rules = env.get("mask_sample_rules")

    # sample masking
    if (
        entrypoint in (EntryPoint.GRPO, EntryPoint.PPO, EntryPoint.DISTILLATION)
        and mask_sample_rules
    ):
        raise_unsupported_feature(
            feature="env.mask_sample_rules",
            condition=f"using legacy {entrypoint.value}",
            suggestion="use SingleController.",
        )


def _check_fault_tolerance(config: BaseModel, *, entrypoint: EntryPoint) -> None:
    if entrypoint != EntryPoint.SINGLE_CONTROLLER:
        return

    # resolve config
    config = cast("SingleControllerMasterConfig", config)
    recovery = config.rollout_recovery

    # environment checkpoints
    if recovery.turn_checkpointing_enabled:
        backend = config.policy["generation"]["backend"]
        if backend != "vllm":
            raise_unsupported_feature(
                feature=f"rollout_recovery.target_level='{recovery.target_level.value}'",
                condition=f"using {backend} generation",
                suggestion="use policy.generation.backend=vllm.",
            )

        # recovery overrides
        for name, overrides in (
            (
                "task_source_target_level_overrides",
                recovery.task_source_target_level_overrides,
            ),
            ("agent_target_level_overrides", recovery.agent_target_level_overrides),
        ):
            if overrides:
                raise_unsupported_feature(
                    feature=f"rollout_recovery.{name}",
                    condition=f"rollout_recovery.target_level='{recovery.target_level.value}'",
                    suggestion=f"remove rollout_recovery.{name}.",
                )


def check_other(config: BaseModel, *, entrypoint: EntryPoint) -> None:
    """Check feature support in other configuration sections.

    If the checks for a section grow too large, move them into a separate module.
    """
    # dispatch checks
    _check_checkpointing(config, entrypoint=entrypoint)
    _check_data(config, entrypoint=entrypoint)
    _check_data_plane(config, entrypoint=entrypoint)
    _check_nemogym(config, entrypoint=entrypoint)
    _check_fault_tolerance(config, entrypoint=entrypoint)

    reward_model = get_reward_model_config(config)
    if reward_model and uses_vllm_reward_model(reward_model):
        check_vllm_reward_model(reward_model)
