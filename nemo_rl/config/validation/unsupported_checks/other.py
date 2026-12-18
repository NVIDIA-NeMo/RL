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

from typing import TYPE_CHECKING, cast

from pydantic import BaseModel

from nemo_rl.config.interfaces import EntryPoint
from nemo_rl.config.utils import (
    get_data_config,
    get_env_config,
    is_async_grpo_enabled,
)
from nemo_rl.config.validation.unsupported_checks.utils import (
    raise_unsupported_feature,
)
from nemo_rl.utils.path_utils import is_msc_path

if TYPE_CHECKING:
    from nemo_rl.algorithms.single_controller_utils.config import (
        MasterConfig as SingleControllerMasterConfig,
    )


def _check_checkpointing(config: BaseModel, *, entrypoint: EntryPoint) -> None:
    checkpointing = getattr(config, "checkpointing", None)
    if checkpointing is None:
        return

    # resolve config
    is_msc = is_msc_path(checkpointing.checkpoint_dir)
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
    env = get_env_config(config)
    enable_nemo_gym = bool(env and env.get("should_use_nemo_gym"))

    # use_multiple_dataloader
    if data.get("use_multiple_dataloader") and (
        async_grpo_enabled or entrypoint == EntryPoint.SINGLE_CONTROLLER
    ):
        if async_grpo_enabled:
            condition = "using async GRPO"
        else:
            condition = "using SingleController"
        raise_unsupported_feature(
            feature="data.use_multiple_dataloader",
            condition=condition,
            suggestion="set data.use_multiple_dataloader=false.",
        )

    # custom_training_data_builder
    if data.get("custom_training_data_builder"):
        if entrypoint != EntryPoint.SINGLE_CONTROLLER:
            raise_unsupported_feature(
                feature="data.custom_training_data_builder",
                condition=f"using the {entrypoint.value} entrypoint",
                suggestion=(
                    "run examples/run_single_controller.py or unset "
                    "data.custom_training_data_builder."
                ),
            )
        if enable_nemo_gym:
            raise_unsupported_feature(
                feature="data.custom_training_data_builder",
                condition="using NeMo-Gym, which brings up its own environments",
                suggestion=(
                    "set env.should_use_nemo_gym=false or unset "
                    "data.custom_training_data_builder."
                ),
            )

    # energon
    if entrypoint == EntryPoint.SFT and data_backend == "energon":
        raise_unsupported_feature(
            feature="energon",
            condition="using SFT v1",
            suggestion="use SFT v2.",
        )


def _check_data_plane(config: BaseModel, *, entrypoint: EntryPoint) -> None:
    if entrypoint != EntryPoint.GRPO:
        return

    # resolve config
    data_plane = getattr(config, "data_plane", None)

    # data_plane
    if data_plane and data_plane.get("enabled"):
        raise_unsupported_feature(
            feature="data_plane.enabled=true",
            condition="using legacy GRPO",
            suggestion="use SingleController or set data_plane.enabled=false.",
        )


def check_other(config: BaseModel, *, entrypoint: EntryPoint) -> None:
    """Check feature support in other configuration sections.

    If the checks for a section grow too large, move them into a separate module.
    """
    # dispatch checks
    _check_checkpointing(config, entrypoint=entrypoint)
    _check_data(config, entrypoint=entrypoint)
    _check_data_plane(config, entrypoint=entrypoint)
