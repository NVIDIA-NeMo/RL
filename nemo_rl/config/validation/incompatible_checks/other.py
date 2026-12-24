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

from pydantic import BaseModel

from nemo_rl.config.interfaces import EntryPoint
from nemo_rl.config.utils import (
    get_data_config,
    get_grpo_batch_sizes,
    get_policy_config,
    is_megatron_enabled,
)


def _check_checkpointing(config: BaseModel, *, entrypoint: EntryPoint) -> None:
    # deferred checkpoint finalization
    if entrypoint == EntryPoint.SFT_V2 and config.sft.defer_async_checkpoint_finalize:
        # resolve config
        policy = get_policy_config(config)
        megatron = policy.get("megatron_cfg") if policy else None
        checkpoint = (
            megatron.get("checkpoint") if is_megatron_enabled(megatron) else None
        )

        # async save
        if not checkpoint or not checkpoint.get("async_save"):
            raise ValueError(
                "sft.defer_async_checkpoint_finalize requires "
                "policy.megatron_cfg.checkpoint.async_save=true."
            )


def _check_data(config: BaseModel, *, entrypoint: EntryPoint) -> None:
    data = get_data_config(config)
    if data is None:
        return

    # resolve config
    backend = data.get("backend")
    energon = data.get("energon")

    # multiple dataloaders
    if entrypoint == EntryPoint.GRPO and data.get("use_multiple_dataloader"):
        step_size, loader_size = get_grpo_batch_sizes(config.grpo, data)
        if loader_size <= 0 or step_size % loader_size:
            raise ValueError(
                "grpo.num_prompts_per_step must be a multiple of a positive "
                "data.num_prompts_per_dataloader after applying batch_multiplier, "
                f"got {step_size} and {loader_size}."
            )

    # energon
    if backend == "energon":
        # energon loader
        if energon is None:
            raise ValueError("data.backend=energon requires a data.energon block.")

        # training shuffle
        if not data["shuffle"]:
            raise ValueError("Energon training requires shuffle=true.")

        # component selection
        encoder = energon.task_encoder
        cookers = energon.cookers
        for label, component in [
            ("Task encoder", encoder),
            *(("Cooker", cooker) for cooker in cookers),
        ]:
            if component.name is not None:
                if (
                    component.python_file is not None
                    or component.object_name is not None
                ):
                    raise ValueError(
                        f"{label} must use either name or python_file and object_name."
                    )
            elif not component.python_file or not component.object_name:
                raise ValueError(
                    f"File-backed {label.lower()}s require python_file and object_name."
                )

        # task encoder options
        if encoder.name == "generic_sft" and encoder.options:
            raise ValueError("Task encoder 'generic_sft' has no configurable options.")

        # cooker selection
        filters = [cooker.has_subflavors for cooker in cookers]
        if filters.count(None) > 1:
            raise ValueError("At most one Energon cooker can omit has_subflavors.")
        if None in filters[:-1]:
            raise ValueError("An Energon fallback cooker must be the final cooker.")
        if any(current in filters[:index] for index, current in enumerate(filters)):
            raise ValueError("Energon cooker has_subflavors filters must be unique.")


def check_other(config: BaseModel, *, entrypoint: EntryPoint) -> None:
    """Check compatibility within the remaining configuration sections.

    If the checks for a section grow too large, move them into a separate module.
    """
    # dispatch checks
    _check_checkpointing(config, entrypoint=entrypoint)
    _check_data(config, entrypoint=entrypoint)
