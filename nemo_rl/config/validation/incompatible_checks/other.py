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

    # multiple dataloaders
    if entrypoint == EntryPoint.GRPO and data.get("use_multiple_dataloader"):
        step_size, loader_size = get_grpo_batch_sizes(config.grpo, data)
        if loader_size <= 0 or step_size % loader_size:
            raise ValueError(
                "grpo.num_prompts_per_step must be a multiple of a positive "
                "data.num_prompts_per_dataloader after applying batch_multiplier, "
                f"got {step_size} and {loader_size}."
            )


def check_other(config: BaseModel, *, entrypoint: EntryPoint) -> None:
    """Check compatibility within the remaining configuration sections.

    If the checks for a section grow too large, move them into a separate module.
    """
    # dispatch checks
    _check_checkpointing(config, entrypoint=entrypoint)
    _check_data(config, entrypoint=entrypoint)
