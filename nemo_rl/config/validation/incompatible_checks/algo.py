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

from nemo_rl.config.utils import is_megatron_enabled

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
    """Check configuration prerequisites and conflicts for distillation."""
    pass


def check_dpo(config: DPOMasterConfig) -> None:
    """Check configuration prerequisites and conflicts for DPO."""
    pass


def check_eval(config: BaseModel) -> None:
    """Check configuration prerequisites and conflicts for evaluation."""
    pass


def check_grpo(config: GRPOMasterConfig) -> None:
    """Check configuration prerequisites and conflicts for GRPO."""
    pass


def check_mpo(config: MPOMasterConfig) -> None:
    """Check configuration prerequisites and conflicts for MPO."""
    pass


def check_ppo(config: PPOMasterConfig) -> None:
    """Check configuration prerequisites and conflicts for PPO."""
    if config.ppo.async_ppo is None:
        raise ValueError(
            "Legacy PPO requires ppo.async_ppo. Set ppo.async_ppo.enabled=false "
            "for synchronous training or use run_single_controller.py."
        )

    # async ppo
    if config.ppo.async_ppo.enabled:
        # resolve config
        generation = config.policy["generation"]
        vllm = generation.get("vllm_cfg")
        # dynamo enables the async engine during generation setup
        async_engine = generation.get("dynamo") or (vllm and vllm.get("async_engine"))
        loss_fn = config.loss_fn

        # async generation
        if generation["backend"] != "vllm" or not async_engine:
            raise ValueError(
                "Async PPO requires policy.generation.backend=vllm and "
                "policy.generation.vllm_cfg.async_engine=true."
            )

        # colocated generation
        if generation["colocated"]["enabled"]:
            raise ValueError(
                "Async PPO requires non-colocated generation. "
                "Set policy.generation.colocated.enabled=false."
            )

        # importance sampling correction
        if not loss_fn.use_importance_sampling_correction:
            raise ValueError(
                "Async PPO requires loss_fn.use_importance_sampling_correction=true."
            )

        # on-policy ratio
        if loss_fn.force_on_policy_ratio:
            raise ValueError("Async PPO requires loss_fn.force_on_policy_ratio=false.")


def check_rm(config: RMMasterConfig) -> None:
    """Check configuration prerequisites and conflicts for RM."""
    # resolve config
    reward_model = config.policy.get("reward_model_cfg")

    # reward model
    if not reward_model or not reward_model["enabled"]:
        raise ValueError("RM requires policy.reward_model_cfg.enabled=true.")


def check_sft(config: SFTMasterConfig) -> None:
    """Check configuration prerequisites and conflicts for SFT."""
    # resolve config
    megatron = config.policy.get("megatron_cfg")
    megatron_enabled = is_megatron_enabled(megatron)

    # data
    data = config.data
    data_default = data.get("default")
    default_name = data_default.get("dataset_name") if data_default else None
    default_split_size = (
        data_default.get("split_validation_size", 0) if data_default else 0
    )
    packed_train = packed_validation = 0
    for split_name, split in (
        ("train", data["train"]),
        ("validation", data.get("validation")),
    ):
        if split is None:
            continue
        for dataset in split if isinstance(split, list) else [split]:
            if isinstance(dataset, BaseModel):
                # Energon sources do not use the response dataset loader.
                continue
            if dataset.get("dataset_name", default_name) != "megatron_sft_packed":
                continue
            if split_name == "train":
                packed_train += 1
                # A training dataset can also register a validation processor.
                if dataset.get("split_validation_size", default_split_size) > 0:
                    packed_validation += 1
            else:
                packed_validation += 1

    # direct megatron-lm prepacked sft
    if (packed_train or packed_validation) and not megatron_enabled:
        raise ValueError(
            "Direct Megatron-LM prepacked SFT requires the Megatron backend. "
            "Set policy.megatron_cfg.enabled=true and policy.automodel_cfg.enabled=false."
        )

    # packed datasets share a task name and would overwrite each other's processors
    for split, count in (("train", packed_train), ("validation", packed_validation)):
        if count > 1:
            raise ValueError(
                f"data.{split} contains multiple megatron_sft_packed datasets. "
                "Merge them into one packed dataset per split."
            )


def check_sft_v2(config: SFTV2MasterConfig) -> None:
    """Check configuration prerequisites and conflicts for SFT v2."""
    pass


def check_single_controller(config: SingleControllerMasterConfig) -> None:
    """Check configuration prerequisites and conflicts for SingleController."""
    pass


def check_xtoken_off_policy_distillation(config: BaseModel) -> None:
    """Check configuration prerequisites and conflicts for XToken off-policy distillation."""
    pass
