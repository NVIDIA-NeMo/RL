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
    pass


def check_rm(config: RMMasterConfig) -> None:
    """Check configuration prerequisites and conflicts for RM."""
    pass


def check_sft(config: SFTMasterConfig) -> None:
    """Check configuration prerequisites and conflicts for SFT."""
    pass


def check_sft_v2(config: SFTV2MasterConfig) -> None:
    """Check configuration prerequisites and conflicts for SFT v2."""
    pass


def check_single_controller(config: SingleControllerMasterConfig) -> None:
    """Check configuration prerequisites and conflicts for SingleController."""
    pass


def check_xtoken_off_policy_distillation(config: BaseModel) -> None:
    """Check configuration prerequisites and conflicts for XToken off-policy distillation."""
    pass
