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
    get_policy_configs,
    is_automodel_enabled,
    is_megatron_enabled,
)
from nemo_rl.config.validation.incompatible_checks import algo
from nemo_rl.config.validation.incompatible_checks.cross_section import (
    check_cross_section,
)
from nemo_rl.config.validation.incompatible_checks.generation import check_generation
from nemo_rl.config.validation.incompatible_checks.other import check_other
from nemo_rl.config.validation.incompatible_checks.policy import check_policy

if TYPE_CHECKING:
    from nemo_rl.algorithms.cross_tokenizer_distillation import (
        MasterConfig as XTokenMasterConfig,
    )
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
    from nemo_rl.evals.eval import MasterConfig as EvalMasterConfig


def check_incompatible_config(config: BaseModel, *, entrypoint: EntryPoint) -> None:
    """Reject conflicting settings and missing prerequisites at startup.

    Run common and algorithm-specific checks on the validated MasterConfig
    before checking feature support.

    Args:
        config: The validated MasterConfig.
        entrypoint: The execution entrypoint, or EntryPoint.NONE for common checks only.
    """
    # algorithm selection
    # shared checks need to know which algorithm supplies the rollout settings
    if entrypoint == EntryPoint.SINGLE_CONTROLLER:
        sc = cast("SingleControllerMasterConfig", config)
        if (sc.grpo is not None) == (sc.ppo is not None):
            raise ValueError("Exactly one of grpo or ppo must be set.")

    # training backend selection
    # generation and policy checks rely on a single active backend per training block
    for path, policy in get_policy_configs(config):
        megatron = policy.get("megatron_cfg")
        automodel = policy.get("automodel_cfg")
        if (
            entrypoint in (EntryPoint.EVAL, EntryPoint.NONE)
            and megatron is None
            and automodel is None
        ):
            continue

        megatron_enabled = is_megatron_enabled(megatron)
        automodel_enabled = is_automodel_enabled(automodel)
        if megatron_enabled == automodel_enabled:
            raise ValueError(
                f"Exactly one of {path}.megatron_cfg.enabled or "
                f"{path}.automodel_cfg.enabled must be true."
            )

    # dispatch common checks
    check_generation(config, entrypoint=entrypoint)
    check_policy(config, entrypoint=entrypoint)
    check_cross_section(config, entrypoint=entrypoint)
    check_other(config, entrypoint=entrypoint)

    # dispatch algorithm-specific checks
    algo.check_common(config, entrypoint=entrypoint)
    if entrypoint == EntryPoint.DISTILLATION:
        algo.check_distillation(cast("DistillationMasterConfig", config))
    elif entrypoint == EntryPoint.DPO:
        algo.check_dpo(cast("DPOMasterConfig", config))
    elif entrypoint == EntryPoint.EVAL:
        algo.check_eval(cast("EvalMasterConfig", config))
    elif entrypoint == EntryPoint.GRPO:
        algo.check_grpo(cast("GRPOMasterConfig", config))
    elif entrypoint == EntryPoint.MPO:
        algo.check_mpo(cast("MPOMasterConfig", config))
    elif entrypoint == EntryPoint.PPO:
        algo.check_ppo(cast("PPOMasterConfig", config))
    elif entrypoint == EntryPoint.RM:
        algo.check_rm(cast("RMMasterConfig", config))
    elif entrypoint == EntryPoint.SFT:
        algo.check_sft(cast("SFTMasterConfig", config))
    elif entrypoint == EntryPoint.SFT_V2:
        algo.check_sft_v2(cast("SFTV2MasterConfig", config))
    elif entrypoint == EntryPoint.SINGLE_CONTROLLER:
        algo.check_single_controller(cast("SingleControllerMasterConfig", config))
    elif entrypoint == EntryPoint.XTOKEN_OFF_POLICY_DISTILLATION:
        algo.check_xtoken_off_policy_distillation(cast("XTokenMasterConfig", config))
    elif entrypoint == EntryPoint.NONE:
        pass
    else:
        raise ValueError(f"Unknown entrypoint: {entrypoint}")
