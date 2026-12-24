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

from typing import Annotated, Literal, Optional

from pydantic import BaseModel, Field


class AdvEstimatorConfig(BaseModel, extra="allow"):
    """Configuration for advantage estimator (GRPO, GDPO, OPD, or Reinforce++)."""

    name: Literal["grpo", "gdpo", "opd", "reinforce_plus_plus"] = "grpo"
    # GRPO specific
    normalize_rewards: bool = True
    # Full valid-group sample SD; only valid with use_leave_one_out_baseline=true.
    full_group_std: Optional[bool] = None
    use_leave_one_out_baseline: bool = True
    # GDPO specific: optional per-component weights w_n for the aggregation.
    reward_weights: dict[str, float] | None = None
    # Reinforce++ specific
    minus_baseline: bool = True
    # OPD specific: TROPD proximal-teacher weight alpha in (0, 1]. The advantage
    # targets the mixture log(alpha * p_teacher + (1 - alpha) * p_student)
    # instead of the teacher itself; 1.0 is plain MOPD.
    proximal_teacher_alpha: Annotated[float, Field(gt=0.0, le=1.0)] = 1.0
    # OPD specific: subtract the mean advantage over every valid token in the
    # batch the estimator sees (a whole step; see OPDAdvantageEstimator).
    subtract_global_baseline: bool = False


class GAEConfig(BaseModel, extra="allow"):
    """Configuration for the value-model advantage estimators (PPO)."""

    name: Literal["gae", "raw_reward"] = "gae"
    gae_lambda: float = 0.95
    gae_gamma: float = 1.0
    normalize_advantages: bool = True
    # VAPO decoupled GAE (None = standard GAE, no decoupling)
    gae_lambda_value: Optional[float] = None
    gae_lambda_policy: Optional[float] = None
    # Length-adaptive λ_policy = 1 - 1/(α·l). 0 = disabled.
    length_adaptive_alpha: float = 0.0
