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

from nemo_rl.algorithms.opd import OnPolicyDistillationConfig
from nemo_rl.config import EntryPoint
from nemo_rl.config.validation.config_overrides import apply_config_overrides


def resolve_opd_config(*, entrypoint=EntryPoint.GRPO, policy=None, **opd):
    """Apply teacher overrides before constructing the OPD schema."""
    apply_config_overrides(
        {"policy": policy, "on_policy_distillation": opd}, entrypoint=entrypoint
    )
    return OnPolicyDistillationConfig(**opd)
