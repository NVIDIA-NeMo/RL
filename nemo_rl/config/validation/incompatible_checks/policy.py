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
    get_policy_configs,
    is_automodel_enabled,
    is_megatron_enabled,
)


def check_policy(config: BaseModel, *, entrypoint: EntryPoint) -> None:
    """Check training policy and backend settings for conflicts."""
    for path, policy in get_policy_configs(config):
        megatron = policy.get("megatron_cfg")
        automodel = policy.get("automodel_cfg")
        if (
            entrypoint in (EntryPoint.EVAL, EntryPoint.NONE)
            and megatron is None
            and automodel is None
        ):
            continue

        # resolve config
        megatron_enabled = is_megatron_enabled(megatron)
        automodel_enabled = is_automodel_enabled(automodel)

        # training backend selection
        if megatron_enabled == automodel_enabled:
            raise ValueError(
                f"Exactly one of {path}.megatron_cfg.enabled or "
                f"{path}.automodel_cfg.enabled must be true."
            )

        # zero train-gen mismatch
        if (
            entrypoint == EntryPoint.GRPO
            and path == "policy"
            and megatron_enabled
            and (
                megatron.get("zero_train_gen_mismatch")
                or megatron.get("batch_invariant_mode")
            )
        ):
            # zero_train_gen_mismatch imports config through generation
            from nemo_rl.models.megatron.zero_train_gen_mismatch import (
                validate_zero_train_gen_kl,
            )

            validate_zero_train_gen_kl(policy, check_environment=False)
