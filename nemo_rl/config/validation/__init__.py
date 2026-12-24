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

from typing import Any, TypeVar

from pydantic import BaseModel

from nemo_rl.config.interfaces import EntryPoint
from nemo_rl.config.validation.config_overrides import apply_config_overrides
from nemo_rl.config.validation.incompatible_checks import check_incompatible_config
from nemo_rl.config.validation.outdated_checks import check_outdated_config
from nemo_rl.config.validation.unsupported_checks import check_unsupported_feature

# Let type checkers infer the return type of validate_config from config_type.
ConfigT = TypeVar("ConfigT", bound=BaseModel)


def validate_config(
    config: dict[str, Any], *, entrypoint: EntryPoint, config_type: type[ConfigT]
) -> ConfigT:
    """Apply overrides in place and return the validated model for the entrypoint.

    Simulator runs use the same recipe checks as SingleController training.
    This function skips simulator-specific overrides and checks. Keep them in
    nemo_rl/algorithms/single_controller_utils/ alongside the simulator.
    """
    apply_config_overrides(config, entrypoint=entrypoint)
    # Outdated config checks apply only to training YAML files.
    if entrypoint != EntryPoint.EVAL:
        check_outdated_config(config)
    validated = config_type.model_validate(config)
    check_incompatible_config(validated, entrypoint=entrypoint)
    check_unsupported_feature(validated, entrypoint=entrypoint)
    return validated
