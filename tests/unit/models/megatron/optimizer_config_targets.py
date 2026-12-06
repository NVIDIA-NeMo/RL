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
"""Import targets of the policy.megatron_cfg optimizer keys in test_megatron_setup.py.

Separate from test_megatron_setup.py so the test module imports without Megatron
outside the mcore test lane; these are resolved by import path in mcore tests only.
"""

from dataclasses import dataclass

from megatron.bridge.training.config import (
    OptimizerConfig,
    OptimizerConfigOverrideProvider,
)


@dataclass
class CustomOptimizerConfig(OptimizerConfig):
    """An optimizer config with a field Megatron's OptimizerConfig does not define."""

    custom_momentum: float = 0.0


class NotAnOptimizerConfig:
    """A class that is neither an OptimizerConfig nor an override provider."""


@dataclass
class CustomOverrideProvider(OptimizerConfigOverrideProvider):
    """An override provider built without arguments."""


def identity_pre_wrap_hook(model: list) -> list:
    """A pre-wrap hook that returns the model chunks unchanged."""
    return model
