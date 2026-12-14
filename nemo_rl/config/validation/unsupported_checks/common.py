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
"""Run checks shared across entrypoints."""

from pydantic import BaseModel

from nemo_rl.config.validation.interfaces import EntryPoint
from nemo_rl.config.validation.unsupported_checks.generation import check_generation
from nemo_rl.config.validation.unsupported_checks.policy import check_policy


def check_common(config: BaseModel, *, entrypoint: EntryPoint) -> None:
    """Reject unsupported configurations shared by all entrypoints."""
    check_policy(config)
    check_generation(config, entrypoint=entrypoint)
