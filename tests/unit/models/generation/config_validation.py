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

from typing import Any, Mapping

from pydantic import BaseModel

from nemo_rl.config.interfaces import EntryPoint
from nemo_rl.config.validation.incompatible_checks import generation as incompatible
from nemo_rl.config.validation.unsupported_checks import generation as unsupported


class GenerationTestConfig(BaseModel):
    policy: dict[str, Any] | None = None
    generation: dict[str, Any] | None = None
    env: dict[str, Any] | None = None


def check_generation(
    generation: Mapping[str, Any], *, is_eval: bool = False, **policy: Any
) -> None:
    """Exercise the generation checks with a partial training or evaluation config."""
    if is_eval:
        config = GenerationTestConfig(generation=dict(generation))
        entrypoint = EntryPoint.EVAL
    else:
        config = GenerationTestConfig(policy={**policy, "generation": generation})
        entrypoint = EntryPoint.NONE
    incompatible.check_generation(config, entrypoint=entrypoint)
    unsupported.check_generation(config, entrypoint=entrypoint)


def check_vllm(generation: Mapping[str, Any]) -> None:
    """Supply the backend for tests that only specify vLLM settings."""
    check_generation({"backend": "vllm", **generation})
