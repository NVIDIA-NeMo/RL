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

from copy import deepcopy
from typing import TYPE_CHECKING, Any, Mapping

from pydantic import BaseModel

from nemo_rl.config.interfaces import EntryPoint
from nemo_rl.config.validation.config_overrides import (
    apply_megatron_generation_overrides,
    apply_trtllm_overrides,
)
from nemo_rl.config.validation.incompatible_checks import generation as incompatible
from nemo_rl.config.validation.incompatible_checks.cross_section import (
    check_cross_section as check_incompatible_cross_section,
)
from nemo_rl.config.validation.unsupported_checks import generation as unsupported
from nemo_rl.config.validation.unsupported_checks.cross_section import (
    check_cross_section as check_unsupported_cross_section,
)

if TYPE_CHECKING:
    from nemo_rl.algorithms.single_controller_utils.config import MasterConfig


class GenerationTestConfig(BaseModel):
    policy: dict[str, Any] | None = None
    generation: dict[str, Any] | None = None
    env: dict[str, Any] | None = None


def check_generation(
    generation: Mapping[str, Any], *, is_eval: bool = False, **policy: Any
) -> None:
    """Exercise the generation checks with a partial training or evaluation config."""
    generation_copy = deepcopy(dict(generation))
    if is_eval:
        entrypoint = EntryPoint.EVAL
        raw_config = {"generation": generation_copy}
    else:
        entrypoint = EntryPoint.NONE
        raw_config = {"policy": {**policy, "generation": generation_copy}}
    apply_trtllm_overrides(raw_config, entrypoint=entrypoint)
    apply_megatron_generation_overrides(raw_config)
    config = GenerationTestConfig(**raw_config)
    incompatible.check_generation(config, entrypoint=entrypoint)
    unsupported.check_generation(config, entrypoint=entrypoint)


def check_vllm(generation: Mapping[str, Any]) -> None:
    """Supply the backend for tests that only specify vLLM settings."""
    check_generation({"backend": "vllm", **generation})


def single_controller_config(
    policy: Mapping[str, Any], data: dict | None = None
) -> "MasterConfig":
    """Build the SingleController sections used by the generation checks."""
    from nemo_rl.algorithms.loss.loss_functions import ClippedPGLossConfig
    from nemo_rl.algorithms.single_controller_utils.config import (
        AsyncRLConfig,
        MasterConfig,
    )

    return MasterConfig.model_construct(
        policy=policy,
        data=data or {},
        env={},
        loss_fn=ClippedPGLossConfig.model_construct(),
        async_rl=AsyncRLConfig(recompute_kv_cache_after_weight_updates=False),
    )


def check_single_controller_generation(config: "MasterConfig") -> None:
    """Run generation checks in startup order."""
    incompatible.check_generation(config, entrypoint=EntryPoint.SINGLE_CONTROLLER)
    unsupported.check_generation(config, entrypoint=EntryPoint.SINGLE_CONTROLLER)


def check_generation_without_policy(
    generation: Mapping[str, Any], *, is_eval: bool = False
) -> None:
    """Run generation and cross-section checks without a training backend."""
    config = GenerationTestConfig(generation=dict(generation))
    entrypoint = EntryPoint.EVAL if is_eval else EntryPoint.NONE
    incompatible.check_generation(config, entrypoint=entrypoint)
    check_incompatible_cross_section(config, entrypoint=entrypoint)
    unsupported.check_generation(config, entrypoint=entrypoint)
    check_unsupported_cross_section(config, entrypoint=entrypoint)
