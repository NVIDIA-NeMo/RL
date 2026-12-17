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

from nemo_rl.config.interfaces import EntryPoint
from nemo_rl.config.utils import (
    get_generation_config,
    is_validation_enabled,
    is_validation_sampling_overridden,
)

if TYPE_CHECKING:
    from nemo_rl.models.generation.interfaces import GenerationConfig


def _check_validation_sampling(
    config: BaseModel,
    generation: GenerationConfig | None,
    *,
    entrypoint: EntryPoint,
) -> None:
    """Require a validation path that consumes the sampling overrides."""
    if generation is None or not is_validation_sampling_overridden(generation):
        return

    # resolve config
    grpo = getattr(config, "grpo", None)
    validation_sampling_enabled = (
        entrypoint in (EntryPoint.GRPO, EntryPoint.SINGLE_CONTROLLER)
        and getattr(config, "ppo", None) is None
        and is_validation_enabled(grpo)
    )

    # unused validation sampling overrides
    if not validation_sampling_enabled:
        if entrypoint == EntryPoint.EVAL:
            path = "generation"
        else:
            path = "policy.generation"
        raise ValueError(
            f"This run does not use {path}.val_temperature, val_top_p or val_top_k. "
            "Remove the overrides or set them equal to temperature, top_p and top_k, respectively."
        )


def check_cross_section(config: BaseModel, *, entrypoint: EntryPoint) -> None:
    """Check shared features whose compatibility depends on multiple config sections.

    Use one private helper per feature and call it once under # dispatch checks.
    Resolve common sections here. Pass config to helpers that need to read
    feature-specific settings. Keep entrypoint-specific features in algo.py.
    """
    # resolve config
    generation = get_generation_config(config)

    # dispatch checks
    _check_validation_sampling(config, generation, entrypoint=entrypoint)
