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
"""Check feature combinations across configuration sections."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from pydantic import BaseModel

from nemo_rl.config.validation.interfaces import EntryPoint
from nemo_rl.config.validation.unsupported_checks.utils import (
    raise_unsupported_feature,
)
from nemo_rl.config.validation.utils import get_env_config, get_generation_config

if TYPE_CHECKING:
    from nemo_rl.models.generation.interfaces import GenerationConfig


def _check_validation_sampling(
    generation: GenerationConfig | None,
    env: dict[str, Any] | None,
    *,
    entrypoint: EntryPoint,
) -> None:
    """Reject validation sampling overrides the rollout environment cannot honor."""
    # resolve config
    if generation is None:
        return
    backend = generation["backend"]
    enable_nemo_gym = bool(env and env.get("should_use_nemo_gym"))
    val_sampling_overridden = (
        generation["val_temperature"] != generation["temperature"]
        or generation["val_top_p"] != generation["top_p"]
        or generation["val_top_k"] != generation["top_k"]
    )

    # validation sampling
    if val_sampling_overridden:
        # native singlecontroller validation supports validation sampling
        if (
            entrypoint == EntryPoint.SINGLE_CONTROLLER
            and backend == "vllm"
            and not generation["colocated"]["enabled"]
            and not generation.get("dynamo")
            and not enable_nemo_gym
        ):
            return

        # backend, should_use_nemo_gym
        if backend not in ("vllm", "trtllm") or not enable_nemo_gym:
            raise_unsupported_feature(
                feature="validation sampling overrides without vLLM or TRT-LLM NeMo-Gym rollouts",
                suggestion="match validation sampling parameters to training or use vLLM or TRT-LLM NeMo-Gym rollouts.",
            )

        # val_top_k
        # NeMo-Gym sends only temperature and top_p, so servers use those
        # values to select the training or validation top_k.
        if (
            generation["val_temperature"] == generation["temperature"]
            and generation["val_top_p"] == generation["top_p"]
        ):
            raise_unsupported_feature(
                feature="generation.val_top_k overrides",
                condition="using NeMo-Gym",
                suggestion="match val_top_k to top_k or change val_temperature or val_top_p too.",
            )


def check_cross_section(config: BaseModel, *, entrypoint: EntryPoint) -> None:
    """Reject unsupported combinations that span multiple configuration sections.

    Resolve each section once here. Group checks by feature and pass each
    feature's helper only the sections it needs.
    """
    # resolve config
    generation = get_generation_config(config)
    env = get_env_config(config)

    # dispatch checks
    _check_validation_sampling(generation, env, entrypoint=entrypoint)
