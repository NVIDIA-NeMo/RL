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

from typing import TYPE_CHECKING, Any, Iterator

from pydantic import BaseModel

from nemo_rl.config.interfaces import EntryPoint
from nemo_rl.models.policy.draft_config import coerce_draft_config

if TYPE_CHECKING:
    from nemo_rl.data import DataConfig
    from nemo_rl.models.generation.interfaces import GenerationConfig
    from nemo_rl.models.policy import PolicyConfig
    from nemo_rl.models.policy.draft_config import DraftConfig


# =============================================================================
# Shortcuts for reading config sections across entrypoints
# =============================================================================


def get_data_config(config: BaseModel) -> DataConfig | None:
    """Read data settings from the top-level config."""
    data = getattr(config, "data", None)
    return dict(data) if isinstance(data, BaseModel) else data


def get_env_config(config: BaseModel) -> dict[str, Any] | None:
    """Read environment settings from the top-level config."""
    env = getattr(config, "env", None)
    return dict(env) if isinstance(env, BaseModel) else env


def get_policy_config(config: BaseModel) -> PolicyConfig | None:
    """Read the top-level policy block."""
    policy = getattr(config, "policy", None)
    return dict(policy) if isinstance(policy, BaseModel) else policy


def get_draft_config(policy: PolicyConfig) -> DraftConfig | None:
    """Read a validated draft or a raw draft mapping from an XToken teacher."""
    draft = policy.get("draft")
    if draft is None:
        return None

    return coerce_draft_config(draft)


def get_generation_config(config: BaseModel) -> GenerationConfig | None:
    """Read generation settings from the policy or the top-level config."""
    policy_config = get_policy_config(config)
    if policy_config is not None:
        return policy_config.get("generation")
    return getattr(config, "generation", None)


def get_policy_configs(
    config: BaseModel | dict[str, Any],
) -> Iterator[tuple[str, dict[str, Any]]]:
    """Yields (dotted path, config) for every block that selects a training backend.

    The policy, the value model, the teachers and the reward-model environment. A check
    for any backend key can iterate these rather than re-deriving the locations.

    Distillation keeps its single teacher under "teacher", while the multi-teacher
    algorithms use a "teachers" list, so both spellings are visited.
    """
    if isinstance(config, BaseModel):
        config = dict(config)

    # policy, value model and single-teacher (distillation) blocks
    blocks = [
        (section, config.get(section)) for section in ("policy", "value", "teacher")
    ]

    # multi-teacher blocks
    teachers = config.get("teachers")
    if isinstance(teachers, (list, tuple)):
        blocks += [(f"teachers.{i}", t) for i, t in enumerate(teachers)]

    # reward-model environment block
    env = config.get("env")
    if isinstance(env, dict):
        blocks.append(("env.reward_model", env.get("reward_model")))

    for path, block in blocks:
        if isinstance(block, BaseModel):
            block = dict(block)
        if isinstance(block, dict):
            yield path, block


# =============================================================================
# Feature flags
# =============================================================================


def is_async_grpo_enabled(config: BaseModel, *, entrypoint: EntryPoint) -> bool:
    """Return whether the GRPO entrypoint runs asynchronous training."""
    if entrypoint != EntryPoint.GRPO:
        return False

    grpo = getattr(config, "grpo", None)
    async_grpo = getattr(grpo, "async_grpo", None)
    return async_grpo is not None and async_grpo.enabled
