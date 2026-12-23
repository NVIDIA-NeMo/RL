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

from typing import TYPE_CHECKING, Any, cast

from pydantic import BaseModel

from nemo_rl.config.constants import VLLM_SPARSE_REFIT_TRANSPORTS
from nemo_rl.config.interfaces import EntryPoint
from nemo_rl.config.utils import (
    get_draft_config,
    get_env_config,
    get_generation_config,
    get_policy_configs,
    is_validation_sampling_overridden,
)
from nemo_rl.config.validation.unsupported_checks.utils import (
    raise_unsupported_feature,
)

if TYPE_CHECKING:
    from nemo_rl.models.generation.interfaces import GenerationConfig


def _check_validation_sampling(
    generation: GenerationConfig | None,
    env: dict[str, Any] | None,
    *,
    entrypoint: EntryPoint,
) -> None:
    """Reject validation sampling overrides that the selected backend cannot support."""
    if generation is None or not is_validation_sampling_overridden(generation):
        return

    # resolve config
    backend = generation["backend"]
    enable_nemo_gym = bool(env and env.get("should_use_nemo_gym"))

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
    # Gym servers use temperature and top_p to select the top_k profile.
    if not any(
        val_key in generation and generation.get(val_key) != generation.get(key)
        for val_key, key in (
            ("val_temperature", "temperature"),
            ("val_top_p", "top_p"),
        )
    ):
        raise_unsupported_feature(
            feature="generation.val_top_k overrides",
            condition="using NeMo-Gym",
            suggestion="match val_top_k to top_k or change val_temperature or val_top_p too.",
        )


def _check_draft_refit(config: BaseModel) -> None:
    """Reject transports that cannot stream draft weights during refit."""
    for path, policy in get_policy_configs(config):
        draft = get_draft_config(policy)
        if draft is None or not draft.enabled:
            continue

        # resolve config
        generation = policy.get("generation")
        if generation is None:
            continue
        refit_transport = cast(str | None, generation.get("refit_transport"))

        # SGLang's checkpoint-engine receiver cannot load draft.* tensors
        if (
            generation.get("backend") == "sglang"
            and refit_transport is not None
            and (refit_transport == "nixl" or ":" in refit_transport)
        ):
            raise_unsupported_feature(
                feature=f"{path}.generation.refit_transport={refit_transport}",
                condition="co-training a draft model with SGLang checkpoint-engine refit",
                suggestion=f"set {path}.draft.enabled=false to use this transport.",
            )

        # sparse refits skip draft weights and nccl_reshard misroutes draft FFN
        # weights, leaving the serving draft stale
        if (
            refit_transport == "nccl_reshard"
            or refit_transport in VLLM_SPARSE_REFIT_TRANSPORTS
        ):
            raise_unsupported_feature(
                feature=f"{path}.generation.refit_transport={refit_transport}",
                condition="co-training a draft model",
                suggestion=f"set {path}.generation.refit_transport=null to refit all draft weights.",
            )


def check_cross_section(config: BaseModel, *, entrypoint: EntryPoint) -> None:
    """Check shared features whose support depends on multiple config sections.

    Use one private helper per feature and call it once under # dispatch checks.
    Resolve common sections here. Pass config to helpers that need to read
    feature-specific settings. Keep entrypoint-specific features in algo.py.
    """
    # resolve config
    generation = get_generation_config(config)
    env = get_env_config(config)

    # dispatch checks
    _check_validation_sampling(generation, env, entrypoint=entrypoint)
    _check_draft_refit(config)
