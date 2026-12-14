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
from nemo_rl.config.validation.utils import (
    get_data_config,
    get_env_config,
    get_generation_config,
    get_policy_config,
)

if TYPE_CHECKING:
    from nemo_rl.data import DataConfig
    from nemo_rl.models.generation.interfaces import GenerationConfig
    from nemo_rl.models.policy import PolicyConfig


def _check_validation_sampling(
    generation: GenerationConfig | None,
    env: dict[str, Any] | None,
    *,
    entrypoint: EntryPoint,
) -> None:
    """Reject validation sampling overrides the rollout environment cannot honor."""
    if generation is None:
        return

    val_sampling_overridden = (
        generation["val_temperature"] != generation["temperature"]
        or generation["val_top_p"] != generation["top_p"]
        or generation["val_top_k"] != generation["top_k"]
    )
    if not val_sampling_overridden:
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


def _check_energon_packing(
    data: DataConfig | None,
    policy: PolicyConfig | None,
    *,
    entrypoint: EntryPoint,
) -> None:
    """Reject training features unsupported with Energon packing."""
    if entrypoint != EntryPoint.SFT_V2 or data is None or policy is None:
        return

    energon = data.get("energon")
    if energon is None or energon.task_encoder.packing is None:
        return

    # resolve config
    dynamic_batching = policy["dynamic_batching"]
    megatron = policy.get("megatron_cfg")

    # dynamic_batching
    if dynamic_batching["enabled"]:
        raise_unsupported_feature(
            feature="dynamic batching",
            condition="using Energon packing",
            suggestion="set policy.dynamic_batching.enabled=false.",
        )

    # hybridep
    if (
        megatron
        and megatron["enabled"]
        and megatron.get("moe_token_dispatcher_type") == "flex"
        and megatron.get("moe_flex_dispatcher_backend") == "hybridep"
    ):
        raise_unsupported_feature(
            feature="hybridep flex dispatch",
            condition="using Energon packing",
            suggestion="disable Energon packing or use a different MoE dispatcher.",
        )


def check_cross_section(config: BaseModel, *, entrypoint: EntryPoint) -> None:
    """Reject unsupported combinations that span multiple configuration sections.

    Resolve each section once here. Group checks by feature and pass each
    feature's helper only the sections it needs.
    """
    # resolve config
    generation = get_generation_config(config)
    env = get_env_config(config)
    data = get_data_config(config)
    policy = get_policy_config(config)

    # dispatch checks
    _check_validation_sampling(generation, env, entrypoint=entrypoint)
    _check_energon_packing(data, policy, entrypoint=entrypoint)
