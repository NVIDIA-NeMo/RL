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
from nemo_rl.config.utils import get_generation_config

if TYPE_CHECKING:
    from nemo_rl.models.generation.interfaces import GenerationConfig


def _check_vllm_generation(generation: GenerationConfig) -> None:
    """Check vLLM generation prerequisites."""
    if generation.get("vllm_cfg") is None:
        raise ValueError("vLLM generation requires generation.vllm_cfg.")


def _check_megatron_generation(generation: GenerationConfig) -> None:
    """Check Megatron generation prerequisites."""
    if generation.get("mcore_generation_config") is None:
        raise ValueError(
            "Megatron generation requires generation.mcore_generation_config."
        )


def _check_trtllm_generation(generation: GenerationConfig) -> None:
    """Check TRT-LLM generation prerequisites."""
    if generation.get("trtllm_cfg") is None:
        raise ValueError("TRT-LLM generation requires generation.trtllm_cfg.")


def check_generation(config: BaseModel, *, entrypoint: EntryPoint) -> None:
    """Check generation settings and backend prerequisites."""
    generation = get_generation_config(config)
    if generation is None or not generation.get("backend"):
        if entrypoint == EntryPoint.EVAL:
            raise ValueError("generation.backend is required.")
        if entrypoint in (
            EntryPoint.GRPO,
            EntryPoint.PPO,
            EntryPoint.DISTILLATION,
            EntryPoint.SINGLE_CONTROLLER,
        ):
            raise ValueError("policy.generation.backend is required.")
        return

    # resolve config
    backend = generation["backend"]

    # dispatch checks
    if backend == "megatron":
        _check_megatron_generation(generation)
    elif backend == "trtllm":
        _check_trtllm_generation(generation)
    elif backend == "vllm":
        _check_vllm_generation(generation)
