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

"""Backend-agnostic Rollout Routing Replay (R3) configuration and validation."""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal, TypedDict, cast

if TYPE_CHECKING:
    from nemo_rl.models.generation.vllm import VllmConfig
    from nemo_rl.models.policy import PolicyConfig


class RouterReplayConfigDisabled(TypedDict):
    enabled: Literal[False]


class RouterReplayConfig(TypedDict):
    enabled: Literal[True]


def router_replay_enabled(config: PolicyConfig) -> bool:
    """Return True if Rollout Routing Replay (R3) is enabled in ``config``."""
    return bool((config.get("router_replay") or {}).get("enabled", False))


def configure_vllm_for_router_replay(config: PolicyConfig) -> None:
    """Apply vLLM settings required for router replay correctness."""
    if not router_replay_enabled(config):
        return

    generation = config.get("generation")
    if generation is None:
        generation = cast("VllmConfig", {})
        config["generation"] = generation
    vllm_generation = cast("VllmConfig", generation)
    vllm_kwargs = vllm_generation.setdefault("vllm_kwargs", {})
    vllm_kwargs["enable_return_routed_experts"] = True


def _validate_megatron_generation_router_replay_config(config: PolicyConfig) -> None:
    """Reject MInf layouts that cannot record whole-model routes.

    Kept inside the ``backend == "megatron"`` branch: ``merged_inference_megatron_cfg``
    raises on unrelated ``inference_optimized`` combinations that vLLM configs
    never see.
    """
    from nemo_rl.models.generation.megatron.config import (
        merged_inference_megatron_cfg,
    )

    # MInf records routes into RouterReplay.global_router_replay_instances, which
    # is rank-local, and only ever all-gathers them across TP. With inference
    # PP > 1 the payload's layer axis covers one pipeline stage, and the
    # RouteLayout column check rejects it a full rollout later. Inference
    # PP defaults to training PP, so this is not opt-in.
    inference_pp = merged_inference_megatron_cfg(config).get(
        "pipeline_model_parallel_size", 1
    )
    if inference_pp != 1:
        raise ValueError(
            "router_replay.enabled with Megatron generation requires "
            "pipeline_model_parallel_size=1 on the generation model (got "
            f"{inference_pp}); MInf routing indices are recorded per pipeline "
            "stage and are never gathered across PP. Set policy.generation."
            "mcore_generation_config.pipeline_model_parallel_size=1."
        )


def validate_router_replay_config(config: PolicyConfig) -> None:
    """Validate Megatron router replay configuration and install fallback patch."""
    if not router_replay_enabled(config):
        return

    generation = config.get("generation") or {}
    megatron_cfg = config.get("megatron_cfg") or {}

    if generation.get("backend") not in ("vllm", "megatron"):
        raise ValueError("router_replay.enabled requires vLLM or Megatron generation.")
    if not megatron_cfg.get("enabled", False):
        raise ValueError("router_replay.enabled requires the Megatron policy backend.")

    vpp_size = megatron_cfg.get("virtual_pipeline_model_parallel_size")
    if vpp_size not in (None, 1):
        raise ValueError(
            "router_replay.enabled does not support virtual pipeline parallelism yet."
        )
    if generation.get("backend") == "megatron":
        _validate_megatron_generation_router_replay_config(config)

    from nemo_rl.router_replay.megatron import _install_missing_route_fallback_patch

    _install_missing_route_fallback_patch()
