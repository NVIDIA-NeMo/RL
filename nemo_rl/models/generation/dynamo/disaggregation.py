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

"""Dynamo P/D topology over NeMo RL's native vLLM generation workers."""

import os
from collections.abc import Mapping
from typing import Any, Literal, cast

from nemo_rl.models.generation.disagg_layout import plan_engines, resolve_disagg_layout
from nemo_rl.models.generation.dynamo.config import dynamo_cfg, dynamo_enabled
from nemo_rl.models.generation.interfaces import (
    DisaggConfig,
    GenerationConfig,
    sampler_replay_enabled,
)

WorkerRole = Literal["aggregated", "prefill", "decode"]
ENGINE_SLOT_ENV = "NRL_VLLM_ENGINE_SLOT"
NIXL_SIDE_CHANNEL_BASE_PORT = 8800


def resolve_dynamo_disaggregation(config: Mapping[str, Any]) -> DisaggConfig:
    """Read the shared layout and reject unsupported Dynamo P/D combinations."""
    layout = resolve_disagg_layout(config)
    if not layout.enabled:
        return layout
    if config["backend"] != "vllm" or not dynamo_enabled(config):
        raise ValueError("Dynamo P/D requires backend=vllm and dynamo=true")
    vllm = config["vllm_cfg"]
    if config["colocated"]["enabled"]:
        raise ValueError("Dynamo P/D requires colocated.enabled=false")
    if layout.num_frontend_workers != 1 or layout.frontend_tokenize:
        raise ValueError(
            "Dynamo P/D requires num_frontend_workers=1 and frontend_tokenize=false"
        )
    if dynamo_cfg(config).frontend_args.num_frontends != 1:
        raise ValueError(
            "Dynamo P/D currently requires dynamo_cfg.frontend_args.num_frontends=1"
        )
    if (
        vllm["pipeline_parallel_size"] != 1
        or vllm["expert_parallel_size"] > vllm["tensor_parallel_size"]
    ):
        raise ValueError(
            "Dynamo P/D currently supports TP engines with PP=1 and no cross-engine EP"
        )
    kwargs = config.get("vllm_kwargs") or {}
    for key in (
        "speculative_config",
        "kv_transfer_config",
        "enable_return_routed_experts",
    ):
        if kwargs.get(key):
            raise ValueError(
                f"Dynamo P/D does not support user-supplied vllm_kwargs.{key}"
            )
    if sampler_replay_enabled(cast(GenerationConfig, config)):
        raise ValueError("Dynamo P/D does not yet support sampler replay")
    return layout


def dynamo_worker_role(config: Mapping[str, Any]) -> WorkerRole:
    """Resolve the native engine's role from its generation-group rank."""
    layout = resolve_dynamo_disaggregation(config)
    if not layout.enabled:
        return "aggregated"
    width = config["vllm_cfg"]["tensor_parallel_size"]
    rank = int(os.environ["RANK"])
    engine_count = int(os.environ["WORLD_SIZE"]) // width
    roles, _, _ = plan_engines(
        engine_count * width,
        layout=layout,
        aggregated_width=width,
        prefill_width=width,
        decode_width=width,
        backend_cfg_key="vllm_cfg",
    )
    if rank < 0 or rank // width >= len(roles):
        raise ValueError("Dynamo worker rank is outside the generation fleet")
    return cast(WorkerRole, roles[rank // width])
