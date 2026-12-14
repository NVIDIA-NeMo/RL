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
"""Check feature support for training backends."""

from __future__ import annotations

from typing import TYPE_CHECKING

from pydantic import BaseModel

from nemo_rl.config.validation.unsupported_checks.utils import (
    raise_unsupported_feature,
)
from nemo_rl.config.validation.utils import train_backend_configs

if TYPE_CHECKING:
    from nemo_rl.models.policy import PolicyConfig


def _check_automodel(backend_config: PolicyConfig, *, path: str) -> None:
    """Reject unsupported Automodel training configurations."""
    # resolve config
    automodel_cfg = backend_config["automodel_cfg"]
    packing = backend_config.get("sequence_packing")
    hf_config_overrides = backend_config.get("hf_config_overrides")
    rope_scaling = (
        hf_config_overrides.get("rope_scaling") if hf_config_overrides else None
    )

    # yarn
    if rope_scaling and rope_scaling.get("rope_type") == "yarn":
        raise_unsupported_feature(
            feature="YaRN RoPE scaling",
            condition=f"using Automodel for {path}",
            suggestion="use the Megatron backend.",
        )

    # context_parallel_size, sequence_packing
    if automodel_cfg["context_parallel_size"] > 1 and packing and packing["enabled"]:
        raise_unsupported_feature(
            feature="context parallel + sequence packing",
            condition=f"using Automodel for {path}",
            suggestion=f"set {path}.automodel_cfg.context_parallel_size=1 or disable sequence packing.",
            tracking_url="https://github.com/NVIDIA/NeMo-RL/blob/main/docs/model-quirks.md#context-parallel-with-automodel",
        )


def _check_megatron(backend_config: PolicyConfig, *, path: str) -> None:
    """Reject unsupported Megatron training configurations."""
    # resolve config
    megatron_cfg = backend_config["megatron_cfg"]
    packing = backend_config.get("sequence_packing")
    generation = backend_config.get("generation")
    draft = backend_config.get("draft")
    ddp_config = megatron_cfg.get("distributed_data_parallel_config")

    # draft, context_parallel_size
    if (
        draft is not None
        and draft.enabled
        and megatron_cfg["context_parallel_size"] > 1
    ):
        raise_unsupported_feature(
            feature="draft training + context parallel",
            condition=f"using Megatron for {path}",
            suggestion=f"set {path}.megatron_cfg.context_parallel_size=1 or disable {path}.draft.",
        )

    if megatron_cfg.get("use_fused_linear_logprobs"):
        # overlap_param_gather
        if ddp_config and ddp_config.get("overlap_param_gather"):
            raise_unsupported_feature(
                feature="fused linear logprobs + overlap_param_gather",
                suggestion=f"set {path}.megatron_cfg.distributed_data_parallel_config.overlap_param_gather=false.",
            )

        # sequence_packing
        if packing and packing["enabled"]:
            raise_unsupported_feature(
                feature="fused linear logprobs + sequence packing",
                suggestion=f"set {path}.megatron_cfg.use_fused_linear_logprobs=false or {path}.sequence_packing.enabled=false.",
            )

        # top_k, top_p
        if generation is not None and (
            (generation["top_k"] is not None and generation["top_k"] > 0)
            or (generation["top_p"] is not None and generation["top_p"] != 1.0)
        ):
            raise_unsupported_feature(
                feature="fused linear logprobs + top-k/top-p filtering",
                suggestion=f"set {path}.megatron_cfg.use_fused_linear_logprobs=false or disable filtering ({path}.generation.top_k=null, {path}.generation.top_p=1.0).",
            )


def check_policy(config: BaseModel) -> None:
    """Reject unsupported configurations for each training backend."""
    # resolve config
    backend_configs = train_backend_configs(config)

    for path, backend_config in backend_configs:
        # resolve config
        megatron_cfg = backend_config.get("megatron_cfg")
        automodel_cfg = backend_config.get("automodel_cfg")
        dynamic_batching = backend_config.get("dynamic_batching")

        # dispatch checks
        if megatron_cfg and megatron_cfg["enabled"]:
            pp_size = megatron_cfg["pipeline_model_parallel_size"]
            pp_key = "megatron_cfg.pipeline_model_parallel_size"
            _check_megatron(backend_config, path=path)
        elif automodel_cfg and automodel_cfg["enabled"]:
            pp_size = automodel_cfg.get("pipeline_parallel_size", 1)
            pp_key = "automodel_cfg.pipeline_parallel_size"
            _check_automodel(backend_config, path=path)
        else:
            continue

        # dynamic_batching, pipeline_model_parallel_size
        if dynamic_batching and dynamic_batching["enabled"] and pp_size > 1:
            raise_unsupported_feature(
                feature="dynamic batching + pipeline parallel",
                condition=f"training {path}",
                suggestion=f"disable {path}.dynamic_batching or set {path}.{pp_key}=1.",
            )
