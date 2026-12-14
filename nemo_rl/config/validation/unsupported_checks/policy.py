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

from nemo_rl.config.validation.interfaces import EntryPoint
from nemo_rl.config.validation.unsupported_checks.utils import (
    raise_unsupported_feature,
)
from nemo_rl.config.validation.utils import get_train_backend_configs

if TYPE_CHECKING:
    from nemo_rl.models.policy import PolicyConfig


def _check_automodel(
    backend: PolicyConfig, *, path: str, entrypoint: EntryPoint, pp_enabled: bool
) -> None:
    """Reject unsupported Automodel training configurations."""
    # resolve config
    automodel = backend["automodel_cfg"]
    packing = backend.get("sequence_packing")
    generation = backend.get("generation")
    draft = backend.get("draft")
    lora = automodel.get("lora_cfg")
    router_replay = backend.get("router_replay")
    reward_model = backend.get("reward_model_cfg")
    hf_config_overrides = backend.get("hf_config_overrides")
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
    if automodel["context_parallel_size"] > 1 and packing and packing["enabled"]:
        raise_unsupported_feature(
            feature="context parallel + sequence packing",
            condition=f"using Automodel for {path}",
            suggestion=f"set {path}.automodel_cfg.context_parallel_size=1 or disable sequence packing.",
            tracking_url="https://github.com/NVIDIA/NeMo-RL/blob/main/docs/model-quirks.md#context-parallel-with-automodel",
        )

    # pipeline_parallel_size
    if pp_enabled:
        # DPO and MPO double the microbatch size for chosen/rejected pairs.
        # Teachers need get_topk_logits or get_full_logits_ipc, which lack PP support.
        if (
            path == "value"
            or (path == "policy" and entrypoint in (EntryPoint.DPO, EntryPoint.MPO))
            or (path == "teacher" and entrypoint == EntryPoint.DISTILLATION)
            or (
                path.startswith("teachers.")
                and entrypoint == EntryPoint.XTOKEN_OFF_POLICY_DISTILLATION
            )
        ):
            raise_unsupported_feature(
                feature=f"Automodel pipeline parallelism for {path}",
                condition=f"using {entrypoint.value}" if path != "value" else None,
                suggestion=f"set {path}.automodel_cfg.pipeline_parallel_size=1.",
            )

        # unsupported features with pipeline parallelism
        unsupported = {
            "sequence_packing.enabled": packing and packing["enabled"],
            "automodel_cfg.sequence_parallel": automodel["sequence_parallel"],
            "automodel_cfg.cpu_offload": automodel["cpu_offload"],
            "automodel_cfg.clear_cache_every_n_steps": automodel.get(
                "clear_cache_every_n_steps"
            ),
            "automodel_cfg.lora_cfg.enabled": lora and lora["enabled"],
            "draft.enabled": draft is not None and draft.enabled,
            "router_replay.enabled": router_replay and router_replay["enabled"],
            "reward_model_cfg.enabled": reward_model and reward_model["enabled"],
            "quant_cfg": backend.get("quant_cfg") is not None,
            "generation.colocated.enabled=false": generation is not None
            and not generation["colocated"]["enabled"],
            "generation.refit_transport": generation is not None
            and generation.get("refit_transport") is not None,
        }
        enabled = [f"{path}.{key}" for key, active in unsupported.items() if active]
        if enabled:
            raise_unsupported_feature(
                feature=", ".join(enabled),
                condition="using Automodel pipeline parallelism",
                suggestion=f"set {path}.automodel_cfg.pipeline_parallel_size=1 or disable these options.",
            )


def _check_megatron(backend: PolicyConfig, *, path: str) -> None:
    """Reject unsupported Megatron training configurations."""
    # resolve config
    megatron = backend["megatron_cfg"]
    packing = backend.get("sequence_packing")
    generation = backend.get("generation")
    draft = backend.get("draft")
    ddp = megatron.get("distributed_data_parallel_config")

    # draft, context_parallel_size
    if draft is not None and draft.enabled and megatron["context_parallel_size"] > 1:
        raise_unsupported_feature(
            feature="draft training + context parallel",
            condition=f"using Megatron for {path}",
            suggestion=f"set {path}.megatron_cfg.context_parallel_size=1 or disable {path}.draft.",
        )

    # use_fused_linear_logprobs
    if megatron.get("use_fused_linear_logprobs"):
        # overlap_param_gather
        if ddp and ddp.get("overlap_param_gather"):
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


def check_policy(config: BaseModel, *, entrypoint: EntryPoint) -> None:
    """Reject unsupported configurations for each training backend."""
    # resolve config
    backends = get_train_backend_configs(config)

    for path, backend in backends:
        # resolve config
        megatron = backend.get("megatron_cfg")
        automodel = backend.get("automodel_cfg")
        dynamic_batching = backend.get("dynamic_batching")

        # dispatch checks
        if megatron and megatron["enabled"]:
            pp_enabled = megatron["pipeline_model_parallel_size"] > 1
            pp_key = "megatron_cfg.pipeline_model_parallel_size"
            _check_megatron(backend, path=path)
        elif automodel and automodel["enabled"]:
            pp_enabled = automodel.get("pipeline_parallel_size", 1) > 1
            pp_key = "automodel_cfg.pipeline_parallel_size"
            _check_automodel(
                backend, path=path, entrypoint=entrypoint, pp_enabled=pp_enabled
            )
        else:
            continue

        # dynamic_batching, pipeline_model_parallel_size
        if dynamic_batching and dynamic_batching["enabled"] and pp_enabled:
            raise_unsupported_feature(
                feature="dynamic batching + pipeline parallel",
                condition=f"training {path}",
                suggestion=f"disable {path}.dynamic_batching or set {path}.{pp_key}=1.",
            )
