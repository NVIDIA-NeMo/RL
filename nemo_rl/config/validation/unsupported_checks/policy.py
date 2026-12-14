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
from nemo_rl.config.validation.utils import get_policy_configs

if TYPE_CHECKING:
    from nemo_rl.models.policy import PolicyConfig


def _check_automodel(
    policy: PolicyConfig, *, path: str, entrypoint: EntryPoint
) -> None:
    """Reject unsupported Automodel training configurations."""
    # resolve config
    automodel = policy["automodel_cfg"]
    pp_enabled = automodel.get("pipeline_parallel_size", 1) > 1
    cp_enabled = automodel["context_parallel_size"] > 1
    sp_enabled = automodel.get("sequence_parallel", False)
    packing = policy.get("sequence_packing")
    packing_enabled = bool(packing and packing["enabled"])
    generation = policy.get("generation")
    draft = policy.get("draft")
    lora = automodel.get("lora_cfg")
    router_replay = policy.get("router_replay")
    reward_model = policy.get("reward_model_cfg")
    hf_config_overrides = policy.get("hf_config_overrides")
    rope_scaling = (
        hf_config_overrides.get("rope_scaling") if hf_config_overrides else None
    )

    # single controller ppo critic backend
    if entrypoint == EntryPoint.SINGLE_CONTROLLER and path == "value":
        raise_unsupported_feature(
            feature="an Automodel critic",
            condition="using SingleController PPO",
            suggestion="set value.megatron_cfg.enabled=true.",
        )

    # sft v2 policy backend
    if entrypoint == EntryPoint.SFT_V2 and path == "policy":
        raise_unsupported_feature(
            feature="non-Megatron training",
            condition="using SFT v2",
            suggestion="use the Megatron policy backend.",
        )

    # yarn
    if rope_scaling and rope_scaling.get("rope_type") == "yarn":
        raise_unsupported_feature(
            feature="YaRN RoPE scaling",
            condition=f"using Automodel for {path}",
            suggestion="use the Megatron backend.",
        )

    # context parallelism
    if entrypoint == EntryPoint.RM and path == "policy" and cp_enabled:
        raise_unsupported_feature(
            feature="context parallelism",
            condition="using Automodel RM",
            suggestion="set policy.automodel_cfg.context_parallel_size=1.",
            tracking_url="https://github.com/NVIDIA-NeMo/RL/issues/2482",
        )

    # sequence parallel + sequence packing
    if (
        entrypoint == EntryPoint.DISTILLATION
        and path in ("policy", "teacher")
        and sp_enabled
        and packing_enabled
    ):
        who = "student" if path == "policy" else "teacher"
        raise_unsupported_feature(
            feature="sequence parallel + sequence packing",
            condition=f"distilling with an Automodel {who}",
            suggestion=f"set {path}.automodel_cfg.sequence_parallel=false.",
            tracking_url="https://github.com/NVIDIA-NeMo/RL/issues/1178",
        )

    # context parallel + sequence packing
    if cp_enabled and packing_enabled:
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
            "sequence_packing.enabled": packing_enabled,
            "automodel_cfg.sequence_parallel": sp_enabled,
            "automodel_cfg.cpu_offload": automodel["cpu_offload"],
            "automodel_cfg.clear_cache_every_n_steps": automodel.get(
                "clear_cache_every_n_steps"
            ),
            "automodel_cfg.lora_cfg.enabled": lora and lora["enabled"],
            "draft.enabled": draft is not None and draft.enabled,
            "router_replay.enabled": router_replay and router_replay["enabled"],
            "reward_model_cfg.enabled": reward_model and reward_model["enabled"],
            "quant_cfg": policy.get("quant_cfg") is not None,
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


def _check_megatron(policy: PolicyConfig, *, path: str) -> None:
    """Reject unsupported Megatron training configurations."""
    # resolve config
    megatron = policy["megatron_cfg"]
    packing = policy.get("sequence_packing")
    generation = policy.get("generation")
    draft = policy.get("draft")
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
    policies = get_policy_configs(config)

    for path, policy in policies:
        # resolve config
        megatron = policy.get("megatron_cfg")
        automodel = policy.get("automodel_cfg")
        dynamic_batching = policy.get("dynamic_batching")
        packing = policy.get("sequence_packing")
        megatron_enabled = bool(megatron and megatron["enabled"])
        automodel_enabled = bool(automodel and automodel["enabled"])

        # dispatch checks
        if megatron_enabled:
            pp_enabled = megatron["pipeline_model_parallel_size"] > 1
            _check_megatron(policy, path=path)
        elif automodel_enabled:
            pp_enabled = automodel.get("pipeline_parallel_size", 1) > 1
            _check_automodel(policy, path=path, entrypoint=entrypoint)
        else:
            continue

        # quant_cfg
        if (
            entrypoint == EntryPoint.SFT_V2
            and path == "policy"
            and policy.get("quant_cfg") is not None
        ):
            raise_unsupported_feature(
                feature="policy.quant_cfg",
                condition="using SFT v2",
                suggestion="set policy.quant_cfg=null.",
            )

        # dynamic batching
        if dynamic_batching and dynamic_batching["enabled"]:
            # dpo and mpo
            if path == "policy" and entrypoint in (EntryPoint.DPO, EntryPoint.MPO):
                raise_unsupported_feature(
                    feature="dynamic batching",
                    condition=f"using {entrypoint.value.upper()}",
                    suggestion="set policy.dynamic_batching.enabled=false.",
                    tracking_url="https://github.com/NVIDIA-NeMo/RL/issues/719"
                    if entrypoint == EntryPoint.DPO
                    else None,
                )

            # pipeline parallelism
            if pp_enabled:
                pp_key = (
                    "megatron_cfg.pipeline_model_parallel_size"
                    if megatron_enabled
                    else "automodel_cfg.pipeline_parallel_size"
                )
                raise_unsupported_feature(
                    feature="dynamic batching + pipeline parallel",
                    condition=f"training {path}",
                    suggestion=f"disable {path}.dynamic_batching or set {path}.{pp_key}=1.",
                )

        # sequence packing
        if path == "policy" and packing and packing["enabled"]:
            # dpo
            if entrypoint == EntryPoint.DPO:
                raise_unsupported_feature(
                    feature="sequence packing",
                    condition="using DPO",
                    suggestion="set policy.sequence_packing.enabled=false.",
                    tracking_url="https://github.com/NVIDIA-NeMo/RL/issues/719",
                )

            # mpo without megatron
            if entrypoint == EntryPoint.MPO and not megatron_enabled:
                raise_unsupported_feature(
                    feature="sequence packing without Megatron",
                    condition="using MPO",
                    suggestion="use the Megatron backend or disable sequence packing.",
                )
