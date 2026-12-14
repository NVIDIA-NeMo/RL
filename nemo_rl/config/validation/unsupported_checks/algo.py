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
"""Check feature support for each algorithm."""

from __future__ import annotations

from typing import TYPE_CHECKING, cast

from pydantic import BaseModel

from nemo_rl.config.validation.unsupported_checks.utils import (
    raise_unsupported_feature,
)
from nemo_rl.config.validation.utils import get_generation_config

if TYPE_CHECKING:
    from nemo_rl.algorithms.distillation import MasterConfig as DistillationMasterConfig
    from nemo_rl.algorithms.dpo import MasterConfig as DPOMasterConfig
    from nemo_rl.algorithms.grpo import MasterConfig as GRPOMasterConfig
    from nemo_rl.algorithms.mpo import MasterConfig as MPOMasterConfig
    from nemo_rl.algorithms.ppo import MasterConfig as PPOMasterConfig
    from nemo_rl.algorithms.rm import MasterConfig as RMMasterConfig
    from nemo_rl.algorithms.sft import MasterConfig as SFTMasterConfig
    from nemo_rl.algorithms.sft_v2 import MasterConfig as SFTV2MasterConfig
    from nemo_rl.algorithms.single_controller_utils.config import (
        MasterConfig as SingleControllerMasterConfig,
    )
    from nemo_rl.models.generation.interfaces import GenerationConfig


def check_distillation(config: DistillationMasterConfig) -> None:
    """Reject unsupported configurations for distillation."""
    pass


def check_dpo(config: DPOMasterConfig) -> None:
    """Reject unsupported configurations for dpo."""
    pass


def check_eval(config: BaseModel) -> None:
    """Reject unsupported configurations for eval."""
    pass


def check_grpo(config: GRPOMasterConfig) -> None:
    """Reject unsupported configurations for grpo."""
    # resolve config
    grpo = config.grpo
    loss_fn = config.loss_fn
    generation = cast("GenerationConfig", get_generation_config(config))
    backend = generation["backend"]

    # deduplicate_multimodal_data
    if grpo.deduplicate_multimodal_data and backend != "vllm":
        raise_unsupported_feature(
            feature="grpo.deduplicate_multimodal_data",
            condition=f"using {backend} generation",
            suggestion="set policy.generation.backend=vllm.",
        )

    # agent_overrides
    if grpo.agent_overrides:
        raise_unsupported_feature(
            feature="grpo.agent_overrides",
            condition="using legacy GRPO",
            suggestion="use SingleController or configure overlong filtering and reward normalization for the entire run.",
        )

    # score_centering
    if loss_fn.score_centering:
        raise_unsupported_feature(
            feature="score centering",
            condition="using legacy GRPO",
            suggestion="use SingleController with NeMo-Gym, vLLM and policy.generation.top_logprobs > 0.",
        )

    # async grpo
    if grpo.async_grpo.enabled:
        # sampling, rewards and dataloaders
        unsupported = [
            name
            for name, enabled in (
                ("grpo.use_dynamic_sampling", grpo.use_dynamic_sampling),
                ("grpo.reward_scaling", grpo.reward_scaling.enabled),
                ("grpo.reward_shaping", grpo.reward_shaping.enabled),
                (
                    "data.use_multiple_dataloader",
                    config.data["use_multiple_dataloader"],
                ),
            )
            if enabled
        ]
        if unsupported:
            raise_unsupported_feature(
                feature=", ".join(unsupported),
                condition="using async GRPO",
                suggestion="disable these options.",
            )


def check_mpo(config: MPOMasterConfig) -> None:
    """Reject unsupported configurations for mpo."""
    pass


def check_ppo(config: PPOMasterConfig) -> None:
    """Reject unsupported configurations for ppo."""
    # resolve config
    loss_fn = config.loss_fn

    # seq_logprob_error_in_loss
    if loss_fn.seq_logprob_error_in_loss:
        raise_unsupported_feature(
            feature="loss_fn.seq_logprob_error_in_loss",
            condition="using legacy PPO",
            suggestion="disable it or use SingleController with ppo.ppo_epochs=1.",
        )

    # score_centering
    if loss_fn.score_centering:
        raise_unsupported_feature(
            feature="score centering",
            condition="using legacy PPO",
            suggestion="use SingleController with NeMo-Gym, vLLM and policy.generation.top_logprobs > 0.",
        )


def check_rm(config: RMMasterConfig) -> None:
    """Reject unsupported configurations for rm."""
    pass


def check_sft(config: SFTMasterConfig) -> None:
    """Reject unsupported configurations for sft."""
    # resolve config
    sft = config.sft
    policy = config.policy
    draft = policy.get("draft")
    draft_enabled = draft is not None and draft.enabled
    dynamic_batching_enabled = policy["dynamic_batching"]["enabled"]
    router_replay = policy.get("router_replay")
    router_replay_enabled = bool(router_replay and router_replay["enabled"])
    packing = policy.get("sequence_packing")
    fuse_loss = bool(packing and packing.get("fuse_loss"))
    megatron = policy.get("megatron_cfg")
    use_fused_linear_logprobs = bool(
        megatron and megatron["enabled"] and megatron.get("use_fused_linear_logprobs")
    )
    # data
    data = config.data
    data_default = data.get("default")
    default_dataset_name = data_default.get("dataset_name") if data_default else None
    direct_packing = any(
        dict(dataset).get("dataset_name", default_dataset_name) == "megatron_sft_packed"
        for split in (data["train"], data.get("validation"))
        if split is not None
        for dataset in (split if isinstance(split, list) else [split])
    )

    # defer_async_checkpoint_finalize
    if sft.defer_async_checkpoint_finalize:
        raise_unsupported_feature(
            feature="sft.defer_async_checkpoint_finalize",
            condition="using SFT v1",
            suggestion="disable it or use SFT v2.",
        )

    # direct megatron-lm prepacked sft
    if direct_packing:
        unsupported = [
            name
            for name, enabled in (
                ("policy.draft.enabled", draft_enabled),
                ("policy.dynamic_batching.enabled", dynamic_batching_enabled),
                ("policy.router_replay.enabled", router_replay_enabled),
                # Offline packing has already materialized assistant-token loss masks.
                ("sft.only_unmask_final", sft.only_unmask_final),
                ("policy.sequence_packing.fuse_loss", fuse_loss),
                (
                    "policy.megatron_cfg.use_fused_linear_logprobs",
                    use_fused_linear_logprobs,
                ),
            )
            if enabled
        ]
        if unsupported:
            raise_unsupported_feature(
                feature=", ".join(unsupported),
                condition="using direct Megatron-LM prepacked SFT",
                suggestion="disable these options or use online SFT data processing.",
            )


def check_sft_v2(config: SFTV2MasterConfig) -> None:
    """Reject unsupported configurations for sft_v2."""
    # resolve config
    sft = config.sft

    # validation
    if sft.val_period != 0 or sft.val_at_start or sft.val_at_end:
        raise_unsupported_feature(
            feature="validation",
            condition="using SFT v2",
            suggestion="set sft.val_period=0, sft.val_at_start=false and sft.val_at_end=false.",
        )


def check_single_controller(config: SingleControllerMasterConfig) -> None:
    """Reject unsupported configurations for SingleController."""
    ppo = config.ppo
    if ppo is None:
        return

    # resolve config
    length_penalty = getattr(ppo, "length_penalty", None)

    # length_penalty
    if length_penalty is not None:
        raise_unsupported_feature(
            feature="ppo.length_penalty",
            condition="using SingleController",
            suggestion="remove ppo.length_penalty.",
        )


def check_xtoken_off_policy_distillation(config: BaseModel) -> None:
    """Reject unsupported configurations for xtoken_off_policy_distillation."""
    pass
