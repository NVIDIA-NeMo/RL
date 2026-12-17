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
"""CPU Ray actors for metadata-only token-capture finalization."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal, Optional

import ray

from nemo_rl.data.captured_media import MediaColumnSpec
from nemo_rl.data_plane import DataPlaneConfig, build_data_plane_client
from nemo_rl.data_plane.adapters.tq_mooncake_checkpoint import run_checkpoint_command
from nemo_rl.data_plane.observability import is_metrics_client
from nemo_rl.data_plane.schema import forest_row_ids
from nemo_rl.distributed.actor_environments import (
    NEMO_GYM_ACTOR_FQN,
    ROLLOUT_REASSEMBLER_ACTOR_FQN,
)
from nemo_rl.experience.reward_penalties import RewardChecks, RewardLogContext
from nemo_rl.experience.rollout_reassembler import (
    FinalizationCleanup,
    FinalizedGroup,
    RolloutReassembler,
    RolloutSelection,
)
from nemo_rl.experience.rollout_recovery import (
    _owned_staging_key,
    _receipt_staging_keys,
)
from nemo_rl.utils.length_penalty import LengthPenaltyConfig
from nemo_rl.utils.rpc_guard import assert_metadata_only
from nemo_rl.utils.venvs import make_actor_runtime_env

if TYPE_CHECKING:
    from nemo_rl.algorithms.grpo import RewardPenaltyConfig
    from nemo_rl.experience.rollouts import EffortLevelsConfig
    from nemo_rl.models.policy import TokenizerConfig


def _manifest_staging_keys(
    receipts: tuple[Optional[dict[str, Any]], ...],
) -> tuple[str, ...]:
    """Return the receipts' manifest staging keys in order, once each."""
    keys = [
        record["staging_key"]
        for receipt in receipts
        if receipt is not None and isinstance(receipt.get("manifest"), list)
        for record in receipt["manifest"]
        if isinstance(record, dict) and isinstance(record.get("staging_key"), str)
    ]
    return tuple(dict.fromkeys(keys))


@dataclass(frozen=True)
class ReassemblyRequest:
    """Metadata-only input for one prompt group's finalization."""

    group_id: str
    rollout_ids: tuple[str, ...]
    canonical_sample_ids: tuple[str, ...]
    receipts: tuple[Optional[dict[str, Any]], ...]
    rewards: tuple[float, ...]
    fallback_weight_version: int
    # Stable dataset prompt index; pack_payload stamps it on every row's tag.
    prompt_idx: int
    # Per-rollout advantage-stage flag the receipt path already knows at
    # dispatch time. The finalizer publishes it with the rebuilt rows so the
    # train pump reads the same ``mask_sample`` field as the native path
    # (SingleController reads it unconditionally).
    mask_sample: tuple[bool, ...]
    # Dataset-level loss weight shared by every completion in this prompt group.
    loss_multiplier: float = 1.0
    # Per-rollout infrastructure-failure flag under
    # grpo.masked_reward_policy=exclude_infra (rollouts.infra_failure_flags):
    # these rows get a sample_mask of 0. None under the other policies.
    infra_failure: tuple[bool, ...] | None = None
    logical_selections: Optional[tuple[RolloutSelection, ...]] = None
    reward_checks: tuple[RewardChecks | None, ...] | None = None
    reward_log_contexts: tuple[RewardLogContext | None, ...] | None = None
    # Each rollout's ``Completion.reward_components``, published as
    # ``reward/<name>`` columns beside ``total_reward``.
    reward_components: tuple[Optional[dict[str, float]], ...] | None = None
    # Real agent identity for flat rows, retained for existing checkpoint readers.
    resolved_agent_name: Optional[str] = None
    # Taskset or flat-agent attribution, persisted with sealed receipts.
    attribution_key: Optional[str] = None

    # A missing category tag counts toward the "unknown" group in staleness metrics.
    rollout_category: str | None = None

    @property
    def capture_receipts(self) -> tuple[Optional[dict[str, Any]], ...]:
        """Return cleanup receipts only after validating Forest capture ownership."""
        if self.logical_selections is None:
            return self.receipts
        from nemo_gym.token_id_capture.staging.records import RolloutReceipt

        if len(self.logical_selections) != len(self.rollout_ids) or len(
            self.receipts
        ) != len(self.rollout_ids):
            raise ValueError("Selection must cover every dispatched owner")
        if self.canonical_sample_ids != tuple(
            f"{self.group_id}_g{i}" for i in range(len(self.rollout_ids))
        ):
            raise ValueError("Canonical owners must match dispatch slots")
        if any(
            len(set(selection.response_ids)) != len(selection.response_ids)
            or len(selection.action_flags) != len(selection.response_ids)
            for selection in self.logical_selections
        ):
            raise ValueError("Selection must be unique and parallel to action flags")
        for owner, receipt, selection in zip(
            self.rollout_ids, self.receipts, self.logical_selections, strict=True
        ):
            parsed = RolloutReceipt.model_validate(receipt)
            _receipt_staging_keys(receipt)
            if not selection.response_ids and not parsed.capture_poisoned:
                raise ValueError("Trainable capture requires a nonempty selection")
            if parsed.capture_key != owner or any(
                record.staging_key
                != _owned_staging_key(
                    owner, record.model_call_id, record.source_capture_key
                )
                for record in parsed.manifest
            ):
                raise ValueError("Foreign capture scope in finalizer request")
        return self.receipts

    @property
    def cleanup_sample_ids(self) -> tuple[str, ...]:
        """Return the segment publication plan."""
        if self.logical_selections is None:
            return self.canonical_sample_ids
        _ = self.capture_receipts  # Validate scope before exposing cleanup IDs.
        plans = RolloutReassembler._plan_selected_calls(
            list(self.rollout_ids), list(self.receipts), list(self.logical_selections)
        )
        return forest_row_ids(
            self.canonical_sample_ids, [len(segments) for segments in plans]
        )

    @property
    def cleanup(self) -> FinalizationCleanup:
        """Return the canonical rows and manifest staging keys this request owns.

        A Forest request needs Gym for this, so the finalizer actor computes it
        and the controller reads ``FinalizedGroup.cleanup``.
        """
        return FinalizationCleanup(
            sample_ids=self.cleanup_sample_ids,
            staging_keys=_manifest_staging_keys(self.capture_receipts),
        )

    @property
    def unpublished_cleanup(self) -> FinalizationCleanup:
        """Return what to clear when no finalizer actor received this request.

        Only the finalizer publishes a Forest request's rows, so there are none
        to clear and no Gym plan is needed. The ledger proved the staging
        custody when it sealed each receipt.
        """
        if self.logical_selections is None:
            return self.cleanup
        return FinalizationCleanup(
            sample_ids=(), staging_keys=_manifest_staging_keys(self.receipts)
        )


@dataclass(frozen=True)
class RolloutReassemblerActorConfig:
    """Internal constructor values shared by every finalizer actor."""

    partition_id: str
    staging_partition: str
    pad_token_id: int
    router_replay_enabled: bool
    defer_routed_experts_to_policy: bool
    max_seq_len: int
    # Whether the staging partition carries media columns (VLM capture).
    capture_media: bool
    # The pixel dtype and patch size the serving workers pinned the media
    # column to; required with ``capture_media`` (the reassembler mints empty
    # media rows in this geometry for groups without media), ``None`` otherwise.
    media_columns: Optional[MediaColumnSpec]
    top_logprobs: int
    # ``token_capture.forest.penalty_scope``; None without Forest.
    forest_penalty_scope: Literal["scored_segment", "all_segments"] | None
    # grpo.agent_overrides is set: stamp rows with their agent name.
    stamp_agent_names: bool = False
    # ``token_capture.forest.owner_failure_scope`` and ``mask_uncontinued_roots``.
    owner_failure_scope: Literal["owner", "row"] = "owner"
    mask_uncontinued_roots: bool = False
    reward_penalty_config: RewardPenaltyConfig | None = None
    length_penalty_config: LengthPenaltyConfig | None = None
    effort_config: EffortLevelsConfig | None = None
    # Policy tokenizer and resolved think tags, set only when
    # penalize_malformed_think_tag needs to decode generations.
    tokenizer_config: TokenizerConfig | None = None
    thinking_tags: tuple[str, ...] | None = None


@ray.remote(
    num_cpus=1,
    num_gpus=0,
    max_restarts=0,
    max_task_retries=0,
)
class RolloutReassemblerActor:  # pragma: no cover
    """Own a connect-only TQ client and lightweight finalizer in one process."""

    def __init__(
        self,
        dp_config: DataPlaneConfig,
        config: RolloutReassemblerActorConfig,
    ) -> None:
        self._dp_client = build_data_plane_client(dp_config, bootstrap=False)
        tokenizer = None
        if config.tokenizer_config is not None:
            # Deferred: loading a tokenizer pulls in transformers, which only
            # the malformed-think-tag penalty needs here.
            from nemo_rl.algorithms.utils import get_tokenizer

            # The reassembler's Gym environment does not include Megatron-Core.
            tokenizer = get_tokenizer(
                {**config.tokenizer_config, "use_gigatoken": False}
            )
        self._finalizer = RolloutReassembler(
            self._dp_client,
            partition_id=config.partition_id,
            staging_partition=config.staging_partition,
            pad_token_id=config.pad_token_id,
            router_replay_enabled=config.router_replay_enabled,
            defer_routed_experts_to_policy=config.defer_routed_experts_to_policy,
            max_seq_len=config.max_seq_len,
            capture_media=config.capture_media,
            media_columns=config.media_columns,
            reward_penalty_config=config.reward_penalty_config,
            length_penalty_config=config.length_penalty_config,
            effort_config=config.effort_config,
            tokenizer=tokenizer,
            thinking_tags=config.thinking_tags,
            top_logprobs=config.top_logprobs,
            forest_penalty_scope=config.forest_penalty_scope,
            stamp_agent_names=config.stamp_agent_names,
            owner_failure_scope=config.owner_failure_scope,
            mask_uncontinued_roots=config.mask_uncontinued_roots,
        )

    def mooncake_checkpoint(self, body: dict[str, Any]) -> dict[str, Any] | None:
        """Run an owner-local checkpoint command; return metadata, never payloads."""
        return run_checkpoint_command(body)

    def get_data_plane_snapshot(self) -> dict[str, Any] | None:
        if not is_metrics_client(self._dp_client):
            return None
        return self._dp_client.snapshot(reset_step_window=True)

    def check_dependencies(self) -> None:
        """Import the finalization API before the controller starts rollouts."""
        # Deferred: only the actor's environment needs the optional Gym extra.
        from nemo_gym.token_id_capture.staging.rebuild import (  # noqa: F401
            RebuildError,
            ReceiptVerificationError,
            verify_and_linearize,
        )
        from nemo_gym.token_id_capture.staging.records import (
            RolloutReceipt,  # noqa: F401
        )

    def finalize(self, request: ReassemblyRequest) -> FinalizedGroup:
        """Finalize one request without allowing tensor payloads across Ray RPC."""
        assert_metadata_only(request)
        if not (
            len(request.rollout_ids)
            == len(request.canonical_sample_ids)
            == len(request.receipts)
            == len(request.rewards)
            == len(request.mask_sample)
        ):
            raise ValueError(
                "finalizer request rollout_ids, canonical_sample_ids, receipts, "
                "rewards, and mask_sample must be parallel"
            )
        # Plan cleanup before anything is published. The controller cannot:
        # a Forest plan needs Gym.
        cleanup = request.cleanup
        result = self._finalizer.finalize_group(
            request.group_id,
            list(request.rollout_ids),
            list(request.receipts),
            list(request.rewards),
            mask_sample=list(request.mask_sample),
            fallback_weight_version=request.fallback_weight_version,
            prompt_idx=request.prompt_idx,
            rollout_category=request.rollout_category,
            loss_multiplier=request.loss_multiplier,
            infra_failure=list(request.infra_failure)
            if request.infra_failure is not None
            else None,
            canonical_sample_ids=list(request.canonical_sample_ids),
            logical_selections=(
                list(request.logical_selections)
                if request.logical_selections is not None
                else None
            ),
            reward_checks=list(request.reward_checks)
            if request.reward_checks is not None
            else None,
            reward_log_contexts=list(request.reward_log_contexts)
            if request.reward_log_contexts is not None
            else None,
            reward_components=list(request.reward_components)
            if request.reward_components is not None
            else None,
        )
        result.cleanup = cleanup
        assert_metadata_only(result)
        return result


def create_rollout_reassembler_actors(
    dp_config: DataPlaneConfig,
    config: RolloutReassemblerActorConfig,
    *,
    num_workers: int,
) -> list[Any]:
    """Construct and validate the pool after TQ partitions are registered."""
    if num_workers <= 0:
        raise ValueError(f"num_reassembler_workers must be positive, got {num_workers}")
    # Deferred: the registry loads driver-only virtual-cluster dependencies.
    from nemo_rl.distributed.ray_actor_environment_registry import get_actor_python_env

    same_env = get_actor_python_env(
        ROLLOUT_REASSEMBLER_ACTOR_FQN
    ) == get_actor_python_env(NEMO_GYM_ACTOR_FQN)
    runtime_env = make_actor_runtime_env(
        NEMO_GYM_ACTOR_FQN if same_env else ROLLOUT_REASSEMBLER_ACTOR_FQN
    )
    actors = [
        RolloutReassemblerActor.options(runtime_env=runtime_env).remote(
            dp_config, config
        )
        for _ in range(num_workers)
    ]
    try:
        ray.get([actor.check_dependencies.remote() for actor in actors])
    except ray.exceptions.RayError:
        # Cleanup errors must not hide the startup failure or skip other actors.
        for actor in actors:
            try:
                ray.kill(actor)
            except Exception as error:
                print(f"finalizer actor termination failed: {error}", flush=True)
        raise
    return actors
