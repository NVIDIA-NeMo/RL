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

import asyncio
import copy
import gc
import hashlib
import json
import math
import statistics
import threading as _threading
import time
import uuid
from collections import Counter, deque
from collections.abc import AsyncIterator, Collection, Mapping
from contextlib import asynccontextmanager
from dataclasses import dataclass
from enum import Enum, auto
from numbers import Integral, Real
from typing import (
    Any,
    Iterable,
    Literal,
    NotRequired,
    Optional,
    TypedDict,
    cast,
    get_args,
)

import ray
import torch
from tensordict import TensorDict

from nemo_rl.algorithms.async_utils.interfaces import ReplayBufferProtocol
from nemo_rl.algorithms.forest_utils.logical_advantage import (
    validate_logical_owner_metadata,
)
from nemo_rl.data_plane import KVBatchMeta
from nemo_rl.data_plane.async_utils import call_data_plane
from nemo_rl.data_plane.schema import (
    ROLLOUT_METRICS,
    ROUTE_PLAN_TAG,
    ROUTED_EXPERTS_FIELD,
    has_logical_owners,
)
from nemo_rl.experience.interfaces import (
    NEMO_GYM_TASK_INDEX_KEY,
    NEXT_NEMO_GYM_TASK_INDEX_KEY,
    RETAINED_TASK_INDICES_KEY,
    PromptGroupRecord,
)
from nemo_rl.experience.payload import pack_payload, record_to_train_batch
from nemo_rl.utils.path_utils import load_checkpoint_object, save_checkpoint_object
from nemo_rl.utils.r3_trace import trace_rollout_payload

DATA_PLANE_CHECKPOINT_DIR = "data_plane"
REPLAY_BUFFER_METADATA_FILENAME = "replay_buffer_metadata.pt"
LEGACY_REPLAY_BUFFER_FILENAME = "replay_buffer.pt"
REPLACEMENT_RESERVE_FILENAME = "replacement_reserve.pt"
REPLAY_BUFFER_METADATA_SCHEMA_VERSION = 1
REPLAY_BUFFER_METADATA_STORAGE: Literal["tq_checkpoint"] = "tq_checkpoint"

CheckpointMutationKind = Literal[
    "advantage_writeback",
    "group_commits",
    "group_removals",
    # A Gym /run submission, on the barrier that pauses dispatch for a Gym checkpoint.
    "gym_dispatch",
    "other",
    "prompt_reservations",
    "recovery_restore",
    "recovery_retries",
    "sample_clears",
    "sibling_seals",
]
CHECKPOINT_MUTATION_KINDS = cast(
    tuple[CheckpointMutationKind, ...],
    get_args(CheckpointMutationKind),
)


@dataclass(frozen=True)
class DataPlaneCheckpointBarrierTelemetry:
    """Bounded interval telemetry for checkpoint-induced mutation waits."""

    blocked_by_kind: dict[CheckpointMutationKind, int]
    wait_durations_s: tuple[float, ...]
    active_mutations: int
    waiting_mutations: int
    max_waiting_mutations: int
    checkpoint_active: bool


# These TypedDicts describe the versioned, plain-mapping checkpoint wire
# format. They are intentionally not dataclass instances: persisting a
# dataclass would couple recovery to its Python import path and class layout.
# Runtime objects such as KVBatchMeta remain explicitly represented as fields
# inside this schema.


class TQReplayGroupMetadata(TypedDict):
    """Controller-local index for one training-ready group stored in TQ."""

    meta: KVBatchMeta
    start_weight: int
    end_weight: int
    target_step: Optional[int]
    group_id: str


class TQReplayMetadataState(TypedDict):
    """Versioned metadata-only replay index paired with a TQ snapshot."""

    schema_version: int
    storage: Literal["tq_checkpoint"]
    partition_id: str
    saved_capacity: int
    manifest_digest: str
    groups: list[TQReplayGroupMetadata]


class DataPlaneCheckpointMetadata(TypedDict):
    """SC metadata envelope stored with a native data-plane checkpoint.

    The replay fields are present together in ``authoritative`` mode and
    absent in ``shadow`` mode.
    """

    data_plane_checkpoint_schema_version: int
    single_controller_train_steps: int
    single_controller_trainer_version: int
    single_controller_epoch: int
    partition_id: str
    sampler_name: str
    mode: Literal["authoritative", "shadow"]
    replay_metadata_schema_version: NotRequired[int]
    replay_manifest_digest: NotRequired[str]
    replay_group_count: NotRequired[int]
    rollout_recovery_schema_version: NotRequired[int]
    rollout_recovery_payload_sha256: NotRequired[str]
    rollout_recovery_group_count: NotRequired[int]
    forest_training: NotRequired[bool]
    forest_execution_row_multiple: NotRequired[int | None]
    # opd_full only: checkpoint path per teacher_index.
    opd_full_teacher_checkpoints: NotRequired[list[str]]
    # Resolved loss_fn normalization the buffered rows were prepared for.
    # Absent from checkpoints written before the field existed.
    loss_normalization: NotRequired[str]


def validate_forest_checkpoint_metadata(
    metadata: DataPlaneCheckpointMetadata,
    *,
    forest_training: bool,
) -> None:
    """Reject changes to the interpretation or padding of restored rows."""
    schema = metadata.get("rollout_recovery_schema_version")
    if forest_training and type(schema) is int and schema < 5:
        raise ValueError(
            "token_capture.forest.enabled needs rollout recovery schema >= 5; "
            f"checkpoint has schema {schema}. Start a fresh run."
        )
    if "forest_training" not in metadata:
        # Before schema 5, only ordinary recovery was supported.
        if forest_training or (type(schema) is int and schema >= 5):
            raise ValueError(
                "Checkpoint is missing forest_training compatibility metadata; "
                f"schema={schema!r}, current token_capture.forest.enabled={forest_training}. "
                "Start a fresh run."
            )
        return
    saved_mode = metadata["forest_training"]
    if type(saved_mode) is not bool or saved_mode != forest_training:
        raise ValueError(
            "Checkpoint forest_training mismatch: "
            f"saved={saved_mode!r}, current={forest_training}"
        )
    saved_multiple = metadata.get("forest_execution_row_multiple")
    if forest_training and type(saved_multiple) is int and saved_multiple > 1:
        raise ValueError(
            "Checkpoint was saved with per-group Forest padding (row multiple "
            f"{saved_multiple}); Forest now pads once per training batch and "
            "cannot resume it. Start a fresh run."
        )
    # Forest groups publish unpadded (multiple 1); non-Forest records none.
    current_multiple = 1 if forest_training else None
    if (
        "forest_execution_row_multiple" not in metadata
        or (forest_training and (type(saved_multiple) is not int or saved_multiple < 1))
        or saved_multiple != current_multiple
    ):
        raise ValueError(
            "Checkpoint forest execution padding mismatch: "
            f"saved={saved_multiple!r}, current={current_multiple!r}"
        )


def _canonical_manifest_value(value: Any, *, path: str) -> Any:
    """Return a deterministic JSON value or reject unsupported metadata."""
    if value is None or isinstance(value, (bool, str)):
        return value
    if isinstance(value, Integral):
        return int(value)
    if isinstance(value, Real):
        float_value = float(value)
        if not math.isfinite(float_value):
            raise TypeError(f"Replay metadata at {path} must be finite")
        return float_value
    if isinstance(value, Mapping):
        canonical: dict[str, Any] = {}
        for key, item in value.items():
            if not isinstance(key, str):
                raise TypeError(f"Replay metadata at {path} has non-string key {key!r}")
            canonical[key] = _canonical_manifest_value(
                item,
                path=f"{path}.{key}",
            )
        return canonical
    if isinstance(value, (list, tuple)):
        return [
            _canonical_manifest_value(item, path=f"{path}[{index}]")
            for index, item in enumerate(value)
        ]
    raise TypeError(
        f"Replay metadata at {path} has unsupported type "
        f"{type(value).__name__}; expected JSON-compatible primitive values"
    )


def _canonical_manifest_extra_info(value: Any, *, path: str) -> Any:
    """Canonicalize identity metadata without hashing advisory rollout metrics.

    Rollout metrics may contain logger payloads that are not JSON-compatible.
    They remain in the serialized ``KVBatchMeta`` for post-restore logging, but
    do not identify the replay rows bound to the native TQ checkpoint.
    """
    if isinstance(value, Mapping):
        value = {key: item for key, item in value.items() if key != ROLLOUT_METRICS}
    return _canonical_manifest_value(value, path=path)


def replay_manifest_digest(groups: list[TQReplayGroupMetadata]) -> str:
    """Return a stable digest binding replay metadata to a TQ checkpoint."""
    digest_input = [
        {
            "group_id": group["group_id"],
            "start_weight": group["start_weight"],
            "end_weight": group["end_weight"],
            "target_step": group["target_step"],
            "meta": {
                "partition_id": group["meta"].partition_id,
                "task_name": group["meta"].task_name,
                "sample_ids": list(group["meta"].sample_ids),
                "fields": (
                    list(group["meta"].fields)
                    if group["meta"].fields is not None
                    else None
                ),
                "sequence_lengths": (
                    list(group["meta"].sequence_lengths)
                    if group["meta"].sequence_lengths is not None
                    else None
                ),
                "tags": _canonical_manifest_value(
                    group["meta"].tags,
                    path=f"groups[{group_index}].meta.tags",
                ),
                "extra_info": _canonical_manifest_extra_info(
                    group["meta"].extra_info,
                    path=f"groups[{group_index}].meta.extra_info",
                ),
            },
        }
        for group_index, group in enumerate(groups)
    ]
    encoded = json.dumps(
        digest_input,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


class DataPlaneMutationCut:
    """Live capability proving code runs inside a data-plane barrier cut."""

    __slots__ = ("_barrier", "_live")

    def __init__(self, barrier: "DataPlaneCheckpointBarrier") -> None:
        self._barrier = barrier
        self._live = True

    def require_live(self) -> None:
        """Fail when a mutation tries to reuse an absent or expired cut."""
        if not self._live:
            raise RuntimeError("data-plane mutation cut is no longer active")

    def _invalidate(self) -> None:
        self._live = False


class DataPlaneCheckpointBarrier:
    """Allow concurrent mutations while giving live checkpoints exclusivity.

    At most one checkpoint holder is active. New mutations queue behind it,
    and a checkpoint waits for all active mutations before yielding. Every
    live canonical TQ commit/clear and native save must use this barrier so the
    snapshot and controller replay index describe the same rows.
    """

    def __init__(self) -> None:
        self._condition = asyncio.Condition()
        self._checkpoint_active = False
        self._train_data_prep_handoffs: set[str] = set()
        self._active_mutations = 0
        self._section_holders: set[asyncio.Task[Any]] = set()
        self._mutation_version = 0
        self._waiting_mutations = 0
        self._max_waiting_mutations = 0
        self._blocked_by_kind: Counter[CheckpointMutationKind] = Counter()
        self._wait_durations_s: deque[float] = deque(maxlen=10_000)

    def _current_task(self) -> asyncio.Task[Any]:
        """Return the task entering a barrier section and reject reentrancy."""
        task = asyncio.current_task()
        if task is None:
            raise RuntimeError("data-plane barrier sections require an asyncio task")
        if task in self._section_holders:
            raise RuntimeError(
                "this task already holds a data-plane barrier section; pass the "
                "DataPlaneMutationCut you already have instead of opening another"
            )
        return task

    @property
    def mutation_version(self) -> int:
        """Return a monotonic marker for completed outer mutation sections."""
        return self._mutation_version

    def defer_train_data_prep(self, cut: DataPlaneMutationCut, group_id: str) -> None:
        """Keep a written group inside the checkpoint boundary across task handoff."""
        cut.require_live()
        if group_id in self._train_data_prep_handoffs:
            raise RuntimeError(f"Duplicate train-data-prep handoff: {group_id!r}")
        self._train_data_prep_handoffs.add(group_id)

    @asynccontextmanager
    async def mutation(
        self, kind: CheckpointMutationKind = "other", *, resume_group: str | None = None
    ) -> AsyncIterator[DataPlaneMutationCut]:
        """Yield one task-local live cut after any active checkpoint exits."""
        if kind not in CHECKPOINT_MUTATION_KINDS:
            raise ValueError(
                f"unknown checkpoint mutation kind {kind!r}; expected one of "
                f"{CHECKPOINT_MUTATION_KINDS!r}"
            )
        async with self._condition:
            task = self._current_task()
            wait_started: Optional[float] = None
            if resume_group is not None:
                if resume_group not in self._train_data_prep_handoffs:
                    raise ValueError(
                        f"No outstanding train-data-prep handoff: {resume_group!r}"
                    )
            elif self._checkpoint_active:
                wait_started = time.monotonic()
                self._waiting_mutations += 1
                self._max_waiting_mutations = max(
                    self._max_waiting_mutations, self._waiting_mutations
                )
            try:
                if resume_group is None:
                    await self._condition.wait_for(lambda: not self._checkpoint_active)
            finally:
                if wait_started is not None:
                    self._waiting_mutations -= 1
                    self._blocked_by_kind[kind] += 1
                    self._wait_durations_s.append(time.monotonic() - wait_started)
            self._active_mutations += 1
            self._section_holders.add(task)
            cut = DataPlaneMutationCut(self)
        try:
            yield cut
            if resume_group is not None:
                self._train_data_prep_handoffs.remove(resume_group)
        finally:
            cut._invalidate()
            async with self._condition:
                self._section_holders.discard(task)
                self._active_mutations -= 1
                # Count the section even when its body raised. A redundant
                # snapshot is safe; skipping a partially applied mutation is not.
                self._mutation_version += 1
                if self._active_mutations == 0:
                    self._condition.notify_all()

    async def drain_telemetry(self) -> DataPlaneCheckpointBarrierTelemetry:
        """Return and reset interval waits while preserving current state."""
        async with self._condition:
            telemetry = DataPlaneCheckpointBarrierTelemetry(
                blocked_by_kind={
                    kind: self._blocked_by_kind.get(kind, 0)
                    for kind in CHECKPOINT_MUTATION_KINDS
                },
                wait_durations_s=tuple(self._wait_durations_s),
                active_mutations=self._active_mutations,
                waiting_mutations=self._waiting_mutations,
                max_waiting_mutations=self._max_waiting_mutations,
                checkpoint_active=self._checkpoint_active,
            )
            self._blocked_by_kind.clear()
            self._wait_durations_s.clear()
            self._max_waiting_mutations = self._waiting_mutations
            return telemetry

    @asynccontextmanager
    async def checkpoint(self) -> AsyncIterator[DataPlaneMutationCut]:
        """Yield a live capability after blocking and draining all mutations."""
        async with self._condition:
            task = self._current_task()
            await self._condition.wait_for(lambda: not self._checkpoint_active)
            self._checkpoint_active = True
            try:
                await self._condition.wait_for(
                    lambda: self._active_mutations == 0
                    and not self._train_data_prep_handoffs
                )
            except BaseException:
                self._checkpoint_active = False
                self._condition.notify_all()
                raise
            self._section_holders.add(task)
        cut = DataPlaneMutationCut(self)
        try:
            yield cut
        finally:
            cut._invalidate()
            async with self._condition:
                self._section_holders.discard(task)
                self._checkpoint_active = False
                self._condition.notify_all()


class PostWriteEnrichmentError(RuntimeError):
    """A rollout reached TQ but failed in required post-write processing."""


# Classes with @ray.remote can't be inherited from, so we split the implementation out.
class ReplayBufferImpl(ReplayBufferProtocol):
    """Replay buffer storing per-prompt groups.

    A single entry corresponds to 1 prompt repeated by
    the algorithm's ``num_generations_per_prompt`` setting.
    """

    def __init__(
        self,
        max_size: int,
        drop_incomplete_targets_on_restore: bool,
    ) -> None:
        if max_size <= 0:
            raise ValueError(f"max_size must be positive, got {max_size}")
        self.max_size = max_size
        # True discards partial restored rows. The dataloader is not rewound,
        # so replacement rollouts come from subsequent prompts.
        self._drop_incomplete_targets_on_restore = drop_incomplete_targets_on_restore
        self.trajectories = []  # List[dict[str, Any]]
        # If trajectory_version is 1 and target_weight_version is 4 it means that weight version 1 was used for generating a trajectory and this trajectory will be used for training when weight version is 4.
        self.trajectory_versions = []  # it is the weight-version used for generation of a trajectory
        self.target_weight_versions = []  # it is the weight-version of the trainer where this trajectory will be used.

        self.last_target_weight_already_generated = -1
        self._lock = _threading.Lock()

    @staticmethod
    def _rollout_metrics_turn_count_for_diagnostics(
        rm: dict[str, Any],
    ) -> Optional[float]:
        """One scalar turn-depth per buffered trajectory for starvation diagnostics.

        Supports sync multi-turn rollouts (`max_turns_per_sample` / `avg_turns_per_sample`)
        and NeMo Gym (`turns_per_sample/max` / `turns_per_sample/mean`).
        """
        if "max_turns_per_sample" in rm:
            return float(rm["max_turns_per_sample"])
        if "avg_turns_per_sample" in rm:
            return float(rm["avg_turns_per_sample"])
        if "turns_per_sample/max" in rm:
            return float(rm["turns_per_sample/max"])
        if "turns_per_sample/mean" in rm:
            return float(rm["turns_per_sample/mean"])
        return None

    def add(
        self,
        trajectory: dict[str, Any],
        weight_version: int,
        target_weight_version: int,
    ) -> str:
        """Add a per-prompt trajectory group with metadata.

        Args:
            trajectory: data dict
            weight_version: version of the model weights used for generation
            target_weight_version: version of the model weights this trajectory is intended for training
        """
        with self._lock:
            if len(self.trajectories) >= self.max_size:
                return "full"

            print("🔍 ReplayBuffer.add: Adding trajectory")
            self.trajectories.append(trajectory)
            self.trajectory_versions.append(weight_version)
            self.target_weight_versions.append(target_weight_version)
            # Do not advance last_target_weight_already_generated here. A target
            # is only safe to skip once training consumes a complete batch for it.
            print(
                f"ReplayBuffer state: {len(self.trajectories)} groups, versions={self.trajectory_versions}, targets={self.target_weight_versions}, last_target_weight_already_generated={self.last_target_weight_already_generated}"
            )
            return "success"

    def get_debug_info(self) -> dict:
        """Get debug information about buffer state."""
        info: dict[str, Any] = {
            "total_trajectories": len(self.trajectories),
            "trajectory_versions": self.trajectory_versions,
            "target_weight_versions": self.target_weight_versions,
            "max_size": self.max_size,
        }
        if self.trajectories:
            durations = []
            max_gen_tokens_per_turn_list = []
            turn_counts_list = []
            for t in self.trajectories:
                rm = t.get("rollout_metrics", {})
                if "trajectory_duration_s" in rm:
                    durations.append(rm["trajectory_duration_s"])
                if "max_gen_tokens_per_turn/max" in rm:
                    max_gen_tokens_per_turn_list.append(
                        rm["max_gen_tokens_per_turn/max"]
                    )
                elif "max_gen_tokens_per_turn" in rm:
                    max_gen_tokens_per_turn_list.append(rm["max_gen_tokens_per_turn"])
                tc = self._rollout_metrics_turn_count_for_diagnostics(rm)
                if tc is not None:
                    turn_counts_list.append(tc)

            def _pct(values: list[float], p: float) -> float:
                if not values:
                    return 0.0
                sorted_v = sorted(values)
                idx = min(int(len(sorted_v) * p / 100), len(sorted_v) - 1)
                return float(sorted_v[idx])

            info["starvation_diagnostics"] = {
                "trajectory_duration_s": {
                    "mean": sum(durations) / len(durations) if durations else 0,
                    "median": statistics.median(durations) if durations else 0,
                    "max": max(durations) if durations else 0,
                    "p95": _pct(durations, 95),
                },
                "max_gen_tokens_per_turn_in_buffer": {
                    "mean": sum(max_gen_tokens_per_turn_list)
                    / len(max_gen_tokens_per_turn_list)
                    if max_gen_tokens_per_turn_list
                    else 0,
                    "median": statistics.median(max_gen_tokens_per_turn_list)
                    if max_gen_tokens_per_turn_list
                    else 0,
                    "max": max(max_gen_tokens_per_turn_list)
                    if max_gen_tokens_per_turn_list
                    else 0,
                    "p95": _pct(max_gen_tokens_per_turn_list, 95),
                },
                "turns_per_sample_in_buffer": {
                    "mean": sum(turn_counts_list) / len(turn_counts_list)
                    if turn_counts_list
                    else 0,
                    "median": statistics.median(turn_counts_list)
                    if turn_counts_list
                    else 0,
                    "max": max(turn_counts_list) if turn_counts_list else 0,
                    "p95": _pct(turn_counts_list, 95),
                },
                "num_trajectories_sampled": len(self.trajectories),
            }
        return info

    def get_last_target_weight_already_generated(self) -> int:
        with self._lock:
            return self.last_target_weight_already_generated

    def get_existing_target_weights(self) -> set[int]:
        """Get set of target weight versions that already have trajectories."""
        with self._lock:
            return set(self.target_weight_versions)

    def _remove_indices(self, indices: Iterable[int]) -> None:
        """Remove trajectories at the given indices."""
        for idx in sorted(indices, reverse=True):
            self.trajectory_versions.pop(idx)
            self.target_weight_versions.pop(idx)
            self.trajectories.pop(idx)

    def sample(
        self,
        num_prompt_groups: int,
        current_weight_version: int,
        max_age_steps: int,
    ) -> Optional[dict[str, Any]]:
        """Sample per-prompt trajectory groups intended for the current training step.

        Only returns trajectories with target_weight_version == current_weight_version.
        If insufficient trajectories are available, returns None to stall training
        until the remaining trajectories are generated. This ensures no trajectory
        loses its last chance to be used for its intended training step.

        Returns:
            Dictionary with 'trajectories' and 'avg_trajectory_age' keys, or None if insufficient data
        """
        with self._lock:
            if not self.trajectories:
                return None

            total_trajectories = len(self.trajectories)
            print("🔍 ReplayBuffer sampling debug:")
            print(f"   {current_weight_version=}, {max_age_steps=}")
            print(f"   {self.trajectory_versions=}")

            # For debugging: check for unexpected old trajectories
            version_counts = Counter(self.trajectory_versions)
            print(f"   {version_counts=}")

            # Compute minimum valid version based on age window
            # max_age_steps=1 means trajectories from the last 1 step are valid
            min_valid_version = max(0, current_weight_version - max_age_steps)
            print(f"   {min_valid_version=}")

            # Evict old trajectories that are beyond the age window. This can
            # happen after checkpoint restore when old trajectories remain.
            old_indices = [
                i
                for i, v in enumerate(self.trajectory_versions)
                if v < min_valid_version
            ]
            if old_indices:
                print(
                    f"   Evicting {len(old_indices)} stale trajectories "
                    f"(version < {min_valid_version})"
                )
                self._remove_indices(old_indices)
                total_trajectories = len(self.trajectories)

            # Filter for valid trajectories without modifying the buffer
            valid_indices = [
                i
                for i, v in enumerate(self.trajectory_versions)
                if min_valid_version <= v <= current_weight_version
            ]
            print(
                f"   valid_indices: {len(valid_indices)}/{total_trajectories} trajectories within age window"
            )
            if not valid_indices:
                print("No trajectories available for sampling.")
                return None

            # Enforce exact number of groups if available; otherwise, signal to wait
            if len(valid_indices) < num_prompt_groups:
                print(
                    f"Insufficient valid groups: have {len(valid_indices)}, need {num_prompt_groups}. Waiting for buffer to fill."
                )
                return None

            # Only select trajectories intended for the current training step
            # This ensures no trajectory loses its "last chance" to be used for its intended step
            intended_indices = [
                i
                for i in valid_indices
                if self.target_weight_versions[i] == current_weight_version
            ]

            print(
                f"   🎯 Found {len(intended_indices)} trajectories intended for current step {current_weight_version}"
            )

            # Stall training if we don't have enough trajectories intended for this step
            if len(intended_indices) < num_prompt_groups:
                print(
                    f"   ⏸️ STALLING: Need {num_prompt_groups} trajectories for step {current_weight_version}, but only {len(intended_indices)} are ready"
                )
                print(
                    f"   ⏸️ Training will wait for remaining {num_prompt_groups - len(intended_indices)} trajectories to be generated"
                )
                return None

            # Select exactly the trajectories intended for this step (FIFO within same target)
            selected: list[int] = intended_indices[:num_prompt_groups]
            print(
                f"   ✅ Selected {len(selected)} trajectories all intended for step {current_weight_version}"
            )

            sampled_weights = [self.trajectory_versions[i] for i in selected]
            avg_trajectory_age = current_weight_version - sum(sampled_weights) / len(
                sampled_weights
            )
            print(
                f"✅ Selected counts by generation weight-version: {Counter(sampled_weights)}"
            )
            print(f"📊 Average trajectory age: {avg_trajectory_age:.2f} steps")
            print(
                f"🎯 All selected trajectories target step {current_weight_version} (100% target match)"
            )

            # Remove selected items in reverse order to maintain correct indices
            sampled_items = [self.trajectories[i] for i in selected]
            self._remove_indices(selected)

            old_last_target = self.last_target_weight_already_generated
            self.last_target_weight_already_generated = max(
                self.last_target_weight_already_generated,
                current_weight_version,
            )
            if self.last_target_weight_already_generated > old_last_target:
                print(
                    "Advanced last_target_weight_already_generated: "
                    f"{old_last_target} -> "
                    f"{self.last_target_weight_already_generated} "
                    f"(consumed batch for step {current_weight_version})"
                )

            print(
                f"🗑️ Consumed and removed {len(selected)} groups from buffer, old buffer size: {total_trajectories}, new buffer size: {len(self.trajectories)}, new target weight versions {self.target_weight_versions}"
            )

            return {
                "trajectories": sampled_items,
                "avg_trajectory_age": avg_trajectory_age,
            }

    def size(self) -> int:
        """Return current buffer size."""
        with self._lock:
            return len(self.trajectories)

    def get_held_task_indices(self) -> list[int]:
        """Ordinals of every prompt group currently held in the buffer.

        All held groups are untrained (sampling removes trained ones). The
        checkpoint cut must not exceed any of these ordinals: with
        ``checkpointing.load_replay_buffer=false`` the buffer is discarded on
        resume, and ordinals below the cut are never re-yielded.
        """
        with self._lock:
            return sorted(
                int(trajectory[NEMO_GYM_TASK_INDEX_KEY])
                for trajectory in self.trajectories
                if isinstance(trajectory, dict)
                and trajectory.get(NEMO_GYM_TASK_INDEX_KEY) is not None
            )

    def clear(self) -> None:
        """Clear the buffer."""
        with self._lock:
            self.trajectories.clear()
            self.trajectory_versions.clear()
            self.target_weight_versions.clear()

    def state_dict(self) -> dict[str, Any]:
        """Return serializable state for checkpointing."""
        with self._lock:
            return {
                "trajectories": list(self.trajectories),
                "trajectory_versions": list(self.trajectory_versions),
                "target_weight_versions": list(self.target_weight_versions),
                "last_target_weight_already_generated": (
                    self.last_target_weight_already_generated
                ),
                "max_size": self.max_size,
            }

    def save_to_path(self, path: str) -> int:
        """Serialize inside the actor without materializing the buffer on the driver."""
        state = self.state_dict()
        save_checkpoint_object(state, path)
        num_trajectories = len(state["trajectories"])
        del state
        gc.collect()
        return num_trajectories

    def load_from_path(
        self,
        path: str,
        num_prompts_per_step: int | None = None,
        current_training_step: int | None = None,
        max_age_steps: int | None = None,
    ) -> dict[str, Any]:
        """Restore inside the actor and return only compact coordination metadata.

        Returns:
            Mapping with ``num_trajectories`` (pre-filter count),
            ``NEXT_NEMO_GYM_TASK_INDEX_KEY`` (one past the highest saved task
            index, computed before age/step filtering; on a legacy resume this
            keeps used indices from being re-issued, while a frontier-aligned
            resume deliberately rewinds the counter to the saved base ordinal
            so the covered window re-yields under its original indices), and
            ``RETAINED_TASK_INDICES_KEY`` (the sorted task indices of the
            groups that survived filtering — what a frontier-aligned resume
            must not regenerate).
        """
        state = load_checkpoint_object(path, weights_only=False)
        saved_task_indices = [
            int(trajectory[NEMO_GYM_TASK_INDEX_KEY])
            for trajectory in state.get("trajectories", [])
            if trajectory.get(NEMO_GYM_TASK_INDEX_KEY) is not None
        ]
        next_task_index = max(saved_task_indices, default=-1) + 1
        num_trajectories = len(state["trajectories"])
        self.load_state_dict(
            state,
            num_prompts_per_step=num_prompts_per_step,
            current_training_step=current_training_step,
            max_age_steps=max_age_steps,
        )
        del state
        gc.collect()
        with self._lock:
            retained_task_indices = sorted(
                int(trajectory[NEMO_GYM_TASK_INDEX_KEY])
                for trajectory in self.trajectories
                if isinstance(trajectory, dict)
                and trajectory.get(NEMO_GYM_TASK_INDEX_KEY) is not None
            )
        return {
            "num_trajectories": num_trajectories,
            NEXT_NEMO_GYM_TASK_INDEX_KEY: next_task_index,
            RETAINED_TASK_INDICES_KEY: retained_task_indices,
        }

    def load_state_dict(
        self,
        state: dict[str, Any],
        num_prompts_per_step: int | None = None,
        current_training_step: int | None = None,
        max_age_steps: int | None = None,
    ) -> None:
        """Restore replay buffer state from a checkpoint.

        Args:
            state: State returned by ``state_dict``.
            num_prompts_per_step: Number of prompt groups required for one
                training step. When provided, incomplete target steps can be
                removed or prepared for gap filling.
            current_training_step: Step being resumed. When provided with
                ``num_prompts_per_step``, past target steps are dropped and
                incomplete current/future target steps are kept for gap filling.
            max_age_steps: Maximum allowed age for restored trajectories. When
                provided, stale trajectories are removed during restore.

        Raises:
            ValueError: If the checkpoint is missing required fields or has
                inconsistent parallel list lengths.
        """
        with self._lock:
            required_keys = {
                "trajectories",
                "trajectory_versions",
                "target_weight_versions",
                "last_target_weight_already_generated",
            }
            missing_keys = required_keys - set(state)
            if missing_keys:
                raise ValueError(f"Checkpoint missing required keys: {missing_keys}")

            trajectories = list(state["trajectories"])
            trajectory_versions = list(state["trajectory_versions"])
            target_weight_versions = list(state["target_weight_versions"])
            if not (
                len(trajectories)
                == len(trajectory_versions)
                == len(target_weight_versions)
            ):
                raise ValueError(
                    "Checkpoint has inconsistent replay buffer lengths: "
                    f"trajectories={len(trajectories)}, "
                    f"trajectory_versions={len(trajectory_versions)}, "
                    f"target_weight_versions={len(target_weight_versions)}"
                )

            # Checkpoints written before taskset attribution hold only flat rows,
            # whose attribution is the agent name. Restore the column so these
            # batches merge with newly collected ones in from_batches.
            for trajectory in trajectories:
                batch = (
                    trajectory.get("batch") if isinstance(trajectory, dict) else None
                )
                if (
                    batch is not None
                    and "agent_ref" in batch
                    and "attribution_key" not in batch
                ):
                    batch["attribution_key"] = [
                        ref["name"] for ref in batch["agent_ref"]
                    ]

            if "max_size" in state and state["max_size"] != self.max_size:
                print(
                    "ReplayBuffer max_size changed: "
                    f"checkpoint={state['max_size']}, current={self.max_size}. "
                    "Using current config value."
                )

            self.trajectories = trajectories
            self.trajectory_versions = trajectory_versions
            self.target_weight_versions = target_weight_versions
            self.last_target_weight_already_generated = state[
                "last_target_weight_already_generated"
            ]

            # Filter stale rows before checking target completeness. Otherwise a
            # target can look complete, lose stale rows, and remain partially
            # restored even when incomplete targets should be dropped.
            if max_age_steps is not None and self.trajectories:
                self._remove_stale_trajectories(max_age_steps)

            if current_training_step is not None and num_prompts_per_step is not None:
                self._prepare_for_training_step(
                    current_step=current_training_step,
                    num_prompts_per_step=num_prompts_per_step,
                )
            elif num_prompts_per_step is not None and self.trajectories:
                self._remove_incomplete_target_steps(num_prompts_per_step)

            self._truncate_to_max_size(current_training_step)

            print(
                f"ReplayBuffer restored: {len(self.trajectories)} trajectories, "
                "last_target_weight_already_generated="
                f"{self.last_target_weight_already_generated}"
            )

    def _prepare_for_training_step(
        self, current_step: int, num_prompts_per_step: int
    ) -> None:
        """Prepare restored state so training can resume at ``current_step``."""
        print(f"   Preparing replay buffer for training step {current_step}...")

        original_count = len(self.trajectories)
        indices_to_keep = [
            i
            for i, target in enumerate(self.target_weight_versions)
            if target >= current_step
        ]

        if len(indices_to_keep) < original_count:
            removed_past = original_count - len(indices_to_keep)
            self.trajectories = [self.trajectories[i] for i in indices_to_keep]
            self.trajectory_versions = [
                self.trajectory_versions[i] for i in indices_to_keep
            ]
            self.target_weight_versions = [
                self.target_weight_versions[i] for i in indices_to_keep
            ]
            print(
                f"   Removed {removed_past} trajectories for past steps "
                f"(target < {current_step})"
            )

        if not self.trajectories:
            self.last_target_weight_already_generated = current_step - 1
            print(
                "   No restored trajectories remain; collector will generate "
                f"from step {current_step}"
            )
            return

        target_counts = Counter(self.target_weight_versions)
        complete_targets = {
            target
            for target, count in target_counts.items()
            if count >= num_prompts_per_step
        }
        incomplete_targets = {
            target
            for target, count in target_counts.items()
            if count < num_prompts_per_step
        }

        print(
            "   Complete targets: "
            f"{sorted(complete_targets) if complete_targets else 'none'}"
        )
        if incomplete_targets and self._drop_incomplete_targets_on_restore:
            print(
                "   Dropping incomplete restored targets; replacements will use "
                "subsequent prompts: "
                + ", ".join(
                    f"{target}={target_counts[target]}/{num_prompts_per_step}"
                    for target in sorted(incomplete_targets)
                )
            )
            indices_to_keep = [
                i
                for i, target in enumerate(self.target_weight_versions)
                if target not in incomplete_targets
            ]
            self.trajectories = [self.trajectories[i] for i in indices_to_keep]
            self.trajectory_versions = [
                self.trajectory_versions[i] for i in indices_to_keep
            ]
            self.target_weight_versions = [
                self.target_weight_versions[i] for i in indices_to_keep
            ]
        else:
            for target in sorted(incomplete_targets):
                print(
                    f"   Incomplete target {target}: "
                    f"{target_counts[target]}/{num_prompts_per_step}"
                )

        # Let the collector ask each target from current_step onward how many
        # trajectories are still needed, so incomplete restored batches can be
        # gap-filled and complete batches can be skipped.
        self.last_target_weight_already_generated = current_step - 1

    @staticmethod
    def _is_valid_for_target(
        trajectory_version: int, target_step: int, max_age_steps: int | None
    ) -> bool:
        if max_age_steps is None:
            return True
        min_valid_version = max(0, target_step - max_age_steps)
        return min_valid_version <= trajectory_version <= target_step

    def _remove_stale_trajectories(self, max_age_steps: int) -> None:
        """Remove restored trajectories that are stale for their target step.

        Must be called while holding ``self._lock``.
        """
        indices_to_remove = [
            i
            for i, (trajectory_version, target) in enumerate(
                zip(self.trajectory_versions, self.target_weight_versions)
            )
            if not self._is_valid_for_target(trajectory_version, target, max_age_steps)
        ]
        if not indices_to_remove:
            return

        print(
            f"   Removing {len(indices_to_remove)} stale restored trajectories "
            f"(max_age_steps={max_age_steps})"
        )
        self._remove_indices(indices_to_remove)

    def _count_for_target(
        self, target_step: int, max_age_steps: int | None = None
    ) -> int:
        """Count trajectories usable for ``target_step``.

        Must be called while holding ``self._lock``.
        """
        return sum(
            1
            for trajectory_version, target in zip(
                self.trajectory_versions, self.target_weight_versions
            )
            if target == target_step
            and self._is_valid_for_target(
                trajectory_version, target_step, max_age_steps
            )
        )

    def _truncate_to_max_size(self, current_training_step: int | None = None) -> None:
        """Truncate restored state to ``max_size`` after resume cleanup.

        Must be called while holding ``self._lock``.
        """
        if len(self.trajectories) <= self.max_size:
            return

        print(
            f"Truncating restored buffer from {len(self.trajectories)} "
            f"to max_size={self.max_size}"
        )
        if current_training_step is None:
            indices_to_keep = list(
                range(len(self.trajectories) - self.max_size, len(self.trajectories))
            )
        else:
            prioritized_indices = sorted(
                range(len(self.trajectories)),
                key=lambda i: (self.target_weight_versions[i], i),
            )
            indices_to_keep = sorted(prioritized_indices[: self.max_size])

        self.trajectories = [self.trajectories[i] for i in indices_to_keep]
        self.trajectory_versions = [
            self.trajectory_versions[i] for i in indices_to_keep
        ]
        self.target_weight_versions = [
            self.target_weight_versions[i] for i in indices_to_keep
        ]

    def get_trajectories_needed(
        self,
        target_step: int,
        num_prompts_per_step: int,
        max_age_steps: int | None = None,
    ) -> int:
        """Return additional trajectories needed for an unconsumed ``target_step``."""
        with self._lock:
            # Training may consume the target after the collector reads the
            # frontier. An empty consumed target must not become new work.
            if target_step <= self.last_target_weight_already_generated:
                return 0
            current_count = self._count_for_target(target_step, max_age_steps)
            return max(0, num_prompts_per_step - current_count)

    def has_complete_batch(
        self,
        target_step: int,
        num_prompts_per_step: int,
        max_age_steps: int | None = None,
    ) -> bool:
        """Return whether ``target_step`` has enough trajectories to train."""
        with self._lock:
            current_count = self._count_for_target(target_step, max_age_steps)
            return current_count >= num_prompts_per_step

    def _remove_incomplete_target_steps(self, num_prompts_per_step: int) -> None:
        """Remove target steps without a complete batch.

        Must be called while holding ``self._lock``.
        """
        target_counts = Counter(self.target_weight_versions)
        incomplete_targets = {
            target
            for target, count in target_counts.items()
            if count < num_prompts_per_step
        }
        if not incomplete_targets:
            print(f"   All target steps have complete batches ({num_prompts_per_step})")
            return

        print(f"   Removing incomplete target steps: {sorted(incomplete_targets)}")
        original_count = len(self.trajectories)
        indices_to_keep = [
            i
            for i, target in enumerate(self.target_weight_versions)
            if target not in incomplete_targets
        ]
        self.trajectories = [self.trajectories[i] for i in indices_to_keep]
        self.trajectory_versions = [
            self.trajectory_versions[i] for i in indices_to_keep
        ]
        self.target_weight_versions = [
            self.target_weight_versions[i] for i in indices_to_keep
        ]
        print(
            f"   Removed {original_count - len(self.trajectories)} trajectories "
            "from incomplete target steps"
        )

        if self.target_weight_versions:
            first_remaining_target = min(self.target_weight_versions)
            self.last_target_weight_already_generated = min(
                self.last_target_weight_already_generated,
                first_remaining_target - 1,
            )
        else:
            self.last_target_weight_already_generated = -1


@ray.remote  # pragma: no cover
class ReplayBuffer(ReplayBufferImpl):
    pass


class GroupState(Enum):
    RESERVED = auto()
    READY_FOR_TRAIN_DATA_PREP = auto()
    READY_FOR_TRAIN = auto()


@dataclass
class ReplaySlot:
    state: GroupState = GroupState.RESERVED
    meta: KVBatchMeta | None = None
    train_data_prep_work_available: bool = False
    extra_env_info: dict[str, Any] | None = None


class TQReplayBuffer:
    """Meta cache + TQ writer with reserve-then-commit slot semantics.

    Slots are aligned with group IDs and weight versions. Only ready slots are selectable.
    """

    def __init__(
        self,
        dp_client: Any,
        partition_id: str,
        *,
        pad_value_dict: Mapping[str, int],
        include_message_violation_fields: bool,
        per_token_multimodal_fields: tuple[str, ...] = (),
        policy_failure_kinds: Collection[str] | None = None,
        staging_partition_id: Optional[str] = None,
        require_routed_experts: bool = False,
    ):
        self._dp_client = dp_client
        self._partition_id = partition_id
        self._pad_value_dict = dict(pad_value_dict)
        self._include_message_violation_fields = include_message_violation_fields
        self._per_token_multimodal_fields = per_token_multimodal_fields
        # grpo.masked_reward_policy=exclude_infra only; see record_to_train_batch.
        self._policy_failure_kinds = policy_failure_kinds
        # Token-capture mode only: the staging partition whose per-call delta
        # rows `remove` must clear alongside the canonical rows. None on the
        # legacy path.
        self._staging_partition_id = staging_partition_id
        self._require_routed_experts = require_routed_experts
        self.slots: list[ReplaySlot] = []
        self.train_data_prep_enabled = False
        self.start_weight_list: list[int] = []
        self.end_weight_list: list[int] = []
        # Per-slot target training step (set when force_in_order=True, else None).
        self.target_step_list: list[Optional[int]] = []
        self._group_ids: list[str] = []
        # Parallel to the lists above; populated only in token-capture mode.
        self._rollout_ids_list: list[Optional[list[str]]] = []
        self._staging_keys_list: list[Optional[list[str]]] = []
        self._data_plane_checkpoint_barrier: Optional[DataPlaneCheckpointBarrier] = None
        # Sampler selection removes ready slots from the live replay index but
        # deliberately leaves their rows in TQ until optimizer completion.
        # Retain their metadata here so a periodic checkpoint can make an open
        # streamed step replayable without depending on the sibling lineage.
        self._training_claims: dict[str, TQReplayGroupMetadata] = {}

    def set_data_plane_checkpoint_barrier(
        self, barrier: DataPlaneCheckpointBarrier
    ) -> None:
        """Bind the controller's shared checkpoint/mutation barrier once.

        A private fallback barrier would not coordinate with controller-owned
        saves and clears, so destructive operations fail loudly until the SC
        actor supplies its barrier.
        """
        if self._data_plane_checkpoint_barrier is not None:
            raise RuntimeError("data-plane checkpoint barrier is already configured")
        self._data_plane_checkpoint_barrier = barrier

    @property
    def data_plane_checkpoint_barrier(self) -> DataPlaneCheckpointBarrier:
        """Return the shared barrier used by controller and post-commit ownership."""
        if self._data_plane_checkpoint_barrier is None:
            raise RuntimeError("data-plane checkpoint barrier is not configured")
        return self._data_plane_checkpoint_barrier

    @property
    def meta_list(self) -> list[KVBatchMeta | None]:
        """Metadata snapshot for replay inspection and custom samplers."""
        return [slot.meta for slot in self.slots]

    @property
    def ready_list(self) -> list[bool]:
        """Readiness snapshot for replay inspection and custom samplers."""
        return [slot.state is GroupState.READY_FOR_TRAIN for slot in self.slots]

    def _mark_ready(self, group_id: str, meta: KVBatchMeta) -> None:
        slot = self.slots[self._group_ids.index(group_id)]
        if (
            slot.state is not GroupState.READY_FOR_TRAIN_DATA_PREP
            or slot.train_data_prep_work_available
        ):
            raise RuntimeError(f"Group {group_id!r} cannot be published")
        slot.meta = meta
        slot.state = GroupState.READY_FOR_TRAIN

    def _finish_write(
        self,
        cut: DataPlaneMutationCut,
        group_id: str,
        idx: int,
        meta: KVBatchMeta,
        extra_env_info: dict[str, Any] | None,
    ) -> None:
        slot = self.slots[idx]
        if slot.state is not GroupState.RESERVED:
            raise RuntimeError(f"Group {group_id!r} already written")
        if self.train_data_prep_enabled:
            self.data_plane_checkpoint_barrier.defer_train_data_prep(cut, group_id)
        slot.meta = meta
        slot.state = GroupState.READY_FOR_TRAIN_DATA_PREP
        if self.train_data_prep_enabled:
            slot.extra_env_info = extra_env_info
            slot.train_data_prep_work_available = True
        else:
            self._mark_ready(group_id, meta)

    def claim_train_data_prep(
        self,
    ) -> tuple[str, KVBatchMeta, dict[str, Any] | None] | None:
        for group_id, slot in zip(self._group_ids, self.slots, strict=True):
            if (
                slot.state is GroupState.READY_FOR_TRAIN_DATA_PREP
                and slot.train_data_prep_work_available
            ):
                assert slot.meta is not None
                item = group_id, slot.meta, slot.extra_env_info
                slot.train_data_prep_work_available = False
                slot.extra_env_info = None
                return item
        return None

    async def complete_train_data_prep(self, group_id: str, meta: KVBatchMeta) -> None:
        async with self.data_plane_checkpoint_barrier.mutation(
            "group_commits", resume_group=group_id
        ):
            self._mark_ready(group_id, meta)

    async def discard_pending_train_data_prep(self) -> int:
        """Clear outstanding rows after producers and processor tasks have stopped."""
        pending = [
            gid
            for gid, slot in zip(self._group_ids, self.slots, strict=True)
            if slot.state is GroupState.READY_FOR_TRAIN_DATA_PREP
        ]
        for gid in pending:
            async with self.data_plane_checkpoint_barrier.mutation(
                "group_removals", resume_group=gid
            ) as cut:
                await self._remove_groups_unlocked(
                    cut, [gid], clear_data_plane=True, discard_train_data_prep=True
                )
        return len(pending)

    @property
    def group_ids(self) -> tuple[str, ...]:
        """Return a stable snapshot of controller-local replay ownership."""
        return tuple(self._group_ids)

    def reserve(
        self,
        *,
        weight_version: int,
        target_step: Optional[int] = None,
        group_id: Optional[str] = None,
        rollout_ids: Optional[list[str]] = None,
    ) -> str:
        """Append an unready slot tagged with weight_version.

        Args:
            weight_version: Weight version stamped on the slot.
            target_step: Training step this slot targets; only consulted by StalenessSampler.force_in_order.
            group_id: Pre-minted logical group ID and sample-ID prefix. The
                checkpoint-enabled lineage path always supplies this. ``None``
                creates a fresh UUID only for untracked callers.
            rollout_ids: Token-capture mode: the ledger-registered rollout ids
                this slot dispatched, recorded so cleanup can name what it
                owns even before a receipt exists.

        Returns:
            group_id used by the matching commit.
        """
        if group_id is None:
            group_id = str(uuid.uuid4())
        if group_id in self._group_ids:
            raise ValueError(f"duplicate live group_id={group_id!r}")
        self.slots.append(ReplaySlot())
        self.start_weight_list.append(weight_version)
        self.end_weight_list.append(-1)
        self.target_step_list.append(target_step)
        self._group_ids.append(group_id)
        self._rollout_ids_list.append(
            list(rollout_ids) if rollout_ids is not None else None
        )
        self._staging_keys_list.append(None)
        return group_id

    async def commit(
        self,
        group_id: str,
        record: PromptGroupRecord,
        start_weight_version: int,
        end_weight_version: int,
    ) -> KVBatchMeta:
        """Tensorize the record, write its rows to TQ, and hand them to the slot.

        Args:
            group_id: group_id returned by the matching reserve call.
            record: PromptGroupRecord to tensorize.
            start_weight_version: Weight version stamped on the slot before rollout.
                The same as the one from reserve, passed again to avoid race condition when lookup.
            end_weight_version: Weight version stamped on the slot after rollout.

        Returns:
            KVBatchMeta for the committed group.

        Raises:
            ValueError: group_id has no live slot (removed or never reserved).
            RuntimeError: router replay is enabled but the payload has no routes.
        """
        # Check the slot is still live BEFORE writing: a slot evicted while
        # its rollout was in flight must not orphan rows into the partition.
        if group_id not in self._group_ids:
            raise ValueError(
                f"TQReplayBuffer.commit: group {group_id} has no live slot "
                "(evicted or never reserved); nothing written"
            )
        if self._data_plane_checkpoint_barrier is None:
            raise RuntimeError(
                "TQReplayBuffer must be bound to the controller data-plane "
                "checkpoint barrier before committing samples"
            )
        train_batch = record_to_train_batch(
            record,
            pad_value_dict=self._pad_value_dict,
            include_message_violation_fields=self._include_message_violation_fields,
            per_token_multimodal_fields=self._per_token_multimodal_fields,
            policy_failure_kinds=self._policy_failure_kinds,
        )
        rollout_metrics = dict(record.rollout_metrics)
        if self._policy_failure_kinds is not None:
            from nemo_rl.experience.rollouts import infra_failure_flags

            # grpo.masked_reward_policy=exclude_infra: the same rows
            # record_to_train_batch just gave a sample_mask of 0.
            rollout_metrics["infra_failure_sample_rate"] = (
                infra_failure_flags(
                    (c.env_extras for c in record.completions),
                    self._policy_failure_kinds,
                )
                .float()
                .mean()
                .item()
            )
        sample_ids, fields, tags = pack_payload(
            train_batch,
            weight_version=start_weight_version,
            group_id=group_id,
            prompt_idx=record.prompt_idx,
        )
        if self._require_routed_experts and ROUTED_EXPERTS_FIELD not in fields:
            raise RuntimeError(
                "policy.router_replay.enabled=true requires routed_experts in "
                "the SingleController rollout payload, but payload packing did "
                "not produce that field. Check vLLM routed-expert capture and "
                "the async message-log flattening path."
            )
        trace_rollout_payload(keys=sample_ids, data=train_batch)
        async with self._data_plane_checkpoint_barrier.mutation("group_commits") as cut:
            try:
                await call_data_plane(
                    self._dp_client,
                    "put_samples",
                    sample_ids=sample_ids,
                    partition_id=self._partition_id,
                    fields=fields,
                    tags=tags,
                )

                # mirrors kv_first_write
                lengths = train_batch["input_lengths"]
                meta = KVBatchMeta(
                    partition_id=self._partition_id,
                    task_name="train",
                    sample_ids=list(sample_ids),
                    fields=list(fields.keys()),
                    sequence_lengths=[int(s) for s in lengths.tolist()],
                    extra_info={ROLLOUT_METRICS: [rollout_metrics]},
                    tags=[dict(t) for t in tags],
                )

                try:
                    idx = self._group_ids.index(group_id)
                except ValueError:
                    # Evicted during the awaited write: un-write the rows so the
                    # partition holds nothing the buffer no longer tracks.
                    raise ValueError(
                        f"TQReplayBuffer.commit: group {group_id} was evicted "
                        "during the write; rows cleared"
                    ) from None
                self.end_weight_list[idx] = end_weight_version
                self._finish_write(cut, group_id, idx, meta, record.extra_env_info)
                return meta
            except BaseException as commit_error:
                # put_samples may have written rows before raising. Roll back by the
                # deterministic IDs while retaining the barrier mutation slot.
                try:
                    await self._clear_samples_unlocked(
                        cut,
                        sample_ids=list(sample_ids),
                    )
                except BaseException as rollback_error:
                    if isinstance(commit_error, asyncio.CancelledError):
                        raise commit_error from rollback_error
                    raise BaseExceptionGroup(
                        f"commit and rollback both failed for group_id={group_id!r}",
                        [commit_error, rollback_error],
                    )
                raise

    async def remove_group(self, group_id: str, *, remove_in_dp: bool = False) -> int:
        """Remove the live slot identified by ``group_id``.

        Args:
            group_id: Group identifier returned by :meth:`reserve`.
            remove_in_dp: Whether to clear rows referenced by a committed slot.

        Returns:
            One when this call removes the slot, or zero if another concurrent
            mutation removed it while DataPlane cleanup was awaiting.

        Raises:
            ValueError: ``group_id`` has no live slot.
        """
        if self._data_plane_checkpoint_barrier is None:
            raise RuntimeError(
                "TQReplayBuffer must be bound to the controller data-plane "
                "checkpoint barrier before removing a group"
            )
        async with self._data_plane_checkpoint_barrier.mutation(
            "group_removals"
        ) as cut:
            return await self._remove_groups_unlocked(
                cut, [group_id], clear_data_plane=remove_in_dp
            )

    async def clear_staging_keys(
        self,
        cut: DataPlaneMutationCut,
        staging_keys: list[str],
    ) -> None:
        """Clear known token-capture staging rows under a caller-owned cut."""
        cut.require_live()
        if not staging_keys:
            return
        if self._staging_partition_id is None:
            raise RuntimeError(
                "cannot clear token-capture staging keys without a staging partition"
            )
        if self._data_plane_checkpoint_barrier is None:
            raise RuntimeError(
                "TQReplayBuffer must be bound to the controller data-plane "
                "checkpoint barrier before clearing staging samples"
            )
        unique_keys = list(dict.fromkeys(staging_keys))
        await call_data_plane(
            self._dp_client,
            "clear_samples",
            offload_sync=True,
            sample_ids=unique_keys,
            partition_id=self._staging_partition_id,
        )

    async def commit_finalized(
        self,
        cut: DataPlaneMutationCut,
        group_id: str,
        meta: KVBatchMeta,
        group_min_wv: int,
        group_max_wv: int,
        *,
        staging_keys: Optional[list[str]] = None,
        extra_env_info: Optional[dict[str, Any]] = None,
    ) -> KVBatchMeta:
        """Adopt finalizer output into its reserved slot (token-capture mode).

        Unlike :meth:`commit`, the canonical rows are already in TQ — the
        finalizer tensorized and put them. Once this handoff succeeds the buffer
        owns both canonical rows and staging keys through publication and removal.
        The slot's effective version is the group's OLDEST call version
        (``group_min_wv``): staleness accounting stays conservative when a
        rollout straddles a refit.

        Args:
            cut: Live cut acquired by the owner coordinating finalization.
            group_id: group_id returned by the matching reserve call.
            meta: KVBatchMeta the finalizer built over its published rows.
            group_min_wv: Oldest weight version any call in the group used.
            group_max_wv: Newest weight version any call in the group used.
            staging_keys: The group's staged delta keys, recorded so
                :meth:`remove` can clear the staging partition too.
            extra_env_info: Original prompt environment metadata for teacher routing.

        Raises:
            ValueError: group_id has no live slot (removed or never reserved).
        """
        cut.require_live()
        try:
            idx = self._group_ids.index(group_id)
        except ValueError:
            raise ValueError(
                f"TQReplayBuffer.commit_finalized: group {group_id} has no "
                "live slot (evicted or never reserved)"
            ) from None
        tagged_plans = [
            tag[ROUTE_PLAN_TAG] for tag in (meta.tags or []) if ROUTE_PLAN_TAG in tag
        ]
        if tagged_plans:
            if len(tagged_plans) != len(meta.sample_ids):
                raise ValueError(
                    "commit_finalized received mixed deferred/direct route plans"
                )
            from nemo_rl.experience.route_plan import decode_route_plan

            plan_cleanup_keys = {
                key
                for encoded in tagged_plans
                for key in decode_route_plan(encoded).cleanup_staging_keys
            }
            provided_staging_keys = list(staging_keys or [])
            if len(provided_staging_keys) != len(set(provided_staging_keys)):
                raise ValueError("commit_finalized staging_keys contains duplicates")
            if set(provided_staging_keys) != plan_cleanup_keys:
                raise ValueError(
                    "commit_finalized staging ownership does not match route plans: "
                    f"provided={sorted(provided_staging_keys)!r}, "
                    f"planned={sorted(plan_cleanup_keys)!r}"
                )
        self.start_weight_list[idx] = group_min_wv
        self.end_weight_list[idx] = group_max_wv
        self._staging_keys_list[idx] = (
            list(staging_keys) if staging_keys is not None else None
        )
        self._finish_write(cut, group_id, idx, meta, extra_env_info)
        return meta

    def abort(self, group_id: str) -> bool:
        """Drop an unready slot whose dispatch failed or was cancelled.

        Token-capture mode; called from the failed dispatch path.
        No DataPlane rows are cleared here. Callers with sealed receipts must
        clear their deterministic canonical IDs and full staging manifests
        before dropping this ownership record. Before receipt sealing, orphan
        cleanup remains an explicit controlled-validation limitation.

        Returns:
            True when a slot was dropped; False when the group_id has no
            live slot (already committed+consumed or never reserved).
        """
        try:
            idx = self._group_ids.index(group_id)
        except ValueError:
            return False
        if self.slots[idx].state is not GroupState.RESERVED:
            return False
        self._delete_slot(idx)
        return True

    def _delete_slot(self, idx: int) -> None:
        del self.slots[idx]
        del self.start_weight_list[idx]
        del self.end_weight_list[idx]
        del self.target_step_list[idx]
        del self._group_ids[idx]
        del self._rollout_ids_list[idx]
        del self._staging_keys_list[idx]

    async def remove(self, idxs: list[int], remove_in_dp: bool) -> int:
        """Drop entries at the given indices and optionally clear them from DataPlane.

        In token-capture mode (``staging_partition_id`` set), clearing a
        group also clears its recorded staged delta rows, so eviction leaves
        neither canonical nor staging bytes behind.

        Args:
            idxs: Entry indices to drop. Must be within [0, size).
            remove_in_dp: If True, also clear the dropped rows from DataPlane.

        Returns:
            Number of group entries removed from the buffer.
        """
        if len(idxs) == 0:
            return 0
        if self._data_plane_checkpoint_barrier is None:
            raise RuntimeError(
                "TQReplayBuffer must be bound to the controller data-plane "
                "checkpoint barrier before removing groups"
            )
        if len(idxs) != len(set(idxs)):
            raise ValueError("replay removal contains duplicate indices")
        if min(idxs) < 0:
            raise IndexError("replay removal indices must be non-negative")
        drop_idxs = sorted(idxs, reverse=True)
        if drop_idxs[0] >= len(self.slots):
            raise IndexError(
                f"TQReplayBuffer.remove: indices out of range: {drop_idxs[0]}; "
                f"size={len(self.slots)}"
            )
        # Convert the caller's transient list coordinates into durable ownership
        # coordinates before the first await. Mutations are concurrent, so another
        # removal may shift every list index while this task waits for the barrier
        # or for DataPlane cleanup.
        drop_group_ids = [self._group_ids[i] for i in drop_idxs]
        async with self._data_plane_checkpoint_barrier.mutation(
            "group_removals"
        ) as cut:
            return await self._remove_groups_unlocked(
                cut, drop_group_ids, clear_data_plane=remove_in_dp
            )

    async def claim_for_training(self, idxs: list[int]) -> int:
        """Transfer ready groups from sampler ownership to an open train step.

        The canonical rows remain in TQ. Their metadata stays checkpoint-visible
        until :meth:`release_training_claims` runs after optimizer success and
        data-plane cleanup.
        """
        if len(idxs) == 0:
            return 0
        if len(idxs) != len(set(idxs)):
            raise ValueError("training claim contains duplicate replay indices")
        if min(idxs) < 0:
            raise IndexError("training claim indices must be non-negative")
        if self._data_plane_checkpoint_barrier is None:
            raise RuntimeError(
                "TQReplayBuffer must be bound to the controller data-plane "
                "checkpoint barrier before claiming groups for training"
            )
        if max(idxs) >= len(self.slots):
            raise IndexError(
                "TQReplayBuffer.claim_for_training: indices out of range: "
                f"{max(idxs)}; size={len(self.slots)}"
            )
        # Preserve sampler order in the checkpoint-visible training claims.
        # _remove_groups_unlocked sorts list slots separately for safe deletion.
        claim_group_ids = [self._group_ids[i] for i in idxs]
        async with self._data_plane_checkpoint_barrier.mutation(
            "group_removals"
        ) as cut:
            return await self._remove_groups_unlocked(
                cut,
                claim_group_ids,
                clear_data_plane=False,
                retain_training_claims=True,
            )

    def training_owned_replay_groups(self) -> list[TQReplayGroupMetadata]:
        """Return open-step canonical metadata in sampler selection order."""
        return copy.deepcopy(list(self._training_claims.values()))

    def training_owned_group_ids(self) -> set[str]:
        """Return stable IDs currently owned by the open train step."""
        return set(self._training_claims)

    def release_training_claims(self, group_ids: list[str]) -> None:
        """Release checkpoint ownership after consumed TQ rows are cleared."""
        if len(group_ids) != len(set(group_ids)):
            raise ValueError("training claim release contains duplicate group IDs")
        claimed_group_ids = set(self._training_claims)
        released_group_ids = set(group_ids)
        unknown = sorted(released_group_ids - claimed_group_ids)
        unreleased = sorted(claimed_group_ids - released_group_ids)
        if unknown or unreleased:
            raise ValueError(
                "training claim release does not match current ownership: "
                f"unknown={unknown!r}, unreleased={unreleased!r}"
            )
        for group_id in group_ids:
            del self._training_claims[group_id]

    async def _remove_groups_unlocked(
        self,
        cut: DataPlaneMutationCut,
        group_ids: list[str],
        *,
        clear_data_plane: bool,
        retain_training_claims: bool = False,
        discard_train_data_prep: bool = False,
    ) -> int:
        """Remove stable groups while the caller owns a live mutation cut."""
        cut.require_live()
        if clear_data_plane and retain_training_claims:
            raise ValueError("cleared rows cannot be retained as training claims")
        if len(group_ids) != len(set(group_ids)):
            raise ValueError("replay removal contains duplicate group IDs")
        index_by_group_id = {group_id: i for i, group_id in enumerate(self._group_ids)}
        if len(index_by_group_id) != len(self._group_ids):
            raise RuntimeError("replay buffer contains duplicate live group IDs")
        missing_group_ids = [
            group_id for group_id in group_ids if group_id not in index_by_group_id
        ]
        if missing_group_ids:
            raise ValueError(f"unknown group_ids={missing_group_ids!r}")
        if not discard_train_data_prep and any(
            self.slots[index_by_group_id[gid]].state
            is GroupState.READY_FOR_TRAIN_DATA_PREP
            for gid in group_ids
        ):
            raise RuntimeError("Cannot remove rows owned by train data prep")
        dropped_sample_ids: list[str] = []
        dropped_staging_keys: list[str] = []
        for group_id in group_ids:
            i = index_by_group_id[group_id]
            meta = self.slots[i].meta
            if meta is not None:
                dropped_sample_ids.extend(meta.sample_ids)
            staging_keys = self._staging_keys_list[i]
            if staging_keys:
                dropped_staging_keys.extend(staging_keys)

        if clear_data_plane:
            if dropped_sample_ids:
                try:
                    await self._clear_samples_unlocked(
                        cut, sample_ids=dropped_sample_ids
                    )
                except Exception as error:
                    raise RuntimeError(
                        "canonical cleanup failed; retained replay-buffer ownership "
                        f"partition={self._partition_id!r}, "
                        f"sample_ids={dropped_sample_ids!r}"
                    ) from error
            if dropped_staging_keys and self._staging_partition_id is not None:
                try:
                    await call_data_plane(
                        self._dp_client,
                        "clear_samples",
                        offload_sync=True,
                        sample_ids=dropped_staging_keys,
                        partition_id=self._staging_partition_id,
                    )
                except Exception as error:
                    raise RuntimeError(
                        "staging cleanup failed; retained replay-buffer ownership "
                        f"partition={self._staging_partition_id!r}, "
                        f"staging_keys={dropped_staging_keys!r}; canonical rows "
                        "may already be cleared"
                    ) from error

        new_training_claims: dict[str, TQReplayGroupMetadata] = {}
        if retain_training_claims:
            for group_id in group_ids:
                i = index_by_group_id[group_id]
                meta = self.slots[i].meta
                if (
                    meta is None
                    or self.slots[i].state is not GroupState.READY_FOR_TRAIN
                ):
                    raise RuntimeError(
                        "only ready replay groups may be claimed for training"
                    )
                if group_id in self._training_claims:
                    raise ValueError(f"duplicate training-owned group_id={group_id!r}")
                new_training_claims[group_id] = {
                    "meta": copy.deepcopy(meta),
                    "start_weight": self.start_weight_list[i],
                    "end_weight": self.end_weight_list[i],
                    "target_step": self.target_step_list[i],
                    "group_id": group_id,
                }

        # A different mutation may have removed a lower list slot while the
        # DataPlane calls were awaiting. Resolve the original stable IDs again;
        # never apply pre-await indices to the now-shifted parallel lists. A group
        # already removed concurrently needs no second local deletion.
        current_index_by_group_id = {
            group_id: i for i, group_id in enumerate(self._group_ids)
        }
        current_drop_idxs = sorted(
            (
                current_index_by_group_id[group_id]
                for group_id in group_ids
                if group_id in current_index_by_group_id
            ),
            reverse=True,
        )
        if retain_training_claims and len(current_drop_idxs) != len(group_ids):
            raise RuntimeError("training claim ownership changed during mutation")
        self._training_claims.update(new_training_claims)
        for i in current_drop_idxs:
            self._delete_slot(i)

        return len(current_drop_idxs)

    def metadata_state_dict(
        self,
        *,
        saved_capacity: int,
        already_claimed_groups: Optional[list[TQReplayGroupMetadata]] = None,
    ) -> TQReplayMetadataState:
        """Capture the controller index for ready groups without tensor payloads.

        The caller must hold the exclusive side of the shared data-plane
        checkpoint barrier through this capture and the matching TQ save.
        Commits and destructive clears use shared mutation slots, so the replay
        index and native snapshot describe one exact set of training-ready groups.
        Every operation that mutates the canonical or staging partitions or the
        controller-local replay membership must hold a mutation cut across the
        complete publish/index or clear/remove transition. No writer is exempt,
        including post-train cleanup in ``_train_pump``; canonical writes are
        not required to originate specifically from :meth:`commit`.
        The advantage stage also takes a mutation slot because the periodic
        checkpoint pump runs concurrently with ``_train_pump``.
        In-flight reservations are intentionally omitted. ``already_claimed_groups``
        is used by periodic snapshots to re-index rows claimed by an unfinished
        streamed optimizer step. These groups are saved first, in selection
        order, ahead of the waiting ready groups.
        """
        groups: list[TQReplayGroupMetadata] = []
        existing_group_ids: set[str] = set()
        existing_sample_ids: set[str] = set()

        def append_group(entry: TQReplayGroupMetadata) -> None:
            group_id = entry["group_id"]
            if group_id in existing_group_ids:
                raise ValueError(f"replay metadata duplicates group_id={group_id!r}")
            duplicate_sample_ids = existing_sample_ids.intersection(
                entry["meta"].sample_ids
            )
            if duplicate_sample_ids:
                raise ValueError(
                    "replay metadata duplicates sample IDs: "
                    f"{sorted(duplicate_sample_ids)!r}"
                )
            groups.append(entry)
            existing_group_ids.add(group_id)
            existing_sample_ids.update(entry["meta"].sample_ids)

        # Save the interrupted batch ahead of groups still waiting for training.
        for group in already_claimed_groups or []:
            append_group(copy.deepcopy(group))

        for i, slot in enumerate(self.slots):
            if slot.state is not GroupState.READY_FOR_TRAIN:
                continue
            meta = self.slots[i].meta
            assert meta is not None  # commit sets meta before ready=True
            append_group(
                {
                    "meta": meta,
                    "start_weight": self.start_weight_list[i],
                    "end_weight": self.end_weight_list[i],
                    "target_step": self.target_step_list[i],
                    "group_id": self._group_ids[i],
                }
            )
        return {
            "schema_version": REPLAY_BUFFER_METADATA_SCHEMA_VERSION,
            "storage": REPLAY_BUFFER_METADATA_STORAGE,
            "partition_id": self._partition_id,
            "saved_capacity": saved_capacity,
            "manifest_digest": replay_manifest_digest(groups),
            "groups": groups,
        }

    async def load_state_dict(
        self,
        state: dict[str, Any],
        *,
        max_groups: int,
        expected_partition_id: str,
        expected_group_size: int,
        expected_manifest_digest: str,
    ) -> int:
        """Restore the local replay index for an already-restored TQ snapshot.

        The replay index never contains tensor payloads and this method never
        writes to the DataPlane. TQ must be restored first; the caller binds the
        two artifacts by passing the manifest digest returned by TQ checkpoint
        loading.

        Staleness is intentionally NOT handled here — load only loads. The
        train pump's first ``sampler.evict`` drops any restored group that is
        outside the staleness window and releases its capacity permit, keeping
        eviction in one place.

        Args:
            state: Envelope produced by ``metadata_state_dict``.
            max_groups: Current max_buffered_rollouts; the restored count
                never exceeds it.
            expected_partition_id: Partition this buffer writes to; must
                match the envelope.
            expected_group_size: num_generations_per_prompt; every group must
                hold exactly this many logical responses. Forest responses may span
                multiple rows, with additional ownerless execution padding.
            expected_manifest_digest: Digest returned by the matching native
                TQ checkpoint load. It must match the replay metadata file.

        Returns:
            Number of groups restored into the buffer.

        Raises:
            ValueError: If the envelope is malformed (missing keys, partition
                mismatch, misaligned or wrongly sized groups, duplicate
                sample_ids), disagrees with the native TQ snapshot, or exceeds
                ``max_groups``.
        """
        if self.slots or self._group_ids or self._training_claims:
            raise RuntimeError(
                "Replay-buffer checkpoint loading requires an empty local buffer"
            )
        required_keys = {
            "schema_version",
            "storage",
            "partition_id",
            "saved_capacity",
            "manifest_digest",
            "groups",
        }
        missing_keys = required_keys - set(state)
        if missing_keys:
            raise ValueError(
                f"Replay buffer checkpoint missing required keys: {missing_keys}"
            )
        if state["schema_version"] != REPLAY_BUFFER_METADATA_SCHEMA_VERSION:
            raise ValueError(
                "Unsupported replay-buffer metadata schema version: "
                f"{state['schema_version']!r}"
            )
        if state["storage"] != REPLAY_BUFFER_METADATA_STORAGE:
            raise ValueError(
                f"Replay-buffer metadata has unsupported storage: {state['storage']!r}"
            )
        if state["partition_id"] != expected_partition_id:
            raise ValueError(
                "Replay buffer checkpoint partition_id mismatch: "
                f"checkpoint={state['partition_id']!r}, "
                f"expected={expected_partition_id!r}"
            )

        groups = list(state["groups"])
        group_keys = {
            "meta",
            "start_weight",
            "end_weight",
            "target_step",
            "group_id",
        }
        seen_sample_ids: set[str] = set()
        for group in groups:
            if "fields_data" in group:
                raise ValueError(
                    "Metadata-only replay checkpoint must not contain fields_data"
                )
            missing_group_keys = group_keys - set(group)
            if missing_group_keys:
                raise ValueError(
                    f"Replay buffer checkpoint group missing keys: {missing_group_keys}"
                )
            meta = group["meta"]
            if meta.partition_id != expected_partition_id:
                raise ValueError(
                    "Replay buffer checkpoint group partition_id mismatch: "
                    f"checkpoint={meta.partition_id!r}, "
                    f"expected={expected_partition_id!r}"
                )
            num_tags = len(meta.tags) if meta.tags is not None else -1
            num_lengths = (
                len(meta.sequence_lengths) if meta.sequence_lengths is not None else -1
            )
            logical = has_logical_owners(meta)
            if not (len(meta.sample_ids) == num_tags == num_lengths) or (
                not logical and len(meta.sample_ids) != expected_group_size
            ):
                raise ValueError(
                    "Replay buffer checkpoint group misaligned: "
                    f"sample_ids={len(meta.sample_ids)}, tags={num_tags}, "
                    f"sequence_lengths={num_lengths}, "
                    f"expected_group_size={expected_group_size}"
                )
            if logical:
                owners = validate_logical_owner_metadata(
                    meta, expected_group_size=expected_group_size
                )
                if set(owners) != {group["group_id"]}:
                    raise ValueError(
                        "Forest replay group_id disagrees with owner metadata: "
                        f"group_id={group['group_id']!r}, owners={sorted(set(owners))}"
                    )
            for sid in meta.sample_ids:
                if sid in seen_sample_ids:
                    raise ValueError(
                        f"Replay buffer checkpoint has duplicate sample_id: {sid!r}"
                    )
                seen_sample_ids.add(sid)

        actual_digest = replay_manifest_digest(groups)
        if state["manifest_digest"] != actual_digest:
            raise ValueError(
                "Replay-buffer metadata digest does not match its contents"
            )
        if expected_manifest_digest != actual_digest:
            raise ValueError(
                "Replay-buffer metadata does not match the loaded TQ checkpoint"
            )

        if state["saved_capacity"] != max_groups:
            print(
                "TQReplayBuffer capacity changed: "
                f"checkpoint={state['saved_capacity']}, current={max_groups}. "
                "Using current config value."
            )
        if len(groups) > max_groups:
            raise ValueError(
                "Native TQ checkpoint contains more replay groups than the current "
                f"buffer capacity: checkpoint={len(groups)}, current={max_groups}. "
                f"Resume with async_rl.max_buffered_rollouts >= {len(groups)} to "
                f"keep them. Deleting {REPLAY_BUFFER_METADATA_FILENAME} from the "
                "checkpoint directory also allows startup, but skips loading the "
                "matching TQ checkpoint and discards these groups and the prompts "
                "that produced them because the dataloader has already moved past "
                "them."
            )

        for group in groups:
            meta = group["meta"]
            staging_keys: list[str] = []
            for tag in meta.tags or []:
                encoded_plan = tag.get(ROUTE_PLAN_TAG)
                if encoded_plan is None:
                    continue
                from nemo_rl.experience.route_plan import decode_route_plan

                staging_keys.extend(
                    decode_route_plan(encoded_plan).cleanup_staging_keys
                )
            if "is_placeholder" not in (meta.fields or []):
                await call_data_plane(
                    self._dp_client,
                    "put_samples",
                    sample_ids=meta.sample_ids,
                    partition_id=meta.partition_id,
                    fields=TensorDict(
                        {"is_placeholder": torch.zeros(meta.size, dtype=torch.bool)},
                        batch_size=[meta.size],
                    ),
                    tags=meta.tags,
                )
                meta = meta.with_fields(["is_placeholder"])
            self.slots.append(ReplaySlot(GroupState.READY_FOR_TRAIN, meta))
            self.start_weight_list.append(group["start_weight"])
            self.end_weight_list.append(group["end_weight"])
            self.target_step_list.append(group["target_step"])
            self._group_ids.append(group["group_id"])
            # Live token-capture reservations retain physical rollout IDs. Once a
            # group is canonical, only stable sample IDs are durable and sufficient
            # for replay ownership; staging cleanup is reconstructed from the route
            # plans stored in canonical row tags.
            self._rollout_ids_list.append(list(meta.sample_ids))
            self._staging_keys_list.append(
                list(dict.fromkeys(staging_keys)) if staging_keys else None
            )

        print(
            f"📦 Restored {len(groups)} replay group(s) from checkpoint",
            flush=True,
        )
        return len(groups)

    def count_for_target_step(self, target_step: int) -> int:
        """Return how many slots are stamped with ``target_step``."""
        return sum(1 for target in self.target_step_list if target == target_step)

    def promote_ready_group(self, *, to_target_step: int) -> Optional[int]:
        """Re-stamp a finished group from a later step so it lands in this one.

        Fills a hole left by a dropped prompt with generation that is already done,
        which is the point: the step closes immediately instead of waiting out a fresh
        rollout. The step it was borrowed from is returned so the caller can repay it,
        and the caller must -- an unrepaid loan is the same hole one step later, carried
        forward until it reaches the last step, which has nobody to borrow from.

        The furthest future step is preferred because it is due last and so has the most
        slack to absorb the repayment. Only ready slots qualify: other slots still await
        rollout or post-processing, so moving its stamp would hand this
        step the same wait it is trying to avoid.

        Promotion can only make a step fresher, never staler. Slots are appended in
        dispatch order and the trainer version never decreases, so a group stamped for a
        later step was generated at a weight version at least as new as the ones already
        in this step.

        Synchronous on purpose. ``remove`` deletes its indices before its own first
        await, so as long as nothing here yields, the index picked below cannot be
        shifted out from under the write by a selection running concurrently.

        Args:
            to_target_step: Training step to re-stamp the borrowed group onto -- the
                step that lost a prompt. Must be at or ahead of the trainer version:
                a group re-stamped onto a step already trained is never selectable
                again and would only be evicted.

        Returns:
            The target step the group was taken from, or None when no later step has a
            ready group to lend.
        """
        lender_idx: Optional[int] = None
        lender_target: Optional[int] = None
        for i, target in enumerate(self.target_step_list):
            if (
                target is None
                or target <= to_target_step
                or self.slots[i].state is not GroupState.READY_FOR_TRAIN
            ):
                continue
            if lender_target is None or target > lender_target:
                lender_idx, lender_target = i, target
        if lender_idx is None:
            return None
        self.target_step_list[lender_idx] = to_target_step
        return lender_target

    def size(self) -> int:
        """Return the number of prompt-group entries currently held."""
        return len(self.slots)

    def __len__(self) -> int:
        return len(self.slots)

    async def _clear_samples_unlocked(
        self, cut: DataPlaneMutationCut, *, sample_ids: list[str]
    ) -> None:
        """Clear rows while the caller owns the provided live mutation cut."""
        cut.require_live()
        await call_data_plane(
            self._dp_client,
            "clear_samples",
            offload_sync=True,
            sample_ids=sample_ids,
            partition_id=self._partition_id,
        )
