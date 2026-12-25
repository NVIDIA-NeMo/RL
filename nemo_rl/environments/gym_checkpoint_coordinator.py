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

"""NeMo RL coordination across independent Gym checkpoint deployments."""

from __future__ import annotations

import asyncio
import json
import os
import time
import warnings
from collections.abc import AsyncIterator, Iterable, Iterator, Mapping
from contextlib import asynccontextmanager, contextmanager
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import ray

from nemo_rl.environments.gym_checkpoint_adapter import (
    GymCheckpointCommitSummary,
    GymCheckpointEpisode,
    GymCheckpointPrepareSummary,
    GymCheckpointUnavailable,
)
from nemo_rl.environments.nemo_gym import NemoGymShardSet
from nemo_rl.experience.failures import FailureClass, classify_rollout_failure
from nemo_rl.telemetry.checkpoint import INSTANCE_ATTR, OPERATION_ATTR
from nemo_rl.telemetry.instrumentation import (
    dispatch_with_trace_context,
    safe_set_span_attributes,
    umbrella_span,
    umbrella_trace_fn,
)
from nemo_rl.telemetry.span_groups import RLSpanGroup

GYM_CHECKPOINT_MANIFEST_FILENAME = "gym_checkpoint.json"
# Capture lineage must include the configured model identity to preserve token masks.
GYM_CHECKPOINT_SCHEMA_VERSION = 3
# Upper bound on how long past a call's deadline RL waits for Gym's reply. Gym
# answers by the deadline once it runs the call, so this only covers the reply
# crossing Ray; a call still unanswered after it was never run.
_MAX_REPLY_GRACE_S = 5.0
# A lost resume leaves its deployment closed until the checkpoint lease expires,
# so a transient failure is retried once. Gym answers a repeated resume
# idempotently.
_RESUME_ATTEMPTS = 2
_RESUME_RETRY_PAUSE_S = 1.0


class GymCheckpointOperationError(RuntimeError):
    """One or more independent Gym deployments failed one operation."""

    def __init__(self, operation: str, failures: Mapping[str, BaseException]) -> None:
        self.operation = operation
        self.failures = dict(failures)
        detail = "; ".join(
            f"{instance}: {type(error).__name__}: {error}"
            for instance, error in sorted(self.failures.items())
        )
        super().__init__(
            f"Gym checkpoint {operation} failed on "
            f"{len(self.failures)} instance(s): {detail}"
        )

    def __reduce__(self):
        # Rebuild from the constructor arguments, not the formatted message, and
        # keep attributes such as notes added after construction.
        return (type(self), (self.operation, self.failures), self.__dict__)


class GymCheckpointNotReady(RuntimeError):
    """Gym participants could not all park before the checkpoint deadline."""

    def __init__(
        self,
        blockers: Mapping[str, Mapping[str, tuple[str, ...]]],
    ) -> None:
        self.blockers = {
            instance: dict(instance_blockers)
            for instance, instance_blockers in blockers.items()
        }
        super().__init__(
            f"Gym checkpoint participants are not ready: {self.blockers!r}"
        )

    def __reduce__(self):
        return (type(self), (self.blockers,), self.__dict__)


def is_transient_gym_checkpoint_failure(error: BaseException) -> bool:
    """Whether a failed Gym checkpoint may succeed if it is simply tried again.

    Participants that could not park in time, calls that went unanswered, and
    actors or control planes that failed a call leave nothing behind: the
    coordinator resumes Gym, and Gym's lease reopens it if that resume is lost
    too. Anything else, such as a malformed reply or an ownership or topology
    mismatch, is a broken invariant that a retry would only hide.
    """
    if isinstance(error, GymCheckpointNotReady):
        return True
    if isinstance(error, GymCheckpointOperationError):
        return bool(error.failures) and all(
            isinstance(failure, GymCheckpointUnavailable)
            or classify_rollout_failure(failure) is FailureClass.INFRA
            for failure in error.failures.values()
        )
    return False


@dataclass(frozen=True)
class GymCheckpointManifest:
    """Durable mapping from Gym actor instances to continued episodes.

    ``restarts`` are the episodes RL still owned that Gym could not capture: a
    restore leaves them out and starts them over from their tasks.
    """

    schema_version: int
    checkpoint_id: str
    instances: dict[str, tuple[GymCheckpointEpisode, ...]]
    staging_keys: dict[str, tuple[str, ...]]
    restarts: dict[str, tuple[GymCheckpointEpisode, ...]]
    # The server names of the Gym participants that committed each instance.
    participants: dict[str, tuple[str, ...]]

    def __post_init__(self) -> None:
        _require_schema_version(self.schema_version)
        if not self.checkpoint_id:
            raise ValueError("Gym checkpoint_id must not be empty")
        if not self.instances:
            raise ValueError(
                "Gym checkpoint manifest must contain at least one instance"
            )
        for instance_id, episodes in self.instances.items():
            if not instance_id:
                raise ValueError("Gym checkpoint instance ID must not be empty")
            episode_keys = [
                (episode.rollout_id, episode.attempt) for episode in episodes
            ]
            if len(episode_keys) != len(set(episode_keys)):
                raise ValueError(
                    "Gym checkpoint instance "
                    f"{instance_id!r} contains duplicate episodes"
                )
        if set(self.staging_keys) != set(self.instances):
            raise ValueError(
                "Gym checkpoint staging-key topology must match its episode topology"
            )
        if set(self.restarts) != set(self.instances):
            raise ValueError(
                "Gym checkpoint restart topology must match its episode topology"
            )
        if set(self.participants) != set(self.instances):
            raise ValueError(
                "Gym checkpoint participant topology must match its episode topology"
            )
        for instance_id, restarts in self.restarts.items():
            if len(tuple(restarts)) != len(set(restarts)):
                raise ValueError(
                    "Gym checkpoint instance "
                    f"{instance_id!r} contains duplicate restarts"
                )
            continued = set(restarts) & set(self.instances[instance_id])
            if continued:
                raise ValueError(
                    "Gym checkpoint instance "
                    f"{instance_id!r} both continues and restarts "
                    f"{sorted(continued)!r}"
                )
        for instance_id, keys in self.staging_keys.items():
            if any(not key for key in keys):
                raise ValueError(
                    "Gym checkpoint instance "
                    f"{instance_id!r} contains an empty staging key"
                )
            # pyrefly widens the tuple ``keys`` to Iterable inside this loop.
            if len(keys) != len(set(keys)):  # pyrefly: ignore[bad-argument-type]
                raise ValueError(
                    "Gym checkpoint instance "
                    f"{instance_id!r} contains duplicate staging keys"
                )

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "checkpoint_id": self.checkpoint_id,
            "instances": {
                instance_id: [asdict(episode) for episode in episodes]
                for instance_id, episodes in sorted(self.instances.items())
            },
            "staging_keys": {
                instance_id: list(keys)
                for instance_id, keys in sorted(self.staging_keys.items())
            },
            "restarts": {
                instance_id: [asdict(episode) for episode in episodes]
                for instance_id, episodes in sorted(self.restarts.items())
            },
            "participants": {
                instance_id: list(names)
                for instance_id, names in sorted(self.participants.items())
            },
        }

    @classmethod
    def from_mapping(cls, raw: Mapping[str, Any]) -> GymCheckpointManifest:
        """Parse a manifest RL wrote; __post_init__ checks what it means."""
        # Validate compatibility before loading any participant's capture state.
        _require_schema_version(raw.get("schema_version"))
        return cls(
            schema_version=raw["schema_version"],
            checkpoint_id=raw["checkpoint_id"],
            instances=_episodes_by_instance(raw["instances"]),
            staging_keys={
                instance_id: tuple(keys)
                for instance_id, keys in raw["staging_keys"].items()
            },
            restarts=_episodes_by_instance(raw["restarts"]),
            participants={
                instance_id: tuple(names)
                for instance_id, names in raw["participants"].items()
            },
        )


def _require_schema_version(version: Any) -> None:
    if version != GYM_CHECKPOINT_SCHEMA_VERSION:
        raise ValueError(
            f"unsupported Gym checkpoint schema version {version!r}: this NeMo RL "
            f"reads version {GYM_CHECKPOINT_SCHEMA_VERSION}. Resume with the NeMo RL/Gym "
            "versions that wrote the checkpoint, or set "
            "rollout_checkpointing.restore_mode=trainer_checkpoint to restart unfinished "
            "episodes from the last trainer checkpoint (with no trainer checkpoint yet, "
            "use a new checkpointing.checkpoint_dir)."
        )


def _episodes_by_instance(
    raw: Mapping[str, list[Mapping[str, Any]]],
) -> dict[str, tuple[GymCheckpointEpisode, ...]]:
    return {
        instance_id: tuple(
            GymCheckpointEpisode(episode["rollout_id"], episode["attempt"])
            for episode in episodes
        )
        for instance_id, episodes in raw.items()
    }


@dataclass(frozen=True)
class GymCheckpointPrepared:
    """What every prepared Gym deployment reported for one checkpoint."""

    # Each instance's episodes a commit must leave out.
    restarts: dict[str, frozenset[GymCheckpointEpisode]]
    # Gym's generation-cut outcome, summed over instances.
    generation_cut_counts: dict[str, int]


@dataclass
class GymCheckpointTimings:
    """Wall seconds one Gym checkpoint spent in each step, filled in as it runs."""

    # Summed per step: only lease renewals repeat.
    seconds: dict[str, float] = field(default_factory=dict)
    # Each instance's reply time to the step's call, for prepare and commit.
    reply_seconds: dict[str, dict[str, float]] = field(default_factory=dict)

    @contextmanager
    def timed(self, step: str) -> Iterator[None]:
        """Add the wall time of the enclosed block to ``step``."""
        started = time.monotonic()
        try:
            yield
        finally:
            self.seconds[step] = self.seconds.get(step, 0.0) + (
                time.monotonic() - started
            )


@dataclass(frozen=True)
class GymCheckpointCommitResult:
    """Outer manifest plus each Gym actor's validated commit summary."""

    manifest: GymCheckpointManifest
    instances: dict[str, GymCheckpointCommitSummary]


def staging_keys_of(
    summary: GymCheckpointCommitSummary, episodes: Iterable[GymCheckpointEpisode]
) -> tuple[str, ...]:
    """Return the staged rows of ``episodes``, the only rows a restore continues.

    Gym attributes each row to the episodes whose records hold it, so a
    generation-cut row needs no parsing and a carried-over row stays while any
    attempt that uses it is kept.
    """
    by_episode = summary.staging_keys_by_episode
    return tuple(
        sorted({key for episode in episodes for key in by_episode.get(episode, ())})
    )


def load_gym_checkpoint_manifest(checkpoint_root: str | Path) -> GymCheckpointManifest:
    """Load and validate the Gym manifest from one committed RL snapshot."""
    manifest_path = Path(checkpoint_root) / GYM_CHECKPOINT_MANIFEST_FILENAME
    raw = json.loads(manifest_path.read_text())
    if not isinstance(raw, Mapping):
        raise ValueError("Gym checkpoint manifest must contain a mapping")
    return GymCheckpointManifest.from_mapping(raw)


def write_gym_checkpoint_manifest(
    checkpoint_root: str | Path,
    manifest: GymCheckpointManifest,
) -> None:
    """Atomically write a Gym manifest inside an unpublished RL snapshot."""
    root = Path(checkpoint_root)
    path = root / GYM_CHECKPOINT_MANIFEST_FILENAME
    tmp_path = path.with_suffix(".json.tmp")
    tmp_path.write_text(json.dumps(manifest.to_dict(), sort_keys=True, indent=2) + "\n")
    os.replace(tmp_path, path)


class GymCheckpointCoordinator:
    """Drive one Gym checkpoint operation across every NeMo-Gym actor."""

    def __init__(
        self,
        shard_set: NemoGymShardSet,
        *,
        control_timeout_s: float,
        prepare_timeout_s: float,
    ) -> None:
        if control_timeout_s <= 0:
            raise ValueError("Gym checkpoint control_timeout_s must be positive")
        self._handles = shard_set.checkpoint_handles
        if not self._handles:
            raise ValueError("Gym checkpoint coordinator requires at least one actor")
        self._control_timeout_s = control_timeout_s
        self._prepare_timeout_s = prepare_timeout_s
        # The latest checkpoint or restore RL started; Gym requires a release
        # to name it.
        self._latest_checkpoint_id: str | None = None

    @property
    def instance_ids(self) -> frozenset[str]:
        return frozenset(self._handles)

    @property
    def control_timeout_s(self) -> float:
        """Maximum wall-clock budget for one coordinated control call but prepare."""
        return self._control_timeout_s

    @property
    def latest_checkpoint_id(self) -> str | None:
        """The latest checkpoint or restore RL started, which a release must name."""
        return self._latest_checkpoint_id

    def _deadline(self) -> float:
        return time.time() + self._control_timeout_s

    async def _collect(
        self,
        operation: str,
        references: Mapping[str, Any],
        *,
        deadline_ts: float,
        reply_seconds: dict[str, float] | None = None,
    ) -> dict[str, Any]:
        """Wait for every actor's reply, but never past the call's deadline.

        Gym enforces ``deadline_ts`` only once it runs the call. An actor whose
        event loop is stuck, or a call Ray never schedules, would otherwise be
        waited on forever. Giving up is safe: a Gym deployment left parked
        reopens by itself when its checkpoint lease expires.

        ``reply_seconds``, when given, receives each answering instance's reply
        time, measured from just after the calls were submitted.
        """
        submitted = time.monotonic()

        async def observed_reply(instance_id: str, reference: Any) -> Any:
            with umbrella_span(
                RLSpanGroup.U_CHECKPOINT_DETAIL, "rl.checkpoint.detail.control.reply"
            ) as span:
                safe_set_span_attributes(
                    span, {OPERATION_ATTR: operation, INSTANCE_ATTR: instance_id}
                )
                result = await reference
            if reply_seconds is not None:
                reply_seconds[instance_id] = time.monotonic() - submitted
            return result

        tasks = {
            instance_id: asyncio.ensure_future(observed_reply(instance_id, reference))
            for instance_id, reference in references.items()
        }
        grace_s = min(self._control_timeout_s, _MAX_REPLY_GRACE_S)
        timeout_s = max(0.0, deadline_ts - time.time()) + grace_s
        try:
            await asyncio.wait(tasks.values(), timeout=timeout_s)
        except BaseException:
            for task in tasks.values():
                task.cancel()
            raise
        results: dict[str, Any] = {}
        failures: dict[str, BaseException] = {}
        for instance_id, task in tasks.items():
            if not task.done():
                task.cancel()
                _cancel_remote(references[instance_id])
                failures[instance_id] = TimeoutError(
                    f"no reply within {timeout_s:.1f}s of the {operation} call"
                )
            elif task.cancelled():
                failures[instance_id] = asyncio.CancelledError()
            elif (error := task.exception()) is not None:
                failures[instance_id] = error
            else:
                results[instance_id] = task.result()
        if failures:
            raise GymCheckpointOperationError(operation, failures)
        return results

    @umbrella_trace_fn(
        RLSpanGroup.U_CHECKPOINT_DETAIL, "rl.checkpoint.detail.coordinator.prepare"
    )
    async def prepare(
        self,
        checkpoint_id: str,
        *,
        reply_seconds: dict[str, float] | None = None,
    ) -> dict[str, GymCheckpointPrepareSummary]:
        self._latest_checkpoint_id = checkpoint_id
        # Parking waits for in-flight agent and environment steps to reach a
        # boundary, which can take far longer than one control call.
        deadline_ts = time.time() + self._prepare_timeout_s
        results = await self._collect(
            "prepare",
            {
                instance_id: dispatch_with_trace_context(
                    handle.checkpoint_prepare,
                    checkpoint_id,
                    deadline_ts=deadline_ts,
                )
                for instance_id, handle in self._handles.items()
            },
            deadline_ts=deadline_ts,
            reply_seconds=reply_seconds,
        )
        summaries = {instance_id: result for instance_id, result in results.items()}
        blockers = {
            instance_id: summary.blockers
            for instance_id, summary in summaries.items()
            if not summary.prepared
        }
        if blockers:
            raise GymCheckpointNotReady(blockers)
        return summaries

    @umbrella_trace_fn(
        RLSpanGroup.U_CHECKPOINT_DETAIL, "rl.checkpoint.detail.coordinator.renew"
    )
    async def renew(self, checkpoint_id: str) -> None:
        deadline_ts = self._deadline()
        await self._collect(
            "renew",
            {
                instance_id: dispatch_with_trace_context(
                    handle.checkpoint_renew,
                    checkpoint_id,
                    deadline_ts=deadline_ts,
                )
                for instance_id, handle in self._handles.items()
            },
            deadline_ts=deadline_ts,
        )

    async def restart_only_servers(self) -> dict[str, list[str]]:
        """Return each instance's Gym participants whose rollouts start over after a crash."""
        deadline_ts = self._deadline()
        return await self._collect(
            "status",
            {
                instance_id: handle.checkpoint_restart_only_servers.remote()
                for instance_id, handle in self._handles.items()
            },
            deadline_ts=deadline_ts,
        )

    def _validate_inventory(
        self,
        episodes_by_instance: Mapping[str, tuple[GymCheckpointEpisode, ...]],
    ) -> dict[str, tuple[GymCheckpointEpisode, ...]]:
        actual = set(episodes_by_instance)
        expected = set(self._handles)
        if actual != expected:
            raise ValueError(
                "Gym checkpoint inventory does not match the live actor topology: "
                f"missing={sorted(expected - actual)!r}, "
                f"unknown={sorted(actual - expected)!r}"
            )
        return {
            instance_id: tuple(episodes_by_instance[instance_id])
            for instance_id in self._handles
        }

    @umbrella_trace_fn(
        RLSpanGroup.U_CHECKPOINT_DETAIL, "rl.checkpoint.detail.coordinator.commit"
    )
    async def commit(
        self,
        checkpoint_id: str,
        checkpoint_root: str | Path,
        episodes_by_instance: Mapping[str, tuple[GymCheckpointEpisode, ...]],
        *,
        restarts: Mapping[str, tuple[GymCheckpointEpisode, ...]],
        reply_seconds: dict[str, float] | None = None,
    ) -> GymCheckpointCommitResult:
        """Save ``episodes_by_instance`` and record ``restarts`` as starting over.

        Gym refuses a commit whose scope names an episode it reported as a
        restart, so the two must not overlap.
        """
        inventory = self._validate_inventory(episodes_by_instance)
        restarted = self._validate_inventory(restarts)
        deadline_ts = self._deadline()
        summaries: dict[str, GymCheckpointCommitSummary] = await self._collect(
            "commit",
            {
                instance_id: dispatch_with_trace_context(
                    self._handles[instance_id].checkpoint_commit,
                    checkpoint_id,
                    str(checkpoint_root),
                    episodes,
                    deadline_ts=deadline_ts,
                )
                for instance_id, episodes in inventory.items()
            },
            deadline_ts=deadline_ts,
            reply_seconds=reply_seconds,
        )
        # The adapter already checked every participant's export against the
        # episodes requested here.
        manifest = GymCheckpointManifest(
            schema_version=GYM_CHECKPOINT_SCHEMA_VERSION,
            checkpoint_id=checkpoint_id,
            instances={
                instance_id: summary.exported_episodes
                for instance_id, summary in summaries.items()
            },
            # Gym's model participant reports the rows of every candidate in
            # scope, including one whose reply was already on the wire. Only
            # saved episodes are restored; RL's ledger owns the rest once sealed.
            staging_keys={
                instance_id: staging_keys_of(summary, summary.exported_episodes)
                for instance_id, summary in summaries.items()
            },
            restarts=restarted,
            participants={
                instance_id: summary.participants
                for instance_id, summary in summaries.items()
            },
        )
        await asyncio.to_thread(
            write_gym_checkpoint_manifest,
            checkpoint_root,
            manifest,
        )
        return GymCheckpointCommitResult(
            manifest=manifest,
            instances=summaries,
        )

    @umbrella_trace_fn(
        RLSpanGroup.U_CHECKPOINT_DETAIL, "rl.checkpoint.detail.coordinator.retire"
    )
    async def retire(
        self,
        checkpoint_id: str,
        episodes_by_instance: Mapping[str, tuple[GymCheckpointEpisode, ...]],
    ) -> None:
        """Retire selected physical attempts from every Gym deployment."""
        inventory = self._validate_inventory(episodes_by_instance)
        deadline_ts = self._deadline()
        await self._collect(
            "retire",
            {
                instance_id: dispatch_with_trace_context(
                    self._handles[instance_id].checkpoint_retire,
                    checkpoint_id,
                    episodes,
                    deadline_ts=deadline_ts,
                )
                for instance_id, episodes in inventory.items()
            },
            deadline_ts=deadline_ts,
        )

    @umbrella_trace_fn(
        RLSpanGroup.U_CHECKPOINT_DETAIL, "rl.checkpoint.detail.coordinator.forget"
    )
    async def forget(
        self,
        checkpoint_id: str,
        episodes_by_instance: Mapping[str, tuple[GymCheckpointEpisode, ...]],
    ) -> None:
        """Let Gym stop refusing these rollouts: RL will never send them again.

        One call per deployment with anything to forget, naming each rollout once.
        """
        unknown = set(episodes_by_instance) - set(self._handles)
        if unknown:
            raise ValueError(
                "Gym forget names instances outside the live actor topology: "
                f"unknown={sorted(unknown)!r}"
            )
        deadline_ts = self._deadline()
        await self._collect(
            "forget",
            {
                instance_id: dispatch_with_trace_context(
                    self._handles[instance_id].checkpoint_forget,
                    checkpoint_id,
                    tuple(sorted({episode.rollout_id for episode in episodes})),
                    deadline_ts=deadline_ts,
                )
                for instance_id, episodes in episodes_by_instance.items()
                if episodes
            },
            deadline_ts=deadline_ts,
        )

    async def release(
        self, checkpoint_id: str, kept: Iterable[str]
    ) -> dict[str, dict[str, str]]:
        """Tell every deployment which Gym checkpoints RL may still restore.

        Each deployment deletes external state, such as sandbox snapshots, that
        only other checkpoints use. ``checkpoint_id`` is the
        ``latest_checkpoint_id`` read when ``kept`` was decided: a deployment
        refuses the release as stale once it committed a later checkpoint,
        which ``kept`` cannot name.

        Returns:
            Gym's failure message by participant, for each deployment where a
            participant's release failed.
        """
        kept_ids = tuple(sorted(set(kept)))
        deadline_ts = self._deadline()
        results = await self._collect(
            "release",
            {
                instance_id: handle.checkpoint_release.remote(
                    checkpoint_id,
                    kept_ids,
                    deadline_ts=deadline_ts,
                )
                for instance_id, handle in self._handles.items()
            },
            deadline_ts=deadline_ts,
        )
        return {
            instance_id: failures
            for instance_id, failures in results.items()
            if failures
        }

    async def retire_restored(
        self,
        restore_id: str,
        manifest: GymCheckpointManifest,
    ) -> None:
        """Retire the replacement attempts installed by a successful restore."""
        await self.retire(
            restore_id,
            {
                instance_id: tuple(episode.next_attempt() for episode in episodes)
                for instance_id, episodes in manifest.instances.items()
            },
        )

    @umbrella_trace_fn(
        RLSpanGroup.U_CHECKPOINT_DETAIL, "rl.checkpoint.detail.coordinator.restore"
    )
    async def restore(
        self,
        restore_id: str,
        checkpoint_root: str | Path,
        manifest: GymCheckpointManifest,
    ) -> None:
        inventory = self._validate_inventory(manifest.instances)
        self._latest_checkpoint_id = restore_id
        deadline_ts = self._deadline()
        try:
            await self._collect(
                "restore",
                {
                    instance_id: dispatch_with_trace_context(
                        self._handles[instance_id].checkpoint_restore,
                        restore_id,
                        str(checkpoint_root),
                        episodes,
                        participants=manifest.participants[instance_id],
                        source_checkpoint_id=manifest.checkpoint_id,
                        deadline_ts=deadline_ts,
                    )
                    for instance_id, episodes in inventory.items()
                },
                deadline_ts=deadline_ts,
            )
        except GymCheckpointOperationError as error:
            # Gym makes one deployment's restore atomic. RL must extend that
            # guarantee across independent Gym actors. Retire replacement
            # attempts on every actor before reopening them: a failed Ray reply
            # or actor-local validation error is an uncertain outcome, so the
            # remote restore may have succeeded before the failure reached this
            # coordinator.
            await self._discard_restore(restore_id, manifest, error)
            raise

    async def _discard_restore(
        self,
        restore_id: str,
        manifest: GymCheckpointManifest,
        error: BaseException,
    ) -> None:
        """Retire the restored attempts, then reopen Gym, noting failures on ``error``."""
        try:
            await self.retire_restored(restore_id, manifest)
        except Exception as cleanup_error:
            error.add_note(
                "Gym retire of restored attempts also failed: "
                f"{type(cleanup_error).__name__}: {cleanup_error}"
            )
        try:
            await self.resume(restore_id)
        except Exception as cleanup_error:
            error.add_note(
                "Gym restore cleanup also failed: "
                f"{type(cleanup_error).__name__}: {cleanup_error}"
            )

    @asynccontextmanager
    async def restored(
        self,
        restore_id: str,
        checkpoint_root: str | Path,
        manifest: GymCheckpointManifest,
    ) -> AsyncIterator[None]:
        """Restore every deployment for the body, then always reopen it once.

        A failed restore cleans up and reopens Gym itself. A body that fails
        could not take over the restored attempts, so they are retired before
        Gym reopens and never continue.
        """
        await self.restore(restore_id, checkpoint_root, manifest)
        try:
            yield
        except BaseException as error:
            await self._discard_restore(restore_id, manifest, error)
            raise
        else:
            await self.resume(restore_id)

    @umbrella_trace_fn(
        RLSpanGroup.U_CHECKPOINT_DETAIL, "rl.checkpoint.detail.coordinator.resume"
    )
    async def resume(self, checkpoint_id: str) -> None:
        """Reopen every deployment, retrying the ones a transient failure left closed."""
        handles = dict(self._handles)
        for attempt in range(1, _RESUME_ATTEMPTS + 1):
            deadline_ts = self._deadline()
            try:
                await self._collect(
                    "resume",
                    {
                        instance_id: dispatch_with_trace_context(
                            handle.checkpoint_resume,
                            checkpoint_id,
                            deadline_ts=deadline_ts,
                        )
                        for instance_id, handle in handles.items()
                    },
                    deadline_ts=deadline_ts,
                )
                return
            except GymCheckpointOperationError as error:
                if (
                    attempt == _RESUME_ATTEMPTS
                    or not is_transient_gym_checkpoint_failure(error)
                ):
                    raise
                handles = {
                    instance_id: self._handles[instance_id]
                    for instance_id in error.failures
                }
            await asyncio.sleep(_RESUME_RETRY_PAUSE_S)

    async def _renew_until_stopped(
        self,
        checkpoint_id: str,
        stop: asyncio.Event,
        timings: GymCheckpointTimings,
    ) -> None:
        """Keep a prepared Gym deployment parked during a slow outer save."""
        interval_s = max(0.01, min(self._control_timeout_s / 3.0, 10.0))
        while True:
            try:
                await asyncio.wait_for(stop.wait(), timeout=interval_s)
            except TimeoutError:
                with timings.timed("renew"):
                    await self.renew(checkpoint_id)
            else:
                return

    @asynccontextmanager
    async def prepared(
        self,
        checkpoint_id: str,
        *,
        timings: GymCheckpointTimings | None = None,
    ) -> AsyncIterator[GymCheckpointPrepared]:
        """Prepare every deployment, renew its lease, and always release it.

        Yields each instance's restarts, the episodes a commit must leave out,
        and Gym's generation-cut counts. ``timings``, when given, receives the
        prepare, renew and resume times and each instance's prepare reply time.
        Gym resumes when the body exits, before the caller publishes, so new
        rollouts wait only for Gym's own commit. Once the body succeeded every
        commit is written and resume only reopens admission: a resume that
        still fails is reported, not raised, since Gym's lease reopens that
        deployment on its own and the checkpoint stays valid.
        """
        timings = timings if timings is not None else GymCheckpointTimings()
        try:
            with timings.timed("prepare"):
                summaries = await self.prepare(
                    checkpoint_id,
                    reply_seconds=timings.reply_seconds.setdefault("prepare", {}),
                )
            # A prepare may use most of its original deadline. Refresh once before
            # the outer controller begins disk I/O, then keep the lease alive.
            with timings.timed("renew"):
                await self.renew(checkpoint_id)
            stop = asyncio.Event()
            renew_task = asyncio.create_task(
                self._renew_until_stopped(checkpoint_id, stop, timings)
            )
            body_error: BaseException | None = None
            try:
                generation_cut_counts: dict[str, int] = {}
                for summary in summaries.values():
                    for name, count in summary.generation_cut_counts.items():
                        generation_cut_counts[name] = (
                            generation_cut_counts.get(name, 0) + count
                        )
                yield GymCheckpointPrepared(
                    restarts={
                        instance_id: frozenset(summary.restarts)
                        for instance_id, summary in summaries.items()
                    },
                    generation_cut_counts=generation_cut_counts,
                )
            except BaseException as error:
                body_error = error
                raise
            finally:
                stop.set()
                (renew_result,) = await asyncio.gather(
                    renew_task,
                    return_exceptions=True,
                )
                if isinstance(renew_result, BaseException):
                    if body_error is None:
                        raise renew_result
                    body_error.add_note(
                        "Gym checkpoint lease renewal also failed: "
                        f"{type(renew_result).__name__}: {renew_result}"
                    )
        except BaseException as error:
            try:
                with timings.timed("resume"):
                    await self.resume(checkpoint_id)
            except Exception as resume_error:
                error.add_note(
                    "Gym checkpoint cleanup also failed: "
                    f"{type(resume_error).__name__}: {resume_error}"
                )
            raise
        else:
            try:
                with timings.timed("resume"):
                    await self.resume(checkpoint_id)
            except GymCheckpointOperationError as error:
                warnings.warn(
                    f"Gym checkpoint {checkpoint_id!r} is saved, but resume failed on "
                    f"{sorted(error.failures)!r}; those deployments stay closed until "
                    f"their lease expires: {error}",
                    stacklevel=2,
                )


def _cancel_remote(reference: Any) -> None:
    """Ask Ray to stop a control call RL stopped waiting for; best effort."""
    if not isinstance(reference, ray.ObjectRef):
        return
    try:
        ray.cancel(reference)
    except Exception:
        # The lease still reopens Gym; a failed cancel only leaves the call queued.
        pass
