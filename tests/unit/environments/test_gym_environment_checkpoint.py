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

"""Gym's environment checkpoint: retire, prepare, commit, drain, validate and restore checks."""

from __future__ import annotations

import asyncio
import json
import os
import shutil
import time
import warnings
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from nemo_rl.algorithms.async_utils.replay_buffer import (
    DataPlaneCheckpointBarrier,
    DataPlaneMutationCut,
)
from nemo_rl.environments.checkpointing import build_environment_checkpoint
from nemo_rl.environments.checkpointing import nemo_gym as gym_checkpointing
from nemo_rl.environments.checkpointing.interfaces import NoEnvironmentCheckpoint
from nemo_rl.environments.checkpointing.nemo_gym import (
    GymEnvironmentCheckpoint,
    ObsoleteGenerationCutRows,
    _summarize_gym_episodes,
)
from nemo_rl.environments.gym_checkpoint_adapter import (
    GymCheckpointEpisode,
)
from nemo_rl.environments.gym_checkpoint_coordinator import (
    GYM_CHECKPOINT_MANIFEST_FILENAME,
    GymCheckpointCommitResult,
    GymCheckpointCoordinator,
    GymCheckpointNotReady,
    GymCheckpointTimings,
    load_gym_checkpoint_manifest,
)
from nemo_rl.experience.rollout_manager import (
    RequestDeadlineRegistry,
    _Deadline,
)
from nemo_rl.experience.rollout_recovery import (
    PromptGroupRecoveryRecord,
    RecoveryTargetLevel,
    RolloutRecoveryLedger,
)
from tests.unit.environments.gym_checkpoint_fakes import (
    FakeGymActor,
    deadline_pausing_manager,
    gym_coordinator,
    gym_environment_checkpoint,
    snapshot_commit,
)

_ASYNC_TEST_TIMEOUT_S = 10.0


def test_turn_restore_rejects_anonymous_capture_lineage_before_installing_state(
    tmp_path: Path,
) -> None:
    """A pre-identity Gym manifest must fail before any actor receives restore."""
    actor = FakeGymActor()
    gym = gym_environment_checkpoint(gym_coordinator(actor))
    (tmp_path / "gym_checkpoint.json").write_text(
        json.dumps(
            {
                "schema_version": 2,
                "checkpoint_id": "save-1",
                "instances": {
                    "tools/replica-0": [{"rollout_id": "old-rollout", "attempt": 0}]
                },
                "staging_keys": {"tools/replica-0": ["old-rollout/call"]},
                "restarts": {"tools/replica-0": []},
                "participants": {"tools/replica-0": ["agent", "policy"]},
            }
        )
    )

    async def exercise() -> None:
        with pytest.raises(
            ValueError,
            match="schema version 2.*restore_mode=trainer_checkpoint",
        ):
            async with gym.restored(tmp_path):
                pytest.fail("pre-identity capture state was accepted")

    asyncio.run(exercise())
    assert actor.operations() == []


def test_turn_checkpoint_drains_on_wire_reply_before_tq_cut(tmp_path: Path) -> None:
    async def exercise() -> None:
        ledger = RolloutRecoveryLedger()
        barrier = DataPlaneCheckpointBarrier()
        async with barrier.mutation() as cut:
            group = _dispatched_turn_group(ledger, cut, generations=1)

        actor = FakeGymActor(exported_episodes=())
        gym = gym_environment_checkpoint(gym_coordinator(actor), ledger)

        async def complete_on_wire_reply() -> None:
            while "commit" not in actor.operations():
                await asyncio.sleep(0)
            async with barrier.mutation("sibling_seals") as cut:
                ledger.mark_sibling_sealed(
                    cut,
                    group.group_id,
                    generation_index=0,
                    gate_rollout_id=group.gate_rollout_id(0),
                    receipt={
                        "capture_key": group.gate_rollout_id(0),
                        "manifest": [{"staging_key": "on-wire/call-0"}],
                    },
                    reward=1.0,
                    mask_sample=False,
                )

        completion = asyncio.create_task(complete_on_wire_reply())
        async with gym.snapshot(tmp_path, checkpoint_id="save-1") as snapshot:
            assert snapshot is not None
            assert snapshot.commit.manifest.instances == {"tools/replica-0": ()}
            async with barrier.checkpoint() as cut:
                await snapshot.check_against_cut(cut, frozenset())
                assert ledger.expected_staging_keys() == {"on-wire/call-0"}
                actor.mark("tq-cut")
        await asyncio.wait_for(completion, _ASYNC_TEST_TIMEOUT_S)

        assert actor.operations() == ["prepare", "renew", "commit", "tq-cut", "resume"]
        (commit_call,) = [call for call in actor.calls if call[0] == "commit"]
        assert commit_call[1] == (
            "save-1",
            str(tmp_path),
            (group.environment_episode(0),),
        )

    asyncio.run(exercise())


def test_completion_callback_can_run_while_gym_commit_is_pending(
    tmp_path: Path,
) -> None:
    async def exercise() -> None:
        ledger = RolloutRecoveryLedger()
        barrier = DataPlaneCheckpointBarrier()
        async with barrier.mutation() as cut:
            group = _dispatched_turn_group(ledger, cut, generations=1)

        actor = FakeGymActor(exported_episodes=(), block_commit=True)
        gym = gym_environment_checkpoint(gym_coordinator(actor), ledger)

        async def checkpoint() -> GymCheckpointCommitResult:
            async with snapshot_commit(
                gym,
                tmp_path,
                checkpoint_id="save-1",
            ) as gym_commit:
                assert gym_commit is not None
                return gym_commit

        checkpoint_task = asyncio.create_task(checkpoint())
        await asyncio.wait_for(
            actor.commit_started.wait(),
            timeout=_ASYNC_TEST_TIMEOUT_S,
        )

        async def complete_rollout() -> None:
            async with barrier.mutation("sibling_seals") as cut:
                ledger.mark_sibling_sealed(
                    cut,
                    group.group_id,
                    generation_index=0,
                    gate_rollout_id=group.gate_rollout_id(0),
                    receipt={
                        "capture_key": group.gate_rollout_id(0),
                        "manifest": [{"staging_key": "on-wire/call-0"}],
                    },
                    reward=1.0,
                    mask_sample=False,
                )

        await asyncio.wait_for(
            complete_rollout(),
            timeout=_ASYNC_TEST_TIMEOUT_S,
        )

        actor.release_commit.set()
        commit = await asyncio.wait_for(
            checkpoint_task,
            timeout=_ASYNC_TEST_TIMEOUT_S,
        )

        assert commit.manifest.instances == {"tools/replica-0": ()}
        assert ledger.expected_staging_keys() == {"on-wire/call-0"}
        assert actor.operations()[-1] == "resume"

    asyncio.run(exercise())


def test_turn_checkpoint_aborts_when_candidate_is_neither_exported_nor_drained(
    tmp_path: Path,
) -> None:
    async def exercise() -> None:
        ledger = RolloutRecoveryLedger()
        async with DataPlaneCheckpointBarrier().mutation() as cut:
            group = _dispatched_turn_group(ledger, cut, generations=1)

        actor = FakeGymActor(exported_episodes=())
        gym = gym_environment_checkpoint(
            gym_coordinator(actor, control_timeout_s=0.01), ledger
        )

        with pytest.raises(TimeoutError, match="neither|classify every candidate"):
            async with snapshot_commit(
                gym,
                tmp_path,
                checkpoint_id="save-1",
            ):
                raise AssertionError("unreachable")

        assert actor.operations()[-1] == "resume"

    asyncio.run(exercise())


def test_turn_checkpoint_fails_fast_on_parked_session_without_an_owner(
    tmp_path: Path,
) -> None:
    """A session Gym parks but cannot export never drains; do not wait for it."""

    async def exercise() -> None:
        ledger = RolloutRecoveryLedger()
        async with DataPlaneCheckpointBarrier().mutation() as cut:
            group = _dispatched_turn_group(ledger, cut, generations=1)

        (stranded,) = ledger.environment_inventory(frozenset({"tools/replica-0"}))[
            "tools/replica-0"
        ]
        actor = FakeGymActor(exported_episodes=(), unowned_live_episodes=(stranded,))
        gym = gym_environment_checkpoint(
            gym_coordinator(actor, control_timeout_s=60.0), ledger
        )

        async def checkpoint() -> None:
            async with snapshot_commit(
                gym,
                tmp_path,
                checkpoint_id="save-1",
            ):
                raise AssertionError("unreachable")

        with pytest.raises(RuntimeError, match="parked agent sessions"):
            await asyncio.wait_for(checkpoint(), timeout=5.0)

        assert actor.operations()[-1] == "resume"

    asyncio.run(exercise())


def _dispatched_turn_group(
    ledger: RolloutRecoveryLedger,
    cut: DataPlaneMutationCut,
    *,
    generations: int = 2,
) -> PromptGroupRecoveryRecord:
    """An admitted turn-level group, dispatched to ``tools/replica-0``."""
    group = ledger.reserve_group(
        cut,
        group_id="batch-7-prompt-0",
        admission_id="batch-7",
        prompt_id="70",
        prompt_payload={"idx": 70, "message_log": []},
        expected_generations=generations,
        target_step=7,
        start_weight_version=7,
        restore_level=RecoveryTargetLevel.TURN,
        admitted=True,
    )
    ledger.mark_group_dispatched(
        cut, group.group_id, environment_instance_id="tools/replica-0"
    )
    return ledger.get_group(group.group_id)


def _gym_episodes(group: PromptGroupRecoveryRecord) -> set[GymCheckpointEpisode]:
    return {
        group.environment_episode(sibling.generation_index)
        for sibling in group.siblings
    }


def test_turn_checkpoint_retires_abandoned_attempts_gym_is_still_running(
    tmp_path: Path,
) -> None:
    """A cancelled group's /run keeps running in Gym; RL must retire it.

    Abandoning drops the attempts from RL's inventory, but nothing stops the
    episodes Gym already admitted. Unretired, Gym exports them at the next
    commit and every checkpoint fails until they finish on their own.
    """

    async def exercise() -> None:
        barrier = DataPlaneCheckpointBarrier()
        ledger = RolloutRecoveryLedger()
        async with barrier.mutation() as cut:
            group = _dispatched_turn_group(ledger, cut)
        abandoned = _gym_episodes(group)
        # The group task was cancelled after Ray accepted its submission.
        async with barrier.mutation() as cut:
            ledger.abandon_unsealed(cut, group.group_id)

        actor = FakeGymActor(live=abandoned)
        gym = gym_environment_checkpoint(gym_coordinator(actor), ledger)

        async with snapshot_commit(
            gym,
            tmp_path,
            checkpoint_id="save-1",
        ) as gym_commit:
            assert gym_commit is not None
            assert gym_commit.manifest.instances == {"tools/replica-0": ()}

        # Retired, then forgotten, while Gym is idle, before prepare parks anything.
        assert actor.operations() == [
            "retire",
            "forget",
            "prepare",
            "renew",
            "commit",
            "resume",
        ]
        assert frozenset(actor.calls[0][1][1]) == frozenset(abandoned)
        assert actor.calls[1][1][1] == tuple(
            sorted(episode.rollout_id for episode in abandoned)
        )
        assert actor.live == set()
        assert ledger.environment_forgets({"tools/replica-0"}) == {
            "tools/replica-0": ()
        }

    asyncio.run(exercise())


def test_turn_checkpoint_retires_each_dropped_attempt_only_once(
    tmp_path: Path,
) -> None:
    """A retired attempt leaves the queue, so the next checkpoint skips it."""

    async def exercise() -> None:
        barrier = DataPlaneCheckpointBarrier()
        ledger = RolloutRecoveryLedger()
        async with barrier.mutation() as cut:
            group = _dispatched_turn_group(ledger, cut)
        async with barrier.mutation() as cut:
            ledger.abandon_unsealed(cut, group.group_id)

        actor = FakeGymActor(live=_gym_episodes(group))
        gym = gym_environment_checkpoint(gym_coordinator(actor), ledger)
        for checkpoint_id in ("save-1", "save-2"):
            (tmp_path / checkpoint_id).mkdir()
            async with snapshot_commit(
                gym,
                tmp_path / checkpoint_id,
                checkpoint_id=checkpoint_id,
            ):
                pass

        assert ledger.environment_retirements({"tools/replica-0"}) == {
            "tools/replica-0": ()
        }
        retires = [call for call in actor.calls if call[0] == "retire"]
        assert [call[1][0] for call in retires] == ["save-1"]

    asyncio.run(exercise())


@pytest.mark.parametrize("forget_failures", [1, 2])
def test_turn_checkpoint_retires_again_and_forgets_a_rollout_gym_refused_to_forget(
    tmp_path: Path, forget_failures: int
) -> None:
    """A refused forget gets the retire again, then the forget, as Gym asks.

    A deployment that still refuses keeps the rollouts queued for the next
    snapshot: a mark costs one entry, so the snapshot itself goes ahead.
    """

    async def exercise() -> None:
        barrier = DataPlaneCheckpointBarrier()
        ledger = RolloutRecoveryLedger()
        async with barrier.mutation() as cut:
            group = _dispatched_turn_group(ledger, cut)
        abandoned = _gym_episodes(group)
        async with barrier.mutation() as cut:
            ledger.abandon_unsealed(cut, group.group_id)

        actor = FakeGymActor(
            live=abandoned,
            forget_errors=(RuntimeError("retire_incomplete"),) * forget_failures,
        )
        gym = gym_environment_checkpoint(gym_coordinator(actor), ledger)

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            async with snapshot_commit(
                gym, tmp_path, checkpoint_id="save-1"
            ) as gym_commit:
                assert gym_commit is not None

        operations = actor.operations()
        assert operations[:4] == ["retire", "forget", "retire", "forget"]
        assert operations[4] == "prepare"
        assert frozenset(actor.calls[2][1][1]) == frozenset(abandoned)
        pending = ledger.environment_forgets({"tools/replica-0"})
        forgot_warnings = [w for w in caught if "could not forget" in str(w.message)]
        if forget_failures == 1:
            assert pending == {"tools/replica-0": ()}
            assert not forgot_warnings
        else:
            assert set(pending["tools/replica-0"]) == abandoned
            assert forgot_warnings

    asyncio.run(exercise())


def test_turn_checkpoint_retires_only_the_abandoned_attempts_of_a_retried_group(
    tmp_path: Path,
) -> None:
    """The retry's fresh attempts stay live and are committed normally."""

    async def exercise() -> None:
        barrier = DataPlaneCheckpointBarrier()
        ledger = RolloutRecoveryLedger()
        async with barrier.mutation() as cut:
            group = _dispatched_turn_group(ledger, cut)
        abandoned = _gym_episodes(group)
        async with barrier.mutation() as cut:
            ledger.abandon_unsealed(cut, group.group_id)
            ledger.prepare_incomplete_retry(cut, group.group_id)
            ledger.mark_group_dispatched(
                cut, group.group_id, environment_instance_id="tools/replica-0"
            )
        replacements = _gym_episodes(ledger.get_group(group.group_id))
        assert replacements.isdisjoint(abandoned)

        actor = FakeGymActor(live=abandoned | replacements)
        gym = gym_environment_checkpoint(gym_coordinator(actor), ledger)

        async with snapshot_commit(
            gym,
            tmp_path,
            checkpoint_id="save-1",
        ) as gym_commit:
            assert gym_commit is not None
            assert set(gym_commit.manifest.instances["tools/replica-0"]) == (
                replacements
            )

        assert actor.calls[0][0] == "retire"
        assert frozenset(actor.calls[0][1][1]) == frozenset(abandoned)
        assert actor.live == replacements

    asyncio.run(exercise())


def test_turn_checkpoint_leaves_gym_restarts_out_and_records_them(
    tmp_path: Path,
) -> None:
    """Gym refuses a commit that names a restart; the snapshot records it instead.

    The restart is still running in Gym, so the drain must not wait for it and
    the cut must accept RL still owning it.
    """

    async def exercise() -> None:
        barrier = DataPlaneCheckpointBarrier()
        ledger = RolloutRecoveryLedger()
        async with barrier.mutation() as cut:
            group = _dispatched_turn_group(ledger, cut)
        saved, restart = sorted(_gym_episodes(group))
        actor = FakeGymActor(live={saved, restart}, restarts=(restart,))
        gym = gym_environment_checkpoint(gym_coordinator(actor), ledger)

        async with gym.snapshot(tmp_path, checkpoint_id="save-1") as snapshot:
            assert snapshot is not None
            async with barrier.checkpoint() as cut:
                await snapshot.check_against_cut(cut, frozenset())

        (commit,) = [call for call in actor.calls if call[0] == "commit"]
        assert commit[1][2] == (saved,)
        manifest = load_gym_checkpoint_manifest(tmp_path)
        assert manifest.instances == {"tools/replica-0": (saved,)}
        assert manifest.restarts == {"tools/replica-0": (restart,)}
        assert actor.operations()[-1] == "resume"

    asyncio.run(exercise())


def test_turn_checkpoint_rejects_missing_gym_staging_key(tmp_path: Path) -> None:
    async def exercise() -> None:
        ledger = RolloutRecoveryLedger()
        barrier = DataPlaneCheckpointBarrier()
        async with barrier.mutation() as cut:
            group = _dispatched_turn_group(ledger, cut, generations=1)

        episode = group.environment_episode(0)
        actor = FakeGymActor(staging_keys_by_episode={episode: ("missing-call-row",)})
        # TQ holds no staging rows, so the one Gym references is missing.
        gym = gym_environment_checkpoint(gym_coordinator(actor), ledger)

        with pytest.raises(RuntimeError, match="staging rows missing"):
            async with gym.snapshot(tmp_path, checkpoint_id="save-1") as snapshot:
                assert snapshot is not None
                async with barrier.checkpoint() as cut:
                    await snapshot.check_against_cut(cut, frozenset())

        assert actor.operations()[-1] == "resume"

    asyncio.run(exercise())


def test_turn_checkpoint_commits_owned_gym_episode_before_tq_cut(
    tmp_path: Path,
) -> None:
    async def exercise() -> None:
        ledger = RolloutRecoveryLedger()
        async with DataPlaneCheckpointBarrier().mutation() as cut:
            group = _dispatched_turn_group(ledger, cut, generations=1)

        actor = FakeGymActor()
        gym = gym_environment_checkpoint(gym_coordinator(actor), ledger)

        async with snapshot_commit(
            gym,
            tmp_path,
            checkpoint_id="save-1",
        ):
            async with DataPlaneCheckpointBarrier().checkpoint():
                actor.mark("tq-cut")

        assert actor.operations() == ["prepare", "renew", "commit", "tq-cut", "resume"]
        (commit_call,) = [call for call in actor.calls if call[0] == "commit"]
        assert commit_call[1] == (
            "save-1",
            str(tmp_path),
            (group.environment_episode(0),),
        )

    asyncio.run(exercise())


class _FlushRecordingGeneration:
    def __init__(self, actor: FakeGymActor, *, error=None) -> None:
        self.actor = actor
        self.error = error
        self.flushes: list[tuple[int, float | None]] = []

    def flush_obsolete_generation_cut_rows(self, epoch, *, timeout_s=None):
        self.flushes.append((epoch, timeout_s))
        self.actor.mark("generation-flush")
        if self.error is not None:
            raise self.error
        return True


def test_prefix_checkpoint_deletes_obsolete_cut_rows_before_gym_prepares(
    tmp_path: Path,
) -> None:
    async def exercise() -> None:
        ledger = RolloutRecoveryLedger()
        async with DataPlaneCheckpointBarrier().mutation() as cut:
            group = _dispatched_turn_group(ledger, cut, generations=1)

        actor = FakeGymActor()
        generation = _FlushRecordingGeneration(actor)
        gym = gym_environment_checkpoint(
            gym_coordinator(actor),
            ledger,
            obsolete_cut_rows=ObsoleteGenerationCutRows(generation, 17.0),
        )

        async with snapshot_commit(gym, tmp_path, checkpoint_id="save-prefix-1"):
            async with DataPlaneCheckpointBarrier().checkpoint():
                actor.mark("tq-cut")

        # Rows retired before Gym freezes its inventory go first; nothing holds
        # terminal writes while Gym is parked or TQ is saved.
        assert actor.operations() == [
            "generation-flush",
            "prepare",
            "renew",
            "commit",
            "tq-cut",
            "resume",
        ]
        (commit_call,) = [call for call in actor.calls if call[0] == "commit"]
        assert commit_call[1] == (
            "save-prefix-1",
            str(tmp_path),
            (group.environment_episode(0),),
        )
        async with snapshot_commit(gym, tmp_path, checkpoint_id="save-prefix-2"):
            pass
        # Each snapshot numbers its flush, so a worker can skip a late one.
        assert generation.flushes == [(1, 17.0), (2, 17.0)]

    asyncio.run(exercise())


def test_prefix_snapshot_metrics_report_the_cut_outcome(
    tmp_path: Path,
) -> None:
    """A prefix snapshot logs Gym's cut counts."""

    async def exercise() -> dict[str, float]:
        ledger = RolloutRecoveryLedger()
        async with DataPlaneCheckpointBarrier().mutation() as cut:
            _dispatched_turn_group(ledger, cut, generations=1)

        actor = FakeGymActor(
            generation_cut_counts={"cut": 3, "cut_failed": 1, "cut_skipped": 2}
        )
        gym = gym_environment_checkpoint(
            gym_coordinator(actor),
            ledger,
            obsolete_cut_rows=ObsoleteGenerationCutRows(
                _FlushRecordingGeneration(actor), None
            ),
        )
        async with gym.snapshot(tmp_path, checkpoint_id="save-1") as snapshot:
            assert snapshot is not None
        return snapshot.metrics()

    metrics = asyncio.run(exercise())

    assert metrics["generation_cut_calls"] == 3.0
    assert metrics["generation_cut_failed_calls"] == 1.0
    assert metrics["generation_cut_skipped_calls"] == 2.0


def test_turn_snapshot_metrics_leave_out_generation_cuts(tmp_path: Path) -> None:
    async def exercise() -> dict[str, float]:
        ledger = RolloutRecoveryLedger()
        async with DataPlaneCheckpointBarrier().mutation() as cut:
            _dispatched_turn_group(ledger, cut, generations=1)
        gym = gym_environment_checkpoint(gym_coordinator(FakeGymActor()), ledger)
        async with gym.snapshot(tmp_path, checkpoint_id="save-1") as snapshot:
            assert snapshot is not None
        return snapshot.metrics()

    metrics = asyncio.run(exercise())

    assert not any(name.startswith("generation_") for name in metrics)


def test_prefix_snapshot_sums_cut_counts_over_gym_instances(tmp_path: Path) -> None:
    async def exercise() -> dict[str, float]:
        gym = gym_environment_checkpoint(
            gym_coordinator(
                FakeGymActor(
                    generation_cut_counts={"cut": 2, "cut_failed": 1, "cut_skipped": 0}
                ),
                FakeGymActor(
                    generation_cut_counts={"cut": 1, "cut_failed": 0, "cut_skipped": 3}
                ),
            ),
            RolloutRecoveryLedger(),
        )
        async with gym.snapshot(tmp_path, checkpoint_id="save-1") as snapshot:
            assert snapshot is not None
        return snapshot.metrics()

    metrics = asyncio.run(exercise())

    assert metrics["generation_cut_calls"] == 3.0
    assert metrics["generation_cut_failed_calls"] == 1.0
    assert metrics["generation_cut_skipped_calls"] == 3.0


_SLOW_FLUSH_S = 0.5


class _SlowFlushGeneration(_FlushRecordingGeneration):
    def flush_obsolete_generation_cut_rows(self, epoch, *, timeout_s=None):
        time.sleep(_SLOW_FLUSH_S)
        return super().flush_obsolete_generation_cut_rows(epoch, timeout_s=timeout_s)


def test_snapshot_times_gym_steps_and_leaves_row_deletion_out_of_parked_time(
    tmp_path: Path,
) -> None:
    """Gym still accepts rollouts while the obsolete cut rows are deleted."""

    async def exercise() -> dict[str, float]:
        actor = FakeGymActor()
        gym = gym_environment_checkpoint(
            gym_coordinator(actor, FakeGymActor()),
            RolloutRecoveryLedger(),
            obsolete_cut_rows=ObsoleteGenerationCutRows(
                _SlowFlushGeneration(actor), None
            ),
        )
        async with gym.snapshot(tmp_path, checkpoint_id="save-1") as snapshot:
            assert snapshot is not None
        assert snapshot.paused_seconds == snapshot.metrics()["gym_parked_seconds"]
        return snapshot.metrics()

    metrics = asyncio.run(exercise())

    assert metrics["obsolete_cut_rows_delete_seconds"] >= _SLOW_FLUSH_S
    assert metrics["gym_parked_seconds"] < _SLOW_FLUSH_S
    for step in ("retire", "prepare", "renew", "commit", "reply_drain", "resume"):
        assert 0 < metrics[f"gym_{step}_seconds"] <= metrics["gym_parked_seconds"]
    for operation in ("prepare", "commit"):
        assert (
            0
            < metrics[f"gym_{operation}_median_reply_seconds"]
            <= metrics[f"gym_{operation}_slowest_reply_seconds"]
            <= metrics[f"gym_{operation}_seconds"]
        )


class _SlowGymActor(FakeGymActor):
    """Answers each control operation after ``delays[operation]`` seconds."""

    def __init__(self, delays: dict[str, float], **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.delays = delays

    async def _record(self, operation, args, kwargs) -> None:
        await super()._record(operation, args, kwargs)
        await asyncio.sleep(self.delays.get(operation, 0.0))


def test_slowest_and_median_reply_name_one_slow_instance(tmp_path: Path) -> None:
    """Three instances: the median is the typical one, the slowest the outlier."""
    actors = [
        _SlowGymActor({"prepare": 0.0, "commit": 0.0}),
        _SlowGymActor({"prepare": 0.1, "commit": 0.05}),
        _SlowGymActor({"prepare": 0.4, "commit": 0.25}),
    ]

    async def exercise() -> dict[str, float]:
        gym = gym_environment_checkpoint(gym_coordinator(*actors))
        async with gym.snapshot(tmp_path, checkpoint_id="save-1") as snapshot:
            assert snapshot is not None
        return snapshot.metrics()

    metrics = asyncio.run(exercise())

    # Lower bounds and orderings only: a loaded runner can only add time.
    assert metrics["gym_prepare_median_reply_seconds"] >= 0.1
    assert metrics["gym_prepare_slowest_reply_seconds"] >= 0.4
    assert metrics["gym_commit_median_reply_seconds"] >= 0.05
    assert metrics["gym_commit_slowest_reply_seconds"] >= 0.25
    for operation in ("prepare", "commit"):
        assert (
            metrics[f"gym_{operation}_median_reply_seconds"]
            < metrics[f"gym_{operation}_slowest_reply_seconds"]
        )
    assert (
        metrics["gym_prepare_slowest_reply_seconds"]
        > metrics["gym_commit_slowest_reply_seconds"]
    )


def test_every_lease_renewal_is_summed() -> None:
    """The initial renewal and each background one all add to ``renew``."""
    delay_s = 0.03
    actor = _SlowGymActor({"renew": delay_s})
    # Renewal interval is control_timeout_s / 3 = 0.1s.
    coordinator = gym_coordinator(actor, control_timeout_s=0.3)
    timings = GymCheckpointTimings()

    async def exercise() -> None:
        async with coordinator.prepared("save-1", timings=timings):
            await asyncio.sleep(0.45)

    asyncio.run(exercise())

    renewals = actor.operations().count("renew")
    assert renewals >= 3
    assert timings.seconds["renew"] >= 0.9 * renewals * delay_s


def test_waiting_for_the_admission_gate_counts_as_parked(tmp_path: Path) -> None:
    """New rollouts queue from the moment the gate is requested, not acquired."""
    hold_s = 0.3

    async def exercise() -> float:
        gym = gym_environment_checkpoint(gym_coordinator(FakeGymActor()))
        entered = asyncio.Event()

        async def in_flight_dispatch() -> None:
            async with gym.admission_gate.mutation():
                entered.set()
                await asyncio.sleep(hold_s)

        dispatch = asyncio.create_task(in_flight_dispatch())
        await entered.wait()
        async with gym.snapshot(tmp_path, checkpoint_id="save-1") as snapshot:
            assert snapshot is not None
        await dispatch
        return snapshot.paused_seconds

    assert asyncio.run(exercise()) >= 0.9 * hold_s


def test_failed_cut_row_flush_fails_the_snapshot_before_gym_prepares(
    tmp_path: Path,
) -> None:
    """A worker may still be clearing, and TQ must not clear while it saves."""
    actor = FakeGymActor()
    flush_error = RuntimeError("flush timed out on worker 1")
    gym = gym_environment_checkpoint(
        gym_coordinator(actor),
        RolloutRecoveryLedger(),
        obsolete_cut_rows=ObsoleteGenerationCutRows(
            _FlushRecordingGeneration(actor, error=flush_error), 17.0
        ),
    )

    async def exercise() -> None:
        async with gym.snapshot(tmp_path, checkpoint_id="save-prefix-1"):
            raise AssertionError("the snapshot must not run")

    with pytest.raises(RuntimeError) as error:
        asyncio.run(exercise())
    assert error.value is flush_error
    assert actor.operations() == ["generation-flush"]


class TestGymCheckpointPausesRolloutDeadlines:
    """Parked rollouts cannot progress, so a checkpoint must not use up their budget."""

    def test_a_parked_rollout_outlives_a_checkpoint_longer_than_its_budget(
        self, tmp_path: Path
    ) -> None:
        registry = RequestDeadlineRegistry()
        gym = gym_environment_checkpoint(
            gym_coordinator(FakeGymActor(exported_episodes=())),
            manager=deadline_pausing_manager(registry),
        )

        async def exercise() -> None:
            entered = asyncio.Event()
            checkpoint_done = asyncio.Event()

            async def parked_rollout() -> None:
                async with _Deadline(0.2, "NeMo-Gym prompt group", registry=registry):
                    entered.set()
                    await checkpoint_done.wait()
                    await asyncio.sleep(0.05)

            rollout = asyncio.create_task(parked_rollout())
            await entered.wait()
            async with snapshot_commit(gym, tmp_path, checkpoint_id="save-1"):
                assert registry.suspended
                # Twice the rollout's whole budget.
                await asyncio.sleep(0.4)
            checkpoint_done.set()
            # Raises RolloutTimeout if the checkpoint was charged to the rollout.
            await rollout
            assert not registry.suspended

        asyncio.run(exercise())

    def test_ending_a_checkpoint_keeps_a_generation_stand_down_pause(
        self, tmp_path: Path
    ) -> None:
        registry = RequestDeadlineRegistry()
        gym = gym_environment_checkpoint(
            gym_coordinator(FakeGymActor(exported_episodes=())),
            manager=deadline_pausing_manager(registry),
        )

        async def exercise() -> None:
            # The colocated engine is training; its own pause must outlast ours.
            registry.suspend()
            async with snapshot_commit(gym, tmp_path, checkpoint_id="save-1"):
                pass
            assert registry.suspended
            registry.resume()
            assert not registry.suspended

        asyncio.run(exercise())

    def test_a_checkpoint_that_cannot_park_releases_its_pause(
        self, tmp_path: Path
    ) -> None:
        registry = RequestDeadlineRegistry()
        gym = gym_environment_checkpoint(
            gym_coordinator(FakeGymActor(prepared=False)),
            manager=deadline_pausing_manager(registry),
        )

        async def exercise() -> None:
            with pytest.raises(GymCheckpointNotReady):
                async with snapshot_commit(gym, tmp_path, checkpoint_id="save-1"):
                    raise AssertionError("unreachable")
            assert not registry.suspended

        asyncio.run(exercise())


class TestDrainScalesWithPendingRepliesNotTheLedger:
    """The drain waits on a few on-wire replies; its cost must not track every rollout.

    At hundreds of thousands of live rollouts, rescanning the whole ledger on
    each check blocks the event loop that delivers the very replies it waits
    for, with every rollout parked behind the checkpoint.
    """

    @staticmethod
    async def _dispatched_groups(
        ledger: RolloutRecoveryLedger,
        barrier: DataPlaneCheckpointBarrier,
        count: int,
    ) -> list[PromptGroupRecoveryRecord]:
        groups = []
        async with barrier.mutation() as cut:
            for index in range(count):
                group = ledger.reserve_group(
                    cut,
                    group_id=f"batch-7-prompt-{index}",
                    admission_id="batch-7",
                    prompt_id=str(index),
                    prompt_payload={"idx": index, "message_log": []},
                    expected_generations=1,
                    target_step=7,
                    start_weight_version=7,
                    restore_level=RecoveryTargetLevel.TURN,
                    admitted=True,
                )
                ledger.mark_group_dispatched(
                    cut, group.group_id, environment_instance_id="tools/replica-0"
                )
                groups.append(ledger.get_group(group.group_id))
        return groups

    @staticmethod
    async def _drain_setup(
        tmp_path: Path,
        *,
        rollouts: int,
        on_wire: int,
        control_timeout_s: float = 5.0,
    ) -> SimpleNamespace:
        """Commit a cut in which Gym exported all but the first ``on_wire`` episodes."""
        ledger = RolloutRecoveryLedger()
        barrier = DataPlaneCheckpointBarrier()
        groups = await TestDrainScalesWithPendingRepliesNotTheLedger._dispatched_groups(
            ledger, barrier, rollouts
        )
        episodes = [group.environment_episode(0) for group in groups]
        coordinator = gym_coordinator(
            FakeGymActor(exported_episodes=tuple(episodes[on_wire:])),
            control_timeout_s=control_timeout_s,
        )
        candidates = {"tools/replica-0": tuple(episodes)}
        commit = await coordinator.commit(
            "save-1", tmp_path, candidates, restarts={"tools/replica-0": ()}
        )
        gym = gym_environment_checkpoint(coordinator, ledger)
        return SimpleNamespace(
            ledger=ledger,
            barrier=barrier,
            groups=groups,
            drain=lambda: gym._drain_non_exported_candidates(candidates, commit),
        )

    @staticmethod
    async def _resolve(setup: SimpleNamespace, index: int, how: str) -> None:
        group = setup.groups[index]
        async with setup.barrier.mutation("sibling_seals") as cut:
            if how == "sealed":
                setup.ledger.mark_sibling_sealed(
                    cut,
                    group.group_id,
                    generation_index=0,
                    gate_rollout_id=group.gate_rollout_id(0),
                    receipt=None,
                    reward=1.0,
                    mask_sample=False,
                )
            else:
                setup.ledger.abandon_unsealed(cut, group.group_id)

    def test_waiting_never_rescans_every_rollout(self, tmp_path: Path) -> None:
        async def exercise() -> None:
            setup = await self._drain_setup(tmp_path, rollouts=50, on_wire=1)
            scans = 0
            full_scan = setup.ledger.environment_inventory

            def counting_scan(instance_ids):
                nonlocal scans
                scans += 1
                return full_scan(instance_ids)

            setup.ledger.environment_inventory = counting_scan
            drain = asyncio.create_task(setup.drain())
            # Long enough for a 50 ms poll to have rescanned several times.
            await asyncio.sleep(0.3)
            await self._resolve(setup, 0, "sealed")
            await asyncio.wait_for(drain, timeout=5.0)

            assert scans == 0

        asyncio.run(exercise())

    @pytest.mark.parametrize("how", ["sealed", "abandoned"])
    def test_it_returns_once_the_last_reply_resolves(
        self, tmp_path: Path, how: str
    ) -> None:
        async def exercise() -> None:
            setup = await self._drain_setup(tmp_path, rollouts=3, on_wire=2)
            drain = asyncio.create_task(setup.drain())
            await asyncio.sleep(0.1)
            await self._resolve(setup, 0, how)
            # Several polls' worth, so an early return would have happened.
            await asyncio.sleep(0.2)
            assert not drain.done(), "one on-wire reply is still outstanding"

            await self._resolve(setup, 1, how)
            await asyncio.wait_for(drain, timeout=1.0)

        asyncio.run(exercise())

    def test_a_timeout_names_the_unresolved_replies(self, tmp_path: Path) -> None:
        async def exercise() -> None:
            setup = await self._drain_setup(
                tmp_path, rollouts=2, on_wire=2, control_timeout_s=0.05
            )
            with pytest.raises(TimeoutError, match=r"tools/replica-0: 2 episode\(s\)"):
                await setup.drain()

        asyncio.run(exercise())

    def test_the_summary_counts_every_episode_but_names_only_a_few(self) -> None:
        episodes = [
            GymCheckpointEpisode(f"rollout-{index:02d}", 0) for index in range(12)
        ]

        summary = _summarize_gym_episodes(
            {"tools/replica-1": episodes, "tools/replica-0": ()}
        )

        assert summary.startswith("tools/replica-1: 12 episode(s), e.g. ")
        assert "rollout-04" in summary and "rollout-05" not in summary
        assert summary.endswith(" and 7 more")
        assert "replica-0" not in summary
        assert _summarize_gym_episodes({"tools/replica-0": ()}) == "none"


class TestARowDroppedDuringACheckpointDoesNotFailIt:
    """A broken stream can drop rows while Gym is prepared; the checkpoint must hold.

    The drop marks the rows abandoned at once, but only the next checkpoint
    retires them, so Gym still holds and exports them. Restore requires the
    saved Gym manifest to equal RL's inventory, so the saved checkpoint must
    leave the dropped episodes out, and they stay queued for that retire.
    """

    @staticmethod
    async def _drop(
        ledger: RolloutRecoveryLedger,
        barrier: DataPlaneCheckpointBarrier,
        group_id: str,
        generation_indices: list[int],
    ) -> None:
        # What _replace_unreturned_rows records before the rows are re-sent.
        async with barrier.mutation() as cut:
            ledger.replace_dropped_dispatch(
                cut, group_id, generation_indices=generation_indices
            )

    @staticmethod
    async def _save(
        gym: Any,
        barrier: DataPlaneCheckpointBarrier,
        tmp_path: Path,
        tq_staging_keys: frozenset[str] = frozenset(),
    ) -> None:
        async with gym.snapshot(tmp_path, checkpoint_id="save-1") as snapshot:
            assert snapshot is not None
            async with barrier.checkpoint() as cut:
                await snapshot.check_against_cut(cut, tq_staging_keys)

    @staticmethod
    def _assert_restorable(
        gym: Any,
        coordinator: GymCheckpointCoordinator,
        tmp_path: Path,
        *,
        kept: set[GymCheckpointEpisode],
    ) -> None:
        saved = load_gym_checkpoint_manifest(tmp_path).instances
        assert saved == gym.inventory()
        assert set(saved["tools/replica-0"]) == kept

    def test_a_drop_after_the_pre_prepare_retire(self, tmp_path: Path) -> None:
        """Gym exports the dropped row it still holds, outside RL's candidates."""

        async def exercise() -> None:
            barrier = DataPlaneCheckpointBarrier()
            ledger = RolloutRecoveryLedger()
            async with barrier.mutation() as cut:
                group = _dispatched_turn_group(ledger, cut)
            row_0, row_1 = (group.environment_episode(index) for index in (0, 1))

            coordinator = gym_coordinator(
                FakeGymActor(
                    live={row_0, row_1},
                    while_prepared=lambda: self._drop(
                        ledger, barrier, group.group_id, [1]
                    ),
                )
            )
            gym = gym_environment_checkpoint(coordinator, ledger)

            await asyncio.wait_for(
                self._save(gym, barrier, tmp_path), _ASYNC_TEST_TIMEOUT_S
            )

            self._assert_restorable(gym, coordinator, tmp_path, kept={row_0})
            assert ledger.environment_retirements({"tools/replica-0"}) == {
                "tools/replica-0": (row_1,)
            }

        asyncio.run(exercise())

    def test_a_drop_while_the_commit_drains(self, tmp_path: Path) -> None:
        """A failed on-wire reply ends the stream, dropping a row Gym exported."""

        async def exercise() -> None:
            barrier = DataPlaneCheckpointBarrier()
            ledger = RolloutRecoveryLedger()
            async with barrier.mutation() as cut:
                group = _dispatched_turn_group(ledger, cut)
            row_0, row_1 = (group.environment_episode(index) for index in (0, 1))
            # Row 0 is parked in Gym and exported; row 1's reply is on the wire.
            actor = FakeGymActor(live={row_0})
            coordinator = gym_coordinator(actor)
            gym = gym_environment_checkpoint(coordinator, ledger)

            async def fail_the_on_wire_reply() -> None:
                while "commit" not in actor.operations():
                    await asyncio.sleep(0)
                await self._drop(ledger, barrier, group.group_id, [0, 1])

            failing = asyncio.create_task(fail_the_on_wire_reply())
            await asyncio.wait_for(
                self._save(gym, barrier, tmp_path), _ASYNC_TEST_TIMEOUT_S
            )
            await asyncio.wait_for(failing, _ASYNC_TEST_TIMEOUT_S)

            self._assert_restorable(gym, coordinator, tmp_path, kept=set())
            assert ledger.environment_retirements({"tools/replica-0"}) == {
                "tools/replica-0": tuple(sorted((row_0, row_1)))
            }

        asyncio.run(exercise())

    def test_a_dropped_episode_takes_its_staging_keys_with_it(
        self, tmp_path: Path
    ) -> None:
        """The cut needs, and the saved manifest keeps, only the kept episodes' rows."""

        async def exercise() -> None:
            barrier = DataPlaneCheckpointBarrier()
            ledger = RolloutRecoveryLedger()
            async with barrier.mutation() as cut:
                group = _dispatched_turn_group(ledger, cut)
            row_0, row_1 = (group.environment_episode(index) for index in (0, 1))
            key_0 = f"{row_0.rollout_id}/call-0"
            key_1 = f"{row_1.rollout_id}/call-0"
            coordinator = gym_coordinator(
                FakeGymActor(
                    live={row_0, row_1},
                    while_prepared=lambda: self._drop(
                        ledger, barrier, group.group_id, [1]
                    ),
                    staging_keys_by_episode={row_0: (key_0,), row_1: (key_1,)},
                )
            )

            gym = gym_environment_checkpoint(coordinator, ledger)

            # The dropped row's staging is gone by the time the cut looks.
            await asyncio.wait_for(
                self._save(gym, barrier, tmp_path, frozenset({key_0})),
                _ASYNC_TEST_TIMEOUT_S,
            )

            saved = load_gym_checkpoint_manifest(tmp_path)
            assert set(saved.instances["tools/replica-0"]) == {row_0}
            assert saved.staging_keys == {"tools/replica-0": (key_0,)}

        asyncio.run(exercise())

    def test_the_tq_capture_expects_only_the_kept_episodes_rows(
        self, tmp_path: Path
    ) -> None:
        """The TQ capture must not expect the rows of an episode RL dropped."""

        async def exercise() -> None:
            barrier = DataPlaneCheckpointBarrier()
            ledger = RolloutRecoveryLedger()
            async with barrier.mutation() as cut:
                group = _dispatched_turn_group(ledger, cut)
            row_0, row_1 = (group.environment_episode(index) for index in (0, 1))
            key_0 = f"{row_0.rollout_id}/call-0"
            key_1 = f"{row_1.rollout_id}/call-0"
            coordinator = gym_coordinator(
                FakeGymActor(
                    live={row_0, row_1},
                    while_prepared=lambda: self._drop(
                        ledger, barrier, group.group_id, [1]
                    ),
                    staging_keys_by_episode={row_0: (key_0,), row_1: (key_1,)},
                )
            )

            gym = gym_environment_checkpoint(coordinator, ledger)

            async def save() -> frozenset[str]:
                async with gym.snapshot(tmp_path, checkpoint_id="save-1") as snapshot:
                    assert snapshot is not None
                    async with barrier.checkpoint() as cut:
                        return await snapshot.check_against_cut(cut, frozenset({key_0}))

            kept = await asyncio.wait_for(save(), _ASYNC_TEST_TIMEOUT_S)

            # The dropped row's staging is gone; expecting it would fail the cut.
            assert kept == {key_0}

        asyncio.run(exercise())

    def test_only_a_queued_drop_may_differ_from_the_saved_manifest(
        self, tmp_path: Path
    ) -> None:
        """An exported episode RL dropped without queuing a retire still fails."""

        async def exercise() -> None:
            barrier = DataPlaneCheckpointBarrier()
            ledger = RolloutRecoveryLedger()
            async with barrier.mutation() as cut:
                group = _dispatched_turn_group(ledger, cut)
            row_0, row_1 = (group.environment_episode(index) for index in (0, 1))
            coordinator = gym_coordinator(FakeGymActor(live={row_0, row_1}))
            gym = gym_environment_checkpoint(coordinator, ledger)

            async with gym.snapshot(tmp_path, checkpoint_id="save-1") as snapshot:
                assert snapshot is not None
                await self._drop(ledger, barrier, group.group_id, [0])
                # Take the drop off the retire queue, as if RL never queued it.
                ledger.mark_environment_retired({"tools/replica-0": [row_0]})
                async with barrier.checkpoint() as cut:
                    with pytest.raises(RuntimeError, match="ownership changed"):
                        await snapshot.check_against_cut(cut, frozenset())

        asyncio.run(exercise())


def _restart_only_check(
    restart_only_servers: tuple[str, ...], *, allowed: bool
) -> tuple[Any, FakeGymActor]:
    actor = FakeGymActor(restart_only_servers=restart_only_servers)
    gym = gym_environment_checkpoint(
        gym_coordinator(actor), allow_restart_only_servers=allowed
    )
    return gym, actor


def test_turn_recovery_refuses_a_restart_only_gym_server_by_default() -> None:
    """Its rollouts would start over after a crash without anyone being told."""
    gym, actor = _restart_only_check(("tools_resources",), allowed=False)

    with pytest.raises(ValueError, match="restart-only Gym servers") as raised:
        asyncio.run(gym.check_startup())

    assert "tools/replica-0" in str(raised.value)
    assert "tools_resources" in str(raised.value)
    assert "allow_restart_only_gym_servers=true" in str(raised.value)
    assert actor.operations() == ["status"]


def test_an_allowed_restart_only_gym_server_is_named_in_a_warning() -> None:
    gym, _ = _restart_only_check(("tools_agent",), allowed=True)

    with pytest.warns(UserWarning, match="start over after a crash.*tools_agent"):
        asyncio.run(gym.check_startup())


def test_allowing_restart_only_gym_servers_warns_when_there_are_none() -> None:
    gym, _ = _restart_only_check((), allowed=True)

    with pytest.warns(UserWarning, match="no Gym server is restart-only"):
        asyncio.run(gym.check_startup())


def test_no_restart_only_gym_server_and_no_opt_in_passes_silently() -> None:
    gym, _ = _restart_only_check((), allowed=False)

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        asyncio.run(gym.check_startup())


async def _commit_gym_snapshot(
    gym: GymEnvironmentCheckpoint, snapshot_dir: Path, checkpoint_id: str
) -> None:
    """Commit one Gym checkpoint whose manifest lands in ``snapshot_dir``."""
    snapshot_dir.mkdir()
    async with snapshot_commit(gym, snapshot_dir, checkpoint_id=checkpoint_id):
        pass


def test_release_keeps_the_gym_checkpoint_of_every_snapshot_still_on_disk(
    tmp_path: Path,
) -> None:
    """A pruned snapshot's checkpoint is left out, so Gym deletes its sandbox snapshots."""
    actor = FakeGymActor(exported_episodes=())
    gym = gym_environment_checkpoint(gym_coordinator(actor))
    kept, pruned, without_gym = (
        tmp_path / name for name in ("kept", "pruned", "without-gym")
    )

    async def exercise() -> None:
        await _commit_gym_snapshot(gym, pruned, "save-1")
        await _commit_gym_snapshot(gym, kept, "save-2")
        # A snapshot taken while Gym held nothing has no Gym manifest.
        without_gym.mkdir()
        await gym.release([kept, without_gym])
        await gym.wait_released()

    asyncio.run(asyncio.wait_for(exercise(), _ASYNC_TEST_TIMEOUT_S))

    assert actor.calls[-1][:2] == ("release", ("save-2", ("save-2",)))


def test_release_leaves_out_a_snapshot_whose_gym_manifest_is_invalid(
    tmp_path: Path,
) -> None:
    """A restore from that snapshot fails too, so it must not block every later release."""
    actor = FakeGymActor(exported_episodes=())
    gym = gym_environment_checkpoint(gym_coordinator(actor))
    kept, corrupt, later = (tmp_path / name for name in ("kept", "corrupt", "later"))

    async def exercise() -> None:
        await _commit_gym_snapshot(gym, kept, "save-1")
        corrupt.mkdir()
        (corrupt / GYM_CHECKPOINT_MANIFEST_FILENAME).write_text("{")
        with pytest.warns(UserWarning, match="invalid Gym manifest") as warned:
            await gym.release([kept, corrupt])
        assert str(corrupt) in str(warned[0].message)
        await _commit_gym_snapshot(gym, later, "save-2")
        # The invalid manifest is not read or reported again.
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            await gym.release([kept, corrupt, later])
            await gym.wait_released()

    asyncio.run(asyncio.wait_for(exercise(), _ASYNC_TEST_TIMEOUT_S))

    assert [call[1][1] for call in actor.calls if call[0] == "release"] == [
        ("save-1",),
        ("save-1", "save-2"),
    ]


def test_release_is_skipped_when_a_kept_snapshots_gym_manifest_cannot_be_read(
    tmp_path: Path,
) -> None:
    """The read may succeed later; leaving that checkpoint out would delete state RL can restore."""
    actor = FakeGymActor(exported_episodes=())
    gym = gym_environment_checkpoint(gym_coordinator(actor))
    unreadable = tmp_path / "unreadable"

    async def exercise() -> None:
        await _commit_gym_snapshot(gym, tmp_path / "save-1", "save-1")
        # Reading a directory raises IsADirectoryError, an OSError.
        (unreadable / GYM_CHECKPOINT_MANIFEST_FILENAME).mkdir(parents=True)
        with pytest.warns(UserWarning, match="Skipping the Gym checkpoint release"):
            await gym.release([tmp_path / "save-1", unreadable])

    asyncio.run(asyncio.wait_for(exercise(), _ASYNC_TEST_TIMEOUT_S))

    assert "release" not in actor.operations()


@pytest.mark.parametrize("failure", ["participant", "actor"])
def test_a_failed_release_warns_and_never_raises(tmp_path: Path, failure: str) -> None:
    """Gym keeps what a failed release left and deletes it at the next one."""
    actor = FakeGymActor(
        exported_episodes=(),
        release_failures=(
            {"sandboxes": "snapshot in use"} if failure == "participant" else None
        ),
        hang=frozenset({"release"}) if failure == "actor" else frozenset(),
    )
    gym = gym_environment_checkpoint(gym_coordinator(actor, control_timeout_s=0.5))

    async def exercise() -> None:
        await _commit_gym_snapshot(gym, tmp_path / "save-1", "save-1")
        with pytest.warns(UserWarning, match="the next release retries"):
            await gym.release([tmp_path / "save-1"])
            await gym.wait_released()

    asyncio.run(asyncio.wait_for(exercise(), _ASYNC_TEST_TIMEOUT_S))


def test_release_reads_each_snapshots_gym_manifest_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A run that keeps many checkpoints must not re-read every manifest at every release."""
    actor = FakeGymActor(exported_episodes=())
    gym = gym_environment_checkpoint(gym_coordinator(actor))
    read: list[str] = []
    load = gym_checkpointing.load_gym_checkpoint_manifest

    def recording_load(snapshot_dir: Path) -> Any:
        read.append(snapshot_dir.name)
        return load(snapshot_dir)

    monkeypatch.setattr(
        gym_checkpointing, "load_gym_checkpoint_manifest", recording_load
    )
    first, second, third = (tmp_path / name for name in ("first", "second", "third"))

    async def exercise() -> list[tuple[str, ...]]:
        await _commit_gym_snapshot(gym, first, "save-1")
        await _commit_gym_snapshot(gym, second, "save-2")
        await gym.release([first, second])
        await _commit_gym_snapshot(gym, third, "save-3")
        # The first snapshot was pruned.
        await gym.release([second, third])
        # The second snapshot's directory now holds another checkpoint.
        manifest = second / GYM_CHECKPOINT_MANIFEST_FILENAME
        mtime_ns = manifest.stat().st_mtime_ns
        shutil.rmtree(second)
        await _commit_gym_snapshot(gym, second, "save-4")
        # Coarse file timestamps can repeat within a test; a later write's do not.
        os.utime(manifest, ns=(mtime_ns + 10**9, mtime_ns + 10**9))
        await gym.release([second, third])
        await gym.wait_released()
        return [call[1][1] for call in actor.calls if call[0] == "release"]

    kept = asyncio.run(asyncio.wait_for(exercise(), _ASYNC_TEST_TIMEOUT_S))

    assert kept == [
        ("save-1", "save-2"),
        ("save-2", "save-3"),
        ("save-3", "save-4"),
    ]
    assert read == ["first", "second", "third", "second"]


def test_release_sends_nothing_before_this_run_starts_a_gym_checkpoint() -> None:
    """A release must name a checkpoint, and Gym holds none of this run's yet."""
    actor = FakeGymActor()
    gym = gym_environment_checkpoint(gym_coordinator(actor))

    async def exercise() -> None:
        await gym.release([])
        await gym.wait_released()

    asyncio.run(asyncio.wait_for(exercise(), _ASYNC_TEST_TIMEOUT_S))

    assert actor.calls == []


def test_release_names_the_checkpoint_it_kept_not_one_started_after(
    tmp_path: Path,
) -> None:
    """Gym gets the release after the save lock is released, and a newer checkpoint
    is not in kept: naming it would delete its sandbox snapshots before it is published.
    Named by the older one, the release is refused as stale."""
    actor = FakeGymActor(exported_episodes=())
    coordinator = gym_coordinator(actor)
    gym = gym_environment_checkpoint(coordinator)

    async def exercise() -> None:
        await _commit_gym_snapshot(gym, tmp_path / "save-1", "save-1")
        await gym.release([tmp_path / "save-1"])
        # The next checkpoint starts before the release reaches Gym.
        await coordinator.prepare("save-2")
        await gym.wait_released()

    asyncio.run(asyncio.wait_for(exercise(), _ASYNC_TEST_TIMEOUT_S))

    assert [call[1] for call in actor.calls if call[0] == "release"] == [
        ("save-1", ("save-1",))
    ]


def test_the_next_snapshot_waits_for_a_release_still_deleting(tmp_path: Path) -> None:
    """Gym holds each participant's control lock while it deletes, so a prepare
    would queue behind the deletes with new rollouts already stopped."""
    actor = FakeGymActor(exported_episodes=(), block_release=True)
    gym = gym_environment_checkpoint(gym_coordinator(actor))
    assert actor.release_started is not None and actor.finish_release is not None

    async def exercise() -> None:
        await _commit_gym_snapshot(gym, tmp_path / "save-1", "save-1")
        await gym.release([tmp_path / "save-1"])
        await actor.release_started.wait()
        snapshot = asyncio.create_task(
            _commit_gym_snapshot(gym, tmp_path / "save-2", "save-2")
        )
        await asyncio.sleep(0.05)
        actor.mark("deletes still running")
        actor.finish_release.set()
        await snapshot

    asyncio.run(asyncio.wait_for(exercise(), _ASYNC_TEST_TIMEOUT_S))

    operations = actor.operations()
    release = operations.index("release")
    assert operations[release : release + 4] == [
        "release",
        "deletes still running",
        "release finished",
        "prepare",
    ]


def test_a_snapshot_reports_how_long_the_previous_release_took(tmp_path: Path) -> None:
    actor = FakeGymActor(exported_episodes=(), block_release=True)
    gym = gym_environment_checkpoint(gym_coordinator(actor))
    assert actor.release_started is not None and actor.finish_release is not None

    async def snapshot_release_seconds(name: str) -> float:
        (tmp_path / name).mkdir()
        async with gym.snapshot(tmp_path / name, checkpoint_id=name) as snapshot:
            assert snapshot is not None
        return snapshot.metrics()["gym_release_seconds"]

    async def exercise() -> list[float]:
        before_any = await snapshot_release_seconds("save-1")
        await gym.release([tmp_path / "save-1"])
        await actor.release_started.wait()
        await asyncio.sleep(0.2)
        actor.finish_release.set()
        return [before_any, await snapshot_release_seconds("save-2")]

    before_any, after_release = asyncio.run(
        asyncio.wait_for(exercise(), _ASYNC_TEST_TIMEOUT_S)
    )

    assert before_any == 0.0
    assert after_release >= 0.2


class _GateRecordingManager:
    def __init__(self) -> None:
        self.recovery_ledger = RolloutRecoveryLedger()
        self.gates: list[Any] = []

    def set_rollout_dispatch_admission_gate(self, gate: Any) -> None:
        self.gates.append(gate)


def _builder_config(*, turn: bool, prefix: bool = False) -> SimpleNamespace:
    return SimpleNamespace(
        rollout_recovery=SimpleNamespace(
            turn_checkpointing_enabled=turn or prefix,
            generation_prefix_cuts_enabled=prefix,
            gym_prepare_timeout_s=30.0,
            allow_restart_only_gym_servers=True,
        ),
        token_capture=SimpleNamespace(
            staging_partition="rollout_staging", control_timeout_s=5.0
        ),
    )


def test_build_fences_the_generation_workers_for_prefix_recovery() -> None:
    generation = object()

    built = build_environment_checkpoint(
        _builder_config(turn=False, prefix=True),  # type: ignore[arg-type]
        env_handles={"nemo_gym": FakeGymActor()},
        rollout_manager=_GateRecordingManager(),  # type: ignore[arg-type]
        generation=generation,
    )

    assert isinstance(built, GymEnvironmentCheckpoint)
    assert built._obsolete_cut_rows == ObsoleteGenerationCutRows(generation, 5.0)


def test_build_refuses_prefix_recovery_without_a_generation_handle() -> None:
    with pytest.raises(ValueError, match="needs the generation handle"):
        build_environment_checkpoint(
            _builder_config(turn=False, prefix=True),  # type: ignore[arg-type]
            env_handles={"nemo_gym": FakeGymActor()},
            rollout_manager=_GateRecordingManager(),  # type: ignore[arg-type]
        )


def test_build_keeps_no_environment_state_without_turn_recovery() -> None:
    manager = _GateRecordingManager()

    built = build_environment_checkpoint(
        _builder_config(turn=False),  # type: ignore[arg-type]
        env_handles={"nemo_gym": FakeGymActor()},
        rollout_manager=manager,  # type: ignore[arg-type]
    )

    assert isinstance(built, NoEnvironmentCheckpoint)
    assert manager.gates == []


def test_build_wires_gym_for_turn_recovery() -> None:
    """Gym closes dispatch through the gate it installs."""
    manager = _GateRecordingManager()

    built = build_environment_checkpoint(
        _builder_config(turn=True),  # type: ignore[arg-type]
        env_handles={"nemo_gym": FakeGymActor()},
        rollout_manager=manager,  # type: ignore[arg-type]
    )

    assert isinstance(built, GymEnvironmentCheckpoint)
    assert built.holds_rollout_state
    assert manager.gates == [built.admission_gate]
    assert built._ledger is manager.recovery_ledger
    assert built._allow_restart_only_servers is True
    assert built._obsolete_cut_rows is None
