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

"""Unit tests for TQReplayBuffer (plain SC-process buffer + TQ proxy)."""

from __future__ import annotations

import asyncio
import io
import threading
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import AsyncMock, MagicMock

import pytest
import torch
from wandb import Table

import nemo_rl.algorithms.async_utils.replay_buffer as _replay_buffer_module
from nemo_rl.algorithms.async_utils.replay_buffer import (
    REPLAY_BUFFER_METADATA_SCHEMA_VERSION,
    REPLAY_BUFFER_METADATA_STORAGE,
    CheckpointMutationKind,
    DataPlaneCheckpointBarrier,
    GroupState,
    TQReplayBuffer,
    replay_manifest_digest,
)
from nemo_rl.algorithms.async_utils.staleness_sampler import (
    InOrderSampler,
    ReadyFirstSampler,
    WindowedSampler,
)
from nemo_rl.algorithms.grpo import GRPOConfig
from nemo_rl.algorithms.single_controller import SingleControllerActor
from nemo_rl.algorithms.single_controller_utils.advantage_stage import (
    AdvantageComputer,
    AdvantageRequest,
)
from nemo_rl.algorithms.single_controller_utils.masking_stats import (
    new_masking_stats_accumulator,
    reduce_masking_stats,
)
from nemo_rl.algorithms.single_controller_utils.rollout_stats import (
    merge_stats_accumulator,
)
from nemo_rl.data_plane import KVBatchMeta
from nemo_rl.data_plane.schema import GROUP_ID_TAG, ROLLOUT_METRICS, ROUTE_PLAN_TAG
from nemo_rl.distributed.batched_data_dict import BatchedDataDict
from nemo_rl.experience.interfaces import Completion, PromptGroupRecord
from nemo_rl.experience.rollout_manager import AsyncNemoGymRolloutImpl
from nemo_rl.experience.route_plan import (
    ROUTE_PLAN_SCHEMA_VERSION,
    RouteAssemblyPlan,
    RouteSpan,
    encode_route_plan,
)
from tests.unit.single_controller.test_advantage_stage import (
    _config,
    _RecordingEstimator,
    _RowStore,
)
from tests.unit.single_controller.test_logical_advantage import _batch as _logical_batch

# Each record yields _N_GENS training rows.
_N_GENS = 2


async def _run_prep_pumps(ctrl, *, finalizer=False):
    """Exercise the controller's real pump supervision with a trainer waiting for EOF."""
    ctrl._environment_checkpoint = AsyncMock()
    ctrl._weight_synchronizer = MagicMock(is_stale=False)
    if not finalizer:
        ctrl._rollout_manager = MagicMock()
        ctrl._trainer_version = 0
        ctrl._train_steps = 0
        ctrl._algo_cfg = SimpleNamespace()
        ctrl._master_config = SimpleNamespace()
        ctrl._sampler = MagicMock()
    ctrl._algo_cfg.val_at_start = False
    ctrl._rollout_restorer = SimpleNamespace(restore=AsyncMock(return_value=False))
    ctrl._trainer_warmup_kwargs = None
    ctrl._trainer_warmup_task = None
    ctrl._gen = MagicMock()
    ctrl._master_config.rollout_checkpointing = SimpleNamespace(
        telemetry_interval_s=None, snapshot_attempt_interval_s=None
    )
    ctrl._master_config.rollout_recovery = SimpleNamespace(
        turn_checkpointing_enabled=False
    )
    ctrl._gen_fleet = None
    ctrl._engine_supervisor = None
    ctrl._finalizer_actors = []
    ctrl._storage_units = []
    ctrl._train_data_dump = None
    ctrl._logger = MagicMock()
    ctrl._finish_pending_save = AsyncMock()
    ctrl._checkpointer = MagicMock()
    ctrl._rollout_snapshots = AsyncMock()
    ctrl._train_pump = ctrl._rollout_exhausted.wait
    ctrl._stall_watchdog_pump = asyncio.Event().wait
    await ctrl._run_pumps()


def _stub_record_to_train_batch(
    record: PromptGroupRecord,
    *,
    pad_value_dict: Any,
    include_message_violation_fields: bool,
    per_token_multimodal_fields: tuple[str, ...] = (),
    policy_failure_kinds: Any,
) -> BatchedDataDict[Any]:
    del (
        record,
        pad_value_dict,
        include_message_violation_fields,
        per_token_multimodal_fields,
        policy_failure_kinds,
    )
    return BatchedDataDict[Any](
        {
            "input_ids": torch.ones((_N_GENS, 3), dtype=torch.long),
            "input_lengths": torch.full((_N_GENS,), 3, dtype=torch.long),
            "total_reward": torch.zeros(_N_GENS, dtype=torch.float32),
            "is_placeholder": torch.zeros(_N_GENS, dtype=torch.bool),
        }
    )


@pytest.fixture(autouse=True)
def _patch_converter(monkeypatch):
    """Bypass the real ``record_to_train_batch`` so tests can use empty records."""
    monkeypatch.setattr(
        _replay_buffer_module,
        "record_to_train_batch",
        _stub_record_to_train_batch,
    )


class FakeDataPlaneClient:
    """Sync in-memory DataPlaneClient stub used by TQReplayBuffer tests."""

    def __init__(self, partition_id: str = "rollout_data") -> None:
        self._partition_id = partition_id
        self._rows: dict[str, dict[str, Any]] = {}
        self.put_calls: list[dict[str, Any]] = []
        self.clear_calls: list[list[str]] = []
        self.clear_thread_ids: list[int] = []
        self.get_calls: list[dict[str, Any]] = []

    def put_samples(
        self,
        sample_ids: list[str],
        partition_id: str,
        fields: Any = None,
        tags: list[dict[str, Any]] | None = None,
    ) -> KVBatchMeta:
        assert partition_id == self._partition_id
        self.put_calls.append(
            {
                "sample_ids": list(sample_ids),
                "fields": fields,
                "tags": [dict(t) for t in tags] if tags is not None else None,
            }
        )
        for i, sid in enumerate(sample_ids):
            self._rows[sid] = {
                "tag": dict(tags[i]) if tags is not None else {},
            }
        return KVBatchMeta(
            partition_id=partition_id,
            task_name=None,
            sample_ids=list(sample_ids),
            fields=None,
            tags=[dict(t) for t in tags] if tags is not None else None,
        )

    def clear_samples(self, sample_ids: list[str] | None, partition_id: str) -> None:
        assert partition_id == self._partition_id
        self.clear_thread_ids.append(threading.get_ident())
        ids = list(sample_ids) if sample_ids is not None else list(self._rows)
        self.clear_calls.append(list(ids))
        for sid in ids:
            self._rows.pop(sid, None)

    def list_sample_ids(self, partition_id: str) -> list[str]:
        assert partition_id == self._partition_id
        return sorted(self._rows)

    def get_samples(
        self,
        sample_ids: list[str],
        partition_id: str,
        select_fields: list[str] | None = None,
    ) -> dict[str, Any]:
        assert partition_id == self._partition_id
        self.get_calls.append(
            {
                "sample_ids": list(sample_ids),
                "select_fields": (
                    list(select_fields) if select_fields is not None else None
                ),
            }
        )
        # Opaque payload used by tests that inspect direct DataPlane reads.
        return {"payload_for": list(sample_ids)}

    def depth(self) -> int:
        return len(self._rows)


class FailAfterPutDataPlaneClient(FakeDataPlaneClient):
    """Write all rows, then fail to simulate a partial-success RPC."""

    def put_samples(
        self,
        sample_ids: list[str],
        partition_id: str,
        fields: Any = None,
        tags: list[dict[str, Any]] | None = None,
    ) -> KVBatchMeta:
        super().put_samples(sample_ids, partition_id, fields, tags)
        raise RuntimeError("injected put failure")


class FailAfterPutAndClearDataPlaneClient(FailAfterPutDataPlaneClient):
    """Fail both the canonical write and its deterministic-ID rollback."""

    def clear_samples(self, sample_ids: list[str] | None, partition_id: str) -> None:
        del sample_ids, partition_id
        raise OSError("injected rollback failure")


class BlockFirstClearDataPlaneClient(FakeDataPlaneClient):
    """Pause one clear so another structural mutation can shift list indices."""

    def __init__(self) -> None:
        super().__init__()
        self.clear_started = threading.Event()
        self.release_clear = threading.Event()
        self._blocked = False

    def clear_samples(self, sample_ids: list[str] | None, partition_id: str) -> None:
        if not self._blocked:
            self._blocked = True
            self.clear_started.set()
            if not self.release_clear.wait(timeout=5):
                raise TimeoutError("timed out waiting to release the first clear")
        super().clear_samples(sample_ids, partition_id)


def _run(coro):
    return asyncio.run(coro)


async def _commit_finalized(
    buffer: TQReplayBuffer,
    group_id: str,
    meta: KVBatchMeta,
    group_min_wv: int,
    group_max_wv: int,
    *,
    staging_keys: list[str] | None = None,
) -> KVBatchMeta:
    barrier = buffer._data_plane_checkpoint_barrier
    assert barrier is not None
    async with barrier.mutation() as cut:
        return await buffer.commit_finalized(
            cut,
            group_id,
            meta,
            group_min_wv,
            group_max_wv,
            staging_keys=staging_keys,
        )


def _make_record(
    rollout_metrics: dict[str, Any] | None = None,
    *,
    prompt_idx: int = 0,
) -> PromptGroupRecord:
    """Opaque PromptGroupRecord — converter is stubbed, so contents are unused."""
    return PromptGroupRecord(
        prompt_idx=prompt_idx,
        prompt=[],
        extra_env_info=None,
        metadata={},
        completions=[],
        rollout_metrics=dict(rollout_metrics or {}),
    )


def _make_buffer(
    dp: FakeDataPlaneClient,
    *,
    require_routed_experts: bool = False,
    checkpoint_barrier: DataPlaneCheckpointBarrier | None = None,
    policy_failure_kinds: frozenset[str] | None = None,
) -> TQReplayBuffer:
    buffer = TQReplayBuffer(
        dp,
        partition_id="rollout_data",
        pad_value_dict={"token_ids": 0},
        include_message_violation_fields=False,
        require_routed_experts=require_routed_experts,
        policy_failure_kinds=policy_failure_kinds,
    )
    buffer.set_data_plane_checkpoint_barrier(
        checkpoint_barrier or DataPlaneCheckpointBarrier()
    )
    return buffer


def _add_group(
    buf: TQReplayBuffer,
    weight: int,
    end_weight: int | None = None,
    target_step: int | None = None,
    rollout_metrics: dict[str, Any] | None = None,
) -> KVBatchMeta:
    if end_weight is None:
        end_weight = weight
    group_id = buf.reserve(weight_version=weight, target_step=target_step)
    return _run(
        buf.commit(
            group_id,
            _make_record(rollout_metrics),
            start_weight_version=weight,
            end_weight_version=end_weight,
        )
    )


class TestDataPlaneCheckpointBarrier:
    def test_mutation_version_counts_completed_outer_sections(self):
        async def exercise() -> None:
            barrier = DataPlaneCheckpointBarrier()
            assert barrier.mutation_version == 0
            async with barrier.mutation():
                assert barrier.mutation_version == 0
            assert barrier.mutation_version == 1
            with pytest.raises(RuntimeError, match="injected"):
                async with barrier.mutation():
                    raise RuntimeError("injected")
            assert barrier.mutation_version == 2

        asyncio.run(exercise())

    def test_mutation_and_checkpoint_cuts_expire_on_context_exit(self):
        async def exercise() -> None:
            barrier = DataPlaneCheckpointBarrier()

            async with barrier.mutation() as mutation_cut:
                mutation_cut.require_live()
            with pytest.raises(RuntimeError, match="no longer active"):
                mutation_cut.require_live()

            async with barrier.checkpoint() as checkpoint_cut:
                checkpoint_cut.require_live()
            with pytest.raises(RuntimeError, match="no longer active"):
                checkpoint_cut.require_live()

        asyncio.run(exercise())

    def test_mutations_run_concurrently_without_checkpoint(self):
        async def exercise() -> None:
            barrier = DataPlaneCheckpointBarrier()
            both_entered = asyncio.Event()
            release = asyncio.Event()
            active = 0

            async def mutate() -> None:
                nonlocal active
                async with barrier.mutation():
                    active += 1
                    if active == 2:
                        both_entered.set()
                    await release.wait()
                    active -= 1

            tasks = [asyncio.create_task(mutate()) for _ in range(2)]
            await asyncio.wait_for(both_entered.wait(), timeout=5.0)
            assert active == 2
            release.set()
            await asyncio.gather(*tasks)

        asyncio.run(exercise())

    def test_checkpoint_waits_for_active_mutation(self):
        async def exercise() -> None:
            barrier = DataPlaneCheckpointBarrier()
            mutation_entered = asyncio.Event()
            release_mutation = asyncio.Event()
            checkpoint_entered = asyncio.Event()

            async def mutate() -> None:
                async with barrier.mutation():
                    mutation_entered.set()
                    await release_mutation.wait()

            async def checkpoint() -> None:
                async with barrier.checkpoint():
                    checkpoint_entered.set()

            mutation_task = asyncio.create_task(mutate())
            await mutation_entered.wait()
            checkpoint_task = asyncio.create_task(checkpoint())
            await asyncio.sleep(0)
            assert not checkpoint_entered.is_set()

            release_mutation.set()
            await asyncio.gather(mutation_task, checkpoint_task)
            assert checkpoint_entered.is_set()

        asyncio.run(exercise())

    def test_cancelled_mutation_releases_waiting_checkpoint(self):
        async def exercise() -> None:
            barrier = DataPlaneCheckpointBarrier()
            mutation_entered = asyncio.Event()
            checkpoint_entered = asyncio.Event()

            async def mutate() -> None:
                async with barrier.mutation():
                    mutation_entered.set()
                    await asyncio.Event().wait()

            async def checkpoint() -> None:
                async with barrier.checkpoint():
                    checkpoint_entered.set()

            mutation_task = asyncio.create_task(mutate())
            await mutation_entered.wait()
            checkpoint_task = asyncio.create_task(checkpoint())
            await asyncio.sleep(0)
            assert not checkpoint_entered.is_set()

            mutation_task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await mutation_task
            await asyncio.wait_for(checkpoint_task, timeout=5.0)
            assert checkpoint_entered.is_set()

        asyncio.run(exercise())

    def test_two_checkpoints_serialize_without_deadlock(self):
        async def exercise() -> None:
            barrier = DataPlaneCheckpointBarrier()
            release = asyncio.Event()
            entered: list[str] = []

            async def checkpoint(tag: str) -> None:
                async with barrier.checkpoint():
                    entered.append(f"{tag}-enter")
                    await release.wait()
                    entered.append(f"{tag}-exit")

            first = asyncio.create_task(checkpoint("first"))
            await asyncio.sleep(0)
            second = asyncio.create_task(checkpoint("second"))
            await asyncio.sleep(0)
            assert entered == ["first-enter"]

            release.set()
            await asyncio.wait_for(asyncio.gather(first, second), timeout=5.0)
            assert entered == [
                "first-enter",
                "first-exit",
                "second-enter",
                "second-exit",
            ]

        asyncio.run(exercise())

    @pytest.mark.parametrize(
        ("outer_section", "inner_section"),
        [
            ("mutation", "mutation"),
            ("mutation", "checkpoint"),
            ("checkpoint", "mutation"),
            ("checkpoint", "checkpoint"),
        ],
    )
    def test_same_task_cannot_nest_barrier_sections(
        self, outer_section: str, inner_section: str
    ):
        async def exercise() -> None:
            barrier = DataPlaneCheckpointBarrier()
            outer = (
                barrier.mutation()
                if outer_section == "mutation"
                else barrier.checkpoint()
            )
            inner = (
                barrier.mutation()
                if inner_section == "mutation"
                else barrier.checkpoint()
            )

            async with outer:
                with pytest.raises(
                    RuntimeError, match="already holds a data-plane barrier section"
                ):
                    async with inner:
                        pytest.fail("nested barrier section unexpectedly opened")

            # A rejected nested section must not poison later acquisitions.
            async with barrier.mutation() as cut:
                cut.require_live()

        asyncio.run(exercise())

    def test_reports_mutations_blocked_by_checkpoint(self):
        async def exercise() -> None:
            barrier = DataPlaneCheckpointBarrier()

            async def mutate(kind: CheckpointMutationKind) -> None:
                async with barrier.mutation(kind):
                    pass

            async with barrier.checkpoint():
                commit_task = asyncio.create_task(mutate("group_commits"))
                seal_task = asyncio.create_task(mutate("sibling_seals"))
                await asyncio.sleep(0)
                active = await barrier.drain_telemetry()
                assert active.checkpoint_active
                assert active.waiting_mutations == 2
                assert active.max_waiting_mutations == 2
                assert sum(active.blocked_by_kind.values()) == 0

            await asyncio.gather(commit_task, seal_task)
            completed = await barrier.drain_telemetry()
            assert not completed.checkpoint_active
            assert completed.waiting_mutations == 0
            assert completed.max_waiting_mutations == 2
            assert completed.blocked_by_kind["group_commits"] == 1
            assert completed.blocked_by_kind["sibling_seals"] == 1
            assert len(completed.wait_durations_s) == 2
            assert all(duration >= 0 for duration in completed.wait_durations_s)

            drained = await barrier.drain_telemetry()
            assert sum(drained.blocked_by_kind.values()) == 0
            assert drained.wait_durations_s == ()
            assert drained.max_waiting_mutations == 0

        asyncio.run(exercise())

    def test_rejects_unknown_mutation_kind(self) -> None:
        async def exercise() -> None:
            barrier = DataPlaneCheckpointBarrier()
            unknown = cast(CheckpointMutationKind, "group_commit")

            with pytest.raises(
                ValueError, match="unknown checkpoint mutation kind 'group_commit'"
            ):
                async with barrier.mutation(unknown):
                    pytest.fail("unknown mutation kind unexpectedly admitted")

        asyncio.run(exercise())


class TestTQReplayBufferReserveCommit:
    def test_ready_version_is_stamped_after_train_data_prep(self) -> None:
        async def exercise() -> None:
            dp = FakeDataPlaneClient()
            buf = _make_buffer(dp)
            trainer_version = 1
            buf.set_trainer_version_provider(lambda: trainer_version)
            buf.train_data_prep_enabled = True
            group_id = buf.reserve(weight_version=0)
            meta = await buf.commit(
                group_id,
                _make_record(),
                start_weight_version=0,
                end_weight_version=1,
            )
            assert dp.depth() == _N_GENS
            assert buf.ready_list == [False]
            assert all("ready_weight_version" not in tag for tag in meta.tags)
            claimed = buf.claim_train_data_prep()
            assert claimed is not None
            claimed_gid, claimed_meta, _ = claimed
            assert claimed_gid == group_id
            trainer_version = 3
            await buf.complete_train_data_prep(claimed_gid, claimed_meta)
            assert buf.ready_list == [True]
            assert buf.meta_list[0] is not None
            assert [tag["ready_weight_version"] for tag in buf.meta_list[0].tags] == [
                3
            ] * _N_GENS
            assert buf.end_weight_list == [1]
            assert len(dp.put_calls) == 1

        _run(exercise())

    def test_prep_scan_skips_reserved_and_claimed_slots(self) -> None:
        async def exercise() -> None:
            buf = _make_buffer(FakeDataPlaneClient())
            buf.train_data_prep_enabled = True
            for gid in ("A", "B", "C"):
                buf.reserve(weight_version=0, group_id=gid)
            assert buf.claim_train_data_prep() is None
            c = await buf.commit("C", _make_record(), 0, 0)
            b = await buf.commit("B", _make_record(), 0, 0)
            assert buf.claim_train_data_prep() == ("B", b, None)
            assert buf.claim_train_data_prep() == ("C", c, None)
            assert buf.claim_train_data_prep() is None
            a = await buf.commit("A", _make_record(), 0, 0)
            assert buf.claim_train_data_prep() == ("A", a, None)

        _run(asyncio.wait_for(exercise(), timeout=5))

    def test_queue_recycle_order_and_slot_release_with_train_data_prep(self) -> None:
        async def exercise() -> None:
            dp = FakeDataPlaneClient()
            buf = _make_buffer(dp)
            buf.enable_queue_recycle(capacity=2)
            buf.train_data_prep_enabled = True

            gid_a = buf.reserve(weight_version=0, group_id="A")
            gid_b = buf.reserve(weight_version=0, group_id="B")
            await buf.commit(gid_a, _make_record(), 0, 0)
            await buf.commit(gid_b, _make_record(), 0, 0)

            claimed_a = buf.claim_train_data_prep()
            claimed_b = buf.claim_train_data_prep()
            assert claimed_a is not None and claimed_b is not None

            # Finish B before A: queue order must follow publication, not commit.
            await buf.complete_train_data_prep(claimed_b[0], claimed_b[1])
            await buf.complete_train_data_prep(claimed_a[0], claimed_a[1])
            assert [buf.group_ids[i] for i in buf.ready_queue_indices()] == ["B", "A"]

            # Discarding a pending train-data-prep slot must release its queue slot permit.
            await buf.remove([0, 1], remove_in_dp=True)
            gid_c = buf.reserve(weight_version=0, group_id="C")
            gid_d = buf.reserve(weight_version=0, group_id="D")
            await buf.commit(gid_c, _make_record(), 0, 0)
            await buf.commit(gid_d, _make_record(), 0, 0)
            assert await buf.discard_pending_train_data_prep() == 2

            # Both queue slots are free again, so a fresh commit succeeds without blocking.
            gid_e = buf.reserve(weight_version=0, group_id="E")
            await asyncio.wait_for(buf.commit(gid_e, _make_record(), 0, 0), timeout=1)
            assert buf.group_ids == ("E",)
            claimed_e = buf.claim_train_data_prep()
            assert claimed_e is not None and claimed_e[0] == gid_e

        _run(exercise())

    def test_reserve_rejects_duplicate_live_group_id(self):
        buf = _make_buffer(FakeDataPlaneClient())
        buf.reserve(weight_version=0, group_id="group-0")

        with pytest.raises(ValueError, match="duplicate live group_id"):
            buf.reserve(weight_version=1, group_id="group-0")

    def test_commit_waits_for_active_checkpoint(self):
        async def exercise() -> None:
            dp = FakeDataPlaneClient()
            checkpoint_barrier = DataPlaneCheckpointBarrier()
            buf = _make_buffer(dp, checkpoint_barrier=checkpoint_barrier)
            group_id = buf.reserve(weight_version=3)

            async with checkpoint_barrier.checkpoint():
                commit_task = asyncio.create_task(
                    buf.commit(
                        group_id,
                        _make_record(),
                        start_weight_version=3,
                        end_weight_version=3,
                    )
                )
                await asyncio.sleep(0)
                assert dp.put_calls == []
                assert buf.ready_list == [False]

            await commit_task
            assert len(dp.put_calls) == 1
            assert buf.ready_list == [True]

        asyncio.run(exercise())

    @pytest.mark.parametrize(
        "env_info", [None, {}, {"agent_ref": {"name": "image_agent"}}]
    )
    def test_train_data_prep_handoff_and_checkpoint_drain(self, env_info):
        async def exercise():
            dp = FakeDataPlaneClient()
            buf = _make_buffer(dp)
            buf.train_data_prep_enabled = True
            record = _make_record()
            record.extra_env_info = env_info
            gid = buf.reserve(weight_version=3)
            raw = await buf.commit(gid, record, 3, 3)
            assert dp.depth() == _N_GENS
            assert buf.ready_list == [False]

            async def snapshot():
                async with buf.data_plane_checkpoint_barrier.checkpoint():
                    assert buf.ready_list == [True]

            save = asyncio.create_task(snapshot())
            await asyncio.sleep(0)
            assert not save.done()
            assert buf.claim_train_data_prep() == (gid, raw, env_info)
            assert buf.slots[0].extra_env_info is None
            assert buf.claim_train_data_prep() is None
            assert not buf.abort(gid)
            assert not save.done()
            await buf.complete_train_data_prep(
                gid, raw.with_fields(["teacher_reference_logprobs"])
            )
            await asyncio.wait_for(save, 1)
            assert "teacher_reference_logprobs" in buf.meta_list[0].fields

        _run(exercise())

    @pytest.mark.parametrize("capacity", [1, 2])
    @pytest.mark.parametrize("finalized", [False, True])
    def test_slow_processor_preserves_capacity_and_delays_exhaustion(
        self, capacity, finalized
    ):
        async def exercise():
            buf = _make_buffer(FakeDataPlaneClient())
            cls = SingleControllerActor.__ray_metadata__.modified_class
            ctrl = cls.__new__(cls)
            ctrl._buffer = buf
            ctrl._buffer_capacity = asyncio.Semaphore(capacity)
            ctrl._rollout_exhausted = asyncio.Event()
            started = asyncio.Event()
            release_a = asyncio.Event()
            wrote_a = asyncio.Event()
            published_b = asyncio.Event()

            async def produce():
                for gid in ("A", "B"):
                    await ctrl._buffer_capacity.acquire()
                    buf.reserve(weight_version=0, group_id=gid)
                    info = {"id": gid}
                    if finalized:
                        async with buf.data_plane_checkpoint_barrier.mutation() as cut:
                            await buf.commit_finalized(
                                cut,
                                gid,
                                KVBatchMeta(
                                    sample_ids=[gid],
                                    partition_id="rollout_data",
                                    task_name=None,
                                ),
                                0,
                                0,
                                extra_env_info=info,
                            )
                    else:
                        record = _make_record()
                        record.extra_env_info = info
                        await buf.commit(gid, record, 0, 0)
                    if gid == "A":
                        wrote_a.set()

            async def score(meta, info):
                if info["id"] == "A":
                    started.set()
                    await release_a.wait()
                return meta.with_fields(["teacher_reference_logprobs"])

            async def inspect_fields(meta, info):
                assert "teacher_reference_logprobs" in meta.fields
                if info["id"] == "B":
                    published_b.set()
                return meta

            ctrl._rollout_pump = produce
            ctrl._teacher_coordinator = SimpleNamespace(enrich=score)
            ctrl._privilege_store = SimpleNamespace(
                enrich=inspect_fields, retain=MagicMock()
            )
            ctrl.register_train_data_prep_processor()
            task = asyncio.create_task(_run_prep_pumps(ctrl))
            await started.wait()
            assert wrote_a.is_set()
            if capacity == 2:
                await published_b.wait()
                while not (len(buf.ready_list) > 1 and buf.ready_list[1]):
                    await asyncio.sleep(0)
                assert buf.ready_list == [False, True]
            else:
                assert buf.group_ids == ("A",)
                assert buf.ready_list == [False]
            assert not ctrl._rollout_exhausted.is_set()
            release_a.set()
            if capacity == 1:
                while not buf.ready_list[0]:
                    await asyncio.sleep(0)
                await buf.remove([0], remove_in_dp=False)
                ctrl._buffer_capacity.release()
            await task
            assert ctrl._rollout_exhausted.is_set()
            assert all(buf.ready_list)
            assert buf.claim_train_data_prep() is None

        _run(asyncio.wait_for(exercise(), timeout=5))

    @pytest.mark.parametrize("mode", ["fail", "cancel", "producer_fail"])
    def test_train_data_prep_failure_or_cancel_cleans_pending_groups(self, mode):
        async def exercise():
            dp = FakeDataPlaneClient()
            buf = _make_buffer(dp)
            cls = SingleControllerActor.__ray_metadata__.modified_class
            ctrl = cls.__new__(cls)
            ctrl._buffer = buf
            ctrl._buffer_capacity = asyncio.Semaphore(3)
            ctrl._rollout_exhausted = asyncio.Event()
            retained_snapshots: list[set[str]] = []

            class _FakePrivilegeStore:
                def __init__(self) -> None:
                    self.live: set[str] = set()

                async def enrich(self, meta, _env_info):
                    self.live.add(meta.sample_ids[0].split("_")[0])
                    return meta

                def retain(self, live_group_ids):
                    retained_snapshots.append(set(live_group_ids))
                    self.live.intersection_update(live_group_ids)

            privilege_store = _FakePrivilegeStore()
            ctrl._privilege_store = privilege_store

            ready_published = asyncio.Event()
            a_claimed = asyncio.Event()
            b_written = asyncio.Event()
            release_a = asyncio.Event()

            async def produce():
                await ctrl._buffer_capacity.acquire()
                buf.reserve(weight_version=0, group_id="T")
                t_rec = _make_record()
                t_rec.extra_env_info = {"id": "T"}
                await buf.commit("T", t_rec, 0, 0)
                while not (buf.ready_list and buf.ready_list[0]):
                    await asyncio.sleep(0)
                await buf.claim_for_training([0])
                ctrl._buffer_capacity.release()

                await ctrl._buffer_capacity.acquire()
                buf.reserve(weight_version=0, group_id="R")
                r_rec = _make_record()
                r_rec.extra_env_info = {"id": "R"}
                await buf.commit("R", r_rec, 0, 0)
                await ready_published.wait()
                while not (buf.ready_list and buf.ready_list[0]):
                    await asyncio.sleep(0)

                await ctrl._buffer_capacity.acquire()
                buf.reserve(weight_version=0, group_id="A")
                a_rec = _make_record()
                a_rec.extra_env_info = {"id": "A"}
                await buf.commit("A", a_rec, 0, 0)
                await a_claimed.wait()

                await ctrl._buffer_capacity.acquire()
                buf.reserve(weight_version=0, group_id="B")
                b_rec = _make_record()
                b_rec.extra_env_info = {"id": "B"}
                await buf.commit("B", b_rec, 0, 0)
                b_written.set()
                release_a.set()
                if mode == "producer_fail":
                    raise RuntimeError("rollout pump failed")
                await asyncio.Future()

            async def score(meta, info):
                if info["id"] in ("T", "R"):
                    return meta.with_fields(["teacher_reference_logprobs"])
                if info["id"] == "A":
                    a_claimed.set()
                    await release_a.wait()
                    if mode == "fail":
                        raise RuntimeError("teacher down")
                    await asyncio.Future()
                await asyncio.Future()
                return meta

            async def track_ready(meta, info):
                if info["id"] == "R":
                    ready_published.set()
                return meta

            ctrl._rollout_pump = produce
            ctrl._train_data_prep_processors = (
                privilege_store.enrich,
                score,
                track_ready,
            )
            buf.train_data_prep_enabled = True

            task = asyncio.create_task(_run_prep_pumps(ctrl))
            if mode == "fail":
                with pytest.RaisesGroup(
                    pytest.RaisesExc(RuntimeError, match="teacher down")
                ):
                    await task
            elif mode == "producer_fail":
                with pytest.raises(RuntimeError, match="rollout pump failed"):
                    await task
            else:
                await b_written.wait()
                task.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await task

            assert not ctrl._rollout_exhausted.is_set()
            assert buf.group_ids == ("R",)
            assert buf.training_owned_group_ids() == {"T"}
            assert buf.ready_list == [True]
            assert dp.depth() == 2 * _N_GENS
            assert ctrl._buffer_capacity._value == 2
            assert retained_snapshots == [{"R", "T"}]
            assert privilege_store.live == {"R", "T"}
            assert not buf.data_plane_checkpoint_barrier._train_data_prep_handoffs
            with pytest.raises(
                RuntimeError, match="train data prep aborted before checkpoint cut"
            ):
                async with buf.data_plane_checkpoint_barrier.checkpoint():
                    pytest.fail(
                        "checkpoint must not succeed after discarded prep groups"
                    )

        _run(asyncio.wait_for(exercise(), timeout=5))

    def test_train_data_prep_failure_during_active_checkpoint_does_not_deadlock(
        self,
    ) -> None:
        async def exercise() -> None:
            dp = FakeDataPlaneClient()
            buf = _make_buffer(dp)
            cls = SingleControllerActor.__ray_metadata__.modified_class
            ctrl = cls.__new__(cls)
            ctrl._buffer = buf
            ctrl._buffer_capacity = asyncio.Semaphore(2)
            ctrl._rollout_exhausted = asyncio.Event()
            ctrl._privilege_store = None

            a_claimed = asyncio.Event()
            b_inflight = asyncio.Event()
            fail_a = asyncio.Event()
            b_cleaned = asyncio.Event()

            async def produce() -> None:
                await ctrl._buffer_capacity.acquire()
                buf.reserve(weight_version=0, group_id="A")
                await buf.commit("A", _make_record(), 0, 0)
                await a_claimed.wait()

                await ctrl._buffer_capacity.acquire()
                buf.reserve(weight_version=0, group_id="B")
                b_inflight.set()
                try:
                    await asyncio.Future()
                except BaseException:
                    await buf.remove_group("B")
                    b_cleaned.set()
                    raise

            async def failing_processor(meta, _info):
                a_claimed.set()
                await fail_a.wait()
                raise TimeoutError("teacher RPC timed out")

            ctrl._rollout_pump = produce
            ctrl._teacher_coordinator = SimpleNamespace(enrich=failing_processor)
            ctrl.register_train_data_prep_processor()

            produce_task = asyncio.create_task(_run_prep_pumps(ctrl))
            await b_inflight.wait()

            checkpoint_task = asyncio.create_task(
                buf.data_plane_checkpoint_barrier.checkpoint().__aenter__()
            )
            while not buf.data_plane_checkpoint_barrier._checkpoint_active:
                await asyncio.sleep(0)

            fail_a.set()
            with pytest.raises(
                RuntimeError, match="train data prep aborted before checkpoint cut"
            ):
                await asyncio.wait_for(checkpoint_task, timeout=2)
            with pytest.RaisesGroup(
                pytest.RaisesExc(TimeoutError, match="teacher RPC timed out")
            ):
                await asyncio.wait_for(produce_task, timeout=2)
            assert b_cleaned.is_set()
            assert buf.group_ids == ()
            assert dp.depth() == 0
            assert not buf.data_plane_checkpoint_barrier._checkpoint_active
            assert not buf.data_plane_checkpoint_barrier._train_data_prep_handoffs

        _run(asyncio.wait_for(exercise(), timeout=5))

    def test_duplicate_commit_preserves_live_rows_and_metadata(self) -> None:
        async def exercise() -> None:
            dp = FakeDataPlaneClient()
            buf = _make_buffer(dp)

            buf.reserve(weight_version=0, group_id="A")
            await buf.commit("A", _make_record(), 0, 1)
            assert buf.ready_list == [True]
            assert dp.depth() == _N_GENS

            with pytest.raises(RuntimeError, match="cannot be committed from state"):
                await buf.commit("A", _make_record(), 0, 2)
            assert dp.depth() == _N_GENS
            assert buf.ready_list == [True]
            assert buf.end_weight_list == [1]

            buf.reserve(weight_version=0, group_id="B")
            meta = KVBatchMeta(
                sample_ids=["B_0"],
                partition_id="rollout_data",
                task_name=None,
            )
            async with buf.data_plane_checkpoint_barrier.mutation() as cut:
                await buf.commit_finalized(
                    cut, "B", meta, 0, 1, staging_keys=["stage_1"]
                )
            with pytest.raises(RuntimeError, match="cannot be committed from state"):
                async with buf.data_plane_checkpoint_barrier.mutation() as cut:
                    await buf.commit_finalized(
                        cut, "B", meta, 2, 3, staging_keys=["stage_2"]
                    )
            assert buf.start_weight_list[1] == 0
            assert buf.end_weight_list[1] == 1
            assert buf._staging_keys_list[1] == ["stage_1"]

        _run(asyncio.wait_for(exercise(), timeout=5))

    def test_buffer_and_barrier_guards_for_train_data_prep(self) -> None:
        async def exercise() -> None:
            dp = FakeDataPlaneClient()
            buf = _make_buffer(dp)
            barrier = buf.data_plane_checkpoint_barrier
            buf.train_data_prep_enabled = True

            gid = buf.reserve(weight_version=1)
            raw = await buf.commit(gid, _make_record(), 1, 1)
            assert buf.slots[0].state is GroupState.READY_FOR_TRAIN_DATA_PREP
            assert buf.train_data_prep_group_count == 1
            assert (
                await barrier.drain_telemetry()
            ).pending_train_data_prep_handoffs == 1

            with pytest.raises(
                RuntimeError, match="Configure train_data_prep_enabled before"
            ):
                buf.train_data_prep_enabled = False
            with pytest.raises(
                RuntimeError, match="Cannot remove rows owned by train data prep"
            ):
                await buf.remove([0], remove_in_dp=True)
            with pytest.raises(
                RuntimeError, match="Cannot remove rows owned by train data prep"
            ):
                await buf.remove_group(gid)
            with pytest.raises(RuntimeError, match="only ready replay groups"):
                await buf.claim_for_training([0])
            with pytest.raises(RuntimeError, match="cannot be published"):
                await buf.complete_train_data_prep(gid, raw)
            with pytest.raises(
                ValueError, match="No outstanding train-data-prep handoff"
            ):
                async with barrier.mutation("group_commits", resume_group="unknown"):
                    pass

            assert buf.claim_train_data_prep() == (gid, raw, None)
            assert buf.slots[0].state is GroupState.IN_TRAIN_DATA_PREP
            assert buf.train_data_prep_group_count == 1
            with pytest.raises(
                RuntimeError, match="Cannot remove rows owned by train data prep"
            ):
                await buf.remove([0], remove_in_dp=True)

            async def snapshot() -> None:
                async with barrier.checkpoint():
                    assert buf.group_ids == ()

            save = asyncio.create_task(snapshot())
            while not barrier._checkpoint_active:
                await asyncio.sleep(0)
            assert not save.done()
            assert await buf.discard_pending_train_data_prep() == 1
            await asyncio.wait_for(save, timeout=1)
            assert dp.depth() == 0
            assert buf.train_data_prep_group_count == 0
            assert (
                await barrier.drain_telemetry()
            ).pending_train_data_prep_handoffs == 0

        _run(asyncio.wait_for(exercise(), timeout=5))

    def test_checkpoint_barrier_handoff_rules(self) -> None:
        async def exercise() -> None:
            barrier = DataPlaneCheckpointBarrier()
            async with barrier.mutation("group_commits") as cut:
                barrier.defer_train_data_prep(cut, "A")
            assert barrier._train_data_prep_handoffs == {"A"}

            checkpoint_entered = asyncio.Event()
            checkpoint_release = asyncio.Event()

            async def run_checkpoint() -> None:
                async with barrier.checkpoint():
                    checkpoint_entered.set()
                    await checkpoint_release.wait()

            checkpoint_task = asyncio.create_task(run_checkpoint())
            while not barrier._checkpoint_active:
                await asyncio.sleep(0)
            assert not checkpoint_entered.is_set()

            normal_entered = asyncio.Event()

            async def run_normal_mutation() -> None:
                async with barrier.mutation("group_commits"):
                    normal_entered.set()

            normal_task = asyncio.create_task(run_normal_mutation())
            await asyncio.sleep(0)
            await asyncio.sleep(0)
            assert not normal_entered.is_set()

            # Resuming an active handoff bypasses _checkpoint_active, and a
            # failure inside the body leaves the handoff registered.
            with pytest.raises(RuntimeError, match="prep failed"):
                async with barrier.mutation("group_commits", resume_group="A"):
                    raise RuntimeError("prep failed")
            assert barrier._train_data_prep_handoffs == {"A"}
            assert not checkpoint_entered.is_set()
            assert not normal_entered.is_set()

            # Completing normally clears the handoff and unblocks checkpoint().
            async with barrier.mutation("group_commits", resume_group="A"):
                pass
            assert not barrier._train_data_prep_handoffs
            await asyncio.wait_for(checkpoint_entered.wait(), timeout=2)
            assert not normal_entered.is_set()

            checkpoint_release.set()
            await asyncio.wait_for(checkpoint_task, timeout=2)
            await asyncio.wait_for(normal_task, timeout=2)
            assert normal_entered.is_set()

        _run(asyncio.wait_for(exercise(), timeout=5))

    def test_checkpoint_barrier_clean_cancel_without_handoffs_allows_checkpoint(
        self,
    ) -> None:
        async def exercise() -> None:
            barrier = DataPlaneCheckpointBarrier()
            await barrier.abort_train_data_prep(asyncio.CancelledError())
            entered = False
            async with barrier.checkpoint():
                entered = True
            assert entered

            await barrier.abort_train_data_prep(RuntimeError("prep crashed"))
            with pytest.raises(
                RuntimeError, match="train data prep aborted before checkpoint cut"
            ):
                async with barrier.checkpoint():
                    pytest.fail("checkpoint must fail after non-cancel prep error")

        _run(asyncio.wait_for(exercise(), timeout=5))

    def test_cleanup_train_data_prep_queue_recycle_and_error_isolation(self) -> None:
        async def exercise() -> None:
            dp = FakeDataPlaneClient()
            buf = _make_buffer(dp)
            buf.enable_queue_recycle(capacity=2)
            buf.train_data_prep_enabled = True
            gid = buf.reserve(weight_version=0, group_id="Q")
            await buf.commit(gid, _make_record(), 0, 0)

            cls = SingleControllerActor.__ray_metadata__.modified_class
            ctrl = cls.__new__(cls)
            ctrl._buffer = buf
            ctrl._buffer_capacity = asyncio.Semaphore(1)
            ctrl._privilege_store = None

            await ctrl._cleanup_train_data_prep()
            assert buf.group_ids == ()
            assert dp.depth() == 0
            assert ctrl._buffer_capacity._value == 1

            # A data-plane failure during cleanup must not propagate out of teardown.
            gid2 = buf.reserve(weight_version=0, group_id="Q2")
            await buf.commit(gid2, _make_record(), 0, 0)

            def fail_clear(*_args, **_kwargs):
                raise RuntimeError("dp unreachable")

            dp.clear_samples = fail_clear
            await ctrl._cleanup_train_data_prep()

        _run(asyncio.wait_for(exercise(), timeout=5))

    def test_commit_retains_group_rollout_metrics(self):
        dp = FakeDataPlaneClient()
        buf = _make_buffer(dp)
        record = _make_record({"gen_tokens/min": 3, "total_turns": 2})
        group_id = buf.reserve(weight_version=3)

        meta = _run(
            buf.commit(
                group_id,
                record,
                start_weight_version=3,
                end_weight_version=4,
            )
        )
        record.rollout_metrics["gen_tokens/min"] = 99

        assert meta.extra_info[ROLLOUT_METRICS] == [
            {"gen_tokens/min": 3, "total_turns": 2}
        ]

    @pytest.mark.parametrize(
        "policy_failure_kinds, expected",
        [
            (frozenset({"agent_timeout"}), {"infra_failure_sample_rate": 0.5}),
            (None, {}),
        ],
    )
    def test_commit_reports_infra_failure_sample_rate(
        self, policy_failure_kinds, expected
    ):
        """grpo.masked_reward_policy=exclude_infra: the native SingleController
        path logs the share of infrastructure-failed rows, like the other
        trainers. A mask with no failure_kind is one; a listed policy kind is
        not."""
        dp = FakeDataPlaneClient()
        buf = _make_buffer(dp, policy_failure_kinds=policy_failure_kinds)
        record = _make_record({"total_turns": 2})
        record.completions = [
            Completion(message_log=[], env_extras=extras, truncated=False, reward=0.0)
            for extras in (
                {"mask_sample": True},
                {"mask_sample": True, "failure_kind": "agent_timeout"},
            )
        ]
        group_id = buf.reserve(weight_version=3)

        meta = _run(
            buf.commit(
                group_id,
                record,
                start_weight_version=3,
                end_weight_version=3,
            )
        )

        assert meta.extra_info[ROLLOUT_METRICS] == [{"total_turns": 2, **expected}]
        # The record's own metrics are not rewritten in place.
        assert record.rollout_metrics == {"total_turns": 2}

    def test_commit_clears_rows_when_put_raises_after_writing(self):
        dp = FailAfterPutDataPlaneClient()
        buf = _make_buffer(dp)
        group_id = buf.reserve(weight_version=3)

        with pytest.raises(RuntimeError, match="injected put failure"):
            _run(
                buf.commit(
                    group_id,
                    _make_record(),
                    start_weight_version=3,
                    end_weight_version=3,
                )
            )

        assert dp.depth() == 0
        assert dp.clear_calls == [dp.put_calls[0]["sample_ids"]]
        # commit() rolls back DataPlane rows; generate_and_push() owns removal
        # of the reserved buffer slot.
        assert buf.size() == 1
        assert buf.ready_list == [False]
        assert buf.meta_list == [None]

    def test_commit_reports_both_write_and_rollback_failures(self):
        dp = FailAfterPutAndClearDataPlaneClient()
        buf = _make_buffer(dp)
        group_id = buf.reserve(weight_version=3)

        with pytest.raises(BaseExceptionGroup) as exc_info:
            _run(
                buf.commit(
                    group_id,
                    _make_record(),
                    start_weight_version=3,
                    end_weight_version=3,
                )
            )

        assert exc_info.value.subgroup(RuntimeError) is not None
        assert exc_info.value.subgroup(OSError) is not None
        # The failed rollback leaves uncertain external rows and an unready local
        # slot. Both failures must remain visible so callers abort instead of retrying
        # the same stable group ID over potentially orphaned data.
        assert dp.depth() == _N_GENS
        assert buf.ready_list == [False]

    def test_reserve_appends_placeholder_unready(self):
        dp = FakeDataPlaneClient()
        buf = _make_buffer(dp)

        group_id = buf.reserve(weight_version=3)

        assert isinstance(group_id, str) and group_id
        assert buf.size() == 1
        assert buf.start_weight_list == [3]
        assert buf.end_weight_list == [-1]
        assert buf.ready_list == [False]
        assert buf.meta_list == [None]
        assert dp.depth() == 0
        assert dp.put_calls == []

    def test_commit_writes_tq_then_fills_meta(self, monkeypatch):
        dp = FakeDataPlaneClient()
        buf = _make_buffer(dp)
        trace_calls = []
        monkeypatch.setattr(
            _replay_buffer_module,
            "trace_rollout_payload",
            lambda **kwargs: trace_calls.append(kwargs),
        )

        group_id = buf.reserve(weight_version=3)
        record = _make_record(prompt_idx=418)
        record.extra_env_info = {
            "task_source": "ifbench",
            "agent_ref": {"name": "instruction_following_simple_agent"},
        }
        meta = _run(
            buf.commit(
                group_id,
                record,
                start_weight_version=3,
                end_weight_version=4,
            )
        )

        # pack_payload stamps sample_ids as ``{group_uuid}_g{i}``.
        assert len(meta.sample_ids) == _N_GENS
        head, _, idx = meta.sample_ids[0].rpartition("_g")
        assert head == group_id and idx == "0"
        assert all(sid.startswith(group_id + "_g") for sid in meta.sample_ids)
        assert dp.depth() == _N_GENS
        assert buf.size() == 1
        assert buf.start_weight_list == [3]
        assert buf.end_weight_list == [4]
        assert buf.ready_list == [True]
        assert buf.meta_list[0].sample_ids == meta.sample_ids
        # Preserve dispatch-time weight, dataset/category identity, and the
        # prompt-group key the advantage stage reduces over.
        assert (
            meta.tags
            == [
                {
                    "weight_version": 3,
                    "prompt_idx": 418,
                    "rollout_category": "ifbench",
                    "group_id": group_id,
                }
            ]
            * _N_GENS
        )
        assert len(dp.put_calls) == 1
        assert dp.put_calls[0]["tags"] == meta.tags
        assert len(trace_calls) == 1
        assert trace_calls[0]["keys"] == meta.sample_ids
        assert trace_calls[0]["data"]["input_lengths"].tolist() == [3, 3]

    def test_commit_requires_routed_experts_before_tq_write(self):
        dp = FakeDataPlaneClient()
        buf = _make_buffer(dp, require_routed_experts=True)
        group_id = buf.reserve(weight_version=3)

        with pytest.raises(
            RuntimeError,
            match="router_replay.enabled=true requires routed_experts",
        ):
            _run(
                buf.commit(
                    group_id,
                    _make_record(),
                    start_weight_version=3,
                    end_weight_version=3,
                )
            )

        assert dp.put_calls == []
        assert dp.depth() == 0
        assert buf.ready_list == [False]

    def test_commit_raises_for_unknown_group_id(self):
        dp = FakeDataPlaneClient()
        buf = _make_buffer(dp)
        buf.reserve(weight_version=3)

        with pytest.raises(ValueError):
            _run(
                buf.commit(
                    "not-a-real-id",
                    _make_record(),
                    start_weight_version=3,
                    end_weight_version=3,
                )
            )

        # No orphan rows in DataPlane: commit must validate group_id before writing.
        assert dp.depth() == 0
        assert dp.put_calls == []

    def test_reserve_then_commit_preserves_dispatch_order(self):
        """Reserve in dispatch order, commit out of order; insertion order holds."""
        dp = FakeDataPlaneClient()
        buf = _make_buffer(dp)

        weights = (1, 2, 3)
        gids = [buf.reserve(weight_version=w) for w in weights]
        # Commit out of order: 2, 0, 1 — buffer order must still match reserve order.
        for i in (2, 0, 1):
            _run(
                buf.commit(
                    gids[i],
                    _make_record(),
                    start_weight_version=weights[i],
                    end_weight_version=weights[i],
                )
            )

        assert buf.size() == 3
        assert buf.start_weight_list == [1, 2, 3]
        assert buf.end_weight_list == [1, 2, 3]
        assert buf.ready_list == [True, True, True]
        # sample_id head equals reserved group_id at each slot.
        for i, gid in enumerate(gids):
            assert buf.meta_list[i] is not None
            assert buf.meta_list[i].sample_ids[0].startswith(gid + "_g")

    def test_commit_appends_multiple_records_in_order(self):
        dp = FakeDataPlaneClient()
        buf = _make_buffer(dp)

        metas = [_add_group(buf, weight=w) for w in (1, 2, 3)]

        assert buf.size() == 3
        assert buf.start_weight_list == [1, 2, 3]
        assert buf.end_weight_list == [1, 2, 3]
        assert [m.sample_ids for m in buf.meta_list] == [
            list(metas[0].sample_ids),
            list(metas[1].sample_ids),
            list(metas[2].sample_ids),
        ]


class TestTQReplayBufferRemove:
    def test_remove_with_dp_clear_fails_without_bound_checkpoint_barrier(self):
        dp = FakeDataPlaneClient()
        buf = TQReplayBuffer(
            dp,
            partition_id="rollout_data",
            pad_value_dict={"token_ids": 0},
            include_message_violation_fields=False,
        )

        with pytest.raises(RuntimeError, match="must be bound"):
            _run(buf.remove([0], remove_in_dp=True))

        assert dp.clear_calls == []

    def test_dp_clear_waits_for_active_checkpoint(self):
        async def exercise() -> None:
            dp = FakeDataPlaneClient()
            checkpoint_barrier = DataPlaneCheckpointBarrier()
            buf = _make_buffer(dp, checkpoint_barrier=checkpoint_barrier)
            group_id = buf.reserve(weight_version=0)
            await buf.commit(
                group_id,
                _make_record(),
                start_weight_version=0,
                end_weight_version=0,
            )

            async with checkpoint_barrier.checkpoint():
                remove_task = asyncio.create_task(buf.remove([0], remove_in_dp=True))
                await asyncio.sleep(0)
                assert dp.clear_calls == []

            await remove_task
            assert dp.clear_calls == [dp.put_calls[0]["sample_ids"]]

        asyncio.run(exercise())

    def test_dp_clear_does_not_block_actor_event_loop(self):
        async def exercise() -> tuple[FakeDataPlaneClient, int]:
            dp = FakeDataPlaneClient()
            buf = _make_buffer(dp)
            group_id = buf.reserve(weight_version=0)
            await buf.commit(
                group_id,
                _make_record(),
                start_weight_version=0,
                end_weight_version=0,
            )
            event_loop_thread_id = threading.get_ident()
            await buf.remove([0], remove_in_dp=True)
            return dp, event_loop_thread_id

        dp, event_loop_thread_id = asyncio.run(exercise())
        assert dp.clear_thread_ids
        assert dp.clear_thread_ids[0] != event_loop_thread_id

    def test_concurrent_removal_re_resolves_stable_group_ids_after_dp_await(self):
        async def exercise() -> None:
            dp = BlockFirstClearDataPlaneClient()
            buf = _make_buffer(dp)
            group_ids = [buf.reserve(weight_version=i) for i in range(3)]
            for i, group_id in enumerate(group_ids):
                await buf.commit(
                    group_id,
                    _make_record(),
                    start_weight_version=i,
                    end_weight_version=i,
                )

            # Removing the final slot pauses in DataPlane. Removing the first slot
            # concurrently shifts the final slot from index 2 to index 1.
            remove_last = asyncio.create_task(buf.remove([2], remove_in_dp=True))
            try:
                clear_started = await asyncio.to_thread(dp.clear_started.wait, 2)
                assert clear_started
                assert await buf.remove([0], remove_in_dp=True) == 1
            finally:
                dp.release_clear.set()
            assert await remove_last == 1

            assert buf.group_ids == (group_ids[1],)
            assert buf.start_weight_list == [1]
            assert buf.end_weight_list == [1]
            assert buf.ready_list == [True]
            assert set(dp._rows) == set(buf.meta_list[0].sample_ids)

        asyncio.run(exercise())

    def test_remove_drops_indices_and_clears_dp_when_requested(self):
        dp = FakeDataPlaneClient()
        buf = _make_buffer(dp)
        metas = [_add_group(buf, weight=g) for g in range(3)]

        n = _run(buf.remove([0, 2], remove_in_dp=True))

        assert n == 2
        assert buf.size() == 1
        assert buf.start_weight_list == [1]
        assert buf.end_weight_list == [1]
        assert buf.meta_list[0].sample_ids == list(metas[1].sample_ids)
        assert dp.depth() == _N_GENS
        assert set(dp._rows) == set(metas[1].sample_ids)

    def test_remove_without_dp_keeps_rows(self):
        dp = FakeDataPlaneClient()
        buf = _make_buffer(dp)
        metas = [_add_group(buf, weight=g) for g in range(2)]

        n = _run(buf.remove([0], remove_in_dp=False))

        assert n == 1
        assert buf.size() == 1
        assert buf.start_weight_list == [1]
        assert buf.end_weight_list == [1]
        assert buf.meta_list[0].sample_ids == list(metas[1].sample_ids)
        assert dp.clear_calls == []
        assert dp.depth() == 2 * _N_GENS

    def test_remove_rejects_out_of_range_before_mutating(self):
        dp = FakeDataPlaneClient()
        buf = _make_buffer(dp)
        metas = [_add_group(buf, weight=g) for g in range(2)]

        with pytest.raises(IndexError, match=r"out of range: 5; size=2"):
            _run(buf.remove([0, 5], remove_in_dp=True))

        assert buf.size() == 2
        assert [m.sample_ids for m in buf.meta_list] == [
            list(metas[0].sample_ids),
            list(metas[1].sample_ids),
        ]
        assert dp.depth() == 2 * _N_GENS
        assert dp.clear_calls == []

    def test_remove_rejects_duplicate_indices_before_mutating(self):
        dp = FakeDataPlaneClient()
        buf = _make_buffer(dp)
        _add_group(buf, weight=0)

        with pytest.raises(ValueError, match="duplicate indices"):
            _run(buf.remove([0, 0], remove_in_dp=True))

        assert buf.size() == 1
        assert dp.clear_calls == []

    def test_remove_rejects_negative_indices_before_mutating(self):
        dp = FakeDataPlaneClient()
        buf = _make_buffer(dp)
        _add_group(buf, weight=0)

        with pytest.raises(IndexError, match="must be non-negative"):
            _run(buf.remove([-1], remove_in_dp=True))

        assert buf.size() == 1
        assert dp.clear_calls == []

    def test_remove_empty_is_noop(self):
        dp = FakeDataPlaneClient()
        buf = _make_buffer(dp)
        _add_group(buf, weight=0)
        _add_group(buf, weight=0)

        n = _run(buf.remove([], remove_in_dp=True))

        assert n == 0
        assert buf.size() == 2
        assert dp.depth() == 2 * _N_GENS
        assert dp.clear_calls == []

    def test_remove_deletes_by_identity_when_a_slot_is_aborted_mid_clear(self):
        class AbortDuringClearClient(FakeDataPlaneClient):
            async def clear_samples(self, sample_ids, partition_id):
                super().clear_samples(sample_ids, partition_id)
                buf.abort(unready_id)  # renumbers slots above it while remove awaits

        dp = AbortDuringClearClient()
        buf = _make_buffer(dp)
        _add_group(buf, weight=0)  # index 0, ready
        unready_id = buf.reserve(weight_version=0)  # index 1, unready
        target = _add_group(buf, weight=0)  # index 2, ready; the eviction target

        removed = _run(buf.remove([2], remove_in_dp=True))

        assert removed == 1
        assert buf._group_ids == [buf._group_ids[0]]
        assert buf.meta_list[0] is not target
        assert dp.clear_calls == [target.sample_ids]


class TestTQReplayBufferSize:
    def test_size_and_len(self):
        dp = FakeDataPlaneClient()
        buf = _make_buffer(dp)
        assert buf.size() == 0
        assert len(buf) == 0

        _add_group(buf, weight=0)
        assert buf.size() == 1
        assert len(buf) == 1

        _add_group(buf, weight=0)
        assert buf.size() == 2
        assert len(buf) == 2

        _run(buf.remove([0], remove_in_dp=True))
        assert buf.size() == 1
        assert len(buf) == 1

    def test_count_for_target_step_includes_reserved_slots(self):
        # The rollout pump uses this to size the top-up of a restored target
        # step, so in-flight (reserved, not yet committed) slots must count.
        dp = FakeDataPlaneClient()
        buf = _make_buffer(dp)
        _add_group(buf, weight=0, target_step=5)
        _add_group(buf, weight=0, target_step=6)
        buf.reserve(weight_version=0, target_step=5)

        assert buf.count_for_target_step(5) == 2
        assert buf.count_for_target_step(6) == 1
        assert buf.count_for_target_step(7) == 0


class TestTQReplayBufferPromote:
    """Borrowing inside on_dropped_prompt="replace".

    A step fills a hole from a later step's already-finished work. Not a mode of its
    own: "promote" is not a value on_dropped_prompt accepts.
    """

    def test_the_furthest_step_lends_because_it_has_the_most_slack(self):
        # Both could lend, but 7 is due two steps later than 6, so it has the longer
        # window to receive the repayment rollout before it is needed.
        dp = FakeDataPlaneClient()
        buf = _make_buffer(dp)
        _add_group(buf, weight=0, target_step=6)
        _add_group(buf, weight=0, target_step=7)

        assert buf.promote_ready_group(to_target_step=5) == 7
        assert buf.target_step_list == [6, 5]

    def test_an_unready_group_is_not_borrowed(self):
        # Its rollout is still running, so moving the stamp would hand the dropped step
        # exactly the wait that borrowing exists to avoid.
        dp = FakeDataPlaneClient()
        buf = _make_buffer(dp)
        buf.reserve(weight_version=0, target_step=6)

        assert buf.promote_ready_group(to_target_step=5) is None
        assert buf.target_step_list == [6]

    def test_only_later_steps_lend(self):
        # A group stamped for this step is already counted toward it, and one stamped
        # earlier belongs to a step the trainer has passed.
        dp = FakeDataPlaneClient()
        buf = _make_buffer(dp)
        _add_group(buf, weight=0, target_step=4)
        _add_group(buf, weight=0, target_step=5)

        assert buf.promote_ready_group(to_target_step=5) is None
        assert buf.target_step_list == [4, 5]

    def test_unstamped_groups_are_never_borrowed(self):
        # A sampler that does not stamp cannot strand a step, so its groups belong to
        # no step in particular and there is nothing to move them out of.
        dp = FakeDataPlaneClient()
        buf = _make_buffer(dp)
        _add_group(buf, weight=0, target_step=None)

        assert buf.promote_ready_group(to_target_step=5) is None
        assert buf.target_step_list == [None]

    def test_an_empty_buffer_has_nothing_to_lend(self):
        dp = FakeDataPlaneClient()
        buf = _make_buffer(dp)

        assert buf.promote_ready_group(to_target_step=5) is None

    def test_borrowing_twice_takes_from_two_different_groups(self):
        # Each borrow must move a distinct group: re-stamping the same one twice would
        # report two groups gained where only one exists.
        dp = FakeDataPlaneClient()
        buf = _make_buffer(dp)
        _add_group(buf, weight=0, target_step=6)
        _add_group(buf, weight=0, target_step=6)

        assert buf.promote_ready_group(to_target_step=5) == 6
        assert buf.promote_ready_group(to_target_step=5) == 6
        assert buf.promote_ready_group(to_target_step=5) is None
        assert buf.count_for_target_step(5) == 2


# ── state_dict / load_state_dict (checkpointing) ─────────────────────────────


def _group_id_of(meta: KVBatchMeta) -> str:
    head, _, _ = meta.sample_ids[0].rpartition("_g")
    return head


def _make_group_entry(
    group_id: str,
    weight: int,
    *,
    n: int = _N_GENS,
    target_step: int | None = None,
    sample_ids: list[str] | None = None,
    sequence_lengths: list[int] | None = None,
    partition_id: str = "rollout_data",
) -> dict[str, Any]:
    """Hand-built envelope group (bypasses commit) for preflight tests."""
    sids = (
        list(sample_ids)
        if sample_ids is not None
        else [f"{group_id}_g{i}" for i in range(n)]
    )
    meta = KVBatchMeta(
        partition_id=partition_id,
        task_name="train",
        sample_ids=sids,
        fields=["input_ids", "input_lengths", "total_reward", "is_placeholder"],
        sequence_lengths=(
            sequence_lengths if sequence_lengths is not None else [3] * len(sids)
        ),
        tags=[{"weight_version": weight}] * len(sids),
    )
    return {
        "meta": meta,
        "start_weight": weight,
        "end_weight": weight,
        "target_step": target_step,
        "group_id": group_id,
    }


def _make_metadata_envelope(
    groups: list[dict[str, Any]],
    *,
    partition_id: str = "rollout_data",
    saved_capacity: int = 8,
) -> dict[str, Any]:
    metadata_groups = [dict(group) for group in groups]
    return {
        "schema_version": REPLAY_BUFFER_METADATA_SCHEMA_VERSION,
        "storage": REPLAY_BUFFER_METADATA_STORAGE,
        "partition_id": partition_id,
        "saved_capacity": saved_capacity,
        "manifest_digest": replay_manifest_digest(metadata_groups),
        "groups": metadata_groups,
    }


def _make_forest_group_entry(
    group_id: str, segments: list[int], *, padding: bool = True
) -> dict[str, Any]:
    meta, _ = _logical_batch(
        [(group_id, [(float(slot), count) for slot, count in enumerate(segments)])],
        padding=padding,
    )
    group = _make_group_entry(group_id, weight=3, target_step=4)
    meta.partition_id = "rollout_data"
    meta.sequence_lengths = [3] * meta.size
    group["meta"] = meta.with_fields(["is_placeholder"])
    return group


def _load(
    buf: TQReplayBuffer,
    state: dict[str, Any],
    *,
    max_groups: int = 8,
    expected_partition_id: str = "rollout_data",
    expected_group_size: int = _N_GENS,
    expected_manifest_digest: str | None = None,
) -> int:
    if expected_manifest_digest is None:
        expected_manifest_digest = str(state.get("manifest_digest", ""))
    return _run(
        buf.load_state_dict(
            state,
            max_groups=max_groups,
            expected_partition_id=expected_partition_id,
            expected_group_size=expected_group_size,
            expected_manifest_digest=expected_manifest_digest,
        )
    )


class TestReplayManifestDigest:
    @pytest.mark.parametrize("change", ["drop", "reorder", "advance_sequence"])
    def test_binds_pending_recycle_fifo_and_sequence(self, change: str) -> None:
        dp = FakeDataPlaneClient()
        source = _make_buffer(dp)
        source.enable_queue_recycle(1)
        for idx, group_id in enumerate(("first", "second")):
            source.reserve(group_id=group_id, weight_version=0)
            _run(source.commit(group_id, _make_record(prompt_idx=idx), 0, 0))
            _run(source.recycle_queue_group(group_id))
        state = source.metadata_state_dict(saved_capacity=1)
        expected_digest = state["manifest_digest"]
        pending = state["queue_recycle"]
        if change == "drop":
            pending["recycled_prompts"].pop()
        elif change == "reorder":
            pending["recycled_prompts"].reverse()
        else:
            pending["next_sequence"] += 1
        restored = _make_buffer(dp)
        restored.enable_queue_recycle(1)
        with pytest.raises(ValueError, match="digest"):
            _load(restored, state, expected_manifest_digest=expected_digest)
        assert restored.peek_recycled_prompt() is None

    def test_rows_only_digest_rejects_an_unbound_retry_queue(self) -> None:
        state = _make_metadata_envelope([])
        state["queue_recycle"] = {
            "next_sequence": 1,
            "recycled_prompts": [
                {"group_id": "retry", "sample_id": "7", "task_name": "math"}
            ],
        }
        restored = _make_buffer(FakeDataPlaneClient())
        restored.enable_queue_recycle(1)
        with pytest.raises(ValueError, match="digest"):
            _load(restored, state)
        assert restored.peek_recycled_prompt() is None

    def test_rejects_non_json_metadata_with_field_path(self):
        group = _make_group_entry("group-1", weight=1)
        assert group["meta"].tags is not None
        group["meta"].tags[0]["unsupported"] = torch.tensor(1)

        with pytest.raises(
            TypeError,
            match=r"groups\[0\]\.meta\.tags\[0\]\.unsupported",
        ):
            replay_manifest_digest([group])

    def test_mapping_order_does_not_change_digest(self):
        first = _make_group_entry("group-1", weight=1)
        second = _make_group_entry("group-1", weight=1)
        first["meta"].extra_info = {"a": 1, "b": [2, 3]}
        second["meta"].extra_info = {"b": [2, 3], "a": 1}

        assert replay_manifest_digest([first]) == replay_manifest_digest([second])

    def test_ignores_rollout_metrics_logging_sidecar(self):
        first = _make_group_entry("group-1", weight=1)
        second = _make_group_entry("group-1", weight=1)
        first["meta"].extra_info = {
            "packing": [1, 2],
            ROLLOUT_METRICS: [{"per_worker_token_counts": {0: 7}}],
        }
        second["meta"].extra_info = {"packing": [1, 2]}

        assert replay_manifest_digest([first]) == replay_manifest_digest([second])


class TestTQReplayBufferStateDict:
    @pytest.mark.parametrize(
        ("train", "dequeue"),
        [(2, 1), (4, 3), (3, 3)],
        ids=["same-step", "future-step", "bootstrap"],
    )
    def test_release_rejects_leftovers_outside_next_prefetch(self, train, dequeue):
        buf = _make_buffer(FakeDataPlaneClient())
        buf.enable_queue_recycle(1)
        for group, train_at, dequeued_at in [
            ("consumed", 2, 1),
            ("leftover", train, dequeue),
        ]:
            buf.reserve(group_id=group, weight_version=1)
            _run(buf.commit(group, _make_record(), 1, 1))
            _run(
                buf.claim_queue_group(
                    group, train_version=train_at, dequeue_version=dequeued_at
                )
            )
        with pytest.raises(ValueError, match="leftover"):
            buf.release_training_claims(["consumed"], completed_version=2)
        assert buf.training_owned_group_ids() == {"consumed", "leftover"}

    def test_queue_capacity_excludes_prefetched_claims_on_restore(self) -> None:
        async def exercise() -> None:
            dp = FakeDataPlaneClient()
            source = _make_buffer(dp)
            source.enable_queue_recycle(1)
            for name in ("prefetched", "waiting"):
                source.reserve(group_id=name, weight_version=0)
                await source.commit(name, _make_record(), 0, 0)
                if name == "prefetched":
                    await source.claim_queue_group(
                        name, train_version=1, dequeue_version=0
                    )
            state = source.metadata_state_dict(
                saved_capacity=1,
                already_claimed_groups=source.training_owned_replay_groups(),
            )
            restored = _make_buffer(dp)
            restored.enable_queue_recycle(1)
            count = await restored.load_state_dict(
                state,
                max_groups=1,
                expected_partition_id="rollout_data",
                expected_group_size=_N_GENS,
                expected_manifest_digest=state["manifest_digest"],
            )
            assert count == 2
            assert restored.group_ids == ("waiting",)
            assert restored.training_owned_group_ids() == {"prefetched"}
            assert await restored.discard_queue_training_claims() == 1
            assert dp.depth() == _N_GENS
            assert not restored.training_owned_group_ids()
            assert await restored.remove([0], remove_in_dp=True) == 1
            assert dp.depth() == 0

        asyncio.run(exercise())

    def test_category_survives_checkpoint_and_selection(self) -> None:
        async def exercise() -> None:
            dp = FakeDataPlaneClient()
            original = _make_buffer(dp)
            original.set_trainer_version_provider(lambda: 0)
            group_id = original.reserve(weight_version=0, target_step=0)
            record = _make_record()
            record.extra_env_info = {"task_source": "ifbench"}
            await original.commit(
                group_id, record, start_weight_version=0, end_weight_version=0
            )
            state = original.metadata_state_dict(saved_capacity=8)
            restored = _make_buffer(dp)
            restored.set_trainer_version_provider(lambda: 10)
            await restored.load_state_dict(
                state,
                max_groups=8,
                expected_partition_id="rollout_data",
                expected_group_size=_N_GENS,
                expected_manifest_digest=state["manifest_digest"],
            )
            selected, count = await InOrderSampler(
                restored, max_lookahead_versions=1
            ).select(current_train_weight=0, min_prompt_groups=1, max_prompt_groups=1)
            assert count == 1
            assert selected is not None
            assert [tag["rollout_category"] for tag in selected.tags] == [
                "ifbench"
            ] * _N_GENS
            assert [tag["ready_weight_version"] for tag in selected.tags] == [
                0
            ] * _N_GENS

        _run(exercise())

    def test_borrow_and_repayment_remain_selectable_after_restore(self) -> None:
        async def exercise() -> None:
            dp = FakeDataPlaneClient()
            original = _make_buffer(dp)
            lender_id = original.reserve(
                weight_version=0,
                target_step=1,
                group_id="lender",
            )
            await original.commit(
                lender_id,
                _make_record(),
                start_weight_version=0,
                end_weight_version=0,
            )

            assert original.promote_ready_group(to_target_step=0) == 1

            repayment_id = original.reserve(
                weight_version=0,
                target_step=1,
                group_id="repayment",
            )
            await original.commit(
                repayment_id,
                _make_record(),
                start_weight_version=0,
                end_weight_version=0,
            )
            state = original.metadata_state_dict(saved_capacity=8)

            restored = _make_buffer(dp)
            await restored.load_state_dict(
                state,
                max_groups=8,
                expected_partition_id="rollout_data",
                expected_group_size=_N_GENS,
                expected_manifest_digest=state["manifest_digest"],
            )
            sampler = InOrderSampler(restored, max_lookahead_versions=1)
            sampler.restore_dispatch_index(1)

            borrowed, borrowed_count = await sampler.select(
                current_train_weight=0,
                min_prompt_groups=1,
                max_prompt_groups=1,
            )
            repaid, repaid_count = await sampler.select(
                current_train_weight=1,
                min_prompt_groups=1,
                max_prompt_groups=1,
            )

            assert borrowed is not None
            assert borrowed.sample_ids == ["lender_g0", "lender_g1"]
            assert borrowed_count == 1
            assert repaid is not None
            assert repaid.sample_ids == ["repayment_g0", "repayment_g1"]
            assert repaid_count == 1
            assert restored.group_ids == ()

        asyncio.run(exercise())

    def test_training_claim_is_reindexed_only_for_periodic_snapshot(self):
        dp = FakeDataPlaneClient()
        buf = _make_buffer(dp)
        group_id = buf.reserve(
            weight_version=3,
            target_step=4,
            group_id="claimed-group",
        )
        claimed_meta = _run(
            buf.commit(
                group_id,
                _make_record(),
                start_weight_version=3,
                end_weight_version=3,
            )
        )

        assert _run(buf.claim_for_training([0])) == 1
        assert buf.size() == 0
        claims = buf.training_owned_replay_groups()
        assert [group["group_id"] for group in claims] == ["claimed-group"]
        assert buf.metadata_state_dict(saved_capacity=8)["groups"] == []

        periodic_state = buf.metadata_state_dict(
            saved_capacity=8,
            already_claimed_groups=claims,
        )
        assert [group["meta"].sample_ids for group in periodic_state["groups"]] == [
            list(claimed_meta.sample_ids)
        ]
        assert dp.depth() == _N_GENS

        with pytest.raises(ValueError, match="unreleased=\\['claimed-group'\\]"):
            buf.release_training_claims([])
        assert [group["group_id"] for group in buf.training_owned_replay_groups()] == [
            "claimed-group"
        ]

        buf.release_training_claims([claims[0]["group_id"]])
        assert buf.training_owned_replay_groups() == []

    def test_duplicate_training_claim_indices_do_not_change_ownership(self):
        dp = FakeDataPlaneClient()
        buf = _make_buffer(dp)
        _add_group(buf, weight=3)

        with pytest.raises(ValueError, match="duplicate replay indices"):
            _run(buf.claim_for_training([0, 0]))

        assert buf.size() == 1
        assert buf.training_owned_replay_groups() == []
        assert dp.depth() == _N_GENS

    def test_snapshot_preserves_selection_order_across_training_chunks(self):
        dp = FakeDataPlaneClient()
        buf = _make_buffer(dp)
        metas = [_add_group(buf, weight=3) for _ in range(6)]

        async def exercise() -> None:
            await buf.claim_for_training([2, 0])
            await buf.claim_for_training([1])  # Original slot 3 after removal.
            claims = buf.training_owned_replay_groups()
            expected = [metas[i].sample_ids for i in (2, 0, 3, 1, 4, 5)]
            state = buf.metadata_state_dict(
                saved_capacity=6, already_claimed_groups=claims
            )
            assert [group["meta"].sample_ids for group in state["groups"]] == expected
            assert state["manifest_digest"] == replay_manifest_digest(state["groups"])
            assert buf.group_ids == tuple(_group_id_of(metas[i]) for i in (1, 4, 5))
            # A snapshot must not mutate live ownership or alias claim metadata.
            state["groups"][0]["meta"].sample_ids[0] = "mutated-copy"
            assert (
                buf.training_owned_replay_groups()[0]["meta"].sample_ids
                == metas[2].sample_ids
            )
            assert dp.depth() == 6 * _N_GENS

        asyncio.run(exercise())

    def test_snapshot_digest_binds_training_priority_order(self):
        buf = _make_buffer(FakeDataPlaneClient())
        for _ in range(4):
            _add_group(buf, weight=3)
        _run(buf.claim_for_training([0, 1]))
        state = buf.metadata_state_dict(
            saved_capacity=8, already_claimed_groups=buf.training_owned_replay_groups()
        )
        state["groups"].reverse()
        restored = _make_buffer(FakeDataPlaneClient())
        with pytest.raises(ValueError, match="digest does not match its contents"):
            _load(restored, state)
        assert restored.size() == 0

    @pytest.mark.parametrize("duplicate_id", [True, False])
    def test_snapshot_rejects_duplicate_already_claimed_groups(self, duplicate_id):
        buf = _make_buffer(FakeDataPlaneClient())
        _add_group(buf, weight=3)
        duplicate = buf.metadata_state_dict(saved_capacity=8)["groups"][0].copy()
        if not duplicate_id:
            duplicate["group_id"] = "different-group-same-samples"
        with pytest.raises(ValueError, match="duplicates"):
            buf.metadata_state_dict(
                saved_capacity=8, already_claimed_groups=[duplicate]
            )
        assert buf.size() == 1
        assert buf.training_owned_replay_groups() == []

    @pytest.mark.parametrize("duplicate_id", [True, False])
    def test_snapshot_rejects_duplicate_claimed_groups_without_ready_groups(
        self, duplicate_id: bool
    ) -> None:
        buf = _make_buffer(FakeDataPlaneClient())
        _add_group(buf, weight=3)
        _run(buf.claim_for_training([0]))
        claims = buf.training_owned_replay_groups()
        duplicate = claims[0].copy()
        if not duplicate_id:
            duplicate["group_id"] = "different-group-same-samples"

        with pytest.raises(ValueError, match="duplicates"):
            buf.metadata_state_dict(
                saved_capacity=8, already_claimed_groups=[*claims, duplicate]
            )

        assert buf.size() == 0
        assert buf.training_owned_replay_groups() == claims

    @pytest.mark.parametrize(
        "ready_count,claimed_count", [(8, 2), (8, 5), (8, 8), (7, 5)]
    )
    def test_restore_prioritizes_claims_without_waiting_for_admission(
        self, ready_count, claimed_count
    ):
        dp = FakeDataPlaneClient()
        buf = _make_buffer(dp)
        metas = [_add_group(buf, weight=3) for _ in range(ready_count)]
        if ready_count < 8:
            buf.reserve(weight_version=3, group_id="unfinished")

        async def exercise() -> None:
            # Full capacity, optionally including one unfinished reservation
            # omitted from the snapshot. Selection must not wait for admission.
            await buf.claim_for_training(list(range(claimed_count)))
            state = buf.metadata_state_dict(
                saved_capacity=8,
                already_claimed_groups=buf.training_owned_replay_groups(),
            )
            restored = _make_buffer(dp)
            await restored.load_state_dict(
                state,
                max_groups=8,
                expected_partition_id="rollout_data",
                expected_group_size=_N_GENS,
                expected_manifest_digest=state["manifest_digest"],
            )
            assert restored.training_owned_replay_groups() == []
            sampler = ReadyFirstSampler(restored, max_staleness_versions=1)
            sampler.restore_dispatch_index(4)  # Dispatch is gated at weight 3.
            admitted = asyncio.create_task(sampler.admit(trainer_version_fn=lambda: 3))
            await asyncio.sleep(0)
            assert not admitted.done()
            try:
                selected, count = await asyncio.wait_for(
                    sampler.select(
                        current_train_weight=3,
                        min_prompt_groups=1,
                        max_prompt_groups=claimed_count,
                    ),
                    timeout=1,
                )
                assert selected is not None
                assert count == claimed_count
                assert selected.sample_ids == [
                    sid for meta in metas[:claimed_count] for sid in meta.sample_ids
                ]
                assert len(restored.training_owned_replay_groups()) == claimed_count
                assert restored.size() == ready_count - claimed_count
                assert len(dp.put_calls) == ready_count  # No restore-time re-put.
                assert dp.depth() == ready_count * _N_GENS
            finally:
                admitted.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await admitted

        asyncio.run(exercise())

    def test_training_claim_keeps_stable_selection_while_barrier_waits(self):
        async def exercise() -> None:
            checkpoint_barrier = DataPlaneCheckpointBarrier()
            buf = _make_buffer(
                FakeDataPlaneClient(), checkpoint_barrier=checkpoint_barrier
            )
            unready_group_id = buf.reserve(weight_version=0, group_id="unready")
            ready_group_ids = [
                buf.reserve(weight_version=i, group_id=f"ready-{i}") for i in (1, 2)
            ]
            for i, group_id in enumerate(ready_group_ids, start=1):
                await buf.commit(
                    group_id,
                    _make_record(),
                    start_weight_version=i,
                    end_weight_version=i,
                )

            async with checkpoint_barrier.checkpoint():
                claim_task = asyncio.create_task(buf.claim_for_training([2]))
                await asyncio.sleep(0)
                assert buf.abort(unready_group_id) is True

            assert await claim_task == 1
            assert buf.group_ids == (ready_group_ids[0],)
            assert buf.training_owned_group_ids() == {ready_group_ids[1]}

        asyncio.run(exercise())

    def test_training_claim_rejects_negative_index(self):
        buf = _make_buffer(FakeDataPlaneClient())
        _add_group(buf, weight=3)

        with pytest.raises(IndexError, match="must be non-negative"):
            _run(buf.claim_for_training([-1]))

        assert buf.size() == 1
        assert buf.training_owned_group_ids() == set()

    def test_training_claim_rejects_out_of_range_index(self):
        buf = _make_buffer(FakeDataPlaneClient())
        _add_group(buf, weight=3)

        with pytest.raises(IndexError, match=r"out of range: 2; size=1"):
            _run(buf.claim_for_training([2]))

        assert buf.size() == 1
        assert buf.training_owned_group_ids() == set()

    def test_training_claim_requires_bound_checkpoint_barrier(self):
        buf = _make_buffer(FakeDataPlaneClient())
        _add_group(buf, weight=3)
        buf._data_plane_checkpoint_barrier = None

        with pytest.raises(RuntimeError, match="must be bound"):
            _run(buf.claim_for_training([0]))

    def test_training_claim_rejects_non_ready_group(self):
        buf = _make_buffer(FakeDataPlaneClient())
        buf.reserve(weight_version=3)

        with pytest.raises(RuntimeError, match="only ready replay groups"):
            _run(buf.claim_for_training([0]))

        assert buf.size() == 1
        assert buf.training_owned_group_ids() == set()

    def test_training_claim_release_rejects_unknown_and_duplicate_ids(self):
        buf = _make_buffer(FakeDataPlaneClient())

        with pytest.raises(ValueError, match=r"unknown=\['unknown'\]"):
            buf.release_training_claims(["unknown"])
        with pytest.raises(ValueError, match="duplicate group IDs"):
            buf.release_training_claims(["unknown", "unknown"])

    def test_metadata_state_dict_omits_tensors_and_data_plane_reads(self):
        dp = FakeDataPlaneClient()
        buf = _make_buffer(dp)
        metas = [_add_group(buf, weight=w) for w in (1, 2)]
        buf.reserve(weight_version=3)

        state = buf.metadata_state_dict(saved_capacity=8)

        assert state["schema_version"] == REPLAY_BUFFER_METADATA_SCHEMA_VERSION
        assert state["storage"] == REPLAY_BUFFER_METADATA_STORAGE
        assert len(state["groups"]) == 2
        assert all("fields_data" not in group for group in state["groups"])
        assert [group["meta"].sample_ids for group in state["groups"]] == [
            list(meta.sample_ids) for meta in metas
        ]
        assert state["manifest_digest"] == replay_manifest_digest(state["groups"])
        assert dp.get_calls == []

    @pytest.mark.parametrize("legacy", [False, True])
    def test_restored_and_fresh_rows_reach_advantage_stage(self, legacy: bool) -> None:
        saved_group = _make_group_entry("restored", weight=1)
        saved_meta = saved_group["meta"]
        fresh_group = _make_group_entry("fresh", weight=1)
        fresh_meta = fresh_group["meta"]
        for group in (saved_group, fresh_group):
            for tag in group["meta"].tags:
                tag[GROUP_ID_TAG] = group["group_id"]
        rows = {}
        for meta in (saved_meta, fresh_meta):
            for index, sample_id in enumerate(meta.sample_ids):
                placeholder = index == 0 and (meta is fresh_meta or not legacy)
                rows[sample_id] = {
                    "input_ids": torch.tensor([1, 2, 3]),
                    "input_lengths": torch.tensor(3),
                    "total_reward": torch.tensor(float(index)),
                    "token_mask": torch.zeros(3) if placeholder else torch.ones(3),
                    "sample_mask": torch.tensor(0.0 if placeholder else 1.0),
                    "mask_sample": torch.tensor(False),
                    "truncated": torch.tensor(False),
                }
                if meta is fresh_meta or not legacy:
                    rows[sample_id]["is_placeholder"] = torch.tensor(placeholder)
            meta.fields = list(rows[meta.sample_ids[0]])
        state = _make_metadata_envelope([saved_group])
        store = _RowStore(rows)
        buffer = _make_buffer(store)
        computer = AdvantageComputer(
            store,
            config=_config(
                algo=GRPOConfig(
                    num_generations_per_prompt=2,
                    seq_logprob_error_threshold=None,
                    masked_reward_policy="exclude_infra",
                )
            ),
            advantage_estimator=_RecordingEstimator(),
        )

        async def exercise() -> None:
            await buffer.load_state_dict(
                state,
                max_groups=8,
                expected_partition_id="rollout_data",
                expected_group_size=_N_GENS,
                expected_manifest_digest=state["manifest_digest"],
            )
            assert replay_manifest_digest(state["groups"]) == state["manifest_digest"]
            buffer.reserve(weight_version=1, group_id="fresh")
            await _commit_finalized(buffer, "fresh", fresh_meta, 1, 1)
            sampler = ReadyFirstSampler(buffer, max_staleness_versions=1)
            selected, count = await sampler.select(
                current_train_weight=1,
                min_prompt_groups=2,
                max_prompt_groups=2,
            )
            assert selected is not None
            assert count == 2
            outcome = await computer.run(AdvantageRequest(meta=selected))
            assert outcome.has_valid_training_tokens
            assert outcome.masking_stats is not None
            masking = new_masking_stats_accumulator()
            merge_stats_accumulator(masking, outcome.masking_stats)
            metrics = reduce_masking_stats(masking)
            assert metrics["masking/placeholder_rows"] == (1 if legacy else 2)
            assert metrics["masking/trained_rows"] == (3 if legacy else 2)

        _run(exercise())

    def test_legacy_marker_write_failure_does_not_publish_metadata(self) -> None:
        group = _make_group_entry("legacy", weight=1)
        group["meta"].fields.remove("is_placeholder")
        state = _make_metadata_envelope([group])
        client = FailAfterPutDataPlaneClient()
        buffer = _make_buffer(client)

        with pytest.raises(RuntimeError, match="injected put failure"):
            _load(buffer, state)

        assert buffer.meta_list == []
        assert "is_placeholder" not in group["meta"].fields
        assert client.put_calls[0]["sample_ids"] == group["meta"].sample_ids
        assert client.put_calls[0]["tags"] == group["meta"].tags
        marker = client.put_calls[0]["fields"]["is_placeholder"]
        assert marker.dtype == torch.bool
        assert not marker.any()

    def test_native_tq_round_trip_restores_index_without_reputting_rows(self):
        dp = FakeDataPlaneClient()
        buf = _make_buffer(dp)
        metas = [
            _add_group(
                buf,
                weight=1,
                rollout_metrics={
                    "gen_tokens/min": 3,
                    "total_turns": 2,
                    "per_worker_token_counts": {0: 7},
                },
            ),
            _add_group(buf, weight=2),
        ]
        state = buf.metadata_state_dict(saved_capacity=8)

        restored_dp = FakeDataPlaneClient()
        restored_buf = _make_buffer(restored_dp)
        restored = _load(
            restored_buf,
            state,
            expected_manifest_digest=state["manifest_digest"],
        )

        assert restored == 2
        assert restored_buf.start_weight_list == [1, 2]
        assert restored_buf.ready_list == [True, True]
        assert [meta.sample_ids for meta in restored_buf.meta_list] == [
            list(meta.sample_ids) for meta in metas
        ]
        assert restored_buf.meta_list[0].extra_info[ROLLOUT_METRICS] == [
            {
                "gen_tokens/min": 3,
                "total_turns": 2,
                "per_worker_token_counts": {0: 7},
            }
        ]
        assert restored_buf._rollout_ids_list == [
            list(meta.sample_ids) for meta in metas
        ]
        assert restored_buf._staging_keys_list == [None, None]
        assert restored_dp.put_calls == []

    def test_checkpoint_serialization_preserves_full_result_table(self):
        """Opt-in NeMo Gym tables remain usable after the torch checkpoint round trip."""
        gym_impl = AsyncNemoGymRolloutImpl(
            tokenizer=None,
            task_to_env={},
            num_generations_per_prompt=1,
            max_seq_len=16,
            max_rollout_turns=1,
            generation_config={
                "stop_strings": None,
                "stop_token_ids": None,
                "top_k": None,
            },
            log_full_result_tables=True,
        )
        rollout_metrics = gym_impl._compute_rollout_metrics(
            [
                Completion(
                    message_log=[
                        {"role": "user", "token_ids": [1]},
                        {"role": "assistant", "token_ids": [2]},
                    ],
                    env_extras={"reward": 1.0, "status": "completed"},
                    truncated=False,
                    reward=1.0,
                )
            ],
            "agent",
        )
        assert isinstance(rollout_metrics["agent/full_result"], Table)

        buf = _make_buffer(FakeDataPlaneClient())
        _add_group(buf, weight=1, rollout_metrics=rollout_metrics)

        payload = io.BytesIO()
        torch.save(buf.metadata_state_dict(saved_capacity=8), payload)
        payload.seek(0)
        restored_state = torch.load(payload, weights_only=False)

        restored_buf = _make_buffer(FakeDataPlaneClient())
        assert _load(restored_buf, restored_state) == 1
        restored_table = restored_buf.meta_list[0].extra_info[ROLLOUT_METRICS][0][
            "agent/full_result"
        ]
        assert isinstance(restored_table, Table)
        assert restored_table.columns == ["Full result"]
        assert restored_table.data == [['{"reward":1.0,"status":"completed"}']]

    def test_token_capture_round_trip_restores_staging_cleanup_ownership(self):
        plan = encode_route_plan(
            RouteAssemblyPlan(
                schema_version=ROUTE_PLAN_SCHEMA_VERSION,
                staging_partition="rollout_staging",
                spans=(RouteSpan("r0/on_chain", 0, 2, 2, 1, "0" * 64),),
                cleanup_staging_keys=("r0/on_chain", "r0/off_chain"),
                expected_token_length=2,
            )
        )
        group = _make_group_entry("g0", weight=1)
        group["meta"].tags = [{ROUTE_PLAN_TAG: plan} for _ in group["meta"].sample_ids]
        state = _make_metadata_envelope([group])

        restored = TQReplayBuffer(
            MultiPartitionFakeDataPlaneClient(),
            partition_id="rollout_data",
            pad_value_dict={"token_ids": 0},
            staging_partition_id="rollout_staging",
            include_message_violation_fields=False,
        )
        assert _load(restored, state) == 1

        assert restored._rollout_ids_list == [list(group["meta"].sample_ids)]
        assert restored._staging_keys_list == [["r0/on_chain", "r0/off_chain"]]

    def test_round_trip_preserves_end_weight_and_target_step(self):
        # start != end and a non-None target_step must survive the round-trip:
        # a load that swapped start/end or dropped target_step (the
        # InOrderSampler's selection key) would corrupt resume silently.
        dp = FakeDataPlaneClient()
        buf = _make_buffer(dp)
        _add_group(buf, weight=1, end_weight=2)
        _add_group(buf, weight=5, target_step=7)
        state = buf.metadata_state_dict(saved_capacity=8)

        buf2 = _make_buffer(FakeDataPlaneClient())
        assert _load(buf2, state) == 2

        assert buf2.start_weight_list == [1, 5]
        assert buf2.end_weight_list == [2, 5]
        assert buf2.target_step_list == [None, 7]

    def test_round_trip_empty_buffer(self):
        # Common resume shape: no group committed before the checkpoint.
        buf = _make_buffer(FakeDataPlaneClient())
        state = buf.metadata_state_dict(saved_capacity=8)
        assert state["groups"] == []

        dp2 = FakeDataPlaneClient()
        buf2 = _make_buffer(dp2)
        assert _load(buf2, state) == 0
        assert buf2.size() == 0
        assert dp2.put_calls == []

    def test_state_dict_skips_middle_unready(self):
        # An unready slot between two ready ones: the by-index skip must not
        # shift the neighbouring groups' fields.
        dp = FakeDataPlaneClient()
        buf = _make_buffer(dp)
        first = _add_group(buf, weight=1)
        buf.reserve(weight_version=2)  # in-flight, sandwiched
        third = _add_group(buf, weight=3)

        state = buf.metadata_state_dict(saved_capacity=8)

        assert [g["start_weight"] for g in state["groups"]] == [1, 3]
        assert [g["group_id"] for g in state["groups"]] == [
            _group_id_of(first),
            _group_id_of(third),
        ]
        assert [g["meta"].sample_ids for g in state["groups"]] == [
            list(first.sample_ids),
            list(third.sample_ids),
        ]

    def test_state_dict_skips_older_long_tail_unready_group(self):
        # Model a long-running rollout reserved on an older weight while newer
        # rollouts finish. Completed-rollout recovery must checkpoint only the
        # ready group; recovering the unfinished group belongs to partial-
        # rollout checkpointing.
        dp = FakeDataPlaneClient()
        buf = _make_buffer(dp)
        unfinished_group_id = buf.reserve(weight_version=1)
        completed = _add_group(buf, weight=7)

        state = buf.metadata_state_dict(saved_capacity=8)

        assert [g["start_weight"] for g in state["groups"]] == [7]
        assert [g["group_id"] for g in state["groups"]] == [_group_id_of(completed)]
        assert unfinished_group_id not in {
            group["group_id"] for group in state["groups"]
        }


class TestTQReplayBufferLoadPreflight:
    """Malformed envelopes raise ValueError before any DataPlane write."""

    def _assert_rejected(self, state: dict[str, Any], match: str, **load_kwargs):
        dp = FakeDataPlaneClient()
        buf = _make_buffer(dp)
        with pytest.raises(ValueError, match=match):
            _load(buf, state, **load_kwargs)
        assert dp.put_calls == []
        assert buf.size() == 0

    def test_missing_envelope_keys(self):
        self._assert_rejected({"groups": []}, match="missing required keys")

    def test_partition_id_mismatch(self):
        state = _make_metadata_envelope([], partition_id="other_partition")
        self._assert_rejected(state, match="partition_id mismatch")

    def test_group_missing_keys(self):
        state = _make_metadata_envelope([_make_group_entry("g0", weight=1)])
        del state["groups"][0]["group_id"]
        self._assert_rejected(state, match="group missing keys")

    def test_group_with_tensor_payload_is_rejected(self):
        group = _make_group_entry("g0", weight=1)
        group["fields_data"] = {"input_ids": torch.ones(2, 3)}
        state = _make_metadata_envelope([group])
        self._assert_rejected(state, match="must not contain fields_data")

    def test_group_misaligned_sequence_lengths(self):
        group = _make_group_entry("g0", weight=1, sequence_lengths=[3])
        self._assert_rejected(_make_metadata_envelope([group]), match="misaligned")

    def test_group_size_mismatch(self):
        state = _make_metadata_envelope([_make_group_entry("g0", weight=1, n=2)])
        self._assert_rejected(state, match="misaligned", expected_group_size=3)

    def test_duplicate_sample_ids_across_groups(self):
        g0 = _make_group_entry("g0", weight=1)
        g1 = _make_group_entry(
            "g1", weight=2, sample_ids=["g0_g0", "g1_g1"]
        )  # g0_g0 collides
        self._assert_rejected(
            _make_metadata_envelope([g0, g1]), match="duplicate sample_id"
        )

    def test_metadata_only_restore_rejects_tq_digest_mismatch(self):
        state = _make_metadata_envelope([_make_group_entry("g0", weight=1)])
        self._assert_rejected(
            state,
            match="does not match the loaded TQ checkpoint",
            expected_manifest_digest="wrong-digest",
        )

    def test_metadata_only_restore_rejects_capacity_truncation(self):
        state = _make_metadata_envelope(
            [_make_group_entry(f"g{w}", weight=w) for w in (1, 2, 3)]
        )
        dp = FakeDataPlaneClient()
        buf = _make_buffer(dp)

        with pytest.raises(ValueError) as exc_info:
            _load(
                buf,
                state,
                max_groups=2,
                expected_manifest_digest=state["manifest_digest"],
            )

        message = str(exc_info.value)
        assert "checkpoint=3, current=2" in message
        assert "async_rl.max_buffered_rollouts >= 3" in message
        assert "Deleting replay_buffer_metadata.pt" in message
        assert "skips loading the matching TQ checkpoint" in message
        assert "dataloader has already moved past them" in message
        assert dp.put_calls == []
        assert buf.size() == 0

    def test_over_capacity_with_target_stamps_is_still_rejected(self):
        # A capacity change alone is tolerated, but more groups than the new
        # capacity never are -- target_step stamps do not bypass that guard.
        state = _make_metadata_envelope(
            [
                _make_group_entry("g1", weight=1),
                _make_group_entry("g2", weight=2),
                _make_group_entry("g3", weight=3, target_step=3),
            ],
            saved_capacity=8,
        )
        buf = _make_buffer(FakeDataPlaneClient())

        with pytest.raises(ValueError, match="more replay groups than the current"):
            _load(buf, state, max_groups=2)

    def test_target_stamped_groups_within_capacity_load_fine(self):
        # The guard is scoped to the over-capacity case only.
        state = _make_metadata_envelope(
            [_make_group_entry(f"g{w}", weight=w, target_step=w) for w in (1, 2)],
            saved_capacity=8,
        )
        buf = _make_buffer(FakeDataPlaneClient())

        assert _load(buf, state, max_groups=2) == 2
        assert buf.target_step_list == [1, 2]


class TestForestReplayRestore:
    @pytest.mark.parametrize("segments", [[1], [3], [1, 1], [3, 1], [2, 1, 3]])
    @pytest.mark.parametrize("padding", [False, True])
    def test_serialized_round_trip_preserves_physical_rows_and_group_capacity(
        self, segments: list[int], padding: bool, tmp_path: Path
    ) -> None:
        groups = [
            _make_forest_group_entry(name, segments, padding=padding)
            for name in ("first", "second")
        ]
        # Exercise physical order independently of logical slot/segment order.
        groups[0]["meta"] = groups[0]["meta"].subset(
            list(reversed(range(groups[0]["meta"].size)))
        )
        state = _make_metadata_envelope(groups, saved_capacity=2)
        source = _make_buffer(FakeDataPlaneClient())
        assert (
            _load(source, state, max_groups=2, expected_group_size=len(segments)) == 2
        )
        path = tmp_path / "replay.pt"
        torch.save(source.metadata_state_dict(saved_capacity=2), path)
        restored_state = torch.load(path, weights_only=False)  # Trusted test bytes.
        dp = FakeDataPlaneClient()
        restored = _make_buffer(dp)
        assert (
            _load(
                restored,
                restored_state,
                max_groups=2,
                expected_group_size=len(segments),
            )
            == 2
        )
        assert restored.size() == 2  # Not the number of segments/padding rows.
        assert restored.start_weight_list == [3, 3]
        assert restored.end_weight_list == [3, 3]
        assert restored.target_step_list == [4, 4]
        assert restored.count_for_target_step(4) == 2
        assert restored.meta_list == [group["meta"] for group in groups]
        assert restored.metadata_state_dict(saved_capacity=2) == state
        assert dp.put_calls == dp.get_calls == dp.clear_calls == []

    @pytest.mark.parametrize(
        "corruption",
        [
            "partial_tags",
            "missing_owner",
            "missing_segment",
            "duplicate_segment",
            "wrong_owner",
            "wrong_row_id",
            "wrong_group_size",
            "wrong_group_id",
            "segment_count",
            "padding_owner",
            "padding_segment",
            "padding_count",
            "padding_only",
            "boolean_segment",
            "boolean_group_size",
            "duplicate_row_id",
        ],
    )
    def test_invalid_metadata_is_rejected_before_index_mutation(
        self, corruption: str
    ) -> None:
        group = _make_forest_group_entry("broken", [2, 1])
        meta = group["meta"]
        if corruption == "partial_tags":
            del meta.tags[0]["segment_count"]
        elif corruption == "missing_owner":
            group["meta"] = meta.subset([0, 1, 3])
        elif corruption == "missing_segment":
            group["meta"] = meta.subset([0, 2, 3])
        elif corruption == "duplicate_segment":
            meta.tags[1]["segment_index"] = 0
        elif corruption == "wrong_owner":
            meta.tags[0]["logical_rollout_id"] = "foreign_g0"
        elif corruption == "wrong_row_id":
            meta.sample_ids[0] = "foreign_g0_s0"
        elif corruption == "wrong_group_size":
            meta.tags[0]["logical_group_size"] = 3
        elif corruption == "wrong_group_id":
            group["group_id"] = "foreign"
        elif corruption == "segment_count":
            meta.tags[0]["segment_count"] = 3
        elif corruption == "padding_owner":
            meta.tags[-1]["logical_rollout_id"] = "broken_g0"
        elif corruption == "padding_segment":
            meta.tags[-1]["segment_index"] = 0
        elif corruption == "padding_count":
            meta.tags[-1]["segment_count"] = 1
        elif corruption == "padding_only":
            group["meta"] = meta.subset([3])
        elif corruption == "boolean_segment":
            meta.tags[0]["segment_index"] = False
        elif corruption == "boolean_group_size":
            meta.tags[0]["logical_group_size"] = True
        elif corruption == "duplicate_row_id":
            meta.sample_ids[1] = meta.sample_ids[0]
        # Recompute the digest so structural validation, not integrity mismatch,
        # rejects the bad group, even after an earlier sound group was validated.
        state = _make_metadata_envelope(
            [_make_forest_group_entry("sound", [1, 1]), group]
        )
        dp = FakeDataPlaneClient()
        buf = _make_buffer(dp)
        with pytest.raises(ValueError, match="Forest"):
            _load(buf, state)
        assert buf.size() == 0 and buf.meta_list == []
        assert dp.put_calls == dp.get_calls == dp.clear_calls == []

    def test_forest_restore_preserves_digest_and_capacity_checks(self) -> None:
        state = _make_metadata_envelope([_make_forest_group_entry("g", [3, 1])])
        for kwargs, message in [
            ({"max_groups": 0}, "more replay groups"),
            ({"expected_manifest_digest": "wrong"}, "loaded TQ checkpoint"),
        ]:
            buf = _make_buffer(FakeDataPlaneClient())
            with pytest.raises(ValueError, match=message):
                _load(buf, state, **kwargs)
            assert buf.size() == 0
        state["groups"][0]["meta"].sequence_lengths[0] += 1
        with pytest.raises(ValueError, match="digest does not match its contents"):
            _load(_make_buffer(FakeDataPlaneClient()), state)


class MultiPartitionFakeDataPlaneClient(FakeDataPlaneClient):
    """Fake DP client that tracks rows per partition (token-capture mode)."""

    def __init__(self) -> None:
        super().__init__(partition_id="rollout_data")
        self.rows_by_partition: dict[str, dict[str, Any]] = {}
        self.clear_calls_by_partition: list[tuple[str, list[str]]] = []

    def put_samples(self, sample_ids, partition_id, fields=None, tags=None):
        bucket = self.rows_by_partition.setdefault(partition_id, {})
        for i, sid in enumerate(sample_ids):
            bucket[sid] = {"tag": dict(tags[i]) if tags is not None else {}}
        return KVBatchMeta(
            partition_id=partition_id,
            task_name=None,
            sample_ids=list(sample_ids),
            fields=None,
            tags=[dict(t) for t in tags] if tags is not None else None,
        )

    def clear_samples(self, sample_ids, partition_id):
        ids = list(sample_ids) if sample_ids is not None else []
        self.clear_calls_by_partition.append((partition_id, ids))
        bucket = self.rows_by_partition.setdefault(partition_id, {})
        for sid in ids:
            bucket.pop(sid, None)


class TestTQReplayBufferTokenCaptureMode:
    """commit_finalized / abort / rollout_ids / staging-aware remove.

    All of these are uncalled on the legacy (token_capture.enabled=false)
    path; the existing test classes above are the legacy-invariance guard.
    """

    def _make_capture_buffer(self, dp) -> TQReplayBuffer:
        buf = TQReplayBuffer(
            dp,
            partition_id="rollout_data",
            pad_value_dict={"token_ids": 0},
            include_message_violation_fields=False,
            staging_partition_id="rollout_staging",
        )
        # Destructive ops (commit_finalized/remove) refuse to run unbound.
        buf.set_data_plane_checkpoint_barrier(DataPlaneCheckpointBarrier())
        return buf

    def test_reserve_records_rollout_ids(self):
        buf = self._make_capture_buffer(MultiPartitionFakeDataPlaneClient())
        buf.reserve(weight_version=1, rollout_ids=["g0_g0", "g0_g1"])
        assert buf._rollout_ids_list == [["g0_g0", "g0_g1"]]
        # Legacy reserve records None.
        buf.reserve(weight_version=1)
        assert buf._rollout_ids_list[1] is None

    def test_mutating_helpers_reject_expired_cut(self):
        buf = self._make_capture_buffer(MultiPartitionFakeDataPlaneClient())
        group_id = buf.reserve(weight_version=1, rollout_ids=["r0"])
        meta = KVBatchMeta(
            partition_id="rollout_data",
            task_name=None,
            sample_ids=[f"{group_id}_g0"],
            fields=None,
        )

        async def get_expired_cut():
            barrier = buf._data_plane_checkpoint_barrier
            assert barrier is not None
            async with barrier.mutation() as cut:
                return cut

        cut = _run(get_expired_cut())
        with pytest.raises(RuntimeError, match="no longer active"):
            _run(buf.clear_staging_keys(cut, []))
        with pytest.raises(RuntimeError, match="no longer active"):
            _run(buf.commit_finalized(cut, group_id, meta, 1, 1))
        with pytest.raises(RuntimeError, match="no longer active"):
            _run(
                buf._remove_groups_unlocked(
                    cut,
                    [group_id],
                    clear_data_plane=False,
                )
            )

    def test_commit_finalized_fills_slot_with_group_min_wv(self):
        dp = MultiPartitionFakeDataPlaneClient()
        buf = self._make_capture_buffer(dp)
        buf.set_trainer_version_provider(lambda: 8)
        group_id = buf.reserve(weight_version=4, rollout_ids=["r0", "r1"])
        # The finalizer published its own rows; commit_finalized only fills the slot.
        meta = KVBatchMeta(
            partition_id="rollout_data",
            task_name=None,
            sample_ids=[f"{group_id}_g0", f"{group_id}_g1"],
            fields=None,
        )
        _run(
            _commit_finalized(
                buf,
                group_id,
                meta,
                group_min_wv=3,
                group_max_wv=5,
                staging_keys=["r0/c1", "r0/c2", "r1/c1"],
            )
        )
        assert buf.ready_list == [True]
        assert buf.start_weight_list == [3]  # oldest call version, not reserve-time 4
        assert buf.end_weight_list == [5]
        assert [tag["ready_weight_version"] for tag in meta.tags] == [8, 8]
        assert buf.meta_list[0] is meta
        assert buf._staging_keys_list == [["r0/c1", "r0/c2", "r1/c1"]]
        # No tensorize/put happened here.
        assert dp.rows_by_partition.get("rollout_data") is None

    def test_commit_finalized_raises_for_evicted_slot(self):
        buf = self._make_capture_buffer(MultiPartitionFakeDataPlaneClient())
        meta = KVBatchMeta(
            partition_id="rollout_data", task_name=None, sample_ids=[], fields=None
        )
        with pytest.raises(ValueError, match="no live slot"):
            _run(_commit_finalized(buf, "ghost", meta, 0, 0))

    @pytest.mark.parametrize("evict_target", [False, True])
    def test_commit_finalized_rechecks_slot_after_enrichment(self, evict_target):
        async def exercise():
            buf = self._make_capture_buffer(MultiPartitionFakeDataPlaneClient())
            previous = buf.reserve(weight_version=1)
            target = buf.reserve(weight_version=2)
            meta = KVBatchMeta(
                partition_id="rollout_data",
                task_name="train",
                sample_ids=[f"{target}_g0"],
                fields=["input_ids"],
            )
            buf.train_data_prep_enabled = True
            async with buf.data_plane_checkpoint_barrier.mutation() as cut:
                committed = await buf.commit_finalized(cut, target, meta, 2, 3)
            assert committed is meta
            assert buf.claim_train_data_prep() == (target, meta, None)
            if evict_target:
                assert not buf.abort(target)
            else:
                assert buf.abort(previous)
            enriched = meta.with_fields(["teacher_reference_logprobs"])
            await buf.complete_train_data_prep(target, enriched)
            if evict_target:
                assert buf.group_ids == (previous, target)
                assert buf.meta_list == [None, enriched]
                assert buf.ready_list == [False, True]
            else:
                assert buf.group_ids == (target,)
                assert buf.meta_list == [enriched]
                assert buf.ready_list == [True]

        _run(exercise())

    def test_commit_finalized_verifies_full_plan_manifest_ownership(self):
        dp = MultiPartitionFakeDataPlaneClient()
        buf = self._make_capture_buffer(dp)
        group_id = buf.reserve(weight_version=1, rollout_ids=["r0"])
        plan = encode_route_plan(
            RouteAssemblyPlan(
                schema_version=ROUTE_PLAN_SCHEMA_VERSION,
                staging_partition="rollout_staging",
                spans=(RouteSpan("r0/on_chain", 0, 2, 2, 1, "0" * 64),),
                cleanup_staging_keys=("r0/on_chain", "r0/off_chain"),
                expected_token_length=2,
            )
        )
        meta = KVBatchMeta(
            partition_id="rollout_data",
            task_name="train",
            sample_ids=["r0"],
            fields=["input_ids"],
            tags=[{ROUTE_PLAN_TAG: plan}],
        )

        with pytest.raises(ValueError, match="ownership does not match"):
            _run(
                _commit_finalized(
                    buf,
                    group_id,
                    meta,
                    group_min_wv=1,
                    group_max_wv=1,
                    staging_keys=["r0/on_chain"],
                )
            )

        assert buf.size() == 1
        assert buf.ready_list == [False]

    def test_abort_drops_unready_slot_only(self):
        dp = MultiPartitionFakeDataPlaneClient()
        buf = self._make_capture_buffer(dp)
        gid_unready = buf.reserve(weight_version=1)
        gid_ready = buf.reserve(weight_version=1)
        _run(
            buf.commit(
                gid_ready,
                _make_record(),
                start_weight_version=1,
                end_weight_version=1,
            )
        )
        assert buf.abort(gid_unready) is True
        assert buf.size() == 1
        # Ready slots and unknown ids are not abortable.
        assert buf.abort(gid_ready) is False
        assert buf.abort("ghost") is False
        assert buf.size() == 1

    def test_remove_clears_staging_rows_alongside_canonical(self):
        dp = MultiPartitionFakeDataPlaneClient()
        buf = self._make_capture_buffer(dp)
        group_id = buf.reserve(weight_version=1, rollout_ids=["r0"])
        meta = KVBatchMeta(
            partition_id="rollout_data",
            task_name=None,
            sample_ids=[f"{group_id}_g0"],
            fields=None,
        )
        _run(
            _commit_finalized(
                buf,
                group_id,
                meta,
                group_min_wv=1,
                group_max_wv=1,
                staging_keys=["r0/c1", "r0/c2"],
            )
        )
        n = _run(buf.remove([0], remove_in_dp=True))
        assert n == 1
        assert ("rollout_data", [f"{group_id}_g0"]) in dp.clear_calls_by_partition
        assert ("rollout_staging", ["r0/c1", "r0/c2"]) in dp.clear_calls_by_partition

    def test_remove_without_staging_partition_skips_staging_clear(self):
        dp = MultiPartitionFakeDataPlaneClient()
        buf = TQReplayBuffer(
            dp,
            partition_id="rollout_data",
            pad_value_dict={"token_ids": 0},
            include_message_violation_fields=False,
        )
        buf.set_data_plane_checkpoint_barrier(DataPlaneCheckpointBarrier())
        group_id = buf.reserve(weight_version=1)
        meta = KVBatchMeta(
            partition_id="rollout_data",
            task_name=None,
            sample_ids=[f"{group_id}_g0"],
            fields=None,
        )
        _run(_commit_finalized(buf, group_id, meta, 1, 1))
        _run(buf.remove([0], remove_in_dp=True))
        partitions_cleared = {p for p, _ in dp.clear_calls_by_partition}
        assert partitions_cleared == {"rollout_data"}

    def test_cleanup_failure_retains_buffer_ownership(self):
        class FailingStagingCleanupClient(MultiPartitionFakeDataPlaneClient):
            def clear_samples(self, sample_ids, partition_id):
                if partition_id == "rollout_staging":
                    raise RuntimeError("injected staging cleanup failure")
                return super().clear_samples(sample_ids, partition_id)

        dp = FailingStagingCleanupClient()
        buf = self._make_capture_buffer(dp)
        group_id = buf.reserve(weight_version=1, rollout_ids=["r0"])
        meta = KVBatchMeta(
            partition_id="rollout_data",
            task_name="train",
            sample_ids=["r0"],
            fields=None,
        )
        _run(
            _commit_finalized(
                buf,
                group_id,
                meta,
                group_min_wv=1,
                group_max_wv=1,
                staging_keys=["r0/c1"],
            )
        )

        with pytest.raises(RuntimeError, match="retained replay-buffer ownership"):
            _run(buf.remove([0], remove_in_dp=True))

        assert buf.size() == 1
        assert buf._staging_keys_list == [["r0/c1"]]


class TestTQReplayBufferEvictedCommit:
    def test_commit_on_evicted_slot_writes_nothing(self):
        """The pre-write check: an evicted group must not orphan rows."""
        dp = FakeDataPlaneClient()
        buf = _make_buffer(dp)
        group_id = buf.reserve(weight_version=1)
        _run(buf.remove([0], remove_in_dp=False))

        with pytest.raises(ValueError, match="no live slot"):
            _run(
                buf.commit(
                    group_id,
                    _make_record(),
                    start_weight_version=1,
                    end_weight_version=1,
                )
            )
        assert dp.put_calls == []
        assert dp.depth() == 0

    def test_commit_evicted_during_write_unwrites_rows(self):
        """Eviction interleaving with the awaited put must clear the rows."""

        class EvictDuringPut(FakeDataPlaneClient):
            def __init__(self):
                super().__init__()
                self.buf: TQReplayBuffer | None = None

            async def put_samples(
                self, sample_ids, partition_id, fields=None, tags=None
            ):
                result = FakeDataPlaneClient.put_samples(
                    self, sample_ids, partition_id, fields=fields, tags=tags
                )
                # Simulate another task evicting the slot mid-write. Barrier
                # sections are deliberately non-reentrant within one task, but
                # independent mutation tasks may overlap when no checkpoint is
                # active.
                await asyncio.create_task(self.buf.remove([0], remove_in_dp=False))
                return result

        dp = EvictDuringPut()
        buf = _make_buffer(dp)
        dp.buf = buf
        group_id = buf.reserve(weight_version=1)

        with pytest.raises(ValueError, match="evicted during"):
            _run(
                buf.commit(
                    group_id,
                    _make_record(),
                    start_weight_version=1,
                    end_weight_version=1,
                )
            )
        # The written rows were un-written.
        assert dp.depth() == 0
        assert len(dp.clear_calls) == 1


class RewardColumnDataPlaneClient(FakeDataPlaneClient):
    """Keeps the ``reward/<name>`` value written for each sample."""

    def __init__(self) -> None:
        super().__init__()
        self.reward_columns: dict[str, dict[str, float]] = {}

    def put_samples(
        self,
        sample_ids: list[str],
        partition_id: str,
        fields: Any = None,
        tags: list[dict[str, Any]] | None = None,
    ) -> KVBatchMeta:
        meta = super().put_samples(sample_ids, partition_id, fields, tags)
        for name in fields.keys():
            if name.startswith("reward/"):
                column = self.reward_columns.setdefault(name, {})
                column.update(zip(sample_ids, fields[name].tolist()))
        return meta


class TestTQReplayBufferRewardComponentFill:
    """Groups claimed together end up with the same reward component columns."""

    @pytest.fixture(autouse=True)
    def _component_converter(self, monkeypatch):
        def convert(record: PromptGroupRecord, **kwargs: Any) -> BatchedDataDict[Any]:
            del kwargs
            batch = BatchedDataDict[Any](
                {
                    "input_ids": torch.ones((2, 3), dtype=torch.long),
                    "input_lengths": torch.full((2,), 3, dtype=torch.long),
                    "total_reward": torch.zeros(2, dtype=torch.float32),
                }
            )
            for name, values in record.metadata.items():
                batch[name] = torch.tensor(values, dtype=torch.float32)
            return batch

        monkeypatch.setattr(_replay_buffer_module, "record_to_train_batch", convert)

    @staticmethod
    def _add(buf: TQReplayBuffer, components: dict[str, list[float]]) -> KVBatchMeta:
        record = _make_record()
        record.metadata.update(components)
        group_id = buf.reserve(weight_version=0, target_step=None)
        return _run(
            buf.commit(group_id, record, start_weight_version=0, end_weight_version=0)
        )

    @staticmethod
    def _column(
        dp: RewardColumnDataPlaneClient, name: str, metas: list[KVBatchMeta]
    ) -> list[float]:
        return [
            dp.reward_columns[name][sample_id]
            for meta in metas
            for sample_id in meta.sample_ids
        ]

    def test_claim_zero_fills_a_group_without_components(self):
        dp = RewardColumnDataPlaneClient()
        buf = _make_buffer(dp)
        with_components = self._add(
            buf, {"reward/a": [1.0, 0.0], "reward/b": [1.0, 0.0]}
        )
        without = self._add(buf, {})

        assert _run(buf.claim_for_training([0, 1])) == 2

        fill = dp.put_calls[-1]
        assert len(dp.put_calls) == 3
        assert fill["sample_ids"] == without.sample_ids
        assert sorted(fill["fields"].keys()) == ["reward/a", "reward/b"]
        assert fill["fields"]["reward/a"].dtype == torch.float32
        metas = [with_components, without]
        assert self._column(dp, "reward/a", metas) == [1.0, 0.0, 0.0, 0.0]
        assert self._column(dp, "reward/b", metas) == [1.0, 0.0, 0.0, 0.0]
        claimed_fields = [
            group["meta"].fields for group in buf.training_owned_replay_groups()
        ]
        assert all({"reward/a", "reward/b"} <= set(fields) for fields in claimed_fields)

    def test_claim_fills_the_union_of_differing_components(self):
        dp = RewardColumnDataPlaneClient()
        buf = _make_buffer(dp)
        metas = [
            self._add(buf, {"reward/a": [1.0, 2.0]}),
            self._add(buf, {"reward/b": [3.0, 4.0]}),
        ]

        _run(buf.claim_for_training([0, 1]))

        assert self._column(dp, "reward/a", metas) == [1.0, 2.0, 0.0, 0.0]
        assert self._column(dp, "reward/b", metas) == [0.0, 0.0, 3.0, 4.0]

    @pytest.mark.parametrize(
        "components",
        [{}, {"reward/a": [1.0, 0.0], "reward/b": [0.0, 1.0]}],
        ids=["all_scalar", "all_complete"],
    )
    def test_claim_writes_nothing_when_no_column_is_missing(self, components):
        dp = RewardColumnDataPlaneClient()
        buf = _make_buffer(dp)
        self._add(buf, components)
        self._add(buf, components)

        _run(buf.claim_for_training([0, 1]))

        assert len(dp.put_calls) == 2

    def test_selected_rows_all_have_the_selected_component_columns(self):
        dp = RewardColumnDataPlaneClient()
        buf = _make_buffer(dp)
        self._add(buf, {"reward/a": [1.0, 0.0], "reward/b": [1.0, 0.0]})
        self._add(buf, {})
        sampler = WindowedSampler(buf, max_staleness_versions=0)

        meta, num_groups = _run(
            sampler.select(
                current_train_weight=0, min_prompt_groups=2, max_prompt_groups=2
            )
        )

        assert num_groups == 2
        component_fields = [
            field for field in meta.fields if field.startswith("reward/")
        ]
        assert component_fields == ["reward/a", "reward/b"]
        for field in component_fields:
            assert [dp.reward_columns[field][s] for s in meta.sample_ids] == [
                1.0,
                0.0,
                0.0,
                0.0,
            ]

    def test_failed_claim_does_not_write_phantom_reward_components_to_ready_siblings(
        self,
    ):
        dp = RewardColumnDataPlaneClient()
        buf = _make_buffer(dp)
        self._add(buf, {"reward/a": [1.0, 0.0]})
        without = self._add(buf, {})
        buf.reserve(weight_version=0, target_step=None)

        with pytest.raises(RuntimeError, match="only ready replay groups"):
            _run(buf.claim_for_training([0, 1, 2]))

        assert len(dp.put_calls) == 2
        assert "reward/a" not in (buf.meta_list[1].fields or [])
        assert not any(
            s in dp.reward_columns.get("reward/a", {}) for s in without.sample_ids
        )
