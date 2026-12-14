# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import asyncio

import pytest

from nemo_rl.experience.semi_async_rollout_gate import (
    RolloutAdmission,
    SemiAsyncRolloutGate,
    TailOverlap,
)


def test_tail_continues_during_training_but_refit_waits_for_it():
    async def run():
        now = 0.0
        gate = SemiAsyncRolloutGate(asyncio.Event(), 1, clock=lambda: now)
        gate.publish(7)
        primary_started, primary_done, tail_started, tail_done = [
            asyncio.Event() for _ in range(4)
        ]

        async def group(started, done, admission):
            async with gate.admit() as route:
                assert route == admission
                started.set()
                await done.wait()

        tail = asyncio.create_task(
            group(tail_started, tail_done, RolloutAdmission(7, True))
        )
        await tail_started.wait()
        primary = asyncio.create_task(
            group(primary_started, primary_done, RolloutAdmission(7, False))
        )
        await primary_started.wait()

        handoff = asyncio.create_task(gate.close_primary(1))
        await asyncio.sleep(0)
        with pytest.raises(RuntimeError, match="primary pool drains"):
            gate.start_training()
        assert not handoff.done()
        primary_done.set()
        await asyncio.gather(primary, handoff)
        gate.start_training()

        next_started = asyncio.Event()
        next_done = asyncio.Event()
        next_done.set()
        next_group = asyncio.create_task(
            group(next_started, next_done, RolloutAdmission(8, True))
        )
        refit = asyncio.create_task(gate.close_and_drain(1))
        await asyncio.sleep(0)
        assert not refit.done() and not next_started.is_set()
        with pytest.raises(RuntimeError, match="Both rollout pools must be idle"):
            gate.publish(8)

        now = 2.0
        tail_done.set()
        await asyncio.gather(tail, refit)
        now = 3.0
        assert gate.finish_training() == TailOverlap(1, 1, 2.0)
        gate.publish(8)
        await next_group

    asyncio.run(run())


def test_overlap_metric_excludes_environment_waits_from_generation_time():
    async def run():
        now = 0.0
        gate = SemiAsyncRolloutGate(asyncio.Event(), 1, clock=lambda: now)
        gate.publish(3)
        started, generate, generated, finish = [asyncio.Event() for _ in range(4)]

        async def tail_group():
            async with gate.admit() as admission:
                assert admission.use_tail_pool
                started.set()
                await generate.wait()
                with gate.track_tail_generation():
                    await generated.wait()
                await finish.wait()

        tail = asyncio.create_task(tail_group())
        await started.wait()
        await gate.close_primary(1)
        gate.start_training()
        now = 2.0
        generate.set()
        await asyncio.sleep(0)
        now = 3.0
        generated.set()
        await asyncio.sleep(0)
        now = 5.0
        finish.set()
        await tail
        assert gate.finish_training() == TailOverlap(1, 1, 5.0, 1.0)
        await gate.close_and_drain(1)

    asyncio.run(run())


@pytest.mark.parametrize("failure", ["timeout", "cancelled"])
def test_unconfirmed_tail_drain_prevents_publish(failure):
    async def run():
        gate = SemiAsyncRolloutGate(asyncio.Event(), 1)
        gate.publish(7)
        started = asyncio.Event()

        async def tail_group():
            async with gate.admit():
                started.set()
                await asyncio.Future()

        tail = asyncio.create_task(tail_group())
        await started.wait()
        await gate.close_primary(1)
        if failure == "timeout":
            with pytest.raises(TimeoutError):
                await gate.close_and_drain(0)
        tail.cancel()
        with pytest.raises(asyncio.CancelledError):
            await tail
        if failure == "cancelled":
            with pytest.raises(RuntimeError, match="unconfirmed rollout drain"):
                await gate.close_and_drain(1)
        with pytest.raises(RuntimeError, match="unconfirmed drain"):
            gate.publish(8)

    asyncio.run(run())


def test_primary_group_limit_caps_primary_without_blocking_tail():
    async def run():
        budget = [1]
        gate = SemiAsyncRolloutGate(
            asyncio.Event(), 1, primary_group_limit=lambda: budget[0]
        )
        gate.publish(1)
        p1_started, p1_done = asyncio.Event(), asyncio.Event()
        p2_started, p2_done = asyncio.Event(), asyncio.Event()
        t1_started, t1_done = asyncio.Event(), asyncio.Event()

        async def run_group(prefer_tail, started, done):
            async with gate.admit(prefer_tail=prefer_tail) as route:
                started.set()
                await done.wait()
                return route

        p1 = asyncio.create_task(run_group(False, p1_started, p1_done))
        await p1_started.wait()

        # Second primary prompt parks because primary_group_limit is 1.
        p2 = asyncio.create_task(run_group(False, p2_started, p2_done))
        await asyncio.sleep(0)
        assert not p2_started.is_set()

        # Tail prompt still enters immediately even while primary is at its cap.
        t1 = asyncio.create_task(run_group(True, t1_started, t1_done))
        await t1_started.wait()

        # Simulate p1 committing to the replay buffer before exiting admit().
        budget[0] = 0
        p1_done.set()
        assert await p1 == RolloutAdmission(1, False)
        await asyncio.sleep(0)
        assert not p2_started.is_set()

        await gate.close_primary(1)
        gate.start_training()
        t1_done.set()
        assert await t1 == RolloutAdmission(1, True)
        gate.finish_training()
        await gate.close_and_drain(1)

        # Next version with budget=1 admits p2.
        budget[0] = 1
        gate.publish(2)
        await p2_started.wait()
        p2_done.set()
        assert await p2 == RolloutAdmission(2, False)

    asyncio.run(run())


def test_continuous_tail_admits_during_training_and_pauses_in_place_for_refit():
    async def run():
        now = 0.0
        train_budget = [2]
        gate = SemiAsyncRolloutGate(
            asyncio.Event(),
            4,
            primary_group_limit=lambda: 1,
            tail_training_group_limit=lambda: train_budget[0],
            continuous_tail=True,
            clock=lambda: now,
        )
        gate.publish(1)

        t1_started, t1_done = asyncio.Event(), asyncio.Event()
        t2_started, t2_done = asyncio.Event(), asyncio.Event()
        t3_started, t3_done = asyncio.Event(), asyncio.Event()

        async def run_group(prefer_tail, started, done):
            async with gate.admit(prefer_tail=prefer_tail) as route:
                started.set()
                await done.wait()
                return route

        t1 = asyncio.create_task(run_group(True, t1_started, t1_done))
        await t1_started.wait()

        # Closing primary leaves tail open during training.
        await gate.close_primary(1)
        gate.start_training()

        # Even a prefer_tail=False prompt uses free tail slots during training up to train_budget=2.
        t2 = asyncio.create_task(run_group(False, t2_started, t2_done))
        await t2_started.wait()
        t3 = asyncio.create_task(run_group(False, t3_started, t3_done))
        await asyncio.sleep(0)
        assert not t3_started.is_set()

        now = 2.0
        overlap = gate.finish_training()
        assert overlap.group_overlap_seconds == 2.0

        # Pausing tail for version 2 keeps version-1 tail groups in flight (min_keep=1).
        await gate.pause_tail(1, drain_older_than=1)
        gate.resume_tail(2)

        # While primary is still refitting, new tail prompt admits on version 2 once budget opens.
        train_budget[0] = 3
        gate.notify_capacity_changed()
        await t3_started.wait()

        # Publishing version 2 succeeds even while tail groups are active.
        gate.publish(2)

        # Next refit to version 3 (min_keep=2) must drain version-1 groups (t1, t2) but NOT t3 (v2).
        await gate.close_primary(1)
        gate.start_training()
        gate.finish_training()
        pause_v3 = asyncio.create_task(gate.pause_tail(1, drain_older_than=2))
        await asyncio.sleep(0)
        assert not pause_v3.done()
        t1_done.set()
        t2_done.set()
        assert await t1 == RolloutAdmission(1, True)
        assert await t2 == RolloutAdmission(1, True)
        await pause_v3

        # t3 (v2) stayed alive across v3 pause!
        t3_done.set()
        assert await t3 == RolloutAdmission(2, True)
        gate.publish(3)

        # wait_for_tail_at_or_older blocks until expiring v3 tail group completes
        # while allowing newer v4 tail admissions to continue in parallel.
        t4_started, t4_done = asyncio.Event(), asyncio.Event()
        t4 = asyncio.create_task(run_group(True, t4_started, t4_done))
        await t4_started.wait()
        assert gate.has_tail_at_or_older(3)
        assert not gate.has_tail_at_or_older(2)
        wait_expiring = asyncio.create_task(gate.wait_for_tail_at_or_older(3, 1))
        await asyncio.sleep(0)
        assert not wait_expiring.done()
        t4_done.set()
        assert await t4 == RolloutAdmission(3, True)
        await wait_expiring
        assert not gate.has_tail_at_or_older(3)

    asyncio.run(run())
