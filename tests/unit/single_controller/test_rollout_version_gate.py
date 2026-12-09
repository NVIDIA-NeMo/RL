# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import asyncio

import pytest

from nemo_rl.experience.rollout_version_gate import RolloutVersionGate


def test_group_finishes_on_old_weights_before_next_version_is_admitted():
    async def run():
        permitted, started, finish = (asyncio.Event() for _ in range(3))
        gate = RolloutVersionGate(permitted)
        gate.publish(4)
        events = []

        async def old_group():
            async with gate.admit() as version:
                events.append(("first call", version))
                started.set()
                await finish.wait()
                events.append(("last call", version))

        async def refit():
            await gate.close_and_drain(1)
            events.append(("refit", 5))
            gate.publish(5)

        async def new_group():
            async with gate.admit() as version:
                events.append(("new group", version))

        old = asyncio.create_task(old_group())
        await started.wait()
        sync = asyncio.create_task(refit())
        await asyncio.sleep(0)
        new = asyncio.create_task(new_group())
        await asyncio.sleep(0)
        assert not permitted.is_set() and not sync.done()
        finish.set()
        await asyncio.gather(old, sync, new)
        assert events == [
            ("first call", 4),
            ("last call", 4),
            ("refit", 5),
            ("new group", 5),
        ]

    asyncio.run(run())


def test_timeout_leaves_gate_closed():
    async def run():
        permitted = asyncio.Event()
        gate = RolloutVersionGate(permitted)
        gate.publish(4)
        async with gate.admit():
            with pytest.raises(TimeoutError, match="did not drain"):
                await gate.close_and_drain(0)
        assert not permitted.is_set()
        with pytest.raises(RuntimeError, match="unconfirmed drain"):
            gate.publish(5)

    asyncio.run(run())


def test_cancelled_rollout_is_not_a_confirmed_drain():
    async def run():
        permitted = asyncio.Event()
        gate = RolloutVersionGate(permitted)
        gate.publish(4)
        with pytest.raises(asyncio.CancelledError):
            async with gate.admit():
                raise asyncio.CancelledError
        with pytest.raises(RuntimeError, match="drain was not confirmed"):
            await gate.close_and_drain(1)
        assert not permitted.is_set()

    asyncio.run(run())
