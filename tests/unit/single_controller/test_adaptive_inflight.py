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

"""Rolling admission, lag precedence, and replay restore tests."""

import asyncio
from functools import partial
from unittest.mock import Mock

import pytest

from nemo_rl.algorithms import adaptive_inflight
from nemo_rl.algorithms.adaptive_inflight import (
    AdaptiveInflight,
    AdaptiveInflightConfig,
    AdaptiveReplayCapacity,
)
from nemo_rl.experience.rollout_manager import RolloutStats


_make_gate = partial(
    AdaptiveInflight, restarting=False, batch_groups=4, max_replay_groups=256
)


@pytest.fixture
def clock(monkeypatch):
    monotonic = Mock(return_value=0.0)
    monkeypatch.setattr(adaptive_inflight, "monotonic", monotonic)
    return monotonic


async def _blocked_acquire(gate: AdaptiveInflight) -> asyncio.Task[bool]:
    pending = asyncio.create_task(gate.acquire())
    await asyncio.sleep(0)
    assert not pending.done()
    return pending


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("lag", "ready", "wait", "direction", "kv_guard", "usage"),
    [
        # A saturated producer can grow inside the wait budget.
        (1, 0, 0.0, 1, False, None),
        (1, 0, 4.0, 1, False, None),
        # At the cap, even excessive waiting cannot grow it.
        (4, 0, 4.0, 0, False, None),
        (6, 2, 4.0, -1, False, None),
        (1, 24, 0.0, -1, False, None),  # A surplus drains before its age hits the cap.
        (1, 0, 4.0, 1, True, 0.79),
        (1, 0, 4.0, 0, True, 0.80),
        (1, 0, 4.0, 0, True, 0.81),
        (1, 0, 4.0, 0, True, None),
        (4, 0, 4.0, 0, True, 0.79),
        (6, 2, 4.0, -1, True, 0.95),
    ],
)
async def test_admission_after_optimizer_step(
    clock, lag, ready, wait, direction, kv_guard, usage
):
    cfg = AdaptiveInflightConfig(
        min_groups=2,
        initial_groups=10,
        max_groups=50,
        rolling_window_steps=1 if kv_guard else 3,
        max_mean_kv_cache_usage=0.80 if kv_guard else None,
    )
    gate = _make_gate(cfg, batch_groups=8, max_replay_groups=64)
    for _ in range(10):
        await gate.acquire()

    gate.start_window(1, RolloutStats(committed=40, zero_variance_groups=30))
    pending = await _blocked_acquire(gate)
    clock.return_value = 10.0
    if kv_guard:
        gate.observe_kv_cache_usage(usage)
    metrics = gate.observe_step(
        wait_seconds=wait,
        sample_lags=[lag] * 8,
        ready_groups=ready,
        chunk_groups=2,
        stats=RolloutStats(committed=42, zero_variance_groups=36),
        trained_groups=8,
    )
    delta = gate.limit - 10
    assert (delta > 0) - (delta < 0) == direction
    assert cfg.min_groups <= gate.limit <= cfg.max_groups
    assert metrics["adaptive_inflight/window_group_acceptance"] == 0.25
    if lag == 4:
        assert metrics["adaptive_inflight/growth_vetoed_by_lag_gate"] == 1

    if kv_guard:
        allows = usage is not None and usage < 0.80
        assert metrics["adaptive_inflight/kv_cache_allows_growth"] == allows
        assert metrics["adaptive_inflight/growth_vetoed_by_kv_cache"] == (
            not allows and ready == 0
        )
        if lag == 1 and not allows:
            assert gate.replay_capacity.limit > 18

    if direction <= 0:
        for _ in range(10 - gate.limit):
            gate.release()
            await asyncio.sleep(0)
            assert not pending.done()
        gate.release()
    assert await asyncio.wait_for(pending, 1)
    gate.release()


@pytest.mark.asyncio
async def test_pooled_median_vetoes_growth_until_stale_rows_age_out(clock):
    cfg = AdaptiveInflightConfig(
        initial_groups=1, max_groups=10, rolling_window_steps=2
    )
    gate = _make_gate(cfg, max_replay_groups=32)
    await gate.acquire()
    pending = await _blocked_acquire(gate)
    for index, (lags, expected_p50) in enumerate([([7] * 5, 7), ([0], 7), ([0], 0)]):
        clock.return_value += 90  # Checkpoint work between the observation intervals.
        gate.start_window(0, RolloutStats(committed=100 * index))
        clock.return_value += 10
        metrics = gate.observe_step(
            wait_seconds=3,
            sample_lags=lags,
            ready_groups=0,
            chunk_groups=1,
            stats=RolloutStats(committed=100 * index + 1, zero_variance_groups=2),
            trained_groups=4,
        )
        assert metrics["adaptive_inflight/window_median_lag"] == expected_p50
        assert metrics["adaptive_inflight/window_wait_fraction"] == 0.3
        assert metrics["adaptive_inflight/window_committed_groups"] == min(index + 1, 2)
        if index < 2:
            assert gate.limit == 1
    assert gate.limit > 1 and await asyncio.wait_for(pending, 1)


@pytest.fixture
def restore():
    config = AdaptiveInflightConfig(
        min_groups=4,
        initial_groups=16,
        max_groups=32,
        restart_initial_groups=8,
        restart_replay_headroom_groups=2,
    )
    return partial(
        _make_gate, config, restarting=True, batch_groups=8, max_replay_groups=36
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("generation", "replay", "expected"),
    [
        (None, 35, (8, 35)),  # Legacy checkpoint uses the restart generation fallback.
        (
            2,
            4,
            (4, 10),
        ),  # Replay always fits a batch plus the configured warmup headroom.
        (15, 13, (15, 13)),
        (64, 40, (32, 36)),
        (None, None, (8, 10)),
    ],
)
async def test_independent_generation_and_replay_restore(
    restore, generation, replay, expected
):
    gate = restore(saved_generation_limit=generation, saved_replay_capacity=replay)
    budget = gate.replay_capacity
    assert (gate.limit, budget.limit) == expected
    await budget.reserve_restored(budget.limit - 4)
    for _ in range(4):
        assert not budget.locked()
        await budget.acquire()
    assert budget.locked()


@pytest.mark.parametrize(
    ("override", "error"),
    [
        ({"max_replay_groups": 7}, "one optimizer batch"),
        ({"saved_replay_capacity": 0}, "checkpoint replay capacity"),
        ({"saved_generation_limit": 0}, "checkpoint generation limit"),
    ],
)
def test_invalid_checkpoint_budgets(restore, override, error):
    with pytest.raises(ValueError, match=error):
        restore(**override)


@pytest.mark.asyncio
async def test_restored_backlog_above_replay_budget_is_charged_before_new_generation():
    replay = AdaptiveReplayCapacity(initial=4, maximum=10)
    await replay.reserve_restored(7)
    replay.release()
    replay.grow(2)
    assert replay.locked()
    replay.release()
    await asyncio.wait_for(replay.acquire(), 1)
    assert replay.locked()


@pytest.mark.asyncio
async def test_ten_minute_restart_ramp(clock):
    config = AdaptiveInflightConfig(
        initial_groups=20, max_groups=160, restart_ramp_seconds=600
    )
    assert _make_gate(config, batch_groups=32).effective_limit == 20
    gate = _make_gate(
        config,
        restarting=True,
        batch_groups=32,
        saved_generation_limit=120,
        saved_replay_capacity=200,
    )

    clock.return_value = 1200.0
    pending = await _blocked_acquire(gate)
    assert gate.effective_limit == 0
    for elapsed, expected in [(150, 30), (300, 60), (599, 119), (600, 120)]:
        clock.return_value = 1200.0 + elapsed
        assert gate.effective_limit == expected
        assert (gate.limit, gate.replay_capacity.limit) == (120, 200)
    pending.cancel()
    with pytest.raises(asyncio.CancelledError):
        await pending
    assert await asyncio.wait_for(gate.acquire(), timeout=1)
    gate.release()


@pytest.mark.asyncio
async def test_restart_ramp_opens_slots_without_a_completion_or_update():
    cfg = AdaptiveInflightConfig(initial_groups=3, restart_ramp_seconds=0.06)
    gate = _make_gate(cfg, restarting=True)
    await asyncio.wait_for(
        asyncio.gather(*(gate.acquire() for _ in range(3))), timeout=2
    )
    assert gate.effective_limit == 3
    extra = await _blocked_acquire(gate)
    gate.release()
    await asyncio.wait_for(extra, timeout=1)
    for _ in range(3):
        gate.release()


@pytest.mark.asyncio
@pytest.mark.parametrize("guard", ["lag", "kv_cache"])
async def test_guard_pauses_and_resumes_the_restart_ramp(clock, guard):
    cfg = AdaptiveInflightConfig(
        initial_groups=100,
        restart_ramp_seconds=100,
        rolling_window_steps=1,
        max_mean_kv_cache_usage=0.80 if guard == "kv_cache" else None,
    )
    gate = _make_gate(cfg, restarting=True)

    def update_guard(blocked: bool) -> None:
        if guard == "kv_cache":
            gate.observe_kv_cache_usage(0.80 if blocked else 0.79)
        else:
            metrics = gate.observe_step(
                wait_seconds=0,
                sample_lags=[4 if blocked else 1],
                ready_groups=0,
                chunk_groups=4,
                stats=RolloutStats(),
                trained_groups=4,
            )
            assert metrics["adaptive_inflight/restart_ramp_lag_paused"] == blocked
            assert (
                metrics["adaptive_inflight/effective_generation_limit"]
                == gate.effective_limit
            )

    # A stale restored batch or missing KV poll must still let one producer run.
    if guard == "lag":
        update_guard(True)
    assert gate.effective_limit == 0
    first = await _blocked_acquire(gate)
    clock.return_value = 20
    assert gate.effective_limit == 1
    update_guard(False)
    await asyncio.wait_for(first, 1)
    clock.return_value = 40
    update_guard(True)
    assert gate.effective_limit == 21
    clock.return_value = 140
    if guard == "kv_cache":
        gate.observe_kv_cache_usage(None)
    assert gate.effective_limit == 21
    update_guard(False)
    clock.return_value = 150
    assert gate.effective_limit == 31
    gate.release()
