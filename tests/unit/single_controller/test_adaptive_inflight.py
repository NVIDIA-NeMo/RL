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
from types import SimpleNamespace

import pytest

from nemo_rl.algorithms import adaptive_inflight
from nemo_rl.algorithms.adaptive_inflight import (
    AdaptiveInflight,
    AdaptiveInflightConfig,
    AdaptiveReplayCapacity,
)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("lag", "ready", "wait", "direction"),
    [
        (1, 0, 0.0, 1),  # A saturated producer can grow inside the wait budget.
        (1, 0, 4.0, 1),
        (4, 0, 4.0, 0),  # At the cap, even excessive waiting cannot grow it.
        (6, 2, 4.0, -1),
        (1, 24, 0.0, -1),  # A surplus drains before its age hits the cap.
    ],
)
async def test_admission_after_optimizer_step(monkeypatch, lag, ready, wait, direction):
    cfg = AdaptiveInflightConfig(min_groups=2, initial_groups=10, max_groups=50)
    clock = 0.0
    monkeypatch.setattr(
        adaptive_inflight, "time", SimpleNamespace(monotonic=lambda: clock)
    )
    gate = AdaptiveInflight(cfg, restarting=False)
    replay = gate.startup_replay_capacity(batch_groups=8, maximum=64)
    for _ in range(10):
        await gate.acquire()

    gate.start_window(1, committed_total=40, zero_variance_total=30)
    pending = asyncio.create_task(gate.acquire())
    await asyncio.sleep(0)
    assert not pending.done()
    clock = 10.0
    metrics = gate.observe_step(
        wait_seconds=wait,
        sample_lags=[lag] * 8,
        ready_groups=ready,
        chunk_groups=2,
        committed_total=42,
        zero_variance_total=36,
        trained_groups=8,
        replay_capacity=replay,
    )
    delta = gate.limit - 10
    assert (delta > 0) - (delta < 0) == direction
    assert cfg.min_groups <= gate.limit <= cfg.max_groups
    assert metrics["adaptive_inflight/window_group_acceptance"] == 0.25
    if lag == 4:
        assert metrics["adaptive_inflight/growth_vetoed_by_lag_gate"] == 1

    if direction == 1:
        assert await asyncio.wait_for(pending, 1)
        gate.release()
    else:
        for _ in range(10 - gate.limit):
            gate.release()
            await asyncio.sleep(0)
            assert not pending.done()
        gate.release()
        assert await asyncio.wait_for(pending, 1)


@pytest.mark.asyncio
async def test_pooled_median_vetoes_growth_until_stale_rows_age_out(monkeypatch):
    clock = 0.0
    monkeypatch.setattr(
        adaptive_inflight, "time", SimpleNamespace(monotonic=lambda: clock)
    )
    gate = AdaptiveInflight(
        AdaptiveInflightConfig(
            min_groups=1, initial_groups=1, max_groups=10, rolling_window_steps=2
        ),
        restarting=False,
    )
    replay = gate.startup_replay_capacity(batch_groups=4, maximum=32)
    await gate.acquire()
    pending = asyncio.create_task(gate.acquire())
    await asyncio.sleep(0)
    for index, (lags, expected_p50) in enumerate([([7] * 5, 7), ([0], 7), ([0], 0)]):
        clock += 90  # Checkpoint work between the observation intervals.
        gate.start_window(0, committed_total=100 * index, zero_variance_total=0)
        clock += 10
        metrics = gate.observe_step(
            wait_seconds=3,
            sample_lags=lags,
            ready_groups=0,
            chunk_groups=1,
            committed_total=100 * index + 1,
            zero_variance_total=2,
            trained_groups=4,
            replay_capacity=replay,
        )
        assert metrics["adaptive_inflight/window_median_lag"] == expected_p50
        assert metrics["adaptive_inflight/window_wait_fraction"] == 0.3
        assert metrics["adaptive_inflight/window_committed_groups"] == min(index + 1, 2)
        if index < 2:
            assert gate.limit == 1
    assert gate.limit > 1 and await asyncio.wait_for(pending, 1)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("saved", "expected"), [(None, 8), (0, 0), (2, 4), (15, 15), (64, 32)]
)
async def test_independent_generation_and_replay_restore(saved, expected):
    gate = AdaptiveInflight(
        AdaptiveInflightConfig(
            min_groups=4, initial_groups=16, max_groups=32, restart_initial_groups=8
        ),
        restarting=True,
    )
    if saved == 0:
        with pytest.raises(ValueError, match="checkpoint generation limit"):
            gate.restore_generation_limit(saved)
        return
    gate.restore_generation_limit(saved)
    replay = gate.startup_replay_capacity(
        batch_groups=12, maximum=36, saved_replay_capacity=35
    )
    await replay.reserve_restored(31)
    for _ in range(4):
        assert not replay.locked()
        await replay.acquire()
    assert replay.locked() and replay.limit == 35 and gate.limit == expected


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


def test_replay_capacity_never_falls_below_one_batch_or_exceeds_storage():
    config = AdaptiveInflightConfig(
        initial_groups=6, max_groups=10, restart_replay_headroom_groups=2
    )
    gate = AdaptiveInflight(config, restarting=True)
    with pytest.raises(ValueError, match="one optimizer batch"):
        gate.startup_replay_capacity(batch_groups=8, maximum=7)
    with pytest.raises(ValueError, match="checkpoint replay capacity"):
        gate.startup_replay_capacity(
            batch_groups=8, maximum=16, saved_replay_capacity=0
        )
    capacities = [
        gate.startup_replay_capacity(
            batch_groups=8, maximum=16, saved_replay_capacity=saved
        ).limit
        for saved in (None, 4, 13, 30)
    ]
    assert capacities == [10, 10, 13, 16]


@pytest.mark.asyncio
async def test_ten_minute_restart_ramp(monkeypatch):
    now = 0.0
    monkeypatch.setattr(
        adaptive_inflight, "time", SimpleNamespace(monotonic=lambda: now)
    )
    config = AdaptiveInflightConfig(
        initial_groups=20, max_groups=160, restart_ramp_seconds=600
    )
    assert AdaptiveInflight(config, restarting=False).effective_limit == 20
    gate = AdaptiveInflight(config, restarting=True)
    gate.restore_generation_limit(120)
    replay = gate.startup_replay_capacity(
        batch_groups=32, maximum=256, saved_replay_capacity=200
    )

    now = 1200.0
    pending = asyncio.create_task(gate.acquire())
    await asyncio.sleep(0)
    assert gate.effective_limit == 0 and not pending.done()
    for elapsed, expected in [(150, 30), (300, 60), (599, 119), (600, 120)]:
        now = 1200.0 + elapsed
        assert gate.effective_limit == expected
        assert (gate.limit, replay.limit) == (120, 200)
    pending.cancel()
    with pytest.raises(asyncio.CancelledError):
        await pending
    assert await asyncio.wait_for(gate.acquire(), timeout=1)
    gate.release()


@pytest.mark.asyncio
async def test_restart_ramp_opens_slots_without_a_completion_or_update():
    gate = AdaptiveInflight(
        AdaptiveInflightConfig(initial_groups=3, restart_ramp_seconds=0.06),
        restarting=True,
    )
    await asyncio.wait_for(
        asyncio.gather(*(gate.acquire() for _ in range(3))), timeout=2
    )
    assert gate.effective_limit == 3
    extra = asyncio.create_task(gate.acquire())
    await asyncio.sleep(0)
    assert not extra.done()
    gate.release()
    await asyncio.wait_for(extra, timeout=1)
    for _ in range(3):
        gate.release()


@pytest.mark.asyncio
async def test_restart_ramp_pauses_for_lag_without_catching_up(monkeypatch):
    now = 0.0
    monkeypatch.setattr(
        adaptive_inflight, "time", SimpleNamespace(monotonic=lambda: now)
    )
    gate = AdaptiveInflight(
        AdaptiveInflightConfig(
            initial_groups=100, restart_ramp_seconds=100, rolling_window_steps=1
        ),
        restarting=True,
    )
    replay = gate.startup_replay_capacity(batch_groups=4, maximum=256)

    def observe(lag: int) -> dict[str, float]:
        return gate.observe_step(
            wait_seconds=0,
            sample_lags=[lag],
            ready_groups=0,
            chunk_groups=4,
            committed_total=0,
            zero_variance_total=0,
            trained_groups=4,
            replay_capacity=replay,
        )

    # Even a stale batch restored before dispatch must let one producer run.
    assert observe(4)["adaptive_inflight/effective_generation_limit"] == 0
    first = asyncio.create_task(gate.acquire())
    await asyncio.sleep(0)
    now = 20
    assert gate.effective_limit == 1
    assert observe(1)["adaptive_inflight/restart_ramp_lag_paused"] == 0
    await asyncio.wait_for(first, timeout=1)
    now = 40
    assert observe(4)["adaptive_inflight/effective_generation_limit"] == 21
    now = 140
    assert gate.effective_limit == 21
    observe(1)
    now = 150
    assert gate.effective_limit == 31
    gate.release()


@pytest.mark.parametrize("seconds", [-1, float("nan"), float("inf")])
def test_restart_ramp_requires_finite_nonnegative_duration(seconds):
    with pytest.raises(ValueError, match="restart_ramp_seconds"):
        AdaptiveInflightConfig(restart_ramp_seconds=seconds)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("usage", "lag", "ready", "direction"),
    [
        (0.79, 1, 0, 1),
        (0.80, 1, 0, 0),
        (0.81, 1, 0, 0),
        (None, 1, 0, 0),
        (0.79, 4, 0, 0),
        (0.95, 6, 2, -1),
    ],
)
async def test_kv_guard_only_vetoes_generation_growth(
    monkeypatch, usage, lag, ready, direction
):
    now = 0.0
    monkeypatch.setattr(
        adaptive_inflight, "time", SimpleNamespace(monotonic=lambda: now)
    )
    gate = AdaptiveInflight(
        AdaptiveInflightConfig(
            min_groups=2,
            initial_groups=10,
            max_groups=50,
            rolling_window_steps=1,
            max_mean_kv_cache_usage=0.80,
        ),
        restarting=False,
    )
    replay = gate.startup_replay_capacity(
        batch_groups=8, maximum=64, saved_replay_capacity=18
    )
    for _ in range(10):
        await gate.acquire()
    gate.start_window(1, committed_total=40, zero_variance_total=30)
    pending = asyncio.create_task(gate.acquire())
    await asyncio.sleep(0)
    try:
        now = 10
        gate.observe_kv_cache_usage(usage)
        metrics = gate.observe_step(
            wait_seconds=4,
            sample_lags=[lag] * 8,
            replay_capacity=replay,
            ready_groups=ready,
            chunk_groups=2,
            committed_total=42,
            zero_variance_total=36,
            trained_groups=8,
        )
        assert (gate.limit > 10) - (gate.limit < 10) == direction
        allows = usage is not None and usage < 0.80
        assert metrics["adaptive_inflight/kv_cache_allows_growth"] == allows
        assert metrics["adaptive_inflight/growth_vetoed_by_kv_cache"] == (
            not allows and ready == 0
        )
        if lag == 1 and not allows:
            assert replay.limit > 18
    finally:
        pending.cancel()
        await asyncio.gather(pending, return_exceptions=True)


@pytest.mark.asyncio
async def test_kv_polls_pause_and_resume_the_restart_ramp_between_steps(monkeypatch):
    now = 0.0
    monkeypatch.setattr(
        adaptive_inflight, "time", SimpleNamespace(monotonic=lambda: now)
    )
    gate = AdaptiveInflight(
        AdaptiveInflightConfig(
            min_groups=1,
            initial_groups=100,
            max_groups=100,
            restart_ramp_seconds=100,
            max_mean_kv_cache_usage=0.80,
        ),
        restarting=True,
    )
    first = asyncio.create_task(gate.acquire())
    await asyncio.sleep(0)
    now = 20
    assert gate.effective_limit == 1
    gate.observe_kv_cache_usage(0.50)
    await asyncio.wait_for(first, 1)
    now = 30
    gate.observe_kv_cache_usage(0.80)
    assert gate.effective_limit == 11
    now = 100
    gate.observe_kv_cache_usage(None)
    assert gate.effective_limit == 11
    gate.observe_kv_cache_usage(0.79)
    now = 110
    assert gate.effective_limit == 21
    gate.release()
