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

"""Adjust generation admissions using trainer starvation and consumed policy lag."""

import asyncio
import math
from collections import Counter, deque
from collections.abc import Sequence
from contextlib import suppress
from dataclasses import dataclass
from time import monotonic
from typing import TYPE_CHECKING, Annotated, Self

from pydantic import BaseModel, Field, NonNegativeInt, PositiveInt, model_validator

if TYPE_CHECKING:
    from nemo_rl.experience.rollout_manager import RolloutStats

UnitInterval = Annotated[float, Field(ge=0, le=1, allow_inf_nan=False)]


class AdaptiveInflightConfig(BaseModel, extra="forbid"):
    """When enabled, these group bounds replace the fixed max_inflight_prompts."""

    enabled: bool = True
    # Tolerated data-wait fraction. Exceeding it allows a quicker correction.
    max_wait_fraction: UnitInterval = 0.10
    # Median age of consumed rows in policy versions at which growth stops.
    target_median_lag: NonNegativeInt = 4
    # Fraction of rollout-engine KV cache occupied at which generation growth stops.
    max_mean_kv_cache_usage: UnitInterval | None = None
    initial_groups: PositiveInt = 32
    # Fallback for checkpoints without a saved generation limit.
    restart_initial_groups: PositiveInt | None = None
    min_groups: PositiveInt = 1
    max_groups: PositiveInt = 256
    # Pool the last N optimizer steps; update the limits after each one.
    rolling_window_steps: PositiveInt = 3
    # Extra replay slots above one optimizer batch during restart warm-up.
    restart_replay_headroom_groups: NonNegativeInt = 0
    # Wall-clock seconds to open generation slots from zero to the restored limit.
    # Starts at the first admission after recovery. Zero disables the ramp.
    restart_ramp_seconds: Annotated[float, Field(ge=0, allow_inf_nan=False)] = 0
    # Completed policy updates before the first resize on a checkpoint restart.
    restart_warmup_steps: NonNegativeInt = 1

    @model_validator(mode="after")
    def _validate_bounds(self) -> Self:
        if not self.min_groups <= self.initial_groups <= self.max_groups:
            raise ValueError("Expected min_groups <= initial_groups <= max_groups")
        if self.restart_initial_groups is not None and not (
            self.min_groups <= self.restart_initial_groups <= self.max_groups
        ):
            raise ValueError("restart_initial_groups must be within the group bounds")
        return self


class AdaptiveReplayCapacity(asyncio.Semaphore):
    """Budget outstanding groups until consumption, rejection, or eviction."""

    def __init__(self, *, initial: int, maximum: int) -> None:
        self.limit = min(initial, maximum)
        self._maximum = maximum
        self._excess = 0
        super().__init__(self.limit)

    async def reserve_restored(self, groups: int) -> None:
        """Charge the restored backlog before any producer or consumer runs."""
        for _ in range(min(groups, self.limit)):
            await self.acquire()
        self._excess = max(0, groups - self.limit)

    def release(self) -> None:
        if self._excess:
            self._excess -= 1
        else:
            super().release()

    def grow(self, groups: int) -> None:
        increment = min(groups, self._maximum - self.limit)
        self.limit += increment
        for _ in range(increment):
            self.release()


def _saved_budget(name: str, value: int | None) -> int | None:
    if value is not None and (type(value) is not int or value < 1):
        raise ValueError(f"Invalid checkpoint {name}: {value!r}")
    return value


def _median_lag(counts: Counter[int]) -> int | None:
    """Nearest-rank p50 of the consumed rows in a step or observation window."""
    rank = (counts.total() + 1) // 2
    for lag, rows in sorted(counts.items()):
        rank -= rows
        if rank <= 0:
            return lag
    return None


@dataclass
class _Observation:
    wall: float
    wait: float
    slot_seconds: float
    committed: int
    filtered: int
    trained: int
    lags: Counter[int]

    @classmethod
    def pool(cls, history: deque["_Observation"]) -> "_Observation":
        lags: Counter[int] = Counter()
        for step in history:
            lags.update(step.lags)
        return cls(
            wall=sum(step.wall for step in history),
            wait=sum(step.wait for step in history),
            slot_seconds=sum(step.slot_seconds for step in history),
            committed=sum(step.committed for step in history),
            filtered=sum(step.filtered for step in history),
            trained=sum(step.trained for step in history),
            lags=lags,
        )


@dataclass
class _RestartGenerationRamp:
    """Generation ceiling measured from first dispatch, excluding time held by a growth guard."""

    duration: float
    target: int
    last_observation: float | None = None
    elapsed_at_observation: float = 0.0
    paused: bool = False

    def elapsed(self, now: float) -> float:
        if self.last_observation is None:
            return 0.0
        elapsed = self.elapsed_at_observation + (now - self.last_observation)
        if self.paused:
            # Even a trainer that consumed a fully restored batch must be able to generate the next one.
            return min(
                elapsed, max(self.elapsed_at_observation, self.duration / self.target)
            )
        return elapsed

    def observe(self, now: float, *, paused: bool) -> None:
        if self.last_observation is not None:
            self.elapsed_at_observation = self.elapsed(now)
            self.last_observation = now
        self.paused = paused

    def ceiling(self, now: float) -> int:
        elapsed = self.elapsed(now)
        slots = int(min(1.0, elapsed / self.duration) * self.target)
        # A held clock must still open the first slot at its deadline, including at a rounded floating-point boundary.
        return max(1, slots) if elapsed >= self.duration / self.target else slots


class AdaptiveInflight:
    """One event-loop-local admission gate shared by rollout and trainer pumps."""

    def __init__(
        self,
        config: AdaptiveInflightConfig,
        *,
        restarting: bool,
        batch_groups: int,
        max_replay_groups: int,
        saved_generation_limit: int | None = None,
        saved_replay_capacity: int | None = None,
    ) -> None:
        self.config = config
        restart_limit = config.restart_initial_groups if restarting else None
        saved = _saved_budget("generation limit", saved_generation_limit)
        self.limit = restart_limit or config.initial_groups
        if saved is not None:
            self.limit = max(config.min_groups, min(saved, config.max_groups))
        self.warmup_remaining = config.restart_warmup_steps if restarting else 0
        if max_replay_groups < batch_groups:
            raise ValueError("max_buffered_rollouts must fit one optimizer batch")
        floor = batch_groups
        initial = self.limit + batch_groups
        if self.warmup_remaining:
            floor += config.restart_replay_headroom_groups
            initial = self.limit
        initial = _saved_budget("replay capacity", saved_replay_capacity) or initial
        self.replay_capacity = AdaptiveReplayCapacity(
            initial=max(initial, floor),
            maximum=max_replay_groups,
        )
        self._lag_blocked = False
        self._kv_cache_usage: float | None = None
        self._ramp = None
        if restarting and config.restart_ramp_seconds > 0:
            self._ramp = _RestartGenerationRamp(
                config.restart_ramp_seconds,
                self.limit,
                paused=not self._kv_cache_allows_growth,
            )
        self._in_use = 0
        self._admission_lock = asyncio.Lock()
        self._capacity_changed = asyncio.Event()
        self._saw_pressure = False
        self._slot_seconds = 0.0
        self._observation_started = self._occupancy_updated = monotonic()
        self._initial_ready: int | None = None
        self._committed_at_start = 0
        self._filtered_at_start = 0
        self._history: deque[_Observation] = deque(maxlen=config.rolling_window_steps)

    @property
    def _kv_cache_allows_growth(self) -> bool:
        cap = self.config.max_mean_kv_cache_usage
        return cap is None or (
            self._kv_cache_usage is not None and self._kv_cache_usage < cap
        )

    def observe_kv_cache_usage(self, mean_usage: float | None) -> None:
        """Update from a rollout telemetry poll, including polls without a complete sample."""
        allowed = self._kv_cache_allows_growth
        self._kv_cache_usage = mean_usage
        if allowed != self._kv_cache_allows_growth:
            self._observe_ramp(monotonic())

    def _observe_ramp(self, now: float) -> _RestartGenerationRamp | None:
        ramp = self._active_ramp(now)
        if ramp is not None:
            ramp.observe(
                now, paused=self._lag_blocked or not self._kv_cache_allows_growth
            )
            self._capacity_changed.set()
        return ramp

    def _record_occupancy(self) -> float:
        now = monotonic()
        self._slot_seconds += self._in_use * (now - self._occupancy_updated)
        self._occupancy_updated = now
        return now

    def _active_ramp(self, now: float) -> _RestartGenerationRamp | None:
        if self._ramp is not None and self._ramp.elapsed(now) >= self._ramp.duration:
            self._ramp = None
        return self._ramp

    @property
    def effective_limit(self) -> int:
        now = monotonic()
        ramp = self._active_ramp(now)
        if ramp is not None:
            return min(self.limit, ramp.ceiling(now))
        return self.limit

    async def acquire(self) -> bool:
        # FIFO entrants share a single event waiter. A smaller cap never revokes
        # a live group's permit, including one transferred to a dispatch task.
        async with self._admission_lock:
            if self._ramp is not None and self._ramp.last_observation is None:
                self._ramp.last_observation = monotonic()
            while self._in_use >= self.effective_limit:
                self._saw_pressure = True
                self._capacity_changed.clear()
                ramp = self._ramp
                timeout = None
                if (
                    ramp is not None
                    and (not ramp.paused or self._in_use == 0)
                    and self._in_use < min(self.limit, ramp.target)
                ):
                    # The next clock deadline opens a slot without a release or optimizer update.
                    next_slot = (self._in_use + 1) * (ramp.duration / ramp.target)
                    timeout = max(0.0, next_slot - ramp.elapsed(monotonic()))
                with suppress(TimeoutError):
                    await asyncio.wait_for(self._capacity_changed.wait(), timeout)
            self._record_occupancy()
            self._in_use += 1
            return True

    def release(self) -> None:
        self._record_occupancy()
        self._in_use -= 1
        if self._in_use < self.limit:
            self._capacity_changed.set()

    def start_window(self, ready_groups: int, stats: "RolloutStats") -> None:
        self._initial_ready = ready_groups
        self._saw_pressure = self._admission_lock.locked()
        # Start work and commit counters together to exclude cold fill, restores and inter-step checkpoints.
        self._observation_started = self._occupancy_updated = monotonic()
        self._slot_seconds = 0.0
        self._committed_at_start = stats.committed
        self._filtered_at_start = stats.zero_variance_groups

    def observe_step(
        self,
        *,
        wait_seconds: float,
        sample_lags: Sequence[int],
        ready_groups: int,
        chunk_groups: int,
        stats: "RolloutStats",
        trained_groups: int,
    ) -> dict[str, float]:
        """Pool seconds and tagged rows across updates before resizing the gate."""
        now = self._record_occupancy()
        step = _Observation(
            wall=now - self._observation_started,
            wait=wait_seconds,
            slot_seconds=self._slot_seconds,
            committed=stats.committed - self._committed_at_start,
            filtered=stats.zero_variance_groups - self._filtered_at_start,
            trained=trained_groups,
            lags=Counter(lag for lag in sample_lags if lag >= 0),
        )
        self._history.append(step)
        window = _Observation.pool(self._history)
        step_lag = _median_lag(step.lags)
        window_lag = _median_lag(window.lags)
        self.warmup_remaining = max(0, self.warmup_remaining - 1)
        wait_fraction = window.wait / window.wall if window.wall > 0 else 0.0
        committed = window.committed
        decided = committed + window.filtered
        previous_limit = self.limit
        # A stale or untagged latest step vetoes a fresh pooled median.
        lag_cap = self.config.target_median_lag
        lag_allows_growth = (
            step_lag is not None
            and window_lag is not None
            and max(step_lag, window_lag) < lag_cap
        )
        over_wait_budget = wait_fraction > self.config.max_wait_fraction
        self._lag_blocked = not lag_allows_growth
        ramp = self._observe_ramp(now)
        kv_allows_growth = self._kv_cache_allows_growth
        deficit = chunk_groups - ready_groups
        shortage = not self.warmup_remaining and deficit > 0 and window.wall > 0
        evaluate_growth = shortage and self._saw_pressure and ramp is None
        can_drain = not self.warmup_remaining and deficit < 0
        busy_seconds = window.wall - window.wait
        proposed_limit = previous_limit
        if (
            (evaluate_growth or can_drain)
            and committed >= chunk_groups
            and busy_seconds > 0
            and window.slot_seconds > 0
        ):
            # Supply no-wait trainer demand and replenish one chunk. Slot cost includes rejects.
            demand = window.trained / busy_seconds + deficit / window.wall
            required = demand * window.slot_seconds / committed
            bounded = max(self.config.min_groups, min(required, self.config.max_groups))
            # One observation adjusts at most one generation turnover.
            fraction = min(1.0, step.wall * decided / window.slot_seconds)
            rolling = self.config.rolling_window_steps
            if not over_wait_budget or len(self._history) < rolling:
                fraction = min(fraction, 1 / rolling)
            target = round(self.limit + fraction * (bounded - self.limit))
            if evaluate_growth:
                proposed_limit = max(self.limit, target)
                if lag_allows_growth and kv_allows_growth:
                    self.limit = proposed_limit
            else:
                proposed_limit = self.limit = min(self.limit, target)
            if self.limit > previous_limit:
                self._capacity_changed.set()
        before_lag_backoff = self.limit
        if (
            not self.warmup_remaining
            and window_lag is not None
            and window_lag > lag_cap
            and ready_groups > 0
            and self._initial_ready is not None
            and ready_groups >= self._initial_ready
        ):
            # Proportionally reduce the cap when stale work is accumulating.
            self.limit = max(
                self.config.min_groups,
                min(self.limit, previous_limit * lag_cap // window_lag),
            )
        replay = self.replay_capacity
        # At zero wait, spare replay slots already cover new admissions.
        if (
            shortage
            and lag_allows_growth
            and committed >= chunk_groups
            and (wait_fraction > 0 or replay.locked())
        ):
            needed = math.ceil(deficit * decided / committed)
            headroom = self.limit + trained_groups - replay.limit
            replay.grow(min(trained_groups, max(needed, headroom)))

        proposed_growth = proposed_limit > previous_limit
        metrics: dict[str, float | None] = {
            "limit": self.limit,
            "effective_generation_limit": self.effective_limit,
            "restart_ramp_fraction": ramp.elapsed(now) / ramp.duration if ramp else 1.0,
            "restart_ramp_lag_paused": float(ramp is not None and self._lag_blocked),
            "limit_delta": self.limit - previous_limit,
            # Supply proposal before growth guards and proportional lag backoff.
            "proposed_limit": proposed_limit,
            "growth_vetoed_by_lag_gate": float(proposed_growth and self._lag_blocked),
            "lag_backoff_groups": before_lag_backoff - self.limit,
            "generation_groups_in_use": self._in_use,
            "admission_was_blocked": float(self._saw_pressure),
            "step_wait_fraction": step.wait / step.wall if step.wall > 0 else 0.0,
            "lag_cap": lag_cap,
            "wait_budget_fraction": self.config.max_wait_fraction,
            "window_committed_groups": committed,
            "window_zero_variance_groups": window.filtered,
            "restart_warmup_steps_remaining": self.warmup_remaining,
            "window_wait_fraction": wait_fraction,
            "window_trained_groups": window.trained,
            "window_busy_seconds": busy_seconds,
            "window_wall_seconds": window.wall,
            "over_wait_budget": float(over_wait_budget),
            "lag_allows_growth": float(lag_allows_growth),
            "ready_groups": ready_groups,
            "step_median_lag": step_lag,
            "window_median_lag": window_lag,
            "replay_capacity": replay.limit,
            "window_group_acceptance": committed / decided if decided else None,
            "slot_seconds_per_commit": window.slot_seconds / committed
            if committed > 0
            else None,
            "turnover_seconds": window.slot_seconds / decided
            if decided and window.slot_seconds > 0
            else None,
        }
        if self.config.max_mean_kv_cache_usage is not None:
            metrics.update(
                kv_cache_allows_growth=float(kv_allows_growth),
                growth_vetoed_by_kv_cache=float(
                    proposed_growth and not kv_allows_growth
                ),
                restart_ramp_kv_cache_paused=float(
                    ramp is not None and not kv_allows_growth
                ),
                kv_cache_usage_mean=self._kv_cache_usage,
            )
        return {
            f"adaptive_inflight/{key}": value
            for key, value in metrics.items()
            if value is not None
        }
