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
import time
from collections import Counter, deque
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Annotated, Self

from pydantic import BaseModel, Field, NonNegativeInt, PositiveInt, model_validator


class AdaptiveInflightConfig(BaseModel, extra="forbid"):
    """When enabled, these group bounds replace the fixed max_inflight_prompts."""

    enabled: bool = True
    # Tolerated data-wait fraction. Exceeding it allows a quicker correction.
    max_wait_fraction: Annotated[float, Field(ge=0, le=1, allow_inf_nan=False)] = 0.10
    # Median age of consumed rows in policy versions at which growth stops.
    target_median_lag: NonNegativeInt = 4
    # Fraction of rollout-engine KV cache occupied at which generation growth stops.
    max_mean_kv_cache_usage: (
        Annotated[float, Field(ge=0, le=1, allow_inf_nan=False)] | None
    ) = None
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
    lag_blocked: bool = False
    kv_cache_blocked: bool = False

    @property
    def paused(self) -> bool:
        return self.lag_blocked or self.kv_cache_blocked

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

    def observe(self, now: float, *, lag_blocked: bool, kv_cache_blocked: bool) -> None:
        if self.last_observation is not None:
            self.elapsed_at_observation = self.elapsed(now)
            self.last_observation = now
        self.lag_blocked = lag_blocked
        self.kv_cache_blocked = kv_cache_blocked

    def ceiling(self, now: float) -> int:
        elapsed = self.elapsed(now)
        slots = int(min(1.0, elapsed / self.duration) * self.target)
        # A held clock must still open the first slot at its deadline, including at a rounded floating-point boundary.
        return max(1, slots) if elapsed >= self.duration / self.target else slots


class AdaptiveInflight:
    """One event-loop-local admission gate shared by rollout and trainer pumps."""

    def __init__(self, config: AdaptiveInflightConfig, *, restarting: bool) -> None:
        self.config = config
        self.limit = config.initial_groups
        if restarting and config.restart_initial_groups is not None:
            self.limit = config.restart_initial_groups
        self.warmup_remaining = config.restart_warmup_steps if restarting else 0
        self._kv_cache_usage: float | None = None
        self._ramp = (
            _RestartGenerationRamp(
                config.restart_ramp_seconds,
                self.limit,
                kv_cache_blocked=config.max_mean_kv_cache_usage is not None,
            )
            if restarting and config.restart_ramp_seconds > 0
            else None
        )
        self._in_use = 0
        self._admission_lock = asyncio.Lock()
        self._capacity_changed = asyncio.Event()
        self._blocked = False
        self._saw_pressure = False
        self._slot_seconds = 0.0
        self._observation_started = self._occupancy_updated = time.monotonic()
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
        self._kv_cache_usage = mean_usage
        now = time.monotonic()
        ramp = self._active_ramp(now)
        kv_cache_blocked = not self._kv_cache_allows_growth
        if ramp is not None and ramp.kv_cache_blocked != kv_cache_blocked:
            ramp.observe(
                now, lag_blocked=ramp.lag_blocked, kv_cache_blocked=kv_cache_blocked
            )
            self._capacity_changed.set()

    def restore_generation_limit(self, saved_limit: int | None) -> None:
        """Apply the checkpointed generation capacity before admitting any groups."""
        if saved_limit is None:
            return
        if type(saved_limit) is not int or saved_limit < 1:
            raise ValueError(f"Invalid checkpoint generation limit: {saved_limit!r}")
        self.limit = max(
            self.config.min_groups, min(saved_limit, self.config.max_groups)
        )

        if self._ramp is not None:
            self._ramp.target = self.limit

    def startup_replay_capacity(
        self,
        *,
        batch_groups: int,
        maximum: int,
        saved_replay_capacity: int | None = None,
    ) -> AdaptiveReplayCapacity:
        """Resume replay capacity independently of the generation limit."""
        if maximum < batch_groups:
            raise ValueError("max_buffered_rollouts must fit one optimizer batch")
        if saved_replay_capacity is None:
            initial = (
                max(
                    self.limit,
                    batch_groups + self.config.restart_replay_headroom_groups,
                )
                if self.warmup_remaining
                else self.limit + batch_groups
            )
        else:
            if type(saved_replay_capacity) is not int or saved_replay_capacity < 1:
                raise ValueError(
                    f"Invalid checkpoint replay capacity: {saved_replay_capacity!r}"
                )
            floor = batch_groups + (
                self.config.restart_replay_headroom_groups
                if self.warmup_remaining
                else 0
            )
            initial = max(saved_replay_capacity, floor)
        return AdaptiveReplayCapacity(initial=initial, maximum=maximum)

    def _record_occupancy(self) -> float:
        now = time.monotonic()
        self._slot_seconds += self._in_use * (now - self._occupancy_updated)
        self._occupancy_updated = now
        return now

    def _active_ramp(self, now: float) -> _RestartGenerationRamp | None:
        if self._ramp is not None and self._ramp.elapsed(now) >= self._ramp.duration:
            self._ramp = None
        return self._ramp

    @property
    def effective_limit(self) -> int:
        now = time.monotonic()
        ramp = self._active_ramp(now)
        if ramp is not None:
            return min(self.limit, ramp.ceiling(now))
        return self.limit

    async def acquire(self) -> bool:
        # FIFO entrants share a single event waiter. A smaller cap never revokes
        # a live group's permit, including one transferred to a dispatch task.
        async with self._admission_lock:
            if self._ramp is not None and self._ramp.last_observation is None:
                self._ramp.last_observation = time.monotonic()
            while self._in_use >= self.effective_limit:
                self._blocked = self._saw_pressure = True
                self._capacity_changed.clear()
                try:
                    ramp = self._ramp
                    if (
                        ramp is not None
                        and (not ramp.paused or self._in_use == 0)
                        and self._in_use < min(self.limit, ramp.target)
                    ):
                        # A clock deadline opens a slot even before any completion or optimizer update.
                        next_slot = (self._in_use + 1) * (ramp.duration / ramp.target)
                        try:
                            await asyncio.wait_for(
                                self._capacity_changed.wait(),
                                max(0.0, next_slot - ramp.elapsed(time.monotonic())),
                            )
                        except asyncio.TimeoutError:
                            pass
                    else:
                        await self._capacity_changed.wait()
                finally:
                    self._blocked = False
            self._record_occupancy()
            self._in_use += 1
            return True

    def release(self) -> None:
        self._record_occupancy()
        self._in_use -= 1
        if self._in_use < self.limit:
            self._capacity_changed.set()

    def start_window(
        self, ready_groups: int, *, committed_total: int, zero_variance_total: int
    ) -> None:
        self._initial_ready = ready_groups
        self._saw_pressure = self._blocked
        # Match work and fresh commits to the same wall-clock interval.
        # Cold fill, restored ready groups and inter-window checkpoint work
        # must not appear on just one side of the cost estimate.
        self._observation_started = self._occupancy_updated = time.monotonic()
        self._slot_seconds = 0.0
        self._committed_at_start = committed_total
        self._filtered_at_start = zero_variance_total

    def _target_limit(
        self,
        *,
        window: _Observation,
        chunk_groups: int,
        ready_groups: int,
        step_seconds: float,
        over_wait_budget: bool,
    ) -> int:
        committed = window.committed
        decided = window.committed + window.filtered
        busy_seconds = window.wall - window.wait
        if committed < chunk_groups or busy_seconds <= 0 or window.slot_seconds <= 0:
            return self.limit
        # Supply the trainer at its no-wait consumption rate and replenish one
        # selectable chunk over a window. Slot-seconds per commit includes time
        # spent on rejected groups, so acceptance is already priced in.
        demand = window.trained / busy_seconds
        rolling = self.config.rolling_window_steps
        deficit = chunk_groups - ready_groups
        demand += deficit / window.wall
        target = min(
            float(self.config.max_groups), demand * window.slot_seconds / committed
        )
        target = max(float(self.config.min_groups), target)
        # One observation adjusts at most one generation turnover.
        turnover_fraction = min(1.0, step_seconds * decided / window.slot_seconds)
        if not over_wait_budget or len(self._history) < rolling:
            turnover_fraction = min(turnover_fraction, 1 / rolling)
        return round(self.limit + turnover_fraction * (target - self.limit))

    def observe_step(
        self,
        *,
        wait_seconds: float,
        sample_lags: Sequence[int],
        ready_groups: int,
        chunk_groups: int,
        committed_total: int,
        zero_variance_total: int,
        trained_groups: int,
        replay_capacity: AdaptiveReplayCapacity,
    ) -> dict[str, float]:
        """Pool seconds and tagged rows across updates before resizing the gate."""
        now = self._record_occupancy()
        step_lags = Counter(lag for lag in sample_lags if lag >= 0)
        step = _Observation(
            wall=now - self._observation_started,
            wait=wait_seconds,
            slot_seconds=self._slot_seconds,
            committed=committed_total - self._committed_at_start,
            filtered=zero_variance_total - self._filtered_at_start,
            trained=trained_groups,
            lags=step_lags,
        )
        self._history.append(step)
        window = _Observation.pool(self._history)
        step_lag = _median_lag(step.lags)
        window_lag = _median_lag(window.lags)
        if self.warmup_remaining:
            self.warmup_remaining -= 1
        wait_fraction = window.wait / window.wall if window.wall > 0 else 0.0
        committed = window.committed
        decided = committed + window.filtered
        previous_limit = self.limit
        # For nearest-rank p50, at least half the tagged rows must be strictly
        # below the cap. A fast change in the latest step can veto a pooled
        # window that still looks fresh. A step without lag evidence also holds.
        lag_allows_growth = (
            step_lag is not None
            and step_lag < self.config.target_median_lag
            and window_lag is not None
            and window_lag < self.config.target_median_lag
        )
        over_wait_budget = wait_fraction > self.config.max_wait_fraction
        ramp = self._active_ramp(now)
        if ramp is not None:
            ramp.observe(
                now,
                lag_blocked=not lag_allows_growth,
                kv_cache_blocked=not self._kv_cache_allows_growth,
            )
            self._capacity_changed.set()
        growth_opportunity = (
            not self.warmup_remaining
            and window.wall > 0
            and ready_groups < chunk_groups
        )
        # A supply deficit can justify growth even inside the wait budget.
        growth_allowed = growth_opportunity and lag_allows_growth
        evaluate_growth = ramp is None and growth_opportunity and self._saw_pressure
        can_drain = not self.warmup_remaining and ready_groups > chunk_groups
        proposed_limit = previous_limit
        if evaluate_growth or can_drain:
            target = self._target_limit(
                window=window,
                chunk_groups=chunk_groups,
                ready_groups=ready_groups,
                step_seconds=step.wall,
                over_wait_budget=over_wait_budget,
            )
            if evaluate_growth:
                proposed_limit = max(self.limit, min(self.config.max_groups, target))
                if lag_allows_growth and self._kv_cache_allows_growth:
                    self.limit = proposed_limit
            else:
                proposed_limit = self.limit = min(self.limit, target)
            if self.limit > previous_limit:
                self._capacity_changed.set()
        before_lag_backoff = self.limit
        if (
            not self.warmup_remaining
            and window_lag is not None
            and window_lag > self.config.target_median_lag
            and ready_groups > 0
            and self._initial_ready is not None
            and ready_groups >= self._initial_ready
        ):
            # Proportionally reduce the cap when stale work is accumulating.
            self.limit = max(
                self.config.min_groups,
                min(
                    self.limit,
                    previous_limit * self.config.target_median_lag // window_lag,
                ),
            )
        metrics: dict[str, float] = {
            "adaptive_inflight/limit": self.limit,
            "adaptive_inflight/effective_generation_limit": self.effective_limit,
            "adaptive_inflight/restart_ramp_fraction": ramp.elapsed(now) / ramp.duration
            if ramp
            else 1.0,
            "adaptive_inflight/restart_ramp_lag_paused": float(
                ramp is not None and ramp.lag_blocked
            ),
            "adaptive_inflight/limit_delta": self.limit - previous_limit,
            # Supply proposal before growth guards and proportional lag backoff.
            "adaptive_inflight/proposed_limit": proposed_limit,
            "adaptive_inflight/growth_vetoed_by_lag_gate": float(
                proposed_limit > previous_limit and not lag_allows_growth
            ),
            "adaptive_inflight/lag_backoff_groups": before_lag_backoff - self.limit,
            "adaptive_inflight/generation_groups_in_use": self._in_use,
            "adaptive_inflight/admission_was_blocked": float(self._saw_pressure),
            "adaptive_inflight/step_wait_fraction": (
                step.wait / step.wall if step.wall > 0 else 0.0
            ),
            "adaptive_inflight/lag_cap": self.config.target_median_lag,
            "adaptive_inflight/wait_budget_fraction": self.config.max_wait_fraction,
            "adaptive_inflight/window_committed_groups": committed,
            "adaptive_inflight/window_zero_variance_groups": window.filtered,
            "adaptive_inflight/restart_warmup_steps_remaining": self.warmup_remaining,
            "adaptive_inflight/window_wait_fraction": wait_fraction,
            "adaptive_inflight/window_trained_groups": window.trained,
            "adaptive_inflight/window_busy_seconds": window.wall - window.wait,
            "adaptive_inflight/window_wall_seconds": window.wall,
            "adaptive_inflight/over_wait_budget": float(over_wait_budget),
            "adaptive_inflight/lag_allows_growth": float(lag_allows_growth),
            "adaptive_inflight/ready_groups": ready_groups,
        }
        if self.config.max_mean_kv_cache_usage is not None:
            metrics["adaptive_inflight/kv_cache_allows_growth"] = float(
                self._kv_cache_allows_growth
            )
            metrics["adaptive_inflight/growth_vetoed_by_kv_cache"] = float(
                proposed_limit > previous_limit and not self._kv_cache_allows_growth
            )
            metrics["adaptive_inflight/restart_ramp_kv_cache_paused"] = float(
                ramp is not None and ramp.kv_cache_blocked
            )
            if self._kv_cache_usage is not None:
                metrics["adaptive_inflight/kv_cache_usage_mean"] = self._kv_cache_usage
        if step_lag is not None:
            metrics["adaptive_inflight/step_median_lag"] = step_lag
        if decided and window.slot_seconds > 0:
            metrics["adaptive_inflight/turnover_seconds"] = (
                window.slot_seconds / decided
            )
        if window_lag is not None:
            metrics["adaptive_inflight/window_median_lag"] = window_lag
        if committed > 0:
            metrics["adaptive_inflight/slot_seconds_per_commit"] = (
                window.slot_seconds / committed
            )
        # At zero wait, spare replay slots already cover new admissions.
        if growth_allowed and (wait_fraction > 0 or replay_capacity.locked()):
            missing = chunk_groups - ready_groups
            attempts = 0
            if committed >= chunk_groups:
                attempts = max(
                    math.ceil(missing * decided / committed),
                    self.limit + trained_groups - replay_capacity.limit,
                )
            increment = min(trained_groups, attempts)
            replay_capacity.grow(increment)
        metrics["adaptive_inflight/replay_capacity"] = replay_capacity.limit
        if decided:
            metrics["adaptive_inflight/window_group_acceptance"] = committed / decided
        return metrics
