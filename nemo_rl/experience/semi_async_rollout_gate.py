# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Admission and weight-version boundaries for two rollout GPU pools."""

import asyncio
from collections.abc import AsyncIterator, Callable, Iterator
from contextlib import asynccontextmanager, contextmanager
from dataclasses import dataclass
from time import monotonic


@dataclass(frozen=True)
class RolloutAdmission:
    version: int
    use_tail_pool: bool


@dataclass(frozen=True)
class TailOverlap:
    groups_at_training_start: int
    groups_finished_during_training: int
    group_overlap_seconds: float
    generation_overlap_seconds: float = 0.0


class SemiAsyncRolloutGate:
    """Keep already-admitted tail groups running on the old policy during train.

    Each admission owns one complete group, including all its turns and retries.
    The router must pin it to the selected pool for that entire lifetime. Closing
    the primary pool also closes all new admissions; a separate drain is required
    before either pool may refit. All methods run on one controller event loop.
    """

    def __init__(
        self,
        permitted: asyncio.Event,
        tail_group_limit: int,
        *,
        primary_group_limit: Callable[[], int] | None = None,
        tail_training_group_limit: Callable[[], int] | None = None,
        continuous_tail: bool = False,
        clock: Callable[[], float] = monotonic,
    ) -> None:
        if tail_group_limit < 1:
            raise ValueError("The tail pool must admit at least one group")
        self._permitted = permitted
        self._permitted.clear()
        self._tail_group_limit = tail_group_limit
        self._primary_group_limit = primary_group_limit
        self._tail_training_group_limit = tail_training_group_limit
        self._continuous_tail = continuous_tail
        self._primary_open = False
        self._tail_open = False
        self._primary_capacity_changed = asyncio.Event()
        self._primary_capacity_changed.set()
        self._clock = clock
        self._version: int | None = None
        self._failed = False
        self._primary_active = self._tail_active = 0
        self._tail_active_by_version: dict[int, int] = {}
        self._tail_version_changed = asyncio.Event()
        self._tail_version_changed.set()
        self._primary_idle = asyncio.Event()
        self._primary_idle.set()
        self._tail_idle = asyncio.Event()
        self._tail_idle.set()
        self._training = False
        self._tail_at_train_start = self._tail_finished_during_train = 0
        self._overlap_start: float | None = None
        self._overlap_seconds = 0.0
        self._tail_generation_calls = 0
        self._generation_overlap_start: float | None = None
        self._generation_overlap_seconds = 0.0

    @property
    def continuous_tail(self) -> bool:
        """Whether the tail pool admits during training and pauses in-place for refit."""
        return self._continuous_tail

    @property
    def tail_active_groups(self) -> int:
        return self._tail_active

    def has_tail_at_or_older(self, max_version: int) -> bool:
        return any(v <= max_version for v in self._tail_active_by_version)

    async def wait_for_tail_at_or_older(
        self, max_version: int, timeout_s: float
    ) -> None:
        """Wait for active tail groups at or below ``max_version`` to finish."""
        if not self.has_tail_at_or_older(max_version):
            return
        try:
            async with asyncio.timeout(timeout_s):
                while self.has_tail_at_or_older(max_version):
                    self._tail_version_changed.clear()
                    if not self.has_tail_at_or_older(max_version):
                        break
                    await self._tail_version_changed.wait()
        except (TimeoutError, asyncio.CancelledError):
            self._failed = True
            raise

    def notify_capacity_changed(self) -> None:
        """Wake waiters parked on the pool admission caps."""
        self._primary_capacity_changed.set()

    @contextmanager
    def track_tail_generation(self) -> Iterator[None]:
        """Measure inference RPCs separately from environment and grading waits."""
        if self._training and not self._tail_generation_calls:
            self._generation_overlap_start = self._clock()
        self._tail_generation_calls += 1
        try:
            yield
        finally:
            self._tail_generation_calls -= 1
            if not self._tail_generation_calls:
                self._stop_generation_overlap_clock()

    @asynccontextmanager
    async def admit(
        self, *, prefer_tail: bool = True
    ) -> AsyncIterator[RolloutAdmission]:
        while True:
            while not self._permitted.is_set():
                await self._permitted.wait()
            assert self._version is not None
            # Keep the route for the group's lifetime. During rollout, long prompts
            # prefer tail and overflow to primary. During continuous-tail training,
            # primary is closed so any prompt may use spare tail-pool slots.
            tail_wanted = prefer_tail or (
                self._continuous_tail and not self._primary_open
            )
            if self._tail_open and tail_wanted:
                eff_tail_limit = self._tail_group_limit
                if (
                    not self._primary_open
                    and self._tail_training_group_limit is not None
                ):
                    eff_tail_limit = min(
                        eff_tail_limit, self._tail_training_group_limit()
                    )
                if self._tail_active < eff_tail_limit:
                    tail = True
                    break
            if self._primary_open:
                primary_limit = (
                    self._primary_group_limit()
                    if self._primary_group_limit is not None
                    else None
                )
                if primary_limit is None or self._primary_active < primary_limit:
                    tail = False
                    break
            self._primary_capacity_changed.clear()
            await self._primary_capacity_changed.wait()
        admitted_version = self._version
        if tail:
            if self._training and not self._tail_active and self._overlap_start is None:
                self._overlap_start = self._clock()
            self._tail_active += 1
            self._tail_active_by_version[admitted_version] = (
                self._tail_active_by_version.get(admitted_version, 0) + 1
            )
            self._tail_idle.clear()
        else:
            self._primary_active += 1
            self._primary_idle.clear()
        completed = False
        try:
            yield RolloutAdmission(admitted_version, tail)
            completed = True
        except BaseException:
            # Cancelling a caller doesn't prove the remote engine stopped.
            self._failed = True
            self._primary_open = False
            self._tail_open = False
            self._permitted.clear()
            self._primary_capacity_changed.set()
            self._tail_version_changed.set()
            raise
        finally:
            if tail:
                self._tail_active -= 1
                remaining = self._tail_active_by_version.get(admitted_version, 0) - 1
                if remaining <= 0:
                    self._tail_active_by_version.pop(admitted_version, None)
                else:
                    self._tail_active_by_version[admitted_version] = remaining
                self._tail_version_changed.set()
                if completed and self._training:
                    self._tail_finished_during_train += 1
                if not self._tail_active:
                    self._tail_idle.set()
                    self._stop_overlap_clock()
            else:
                self._primary_active -= 1
                if not self._primary_active:
                    self._primary_idle.set()
            self._primary_capacity_changed.set()

    async def _drain(self, timeout_s: float, *, include_tail: bool) -> None:
        self._primary_open = False
        if include_tail or not self._continuous_tail:
            self._tail_open = False
            self._permitted.clear()
        self._primary_capacity_changed.set()
        try:
            async with asyncio.timeout(timeout_s):
                await self._primary_idle.wait()
                if include_tail:
                    await self._tail_idle.wait()
        except (TimeoutError, asyncio.CancelledError):
            self._failed = True
            raise
        if self._failed:
            raise RuntimeError(
                "Cannot switch phases after an unconfirmed rollout drain"
            )

    async def close_primary(self, timeout_s: float) -> None:
        """Wait only for groups on GPUs the trainer is about to occupy."""
        await self._drain(timeout_s, include_tail=False)

    async def close_and_drain(self, timeout_s: float) -> None:
        """Wait until neither pool uses its old weights before refitting."""
        await self._drain(timeout_s, include_tail=True)

    async def pause_tail(
        self, timeout_s: float, *, drain_older_than: int | None = None
    ) -> None:
        """Stop new admissions before refitting tail in-place.

        Primary must already be drained. Tail requests admitted before
        ``drain_older_than`` are drained so no in-flight group exceeds the
        configured staleness bound across the upcoming weight version bump.
        """
        self._primary_open = False
        self._tail_open = False
        self._permitted.clear()
        self._primary_capacity_changed.set()
        try:
            async with asyncio.timeout(timeout_s):
                await self._primary_idle.wait()
                if drain_older_than is not None:
                    while any(
                        v < drain_older_than for v in self._tail_active_by_version
                    ):
                        self._tail_version_changed.clear()
                        await self._tail_version_changed.wait()
        except (TimeoutError, asyncio.CancelledError):
            self._failed = True
            raise
        if self._failed:
            raise RuntimeError(
                "Cannot switch phases after an unconfirmed rollout drain"
            )

    def start_training(self) -> None:
        if (
            self._failed
            or self._training
            or self._primary_open
            or (not self._continuous_tail and self._permitted.is_set())
            or self._primary_active
        ):
            raise RuntimeError("Cannot start training before the primary pool drains")
        self._training = True
        self._tail_at_train_start = self._tail_active
        self._tail_finished_during_train = 0
        self._overlap_seconds = 0.0
        self._overlap_start = self._clock() if self._tail_active else None
        self._generation_overlap_seconds = 0.0
        self._generation_overlap_start = (
            self._clock() if self._tail_generation_calls else None
        )

    def _stop_overlap_clock(self) -> None:
        if self._overlap_start is not None:
            self._overlap_seconds += self._clock() - self._overlap_start
            self._overlap_start = None

    def _stop_generation_overlap_clock(self) -> None:
        if self._generation_overlap_start is not None:
            self._generation_overlap_seconds += (
                self._clock() - self._generation_overlap_start
            )
            self._generation_overlap_start = None

    def finish_training(self) -> TailOverlap:
        if not self._training:
            raise RuntimeError("No training window is open")
        self._stop_overlap_clock()
        self._stop_generation_overlap_clock()
        self._training = False
        return TailOverlap(
            self._tail_at_train_start,
            self._tail_finished_during_train,
            self._overlap_seconds,
            self._generation_overlap_seconds,
        )

    def resume_tail(self, version: int) -> None:
        """Re-open tail admissions on ``version`` while primary finishes IPC refit."""
        if self._failed:
            raise RuntimeError("Cannot publish weights after an unconfirmed drain")
        if self._training or self._primary_open or self._primary_active:
            raise RuntimeError(
                "Primary pool must be closed and idle before resuming tail"
            )
        if self._version is not None and version < self._version:
            raise ValueError("Cannot publish an older rollout version")
        self._version = version
        self._tail_open = True
        self._permitted.set()
        self._primary_capacity_changed.set()

    def publish(self, version: int) -> None:
        if self._failed:
            raise RuntimeError("Cannot publish weights after an unconfirmed drain")
        if self._continuous_tail:
            if self._training or self._primary_open or self._primary_active:
                raise RuntimeError("Primary pool must be idle before publishing")
        elif (
            self._permitted.is_set()
            or self._training
            or self._primary_active
            or self._tail_active
        ):
            raise RuntimeError("Both rollout pools must be idle before publishing")
        if self._version is not None and version < self._version:
            raise ValueError("Cannot publish an older rollout version")
        self._version = version
        self._primary_open = True
        self._tail_open = True
        self._permitted.set()
        self._primary_capacity_changed.set()
