# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A fail-closed phase boundary over complete rollout groups."""

import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager


class RolloutVersionGate:
    """Admit complete groups only after their policy version is installed.

    All state changes run on the controller event loop. The admission scope
    includes every model call and retry that belongs to the prompt group.
    """

    def __init__(self, permitted: asyncio.Event) -> None:
        self._permitted = permitted
        self._permitted.clear()
        self._version: int | None = None
        self._active_groups = 0
        self._drain_failed = False
        self._idle = asyncio.Event()
        self._idle.set()

    @asynccontextmanager
    async def admit(self) -> AsyncIterator[int]:
        """Hold a rollout-group admission until its scope exits.

        Yields:
            The installed policy version.
        """
        # An Event can be cleared between waking a waiter and its next turn.
        while not self._permitted.is_set():
            await self._permitted.wait()
        assert self._version is not None
        self._active_groups += 1
        self._idle.clear()
        try:
            yield self._version
        except BaseException:
            # A failed/cancelled RPC is not proof that remote generation stopped.
            self._drain_failed = True
            self._permitted.clear()
            raise
        finally:
            self._active_groups -= 1
            if not self._active_groups:
                self._idle.set()

    async def close_and_drain(self, timeout_s: float) -> None:
        """Close admissions and wait for every admitted group to complete.

        Args:
            timeout_s: Maximum seconds to wait for admitted groups.
        """
        self._permitted.clear()
        try:
            async with asyncio.timeout(timeout_s):
                await self._idle.wait()
        except TimeoutError as error:
            self._drain_failed = True
            raise TimeoutError(
                f"{self._active_groups} rollout group(s) did not drain within {timeout_s}s"
            ) from error
        if self._drain_failed:
            raise RuntimeError("Cannot hand off GPUs: rollout drain was not confirmed")

    def publish(self, version: int) -> None:
        """Record a nondecreasing installed version and reopen admissions.

        Args:
            version: Policy version installed by the completed refit.
        """
        if self._drain_failed:
            raise RuntimeError("Cannot publish weights after an unconfirmed drain")
        if self._active_groups or self._permitted.is_set():
            raise RuntimeError("Cannot publish weights with the rollout gate open")
        if self._version is not None and version < self._version:
            raise ValueError("Cannot publish an older rollout version")
        self._version = version
        self._permitted.set()
