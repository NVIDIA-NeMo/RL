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
"""TRACE rows for the async vLLM worker (AsyncLLM).

The side store (:mod:`trace_capture`) lives where the model runs (the engine
core, or the Ray GPU workers with TP>1), so rows come back through
``collective_rpc("trace_sync", ...)``. Requests finish one at a time; this
client batches every request that finished while the previous RPC was in
flight into the next one, piggybacking the prompts of newly submitted
requests (live prefix donors) and the ids of aborted ones.

The worker appends a request's rows to its routed-experts tensor
(:func:`append_trace_rows`), so they travel to the trainer wherever the routes
do: under SingleController, in the ``routed_experts`` column of the data plane.
"""

from __future__ import annotations

import asyncio
import threading
from typing import Any, Awaitable, Callable, Optional

import numpy as np
import torch

TraceRpc = Callable[[list, list, list], Awaitable[Any]]


def _decode_trace_rows(item: Any) -> np.ndarray:
    """Accept either a raw uint8 ``np.ndarray`` or a ``(shape, bytes)`` RPC pair."""
    if isinstance(item, np.ndarray):
        return item
    shape, raw = item
    return np.frombuffer(raw, dtype=np.uint8).reshape(tuple(shape))


def _resolve_future_result(fut: asyncio.Future, value: Any) -> None:
    loop = fut.get_loop()
    if not loop.is_closed():
        loop.call_soon_threadsafe(lambda: None if fut.done() else fut.set_result(value))


def _resolve_future_exception(fut: asyncio.Future, exc: BaseException) -> None:
    loop = fut.get_loop()
    if not loop.is_closed():
        if isinstance(exc, Exception):
            loop.call_soon_threadsafe(
                lambda: None if fut.done() else fut.set_exception(exc)
            )
        else:
            loop.call_soon_threadsafe(lambda: None if fut.done() else fut.cancel())


def append_trace_rows(routed_experts: torch.Tensor, rows: np.ndarray) -> torch.Tensor:
    """Append TRACE rows to one request's routes along the layer axis.

    ``routed_experts``: ``[tokens, layers, topk]``; ``rows``: ``[n, extra_rows,
    topk]`` uint8 with ``n <= tokens`` (the last generated token is never
    forwarded; ``n`` is 0 for a request without rows). Returns ``[tokens,
    layers + extra_rows, topk]`` in the routes' dtype, one payload byte per
    element. Positions past ``n`` get zero rows, which fail the trainer's
    marker check (no guidance); every request gets the same layer axis, so the
    samples of a batch still stack.
    """
    tokens, layers, topk = routed_experts.shape
    n, extra, k = rows.shape
    if k != topk or n > tokens:
        raise RuntimeError(
            f"TRACE rows {tuple(rows.shape)} do not fit routes "
            f"{tuple(routed_experts.shape)}"
        )
    dtype = routed_experts.dtype
    out = torch.empty(
        (tokens, layers + extra, topk), dtype=dtype, device=routed_experts.device
    )
    out[:, :layers, :] = routed_experts
    if n:
        src = torch.from_numpy(rows)
        # 1-byte carriers keep raw bytes via view; wider carriers store one byte per element.
        out[:n, layers:, :] = (
            src.view(dtype) if dtype.itemsize == 1 else src.to(dtype)
        ).to(out.device)
    if n < tokens:
        out[n:, layers:, :] = 0
    return out


class AsyncTraceCollector:
    """Batches TRACE collection of finished async-engine requests.

    ``rpc(collect_items, register_items, release_ids)`` returns the
    per-worker results of ``trace_sync``; the output rank returns one array
    (or None) per collect item, the others None.

    Thread-safe across multiple event loops (e.g. actor ``_engine_loop`` and
    uvicorn's HTTP server loop): all queue mutations synchronize under a lock,
    the drain task runs on one owner loop, and caller futures resolve on their
    own originating event loop.
    """

    def __init__(
        self, rpc: TraceRpc, owner_loop: Optional[asyncio.AbstractEventLoop] = None
    ):
        self._rpc = rpc
        self._owner_loop = owner_loop
        self._lock = threading.Lock()
        self._collect: list[tuple[tuple, asyncio.Future]] = []
        self._register: list[tuple[str, list[int]]] = []
        self._release: list[str] = []
        self._task: Optional[asyncio.Task] = None

    def register(self, request_id: str, prompt_token_ids) -> None:
        """Announce a request before it is submitted (sent with the next RPC)."""
        with self._lock:
            self._register.append((request_id, list(prompt_token_ids)))

    async def collect(self, request_id: str, prompt_token_ids, token_ids) -> np.ndarray:
        """The finished request's rows ``[n, extra_rows, topk]`` uint8."""
        loop = asyncio.get_running_loop()
        fut = loop.create_future()
        item = (request_id, list(prompt_token_ids), list(token_ids))
        with self._lock:
            self._collect.append((item, fut))
            self._kick_locked(loop)
        return await fut

    def release(self, request_id: str) -> None:
        """Drop the rows of a request that will not be collected (aborted)."""
        try:
            loop: Optional[asyncio.AbstractEventLoop] = asyncio.get_running_loop()
        except RuntimeError:
            loop = None
        with self._lock:
            self._release.append(request_id)
            self._kick_locked(loop)

    def _kick_locked(self, caller_loop: Optional[asyncio.AbstractEventLoop]) -> None:
        owner = self._owner_loop
        if owner is None or owner.is_closed():
            if caller_loop is None:
                return
            owner = self._owner_loop = caller_loop
        if self._task is not None and not self._task.done():
            return
        if caller_loop is owner:
            self._task = owner.create_task(self._drain())
        else:

            def _start() -> None:
                with self._lock:
                    if self._task is None or self._task.done():
                        self._task = owner.create_task(self._drain())

            owner.call_soon_threadsafe(_start)

    async def _drain(self) -> None:
        while True:
            with self._lock:
                if not self._collect and not self._release:
                    # Another loop can enqueue work before this task is marked done.
                    self._task = None
                    return
                batch, self._collect = self._collect, []
                register, self._register = self._register, []
                release, self._release = self._release, []
            try:
                results = await self._rpc([i for i, _ in batch], register, release)
                if not batch:
                    continue
                rows = next((r for r in results if r is not None), None)
                if rows is None:
                    raise RuntimeError(
                        "TRACE is enabled but no vLLM worker returned trace rows"
                    )
                if len(rows) != len(batch):
                    raise RuntimeError(
                        f"TRACE: {len(rows)} row sets for {len(batch)} requests"
                    )
                for (_, fut), a in zip(batch, rows):
                    _resolve_future_result(fut, _decode_trace_rows(a))
                del rows, results
            except BaseException as e:
                if release:
                    with self._lock:
                        self._release = release + self._release
                for _, fut in batch:
                    _resolve_future_exception(fut, e)
                if not isinstance(e, Exception):
                    raise
                # Continue draining only if new collect() calls arrived while this
                # failed RPC was in flight; never spin on failed releases alone.
                with self._lock:
                    if not self._collect:
                        self._task = None
                        return
