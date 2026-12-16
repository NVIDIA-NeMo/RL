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
"""Scatter TRACE guidance following Megatron's actual packed token order.

The replica leader retains the combined table. Only the routes and a row id go
through normal packing, CP and SP. The first reusable pair also transports the
full rows to verify both the scatter and the score-to-train cache byte for byte.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field, replace
from typing import Any

import torch
import torch.distributed as dist

from nemo_rl.data_plane.interfaces import KVBatchMeta
from nemo_rl.data_plane.schema import (
    MICRO_BATCH_INDICES,
    MICRO_BATCH_LENGTHS,
    ROUTE_PASSTHROUGH_FLAG,
    ROUTED_EXPERTS_FIELD,
)
from nemo_rl.distributed.batched_data_dict import BatchedDataDict
from nemo_rl.quantization.trace.layout import TraceLayout

_GPU_CACHE_LIMIT = 2 * 1024**3
_CPU_CACHE_LIMIT = 8 * 1024**3
_INDEXED = "_trace_indexed"

# A MIN vote makes a miss on any rank force a fetch on every rank.
_CACHE_MISS = 0
_VERIFY_CACHE = 1
_REUSE_CACHE = 2

_active: ContextVar[Dispatch | None] = ContextVar("trace_dispatch", default=None)


def _key_rows(topk: int) -> int:
    """Rows needed for a four-byte index and one marker slot."""
    return (5 + topk - 1) // topk


def current() -> Dispatch | None:
    return _active.get()


@dataclass
class Dispatch:
    group: Any
    layout: TraceLayout
    verify_against_full: bool
    table: torch.Tensor | None = None
    saved: list[tuple[torch.Tensor, torch.Tensor]] = field(default_factory=list)
    previous: list[tuple[torch.Tensor, torch.Tensor]] | None = None
    saving: bool = False
    kept_bytes: int = 0
    microbatches: int = 0
    local_rows: int = 0

    def stage(self, data: BatchedDataDict[Any]) -> None:
        """Leader only. The broadcast descriptor tells every rank which layout won."""
        source = data.get(ROUTED_EXPERTS_FIELD)
        if source is None or not source.is_nested or source.device.type != "cpu":
            return
        values = source.values()
        n, columns, topk = values.shape
        base = columns - self.layout.extra_rows
        if base <= 0 or topk != self.layout.topk or not 0 < n < 2**31:
            return
        # Each slot holds a byte even when expert IDs need a wider carrier.
        # The last slot distinguishes real indices from padding (zero or -1).
        key_rows = _key_rows(topk)
        if (
            self.verify_against_full
            and values.nbytes + n * key_rows * topk * values.element_size()
            > _CPU_CACHE_LIMIT
        ):
            return
        self.table = values.contiguous().to("cuda")
        keys = values.new_full((n, key_rows, topk), -2)
        keys.flatten(1)[:, :4] = (
            torch.arange(n, dtype=torch.int32).view(torch.int8).reshape(n, 4)
        )
        light = torch.cat(
            [values if self.verify_against_full else values[:, :base], keys], dim=1
        )
        data[ROUTED_EXPERTS_FIELD] = torch.nested.nested_tensor_from_jagged(
            light, source.offsets()
        )
        data[_INDEXED] = True

    def local_guidance(
        self, routed: torch.Tensor, cfg: Any, split_for_sp: Callable, extra: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        topk = self.layout.topk
        key_rows = _key_rows(topk)
        base = routed.size(1) - key_rows - (extra if self.verify_against_full else 0)
        if routed.size(2) != topk or extra != self.layout.extra_rows or base <= 0:
            raise ValueError(f"Invalid TRACE route shape {routed.shape}")
        local = split_for_sp(cfg, routed)
        n = local.size(0)
        compact = torch.cat((local[:, :base], local[:, -key_rows:]), dim=1)
        routes = routed[:, :base, :].contiguous()
        self.local_rows += n
        index = self.microbatches
        self.microbatches += 1
        if self.previous is not None:
            prev_key, prev_rows = self.previous[index]
            if not torch.equal(prev_key, compact):
                raise RuntimeError(
                    "Training changed the packed token order or expert IDs"
                )
            if not self.verify_against_full:
                return routes, prev_rows

        # Gather the per-rank row ids, then scatter exactly the corresponding rows.
        key = local[:, -key_rows:].flatten(1)
        captured = key[:, -1] == -2
        key_bytes = key[:, :4].to(
            torch.int8, copy=True, memory_format=torch.contiguous_format
        )
        ids = torch.where(captured, key_bytes.view(torch.int32).reshape(n), 0)
        world = self.group.size()
        all_ids = torch.empty(world * n, dtype=torch.int32, device=ids.device)
        dist.all_gather_into_tensor(all_ids, ids, group=self.group)
        width = (base + extra) * topk * routed.element_size()
        if self.table is not None:
            send = (
                self.table.index_select(0, all_ids.long()).view(torch.uint8).flatten()
            )
            sends = [n * width] * world
        else:
            send = torch.empty(0, device=ids.device, dtype=torch.uint8)
            sends = [0] * world
        output = torch.empty(n * width, device=ids.device, dtype=torch.uint8)
        recvs = [0] * world
        recvs[0] = n * width
        dist.all_to_all_single(
            output,
            send,
            output_split_sizes=recvs,
            input_split_sizes=sends,
            group=self.group,
        )
        local_table = output.view(routed.dtype).view(n, base + extra, topk)
        local_table = torch.where(
            captured[:, None, None], local_table, local[:, -1:, :]
        )
        check = base + extra if self.verify_against_full else base
        if not torch.equal(local_table[:, :check], local[:, :check]):
            raise RuntimeError("TRACE scatter disagrees with original CP/SP order")
        rows = local_table[:, base:, :].contiguous()
        if self.previous is not None and not torch.equal(prev_rows, rows):
            raise RuntimeError(
                "TRACE cache differs from an independent training scatter"
            )
        if self.saving:
            self.kept_bytes += rows.nbytes + compact.nbytes
            if self.kept_bytes <= _GPU_CACHE_LIMIT:
                self.saved.append((compact, rows))
            else:
                self.saved.clear()
                self.saving = False
        return routes, rows


def _key(meta: KVBatchMeta) -> tuple[Any, ...]:
    return (
        meta.partition_id,
        tuple(meta.sample_ids),
        tuple(meta.sequence_lengths or ()),
        repr(meta.extra_info.get(MICRO_BATCH_INDICES)),
        repr(meta.extra_info.get(MICRO_BATCH_LENGTHS)),
    )


@dataclass
class _Entry:
    key: tuple[Any, ...]
    routes: torch.Tensor
    tokens: torch.Tensor
    shards: list[tuple[torch.Tensor, torch.Tensor]]


class TraceCache:
    """A single worker-local entry, consumed only by the next training call."""

    def __init__(self, layout: TraceLayout) -> None:
        self.layout = layout
        self.entry: _Entry | None = None
        self.verified = False
        self.reported_hit = False

    @contextmanager
    def batch(
        self, fetch: Callable, group: Any, meta: KVBatchMeta, *, training: bool
    ) -> Iterator[BatchedDataDict[Any]]:
        entry, self.entry = self.entry, None
        if (
            group is None
            or group.size() == 1
            or ROUTED_EXPERTS_FIELD not in (meta.fields or ())
            or meta.extra_info.get(ROUTE_PASSTHROUGH_FLAG)
        ):
            yield fetch(meta)
            return

        key = _key(meta)
        action = _CACHE_MISS
        if training:
            if entry is not None and entry.key == key:
                action = _REUSE_CACHE if self.verified else _VERIFY_CACHE
            vote = torch.tensor(action, device="cuda", dtype=torch.int32)
            dist.all_reduce(vote, op=dist.ReduceOp.MIN, group=group)
            action = int(vote.item())
        if action == _CACHE_MISS:
            entry = None
        ctx = Dispatch(
            group,
            self.layout,
            verify_against_full=action == _VERIFY_CACHE
            if training
            else not self.verified,
        )
        if action == _REUSE_CACHE:
            assert entry is not None and meta.fields is not None
            fields = [f for f in meta.fields if f != ROUTED_EXPERTS_FIELD]
            data = fetch(replace(meta, fields=fields))
            if ROUTED_EXPERTS_FIELD in data:
                raise RuntimeError("Unexpected route column on a TRACE cache hit")
            data[ROUTED_EXPERTS_FIELD] = entry.routes
        else:
            data = fetch(meta, before_broadcast=ctx.stage)
            if not data.pop(_INDEXED, False):
                yield data
                return
        routes = data[ROUTED_EXPERTS_FIELD]
        if entry is not None:
            if not torch.equal(entry.tokens, data["input_ids"]):
                raise RuntimeError("TRACE cache sample IDs matched but tokens changed")
            if ctx.verify_against_full and (
                routes.dtype != entry.routes.dtype
                or not torch.equal(routes.offsets(), entry.routes.offsets())
                or not torch.equal(routes.values(), entry.routes.values())
            ):
                raise RuntimeError("TRACE cache differs from the training route column")
            ctx.previous = entry.shards
        pending = None
        if not training and routes.values().nbytes <= _CPU_CACHE_LIMIT:
            # Preserve the original ordering before Megatron repacks the batch.
            ctx.saving = True
            pending = _Entry(key, routes, data["input_ids"].clone(), ctx.saved)
        token = _active.set(ctx)
        try:
            yield data
        finally:
            _active.reset(token)
            ctx.table = None
        if not ctx.microbatches:
            raise RuntimeError("Indexed TRACE guidance was never consumed")
        if ctx.previous is not None and ctx.microbatches != len(ctx.previous):
            raise RuntimeError("TRACE scoring and training microbatch counts differ")
        if ctx.saving and ctx.saved:
            self.entry = pending
        if action == _VERIFY_CACHE:
            self.verified = True
            print(
                f"[trace] rank={dist.get_rank()} verified {ctx.local_rows} local rows against independent fetch and scatter",
                flush=True,
            )
        if action == _REUSE_CACHE and not self.reported_hit:
            self.reported_hit = True
            print(
                f"[trace] rank={dist.get_rank()} reused {ctx.local_rows} local rows",
                flush=True,
            )
