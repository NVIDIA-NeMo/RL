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
"""Rollout-side TRACE capture (vLLM worker process).

Writes each selected layer's rollout FP4 record (see
:mod:`nemo_rl.quantization.trace.layout`) into a TRACE-only device buffer
``[max_tokens, extra_rows, topk]`` and hands every engine step's rows to a
host :class:`SideStore`, which returns them per batch of finished requests
(:func:`trace_sync_on_worker`).

Hooks (installed via :func:`register_vllm_plugin` / :func:`register_capturer`):

* ``RoutedExpertsCapturer.__init__``: registers the capturer here (sizes the
  buffer) and wraps ``MoERunner._forward_impl`` to remember which MoE layer is
  running; the fc1/fc2 hooks inside the kernel call cannot tell otherwise.
* fc1: vLLM's ``quantize_nvfp4_per_token_input`` as bound in the TRT-LLM
  NVFP4 experts module (no vLLM source patch).
* fc2: ``TraceFc2CaptureMixin.apply`` on NeMo-RL's per-token experts class
  reads FlashInfer's native ``fc2_input_out`` and encodes it with Triton.
* ``AuxOutputWorkerConnector.prepare_output`` / ``begin_step``: per-step
  hand-off to the side store and prefix-cache reset tracking.

All writes are fixed-shape device ops into a persistent buffer, so they are
recorded correctly when vLLM captures CUDA graphs.
"""

from __future__ import annotations

import collections
import concurrent.futures
import inspect
import queue
import threading
from typing import Any, Optional

import numpy as np
import torch

from nemo_rl.quantization.trace import layout as trace_layout

_LAYOUT: Optional[trace_layout.TraceLayout] = None
_CURRENT_MOE_LAYER: Optional[int] = None
_TRACE_BUF: Optional[torch.Tensor] = None
_SIDE: Optional["SideStore"] = None

_FC2_SCRATCH: Optional[tuple] = None
_TP_MERGE: Any = None  # vLLM TP group when TP>1 (expert parallel)
_FC2_WANTED = False
_FC2_TOKENS = 0


def _install_fc2_api() -> None:
    """Pass ``fc2_input_out`` on the MoE calls TraceFc2CaptureMixin requests."""
    import functools

    from flashinfer import fused_moe

    if (
        "fc2_input_out"
        not in inspect.signature(fused_moe.trtllm_fp4_block_scale_routed_moe).parameters
    ):
        raise RuntimeError(
            "TRACE fc2 capture requires FlashInfer with native fc2_input_out "
            "support (FlashInfer >= 0.7.6)."
        )

    def wrap(fn):
        if getattr(fn, "_nrl_trace", False):
            return fn

        @functools.wraps(fn)
        def call(*args, **kwargs):
            global _FC2_SCRATCH, _FC2_TOKENS
            if not _FC2_WANTED:
                return fn(*args, **kwargs)
            hidden = kwargs.get("hidden_states", args[2] if len(args) > 2 else None)
            topk, inter = kwargs["top_k"], kwargs["intermediate_size"]
            rows = _TRACE_BUF.shape[0]
            if _FC2_SCRATCH is None or _FC2_SCRATCH[0].shape[1:] != (topk, inter // 2):
                dev = _TRACE_BUF.device
                _FC2_SCRATCH = (
                    torch.empty(rows, topk, inter // 2, dtype=torch.uint8, device=dev),
                    torch.empty(rows, topk, inter // 16, dtype=torch.uint8, device=dev),
                    torch.empty(rows, topk, dtype=torch.float32, device=dev),
                )
            _FC2_TOKENS = int(hidden.shape[0])
            return fn(*args, fc2_input_out=_FC2_SCRATCH, **kwargs)

        call._nrl_trace = True  # type: ignore[attr-defined]
        return call

    for name in ("trtllm_fp4_block_scale_routed_moe", "trtllm_fp4_block_scale_moe"):
        setattr(fused_moe, name, wrap(getattr(fused_moe, name)))


def register_capturer(capturer: Any, vllm_config: Any) -> None:
    """Called from the wrapped ``RoutedExpertsCapturer.__init__``."""
    global _LAYOUT, _TRACE_BUF, _SIDE, _TP_MERGE, _FC2_SCRATCH
    if not trace_layout.trace_requested():
        return
    pc = vllm_config.parallel_config
    tp = int(pc.tensor_parallel_size)
    if tp > 1 and not pc.enable_expert_parallel:
        # TP-sharded experts quantize each fc2 slice with its own per-token scale.
        raise ValueError(
            "TRACE capture with vLLM tensor_parallel_size>1 requires expert "
            f"parallelism (expert_parallel_size == tensor_parallel_size), got TP={tp}"
        )
    if pc.data_parallel_size != 1:
        raise RuntimeError("TRACE capture supports vLLM data_parallel_size=1 only")
    if tp > 1:
        # Each rank fills local expert slots (others stay zero); max-reduced per step.
        from vllm.distributed.parallel_state import get_tp_group

        _TP_MERGE = get_tp_group()
    else:
        _TP_MERGE = None
    _install_fc2_api()
    layout = trace_layout.layout_for_hf_config(vllm_config.model_config.hf_text_config)
    _LAYOUT = layout
    _FC2_SCRATCH = None
    _TRACE_BUF = torch.zeros(
        (capturer.device_buffer.shape[0], layout.extra_rows, layout.topk),
        dtype=torch.uint8,
        device=capturer.device_buffer.device,
    )
    if _SIDE is not None:
        _SIDE.close()
    if _TP_MERGE is None or _TP_MERGE.is_first_rank:
        _SIDE = SideStore(layout.extra_rows * layout.topk)
    else:
        _SIDE = None
    _install_side_store_hook()
    _install_layer_tracking()
    _install_fc1_capture()
    print(
        f"[trace] rollout capture active: layout={layout.to_json()} "
        f"extra_rows={layout.extra_rows} fc2=api",
        flush=True,
    )


def trace_sync_on_worker(collect_items, register_items, release_ids) -> Optional[list]:
    """Collect TRACE rows of finished requests on the worker owning the side store.

    ``collect_items``: ``(request_id, prompt_token_ids, token_ids)``.
    Returns, on the output rank, one ``[n, extra_rows, topk]`` uint8 array per
    collect item (``n`` may be 0). Returns None on other ranks or when off.
    """
    if _SIDE is None or (_TP_MERGE is not None and not _TP_MERGE.is_first_rank):
        return None
    if register_items:
        _SIDE.register_prompts(register_items)
    rows: list = []
    if collect_items:
        arrays, _ = _SIDE.collect(collect_items)
        e, k = _LAYOUT.extra_rows, _LAYOUT.topk
        rows = [a.reshape(a.shape[0], e, k) for a in arrays]
    if release_ids:
        _SIDE.release(release_ids)
    # Return plain (shape, bytes) pairs so vLLM's msgpack UtilityResult codec
    # preserves rows without requiring VLLM_ALLOW_INSECURE_SERIALIZATION=1.
    return [(list(a.shape), a.tobytes()) for a in rows]


def _install_side_store_hook() -> None:
    """Hand every engine step's TRACE rows to the side store."""
    from vllm.distributed.aux_output_connector import worker as aux_worker

    cls = aux_worker.AuxOutputWorkerConnector
    if getattr(cls, "_nrl_trace_side", False):
        return
    orig = cls.prepare_output

    def prepare_output(self, input_batch):
        if _TP_MERGE is not None and _TRACE_BUF is not None:
            n = int(input_batch.query_start_loc_np[len(input_batch.req_ids)])
            if n:
                torch.distributed.reduce(
                    _TRACE_BUF[:n],
                    dst=_TP_MERGE.ranks[0],
                    op=torch.distributed.ReduceOp.MAX,
                    group=_TP_MERGE.device_group,
                )
        pending = orig(self, input_batch)
        if pending is not None and _SIDE is not None:
            _SIDE.on_step(
                pending.request_ids, pending.token_starts, pending.query_start_loc
            )
        return pending

    orig_begin = cls.begin_step

    def begin_step(self, metadata):
        if (
            metadata is not None
            and _SIDE is not None
            and metadata.generation > getattr(self, "_generation", 0)
        ):
            _SIDE.reset_prefix_cache()
        return orig_begin(self, metadata)

    cls.prepare_output = prepare_output
    cls.begin_step = begin_step
    cls._nrl_trace_side = True


class _Spans:
    """Growable span table in step order: one row per (engine step, request)."""

    COLS = ("ix", "start", "count", "seg", "row", "gen")

    def __init__(self) -> None:
        self.n = 0
        self._c = {k: np.empty(1024, np.int64) for k in self.COLS}

    def col(self, k: str) -> np.ndarray:
        return self._c[k][: self.n]

    def extend(self, **cols) -> None:
        m = len(cols["ix"])
        cap = len(self._c["ix"])
        if self.n + m > cap:
            cap = max(2 * cap, self.n + m)
            for k in self.COLS:
                grown = np.empty(cap, np.int64)
                grown[: self.n] = self._c[k][: self.n]
                self._c[k] = grown
        for k in self.COLS:
            self._c[k][self.n : self.n + m] = cols[k]
        self.n += m

    def keep(self, mask: np.ndarray) -> None:
        m = int(mask.sum())
        for k in self.COLS:
            self._c[k][:m] = self._c[k][: self.n][mask]
        self.n = m


_DONOR_KEY_TOKENS = 16


def _lcp(a: np.ndarray, b: np.ndarray) -> int:
    m = min(len(a), len(b))
    neq = np.nonzero(a[:m] != b[:m])[0]
    return int(neq[0]) if len(neq) else m


class SideStore:
    """Host store of TRACE rows keyed by (vLLM request id, token position).

    Per engine step: one async D2H into a pinned ring on the engine stream.
    Every ``BATCH_STEPS`` steps a background thread appends those steps' rows
    to a host arena and records (request, start, count) spans. Rows are filed
    by request and position in one vectorized pass at ``collect``, and
    prefix-cache hits are filled from same-generation donor prompts.
    """

    SEG_BYTES = 1 << 30
    BATCH_STEPS = 32
    PINNED_BYTES = 512 << 20
    FILE_THREADS = 8
    COMPACT_BYTES = 1 << 30
    RETIRED_IDS = 1 << 16
    PROMPT_CACHE_BYTES = 16 << 30

    def __init__(self, row_bytes: int, *, pinned_bytes: Optional[int] = None) -> None:
        self.row_bytes = row_bytes
        self._q: queue.Queue = queue.Queue()
        self._lock = threading.RLock()
        self._segs: list[np.ndarray] = []
        self._seg_used = 0
        self._spans = _Spans()
        self._rid_ix: dict[str, int] = {}
        self._ix_rid: dict[int, str] = {}
        self._ext_ix: dict[str, list[int]] = {}
        self._next_ix = 0
        self._retired: collections.OrderedDict[str, None] = collections.OrderedDict()
        self._retired_ext: collections.OrderedDict[str, None] = (
            collections.OrderedDict()
        )
        self._rows = 0
        self._dead_rows = 0
        self._gen = 0
        self._capture_counts: collections.Counter[str] = collections.Counter()
        self._prompt_rows: dict[
            int,
            collections.OrderedDict[bytes, tuple[np.ndarray, np.ndarray, np.ndarray]],
        ] = {}
        self._prompt_cache_bytes = 0
        self._live_prompts: dict[str, np.ndarray] = {}
        self._live_index: dict[bytes, set[str]] = {}
        self._live_exact: dict[bytes, set[str]] = {}
        self._err: Optional[BaseException] = None
        self._ring = _PinnedRing(
            self.PINNED_BYTES if pinned_bytes is None else pinned_bytes
        )
        self._pending: list = []
        self._pending_bytes = 0
        self._closed = False
        self._pool = concurrent.futures.ThreadPoolExecutor(
            self.FILE_THREADS, thread_name_prefix="trace-file"
        )
        self._thread = threading.Thread(
            target=self._run, name="trace-side-store", daemon=True
        )
        self._thread.start()

    def close(self) -> None:
        """Stop the background filing thread and release executor resources."""
        with self._lock:
            if self._closed:
                return
            self._closed = True
            self._log_capture_counts()
            self._flush()
            self._q.put(None)
        self._thread.join(timeout=10.0)
        self._pool.shutdown(wait=False)

    def on_step(self, request_ids, token_starts, query_start_loc) -> None:
        n_req = len(request_ids)
        qsl = np.array(query_start_loc[: n_req + 1], dtype=np.int64)
        n = int(qsl[-1])
        if n <= 0:
            return
        starts = np.array(token_starts[:n_req], dtype=np.int64)
        src = _TRACE_BUF[:n]
        nbytes = src.numel()
        with self._lock:
            if self._err is not None:
                err, self._err = self._err, None
                raise RuntimeError("TRACE side store failed") from err
            got = self._ring.alloc(nbytes, block=False)
            if got is None:
                self._flush()
                got = self._ring.alloc(nbytes)
            host, slot = got
            # Ordered on the engine stream before the next forward overwrites _TRACE_BUF.
            host.copy_(src.reshape(-1), non_blocking=True)
            done = None
            if src.is_cuda:
                done = torch.cuda.Event()
                done.record()
            self._pending.append(
                (host, slot, list(request_ids), starts, qsl, self._gen, done)
            )
            self._pending_bytes += nbytes
            if (
                len(self._pending) >= self.BATCH_STEPS
                or self._pending_bytes >= self.PINNED_BYTES // 2
            ):
                self._flush()

    def _flush(self) -> None:
        if not self._pending:
            return
        self._q.put(self._pending)
        self._pending = []
        self._pending_bytes = 0

    def _log_capture_counts(self) -> None:
        """Report completed requests between prefix-cache resets on the output rank."""
        counts = self._capture_counts
        if counts["rows"]:
            print(
                f"[trace] rollout rows={counts['rows']} missing={counts['missing']} "
                f"prefix_filled={counts['prefix_filled']}",
                flush=True,
            )
        counts.clear()

    def reset_prefix_cache(self) -> None:
        with self._lock:
            self._log_capture_counts()
            self._gen += 1
            if not self._pending and not self._q.unfinished_tasks and not self._rid_ix:
                self._prompt_rows.clear()
                self._prompt_cache_bytes = 0

    def _run(self) -> None:
        while True:
            steps = self._q.get()
            if steps is None:
                self._q.task_done()
                return
            released = 0
            try:
                done = steps[-1][-1]
                if done is not None:
                    done.synchronize()
                for host, slot, request_ids, starts, qsl, gen, _ in steps:
                    try:
                        self._append(host, request_ids, starts, qsl, gen)
                    finally:
                        self._ring.release(slot)
                        released += 1
            except BaseException as e:
                self._err = e
                for _, slot, *_ in steps[released:]:
                    self._ring.release(slot)
                self._ring.fail(e)
            finally:
                self._q.task_done()

    def _ix_for(self, rid: str) -> int:
        k = self._rid_ix.get(rid)
        if k is None:
            k = self._rid_ix[rid] = self._next_ix
            self._ix_rid[k] = rid
            self._next_ix += 1
            self._ext_ix.setdefault(rid.rsplit("-", 1)[0], []).append(k)
        return k

    def _lookup_ixs(self, ext: str) -> list[int]:
        """Match exact internal request_id first, then AsyncLLM's ``<ext>-<suffix>``."""
        exact = self._rid_ix.get(ext)
        if exact is not None:
            return [exact]
        return self._ext_ix.get(ext, [])

    def _append(self, host: torch.Tensor, request_ids, starts, qsl, gen: int) -> None:
        n = int(qsl[-1])
        seg_rows = max(self.SEG_BYTES // self.row_bytes, 1)
        if not self._segs or self._seg_used + n > len(self._segs[-1]):
            self._segs.append(np.empty((max(seg_rows, n), self.row_bytes), np.uint8))
            self._seg_used = 0
        r0 = self._seg_used
        dst = torch.from_numpy(self._segs[-1][r0 : r0 + n])
        dst.copy_(host.view(n, self.row_bytes))
        self._seg_used += n
        self._rows += n
        counts = np.diff(qsl)
        rows = r0 + qsl[:-1]
        if self._retired or self._retired_ext:
            late = np.array(
                [
                    r in self._retired
                    or r in self._retired_ext
                    or r.rsplit("-", 1)[0] in self._retired_ext
                    for r in request_ids
                ],
                bool,
            )
            if late.any():
                self._dead_rows += int(counts[late].sum())
                request_ids = [r for r, x in zip(request_ids, late) if not x]
                starts, counts, rows = starts[~late], counts[~late], rows[~late]
        ids = np.array([self._ix_for(r) for r in request_ids], np.int64)
        self._spans.extend(
            ix=ids,
            start=starts,
            count=counts,
            seg=len(self._segs) - 1,
            row=rows,
            gen=gen,
        )

    def _file(self, req_ids: list[str], lens: list[int]):
        """Scatter arena rows into per-output arrays; earliest generation wins."""
        arrays = [np.zeros((max(L, 0), self.row_bytes), np.uint8) for L in lens]
        haves = [np.zeros(max(L, 0), bool) for L in lens]
        row_gens = [np.full(max(L, 0), -1, np.int64) for L in lens]
        req_gen = np.full(len(req_ids), -1, np.int64)
        t = self._spans
        if not t.n:
            return arrays, haves, row_gens, req_gen, 0
        lut = np.full(self._next_ix, -1, np.int64)
        for i, rid in enumerate(req_ids):
            ixs = self._lookup_ixs(rid)
            if ixs:
                lut[ixs] = i
        req = lut[t.col("ix")]
        sel = np.nonzero(req >= 0)[0]
        if not len(sel):
            return arrays, haves, row_gens, req_gen, 0
        req = req[sel]
        starts, counts = t.col("start")[sel], t.col("count")[sel]
        segs, rows, gens = t.col("seg")[sel], t.col("row")[sel], t.col("gen")[sel]
        held = int(counts.sum())
        # Keep every generation's spans and pick the earliest generation per
        # (request, position) below: when a refit bumps the prefix-cache
        # generation, vLLM recomputes prior tokens under the new weights,
        # but their emitted rollout logprobs came from the earlier generation
        # that originally sampled them. Prefix-cache hits were served at the
        # request's admission generation (first_gen).
        first_gen = np.full(len(req_ids), np.iinfo(np.int64).max, np.int64)
        np.minimum.at(first_gen, req, gens)
        seen = first_gen != np.iinfo(np.int64).max
        req_gen[seen] = first_gen[seen]
        tot = int(counts.sum())
        first = np.cumsum(counts) - counts
        off = np.arange(tot, dtype=np.int64) - np.repeat(first, counts)
        req = np.repeat(req, counts)
        pos = np.repeat(starts, counts) + off
        loc = np.repeat(rows, counts) + off
        seg = np.repeat(segs, counts)
        gen = np.repeat(gens, counts)
        lens_a = np.array(lens, np.int64)
        ok = (pos >= 0) & (pos < lens_a[req])
        req, pos, loc, seg, gen = req[ok], pos[ok], loc[ok], seg[ok], gen[ok]
        if not len(req):
            return arrays, haves, row_gens, req_gen, held
        key = req * (int(lens_a.max(initial=0)) + 1) + pos
        # Earliest generation wins per (request, position); within the same
        # generation, the latest chronological write wins (normal preemption).
        rev_key = key[::-1]
        rev_gen = gen[::-1]
        idx_rev = np.lexsort((rev_gen, rev_key))
        sorted_key = rev_key[idx_rev]
        first_mask = np.empty(len(sorted_key), dtype=bool)
        first_mask[0] = True
        first_mask[1:] = sorted_key[1:] != sorted_key[:-1]
        keep = len(key) - 1 - idx_rev[first_mask]
        req, pos, loc, seg, gen = (
            req[keep],
            pos[keep],
            loc[keep],
            seg[keep],
            gen[keep],
        )
        order = np.lexsort((pos, seg, req))
        req, pos, loc, seg, gen = (
            req[order],
            pos[order],
            loc[order],
            seg[order],
            gen[order],
        )
        cut = np.nonzero((np.diff(req) != 0) | (np.diff(seg) != 0))[0] + 1
        bounds = zip(np.concatenate(([0], cut)), np.concatenate((cut, [len(req)])))

        def copy(ab) -> None:
            a, b = ab
            r, g, p = int(req[a]), int(seg[a]), pos[a:b]
            haves[r][p] = True
            row_gens[r][p] = gen[a:b]
            if p[-1] - p[0] == b - a - 1:
                np.take(self._segs[g], loc[a:b], 0, arrays[r][p[0] : p[-1] + 1], "clip")
            else:
                arrays[r][p] = self._segs[g][loc[a:b]]

        list(self._pool.map(copy, bounds))
        return arrays, haves, row_gens, req_gen, held

    def _fill_from_live(
        self, toks: np.ndarray, rows: np.ndarray, have: np.ndarray, gen: int, skip
    ) -> int:
        """Fill missing prompt positions from running requests' arena rows."""
        filled = 0
        exact = self._live_exact.get(toks.tobytes(), set())
        for tier in (exact, None):
            miss = ~have
            if not miss.any():
                break
            hi = int(np.nonzero(miss)[0][-1]) + 1
            lcp_by_ix = np.zeros(self._next_ix, np.int64)
            if tier is not None:
                for ext in tier - skip:
                    ixs = self._lookup_ixs(ext)
                    if ixs:
                        lcp_by_ix[ixs] = hi
            else:
                key = toks[:_DONOR_KEY_TOKENS].tobytes()
                for ext in self._live_index.get(key, set()) - skip - exact:
                    live_toks = self._live_prompts.get(ext)
                    if live_toks is None:
                        continue
                    lcp = min(_lcp(toks[:hi], live_toks), hi)
                    ixs = self._lookup_ixs(ext)
                    if ixs:
                        lcp_by_ix[ixs] = lcp
            if lcp_by_ix.any():
                filled += self._fill_from_spans(lcp_by_ix, rows, have, gen)
        return filled

    def _fill_from_spans(
        self, lcp_by_ix: np.ndarray, rows: np.ndarray, have: np.ndarray, gen: int
    ) -> int:
        """Copy rows at missing positions < lcp of each donor index."""
        miss = ~have
        t = self._spans
        lc = lcp_by_ix[t.col("ix")]
        starts = t.col("start")
        sel = np.nonzero((lc > 0) & (t.col("gen") == gen) & (starts < lc))[0]
        if not len(sel):
            return 0
        starts, lc = starts[sel], lc[sel]
        counts = np.minimum(t.col("count")[sel], lc - starts)
        first = np.cumsum(counts) - counts
        off = np.arange(int(counts.sum()), dtype=np.int64) - np.repeat(first, counts)
        pos = np.repeat(starts, counts) + off
        loc = np.repeat(t.col("row")[sel], counts) + off
        seg = np.repeat(t.col("seg")[sel], counts)
        ok = miss[pos]
        pos, loc, seg = pos[ok], loc[ok], seg[ok]
        pos, idx = np.unique(pos, return_index=True)
        loc, seg = loc[idx], seg[idx]
        for g in np.unique(seg):
            m = seg == g
            rows[pos[m]] = self._segs[int(g)][loc[m]]
        have[pos] = True
        return len(pos)

    def _drop_live_prompt(self, rid: str) -> None:
        toks = self._live_prompts.pop(rid, None)
        if toks is None:
            return
        for index, key in (
            (self._live_index, toks[:_DONOR_KEY_TOKENS].tobytes()),
            (self._live_exact, toks.tobytes()),
        ):
            live = index.get(key)
            if live is not None:
                live.discard(rid)
                if not live:
                    del index[key]

    def register_prompts(self, items) -> None:
        """Register ``(request_id, prompt_token_ids)`` of submitted requests as live donors."""
        with self._lock:
            for rid, toks in items:
                self._drop_live_prompt(rid)
                self._retired.pop(rid, None)
                self._retired_ext.pop(rid, None)
                toks = np.asarray(toks, np.int64)
                self._live_prompts[rid] = toks
                key = toks[:_DONOR_KEY_TOKENS].tobytes()
                self._live_index.setdefault(key, set()).add(rid)
                self._live_exact.setdefault(toks.tobytes(), set()).add(rid)

    def release(self, request_ids) -> None:
        """Drop the rows of requests that will not be collected (aborted)."""
        with self._lock:
            self._sync()
            ixs = [k for r in request_ids for k in self._lookup_ixs(r)]
            if ixs:
                ix = self._spans.col("ix")
                self._dead_rows += int(self._spans.col("count")[np.isin(ix, ixs)].sum())
            self._retire(request_ids, tombstone_ext=True)
            self._maybe_compact()

    def _retire(self, request_ids, *, tombstone_ext: bool = False) -> None:
        for ext in request_ids:
            self._drop_live_prompt(ext)
            exact = self._rid_ix.get(ext)
            if exact is not None:
                ks = [exact]
                prefix = ext.rsplit("-", 1)[0]
                ext_list = self._ext_ix.get(prefix)
                if ext_list is not None and exact in ext_list:
                    ext_list.remove(exact)
                    if not ext_list:
                        del self._ext_ix[prefix]
            else:
                ks = self._ext_ix.pop(ext, [])
            for k in ks:
                rid = self._ix_rid.pop(k, None)
                if rid is not None:
                    self._rid_ix.pop(rid, None)
                    self._retired[rid] = None
            if tombstone_ext and not ks:
                self._retired_ext[ext] = None
        while len(self._retired) > self.RETIRED_IDS:
            self._retired.popitem(last=False)
        while len(self._retired_ext) > self.RETIRED_IDS:
            self._retired_ext.popitem(last=False)

    def _clear(self, prompts: bool) -> None:
        self._segs.clear()
        self._seg_used = 0
        self._spans.n = 0
        self._rid_ix.clear()
        self._ix_rid.clear()
        self._ext_ix.clear()
        self._next_ix = 0
        self._rows = self._dead_rows = 0
        if prompts:
            self._live_prompts.clear()
            self._live_index.clear()
            self._live_exact.clear()

    def _maybe_compact(self) -> None:
        if not self._rid_ix:
            self._clear(prompts=False)
            return
        live_rows = self._rows - self._dead_rows
        min_dead = max(self.COMPACT_BYTES // self.row_bytes, 1)
        if self._dead_rows >= max(live_rows, min_dead):
            self._compact()

    def _compact(self) -> None:
        """Copy live rows into fresh segments and renumber active requests."""
        t = self._spans
        live_ix = np.fromiter(self._ix_rid, np.int64, len(self._ix_rid))
        remap = np.full(self._next_ix, -1, np.int64)
        remap[live_ix] = np.arange(len(live_ix))
        t.keep(remap[t.col("ix")] >= 0)
        t.col("ix")[:] = remap[t.col("ix")]
        segs, rows, counts = t.col("seg"), t.col("row"), t.col("count")
        new_segs, new_rows = np.empty_like(segs), np.empty_like(rows)
        old, self._segs = self._segs, []
        for g in np.unique(segs):
            m = segs == g
            c = counts[m]
            first = np.cumsum(c) - c
            n = int(c.sum())
            src = np.repeat(rows[m], c) + (np.arange(n) - np.repeat(first, c))
            self._segs.append(np.take(old[int(g)], src, axis=0))
            new_segs[m] = len(self._segs) - 1
            new_rows[m] = first
        segs[:] = new_segs
        rows[:] = new_rows
        del old
        self._seg_used = len(self._segs[-1]) if self._segs else 0
        self._rows = int(counts.sum())
        self._dead_rows = 0
        self._rid_ix = {rid: int(remap[k]) for rid, k in self._rid_ix.items()}
        self._ix_rid = {k: rid for rid, k in self._rid_ix.items()}
        self._ext_ix = {
            ext: [int(remap[k]) for k in ks if remap[k] >= 0]
            for ext, ks in self._ext_ix.items()
        }
        self._ext_ix = {ext: ks for ext, ks in self._ext_ix.items() if ks}
        self._next_ix = len(live_ix)

    def _sync(self) -> None:
        """Wait until every captured step is in the arena."""
        self._flush()
        self._q.join()
        if self._err is not None:
            err, self._err = self._err, None
            raise RuntimeError("TRACE side store failed") from err

    def collect(self, items) -> tuple[list[Optional[np.ndarray]], dict[str, int]]:
        """Collect ``[prompt+response-1, extra_rows*topk]`` rows per finished request.

        Accepts ``(request_id, prompt_token_ids, token_ids)`` tuples or
        ``RequestOutput``-like objects.
        """
        with self._lock:
            return self._collect(items)

    def _collect(self, items):
        self._sync()
        parsed = [
            tuple(item)
            if isinstance(item, (tuple, list))
            else (item.request_id, item.prompt_token_ids, item.outputs[0].token_ids)
            for item in items
        ]
        req_ids = [r for r, _, _ in parsed]
        lens = [len(p) + len(t) - 1 for _, p, t in parsed]
        prompts = [len(p) for _, p, _ in parsed]
        arrays, haves, row_gens, req_gen, held = self._file(req_ids, lens)
        req_gen[req_gen < 0] = self._gen
        toks_all = [np.asarray(p, np.int64) for _, p, _ in parsed]
        this_call: dict[int, list] = {}
        gen_haves: list[np.ndarray] = []
        for i in range(len(parsed)):
            p = min(prompts[i], len(haves[i]))
            g = int(req_gen[i])
            gh = haves[i][:p] & (row_gens[i][:p] == g)
            gen_haves.append(gh)
            this_call.setdefault(g, []).append((toks_all[i][:p], arrays[i][:p], gh))
        skip = set(req_ids)
        filled = 0
        for i in range(len(parsed)):
            p = min(prompts[i], len(haves[i]))
            g = int(req_gen[i])
            # Prefer admission-generation donor rows for missing prompt positions
            # and for the prefix strictly before the request's first g-gen token
            # (which was served from g's prefix cache even if later recomputed).
            # Positions >= first_g that ran for the first time in a later gen
            # (interrupted chunked prefill) keep their own later-gen rows.
            first_g = int(np.nonzero(gen_haves[i])[0][0]) if gen_haves[i].any() else p
            need = ~haves[i][:p]
            need[:first_g] = True
            if not need.any():
                continue
            toks = toks_all[i][:p]
            donors = list(self._prompt_rows.get(g, {}).values()) + this_call[g]
            for d_toks, d_rows, d_have in donors:
                lcp = _lcp(toks, d_toks)
                if lcp == 0:
                    continue
                take = need[:lcp] & d_have[:lcp]
                if take.any():
                    idx = np.nonzero(take)[0]
                    arrays[i][idx] = d_rows[idx]
                    haves[i][idx] = True
                    row_gens[i][idx] = g
                    gen_haves[i][idx] = True
                    filled += len(idx)
                    need[:lcp] &= ~take
                if not need.any():
                    break
            if need.any() and self._live_prompts:
                live_have = ~need
                live_filled = self._fill_from_live(
                    toks, arrays[i][:p], live_have, g, skip
                )
                if live_filled:
                    got = live_have & need
                    haves[i][:p] |= got
                    row_gens[i][:p][got] = g
                    gen_haves[i] |= got
                    filled += live_filled
        for i in range(len(parsed)):
            p = min(prompts[i], len(haves[i]))
            g = int(req_gen[i])
            pool = self._prompt_rows.setdefault(g, collections.OrderedDict())
            key = toks_all[i][:p].tobytes()
            if p and gen_haves[i].all():
                if key in pool:
                    pool.move_to_end(key)
                else:
                    entry_rows = arrays[i][:p].copy()
                    entry_bytes = entry_rows.nbytes
                    if entry_bytes <= self.PROMPT_CACHE_BYTES:
                        pool[key] = (toks_all[i][:p], entry_rows, gen_haves[i].copy())
                        self._prompt_cache_bytes += entry_bytes
                        self._evict_prompt_cache()
        missing = int(sum((~h).sum() for h in haves))
        self._dead_rows += held
        self._retire(list(skip))
        self._maybe_compact()
        oldest = self._gen
        if self._spans.n:
            oldest = min(oldest, int(self._spans.col("gen").min()))
        for g in [g for g in self._prompt_rows if g < oldest]:
            for _, d_rows, _ in self._prompt_rows.pop(g).values():
                self._prompt_cache_bytes -= d_rows.nbytes
        stats = {"prefix_filled": filled, "missing": missing}
        self._capture_counts.update(rows=sum(map(len, arrays)), **stats)
        return arrays, stats

    def _evict_prompt_cache(self) -> None:
        while self._prompt_cache_bytes > self.PROMPT_CACHE_BYTES and self._prompt_rows:
            oldest_gen = min(self._prompt_rows)
            pool = self._prompt_rows[oldest_gen]
            if not pool:
                del self._prompt_rows[oldest_gen]
                continue
            _, (_, d_rows, _) = pool.popitem(last=False)
            self._prompt_cache_bytes -= d_rows.nbytes
            if not pool:
                del self._prompt_rows[oldest_gen]


class _PinnedRing:
    """FIFO pinned host buffer for the side store's D2H copies."""

    def __init__(self, capacity: int) -> None:
        self._pin = torch.cuda.is_available()
        self._buf = torch.empty(capacity, dtype=torch.uint8, pin_memory=self._pin)
        self._cap = capacity
        self._live: "collections.deque[tuple[int, int]]" = collections.deque()
        self._cv = threading.Condition()
        self._err: Optional[BaseException] = None

    def fail(self, err: BaseException) -> None:
        with self._cv:
            self._err = err
            self._cv.notify_all()

    def _fit(self, nbytes: int) -> Optional[int]:
        if not self._live:
            return 0
        head, tail = self._live[-1][1], self._live[0][0]
        if head > tail:
            if self._cap - head >= nbytes:
                return head
            return 0 if tail >= nbytes else None
        return head if tail - head >= nbytes else None

    def alloc(
        self, nbytes: int, block: bool = True
    ) -> Optional[tuple[torch.Tensor, Any]]:
        if nbytes > self._cap // 2:
            if self._err is not None:
                raise RuntimeError("TRACE side store failed") from self._err
            return torch.empty(nbytes, dtype=torch.uint8, pin_memory=self._pin), None
        with self._cv:
            while True:
                if self._err is not None:
                    raise RuntimeError("TRACE side store failed") from self._err
                start = self._fit(nbytes)
                if start is not None:
                    break
                if not block:
                    return None
                self._cv.wait()
            slot = (start, start + nbytes)
            self._live.append(slot)
        return self._buf[slot[0] : slot[1]], slot

    def release(self, slot: Any) -> None:
        if slot is None:
            return
        with self._cv:
            assert self._live and self._live[0] == slot
            self._live.popleft()
            self._cv.notify_all()


def _install_layer_tracking() -> None:
    """Record the running MoE layer around each runner call."""
    from vllm.model_executor.layers.fused_moe.runner.moe_runner import MoERunner

    if getattr(MoERunner, "_nrl_trace_layer", False):
        return
    orig = MoERunner._forward_impl

    def _forward_impl(self, *args, **kwargs):
        global _CURRENT_MOE_LAYER
        _CURRENT_MOE_LAYER = int(self.layer_id)
        try:
            return orig(self, *args, **kwargs)
        finally:
            _CURRENT_MOE_LAYER = None

    MoERunner._forward_impl = _forward_impl
    MoERunner._nrl_trace_layer = True


def _install_fc1_capture() -> None:
    """Capture fc1 codes from the per-token input quantize of the TRT-LLM experts."""
    from vllm.model_executor.layers.fused_moe.experts import trtllm_nvfp4_moe

    orig = trtllm_nvfp4_moe.quantize_nvfp4_per_token_input
    if getattr(orig, "_nrl_trace", False):
        return

    def quantize_nvfp4_per_token_input(hidden_states: torch.Tensor):
        out = orig(hidden_states)
        capture_fc1(*out)
        return out

    quantize_nvfp4_per_token_input._nrl_trace = True  # type: ignore[attr-defined]
    trtllm_nvfp4_moe.quantize_nvfp4_per_token_input = quantize_nvfp4_per_token_input


def capture_fc1(
    packed_codes: torch.Tensor, block_scale: torch.Tensor, token_scale: torch.Tensor
) -> None:
    if _LAYOUT is None or _CURRENT_MOE_LAYER is None:
        return
    # Under TP > 1, prepare_output merges _TRACE_BUF via uint8 ReduceOp.MAX to rank 0.
    # Only rank 0 writes fc1 so non-first ranks stay zero and never corrupt fp32/e4m3 bytes.
    if _TP_MERGE is not None and not _TP_MERGE.is_first_rank:
        return
    rec = _LAYOUT.fc1_records.get(_CURRENT_MOE_LAYER)
    if rec is None:
        return
    n = packed_codes.shape[0]
    if n == 0:
        return
    from nemo_rl.quantization.trace.encode_triton import encode_fc1_into

    k = _LAYOUT.topk
    out = _TRACE_BUF[:n].view(n, -1)[
        :, rec.row_offset * k : (rec.row_offset + rec.rows) * k
    ]
    encode_fc1_into(
        out,
        packed_codes.view(torch.uint8).reshape(n, -1),
        block_scale.view(torch.uint8).reshape(n, -1),
        token_scale,
        _LAYOUT.hidden_size,
    )


class TraceFc2CaptureMixin:
    """Mixed into NeMo-RL's per-token TRT-LLM experts class (fc2 capture)."""

    def apply(self, hidden_states: torch.Tensor, *args, **kwargs):
        rec = None
        if _LAYOUT is not None and _CURRENT_MOE_LAYER is not None:
            rec = _LAYOUT.fc2_records.get(_CURRENT_MOE_LAYER)
        if rec is None:
            return super().apply(hidden_states, *args, **kwargs)  # type: ignore[misc]
        global _FC2_WANTED, _FC2_TOKENS
        from nemo_rl.quantization.trace.encode_triton import encode_fc2_into

        _FC2_TOKENS = 0
        _FC2_WANTED = True
        try:
            out = super().apply(hidden_states, *args, **kwargs)  # type: ignore[misc]
        finally:
            _FC2_WANTED = False
        n = _FC2_TOKENS
        if n <= 0 or _FC2_SCRATCH is None:
            return out
        k = _LAYOUT.topk
        codes, scales, tokens = (t[:n] for t in _FC2_SCRATCH)
        dst = _TRACE_BUF[:n].view(n, -1)[
            :, rec.row_offset * k : (rec.row_offset + rec.rows) * k
        ]
        encode_fc2_into(dst, codes, scales, tokens, _LAYOUT.moe_intermediate_size)
        return out


def register_vllm_plugin() -> None:
    """Wrap ``RoutedExpertsCapturer.__init__`` in memory when TRACE is active."""
    if not trace_layout.trace_requested():
        return
    from vllm.model_executor.layers.fused_moe.routed_experts_capturer import (
        RoutedExpertsCapturer,
    )

    if getattr(RoutedExpertsCapturer, "_nrl_trace_init", False):
        return
    orig_init = RoutedExpertsCapturer.__init__

    def _init(self, max_num_batched_tokens, vllm_config):
        orig_init(self, max_num_batched_tokens, vllm_config)
        register_capturer(self, vllm_config)

    RoutedExpertsCapturer.__init__ = _init  # type: ignore[method-assign]
    RoutedExpertsCapturer._nrl_trace_init = True  # type: ignore[attr-defined]
