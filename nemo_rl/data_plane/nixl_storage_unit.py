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
"""NixlStorageUnit: a CPU Ray actor that owns one NIXL-registered DRAM slab.

Passive on the data path: clients WRITE and READ one-sided. The unit only
serves small control RPCs (alloc, commit, resolve_keys, release_rows) and
tracks pins and refcounts so a region is never reused under an in-flight read.

Index-addressed, like TransferQueue's SimpleStorage: a row (TQ global index)
belongs to unit ``unit_ids[gidx % N]``, and that unit keeps the row's
``field -> (blob, entry)`` index. The TQ controller stores no locations.

Started by :func:`nemo_rl.data_plane.adapters.tq_nixl.initialize_nixl_storage`;
the store-side pieces it uses live in :mod:`nemo_rl.data_plane.nixl`.
"""

from __future__ import annotations

import functools
import logging
import os
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any

import msgspec
import numpy as np
import ray

from nemo_rl.data_plane.interfaces import NIXL_SSD_DIRNAME
from nemo_rl.data_plane.local_disk import default_ssd_dir, require_disk_backed
from nemo_rl.data_plane.nixl import blob_format
from nemo_rl.data_plane.nixl.allocator import SlabAllocator, align_up
from nemo_rl.data_plane.nixl.control import UnitServer
from nemo_rl.data_plane.nixl.errors import DataPlaneBusy, UnitFull
from nemo_rl.data_plane.nixl.nixl_io import NixlEndpoint
from nemo_rl.distributed import numa_utils

log = logging.getLogger(__name__)

# IO jobs (spill writes, stage reads) queued or running at once. Each holds an IO-area
# region, so the area bounds it; this caps the count when blobs are tiny.
_MAX_IO_JOBS = 256
SPILL_RETRY_S = 5.0  # between retries of a spill whose file write failed

# A row's index entry: (blob_id, off_in_blob, len, kind, dtype, shape).
RowEntry = tuple[str, int, int, str, str | None, tuple[int, ...] | None]


def split_key(key: str) -> tuple[int, str]:
    """``"<global_index>@<field>"`` (TQ's KV key) -> ``(global_index, field)``."""
    gidx, sep, fld = str(key).partition("@")
    if not sep:
        raise ValueError(f"not a TransferQueue key '<global_index>@<field>': {key!r}")
    return int(gidx), fld


def io_area_bytes(ssd_dir: str | None, staging_bytes: int) -> int:
    """Bytes of IO area a unit pins beside its put area: 0 with the SSD tier off.

    The area is pinned in addition to ``slab_bytes``, so turning the tier on
    never shrinks the put area; a unit with the tier on holds
    ``slab_bytes + staging_bytes`` (4 KiB aligned).
    """
    if not ssd_dir:
        return 0
    io = int(staging_bytes) // 4096 * 4096
    if io <= 0:
        raise ValueError(f"ssd staging_bytes={staging_bytes} must be >= 4096")
    return io


@dataclass
class BlobRec:
    off: int
    nbytes: int
    refs: int  # row-index entries that point at this blob
    created_at: float
    published: bool = False  # its entries are in the row index (commit done)
    entries: list[blob_format.Entry] | None = None  # parsed at commit, until published
    last_resolve_at: float = 0.0
    pins: dict[str, float] = field(default_factory=dict)  # pin_id → expiry (monotonic)
    holds: int = 0  # copies of the slab region running now (save_shard), and captures
    captured: int = 0  # of ``holds``: those of a retained capture, which pin no IO copy
    # SSD tier (only with ssd enabled). A blob lives in the put area (in_slab), or
    # in the IO area while its put is written to disk (staged_off set, disk None),
    # or on disk (disk = fd of an already unlinked file) with an optional staged
    # copy in the IO area (staged_off). Published with no file yet (disk None,
    # spill_due): its IO copy is the only copy and is never evicted.
    in_slab: bool = True
    disk: int | None = None
    staged_off: int | None = (
        None  # offset in the IO area: the put's region or the staged copy
    )
    staging: bool = False  # an IO job (spill write or stage read) owns staged_off now
    stage_failed: bool = (
        False  # the last stage read failed; the next resolve says so once
    )
    # A published spill whose file is not written yet (no IO job could take it, or
    # the last write failed at spill_failed_at): the ticker submits it again.
    spill_due: bool = False
    spill_failed_at: float = 0.0
    staged_at: float = 0.0
    picked_up: bool = False  # a reader pinned the staged copy since it was staged
    wait_since: float = 0.0  # first pending reply of the current stage

    def pin_expiry(self, now: float) -> float:
        live = [t for t in self.pins.values() if t > now]
        return max(live) if live else now


def _free_at(a: SlabAllocator, off: int, nbytes: int, at: float, now: float) -> None:
    if at <= now:
        a.free(off, nbytes)
    else:
        a.quarantine(off, nbytes, at)


def _close(fd: int) -> None:
    try:
        os.close(fd)
    except OSError:
        pass


def _write_all(fd: int, view: memoryview) -> None:
    done = 0
    while done < len(view):
        n = os.pwrite(fd, view[done:], done)
        if n <= 0:
            raise OSError("write made no progress")
        done += n


_COPY_CHUNK = 64 << 20


def _copy_out(fd: int, f, nbytes: int) -> None:
    """Append the first ``nbytes`` of file ``fd`` to open file ``f``."""
    done = 0
    while done < nbytes:
        chunk = os.pread(fd, min(nbytes - done, _COPY_CHUNK), done)
        if not chunk:
            raise OSError("short read copying a spilled blob")
        f.write(chunk)
        done += len(chunk)


def _locked(fn):
    """Serialise a unit method under the unit lock.

    Unit state is touched by the ZMQ server thread and by (rare) Ray-called
    methods; one re-entrant lock serialises both.
    """

    @functools.wraps(fn)
    def wrapper(self, *args, **kwargs):
        with self._mu:
            return fn(self, *args, **kwargs)

    return wrapper


@ray.remote(num_cpus=1, num_gpus=0, max_restarts=0, max_task_retries=0)
class NixlStorageUnit:  # pragma: no cover
    """Owns one registered DRAM slab.

    Clients reach it over ZMQ (``info()["zmq"]``)
    for alloc / commit / resolve_keys / release_rows; Ray is only its lifecycle and admin path.
    """

    # Set by _init_ssd (which the tests' bare units also call).
    ssd_dir: str | None
    staging_: SlabAllocator | None
    staging_base: int
    pickup_s: float
    ssd_stats: dict[str, float]
    _io_jobs: int
    _max_io_jobs: int
    _spill_error: str
    _failed_spill_bytes: int
    _staged: dict[str, BlobRec]
    alloc_: SlabAllocator
    _worker: ThreadPoolExecutor

    def __init__(
        self,
        unit_id: int,
        slab_bytes: int,
        *,
        read_pin_s: float,  # from tq_nixl.check_timeouts, the one source
        nixl_backend: str = "UCX",
        nixl_init_params: dict[str, Any] | None = None,
        directory: Any = None,
        numa_mode: str = "auto",
        numa_index: int = 0,
        ssd_enabled: bool = False,
        ssd_dir: str | None = None,
        staging_bytes: int = 0,
        pickup_s: float = 10.0,
        io_threads: int = 1,  # tq_nixl.ssd_config passes the configured value
        alloc_lease_s: float | None = None,
    ) -> None:
        # A configured path on RAM only warns; a default that lands there stops.
        ssd_dir_explicit = ssd_dir is not None
        if ssd_enabled:
            # Resolved here, on the unit's own node: /raid on one node says
            # nothing about another's.
            ssd_dir = ssd_dir or default_ssd_dir(NIXL_SSD_DIRNAME)
        self.unit_id = int(unit_id)
        self.read_pin_s = float(read_pin_s)
        # An allocation not committed within this long belongs to a writer that
        # crashed or gave up; it is retired (see _sweep).
        self.alloc_lease_s = alloc_lease_s
        # Socket binding (nemo_rl/distributed/numa_utils.py): with numa=auto on a node
        # with >= 2 sockets, the k-th unit on the node (numa_index) pins its threads
        # and slab pages to socket k % sockets; a no-op on single-socket nodes.
        self.numa_node: int | None = None
        nixl_init_params = dict(nixl_init_params or {})
        auto = numa_mode == "auto" and os.environ.get("NRL_DISABLE_NUMA_BINDING") != "1"
        sockets = numa_utils.cpu_nodes() if auto else {}
        if len(sockets) >= 2:
            node = sorted(sockets)[int(numa_index) % len(sockets)]
            numa_utils.bind_process(sockets[node])
            # No NIC restriction: limiting a unit to its socket's rails broke
            # cross-node endpoint creation with clients on other rails (86n job
            # 1072049: "UCX endpoint create failed", NIXL_ERR_BACKEND). CPU and
            # memory stay socket-local; NICs stay as UCX_NET_DEVICES allows.
            self.numa_node = node
        self._nics = nixl_init_params.get("device_list", "env")
        # With the SSD tier on, the IO area is pinned beside the put area, so
        # the put area keeps its configured size.
        io_bytes = io_area_bytes(ssd_dir, int(staging_bytes))
        self.slab = np.empty(int(slab_bytes) + io_bytes, dtype=np.uint8)
        if self.numa_node is not None:
            numa_utils.first_touch(self.slab)
        self._mu = threading.RLock()
        self._init_ssd(
            int(slab_bytes),
            ssd_dir,
            int(staging_bytes),
            float(pickup_s),
            int(io_threads),
            ssd_dir_explicit=ssd_dir_explicit,
        )
        self.ep = NixlEndpoint(
            f"unit-{self.unit_id}-{uuid.uuid4().hex[:6]}",
            backend=nixl_backend,
            init_params=nixl_init_params,
            prog_thread=True,
        )
        self.slab_base = self.ep.register(self.slab)
        self.blobs: dict[str, BlobRec] = {}
        self.rows: dict[int, dict[str, RowEntry]] = {}  # gidx → field → entry
        self._pins: dict[str, list[str]] = {}  # pin_id → blob_ids
        self._pin_exp: dict[str, float] = {}  # pin_id → expiry (monotonic)
        self.retired_bytes = 0  # regions of WRITEs that never reached DONE
        # Blobs released while a checkpoint still copies them: freed once the
        # save's holds drop (save_shard's finally).
        self._released_held: dict[str, BlobRec] = {}
        self.checkpointing = False
        self.clears_during_save = 0
        # token -> (held blobs, live keys) of a two-phase capture (capture_shard).
        self._captures: dict[
            str, tuple[list[tuple[str, BlobRec, int]], dict[str, list[str]]]
        ] = {}
        # A key of a retained cut was updated or cleared (persist_shard refuses).
        self._cut_disturbed = False
        self._directory = directory  # admin/restore only; never on the op path
        self.node_id = ray.get_runtime_context().get_node_id()
        self._server = UnitServer(
            {
                "alloc": self.alloc,
                "commit": self.commit,
                "abort": self.abort,
                "release_rows": self.release_rows,
                "resolve_keys": self.resolve_keys,
                "unpin": self.unpin,
            },
            self._mu,
        )
        self._start_ticker()

    # ------------------------------------------------------------------ SSD tier
    # Spill, not demote. Data is read oldest first (the FIFO contract), so a put
    # the put area cannot take goes to disk from birth and data already in the put
    # area never moves: no victims, no pin drain, no eviction policy. The put's
    # WRITE lands in the IO area (pinned beside the put area: a unit with the
    # tier on holds slab_bytes + staging_bytes), and its commit publishes the blob at once: its bytes are in the unit's
    # memory, the same guarantee a put-area blob has. An IO worker then writes
    # the file; readers meanwhile read the IO-area copy, which stays after the
    # write as a staged copy (evictable once unpinned). A write that fails keeps
    # that copy, which is then the only one, and the ticker retries the write.
    # A read of a disk blob with no copy gets "pending" while a worker reads the
    # file into the IO area, then reads it pinned. Disk I/O is plain blocking
    # file I/O on `io_threads` workers, outside _mu: a hung disk stalls spills
    # and cold reads, never the put area. An IO job owns its IO-area region
    # (and its file) until it ends, so neither is freed under it, whichever
    # thread runs it.
    def _init_ssd(
        self,
        slab_bytes: int,
        ssd_dir: str | None,
        staging_bytes: int,
        pickup_s: float,
        io_threads: int,
        ssd_dir_explicit: bool = True,  # False: ssd_dir is the node default
    ) -> None:
        self.ssd_dir = None
        self.staging_ = None
        self.staging_base = slab_bytes
        self.pickup_s = pickup_s
        self.ssd_stats = {
            "spilled_bytes": 0,
            "spills": 0,
            "spill_failures": 0,
            "spill_retries": 0,
            "staged_bytes": 0,
            "stages": 0,
            "stage_failures": 0,
            "stage_wait_ms_max": 0.0,
            "busy_replies": 0,
        }
        self._io_jobs = 0  # IO jobs queued or running
        self._max_io_jobs = _MAX_IO_JOBS
        # IO-area bytes held by live spills whose file write failed (their IO copy
        # is the only copy and is never evicted). While > 0, a put or cold read
        # that finds the IO area full fails (UnitFull / failed), not Busy / pending.
        # It drops when such a blob's retry succeeds or the blob is released.
        # _spill_error is only the last error text, for the message.
        self._failed_spill_bytes = 0
        self._spill_error = ""
        self._staged = {}  # blobs with a staged copy
        self.alloc_ = SlabAllocator(slab_bytes)
        if not ssd_dir:
            return
        self.staging_ = SlabAllocator(io_area_bytes(ssd_dir, staging_bytes))
        require_disk_backed(
            ssd_dir,
            setting="data_plane.nixl.ssd.path",
            explicit=ssd_dir_explicit,
        )
        self.ssd_dir = os.path.join(
            ssd_dir, f"nixl-unit-{self.unit_id}-{uuid.uuid4().hex[:6]}"
        )
        os.makedirs(self.ssd_dir, exist_ok=True)
        self._worker = ThreadPoolExecutor(io_threads, thread_name_prefix="nvdp-io")

    def _start_ticker(self) -> None:
        """Start the maintenance ticker; call once the unit is fully built."""
        threading.Thread(target=self._tick, name="nvdp-tick", daemon=True).start()

    def _tick(self, every: float = 1.0, report_s: float = 30.0) -> None:
        """Ticker thread: free what aged out and what dead clients left.

        Also drops expired pins and stale allocations, and (SSD on) prints
        stats when they change.
        """
        last, last_at = None, 0.0
        while True:
            time.sleep(every)
            try:
                with self._mu:
                    now = time.monotonic()
                    self._reclaim(now)
                    self._sweep(now)
                    self._submit_due_spills(now)
            except Exception:  # noqa: BLE001 - keep ticking; the next tick retries
                log.exception("unit %d: tick failed", self.unit_id)
                continue
            now = time.monotonic()
            if self.ssd_dir is None or now - last_at < report_s:
                continue
            last_at = now
            with self._mu:
                st = {**self._ssd_stats(), "slab_used": self.alloc_.used_bytes}
            if st != last:
                print(f"[nvdp-ssd] unit {self.unit_id} stats {st}", flush=True)
                last = st

    def _ssd_stats(self) -> dict[str, Any]:
        return {
            **self.ssd_stats,
            "staging_used_bytes": self.staging_.used_bytes,
            "disk_only_blobs": sum(r.disk is not None for r in self.blobs.values()),
        }

    def _reclaim(self, now: float) -> None:
        self.alloc_.reclaim(now)
        if self.staging_ is not None:
            self.staging_.reclaim(now)

    def _sweep(self, now: float) -> None:
        """Forget what dead clients left behind (caller holds ``_mu``).

        Pins of readers that never unpinned are dropped once expired. An
        allocation never committed within ``alloc_lease_s`` is retired, not
        freed: its writer may have a WRITE still in flight (as ``abort(in_flight=True)``).
        """
        for pin_id in [p for p, t in self._pin_exp.items() if t <= now]:
            self.unpin(pin_id)
        lease = getattr(self, "alloc_lease_s", None)
        if not lease:
            return
        for b, rec in list(self.blobs.items()):
            if rec.published or rec.staging or now - rec.created_at <= lease:
                continue
            del self.blobs[b]
            if not rec.in_slab and rec.staged_off is None:
                # Already spilled to disk: no RDMA can target it any more.
                self._dispose(b, rec)
            else:
                self.retired_bytes += rec.nbytes
            log.warning(
                "unit %d: retired allocation %s (%d B) never committed within %.0fs",
                self.unit_id,
                b,
                rec.nbytes,
                lease,
            )

    def _alloc_io(self, nbytes: int, now: float) -> int:
        """IO-area region for a put the put area cannot take.

        Busy if something will free room (jobs, staged copies, pins, quarantine),
        UnitFull if nothing will, or if the disk is failing: acked spills whose
        write failed hold the IO area until the disk comes back.
        """
        io = self.staging_
        busy = False
        if align_up(nbytes, io.align) <= io.capacity:
            try:
                return io.alloc(nbytes)
            except UnitFull:
                self._evict_staged(nbytes, now)
            try:
                return io.alloc(nbytes)
            except UnitFull:
                busy = io.used_bytes > 0
        if busy and self._failed_spill_bytes > 0:
            raise UnitFull(
                f"unit {self.unit_id}: no room for {nbytes} B; the IO area holds "
                f"spills whose disk write failed ({self._spill_error})"
            )
        if busy or self.alloc_.quarantined_bytes:
            self.ssd_stats["busy_replies"] += 1
            raise DataPlaneBusy(
                f"unit {self.unit_id} has no room for {nbytes} B yet", reason="pressure"
            )
        raise UnitFull(
            f"unit {self.unit_id}: {nbytes} B fits neither the put area nor the IO area"
        )

    def _submit_due_spills(self, now: float) -> int:
        """Queue the file write of published spills that have none running yet.

        A spill is due when its commit found every IO job slot taken, or when
        its last write failed (retried after ``SPILL_RETRY_S``; the IO copy is
        the only copy until a write succeeds). Caller holds ``_mu``. Returns
        the number queued.
        """
        queued = 0
        if self.ssd_dir is None:
            return queued
        for b, rec in self.blobs.items():
            if self._io_jobs >= self._max_io_jobs:
                break
            if not rec.spill_due or rec.staging or rec.disk is not None:
                continue
            if rec.spill_failed_at and now - rec.spill_failed_at < SPILL_RETRY_S:
                continue
            if rec.spill_failed_at:
                self.ssd_stats["spill_retries"] += 1
            self._submit_io(self._spill, b, rec)
            rec.spill_due = False
            queued += 1
        return queued

    def _submit_io(self, fn: Any, b: str, rec: BlobRec) -> None:
        """Queue an IO job that owns ``rec.staged_off`` (caller holds ``_mu``).

        Raises before any state changes, so a failed submit leaves nothing to undo.
        """
        self._worker.submit(fn, b, rec)
        self._io_jobs += 1
        rec.staging = True

    def _spill(self, b: str, rec: BlobRec) -> None:
        """IO worker: write a put's IO-area region to a file, then publish it as a disk blob."""
        fd = None
        ok = False
        err = ""
        try:
            fd = self._new_file()
            _write_all(fd, self._io_view(rec))
            ok = True
        except Exception as e:  # noqa: BLE001 - anything else would leave the job owning the region
            err = f"{type(e).__name__}: {e}"
            log.warning("unit %d: spilling %s failed: %s", self.unit_id, b, err)
        now = time.monotonic()
        with self._mu:
            rec.staging = False
            gone = self.blobs.get(b) is not rec
            if gone:
                # Released while the write ran. A checkpoint copying it still
                # holds it: _dispose frees the region when the last hold ends.
                if rec.holds == 0:
                    self._drop_staged(b, rec, rec.pin_expiry(now), now)
            elif ok:
                self._uncount_failed_spill(rec)
                rec.disk = fd
                self.ssd_stats["spilled_bytes"] += rec.nbytes
                self.ssd_stats["spills"] += 1
                # The IO copy stays as a staged copy of the newest data: readers
                # find it, and it goes when the IO area needs the room.
                rec.staged_at = now
                rec.picked_up = True
                self._staged[b] = rec
            else:
                # The blob is published and its IO copy is now the only copy:
                # keep it (never evicted while rec.disk is None) and retry.
                rec.spill_due = True
                if not rec.spill_failed_at:  # a failed retry must not count twice
                    self._failed_spill_bytes += rec.nbytes
                rec.spill_failed_at = now
                self._spill_error = err
                self.ssd_stats["spill_failures"] += 1
        if fd is not None and not (ok and not gone):
            _close(fd)
        with self._mu:
            self._io_jobs -= 1  # last: the job owned the file until here

    def _uncount_failed_spill(self, rec: BlobRec) -> None:
        """A blob whose write failed stops holding failed room (caller holds ``_mu``).

        Called when its retry succeeds or it is released; a no-op if it never failed.
        """
        if rec.spill_failed_at:
            self._failed_spill_bytes -= rec.nbytes
            rec.spill_failed_at = 0.0
            if not self._failed_spill_bytes:
                self._spill_error = ""

    def _new_file(self) -> int:
        """Open a fresh file in the SSD dir and unlink it at once; the fd keeps it.

        Nothing is left on the node's disk when the unit dies, however it dies.
        Named by a fresh uuid, not the client-supplied blob id, so no id can
        steer the path.
        """
        assert self.ssd_dir is not None  # only the SSD tier spills
        path = os.path.join(self.ssd_dir, f"{uuid.uuid4().hex}.blob")
        fd = os.open(path, os.O_RDWR | os.O_CREAT | os.O_EXCL, 0o600)
        os.unlink(path)
        return fd

    def _start_stage(self, b: str, rec: BlobRec, now: float) -> bool:
        """Stage a disk blob into the IO area; False if the IO area has no room."""
        if not rec.wait_since:
            rec.wait_since = now
        if self._io_jobs >= self._max_io_jobs:
            return True  # a job slot frees shortly
        try:
            off = self.staging_.alloc(rec.nbytes)
        except UnitFull:
            self._evict_staged(rec.nbytes, now)
            try:
                off = self.staging_.alloc(rec.nbytes)
            except UnitFull:
                return False  # pending until pins end / copies age
        rec.staged_off = off
        try:
            self._submit_io(self._stage, b, rec)
        except BaseException:
            rec.staged_off = None
            self.staging_.free(off, rec.nbytes)
            raise
        self._staged[b] = rec
        return True

    def _evict_staged(self, nbytes: int, now: float) -> None:
        """Drop unpinned staged copies, oldest first.

        A copy no reader has pinned yet is kept for ``pickup_s`` after its
        stage, so the reader polling for it finds it (design §4.2). A copy a
        checkpoint is reading (``holds``) stays too: a hold stops only the
        release, so eviction has to check it itself. A retained capture's hold
        does not count (``captured``): a written file is a complete copy that
        persist reads, so the capture must not keep the IO area full.
        """
        need = align_up(nbytes, self.staging_.align)
        old = sorted(
            (r.staged_at, b, r)
            for b, r in self._staged.items()
            if not r.staging
            and r.disk is not None  # never the only copy
            and r.holds == r.captured  # no save_shard or persist is copying it
            and r.pin_expiry(now) <= now
            and (r.picked_up or now - r.staged_at >= self.pickup_s)
        )
        for _, b, r in old:
            if self.staging_.largest_free >= need:
                return
            self._drop_staged(b, r, now, now)
            r.pins.clear()

    def _drop_staged(self, b: str, rec: BlobRec, at: float, now: float) -> None:
        """Free a blob's IO-area region at ``at`` (caller holds ``_mu``)."""
        assert self.staging_ is not None and rec.staged_off is not None
        _free_at(self.staging_, rec.staged_off, rec.nbytes, at, now)
        rec.staged_off = None
        if self._staged.get(b) is rec:
            del self._staged[b]

    def _stage(self, b: str, rec: BlobRec) -> None:
        """IO worker: read a disk blob's file into its IO-area region.

        While a stage runs, the fd is closed only here (``_dispose`` skips it).
        """
        fd = rec.disk
        assert fd is not None  # only disk blobs are staged
        view = self._io_view(rec)
        ok = True
        try:
            done = 0
            while done < rec.nbytes:
                n = os.preadv(fd, [view[done:]], done)
                if not n:
                    raise OSError(f"short read staging {b}")
                done += n
        except Exception as e:  # noqa: BLE001 - anything else would leave staging set
            ok = False
            log.error("unit %d: staging %s failed: %s", self.unit_id, b, e)
        now = time.monotonic()
        with self._mu:
            rec.staging = False
            gone = self.blobs.get(b) is not rec
            if gone or not ok:
                self._drop_staged(b, rec, now, now)
                if gone:
                    rec.disk = None
                else:
                    # The file may be fine: keep it and tell the next resolve once.
                    rec.stage_failed = True
                    self.ssd_stats["stage_failures"] += 1
            else:
                rec.staged_at = now
                rec.picked_up = False
                wait_ms = (now - rec.wait_since) * 1000.0
                rec.wait_since = 0.0
                st = self.ssd_stats
                st["staged_bytes"] += rec.nbytes
                st["stages"] += 1
                st["stage_wait_ms_max"] = max(st["stage_wait_ms_max"], wait_ms)
        if gone:
            _close(fd)
        with self._mu:
            self._io_jobs -= 1  # last: the job owned the file until here

    # ------------------------------------------------------------------ identity
    @_locked
    def info(self) -> dict[str, Any]:
        return {
            "unit_id": self.unit_id,
            "node_id": self.node_id,
            "nics": self._nics,
            "zmq": self._server.address,
            "agent_name": self.ep.name,
            "agent_md": self.ep.metadata(),
            "slab_base": self.slab_base,
            "slab_bytes": int(self.slab.nbytes),
            "put_bytes": int(self.staging_base),
            "state": "ACTIVE",
        }

    @_locked
    def ping(self) -> int:
        return self.unit_id

    # ------------------------------------------------------------------ allocation
    @_locked
    def alloc(
        self, blob_id: str, nbytes: int, n_entries: int, spill: bool = True
    ) -> int:
        nbytes = int(nbytes)  # an RPC value: a float would make float offsets
        now = time.monotonic()
        self._reclaim(now)
        if blob_id in self.blobs:
            raise ValueError(f"blob {blob_id} already allocated")
        try:
            off = self.alloc_.alloc(nbytes)
        except UnitFull:
            a = self.alloc_
            if (
                self.ssd_dir is None
                and a.quarantined_bytes
                and (a.free_bytes + a.quarantined_bytes >= align_up(nbytes, a.align))
            ):
                # Room comes back when the readers' pins end: Busy
                # makes the client wait for it, as _alloc_io does for the IO area.
                raise DataPlaneBusy(
                    f"unit {self.unit_id} has no room for {nbytes} B yet",
                    reason="pressure",
                ) from None
            # Best-effort RAM-first: the client asks this unit for RAM
            # (spill=False) before it asks it to spill.
            if self.ssd_dir is None or not spill:
                raise
            # Spill: the put goes to disk from birth, through the IO area. The
            # client cannot tell: it just WRITEs at the offset it is given.
            io_off = self._alloc_io(int(nbytes), now)
            self.blobs[blob_id] = BlobRec(
                off=0,
                nbytes=nbytes,
                refs=0,
                created_at=now,
                in_slab=False,
                staged_off=io_off,
            )
            return self.staging_base + io_off
        self.blobs[blob_id] = BlobRec(off=off, nbytes=nbytes, refs=0, created_at=now)
        return off

    @_locked
    def commit(self, blob_id: str) -> str:
        """Publish a blob whose WRITE is DONE: ``"done"`` once its rows are indexed.

        The blob's own embedded index names its ``gidx@field`` keys; they go
        into the row index, and a key that already pointed elsewhere drops its
        old blob's reference (an overwrite). Idempotent: a published blob
        answers ``"done"`` again, so a client whose reply was lost can ask again.
        A spilled blob is published at once too: its bytes are in the IO area,
        and the file write runs behind the ack. ``"lost"`` if the blob is gone
        (aborted), and the put then fails.
        """
        rec = self.blobs.get(blob_id)
        if rec is None:
            return "lost"
        if rec.published:
            return "done"
        if rec.entries is None:
            # Parsed before a spill can free the IO region holding the bytes.
            rec.entries = blob_format.read_index(self._blob_view(rec))
        if not rec.in_slab and rec.disk is None and not rec.staging:
            # A spill: its bytes are complete in the IO area, so publish now and
            # write the file behind the ack. Submit before publishing: a failed
            # submit raises and leaves nothing to undo.
            if self._io_jobs < self._max_io_jobs:
                self._submit_io(self._spill, blob_id, rec)
            else:
                rec.spill_due = True  # the ticker queues it when a slot frees
        self._publish(blob_id, rec)
        return "done"

    def _blob_view(self, rec: BlobRec) -> memoryview:
        """The blob's bytes in the put area or, for a spill in progress, the IO area."""
        if not rec.in_slab:
            return self._io_view(rec)
        return memoryview(self.slab)[rec.off : rec.off + rec.nbytes]

    def _io_view(self, rec: BlobRec) -> memoryview:
        """The blob's IO-area region (``staged_off`` is set while it holds one)."""
        assert rec.staged_off is not None
        at = self.staging_base + rec.staged_off
        return memoryview(self.slab)[at : at + rec.nbytes]

    def _publish(self, blob_id: str, rec: BlobRec) -> None:
        """Install a committed blob's entries in the row index (caller holds ``_mu``)."""
        for e in rec.entries or ():
            gidx, fld = split_key(e.key)
            row = self.rows.setdefault(gidx, {})
            old = row.get(fld)
            row[fld] = (blob_id, e.off, e.len, e.kind, e.dtype, e.shape)
            rec.refs += 1
            if old is not None:
                self._unref(old[0])
        rec.published = True
        rec.entries = None

    @_locked
    def abort(self, blob_id: str, in_flight: bool = True) -> None:
        """Drop a blob whose WRITE failed; nothing was published.

        If the WRITE may still be running (``in_flight``), the region is never
        freed: a late WRITE would land in whatever blob reused it. The leak is
        counted in ``retired_bytes``. A published blob is not aborted: its rows
        are live (the commit reply was lost), and only clears release them.
        """
        rec = self.blobs.get(blob_id)
        if rec is None or rec.published:
            return
        del self.blobs[blob_id]
        if rec.staging:
            self._drop(blob_id, rec)  # its IO job frees the region when it ends
        elif in_flight:
            self.retired_bytes += rec.nbytes
            log.warning(
                "unit %d: retired %d B of a WRITE that may still land (%d B retired in total)",
                self.unit_id,
                rec.nbytes,
                self.retired_bytes,
            )
        elif self.ssd_dir is not None:
            # A committed blob (commit reply lost) may be on disk or staged by
            # now, a spill not yet committed still holds its IO region: drop it
            # like a release.
            self._drop(blob_id, rec)
        else:
            self.alloc_.free(rec.off, rec.nbytes)

    @_locked
    def release_rows(self, gidxs: list[int]) -> int:
        """Drop every field of these rows; returns how many entries were dropped.

        Row-wide, like SimpleStorage's clear: TQ's KV clear only names the
        fields all cleared rows share. Unknown rows are ignored (idempotent).
        """
        n = 0
        for g in gidxs:
            for ent in (self.rows.pop(int(g), None) or {}).values():
                self._unref(ent[0])
                n += 1
        return n

    def _unref(self, blob_id: str) -> None:
        """One row-index entry stopped pointing at ``blob_id`` (caller holds ``_mu``)."""
        rec = self.blobs.get(blob_id)
        if rec is None:
            return
        if rec.holds and self._captures:  # an update or clear of a key in the cut
            self._cut_disturbed = True
        rec.refs -= 1
        if rec.refs > 0:
            return
        del self.blobs[blob_id]
        if self.checkpointing:
            self.clears_during_save += 1  # TQ says no clears during a save
        self._drop(blob_id, rec)

    def _drop(self, blob_id: str, rec: BlobRec) -> None:
        """Free a gone blob's copies, or after the running copy of it ends."""
        if rec.holds:
            # A checkpoint is still copying it: free it when that copy is done.
            self._released_held[blob_id] = rec
        else:
            self._dispose(blob_id, rec)

    def _dispose(self, blob_id: str, rec: BlobRec) -> None:
        """Free every copy of a released blob (caller holds ``_mu``).

        A copy is free once its pins end: every read pins what it reads.
        """
        now = time.monotonic()
        at = rec.pin_expiry(now)
        self._uncount_failed_spill(rec)  # a released blob holds no failed room
        if rec.in_slab:
            _free_at(self.alloc_, rec.off, rec.nbytes, at, now)
            rec.in_slab = False
        if rec.staged_off is not None and not rec.staging:
            self._drop_staged(blob_id, rec, at, now)
        elif self._staged.get(blob_id) is rec:
            # A running stage frees its own region when it sees the blob gone.
            del self._staged[blob_id]
        if rec.disk is not None and not rec.staging:
            self._worker.submit(_close, rec.disk)  # no blocking syscall under _mu
            rec.disk = None

    # ------------------------------------------------------------------ reads
    @_locked
    def resolve(self, blob_ids: list[str]) -> dict[str, Any]:
        """Return current slab offsets for blobs and pin them for ``read_pin_s``.

        Unknown blobs are listed under ``missing`` rather than raising, so the
        client can report exactly which keys are lost.
        """
        now = time.monotonic()
        pin_id = uuid.uuid4().hex[:12]
        expiry = now + self.read_pin_s
        offsets: dict[str, int] = {}
        missing: list[str] = []
        pinned: list[str] = []
        pending: list[str] = []
        failed: list[str] = []
        for b in blob_ids:
            rec = self.blobs.get(b)
            if rec is None:
                missing.append(b)
                continue
            rec.last_resolve_at = now
            if rec.in_slab:
                off = rec.off
            elif not rec.published:
                missing.append(b)  # a spill whose WRITE is not committed yet
                continue
            elif rec.staged_off is not None and (rec.disk is None or not rec.staging):
                # The IO copy: the put's own bytes (file written or still being
                # written) or a staged copy. A running *stage* is still filling it.
                off = self.staging_base + rec.staged_off
                rec.picked_up = True
            elif rec.staging:
                pending.append(b)  # a stage is running: ask again shortly
                continue
            elif rec.stage_failed:
                rec.stage_failed = False  # reported once; the next resolve retries
                failed.append(b)
                continue
            elif not self._start_stage(b, rec, now) and self._failed_spill_bytes > 0:
                failed.append(b)  # the IO area is full of failed spills: no room soon
                continue
            else:
                pending.append(b)
                continue
            rec.pins[pin_id] = expiry
            offsets[b] = off
            pinned.append(b)
        if pinned:
            self._pins[pin_id] = pinned
            self._pin_exp[pin_id] = expiry
        return {
            "pin_id": pin_id,
            "offsets": offsets,
            "missing": missing,
            "pending": pending,
            "failed": failed,
            "slab_base": self.slab_base,
        }

    @_locked
    def resolve_keys(self, keys: list[str]) -> dict[str, Any]:
        """Locate ``gidx@field`` keys in the row index and pin their blobs.

        Like :meth:`resolve`, but per key: ``entries`` maps a key to
        ``[slab_off, len, kind, dtype, shape]`` (``slab_off`` already includes
        the entry's offset in its blob); ``missing`` / ``pending`` / ``failed``
        list keys, with :meth:`resolve`'s meanings.
        """
        found: dict[str, RowEntry] = {}
        missing: list[str] = []
        by_blob: dict[str, list[str]] = {}
        for k in keys:
            gidx, fld = split_key(k)
            ent = self.rows.get(gidx, {}).get(fld)
            if ent is None:
                missing.append(k)
                continue
            found[k] = ent
            by_blob.setdefault(ent[0], []).append(k)
        r = self.resolve(list(by_blob))
        out: dict[str, Any] = {"pin_id": r["pin_id"], "missing": missing}
        for status in ("pending", "failed"):
            out[status] = [k for b in r[status] for k in by_blob[b]]
        missing.extend(k for b in r["missing"] for k in by_blob[b])
        out["entries"] = entries = {}
        for b, ks in by_blob.items():
            if b not in r["offsets"]:
                continue
            for k in ks:
                _, off, n, kind, dtype, shape = found[k]
                shape = None if shape is None else list(shape)
                entries[k] = [r["offsets"][b] + off, n, kind, dtype, shape]
        return out

    @_locked
    def unpin(self, pin_id: str) -> None:
        self._pin_exp.pop(pin_id, None)
        for b in self._pins.pop(pin_id, []):
            rec = self.blobs.get(b)
            if rec is not None:
                rec.pins.pop(pin_id, None)

    # ------------------------------------------------------------------ introspection
    @_locked
    def scan(self) -> list[dict[str, Any]]:
        out = []
        for b, rec in self.blobs.items():
            if not rec.in_slab:
                continue
            tail = memoryview(self.slab)[rec.off : rec.off + rec.nbytes]
            entries = (
                blob_format.read_index(tail)
                if blob_format.footer_is_valid(tail)
                else []
            )
            out.append(
                {
                    "blob_id": b,
                    "off": rec.off,
                    "nbytes": rec.nbytes,
                    "refs": rec.refs,
                    "entries": len(entries),
                }
            )
        return out

    @_locked
    def stats(self) -> dict[str, Any]:
        self._reclaim(time.monotonic())
        ssd = self._ssd_stats() if self.ssd_dir is not None else {}
        return {
            **ssd,
            "unit_id": self.unit_id,
            "blobs": len(self.blobs),
            "used_bytes": self.alloc_.used_bytes,
            "free_bytes": self.alloc_.free_bytes,
            "quarantined_bytes": self.alloc_.quarantined_bytes,
            "fragments": self.alloc_.fragments,
            "pins": len(self._pins),
            "rows": len(self.rows),
            "retired_bytes": self.retired_bytes,
        }

    @_locked
    def read_bytes(self, off: int, nbytes: int) -> bytes:
        """Test helper: copy bytes out of the slab through the actor."""
        return bytes(self.slab[off : off + nbytes])

    # ------------------------------------------------------------------ checkpoint (A2)
    def save_shard(self, path: str) -> dict[str, Any]:
        """Dump every live blob back to back into ``path``, their index into ``path + ".index"``.

        Returns ``{"nblobs": n, "nbytes": total, "clears_during_save": n}``. The
        msgpack index maps ``blob_id`` to ``[off_in_file, nbytes, refs,
        live_keys]``. ``live_keys`` are the ``gidx@field`` keys the row index
        points at the blob; its embedded index may still list overwritten or
        cleared keys, which a restore must not bring back. The index can be
        large, so it stays on this unit's disk and never travels through Ray.

        The snapshot is taken under the unit lock; the file I/O runs without it
        (blocking syscalls, design §2.5), so puts, reads and clears keep being
        served. Each snapshotted blob carries a hold: one released meanwhile is
        freed only after it is copied. Every exit, including an exception at
        any step, drops exactly the holds taken (one outer try).

        SSD on: a disk blob is copied from its file, through a dup of its fd
        taken just before the copy. A disk blob released meanwhile may already
        have its file closed; the save then raises (a clear during a checkpoint
        is outside TQ's contract). A spill not acknowledged yet is not
        published, so it is skipped.
        """
        held: list[tuple[str, BlobRec, int]] = []
        try:
            with self._mu:
                self.checkpointing = True
                self.clears_during_save = 0
                held, live = self._take_holds()
            nblobs, pos = self._write_shard(path, held, live)
        finally:
            with self._mu:
                self._drop_holds(held)
                self.checkpointing = False
                clears = self.clears_during_save
        if clears:
            log.warning(
                "unit %d: %d blob(s) released during save_shard; TransferQueue "
                "does not support clears during a checkpoint",
                self.unit_id,
                clears,
            )
        return {"nblobs": nblobs, "nbytes": pos, "clears_during_save": clears}

    # Two-phase save_shard. After the cut the caller may put NEW keys, but must not
    # update or clear a key of the cut until release (TQ does not support clears
    # during a checkpoint). The unit cannot refuse such a call, as the controller
    # has already changed, so it notes the call and persist_shard raises.
    def capture_shard(self, token: str) -> None:
        """Cut the live blobs now and hold them under ``token``."""
        with self._mu:
            if self._captures:
                raise RuntimeError("Only one nixl snapshot may be retained")
            if self.checkpointing:
                raise RuntimeError("A synchronous save_shard is running")
            self._captures[token] = self._take_holds(capture=True)
            self._cut_disturbed = False

    def persist_shard(self, token: str, path: str) -> dict[str, Any]:
        """Write the blobs held under ``token``; raises if a key of the cut changed."""
        with self._mu:
            held, live = self._captures[token]
        nblobs, pos = self._write_shard(path, held, live)
        with self._mu:
            if self._cut_disturbed:
                raise RuntimeError(
                    f"unit {self.unit_id}: a key of the checkpoint cut was updated "
                    "or cleared before release(); callers must not do that while a "
                    "capture is retained"
                )
        return {"nblobs": nblobs, "nbytes": pos}

    def release_shard(self, token: str) -> None:
        """Drop the holds of ``token``; idempotent."""
        with self._mu:
            capture = self._captures.pop(token, None)
            if capture is not None:
                self._drop_holds(capture[0], capture=True)
            if not self._captures:
                self._cut_disturbed = False

    def _take_holds(
        self, *, capture: bool = False
    ) -> tuple[list[tuple[str, BlobRec, int]], dict[str, list[str]]]:
        """Hold every published blob; return them and each blob's live keys (caller holds ``_mu``).

        ``capture`` marks the holds of a retained capture, which pin no IO copy.
        """
        live: dict[str, list[str]] = {}
        held: list[tuple[str, BlobRec, int]] = []
        for g, row in self.rows.items():
            for fld, ent in row.items():
                live.setdefault(ent[0], []).append(f"{g}@{fld}")
        for b, rec in self.blobs.items():
            if not rec.published:
                continue
            rec.holds += 1
            rec.captured += capture
            held.append((b, rec, rec.refs))
        return held, live

    def _drop_holds(
        self, held: list[tuple[str, BlobRec, int]], *, capture: bool = False
    ) -> None:
        """Drop the holds, then free blobs released while held (caller holds ``_mu``)."""
        for _, rec, _ in held:
            rec.holds -= 1
            rec.captured -= capture
        for b, rec in list(self._released_held.items()):
            if rec.holds == 0:
                del self._released_held[b]
                self._dispose(b, rec)

    def _write_shard(
        self,
        path: str,
        held: list[tuple[str, BlobRec, int]],
        live: dict[str, list[str]],
    ) -> tuple[int, int]:
        """Write the held blobs to ``path`` and their index to ``path + ".index"``.

        Returns the blob count and the byte size of ``path``.
        """
        index: dict[str, list[Any]] = {}
        tmp = path + ".tmp"
        pos = 0
        view = memoryview(self.slab)
        with open(tmp, "wb") as f:
            for b, rec, refs in held:
                if rec.in_slab:
                    f.write(view[rec.off : rec.off + rec.nbytes])
                else:
                    with self._mu:
                        # A spill whose file is not written yet: its IO copy
                        # is complete, and a hold keeps _evict_staged off its
                        # region even if the write ends mid-copy. A capture's
                        # hold does not, so this copy takes one of its own.
                        live_io_copy = rec.disk is None and self.blobs.get(b) is rec
                        io_off = rec.staged_off if live_io_copy else None
                        fd = None if rec.disk is None else os.dup(rec.disk)
                        if io_off is not None:
                            rec.holds += 1
                    if io_off is not None:
                        at = self.staging_base + io_off
                        try:
                            f.write(view[at : at + rec.nbytes])
                        finally:
                            with self._mu:
                                rec.holds -= 1
                    elif fd is None:
                        raise RuntimeError(
                            f"unit {self.unit_id}: blob {b} was released during "
                            "save_shard; TransferQueue does not support clears "
                            "during a checkpoint"
                        )
                    else:
                        try:
                            _copy_out(fd, f, rec.nbytes)
                        finally:
                            _close(fd)
                index[b] = [pos, rec.nbytes, refs, live.get(b, [])]
                pos += rec.nbytes
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
        with open(tmp, "wb") as f:
            f.write(msgspec.msgpack.encode(index))
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path + ".index")
        return len(index), pos

    def load_shard(
        self, path: str, blob_ids: list[str] | None = None, spill: bool = False
    ) -> dict[str, list[str]]:
        """Read the blobs ``blob_ids`` (all of them if None) of ``path`` into fresh regions.

        The offsets and live keys come from ``path + ".index"`` (see
        :meth:`save_shard`). Blobs that do not fit are returned under ``failed``
        so the caller can ask this unit again with ``spill``; already-present
        blobs count as loaded. With ``spill`` and the SSD tier on, a blob the
        put area cannot take goes to a file instead, as a spilled put would
        (the caller asks for that only after a RAM-only pass on every unit,
        ``_load_in_place``).

        Regions are allocated under the unit lock but filled without it; a
        blob is published only once its bytes are in place, and only with the
        keys the index lists as live.
        """
        loaded: list[str] = []
        failed: list[str] = []
        view = memoryview(self.slab)
        with open(path + ".index", "rb") as rf:
            index = msgspec.msgpack.decode(rf.read())
        blobs = index if blob_ids is None else {b: index[b] for b in blob_ids}
        live = {b: set(ent[3]) for b, ent in blobs.items()}
        with open(path, "rb", buffering=0) as f:
            for b, (off, nbytes, _refs, _keys) in blobs.items():
                nbytes = int(nbytes)
                with self._mu:
                    if b in self.blobs:
                        loaded.append(b)
                        continue
                    self.alloc_.reclaim(time.monotonic())
                    try:
                        dst = self.alloc_.alloc(nbytes)
                    except UnitFull:
                        dst = None
                if dst is None:
                    ok = spill and self._load_to_disk(f, b, int(off), nbytes)
                    if ok:
                        entries = blob_format.read_index_file(f, int(off), nbytes)
                        with self._mu:
                            self._restore_rows(b, entries, live.get(b, set()))
                    (loaded if ok else failed).append(b)
                    continue
                try:
                    f.seek(int(off))
                    target = view[dst : dst + nbytes]
                    done = 0
                    while done < nbytes:
                        n = f.readinto(target[done:])
                        if not n:
                            raise IOError(f"short read restoring blob {b} from {path}")
                        done += n
                except BaseException:
                    with self._mu:
                        self.alloc_.free(dst, nbytes)
                    raise
                entries = blob_format.read_index(target)
                with self._mu:
                    self.blobs[b] = BlobRec(
                        off=dst, nbytes=nbytes, refs=0, created_at=time.monotonic()
                    )
                    self._restore_rows(b, entries, live.get(b, set()))
                loaded.append(b)
        return {"loaded": loaded, "failed": failed}

    def _restore_rows(
        self, b: str, entries: list[blob_format.Entry], keep: set[str]
    ) -> None:
        """Publish a restored blob with only its live keys (caller holds ``_mu``)."""
        rec = self.blobs[b]
        rec.entries = [e for e in entries if e.key in keep]
        self._publish(b, rec)
        if rec.refs == 0:  # nothing of it is live: do not keep it
            del self.blobs[b]
            self._dispose(b, rec)

    def _load_to_disk(self, f, b: str, off: int, nbytes: int) -> bool:
        """Restore one blob from checkpoint file ``f`` into a fresh SSD file.

        False (the caller tries another unit) with the SSD tier off, if the blob
        could never be staged back for a read, or if the disk write fails.
        """
        io = self.staging_
        if io is None or align_up(nbytes, io.align) > io.capacity:
            return False
        fd = None
        try:
            fd = self._new_file()
            f.seek(off)
            done = 0
            while done < nbytes:
                chunk = f.read(min(nbytes - done, _COPY_CHUNK))
                if not chunk:  # a bad checkpoint, not a full disk: fail the restore
                    raise EOFError(f"short read restoring blob {b}")
                view, w = memoryview(chunk), 0
                while w < len(view):  # pwrite may write less than asked
                    n = os.pwrite(fd, view[w:], done + w)
                    if n <= 0:
                        raise OSError("write made no progress")
                    w += n
                done += len(chunk)
        except OSError as e:
            if fd is not None:
                _close(fd)
            log.warning("unit %d: restoring %s to disk failed: %s", self.unit_id, b, e)
            return False
        except BaseException:
            if fd is not None:
                _close(fd)
            raise
        with self._mu:
            self.blobs[b] = BlobRec(
                off=0,
                nbytes=nbytes,
                refs=0,
                created_at=time.monotonic(),
                in_slab=False,
                disk=fd,
            )
            self.ssd_stats["spilled_bytes"] += nbytes
            self.ssd_stats["spills"] += 1
        return True
