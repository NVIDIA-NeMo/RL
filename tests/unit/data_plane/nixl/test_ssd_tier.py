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
"""SSD tier on a storage unit: a put the put area cannot take is spilled to a
file from birth (its commit is done once its bytes are in the IO area; the file
is written behind the ack); data already in the put area never moves; reads of a
spilled blob use its IO copy, or are pending until the file is staged back, then
pinned. CPU-only, no Ray actor.
"""

import builtins
import os
import threading
import time

import msgspec
import pytest

from nemo_rl.data_plane import nixl_storage_unit
from nemo_rl.data_plane.adapters import tq_nixl
from nemo_rl.data_plane.nixl import blob_format, blobstore
from nemo_rl.data_plane.nixl.errors import DataPlaneBusy, UnitFull
from tests.unit.data_plane._nixl_helpers import StubCtl as _Ctl
from tests.unit.data_plane._nixl_helpers import (
    bare_unit,
    gidx_of,
    key_of,
    stub_store,
    write_blob,
)


def _store(ctl, ssd=True):
    return stub_store(ctl, ssd=ssd)


KB = 1 << 10
BLOB = 128 * KB


def _unit(tmp_path, *, slab=768 * KB, staging=256 * KB, pickup_s=10.0, read_pin_s=60.0):
    """768 KiB put area (six 128 KiB blobs) plus a 256 KiB IO area (two) beside it."""
    return bare_unit(
        slab,
        read_pin_s=read_pin_s,
        ssd_dir=str(tmp_path),
        staging_bytes=staging,
        pickup_s=pickup_s,
    )


def _wait(pred, timeout=5.0):
    end = time.monotonic() + timeout
    while not pred():
        assert time.monotonic() < end, "condition not reached"
        time.sleep(0.005)


def _write(u, b, off, fill, n=BLOB):
    """The client's WRITE: a valid one-key blob whose value bytes are ``fill``."""
    write_blob(u.slab, off, n, key_of(b), fill)


def _value(data):
    """The value bytes of a one-key blob (everything before its index)."""
    return data[: blob_format._footer(memoryview(data))[0]]


def _put(u, b, fill, n=BLOB):
    """A whole put; a spilled one is also waited for, so its file exists after."""
    off = u.alloc(b, n, 1)
    _write(u, b, off, fill, n)
    assert u.commit(b) == "done"
    if not u.blobs[b].in_slab:
        _wait(lambda: u.blobs[b].disk is not None)
    return off


def _disk_only(u, b):
    """Drop the IO copy a spill left behind, so the next read must stage the file."""
    rec = u.blobs[b]
    assert rec.disk is not None and rec.staged_off is not None
    with u._mu:
        u._drop_staged(b, rec, time.monotonic(), time.monotonic())
    assert u.blobs[b].staged_off is None


def _fill(u, n=6):
    for i in range(n):
        _put(u, f"b{i}", i + 1)


def _read(u, b):
    """Resolve until ready, return the pinned copy's bytes and the pin id."""
    end = time.monotonic() + 5
    while True:
        r = u.resolve([b])
        if b in r["offsets"]:
            off = r["offsets"][b]
            return _value(bytes(u.slab[off : off + u.blobs[b].nbytes])), r["pin_id"]
        assert b in r["pending"] and time.monotonic() < end, r
        u.unpin(r["pin_id"])
        time.sleep(0.005)


def _gate_pwrite(monkeypatch):
    """Make the first disk write block until ``go`` is set."""
    go, entered = threading.Event(), threading.Event()
    real = os.pwrite

    def gated(fd, data, off):
        entered.set()
        go.wait(5)
        return real(fd, data, off)

    monkeypatch.setattr(nixl_storage_unit.os, "pwrite", gated)
    return go, entered


def _io_idle(u):
    """Return once the IO worker has finished every job queued so far.

    A failed spill publishes its failure under the lock and closes its fd after,
    so a test that saw the failure may still see the fd. The worker runs one job
    at a time, so a no-op queued now runs after that close.
    """
    u._worker.submit(lambda: None).result(timeout=5)


def _open_fds(u):
    """Count this process's fds that point into the unit's SSD dir.

    Only the unit's fds, so other threads' opens and closes do not move the
    count. The files are unlinked at once, so each reads as ``<path> (deleted)``.
    """
    ssd_dir = os.path.realpath(u.ssd_dir) + os.sep

    def target(fd):
        try:
            return os.readlink(f"/proc/self/fd/{fd}")
        except OSError:  # closed after listdir
            return ""

    return sum(target(fd).startswith(ssd_dir) for fd in os.listdir("/proc/self/fd"))


# ------------------------------------------------------------------ spill
def test_a_put_the_put_area_cannot_take_spills_and_reads_back(tmp_path):
    u = _unit(tmp_path)
    _fill(u)  # six blobs fill the put area
    off = _put(u, "s", 7)
    assert off >= u.staging_base  # the client wrote into the IO area
    rec = u.blobs["s"]
    assert not rec.in_slab and rec.disk is not None
    assert set(_value(os.pread(rec.disk, BLOB, 0))) == {7}
    assert not os.listdir(u.ssd_dir)  # unlinked at once: nothing left on disk
    assert u.stats()["spills"] == 1
    # The put's IO copy stays as a staged copy of the newest data: a read finds
    # it at once, no stage needed, and it is evictable (picked_up) when unpinned.
    assert rec.staged_off is not None and rec.picked_up and "s" in u._staged
    r = u.resolve(["s"])
    assert r["offsets"]["s"] == u.staging_base + rec.staged_off and not r["pending"]
    u.unpin(r["pin_id"])
    assert u.stats()["stages"] == 0
    _disk_only(u, "s")  # without the copy, a read stages the file
    assert u.resolve(["s"])["pending"] == ["s"]
    data, pin = _read(u, "s")
    assert set(data) == {7}
    u.unpin(pin)
    assert u.stats()["stages"] == 1


def test_data_in_the_put_area_never_moves_so_the_newest_goes_to_disk(tmp_path):
    u = _unit(tmp_path)
    _fill(u)
    for i in range(4):  # the IO area is free again after each write
        _put(u, f"s{i}", 10 + i)
    assert all(u.blobs[f"b{i}"].in_slab for i in range(6))  # FIFO: oldest stay in RAM
    assert all(u.blobs[f"s{i}"].disk is not None for i in range(4))
    assert u.stats()["spills"] == 4
    assert set(_read(u, "b0")[0]) == {1}


def test_a_spilled_commit_is_done_at_once_and_readable_while_the_file_is_written(
    tmp_path, monkeypatch
):
    u = _unit(tmp_path)
    _fill(u)
    go, entered = _gate_pwrite(monkeypatch)
    off = u.alloc("s", BLOB, 1)
    _write(u, "s", off, 5)
    assert u.resolve(["s"])["missing"] == ["s"]  # not committed yet: invisible
    assert u.commit("s") == "done"  # the bytes are in the IO area: published
    assert entered.wait(5)
    assert u.commit("s") == "done" and u._io_jobs == 1  # asked again: no 2nd job
    rec = u.blobs["s"]
    assert rec.published and rec.disk is None and rec.staging
    r = u.resolve(["s"])  # readable from the IO copy while the file is written
    assert r["offsets"]["s"] == off and not r["pending"]
    assert set(_value(bytes(u.slab[off : off + BLOB]))) == {5}
    go.set()
    _wait(lambda: rec.disk is not None)
    assert u.stats()["spills"] == 1 and rec.staged_off is not None  # copy kept
    u.unpin(r["pin_id"])


@pytest.mark.parametrize(
    "fail",
    [
        pytest.param(
            lambda *a: (_ for _ in ()).throw(OSError(28, "ENOSPC")), id="enospc"
        ),
        pytest.param(lambda *a: (_ for _ in ()).throw(ValueError("bug")), id="bug"),
        pytest.param(lambda *a: 0, id="zero-progress"),
    ],
)
def test_a_failed_write_keeps_the_only_copy_and_the_ticker_retries(
    tmp_path, monkeypatch, fail
):
    u = _unit(tmp_path)
    _fill(u)
    fds = _open_fds(u)
    real = os.pwrite
    monkeypatch.setattr(nixl_storage_unit.os, "pwrite", fail)
    off = u.alloc("s", BLOB, 1)
    _write(u, "s", off, 5)
    assert u.commit("s") == "done"  # published: the put succeeded
    _wait(lambda: u.stats()["spill_failures"] == 1)
    _wait(lambda: u._io_jobs == 0)
    rec = u.blobs["s"]
    assert rec.disk is None and rec.spill_due and rec.staged_off is not None
    assert "s" not in u._staged  # the only copy: never evictable
    assert u.resolve(["s"])["offsets"]["s"] == off  # still readable
    _io_idle(u)
    assert _open_fds(u) == fds  # the partial file's fd is closed
    # The disk comes back: the ticker queues the write again once SPILL_RETRY_S
    # has passed since the failure (a future "now" stands in for the wait).
    monkeypatch.setattr(nixl_storage_unit.os, "pwrite", real)
    with u._mu:
        queued = u._submit_due_spills(time.monotonic())  # too soon: not yet
    assert queued == 0 and not rec.staging
    with u._mu:
        queued = u._submit_due_spills(
            time.monotonic() + nixl_storage_unit.SPILL_RETRY_S
        )
    assert queued == 1
    _wait(lambda: rec.disk is not None)
    assert not rec.spill_due and u.stats()["spill_retries"] == 1
    assert u.stats()["spills"] == 1 and "s" in u._staged  # now an ordinary copy


def test_a_put_that_fits_nowhere_is_unitfull_and_a_full_io_area_is_busy(tmp_path):
    u = _unit(tmp_path)
    _fill(u)
    with pytest.raises(UnitFull):  # bigger than the IO area, put area full
        u.alloc("big", u.staging_.capacity + BLOB, 1)
    u.alloc("s", u.staging_.capacity, 1)  # a put in progress holds the IO area
    with pytest.raises(DataPlaneBusy):
        u.alloc("t", BLOB, 1)
    assert u.stats()["busy_replies"] == 1


def test_a_disk_that_stays_broken_fails_puts_and_cold_reads_at_once(
    tmp_path, monkeypatch
):
    """Acked spills whose write keeps failing fill the IO area and are never
    evicted (they are the only copy), so the unit must not answer Busy/pending."""
    u = _unit(tmp_path)
    _fill(u)
    _put(u, "s0", 7)  # an older spill with a healthy file
    _disk_only(u, "s0")
    real = os.pwrite
    monkeypatch.setattr(
        nixl_storage_unit.os,
        "pwrite",
        lambda *a: (_ for _ in ()).throw(OSError(5, "Input/output error")),
    )
    for b in ("s1", "s2"):  # two acked spills fill the 256 KiB IO area
        _write(u, b, u.alloc(b, BLOB, 1), 5)
        assert u.commit(b) == "done"
    _wait(lambda: u.stats()["spill_failures"] == 2 and u._io_jobs == 0)
    assert u.staging_.used_bytes == u.staging_.capacity
    with pytest.raises(UnitFull, match="disk write failed .*Input/output error"):
        u.alloc("s3", BLOB, 1)  # not Busy: nothing will free the IO area
    assert u.stats()["busy_replies"] == 0
    r = u.resolve(["s0"])
    assert r["failed"] == ["s0"] and not r["pending"]  # not pending forever
    # The disk comes back: the retried writes succeed and clear the fault.
    monkeypatch.setattr(nixl_storage_unit.os, "pwrite", real)
    with u._mu:
        u._submit_due_spills(time.monotonic() + nixl_storage_unit.SPILL_RETRY_S)
    _wait(lambda: u.blobs["s1"].disk is not None and u.blobs["s2"].disk is not None)
    assert u._spill_error == ""
    assert u.resolve(["s0"])["pending"] == ["s0"]  # a staged copy is evicted for it
    assert set(_read(u, "s0")[0]) == {7}


def test_a_released_failed_spill_does_not_make_a_healthy_unit_fail_reads(
    tmp_path, monkeypatch
):
    """One write fails, its blob is released before the retry, the disk is fine:
    a full IO area is ordinary pressure again, so a cold read waits (pending)."""
    u = _unit(tmp_path)
    _fill(u)
    _put(u, "s0", 7)  # an older spill with a healthy file
    _disk_only(u, "s0")
    real = os.pwrite
    monkeypatch.setattr(
        nixl_storage_unit.os,
        "pwrite",
        lambda *a: (_ for _ in ()).throw(OSError(5, "Input/output error")),
    )
    _write(u, "s1", u.alloc("s1", BLOB, 1), 5)
    assert u.commit("s1") == "done"
    _wait(lambda: u.stats()["spill_failures"] == 1 and u._io_jobs == 0)
    assert u._failed_spill_bytes == u.blobs["s1"].nbytes
    monkeypatch.setattr(nixl_storage_unit.os, "pwrite", real)
    assert u.release_rows([gidx_of("s1")]) == 1  # released before its retry
    assert u._failed_spill_bytes == 0 and u._spill_error == ""
    u.alloc("t", u.staging_.capacity, 1)  # a put in progress fills the IO area
    r = u.resolve(["s0"])
    assert r["pending"] == ["s0"] and not r["failed"]
    with pytest.raises(DataPlaneBusy):  # and a put is Busy, not UnitFull
        u.alloc("v", BLOB, 1)


def test_a_failed_spill_cleared_while_captured_stops_counting_as_failed(
    tmp_path, monkeypatch
):
    """As above, but a capture still holds the blob when it is cleared: it is parked
    until release() and never retried, so it must not keep the unit failing."""
    u = _unit(tmp_path)
    _fill(u)
    _put(u, "s0", 7)  # an older spill with a healthy file
    _disk_only(u, "s0")
    real = os.pwrite
    monkeypatch.setattr(
        nixl_storage_unit.os,
        "pwrite",
        lambda *a: (_ for _ in ()).throw(OSError(5, "Input/output error")),
    )
    _write(u, "s1", u.alloc("s1", BLOB, 1), 5)
    assert u.commit("s1") == "done"
    _wait(lambda: u.stats()["spill_failures"] == 1 and u._io_jobs == 0)
    assert u._failed_spill_bytes == u.blobs["s1"].nbytes
    monkeypatch.setattr(nixl_storage_unit.os, "pwrite", real)
    u.capture_shard("t")
    assert u.release_rows([gidx_of("s1")]) == 1
    assert "s1" in u._released_held  # parked: the capture holds it
    assert u._failed_spill_bytes == 0 and u._spill_error == ""
    # s1's IO copy stays held; a put in progress fills the rest of the IO area.
    u.alloc("t2", u.staging_.capacity - BLOB, 1)
    r = u.resolve(["s0"])
    assert r["pending"] == ["s0"] and not r["failed"]
    with pytest.raises(DataPlaneBusy):  # and a put is Busy, not UnitFull
        u.alloc("v", BLOB, 1)
    u.release_shard("t")
    assert not u._released_held and u._failed_spill_bytes == 0


def test_alloc_without_spill_is_unitfull_and_leaves_the_io_area_alone(tmp_path):
    u = _unit(tmp_path)
    _fill(u)
    with pytest.raises(UnitFull):
        u.alloc("x", BLOB, 1, spill=False)
    assert u.staging_.used_bytes == 0 and "x" not in u.blobs
    u.alloc("y", BLOB, 1)  # the default still spills
    assert u.stats()["spills"] == 0 and u.blobs["y"].staged_off is not None


class _SpillCtl(_Ctl):
    """Records each alloc as ``(address, spill)``; ``full`` units refuse no-spill ones."""

    def __init__(self, full):
        super().__init__({"commit": lambda a: "done"})
        self.full, self.allocs = full, []

    def call(self, address, op, *, timeout_s=None, **args):
        if op != "alloc":
            return super().call(address, op, timeout_s=timeout_s, **args)
        self.allocs.append((address, args["spill"]))
        if address in self.full and not args["spill"]:
            raise UnitFull("ram full")
        return 64


@pytest.mark.parametrize(
    ("full", "allocs"),
    [
        (set(), [("tcp://u1", False)]),  # RAM has room: no spill
        ({"tcp://u1"}, [("tcp://u1", False), ("tcp://u1", True)]),  # then it spills
    ],
    ids=["ram", "spill_after_ram_refused"],
)
def test_a_put_tries_its_units_ram_before_it_spills(full, allocs):
    ctl = _SpillCtl(full)
    assert _store(ctl).put_segments([(1000, 0, 8)], 8, 1, 1, blob_id="b") == "b"
    assert ctl.allocs == allocs


def test_a_spill_with_no_free_io_job_is_due_and_the_ticker_queues_it(
    tmp_path, monkeypatch
):
    u = _unit(tmp_path)
    u._max_io_jobs = 1
    _fill(u)
    go, entered = _gate_pwrite(monkeypatch)
    for b in ("s0", "s1"):
        _write(u, b, u.alloc(b, 64 * KB, 1), 3, 64 * KB)
    assert u.commit("s0") == "done" and entered.wait(5)
    assert u.commit("s1") == "done"  # published, but no job slot: due
    assert u.blobs["s1"].spill_due and not u.blobs["s1"].staging
    with u._mu:
        u._submit_due_spills(time.monotonic())  # the slot is still taken
    assert not u.blobs["s1"].staging
    go.set()
    _wait(lambda: u.blobs["s0"].disk is not None)
    _wait(lambda: u.blobs["s1"].disk is not None)  # the unit's own ticker queues it
    assert not u.blobs["s1"].spill_due and u.stats()["spills"] == 2


# ------------------------------------------------------------------ abort / release
def test_abort_before_commit_restores_the_io_area(tmp_path):
    u = _unit(tmp_path)
    _fill(u)
    cap = u.staging_.capacity
    u.alloc("s", cap, 1)
    u.abort("s", in_flight=False)  # no WRITE was posted
    u.alloc("t", cap, 1)  # the whole area is back


def test_abort_with_a_write_in_flight_retires_the_io_region(tmp_path):
    u = _unit(tmp_path)
    _fill(u)
    cap = u.staging_.capacity
    u.alloc("s", cap, 1)
    u.abort("s", in_flight=True)  # a late WRITE may still land: never reused
    assert u.retired_bytes == cap and u.staging_.used_bytes == cap


def test_release_during_the_write_leaves_the_cleanup_to_the_job(tmp_path, monkeypatch):
    u = _unit(tmp_path)
    _fill(u)
    fds = _open_fds(u)
    go, entered = _gate_pwrite(monkeypatch)
    _write(u, "s", u.alloc("s", BLOB, 1), 5)
    assert u.commit("s") == "done"
    assert entered.wait(5)
    used = u.staging_.used_bytes
    assert u.release_rows([gidx_of("s")]) == 1  # cleared while its file is written
    assert u.staging_.used_bytes == used  # the job still reads the region
    go.set()
    _wait(lambda: u._io_jobs == 0)
    assert u.staging_.used_bytes == 0 and "s" not in u.blobs
    _io_idle(u)
    assert u.stats()["spills"] == 0 and _open_fds(u) == fds


def test_released_disk_blob_closes_its_file(tmp_path):
    u = _unit(tmp_path)
    _fill(u)
    _put(u, "s", 7)
    rec = u.blobs["s"]
    assert u.release_rows([gidx_of("s")]) == 1
    assert rec.disk is None and "s" not in u.blobs and gidx_of("s") not in u.rows


def test_abort_after_a_lost_commit_reply_keeps_the_published_blob(tmp_path):
    u = _unit(tmp_path)
    _fill(u)
    _put(u, "s", 7)  # committed and on disk, but the client never saw "done"
    rec = u.blobs["s"]
    u.abort("s", in_flight=False)  # its rows are live: only a clear drops them
    assert u.blobs["s"] is rec and rec.disk is not None
    assert u.commit("s") == "done"  # asking again is safe
    assert u.release_rows([gidx_of("s")]) == 1 and rec.disk is None


# ------------------------------------------------------------------ submit failure
def test_a_failed_commit_submit_leaves_the_blob_reserved(tmp_path):
    u = _unit(tmp_path)
    _fill(u)
    _write(u, "s", u.alloc("s", BLOB, 1), 5)
    u._worker.shutdown(wait=True)
    with pytest.raises(RuntimeError):
        u.commit("s")
    assert not u.blobs["s"].staging and u._io_jobs == 0  # nothing to undo
    u.abort("s", in_flight=False)
    assert u.staging_.used_bytes == 0


def test_a_failed_stage_submit_rolls_the_staging_back(tmp_path):
    u = _unit(tmp_path)
    _fill(u)
    _put(u, "s", 7)
    _disk_only(u, "s")
    u._worker.shutdown(wait=True)
    with pytest.raises(RuntimeError):
        u.resolve(["s"])
    rec = u.blobs["s"]
    assert u.staging_.used_bytes == 0 and rec.staged_off is None
    assert not rec.staging and "s" not in u._staged and u._io_jobs == 0


# ------------------------------------------------------------------ reads
def test_the_io_area_keeps_the_newest_copies_and_evicts_unpinned_ones(tmp_path):
    u = _unit(tmp_path)
    _fill(u)
    for i in range(3):  # the IO area holds two blobs: s0's copy goes for s2's put
        _put(u, f"s{i}", 10 + i)
    assert u.blobs["s0"].staged_off is None
    assert all(u.blobs[b].staged_off is not None for b in ("s1", "s2"))
    _, p1 = _read(u, "s1")  # served from its copy, now pinned
    _disk_only(u, "s2")  # free one slot
    r = u.resolve(["s0"])  # needs a stage into that slot
    assert r["pending"] == ["s0"]
    u.unpin(r["pin_id"])
    data, _ = _read(u, "s0")
    assert set(data) == {10}
    assert u.blobs["s1"].staged_off is not None  # pinned: never evicted
    u.unpin(p1)


def test_staged_copies_are_evicted_only_after_pickup(tmp_path):
    u = _unit(tmp_path)
    _fill(u)
    for i in range(3):
        _put(u, f"s{i}", 10 + i)
    for b in ("s0", "s1", "s2"):
        if u.blobs[b].staged_off is not None:
            _disk_only(u, b)  # start from an empty IO area, all three on disk
    _, p0 = _read(u, "s0")
    _read(u, "s1")  # the IO area (two blobs) is now full; s1 stays pinned
    r = u.resolve(["s2"])
    assert r["pending"] == ["s2"]
    u.unpin(r["pin_id"])
    assert u.blobs["s2"].staged_off is None  # nothing evictable yet
    u.unpin(p0)  # s0 was picked up and is unpinned: evictable
    data, _ = _read(u, "s2")
    assert set(data) == {12}
    assert u.blobs["s0"].staged_off is None and u.blobs["s1"].staged_off is not None


def test_a_failed_stage_read_keeps_the_file_and_the_retry_succeeds(
    tmp_path, monkeypatch
):
    u = _unit(tmp_path)
    _fill(u)
    _put(u, "s", 7)
    _disk_only(u, "s")
    real, calls = os.preadv, []

    def flaky(fd, bufs, off):
        calls.append(1)
        if len(calls) == 1:
            raise OSError(5, "Input/output error")
        return real(fd, bufs, off)

    monkeypatch.setattr(nixl_storage_unit.os, "preadv", flaky)
    assert u.resolve(["s"])["pending"] == ["s"]
    _wait(lambda: u.blobs["s"].stage_failed)
    r = u.resolve(["s"])
    assert r["failed"] == ["s"] and not r["pending"] and not r["offsets"]
    assert u.blobs["s"].disk is not None  # the only copy is kept
    data, _ = _read(u, "s")  # reported once; the next resolve retries
    assert set(data) == {7}
    assert u.stats()["stage_failures"] == 1


def _spilled(u):
    """Six blobs in the put area, two on disk: fills 1..8."""
    _fill(u)
    _put(u, "b6", 7)
    _put(u, "b7", 8)
    assert u.stats()["disk_only_blobs"] == 2


def _fill_of(b):
    return int(b[1:]) + 1


def _index(tmp_path) -> dict:
    """The index file save_shard wrote: blob_id -> [off, nbytes, live keys]."""
    return msgspec.msgpack.decode((tmp_path / "s.index").read_bytes())


def test_checkpoint_saves_put_area_and_disk_blobs(tmp_path):
    u = _unit(tmp_path / "u")
    _spilled(u)
    fds = _open_fds(u)
    res = u.save_shard(str(tmp_path / "s"))
    assert _open_fds(u) == fds  # each dup'd fd is closed after its copy
    index = _index(tmp_path)
    assert sorted(index) == [f"b{i}" for i in range(8)] and res["nblobs"] == 8
    raw = (tmp_path / "s").read_bytes()
    assert res["nbytes"] == len(raw) == 8 * BLOB
    for b, (off, n, keys) in index.items():
        assert set(_value(raw[off : off + n])) == {_fill_of(b)}
        assert keys == [key_of(b)]
    assert all(r.holds == 0 for r in u.blobs.values())


def test_checkpoint_copies_a_disk_blob_released_during_it_from_its_io_copy(
    tmp_path, monkeypatch
):
    u = _unit(tmp_path / "u")
    _spilled(u)
    dup = os.dup

    def release_b7_first(fd):
        rec = u.blobs.pop("b7", None)  # a clear, then its stage closes the file
        if rec is not None:
            os.close(rec.disk)
            rec.disk = None
        return dup(fd)

    monkeypatch.setattr(nixl_storage_unit.os, "dup", release_b7_first)
    u.save_shard(str(tmp_path / "s"))
    off, n, _keys = _index(tmp_path)["b7"]
    assert set(_value((tmp_path / "s").read_bytes()[off : off + n])) == {8}
    assert all(r.holds == 0 for r in u.blobs.values())
    assert not u.checkpointing


def test_checkpoint_skips_a_spill_not_committed_yet(tmp_path):
    u = _unit(tmp_path / "u")
    _fill(u)
    _write(u, "s", u.alloc("s", BLOB, 1), 9)  # WRITE done, commit not asked
    res = u.save_shard(str(tmp_path / "s"))
    index = _index(tmp_path)
    assert "s" not in index and len(index) == res["nblobs"] == 6


def test_checkpoint_copies_a_published_spill_from_its_io_copy(tmp_path, monkeypatch):
    u = _unit(tmp_path / "u")
    _fill(u)
    go, entered = _gate_pwrite(monkeypatch)
    _write(u, "s", u.alloc("s", BLOB, 1), 9)
    assert u.commit("s") == "done"
    assert entered.wait(5)  # the file is being written: the IO copy is the source
    res = u.save_shard(str(tmp_path / "s"))
    go.set()
    index = _index(tmp_path)
    assert len(index) == res["nblobs"] == 7
    off, n, _keys = index["s"]
    assert set(_value((tmp_path / "s").read_bytes()[off : off + n])) == {9}


def test_a_held_io_copy_is_not_evicted_while_the_checkpoint_copies_it(tmp_path):
    """save_shard holds a spill's IO copy while it copies it. The spill's file
    write can end during that copy, which turns the region into a staged copy
    that eviction may reuse; the hold must keep it in place."""
    u = _unit(tmp_path / "u")
    _fill(u)
    _put(u, "s", 9)  # spilled; its file is written, the IO copy stays staged
    rec = u.blobs["s"]
    assert rec.disk is not None and rec.staged_off is not None and rec.picked_up
    rec.holds += 1  # what save_shard does around its copy
    _put(u, "t", 10)  # takes the IO area's second region
    assert set(_value(bytes(u.slab[u.staging_base + rec.staged_off :][:BLOB]))) == {9}
    _put(u, "v", 11)  # needs room: must evict t, never the held s
    assert rec.staged_off is not None and u.blobs["t"].staged_off is None
    assert set(_value(bytes(u.slab[u.staging_base + rec.staged_off :][:BLOB]))) == {9}
    rec.holds -= 1
    with u._mu:
        u._evict_staged(BLOB, time.monotonic())
    assert rec.staged_off is None  # evictable again once the copy is done


def test_a_retained_capture_does_not_pin_a_written_spills_io_copy(tmp_path):
    """A capture holds every published blob until release, which can be long. Its
    hold must not keep a written spill's IO copy: new puts need that room, and
    persist reads the file instead."""
    u = _unit(tmp_path / "u")
    _fill(u)
    _put(u, "s", 9)  # spilled; its file is written, the IO copy stays staged
    rec = u.blobs["s"]
    assert rec.disk is not None and rec.staged_off is not None and rec.picked_up
    u.capture_shard("t")
    assert (rec.holds, rec.captured) == (1, 1)
    _put(u, "t1", 10)  # takes the IO area's second region
    _put(u, "v", 11)  # needs room: the oldest copy, s, goes although it is held
    assert rec.staged_off is None
    u.persist_shard("t", str(tmp_path / "s"))  # reads s from its file
    off, n, _keys = _index(tmp_path)["s"]
    assert set(_value((tmp_path / "s").read_bytes()[off : off + n])) == {9}
    assert "t1" not in _index(tmp_path) and "v" not in _index(tmp_path)  # after the cut
    assert rec.holds == rec.captured == 1  # persist took no hold of its own
    u.release_shard("t")
    assert rec.holds == rec.captured == 0


def test_restore_spills_only_when_asked_and_reads_back(tmp_path):
    src = _unit(tmp_path / "a")
    _spilled(src)
    src.save_shard(str(tmp_path / "s"))
    dst = _unit(tmp_path / "b")
    first = dst.load_shard(str(tmp_path / "s"))
    assert len(first["loaded"]) == 6 and len(first["failed"]) == 2  # RAM only
    left = first["failed"]
    second = dst.load_shard(str(tmp_path / "s"), left, spill=True)
    assert sorted(second["loaded"]) == sorted(left) and not second["failed"]
    assert dst.stats()["disk_only_blobs"] == 2
    for b in _index(tmp_path):
        data, pin = _read(dst, b)
        assert set(data) == {_fill_of(b)}, b
        dst.unpin(pin)


def test_restore_with_a_full_disk_leaves_the_blob_to_another_unit(
    tmp_path, monkeypatch
):
    src = _unit(tmp_path / "a")
    _spilled(src)
    src.save_shard(str(tmp_path / "s"))
    dst = _unit(tmp_path / "b")
    for i in range(6):  # put area full, with ids the shard does not use
        _put(dst, f"x{i}", i + 1)

    def no_space(*a):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(nixl_storage_unit.os, "pwrite", no_space)
    out = dst.load_shard(str(tmp_path / "s"), spill=True)
    assert not out["loaded"] and len(out["failed"]) == 8
    assert not any(b.startswith("b") for b in dst.blobs)


# ------------------------------------------------------------------ client
@pytest.mark.parametrize("ssd", [True, False])
def test_every_put_commits(ssd):
    # The commit publishes the blob's rows on the unit, SSD tier or not.
    ctl = _Ctl({"alloc": lambda a: 64, "commit": lambda a: "done"})
    _store(ctl, ssd=ssd).put_segments([(1000, 0, 8)], 8, 1, 0, blob_id="b")
    assert ctl.calls == ["alloc", "commit"]


def test_failed_commit_fails_the_put_and_frees_the_region():
    ctl = _Ctl({"alloc": lambda a: 64, "commit": lambda a: "lost"})
    with pytest.raises(blobstore.TransferFailed):
        _store(ctl).put_segments([(1000, 0, 8)], 8, 1, 0, blob_id="b")
    assert ("abort", {"blob_id": "b", "in_flight": False}) in ctl.notified


def test_deadline_during_commit_aborts_the_blob():
    from nemo_rl.data_plane.nixl.errors import DataPlaneTimeout

    ctl = _Ctl({"alloc": lambda a: 64, "commit": lambda a: DataPlaneTimeout("late")})
    with pytest.raises(DataPlaneTimeout):
        _store(ctl).put_segments([(1000, 0, 8)], 8, 1, 0, blob_id="b")
    assert ("abort", {"blob_id": "b", "in_flight": False}) in ctl.notified


# ------------------------------------------------------------------ config
def test_ssd_config_validation():
    assert tq_nixl.ssd_config({"ssd": {"enabled": False}}) is None
    # On by default; a null path is resolved by each unit on its own node.
    assert tq_nixl.ssd_config({})["ssd_dir"] is None
    assert tq_nixl.ssd_config({})["ssd_enabled"] is True
    ssd = {"enabled": True, "path": "/x"}
    on = {"unit_slab_bytes": 1 << 30, "ssd": ssd}
    assert tq_nixl.ssd_config(on) == {
        "ssd_enabled": True,
        "ssd_dir": "/x",
        "staging_bytes": 1 << 28,
        "pickup_s": 10.0,
        "io_threads": 4,
    }
    assert (
        tq_nixl.ssd_config({**on, "ssd": {**ssd, "io_threads": 8}})["io_threads"] == 8
    )
    with pytest.raises(ValueError, match="pickup_s"):
        tq_nixl.ssd_config({**on, "ssd": {**ssd, "pickup_s": 1.0}})
    # The IO area is pinned beside the slab, so it may be as large as the slab.
    assert (
        tq_nixl.ssd_config({**on, "ssd": {**ssd, "staging_bytes": 1 << 30}})[
            "staging_bytes"
        ]
        == 1 << 30
    )
    with pytest.raises(ValueError, match="staging_bytes"):
        tq_nixl.ssd_config({**on, "ssd": {**ssd, "staging_bytes": -1}})


@pytest.mark.parametrize(
    "ssd, match",
    [
        ({"enabled": True, "path": "ssd"}, "absolute"),
        ({"enabled": True, "path": "/x", "dri": "/y"}, "dri"),  # a typo
    ],
)
def test_ssd_config_rejects_what_it_would_silently_ignore(ssd, match):
    with pytest.raises(ValueError, match=match):
        tq_nixl.ssd_config({"ssd": ssd})


def test_io_threads_size_the_unit_worker_pool(tmp_path):
    """The pool has `io_threads` workers; 0 is refused. The default is the config's (4)."""
    u = bare_unit(1 << 20, ssd_dir=str(tmp_path), staging_bytes=256 * KB, io_threads=2)
    assert u._worker._max_workers == 2
    with pytest.raises(ValueError, match="max_workers"):  # the executor's own check
        bare_unit(1 << 20, ssd_dir=str(tmp_path), staging_bytes=256 * KB, io_threads=0)


def test_capture_holds_disk_blobs_while_new_keys_spill_and_restore_reads_back(
    tmp_path,
):
    # CI has no RDMA, so this is the CI-run form of the Ray SSD capture test.
    src = _unit(tmp_path / "a")
    _spilled(src)  # b0..b5 in the put area, b6 and b7 on disk
    src.capture_shard("t")
    _put(src, "n0", 0x40)  # new keys while the cut is held: they spill
    _put(src, "n1", 0x41)
    data, pin = _read(src, "b6")  # a held disk blob is still readable
    assert set(data) == {7}
    src.unpin(pin)
    out = src.persist_shard("t", str(tmp_path / "s"))
    src.release_shard("t")
    assert sorted(_index(tmp_path)) == [f"b{i}" for i in range(8)]
    assert out["nblobs"] == 8
    assert all(r.holds == 0 for r in src.blobs.values())
    dst = _unit(tmp_path / "b")
    first = dst.load_shard(str(tmp_path / "s"))
    assert not dst.load_shard(str(tmp_path / "s"), first["failed"], spill=True)[
        "failed"
    ]
    for b in _index(tmp_path):
        got, pin = _read(dst, b)
        assert set(got) == {_fill_of(b)}, b
        dst.unpin(pin)


def test_a_held_disk_blob_cleared_during_a_stage_read_keeps_its_file(
    tmp_path, monkeypatch
):
    u = _unit(tmp_path / "u")
    _fill(u)
    _put(u, "s", 9)
    _disk_only(u, "s")
    rec = u.blobs["s"]
    u.capture_shard("t")
    go, entered = threading.Event(), threading.Event()
    real = os.preadv

    def gated(fd, bufs, off):
        entered.set()
        go.wait(5)
        return real(fd, bufs, off)

    monkeypatch.setattr(nixl_storage_unit.os, "preadv", gated)
    assert u.resolve(["s"])["pending"] == ["s"]
    assert entered.wait(5)
    assert u.release_rows([gidx_of("s")]) == 1  # cleared while its file is read
    go.set()
    _wait(lambda: u._io_jobs == 0)
    assert rec.disk is not None  # the capture still holds it: the file stays
    u.persist_shard("t", str(tmp_path / "s"))
    off, n, _keys = _index(tmp_path)["s"]
    assert set(_value((tmp_path / "s").read_bytes()[off : off + n])) == {9}
    u.release_shard("t")
    assert rec.disk is None and not u._released_held  # closed with the last hold


def test_a_spill_cleared_before_its_file_is_written_is_still_persisted(
    tmp_path, monkeypatch
):
    u = _unit(tmp_path / "u")
    _fill(u)
    go, entered = _gate_pwrite(monkeypatch)
    _write(u, "s", u.alloc("s", BLOB, 1), 9)
    assert u.commit("s") == "done"
    assert entered.wait(5)
    u.capture_shard("t")
    assert u.release_rows([gidx_of("s")]) == 1  # cleared while its file is written
    go.set()
    _wait(lambda: u._io_jobs == 0)
    u.persist_shard("t", str(tmp_path / "s"))
    off, n, _keys = _index(tmp_path)["s"]
    assert set(_value((tmp_path / "s").read_bytes()[off : off + n])) == {9}
    u.release_shard("t")
    assert u.staging_.used_bytes == 0 and not u._released_held


def test_a_spill_written_during_the_persist_copy_keeps_its_io_copy(
    tmp_path, monkeypatch
):
    # persist copies s from its IO copy; s's file write ends during that copy and
    # new spills need the IO area: the copy's own hold must keep s's region.
    u = _unit(tmp_path / "u")
    _fill(u)
    go, entered = _gate_pwrite(monkeypatch)
    _write(u, "s", u.alloc("s", BLOB, 1), 9)
    assert u.commit("s") == "done" and entered.wait(5)
    u.capture_shard("t")
    rec, real_open = u.blobs["s"], open

    class Shard:
        def __init__(self, f):
            self.f = f

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return self.f.__exit__(*exc)

        def __getattr__(self, name):
            return getattr(self.f, name)

        def write(self, data):
            if len(data) == BLOB and data[0] == 9 and rec.disk is None:
                go.set()  # s's file write ends during its copy
                _wait(lambda: rec.disk is not None)
                _put(u, "n0", 10)  # the IO area's other region
                _put(u, "n1", 11)  # needs room: must evict n0, never s
            return self.f.write(data)

    def hooked_open(path, mode="r"):
        f = real_open(path, mode)
        return Shard(f) if str(path) == shard_tmp else f

    shard_tmp = str(tmp_path / "s") + ".tmp"
    monkeypatch.setattr(builtins, "open", hooked_open)
    u.persist_shard("t", str(tmp_path / "s"))
    off, n, _ = _index(tmp_path)["s"]
    assert set(_value((tmp_path / "s").read_bytes()[off : off + n])) == {9}
    assert u.blobs["n0"].staged_off is None  # n0 was evicted, not s
    u.release_shard("t")
    assert (rec.holds, rec.captured) == (0, 0)


def test_a_put_spills_when_a_capture_holds_the_cleared_put_area(tmp_path):
    # With the SSD tier on, room a capture holds in the put area is no problem: a
    # put that finds the put area full goes to the IO area, not Busy or UnitFull.
    u = _unit(tmp_path / "u")
    _fill(u)
    u.capture_shard("t")
    u.release_rows([gidx_of(f"b{i}") for i in range(3)])
    assert u.alloc_.free_bytes == 0  # the capture still holds the 3 cleared regions
    assert u.alloc("n", BLOB, 1) >= u.staging_base  # a spill, into the IO area
    u.release_shard("t")
