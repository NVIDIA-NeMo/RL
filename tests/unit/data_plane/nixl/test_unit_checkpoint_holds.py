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
"""save_shard does its file I/O outside the unit lock and holds what it copies
(design §7): a blob released mid-save is freed only after it was copied, and
every exit drops exactly the holds taken. CPU-only, no Ray actor.
"""

import os
import threading

import msgspec
import pytest

from nemo_rl.data_plane import nixl_storage_unit
from nemo_rl.data_plane.nixl import blob_format
from nemo_rl.data_plane.nixl.errors import DataPlaneBusy, UnitFull
from tests.unit.data_plane._nixl_helpers import bare_unit, gidx_of, key_of, write_blob


def _unit(slab_bytes: int = 1 << 16):
    # read_pin_s 0: free at once, so the test sees the region come back
    return bare_unit(slab_bytes)


def _put(u, blob_id: str, nbytes: int, fill: int) -> int:
    off = u.alloc(blob_id, nbytes, 1)
    write_blob(u.slab, off, nbytes, key_of(blob_id), fill)
    assert u.commit(blob_id) == "done"
    return off


def _value(data) -> bytes:
    """The value bytes of a one-key blob (everything before its index)."""
    data = bytes(data)
    return data[: blob_format._footer(memoryview(data))[0]]


def _index(tmp_path, name: str = "unit-0.shard") -> dict:
    """The unit's index file: blob_id -> [off, nbytes, live keys]."""
    return msgspec.msgpack.decode((tmp_path / f"{name}.index").read_bytes())


def _lock_is_free(u) -> bool:
    """True if another thread can take the unit lock right now."""
    got = []

    def probe():
        ok = u._mu.acquire(timeout=0.5)
        got.append(ok)
        if ok:
            u._mu.release()  # an RLock must be released by the thread that owns it

    t = threading.Thread(target=probe)
    t.start()
    t.join()
    return got[0]


def test_blob_released_mid_save_is_copied_then_freed(tmp_path, monkeypatch):
    u = _unit()
    _put(u, "a", 4096, 0xAA)
    _put(u, "b", 4096, 0xBB)
    free_before = u.alloc_.free_bytes
    seen = {}
    real_fsync = os.fsync

    def during_io(fd):
        # Step 4: file I/O runs without the unit lock; a clear arrives.
        seen["lock_free"] = _lock_is_free(u)
        u.release_rows([gidx_of("b")])
        seen["free_mid_save"] = u.alloc_.free_bytes
        real_fsync(fd)

    monkeypatch.setattr(nixl_storage_unit.os, "fsync", during_io)
    out = u.save_shard(str(tmp_path / "unit-0.shard"))

    assert seen["lock_free"]
    assert seen["free_mid_save"] == free_before  # held: not reusable yet
    assert u.alloc_.free_bytes == free_before + 4096  # freed after the copy
    assert u.clears_during_save == 1
    assert not u.checkpointing and not u._released_held
    data = (tmp_path / "unit-0.shard").read_bytes()
    off_b, n_b, _ = _index(tmp_path)["b"]
    assert set(_value(data[off_b : off_b + n_b])) == {0xBB}


@pytest.mark.parametrize("where", ["open", "fsync", "replace"])
def test_every_failure_drops_exactly_the_holds_taken(tmp_path, monkeypatch, where):
    u = _unit()
    _put(u, "a", 4096, 1)
    _put(u, "b", 4096, 2)
    path = tmp_path / "unit-0.shard"
    if where == "open":
        path = tmp_path / "no-such-dir" / "unit-0.shard"  # open itself fails
    else:

        def boom(*a, **k):
            raise OSError(f"injected at {where}")

        monkeypatch.setattr(nixl_storage_unit.os, where, boom)
    with pytest.raises(OSError):
        u.save_shard(str(path))
    assert all(rec.holds == 0 for rec in u.blobs.values())
    assert not u.checkpointing
    assert not path.exists()


def test_release_outside_a_save_frees_at_once():
    u = _unit()
    _put(u, "a", 4096, 1)
    free_before = u.alloc_.free_bytes
    u.release_rows([gidx_of("a")])
    assert u.alloc_.free_bytes == free_before + 4096
    assert u.clears_during_save == 0


def test_load_shard_fills_regions_outside_the_lock(tmp_path):
    src = _unit()
    _put(src, "a", 4096, 0x5A)
    src.save_shard(str(tmp_path / "s"))
    dst = _unit()
    res = dst.load_shard(str(tmp_path / "s"))
    assert res == {"loaded": ["a"], "failed": []}
    rec = dst.blobs["a"]
    assert set(_value(dst.slab[rec.off : rec.off + rec.nbytes])) == {0x5A}
    assert dst.rows[gidx_of("a")]["x"][0] == "a"  # its live key is indexed again


def test_load_shard_short_read_frees_its_region(tmp_path):
    (tmp_path / "s").write_bytes(b"\x00" * 100)
    (tmp_path / "s.index").write_bytes(
        msgspec.msgpack.encode({"a": [0, 4096, [key_of("a")]]})
    )
    u = _unit()
    free_before = u.alloc_.free_bytes
    with pytest.raises(IOError, match="short read"):
        u.load_shard(str(tmp_path / "s"), ["a"])
    assert u.alloc_.free_bytes == free_before and "a" not in u.blobs


def test_two_phase_capture_ignores_new_key_puts(tmp_path):
    u = _unit()
    _put(u, "a", 4096, 0xAA)
    _put(u, "b", 4096, 0xBB)
    u.capture_shard("t")
    _put(u, "c", 4096, 0xCC)  # a put of a new key after the cut is not in the cut
    out = u.persist_shard("t", str(tmp_path / "unit-0.shard"))
    index = _index(tmp_path)
    assert set(index) == {"a", "b"} and out["nblobs"] == 2
    assert "blobs" not in out  # the index stays on the unit's disk
    data = (tmp_path / "unit-0.shard").read_bytes()
    off_b, n_b, _ = index["b"]
    assert set(_value(data[off_b : off_b + n_b])) == {0xBB}
    assert index["a"][2] == [key_of("a")] and index["b"][2] == [key_of("b")]
    u.release_shard("t")
    u.release_shard("t")  # idempotent
    assert all(rec.holds == 0 for rec in u.blobs.values())
    assert not u._captures and not u._released_held


def _update(u, blob_id: str, key_of_blob: str, fill: int) -> None:
    """Put a new blob under the key of ``key_of_blob``: an update of that key."""
    off = u.alloc(blob_id, 4096, 1)
    write_blob(u.slab, off, 4096, key_of(key_of_blob), fill)
    assert u.commit(blob_id) == "done"


@pytest.mark.parametrize("how", ["clear", "update"])
def test_clear_or_update_of_a_cut_key_keeps_the_cut(tmp_path, how):
    u = _unit()
    _put(u, "a", 4096, 0xAA)
    _put(u, "b", 4096, 0xBB)
    u.capture_shard("t")
    if how == "clear":
        assert u.release_rows([gidx_of("b")]) == 1
    else:
        _update(u, "b2", "b", 0xCC)
    out = u.persist_shard("t", str(tmp_path / "unit-0.shard"))
    assert out["nblobs"] == 2
    off, n, live = _index(tmp_path)["b"]
    data = (tmp_path / "unit-0.shard").read_bytes()
    assert set(_value(data[off : off + n])) == {0xBB}  # the cut's bytes
    assert live == [key_of("b")]  # the keys of the cut
    u.release_shard("t")
    assert not u._captures and not u._released_held


def test_a_cleared_cut_blob_keeps_its_bytes_until_release(tmp_path):
    # SC clears consumed rows of the cut while the capture is retained.
    u = _unit(1 << 15)  # eight 4 KiB regions
    off_a = _put(u, "a", 4096, 0xAA)
    u.capture_shard("t")
    free = u.alloc_.free_bytes
    u.release_rows([gidx_of("a")])
    assert "a" in u._released_held and u.alloc_.free_bytes == free
    assert off_a not in [_put(u, f"z{i}", 4096, 0x30 + i) for i in range(4)]
    u.persist_shard("t", str(tmp_path / "unit-0.shard"))
    off, n, _ = _index(tmp_path)["a"]
    data = (tmp_path / "unit-0.shard").read_bytes()
    assert set(_value(data[off : off + n])) == {0xAA}  # the cut's bytes
    free = u.alloc_.free_bytes
    u.release_shard("t")
    assert u.alloc_.free_bytes == free + 4096  # freed only now


def test_a_clear_during_the_persist_write_keeps_the_cut(tmp_path, monkeypatch):
    # The file I/O runs without the unit lock, which is when SC's clear lands.
    u = _unit()
    _put(u, "a", 4096, 0xAA)
    _put(u, "b", 4096, 0xBB)
    u.capture_shard("t")
    real_fsync = os.fsync
    cleared = []

    def during_io(fd):
        if not cleared:
            cleared.append(u.release_rows([gidx_of("b")]))
        return real_fsync(fd)

    monkeypatch.setattr(os, "fsync", during_io)
    out = u.persist_shard("t", str(tmp_path / "unit-0.shard"))
    assert cleared == [1] and out["nblobs"] == 2
    u.release_shard("t")
    assert not u._released_held


def test_rerouted_restore_reads_the_index_file_and_skips_dead_blobs(tmp_path):
    # _load_rerouted (restore onto another unit count) without Ray or RDMA.
    import numpy as np

    from nemo_rl.data_plane.adapters import tq_nixl_checkpoint as ck

    root = tmp_path / ck.SUBDIR
    root.mkdir()
    u = _unit()
    for b, fill in (("a", 0xAA), ("b", 0xBB), ("c", 0xCC)):
        _put(u, b, 4096, fill)
    u.capture_shard("t")
    u.persist_shard("t", str(root / "unit-0.shard"))
    u.release_shard("t")
    index = _index(root)
    index["c"][2] = []  # a blob none of whose keys is live any more
    (root / "unit-0.shard.index").write_bytes(msgspec.msgpack.encode(index))
    puts = {}

    class Client:
        def put(self, keys, values):
            puts.update((k, np.asarray(v)) for k, v in zip(keys, values, strict=True))

    manifest = {"shards": [{"unit_id": 0, "file": "unit-0.shard", "nblobs": 3}]}
    ck._load_rerouted(Client(), root, manifest)
    assert set(puts) == {key_of("a"), key_of("b")}
    assert set(puts[key_of("a")].tobytes()) == {0xAA}
    assert set(puts[key_of("b")].tobytes()) == {0xBB}


def test_only_one_capture_and_none_during_a_sync_save():
    u = _unit()
    _put(u, "a", 4096, 1)
    u.capture_shard("one")
    with pytest.raises(RuntimeError, match="Only one"):
        u.capture_shard("two")
    u.release_shard("one")
    u.checkpointing = True
    with pytest.raises(RuntimeError, match="synchronous"):
        u.capture_shard("two")
    assert not u._captures


def test_failed_persist_keeps_the_hold_until_release(tmp_path):
    u = _unit()
    _put(u, "a", 4096, 1)
    u.capture_shard("t")
    with pytest.raises(OSError):
        u.persist_shard("t", str(tmp_path / "no-such-dir" / "s"))
    assert u.blobs["a"].holds == 1
    u.release_shard("t")
    assert u.blobs["a"].holds == 0


REGION = 4096
REGIONS = 8


def _full_unit_with_a_capture(cleared: int):
    """A no-SSD unit with every region put, captured, then ``cleared`` rows cleared."""
    u = _unit(REGION * REGIONS)
    for i in range(REGIONS):
        _put(u, f"b{i}", REGION, i + 1)
    u.capture_shard("t")
    u.release_rows([gidx_of(f"b{i}") for i in range(cleared)])
    return u


def test_a_put_waits_for_room_a_capture_still_holds_without_ssd():
    u = _full_unit_with_a_capture(cleared=5)
    assert u.alloc_.free_bytes == 0  # the capture holds the 5 cleared regions
    with pytest.raises(DataPlaneBusy):
        u.alloc("n", REGION, 1)
    u.release_shard("t")
    assert u.alloc("n", REGION, 1) is not None  # the room came back


def test_a_put_waits_only_for_room_that_will_come_back_without_ssd():
    u = _full_unit_with_a_capture(cleared=1)
    # 1 held region comes back: a put of 1 region waits, a put of 2 can never fit.
    with pytest.raises(DataPlaneBusy):
        u.alloc("n", REGION, 1)
    with pytest.raises(UnitFull):
        u.alloc("big", 2 * REGION, 1)


def test_a_full_unit_with_nothing_held_still_answers_unitfull_without_ssd():
    u = _full_unit_with_a_capture(cleared=0)
    with pytest.raises(UnitFull):
        u.alloc("n", REGION, 1)  # no clear: nothing comes back at release()
