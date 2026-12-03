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
"""A2: TQ checkpoint save on N units, restore on N or fewer units, byte-exact reads.

Runs the real ``tq.save_checkpoint`` / ``tq.load_checkpoint`` path, so the
controller state and our storage shards are exercised together, exactly as
NeMo-RL's TransferQueue adapter drives them.
"""

from __future__ import annotations

import contextlib
import json
import os
import tempfile
import uuid
from pathlib import Path

import msgspec
import pytest
import ray
import torch
from tensordict import NonTensorStack, TensorDict

from tests.unit.data_plane._nixl_helpers import dense, make_tq_conf

REPO = Path(os.environ.get("NRL_NIXL_TEST_DIR", tempfile.gettempdir()))
NS = "nvdp-ckpt"
N_KEYS = 24


def _batch(seed: int) -> TensorDict:
    g = torch.Generator().manual_seed(seed)
    return TensorDict(
        {
            "input_ids": torch.randint(0, 32000, (N_KEYS, 96), generator=g),
            "logprobs": torch.randn(N_KEYS, 96, generator=g),
            "mask": torch.rand(N_KEYS, 96, generator=g) > 0.5,
            "reward": torch.randn(N_KEYS, generator=g),
            "text": NonTensorStack(
                *[f"s{seed}_{i}_{'y' * (i % 7)}" for i in range(N_KEYS)]
            ),
        },
        batch_size=[N_KEYS],
    )


def _patch_controller():
    from nemo_rl.data_plane.adapters.tq_controller_checkpoint import (
        configure_controller_checkpoint,
    )

    configure_controller_checkpoint()  # before tq.init, as the adapter does


def _system(num_units: int):
    import transfer_queue as tq

    import nemo_rl.data_plane.adapters.tq_nixl  # noqa: F401

    conf = make_tq_conf(
        num_units=num_units, slab_bytes=32 << 20, staging_bytes=16 << 20, namespace=NS
    )
    _patch_controller()
    tq.init(conf)
    return tq, conf


def _teardown(tq, conf):
    import nemo_rl.data_plane.adapters.tq_nixl

    tq.close()
    nemo_rl.data_plane.adapters.tq_nixl.shutdown(conf)


@contextlib.contextmanager
def _running(num_units: int):
    """A system that is torn down even if the test fails: a live TransferQueue
    left behind would break the next test."""
    tq, conf = _system(num_units)
    try:
        yield tq, conf
    finally:
        _teardown(tq, conf)


def _check(tq, keys, expected: TensorDict):
    got = tq.kv_batch_get(
        keys, "train", select_fields=["input_ids", "logprobs", "mask", "reward", "text"]
    )
    for f in ("input_ids", "logprobs", "mask", "reward"):
        assert torch.equal(dense(got[f]), expected[f]), f
    assert list(got["text"]) == list(expected["text"])


@pytest.mark.nixl
@pytest.mark.parametrize("restore_units", [3, 2], ids=["same_units", "fewer_units"])
def test_save_on_3_restore(ray_cluster, tmp_path_factory, restore_units):
    """Same unit count restores each shard in place; a different count re-puts
    every live key to its new owner. Either way overwritten and cleared keys
    stay as they were at the save, though their old bytes are in the shards."""
    ckpt = (
        REPO / ".nvdp_store" / f"ckpt-{uuid.uuid4().hex[:8]}"
    )  # Lustre: visible to every actor
    tq, conf = _system(3)
    keys = [f"k{i}" for i in range(N_KEYS)]
    expected = _batch(7)
    tq.kv_batch_put(keys, "train", fields=expected)
    # a later write-back under the same keys lands in other blobs
    adv = torch.arange(N_KEYS, dtype=torch.float32) / 3
    tq.kv_batch_put(
        keys, "train", fields=TensorDict({"advantages": adv}, batch_size=[N_KEYS])
    )
    # an overwrite of one field of some rows: their old blob stays live for the rest
    reward = torch.full((4,), 9.0)
    tq.kv_batch_put(
        keys[:4], "train", fields=TensorDict({"reward": reward}, batch_size=[4])
    )
    expected["reward"][:4] = reward
    # a cleared row whose blobs other rows still use
    tq.kv_clear(keys[-1:], "train")
    keys, expected, adv = keys[:-1], expected[:-1], adv[:-1]
    _check(tq, keys, expected)

    tq.save_checkpoint(str(ckpt))
    meta = json.loads((ckpt / "metadata.json").read_text())
    assert meta["storage_saved"] is True
    manifest = json.loads((ckpt / "nixl_store" / "manifest.json").read_text())
    assert manifest["version"] == 3 and manifest["unit_ids"] == [0, 1, 2]
    assert len(manifest["shards"]) == 3
    # The blob index stays on each unit's disk: the manifest holds only counts.
    store_dir = ckpt / "nixl_store"
    for s in manifest["shards"]:
        assert "blobs" not in s
        index = msgspec.msgpack.decode(
            (store_dir / (s["file"] + ".index")).read_bytes()
        )
        assert s["nblobs"] == len(index)
    assert sum(s["nblobs"] for s in manifest["shards"]) > 0
    _teardown(tq, conf)

    # "restart": fresh actors, fresh controller
    tq, conf = _system(restore_units)
    tq.load_checkpoint(str(ckpt))
    _check(tq, keys, expected)
    got = tq.kv_batch_get(keys, "train", select_fields=["advantages"])
    assert torch.equal(dense(got["advantages"]), adv)

    units = [
        ray.get_actor(f"NixlStorageUnit#{i}", namespace=NS)
        for i in range(restore_units)
    ]
    st = [ray.get(h.stats.remote()) for h in units]
    assert sum(s["rows"] for s in st) == len(keys)  # the cleared row stayed gone
    tq.kv_clear(keys, "train")  # awaited: the units are empty when it returns
    assert sum(ray.get(h.stats.remote())["blobs"] for h in units) == 0
    _teardown(tq, conf)


@pytest.mark.nixl
def test_capture_then_put_new_keys_then_restore_the_cut(ray_cluster):
    """New keys put after the capture are not in the checkpoint, and a clear of a
    key of the cut does not change what persist writes."""
    import transfer_queue.interface as tq_interface

    from nemo_rl.data_plane.adapters.tq_nixl_checkpoint import capture_nixl_checkpoint

    ckpt = REPO / ".nvdp_store" / f"capture-{uuid.uuid4().hex[:8]}"
    keys = [f"k{i}" for i in range(N_KEYS)]
    cut = _batch(11)
    with _running(3) as (tq, _):
        tq.kv_batch_put(keys, "train", fields=cut)
        client = tq_interface._maybe_create_tq_client()

        cap = capture_nixl_checkpoint(
            client, ckpt, metadata={"step": 4}, timeout_s=30.0
        )
        try:
            tq.kv_batch_put(["late"], "train", fields=_batch(13)[:1])  # a new key
            assert not (ckpt / "metadata.json").exists()  # not complete until persist
            cap.persist()
        finally:
            cap.release()
        meta = json.loads((ckpt / "metadata.json").read_text())
        assert meta == {"storage_saved": True, "user_metadata": {"step": 4}}
        _check(tq, keys, cut)  # the live data plane kept the cut

        cleared = REPO / ".nvdp_store" / f"capture-{uuid.uuid4().hex[:8]}"
        cap = capture_nixl_checkpoint(client, cleared, metadata=None, timeout_s=30.0)
        try:
            tq.kv_clear(keys[:4], "train")  # a clear of a key of the cut
            cap.persist()
        finally:
            cap.release()
        assert (cleared / "metadata.json").exists()

    with _running(3) as (tq, _):
        tq.load_checkpoint(str(ckpt))
        _check(tq, keys, cut)
        units = [ray.get_actor(f"NixlStorageUnit#{i}", namespace=NS) for i in range(3)]
        assert sum(ray.get(h.stats.remote())["rows"] for h in units) == len(
            keys
        )  # no "late"

    with _running(3) as (tq, _):
        tq.load_checkpoint(str(cleared))
        _check(tq, keys, cut)  # the cleared keys are back: they were in the cut


@pytest.mark.parametrize("version", [1, 2])
def test_old_format_checkpoint_is_rejected_before_any_change(tmp_path, version):
    from types import SimpleNamespace

    from nemo_rl.data_plane.adapters import tq_nixl_checkpoint as ck

    root = tmp_path / ck.SUBDIR
    root.mkdir()
    (root / ck.MANIFEST).write_text(json.dumps({"version": version, "shards": []}))
    with pytest.raises(ValueError, match=f"version {version}"):
        ck.load_storage_checkpoint(SimpleNamespace(unit_ids=[0]), tmp_path)


def test_in_place_restore_sends_every_shard_before_waiting_then_spills(monkeypatch):
    """Each unit reloads its own shard: RAM first on all units, then the SSD tier
    for what did not fit."""
    from types import SimpleNamespace

    from nemo_rl.data_plane.adapters import tq_nixl_checkpoint as ck

    events: list[tuple] = []

    class Unit:
        def __init__(self, u, room, ids):
            self.u, self.room = u, room
            self.ids = ids  # the blobs of this unit's index file
            self.load_shard = SimpleNamespace(remote=self._load)

        def _load(self, path, blob_ids, spill):
            events.append(("send", self.u, spill))
            loaded, failed = [], []
            for b in self.ids if blob_ids is None else blob_ids:
                ok = spill or self.room > 0
                self.room -= ok and not spill
                (loaded if ok else failed).append(b)
            return {"loaded": loaded, "failed": failed}

    units = {0: Unit(0, room=1, ids=["a", "b"]), 1: Unit(1, room=10, ids=["c"])}

    def get(x):
        events.append(("wait",))
        return x

    monkeypatch.setattr(ck, "_unit_actor", lambda s, u: units[u])
    monkeypatch.setattr(ck, "ray", SimpleNamespace(get=get))
    manifest = {
        "unit_ids": [0, 1],
        "shards": [
            {"unit_id": 0, "file": "unit-0.shard", "nblobs": 2},
            {"unit_id": 1, "file": "unit-1.shard", "nblobs": 1},
        ],
    }
    ck._load_in_place(None, Path("/ckpt"), manifest)
    assert [e[0] for e in events[:2]] == ["send", "send"]  # both shards before a wait
    assert ("send", 0, True) in events and ("send", 1, True) not in events


@pytest.mark.nixl
def test_ssd_on_save_on_2_restore_on_1_spills_and_reads_back(
    ray_cluster, tmp_path_factory
):
    """SSD tier on: spilled blobs are saved from their files, and a restore the
    put area cannot hold spills the rest to disk; every value reads back exact."""
    import transfer_queue as tq

    import nemo_rl.data_plane.adapters.tq_nixl as tq_nixl

    MiB = 1 << 20
    ckpt = REPO / ".nvdp_store" / f"ckpt-{uuid.uuid4().hex[:8]}"
    ns = "nvdp-ckpt-ssd"

    def system(n):
        # Per unit: a 4 MiB put area and a 4 MiB IO area beside it.
        conf = make_tq_conf(num_units=n, slab_bytes=4 * MiB, namespace=ns)
        conf.backend.NixlStore.op_timeout_s = 60.0
        conf.backend.NixlStore.ssd = {
            "enabled": True,
            "path": str(tmp_path_factory.mktemp("ssd")),
            "staging_bytes": 4 * MiB,
        }
        tq.init(conf)
        units = [ray.get_actor(f"NixlStorageUnit#{i}", namespace=ns) for i in range(n)]
        return conf, units

    def stats(units):
        return [ray.get(h.stats.remote()) for h in units]

    conf, units = system(2)
    keys = [f"d{i}" for i in range(14)]  # 14 MiB through 8 MiB of put area
    vals = [torch.randn(1, MiB // 4) for _ in keys]
    for k, v in zip(keys, vals):
        tq.kv_batch_put([k], "train", fields=TensorDict({"x": v}, batch_size=[1]))
    assert sum(s["disk_only_blobs"] for s in stats(units)) >= 4
    tq.save_checkpoint(str(ckpt))
    tq.close()
    tq_nixl.shutdown(conf)

    conf, units = system(1)
    tq.load_checkpoint(str(ckpt))
    (st,) = stats(units)
    assert st["blobs"] == 14 and st["disk_only_blobs"] >= 8, st
    for k, v in zip(keys, vals):
        got = tq.kv_batch_get([k], "train", select_fields=["x"])
        assert torch.equal(dense(got["x"]), v), k
    tq.close()
    tq_nixl.shutdown(conf)


@pytest.mark.nixl
def test_ssd_capture_then_put_new_keys_then_restore_the_cut(
    ray_cluster, tmp_path_factory
):
    """SSD tier on: a capture holds spilled blobs too. New keys put after the cut
    are not in the checkpoint; a restore onto one unit (which spills again)
    reads every value back as it was at the cut."""
    import transfer_queue as tq
    import transfer_queue.interface as tq_interface

    import nemo_rl.data_plane.adapters.tq_nixl as tq_nixl
    from nemo_rl.data_plane.adapters.tq_nixl_checkpoint import capture_nixl_checkpoint

    MiB = 1 << 20
    put_area = (
        4 * MiB
    )  # per unit; slab_bytes is the put area, the IO area sits beside it
    n_units = 2
    n_spill = 6  # blobs of 1 MiB beyond what the put areas hold
    n_keys = n_units * put_area // MiB + n_spill
    ckpt = REPO / ".nvdp_store" / f"capture-ssd-{uuid.uuid4().hex[:8]}"
    ns = "nvdp-ckpt-ssd-capture"

    @contextlib.contextmanager
    def system(n):
        conf = make_tq_conf(num_units=n, slab_bytes=put_area, namespace=ns)
        conf.backend.NixlStore.op_timeout_s = 60.0
        conf.backend.NixlStore.ssd = {
            "enabled": True,
            "path": str(tmp_path_factory.mktemp("ssd")),
            "staging_bytes": put_area,
        }
        _patch_controller()
        tq.init(conf)
        try:
            yield [
                ray.get_actor(f"NixlStorageUnit#{i}", namespace=ns) for i in range(n)
            ]
        finally:  # a live TransferQueue left behind would break the next test
            tq.close()
            tq_nixl.shutdown(conf)

    def stats(units):
        return [ray.get(h.stats.remote()) for h in units]

    keys = [f"d{i}" for i in range(n_keys)]
    vals = [torch.randn(1, MiB // 4) for _ in keys]
    with system(n_units) as units:
        for k, v in zip(keys, vals):
            tq.kv_batch_put([k], "train", fields=TensorDict({"x": v}, batch_size=[1]))
        # the cut has disk blobs (a spill may still be in flight, so not all n_spill)
        assert sum(s["disk_only_blobs"] for s in stats(units)) >= n_spill // 2
        client = tq_interface._maybe_create_tq_client()

        cap = capture_nixl_checkpoint(client, ckpt, metadata=None, timeout_s=30.0)
        try:
            # new keys only: the put area is full, so they spill to disk meanwhile
            for i in range(2):
                tq.kv_batch_put(
                    [f"late{i}"],
                    "train",
                    fields=TensorDict({"x": torch.randn(1, MiB // 4)}, batch_size=[1]),
                )
            cap.persist()
        finally:
            cap.release()
        meta = json.loads((ckpt / "metadata.json").read_text())
        assert meta["storage_saved"] is True

    with system(1) as units:
        tq.load_checkpoint(str(ckpt))
        (st,) = stats(units)
        assert st["rows"] == n_keys and st["blobs"] == n_keys, st  # the cut, no "late"
        for k, v in zip(keys, vals):
            got = tq.kv_batch_get([k], "train", select_fields=["x"])
            assert torch.equal(dense(got["x"]), v), k
