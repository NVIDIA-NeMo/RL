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
import ctypes
import io
import os

import pytest
import torch
import torch.distributed.checkpoint as dcp
from torch.distributed.checkpoint.api import CheckpointException
from torch.distributed.checkpoint.default_planner import DefaultLoadPlanner
from torch.distributed.checkpoint.filesystem import FileSystemReader
from torch.distributed.checkpoint.metadata import MetadataIndex
from torch.distributed.checkpoint.planner import LoadItemType, LoadPlan, ReadItem

from nemo_rl.models.megatron import ckpt_parallel_read


@pytest.fixture(autouse=True)
def _restore_reader():
    original = FileSystemReader.read_data
    yield
    FileSystemReader.read_data = original


def _state(offset: float) -> dict:
    # Every element differs, so a read from a wrong offset changes the result.
    return {
        "big": torch.arange(5_000_000, dtype=torch.float32) + offset,  # 20 MB
        "small": torch.arange(21, dtype=torch.bfloat16).reshape(3, 7) + offset,
        "blob": io.BytesIO(b"bytes item" * (1 + int(offset))),
    }


def _load(path, state=None) -> dict:
    state = _state(0.0) if state is None else state
    dcp.load(state, storage_reader=FileSystemReader(path), no_dist=True)
    return state


def _assert_same(actual: dict, expected: dict) -> None:
    for key in ("big", "small"):
        assert torch.equal(actual[key], expected[key])
    assert actual["blob"].getvalue() == expected["blob"].getvalue()


def test_parallel_read_matches_pytorch_reader(tmp_path, monkeypatch):
    dcp.save(_state(2.0), checkpoint_id=tmp_path, no_dist=True)
    expected = _load(tmp_path)

    monkeypatch.setattr(ckpt_parallel_read, "CHUNK_BYTES", (1 << 20) + 7)
    monkeypatch.setattr(ckpt_parallel_read, "WINDOW_BYTES", 4 << 20)
    ckpt_parallel_read.install(4)
    assert FileSystemReader.read_data is not ckpt_parallel_read._original_read_data
    _assert_same(_load(tmp_path), expected)


def test_parallel_read_reads_into_cpu_destinations(tmp_path, monkeypatch):
    dcp.save(_state(2.0), checkpoint_id=tmp_path, no_dist=True)
    state = _state(0.0)
    big = state["big"]
    start, end = big.data_ptr(), big.data_ptr() + big.nbytes
    addresses = []
    real_pread_into = ckpt_parallel_read._pread_into

    def recording_pread_into(fd, view, offset):
        addresses.append(ctypes.addressof(ctypes.c_char.from_buffer(view)))
        real_pread_into(fd, view, offset)

    monkeypatch.setattr(ckpt_parallel_read, "_pread_into", recording_pread_into)
    ckpt_parallel_read.install(4)
    dcp.load(state, storage_reader=FileSystemReader(tmp_path), no_dist=True)
    # "big" is 20 MB, two 16 MB requests: both land in the destination itself.
    assert sum(start <= a < end for a in addresses) == 2
    assert torch.equal(state["big"], _state(2.0)["big"])


def test_parallel_read_into_other_dtype_and_strided_destinations(tmp_path):
    # Destinations that the bytes cannot be read into: another dtype, and a view with strides.
    dcp.save(_state(2.0), checkpoint_id=tmp_path, no_dist=True)

    def destinations() -> dict:
        state = _state(0.0)
        state["big"] = state["big"].to(torch.float64)
        state["small"] = torch.zeros(7, 3, dtype=torch.bfloat16).t()
        return state

    expected = _load(tmp_path, destinations())
    ckpt_parallel_read.install(4)
    actual = _load(tmp_path, destinations())
    _assert_same(actual, expected)
    assert actual["big"].dtype == torch.float64


def _plan_part(path, rows: slice, cols: slice):
    """Read rows x cols of the stored (8, 6) item "m" into a fresh tensor, as a resharded load would."""
    reader = FileSystemReader(path)
    metadata = reader.read_metadata()
    reader.set_up_storage_reader(metadata, is_coordinator=True)
    lengths = torch.Size([rows.stop - rows.start, cols.stop - cols.start])
    destination = {"m": torch.zeros(lengths)}
    planner = DefaultLoadPlanner()
    planner.set_up_planner(destination, metadata, is_coordinator=True)
    item = ReadItem(
        type=LoadItemType.TENSOR,
        dest_index=MetadataIndex("m", torch.Size([0, 0])),
        dest_offsets=torch.Size([0, 0]),
        storage_index=MetadataIndex("m", torch.Size([0, 0])),
        storage_offsets=torch.Size([rows.start, cols.start]),
        lengths=lengths,
    )
    reader.read_data(LoadPlan([item]), planner).wait()
    return destination["m"]


@pytest.mark.parametrize(
    "rows, cols",
    [(slice(2, 5), slice(0, 6)), (slice(1, 7), slice(2, 4))],
    ids=["rows, one byte range", "columns, strided"],
)
def test_parallel_read_part_of_an_item(tmp_path, rows, cols):
    stored = torch.arange(48, dtype=torch.float32).reshape(8, 6)
    dcp.save({"m": stored}, checkpoint_id=tmp_path, no_dist=True)
    ckpt_parallel_read.install(4)
    assert torch.equal(_plan_part(tmp_path, rows, cols), stored[rows, cols])


class _Marked(torch.Tensor):
    """A destination of a tensor subclass, such as an FP8 parameter."""


class _PairingPlanner(DefaultLoadPlanner):
    """Fails when an item whose destination is a subclass is resolved while another is open."""

    def __init__(self):
        super().__init__()
        self.open: list = []

    def resolve_tensor(self, read_item):
        alone = type(self.lookup_tensor(read_item.dest_index)) is _Marked
        assert not (alone and self.open), (
            "a subclass destination was resolved beside others"
        )
        self.open.append(read_item)
        return super().resolve_tensor(read_item)

    def commit_tensor(self, read_item, tensor):
        self.open.remove(read_item)
        super().commit_tensor(read_item, tensor)


def test_parallel_read_resolves_subclass_destination_alone(tmp_path):
    stored = {f"t{i}": torch.full((1000,), float(i)) for i in range(6)}
    dcp.save(stored, checkpoint_id=tmp_path, no_dist=True)
    state = {f"t{i}": torch.zeros(1000) for i in range(6)}
    state["t3"] = torch.Tensor._make_subclass(_Marked, torch.zeros(1000))
    ckpt_parallel_read.install(4)
    planner = _PairingPlanner()
    dcp.load(
        state, storage_reader=FileSystemReader(tmp_path), planner=planner, no_dist=True
    )
    assert not planner.open
    for key, value in stored.items():
        assert torch.equal(state[key].as_subclass(torch.Tensor), value)


@pytest.mark.timeout(60)
def test_parallel_read_short_reads(tmp_path, monkeypatch):
    dcp.save(_state(2.0), checkpoint_id=tmp_path, no_dist=True)
    expected = _load(tmp_path)

    real_preadv = os.preadv
    # At most 4097 bytes per call, so the retry loop runs.
    monkeypatch.setattr(
        os, "preadv", lambda fd, bufs, off: real_preadv(fd, [bufs[0][:4097]], off)
    )
    ckpt_parallel_read.install(4)
    _assert_same(_load(tmp_path), expected)


@pytest.mark.timeout(60)
def test_parallel_read_truncated_file_raises(tmp_path):
    dcp.save(_state(2.0), checkpoint_id=tmp_path, no_dist=True)
    (data_file,) = tmp_path.glob("*.distcp")
    os.truncate(data_file, data_file.stat().st_size // 2)

    ckpt_parallel_read.install(4)
    # CheckpointException subclasses BaseException, not Exception.
    with pytest.raises(CheckpointException, match="checkpoint file ends at byte"):
        _load(tmp_path)


def test_one_thread_keeps_pytorch_reader():
    ckpt_parallel_read.install(1)
    assert FileSystemReader.read_data is ckpt_parallel_read._original_read_data


def test_changed_pytorch_reader_raises(monkeypatch):
    def read_data(self, plan, planner):  # stands in for a changed upstream version
        return None

    monkeypatch.setattr(ckpt_parallel_read, "_original_read_data", read_data)
    with pytest.raises(RuntimeError, match="changed FileSystemReader.read_data"):
        ckpt_parallel_read.install(4)


def test_meta_load_without_storage_offset_raises(monkeypatch):
    real_load = torch.load
    # Stands in for a torch whose meta-device load no longer records where a storage's bytes are.
    monkeypatch.setattr(
        torch,
        "load",
        lambda f, **kwargs: real_load(f, **{**kwargs, "map_location": "cpu"}),
    )
    with pytest.raises(
        RuntimeError, match="meta-device torch.load that gives the storage offset"
    ):
        ckpt_parallel_read.install(4)
