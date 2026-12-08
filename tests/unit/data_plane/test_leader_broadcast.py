# Copyright (c) 2025, NVIDIA CORPORATION.  All rights reserved.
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
"""Tests for ``_broadcast_batched_data_dict`` on two-rank process groups.

Exercises the helper that backs ``_fetch(fetch_policy="leader_broadcast")``.
Most cases run on CPU with Gloo; one optional NCCL case covers device staging.
"""

from __future__ import annotations

import os
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from nemo_rl.data.multimodal_utils import PackedTensor
from nemo_rl.data_plane.worker_mixin import (
    _broadcast_batched_data_dict,
    _broadcast_packed_wire,
    _pack_route_fragments,
    _unpack_route_fragments,
)
from nemo_rl.distributed.batched_data_dict import BatchedDataDict
from nemo_rl.experience.route_assembly import RouteFragment


def _in_group(body, rank: int, world_size: int, tmp_init_file: str, q, backend):
    """Run ``body(rank)`` in a process group, reporting the outcome via ``q``."""
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["RANK"] = str(rank)
    os.environ["WORLD_SIZE"] = str(world_size)
    if backend == "nccl":
        torch.cuda.set_device(rank)
    dist.init_process_group(
        backend=backend,
        init_method=f"file://{tmp_init_file}",
        rank=rank,
        world_size=world_size,
    )
    try:
        body(rank)
        q.put((rank, "ok"))
    except Exception as e:  # pragma: no cover — surface failures to parent
        q.put((rank, f"err: {type(e).__name__}: {e}"))
    finally:
        dist.destroy_process_group()


def _collect_two_rank_results(body, tmp_init_file: str, backend: str = "gloo"):
    """Spawn two ranks over ``body`` and collect both outcomes."""
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    procs = [
        ctx.Process(target=_in_group, args=(body, rank, 2, tmp_init_file, q, backend))
        for rank in range(2)
    ]
    for p in procs:
        p.start()
    try:
        for p in procs:
            p.join(timeout=30)
        assert all(p.exitcode == 0 for p in procs), [p.exitcode for p in procs]
        return sorted([q.get(timeout=5) for _ in range(2)])
    finally:
        for p in procs:
            if p.is_alive():
                p.terminate()
        for p in procs:
            p.join(timeout=5)


def _run_two_ranks(body, tmp_init_file: str, backend: str = "gloo"):
    """Spawn two ranks over ``body`` and require both to report ok."""
    results = _collect_two_rank_results(body, tmp_init_file, backend)
    assert results == [(0, "ok"), (1, "ok")], results


def _pixel_rows():
    return [
        torch.arange(2 * 3 * 4, dtype=torch.float32).reshape(2, 3, 4),
        torch.arange(1 * 5 * 4, dtype=torch.float32).reshape(1, 5, 4) + 100,
        None,
    ]


def _packed(rows):
    return PackedTensor(
        [r.clone() if r is not None else None for r in rows],
        dim_to_pack=0,
        preprocess_mode="pad_to_max_shape",
    )


def _round_trip_body(rank: int):
    # ``pixel_values`` is the case that mattered: a PackedTensor is not a
    # torch.Tensor, so before the ``packed_wire`` branch it rode the object
    # list and ``broadcast_object_list`` pickled the pixels into device memory.
    # Rows differ in their trailing dims and one sample has no media, which is
    # what the format exists for.
    rows = _pixel_rows()
    data = (
        BatchedDataDict(
            {
                "input_ids": torch.arange(12, dtype=torch.long).reshape(3, 4),
                "input_lengths": torch.tensor([4, 3, 2], dtype=torch.int32),
                "scalar_meta": "step_42",
                "pixel_values": _packed(rows),
            }
        )
        if rank == 0
        else None
    )

    out = _broadcast_batched_data_dict(
        data, is_leader=(rank == 0), src=0, group=dist.group.WORLD
    )

    assert torch.equal(
        out["input_ids"], torch.arange(12, dtype=torch.long).reshape(3, 4)
    )
    assert torch.equal(out["input_lengths"], torch.tensor([4, 3, 2], dtype=torch.int32))
    assert out["scalar_meta"] == "step_42"

    packed = out["pixel_values"]
    assert isinstance(packed, PackedTensor), type(packed).__name__
    # Compare on logical rows, not ``.tensors``: ``from_wire`` returns segments
    # flat with a CSR row map, so an empty row contributes no entry there.
    expected = _packed(rows)
    assert (
        packed.logical_segment_counts_by_row()
        == expected.logical_segment_counts_by_row()
        == [1, 1, 0]
    )
    assert torch.equal(packed.as_tensor(), expected.as_tensor())


def _deduplicated_round_trip_body(rank: int):
    first_physical_row = torch.arange(6, dtype=torch.float32).reshape(2, 3)
    third_physical_row = torch.arange(3, dtype=torch.float32).reshape(1, 3)
    physical_rows = [
        first_physical_row,
        None,
        third_physical_row,
    ]
    data = (
        BatchedDataDict(
            {
                "pixel_values": PackedTensor(
                    physical_rows,
                    dim_to_pack=0,
                    preprocess_mode="patchify",
                    preprocess_kwargs={"patch_dim": 2},
                    _row_offsets=[0, 1, 2, 4],
                    _segment_indices=[0, 1, 2, 0],
                    _segment_provenance=[b"a", b"b", b"c"],
                )
            }
        )
        if rank == 0
        else None
    )

    out = _broadcast_batched_data_dict(
        data, is_leader=(rank == 0), src=0, group=dist.group.WORLD
    )

    packed = out["pixel_values"]
    assert isinstance(packed, PackedTensor), type(packed).__name__
    assert packed.preprocess_mode == "patchify"
    assert packed.preprocess_kwargs == {"patch_dim": 2}
    assert packed._row_offsets == [0, 1, 2, 4]
    assert packed._segment_indices == [0, 1, 2, 0]
    assert packed._segment_provenance == [b"a", b"b", b"c"]
    assert packed.tensors[1] is None
    assert packed.tensors[0] is not None
    assert packed.tensors[2] is not None
    assert torch.equal(packed.tensors[0], first_physical_row)
    assert torch.equal(packed.tensors[2], third_physical_row)


def _all_empty_body(rank: int):
    # One DP shard of a mixed image/text batch can hold only media-free
    # samples. ``pixel_values`` is still in ``meta.fields``, so the shard
    # rebuilds an empty PackedTensor -- and the key must survive the broadcast,
    # since consumers branch on the key set.
    data = (
        BatchedDataDict(
            {
                "input_ids": torch.arange(8, dtype=torch.long).reshape(2, 4),
                "pixel_values": PackedTensor(
                    [None, None],
                    dim_to_pack=0,
                    preprocess_mode="pad_to_max_shape",
                ),
            }
        )
        if rank == 0
        else None
    )

    out = _broadcast_batched_data_dict(
        data, is_leader=(rank == 0), src=0, group=dist.group.WORLD
    )

    assert set(out.keys()) == {"input_ids", "pixel_values"}, sorted(out.keys())
    packed = out["pixel_values"]
    assert isinstance(packed, PackedTensor), type(packed).__name__
    assert packed.logical_segment_counts_by_row() == [0, 0]
    assert packed.as_tensor() is None
    assert packed.preprocess_mode == "pad_to_max_shape"
    assert packed.preprocess_kwargs == {}


def _nccl_cpu_packed_round_trip_body(rank: int):
    first = torch.arange(6, dtype=torch.int16).reshape(2, 3)
    second = torch.arange(3, dtype=torch.int16).reshape(1, 3) + 10
    data = (
        BatchedDataDict(
            {
                "pixel_values": PackedTensor(
                    [first, None, second],
                    dim_to_pack=0,
                    _row_offsets=[0, 1, 2, 4],
                    _segment_indices=[0, 1, 2, 0],
                    _segment_provenance=[b"a", b"b", b"c"],
                )
            }
        )
        if rank == 0
        else None
    )

    out = _broadcast_batched_data_dict(
        data, is_leader=(rank == 0), src=0, group=dist.group.WORLD
    )

    packed = out["pixel_values"]
    assert packed._row_offsets == [0, 1, 2, 4]
    assert packed._segment_indices == [0, 1, 2, 0]
    assert packed._segment_provenance == [b"a", b"b", b"c"]
    assert packed.tensors[1] is None
    assert packed.tensors[0] is not None
    assert packed.tensors[2] is not None
    assert packed.tensors[0].device.type == "cpu"
    assert packed.tensors[2].device.type == "cpu"
    assert packed.tensors[0].dtype == torch.int16
    assert packed.tensors[2].dtype == torch.int16
    assert torch.equal(packed.tensors[0], first)
    assert torch.equal(packed.tensors[2], second)


def _unsupported_type_body(rank: int):
    data = BatchedDataDict({"source_ids": ["a", "b"]}) if rank == 0 else None
    _broadcast_batched_data_dict(
        data, is_leader=(rank == 0), src=0, group=dist.group.WORLD
    )


def _tensor_layout_round_trip_body(rank: int, *, source_device: str) -> None:
    device = torch.device(source_device)
    if device.type == "cuda":
        device = torch.device("cuda", rank)
    for source_rank in (0, 1):
        expected = {}
        for dtype in (torch.float32, torch.int64, torch.int16):
            values = torch.arange(24, dtype=dtype, device=device).reshape(4, 6)
            expected[f"{dtype}_transpose"] = values.T
            expected[f"{dtype}_slice"] = values[:, ::2]
            expected[f"{dtype}_contiguous"] = values
            expected[f"{dtype}_scalar"] = torch.tensor(-1, dtype=dtype, device=device)
            expected[f"{dtype}_empty"] = torch.empty(2, 0, dtype=dtype, device=device)
        expected["int16_domain"] = torch.arange(
            -32768, 32768, dtype=torch.int32, device=device
        ).to(torch.int16)
        data = BatchedDataDict(expected) if rank == source_rank else None

        result = _broadcast_batched_data_dict(
            data, is_leader=rank == source_rank, src=source_rank, group=dist.group.WORLD
        )

        assert result.keys() == expected.keys()
        for key, original in expected.items():
            actual = result[key]
            assert actual.dtype == original.dtype, key
            assert actual.shape == original.shape, key
            assert actual.device == device, key
            assert torch.equal(actual, original), key
            if rank == source_rank:
                assert actual is original, key


def test_leader_broadcast_preserves_strided_tensors(tmp_path: Path) -> None:
    _run_two_ranks(
        partial(_tensor_layout_round_trip_body, source_device="cpu"),
        str(tmp_path / "init_strided"),
    )


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.device_count() < 2,
    reason="two CUDA devices are required for NCCL broadcast",
)
@pytest.mark.parametrize("source_device", ["cpu", "cuda"])
def test_leader_broadcast_preserves_strided_tensors_nccl(
    tmp_path: Path, source_device: str
) -> None:
    _run_two_ranks(
        partial(_tensor_layout_round_trip_body, source_device=source_device),
        str(tmp_path / "init_strided_nccl"),
        backend="nccl",
    )


def _int16_byte_wire_round_trip_body(rank: int, *, source_device: str) -> None:
    values = torch.arange(-32768, 32768, dtype=torch.int32).to(torch.int16)
    if source_device == "cuda":
        values = values.cuda()
    packed_values = values.reshape(256, 256).T
    data = (
        BatchedDataDict(
            {
                "routed_experts": values,
                "pixel_values": PackedTensor([packed_values, None], dim_to_pack=0),
            }
        )
        if rank == 0
        else None
    )
    observed: list[tuple[torch.dtype, int]] = []
    real_broadcast = dist.broadcast

    def record_broadcast(
        tensor: torch.Tensor, *, src: int, group: dist.ProcessGroup
    ) -> None:
        observed.append((tensor.dtype, tensor.numel() * tensor.element_size()))
        real_broadcast(tensor, src=src, group=group)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(dist, "broadcast", record_broadcast)
        patch.setattr(
            "nemo_rl.data_plane.worker_mixin._broadcast_packed_wire",
            partial(_broadcast_packed_wire, chunk_bytes=50000),
        )
        result = _broadcast_batched_data_dict(
            data, is_leader=rank == 0, src=0, group=dist.group.WORLD
        )

    # The packed byte wire crosses chunk boundaries without widening int16.
    assert observed == [(torch.uint8, n) for n in (131072, 50000, 50000, 31072)]
    assert result["routed_experts"].dtype == torch.int16
    assert result["routed_experts"].device == values.device
    assert torch.equal(result["routed_experts"], values)
    packed = result["pixel_values"]
    assert packed.tensors[0].dtype == torch.int16
    assert packed.tensors[0].device == values.device
    assert torch.equal(packed.tensors[0], packed_values)
    assert packed.tensors[1] is None


def test_leader_broadcast_int16_uses_two_bytes_per_value(tmp_path: Path) -> None:
    _run_two_ranks(
        partial(_int16_byte_wire_round_trip_body, source_device="cpu"),
        str(tmp_path / "init_byte_wire"),
    )


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.device_count() < 2,
    reason="two CUDA devices are required for NCCL broadcast",
)
@pytest.mark.parametrize("source_device", ["cpu", "cuda"])
def test_leader_broadcast_int16_uses_two_bytes_per_value_nccl(
    tmp_path: Path, source_device: str
) -> None:
    _run_two_ranks(
        partial(_int16_byte_wire_round_trip_body, source_device=source_device),
        str(tmp_path / "init_byte_wire_nccl"),
        backend="nccl",
    )


def test_leader_broadcast_round_trip(tmp_path):
    _run_two_ranks(_round_trip_body, str(tmp_path / "init"))


def test_leader_broadcast_preserves_packed_tensor_deduplication(tmp_path):
    _run_two_ranks(_deduplicated_round_trip_body, str(tmp_path / "init_dedup"))


def test_leader_broadcast_keeps_media_free_packed_key(tmp_path):
    """An all-empty packed field keeps its key on both sides of the broadcast.

    ``to_wire`` answers "is there payload", not "is there a field". Deriving
    the broadcast key set from it made a media-free shard emit a different key
    set than the same shard on the independent-fetch path.
    """
    _run_two_ranks(_all_empty_body, str(tmp_path / "init_empty"))


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.device_count() < 2,
    reason="two CUDA devices are required for NCCL broadcast",
)
def test_leader_broadcast_restores_cpu_packed_tensor_after_nccl(tmp_path):
    _run_two_ranks(
        _nccl_cpu_packed_round_trip_body,
        str(tmp_path / "init_nccl"),
        backend="nccl",
    )


def test_packed_tensor_broadcast_rejects_tensor_header_state():
    packed = _packed(_pixel_rows())
    packed.__dict__["cached_tensor"] = torch.ones(1)

    with pytest.raises(TypeError, match="header must be tensor-free"):
        packed.broadcast_parts()


def test_packed_tensor_broadcast_rejects_oversized_payload():
    packed = PackedTensor([torch.ones(2)], dim_to_pack=0)
    header, shapes, _, _, _ = packed.broadcast_parts()

    with pytest.raises(ValueError, match="shapes describe 2 elements"):
        header.rebuild_from_broadcast_parts(shapes, torch.ones(3))


def test_leader_broadcast_reports_descriptor_error_to_all_ranks(tmp_path):
    results = _collect_two_rank_results(
        _unsupported_type_body, str(tmp_path / "init_error")
    )

    assert results[0][0] == 0
    assert results[0][1].startswith("err: TypeError:")
    assert results[1][0] == 1
    assert results[1][1].startswith("err: RuntimeError:")
    assert all("source_ids" in outcome for _, outcome in results)


def test_packed_wire_broadcast_uses_bounded_chunks(monkeypatch):
    source = torch.arange(10, dtype=torch.float32)
    broadcast_sizes = []

    def leader_broadcast(wire, *, src, group):
        del src, group
        broadcast_sizes.append(wire.numel())

    monkeypatch.setattr(torch.distributed, "broadcast", leader_broadcast)
    result = _broadcast_packed_wire(
        source,
        total_elements=source.numel(),
        dtype=source.dtype,
        src_device="cpu",
        bcast_device="cpu",
        is_leader=True,
        src=0,
        group=object(),
        chunk_bytes=12,
    )

    assert result is None
    assert broadcast_sizes == [3, 3, 3, 1]

    cursor = 0

    def follower_broadcast(wire, *, src, group):
        nonlocal cursor
        del src, group
        wire.copy_(source[cursor : cursor + wire.numel()])
        cursor += wire.numel()

    monkeypatch.setattr(torch.distributed, "broadcast", follower_broadcast)
    received = _broadcast_packed_wire(
        None,
        total_elements=source.numel(),
        dtype=source.dtype,
        src_device="cpu",
        bcast_device="cpu",
        is_leader=False,
        src=0,
        group=object(),
        chunk_bytes=12,
    )

    assert received is not None
    assert torch.equal(received, source)


def test_packed_wire_broadcast_rejects_invalid_inputs():
    with pytest.raises(ValueError, match="total_elements"):
        _broadcast_packed_wire(
            torch.empty(0),
            total_elements=-1,
            dtype=torch.float32,
            src_device="cpu",
            bcast_device="cpu",
            is_leader=True,
            src=0,
            group=object(),
        )
    with pytest.raises(ValueError, match="chunk_bytes"):
        _broadcast_packed_wire(
            torch.empty(0),
            total_elements=0,
            dtype=torch.float32,
            src_device="cpu",
            bcast_device="cpu",
            is_leader=True,
            src=0,
            group=object(),
            chunk_bytes=0,
        )
    with pytest.raises(ValueError, match="must provide a source tensor"):
        _broadcast_packed_wire(
            None,
            total_elements=1,
            dtype=torch.float32,
            src_device="cpu",
            bcast_device="cpu",
            is_leader=True,
            src=0,
            group=object(),
        )
    with pytest.raises(ValueError, match="does not match descriptor"):
        _broadcast_packed_wire(
            torch.zeros(2, dtype=torch.float32),
            total_elements=3,
            dtype=torch.float32,
            src_device="cpu",
            bcast_device="cpu",
            is_leader=True,
            src=0,
            group=object(),
        )
    with pytest.raises(ValueError, match="must be contiguous"):
        _broadcast_packed_wire(
            torch.arange(6, dtype=torch.float32).reshape(2, 3).t(),
            total_elements=6,
            dtype=torch.float32,
            src_device="cpu",
            bcast_device="cpu",
            is_leader=True,
            src=0,
            group=object(),
        )


def test_broadcast_batched_data_dict_packed_tensor_in_process(monkeypatch):
    first = torch.arange(6, dtype=torch.int16).reshape(2, 3)
    second = torch.arange(3, dtype=torch.int16).reshape(1, 3) + 10
    data = BatchedDataDict(
        {
            "pixel_values": PackedTensor(
                [first, None, second],
                dim_to_pack=0,
                _row_offsets=[0, 1, 2, 4],
                _segment_indices=[0, 1, 2, 0],
                _segment_provenance=[b"a", b"b", b"c"],
            ),
            "empty_media": PackedTensor(
                [None, None],
                dim_to_pack=0,
                preprocess_mode="pad_to_max_shape",
            ),
        }
    )

    recorded_objects: list[object] = []
    recorded_chunks: list[torch.Tensor] = []

    monkeypatch.setattr(dist, "get_backend", lambda group: "gloo")
    monkeypatch.setattr(
        "nemo_rl.data_plane.worker_mixin._broadcast_packed_wire",
        partial(_broadcast_packed_wire, chunk_bytes=8),
    )

    def leader_broadcast_object_list(obj_list, *, src, group):
        del src, group
        recorded_objects.append(obj_list[0])

    def leader_broadcast(wire, *, src, group):
        del src, group
        recorded_chunks.append(wire.clone())

    monkeypatch.setattr(dist, "broadcast_object_list", leader_broadcast_object_list)
    monkeypatch.setattr(dist, "broadcast", leader_broadcast)
    leader_out = _broadcast_batched_data_dict(
        data, is_leader=True, src=0, group=object()
    )
    assert leader_out is data
    assert len(recorded_objects) == 1
    assert [chunk.numel() for chunk in recorded_chunks] == [8, 8, 2]

    chunk_iter = iter(recorded_chunks)

    def follower_broadcast_object_list(obj_list, *, src, group):
        del src, group
        obj_list[0] = recorded_objects[0]

    def follower_broadcast(wire, *, src, group):
        del src, group
        wire.copy_(next(chunk_iter))

    monkeypatch.setattr(dist, "broadcast_object_list", follower_broadcast_object_list)
    monkeypatch.setattr(dist, "broadcast", follower_broadcast)
    follower_out = _broadcast_batched_data_dict(
        None, is_leader=False, src=0, group=object()
    )

    packed = follower_out["pixel_values"]
    assert packed._row_offsets == [0, 1, 2, 4]
    assert packed._segment_indices == [0, 1, 2, 0]
    assert packed._segment_provenance == [b"a", b"b", b"c"]
    assert packed.tensors[1] is None
    assert torch.equal(packed.tensors[0], first)
    assert torch.equal(packed.tensors[2], second)

    empty = follower_out["empty_media"]
    assert isinstance(empty, PackedTensor)
    assert empty.logical_segment_counts_by_row() == [0, 0]
    assert empty.as_tensor() is None


def test_get_replica_group_default_is_none():
    """TQWorkerMixin._get_replica_group must default to None.

    The base default lets ``_fetch(fetch_policy="leader_broadcast")``
    fall back to the independent path when no backend override exists
    (Phase 1 / Automodel with TP=CP=PP=1).
    """
    from nemo_rl.data_plane.worker_mixin import TQWorkerMixin

    class _Stub(TQWorkerMixin):
        pass

    assert _Stub()._get_replica_group() is None


def _route_case():
    fragments = {
        "a": RouteFragment(
            torch.arange(12, dtype=torch.int16).reshape(3, 2, 2), 1, b'{"a": 1}'
        ),
        "b": RouteFragment(
            torch.arange(5, dtype=torch.uint8).reshape(5, 1, 1), 2, b"{}"
        ),
        "c": RouteFragment(
            torch.arange(6, dtype=torch.int64).reshape(3, 2, 1), 3, b"{}"
        ),
    }
    plans = [
        SimpleNamespace(spans=[SimpleNamespace(staging_key=k) for k in keys])
        for keys in (["a"], ["b", "c", "not-staged"], ["a", "c"], ["a"])
    ]
    # The last row lost its fetch, as in the per-rollout fallback path.
    return plans, [fragments, fragments, fragments, {}], fragments


def _assert_route_rows(rows, fragments):
    assert [list(row) for row in rows] == [["a"], ["b", "c"], ["a", "c"], []]
    for row in rows:
        for key, got in row.items():
            assert got.routes.dtype == fragments[key].routes.dtype
            assert got.routes.device.type == "cpu"
            assert torch.equal(got.routes, fragments[key].routes)
            assert got.encoding == fragments[key].encoding
            assert got.extras_metadata_json == fragments[key].extras_metadata_json


def test_route_fragments_pack_round_trip():
    plans, fragments_by_row, fragments = _route_case()
    blob, index = _pack_route_fragments(plans, fragments_by_row)

    # Each fragment is stored once; "c" (int64) is padded to an 8-byte offset.
    assert blob.numel() == 24 + 5 + 3 + 48
    _assert_route_rows(_unpack_route_fragments(blob, index), fragments)


def _route_fragments_broadcast_body(rank: int):
    plans, fragments_by_row, fragments = _route_case()
    data = None
    if rank == 0:
        blob, index = _pack_route_fragments(plans, fragments_by_row)
        data = BatchedDataDict({"blob": blob, "index": index})
    out = _broadcast_batched_data_dict(
        data, is_leader=(rank == 0), src=0, group=dist.group.WORLD
    )
    _assert_route_rows(_unpack_route_fragments(out["blob"], out["index"]), fragments)


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.device_count() < 2,
    reason="two CUDA devices are required for NCCL broadcast",
)
def test_route_fragments_survive_nccl_leader_broadcast(tmp_path):
    _run_two_ranks(
        _route_fragments_broadcast_body, str(tmp_path / "init_routes"), backend="nccl"
    )


def _nested_round_trip_body(rank: int, *, source_device: str):
    # A CUDA-sourced field must stay on each rank's own GPU, not the source's.
    device = torch.device("cuda", rank) if source_device == "cuda" else "cpu"
    rows = [3, 1, 4]
    expected = {
        "input_ids": torch.nested.as_nested_tensor(
            [torch.arange(n) + 10 * i for i, n in enumerate(rows)],
            layout=torch.jagged,
            device=device,
        ),
        "routes_like": torch.nested.as_nested_tensor(
            [torch.full((n, 2), -i, dtype=torch.int16) for i, n in enumerate(rows)],
            layout=torch.jagged,
            device=device,
        ),
        "hidden": torch.nested.as_nested_tensor(
            [
                torch.randn(n, 3, generator=torch.Generator().manual_seed(n))
                for n in rows
            ],
            layout=torch.jagged,
            device=device,
        ),
        "input_lengths": torch.tensor(rows, device=device),
    }
    data = BatchedDataDict(dict(expected)) if rank == 0 else None
    out = _broadcast_batched_data_dict(
        data, is_leader=(rank == 0), src=0, group=dist.group.WORLD
    )
    for key, value in expected.items():
        got = out[key]
        assert got.device == value.device, key
        if rank == 0:
            assert got is value, key
        if value.is_nested:
            assert got.is_nested and got.layout == value.layout, key
            for got_row, row in zip(got.unbind(), value.unbind()):
                assert torch.equal(got_row.cpu(), row.cpu()), key
        else:
            assert torch.equal(got.cpu(), value.cpu()), key


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.device_count() < 2,
    reason="two CUDA devices are required for NCCL broadcast",
)
@pytest.mark.parametrize("source_device", ["cpu", "cuda"])
def test_nested_tensors_survive_nccl_leader_broadcast(tmp_path, source_device):
    _run_two_ranks(
        partial(_nested_round_trip_body, source_device=source_device),
        str(tmp_path / "init_nested"),
        backend="nccl",
    )
