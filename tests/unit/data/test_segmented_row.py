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

import copy
import pickle

import pytest
import ray.cloudpickle as cloudpickle
import torch

from nemo_rl.data.llm_message_utils import (
    batched_message_log_to_flat_message,
    message_log_to_flat_messages,
)
from nemo_rl.data.segmented_row import (
    SegmentedRow,
    is_segmented_row_list,
    pad_segmented_rows,
)
from nemo_rl.data_plane.codec import pad_batch, pad_field
from nemo_rl.data_plane.schema import MICROBATCH_PADDED_FIELDS, ROUTED_EXPERTS_FIELD
from nemo_rl.distributed.batched_data_dict import BatchedDataDict
from nemo_rl.models.automodel.data import check_sequence_dim
from nemo_rl.utils.multimodal_payload_metrics import protocol5_serialized_nbytes


def _make_route_tensor(length: int, offset: int, layers: int = 2, topk: int = 2):
    return (torch.arange(length * layers * topk, dtype=torch.int16) + offset).reshape(
        length, layers, topk
    )


def test_segmented_row_references_segments_without_copying():
    seg_prompt = _make_route_tensor(4, offset=0)
    seg_resp = _make_route_tensor(3, offset=100)
    row = SegmentedRow.from_segments([seg_prompt, seg_resp], key=ROUTED_EXPERTS_FIELD)

    assert len(row) == 7
    assert row.dtype == torch.int16
    assert row.device == torch.device("cpu")
    assert row.trailing_shape == (2, 2)
    assert row.segments[0] is seg_prompt
    assert row.segments[1] is seg_resp
    assert row.segments[0].data_ptr() == seg_prompt.data_ptr()
    assert torch.equal(
        pad_segmented_rows([row], -1, len(row))[0],
        torch.cat([seg_prompt, seg_resp], dim=0),
    )


def test_segmented_row_validation_errors():
    with pytest.raises(ValueError, match="at least one tensor"):
        SegmentedRow.from_segments([])

    with pytest.raises(TypeError, match="torch.Tensor"):
        SegmentedRow.from_segments(["not-a-tensor"])  # type: ignore[list-item]

    with pytest.raises(ValueError, match="at least one dimension"):
        SegmentedRow.from_segments([torch.tensor(1)])

    with pytest.raises(RuntimeError, match="same number of dimensions"):
        SegmentedRow.from_segments(
            [
                torch.zeros(2, 2, 2, dtype=torch.int16),
                torch.zeros(2, 2, dtype=torch.int16),
            ],
            key=ROUTED_EXPERTS_FIELD,
        )

    with pytest.raises(RuntimeError, match="matching trailing shapes"):
        SegmentedRow.from_segments(
            [
                torch.zeros(2, 2, 2, dtype=torch.int16),
                torch.zeros(2, 3, 2, dtype=torch.int16),
            ],
            key=ROUTED_EXPERTS_FIELD,
        )

    with pytest.raises(RuntimeError, match="consistent types"):
        SegmentedRow.from_segments(
            [
                torch.zeros(2, 2, 2, dtype=torch.int16),
                torch.zeros(2, 2, 2, dtype=torch.int32),
            ],
        )


def test_message_log_to_flat_messages_segmented_keys_zero_copy():
    prompt_routes = _make_route_tensor(5, offset=0)
    resp_routes = _make_route_tensor(3, offset=50)
    message_log = [
        {
            "role": "user",
            "token_ids": torch.tensor([1, 2, 3, 4, 5]),
            ROUTED_EXPERTS_FIELD: prompt_routes,
        },
        {
            "role": "assistant",
            "token_ids": torch.tensor([6, 7, 8]),
            ROUTED_EXPERTS_FIELD: resp_routes,
        },
    ]

    flat = message_log_to_flat_messages(
        message_log, segmented_keys=MICROBATCH_PADDED_FIELDS
    )

    assert isinstance(flat["token_ids"], torch.Tensor)
    assert torch.equal(flat["token_ids"], torch.tensor([1, 2, 3, 4, 5, 6, 7, 8]))
    row = flat[ROUTED_EXPERTS_FIELD]
    assert isinstance(row, SegmentedRow)
    assert row.segments[0] is prompt_routes
    assert row.segments[1] is resp_routes
    assert len(row) == 8


def test_batched_message_log_segmented_keys_shared_prompt_and_missing_row():
    shared_prompt = _make_route_tensor(64, offset=0, layers=4, topk=4)
    resp_a = _make_route_tensor(3, offset=1000, layers=4, topk=4)
    resp_b = _make_route_tensor(5, offset=2000, layers=4, topk=4)

    batch_logs = [
        [
            {
                "role": "user",
                "token_ids": torch.ones(64, dtype=torch.long),
                ROUTED_EXPERTS_FIELD: shared_prompt,
            },
            {
                "role": "assistant",
                "token_ids": torch.ones(3, dtype=torch.long),
                ROUTED_EXPERTS_FIELD: resp_a,
            },
        ],
        [
            {
                "role": "user",
                "token_ids": torch.ones(64, dtype=torch.long),
                ROUTED_EXPERTS_FIELD: shared_prompt,
            },
            {
                "role": "assistant",
                "token_ids": torch.ones(5, dtype=torch.long),
                ROUTED_EXPERTS_FIELD: resp_b,
            },
        ],
        [
            {"role": "user", "token_ids": torch.ones(4, dtype=torch.long)},
        ],
    ]

    flat, input_lengths = batched_message_log_to_flat_message(
        batch_logs,
        pad_value_dict={"token_ids": 0},
        make_sequence_length_divisible_by=8,
        segmented_keys=MICROBATCH_PADDED_FIELDS,
    )

    assert input_lengths.tolist() == [67, 69, 4]
    assert flat["token_ids"].shape == (3, 72)

    rows = flat[ROUTED_EXPERTS_FIELD]
    assert is_segmented_row_list(rows)
    assert len(rows) == 3
    assert rows[0].segments[0] is shared_prompt
    assert rows[1].segments[0] is shared_prompt
    assert len(rows[2]) == 0

    # Shared prompt segment is serialized only once across sibling rows.
    single_prompt_bytes = shared_prompt.numel() * shared_prompt.element_size()
    wire_bytes = protocol5_serialized_nbytes(rows[:2])
    assert wire_bytes < 2 * single_prompt_bytes

    # Round-trip through pickle & cloudpickle preserves sharing and values.
    for dumps, loads in (
        (pickle.dumps, pickle.loads),
        (lambda x: cloudpickle.dumps(x, protocol=5), cloudpickle.loads),
    ):
        restored = loads(dumps(rows))
        assert restored[0].segments[0] is restored[1].segments[0]
        assert torch.equal(
            pad_field(ROUTED_EXPERTS_FIELD, restored, -1, 72),
            pad_field(ROUTED_EXPERTS_FIELD, rows, -1, 72),
        )

    # deepcopy keeps immutable SegmentedRow references shared.
    copied = copy.deepcopy(rows)
    assert copied[0] is rows[0]
    assert copied[0].segments[0] is shared_prompt


def test_pad_field_matches_dense_and_nested_routes():
    lengths = [5, 2, 7, 3]
    width = 8
    segments_per_row = [
        [_make_route_tensor(2, 100 * i), _make_route_tensor(n - 2, 100 * i + 20)]
        if n > 2
        else [_make_route_tensor(n, 100 * i)]
        for i, n in enumerate(lengths)
    ]
    seg_rows = [
        SegmentedRow.from_segments(segs, key=ROUTED_EXPERTS_FIELD)
        for segs in segments_per_row
    ]
    nested = torch.nested.as_nested_tensor(
        [torch.cat(segs, dim=0) for segs in segments_per_row], layout=torch.jagged
    )

    got_seg = pad_field(ROUTED_EXPERTS_FIELD, seg_rows, -1, width)
    got_nested = pad_field(ROUTED_EXPERTS_FIELD, nested, -1, width)
    assert torch.equal(got_seg, got_nested)
    assert got_seg.shape == (4, width, 2, 2)
    assert got_seg.dtype == torch.int16

    # pad_batch materializes SegmentedRow lists unless skipped.
    batch = BatchedDataDict({"routed_experts": list(seg_rows)})
    skipped = pad_batch(
        batch, {ROUTED_EXPERTS_FIELD: -1}, width, skip=MICROBATCH_PADDED_FIELDS
    )
    assert is_segmented_row_list(skipped[ROUTED_EXPERTS_FIELD])
    padded = pad_batch(batch, {ROUTED_EXPERTS_FIELD: -1}, width)
    assert torch.equal(padded[ROUTED_EXPERTS_FIELD], got_nested)


def _segmented_and_dense_batches() -> tuple[BatchedDataDict, BatchedDataDict]:
    lengths = [5, 2, 7, 3, 6, 1]
    width = 8
    prompt_shared = _make_route_tensor(1, offset=900)
    seg_rows = []
    dense = torch.full((len(lengths), width, 2, 2), -1, dtype=torch.int16)
    for i, n in enumerate(lengths):
        segs = (
            [prompt_shared, _make_route_tensor(n - 1, offset=100 * i)]
            if n > 1
            else [prompt_shared]
        )
        row = SegmentedRow.from_segments(segs, key=ROUTED_EXPERTS_FIELD)
        seg_rows.append(row)
        if row.segments:
            dense[i, :n] = torch.cat(row.segments, dim=0)

    base = {
        "input_ids": torch.arange(len(lengths) * width).reshape(len(lengths), width),
        "input_lengths": torch.tensor(lengths, dtype=torch.int32),
    }
    return (
        BatchedDataDict({**base, ROUTED_EXPERTS_FIELD: seg_rows}),
        BatchedDataDict({**base, ROUTED_EXPERTS_FIELD: dense}),
    )


@pytest.mark.parametrize(
    "transform",
    [
        lambda b: b.slice(1, 4),
        lambda b: b.select_indices([4, 0, 2]),
        lambda b: b.select_indices(torch.tensor([5, 1, 3])),
        lambda b: b.chunk(rank=1, chunks=2),
        lambda b: (b.reorder_data([5, 3, 1, 0, 2, 4]), b)[1],
        lambda b: b.shard_by_batch_size(shards=2)[1],
        lambda b: b.shard_by_batch_size(
            shards=2,
            dynamic_batching_args={
                "max_tokens_per_microbatch": 16,
                "sequence_length_round": 2,
                "input_key": "input_ids",
                "input_lengths_key": "input_lengths",
            },
        )[0][0],
        lambda b: b.shard_by_batch_size(
            shards=1,
            sequence_packing_args={
                "max_tokens_per_microbatch": 12,
                "input_key": "input_ids",
                "input_lengths_key": "input_lengths",
                "algorithm": "modified_first_fit_decreasing",
                "sequence_length_pad_multiple": 1,
            },
        )[0][0],
    ],
    ids=[
        "slice",
        "select_indices_list",
        "select_indices_tensor",
        "chunk",
        "reorder_data",
        "shard_fixed",
        "shard_dynamic",
        "shard_seqpack",
    ],
)
def test_segmented_routes_match_dense_routes_through_batched_data_dict_ops(transform):
    seg_batch, dense_batch = _segmented_and_dense_batches()
    got = transform(seg_batch)
    expected = transform(dense_batch)

    assert torch.equal(got["input_ids"], expected["input_ids"])
    assert is_segmented_row_list(got[ROUTED_EXPERTS_FIELD])
    assert got.get_multimodal_dict(as_tensors=False) == {}
    assert check_sequence_dim(got) == (1, got["input_ids"].shape[1])

    padded = pad_field(
        ROUTED_EXPERTS_FIELD,
        got[ROUTED_EXPERTS_FIELD],
        -1,
        got["input_ids"].shape[1],
    )
    assert torch.equal(padded, expected[ROUTED_EXPERTS_FIELD])


def test_segmented_routes_microbatch_iterators_pad_per_microbatch():
    seg_batch, dense_batch = _segmented_and_dense_batches()
    # Dynamic batching narrows input_ids per microbatch; pad_field pads only to that microbatch's width.
    seg_shards, _ = seg_batch.shard_by_batch_size(
        shards=1,
        dynamic_batching_args={
            "max_tokens_per_microbatch": 12,
            "sequence_length_round": 2,
            "input_key": "input_ids",
            "input_lengths_key": "input_lengths",
        },
    )
    dense_shards, _ = dense_batch.shard_by_batch_size(
        shards=1,
        dynamic_batching_args={
            "max_tokens_per_microbatch": 12,
            "sequence_length_round": 2,
            "input_key": "input_ids",
            "input_lengths_key": "input_lengths",
        },
    )

    for seg_mb, dense_mb in zip(
        seg_shards[0].make_microbatch_iterator_with_dynamic_shapes(),
        dense_shards[0].make_microbatch_iterator_with_dynamic_shapes(),
        strict=True,
    ):
        assert is_segmented_row_list(seg_mb[ROUTED_EXPERTS_FIELD])
        padded = pad_field(
            ROUTED_EXPERTS_FIELD,
            seg_mb[ROUTED_EXPERTS_FIELD],
            -1,
            seg_mb["input_ids"].shape[1],
        )
        assert padded.shape == dense_mb[ROUTED_EXPERTS_FIELD].shape
        assert torch.equal(padded, dense_mb[ROUTED_EXPERTS_FIELD])

    # Empty list handling
    empty = pad_segmented_rows([], -1, 8)
    assert empty.shape == (0, 8)
