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
"""Tests for the rollout first-write helper and the meta-only sharder.

After the sync 1-hop refactor, ``fan_out_per_rank_metas`` was retired in
favor of:

  * ``kv_first_write`` — single flat ``put_samples`` of every tensor
    field in the rollout output (multimodal extras ride along).
  * ``shard_meta_for_dp`` — pure key-list split per DP rank, no I/O.

These tests lock in the schema-extensibility behavior (multimodal
fields propagate) and the meta-sharding contract (no key minting,
identity preserved across shards).
"""

from __future__ import annotations

from copy import deepcopy

import pytest
import torch

from nemo_rl.data_plane import KVBatchMeta
from nemo_rl.data_plane.adapters.noop import NoOpDataPlaneClient
from nemo_rl.data_plane.column_io import kv_first_write, read_columns
from nemo_rl.data_plane.preshard import shard_meta_for_dp, validate_dynamic_batch_plan
from nemo_rl.data_plane.schema import DP_TRAIN_FIELDS
from nemo_rl.data_plane.worker_mixin import TQWorkerMixin
from nemo_rl.distributed.batched_data_dict import BatchedDataDict

from ._rollout_shapes import (
    keys_from_uids,
    make_rollout_batch,
    register_train_partition,
)


def _final_batch(n_samples: int = 4, *, with_extras: bool = False) -> BatchedDataDict:
    d: BatchedDataDict = BatchedDataDict()
    d["input_ids"] = torch.zeros((n_samples, 8), dtype=torch.long)
    d["input_lengths"] = torch.tensor([8] * n_samples, dtype=torch.long)
    d["token_mask"] = torch.ones((n_samples, 8), dtype=torch.long)
    d["sample_mask"] = torch.ones((n_samples,), dtype=torch.long)
    d["generation_logprobs"] = torch.zeros((n_samples, 8), dtype=torch.float32)
    if with_extras:
        d["pixel_values"] = torch.zeros((n_samples, 3, 4, 4), dtype=torch.float32)
    return d


# ── kv_first_write schema extensibility ────────────────────────────────


def test_kv_first_write_writes_seed_fields():
    client = NoOpDataPlaneClient()
    register_train_partition(client, num_samples=4)
    fb = _final_batch(4)
    uids = [f"u{i}" for i in range(4)]
    meta = kv_first_write(
        fb, sample_ids=keys_from_uids(uids), dp_client=client, partition_id="train"
    )
    # Every tensor field in the input lands in TQ under f"{uid}_g0".
    assert meta.sample_ids == [f"u{i}_g0" for i in range(4)]
    fetched = client.get_samples(
        sample_ids=meta.sample_ids,
        partition_id="train",
        select_fields=["input_ids", "input_lengths", "token_mask", "sample_mask"],
    )
    assert fetched["input_ids"].shape == (4, 8)


def test_kv_first_write_carries_multimodal_extras():
    """VLM extras (pixel_values) ride along with no schema declaration."""
    client = NoOpDataPlaneClient()
    register_train_partition(client, num_samples=4)
    fb = _final_batch(4, with_extras=True)
    uids = [f"u{i}" for i in range(4)]
    meta = kv_first_write(
        fb, sample_ids=keys_from_uids(uids), dp_client=client, partition_id="train"
    )
    assert "pixel_values" in (meta.fields or [])
    fetched = client.get_samples(
        sample_ids=meta.sample_ids,
        partition_id="train",
        select_fields=["pixel_values"],
    )
    assert fetched["pixel_values"].shape == (4, 3, 4, 4)


def test_kv_first_write_keys_match_uids_x_ngen():
    """Keys round-trip: caller mints ``f"{uid}_g{i}"``, helper preserves them
    in ``meta.sample_ids`` byte-for-byte."""
    client = NoOpDataPlaneClient()
    register_train_partition(client, num_samples=6)
    fb = _final_batch(6)  # 3 prompts × 2 generations
    uids = ["a", "b", "c"]
    keys = keys_from_uids(uids, n_gen=2)
    meta = kv_first_write(fb, sample_ids=keys, dp_client=client, partition_id="train")
    assert meta.sample_ids == ["a_g0", "a_g1", "b_g0", "b_g1", "c_g0", "c_g1"]


# ── shard_meta_for_dp invariants ──────────────────────────────────────


def _meta(n: int) -> KVBatchMeta:
    return KVBatchMeta(
        partition_id="train",
        task_name="train",
        sample_ids=[f"k{i}" for i in range(n)],
        fields=list(DP_TRAIN_FIELDS),
        sequence_lengths=[10 + i for i in range(n)],
        extra_info={},
    )


def test_shard_meta_for_dp_partitions_keys_disjointly():
    n, dp = 8, 4
    metas, _ = shard_meta_for_dp(_meta(n), dp_world=dp, batch_size=n)
    assert len(metas) == dp
    flat = [k for m in metas for k in m.sample_ids]
    assert sorted(flat) == sorted(_meta(n).sample_ids)  # same set, no dups, no minting


def test_shard_meta_for_dp_preserves_partition_id():
    metas, _ = shard_meta_for_dp(_meta(4), dp_world=2, batch_size=4)
    assert all(m.partition_id == "train" for m in metas)


def test_shard_meta_for_dp_preserves_tag_row_identity():
    meta = _meta(8)
    meta.tags = [{"row": sample_id} for sample_id in meta.sample_ids]

    metas, _ = shard_meta_for_dp(meta, dp_world=4, batch_size=8)

    for shard in metas:
        assert shard.tags is not None
        assert [tag["row"] for tag in shard.tags] == shard.sample_ids


def test_shard_meta_for_dp_permutes_tags_with_sample_ids():
    """Tags must ride each sample, not each position.

    ``tags`` carries the per-row multimodal shapes. Sharding sorts by sequence
    length, so a tags list left un-permuted would pair one sample's pixel bytes
    with another sample's shapes — and ``from_wire`` would reshape into it
    silently instead of raising.
    """
    n, dp = 8, 4
    meta = _meta(n)
    # Tag each sample with its own id so a mispairing is directly visible.
    meta.tags = [{"owner": sid} for sid in meta.sample_ids]

    metas, _ = shard_meta_for_dp(meta, dp_world=dp, batch_size=n)

    for shard in metas:
        assert shard.tags is not None
        assert len(shard.tags) == len(shard.sample_ids)
        for sid, tag in zip(shard.sample_ids, shard.tags):
            assert tag["owner"] == sid


def test_shard_meta_for_dp_leaves_tags_none_when_absent():
    """Text-only runs write no tags; sharding must not invent an empty list."""
    metas, _ = shard_meta_for_dp(_meta(4), dp_world=2, batch_size=4)
    assert all(m.tags is None for m in metas)


def test_shard_meta_for_dp_unsorted_round_trip():
    """unsorted_indices must reconstruct the input order from DP-rank concat."""
    n, dp = 8, 4
    metas, unsorted = shard_meta_for_dp(_meta(n), dp_world=dp, batch_size=n)
    if unsorted is None:
        # No reorder happened — DP-rank concat IS the original order.
        return
    # Build a tensor whose row i is i; permute via dispatch order; reorder back.
    flat = [k for m in metas for k in m.sample_ids]
    aggregated = torch.tensor([_meta(n).sample_ids.index(k) for k in flat])
    restored = aggregated[torch.tensor(unsorted)]
    assert restored.tolist() == list(range(n))


@pytest.mark.parametrize(
    "lengths,budget",
    [([8] * 6, 16), ([3, 4, 7, 8, 11, 12], 16), ([1, 1, 1, 1, 15, 16], 16)],
)
def test_dynamic_plan_preserves_identity_and_padded_budget(lengths, budget):
    meta = _meta(len(lengths))
    meta.sequence_lengths = lengths[::-1]
    meta.tags = [{"owner": sample_id} for sample_id in meta.sample_ids]
    args = {
        "input_key": "input_ids",
        "input_lengths_key": "input_lengths",
        "sequence_length_round": 4,
        "max_tokens_per_microbatch": budget,
    }
    metas, inverse = shard_meta_for_dp(meta, dp_world=2, dynamic_batching_args=args)
    flat_ids = [sample_id for shard in metas for sample_id in shard.sample_ids]
    assert sorted(flat_ids) == sorted(meta.sample_ids)
    assert [flat_ids[position] for position in inverse] == meta.sample_ids
    assert metas[0].extra_info == metas[1].extra_info
    for shard in metas:
        assert [tag["owner"] for tag in shard.tags] == shard.sample_ids
        assert shard.sequence_lengths == [
            meta.sequence_lengths[meta.sample_ids.index(sample_id)]
            for sample_id in shard.sample_ids
        ]
        intervals = shard.extra_info["micro_batch_indices"][0]
        widths = shard.extra_info["micro_batch_lengths"][0]
        assert [row for start, end in intervals for row in range(start, end)] == list(
            range(3)
        )
        for (start, end), width in zip(intervals, widths, strict=True):
            assert (end - start) * width <= budget
            assert width % 4 == 0
            assert width >= max(shard.sequence_lengths[start:end])


@pytest.mark.parametrize("length", [0, -1, 17, 18])
def test_dynamic_plan_rejects_invalid_or_oversized_sample(length):
    meta = _meta(2)
    meta.sequence_lengths = [1, length]
    with pytest.raises(ValueError, match="positive|exceeds"):
        shard_meta_for_dp(
            meta,
            dp_world=2,
            dynamic_batching_args={
                "input_key": "input_ids",
                "input_lengths_key": "input_lengths",
                "sequence_length_round": 4,
                "max_tokens_per_microbatch": 18,
            },
        )


@pytest.mark.parametrize(
    "indices,widths,error",
    [
        (None, [[8, 12]], "complete"),
        ([[[0, 2], [2, 3]]], None, "complete"),
        ([[[0, 2], [2, 3]]], [[8]], "match"),
        ([[[0, 2], [1, 3]]], [[8, 12]], "contiguously"),
        ([[[0, 1], [2, 3]]], [[8, 12]], "contiguously"),
        ([[[0, 2]]], [[8]], "every row"),
        ([[[0, 0], [0, 3]]], [[8, 12]], "contiguously"),
        ([[[0, 4]]], [[12]], "contiguously"),
        ([[[0, 2], [2, 3]]], [[4, 12]], "truncate"),
        ([[[0, 2], [2, 3]]], [[7, 12]], "sequence_length_round"),
        ([[[0, 3]]], [[12]], "exceeds"),
    ],
)
def test_dynamic_plan_validation_rejects_corruption(indices, widths, error):
    with pytest.raises(ValueError, match=error):
        validate_dynamic_batch_plan(
            [3, 7, 11],
            indices,
            widths,
            rows_per_batch=3,
            sequence_length_round=4,
            max_tokens_per_microbatch=16,
        )


def test_dynamic_plan_validated_before_driver_returns(monkeypatch):
    original = BatchedDataDict.shard_by_batch_size

    def corrupt_plan(data, *args, **kwargs):
        shards, order = original(data, *args, **kwargs)
        shards[-1].micro_batch_indices = [[[0, 1]]]
        shards[-1].micro_batch_lengths = [[16]]
        return shards, order

    monkeypatch.setattr(BatchedDataDict, "shard_by_batch_size", corrupt_plan)
    with pytest.raises(ValueError, match="every row"):
        shard_meta_for_dp(
            _meta(4),
            dp_world=2,
            dynamic_batching_args={
                "input_key": "input_ids",
                "input_lengths_key": "input_lengths",
                "sequence_length_round": 4,
                "max_tokens_per_microbatch": 32,
            },
        )


def test_dynamic_rank_schedules_must_match(monkeypatch):
    original = BatchedDataDict.shard_by_batch_size

    def desynchronize(data, *args, **kwargs):
        shards, order = original(data, *args, **kwargs)
        shards[-1].micro_batch_lengths = [[32]]
        return shards, order

    monkeypatch.setattr(BatchedDataDict, "shard_by_batch_size", desynchronize)
    with pytest.raises(ValueError, match="schedules must agree"):
        shard_meta_for_dp(
            _meta(4),
            dp_world=2,
            dynamic_batching_args={
                "input_key": "input_ids",
                "input_lengths_key": "input_lengths",
                "sequence_length_round": 4,
                "max_tokens_per_microbatch": 64,
            },
        )


def test_dynamic_plan_replaces_stale_metadata_without_crossing_batches():
    meta = _meta(12)
    meta.sequence_lengths = [3, 4, 7, 8, 11, 12] * 2
    meta.extra_info = {
        "micro_batch_indices": [[[0, 12]]],
        "micro_batch_lengths": [[1]],
        "elem_counts_per_gb": [12],
    }
    original = deepcopy(meta.extra_info)
    metas, _ = shard_meta_for_dp(
        meta,
        dp_world=2,
        batch_size=6,
        dynamic_batching_args={
            "input_key": "input_ids",
            "input_lengths_key": "input_lengths",
            "sequence_length_round": 4,
            "max_tokens_per_microbatch": 16,
        },
    )
    assert meta.extra_info == original
    for shard in metas:
        assert shard.extra_info["micro_batch_indices"] == [[[0, 2], [2, 3]]] * 2
        assert shard.extra_info["micro_batch_lengths"] == [[8, 12]] * 2
        assert "elem_counts_per_gb" not in shard.extra_info
        assert all(int(sample_id[1:]) < 6 for sample_id in shard.sample_ids[:3])
        assert all(int(sample_id[1:]) >= 6 for sample_id in shard.sample_ids[3:])


@pytest.mark.parametrize(
    "missing", ["micro_batch_indices", "micro_batch_lengths", "both"]
)
@pytest.mark.parametrize(
    "entrypoint",
    [
        "train_microbatch_presharded",
        "get_logprobs_presharded",
        "get_reference_policy_logprobs_presharded",
    ],
)
def test_dynamic_workers_require_driver_plan(monkeypatch, missing, entrypoint):
    worker = TQWorkerMixin()
    worker.cfg = {"dynamic_batching": {"enabled": True}}
    meta = _meta(2)
    meta.extra_info = {"micro_batch_indices": [[[0, 2]]], "micro_batch_lengths": [[16]]}
    if missing == "both":
        meta.extra_info.clear()
    else:
        meta.extra_info.pop(missing)
    monkeypatch.setattr(worker, "_fetch", lambda meta: _final_batch(2))

    def no_local_planning(*args):
        pytest.fail("SC dynamic dispatch must never invoke local planning")

    monkeypatch.setattr(worker, "_apply_packing_prep_with_order", no_local_planning)
    with pytest.raises(RuntimeError, match="requires driver-provided"):
        getattr(worker, entrypoint)(meta)


# ── meta utility helpers ──────────────────────────────────────────────


def test_kvbatchmeta_subset_filters_keys_and_seqlens():
    m = _meta(6)
    sub = m.subset([1, 3, 5])
    assert sub.sample_ids == ["k1", "k3", "k5"]
    assert sub.sequence_lengths == [11, 13, 15]
    assert sub.partition_id == m.partition_id


def test_kvbatchmeta_concat_joins_keys_and_seqlens():
    m1 = _meta(3)
    m2 = _meta(6).subset([3, 4, 5])
    j = m1.concat(m2)
    assert j.sample_ids == ["k0", "k1", "k2", "k3", "k4", "k5"]
    assert j.sequence_lengths == [10, 11, 12, 13, 14, 15]


def test_kvbatchmeta_slice_takes_range():
    m = _meta(5)
    s = m.slice(1, 4)
    assert s.sample_ids == ["k1", "k2", "k3"]
    assert s.sequence_lengths == [11, 12, 13]


def test_kvbatchmeta_concat_rejects_partition_mismatch():
    import pytest

    m1 = _meta(2)
    m2 = KVBatchMeta(
        partition_id="other",
        task_name="train",
        sample_ids=["x", "y"],
        fields=None,
        sequence_lengths=[1, 2],
    )
    with pytest.raises(ValueError, match=r"partition_ids must match"):
        m1.concat(m2)


# ── Realistic multimodal extras via the rollout-shapes helper ──


def test_kv_first_write_realistic_multimodal_round_trip() -> None:
    """VLM extras (pixel_values bf16, image_grid_thw int64) flow through
    the wire as flat top-level fields and come back intact."""

    n = 4
    batch = make_rollout_batch(n=n, max_seqlen=64, multimodal=True, seed=33)
    client = NoOpDataPlaneClient()
    client.register_partition(
        partition_id="train",
        fields=[
            "input_ids",
            "input_lengths",
            "sample_mask",
            "pixel_values",
            "image_grid_thw",
        ],
        num_samples=n,
        consumer_tasks=["train"],
    )
    final = BatchedDataDict(
        {
            "input_ids": batch["input_ids"],
            "input_lengths": batch["input_lengths"],
            "sample_mask": batch["sample_mask"],
            "pixel_values": batch["pixel_values"],
            "image_grid_thw": batch["image_grid_thw"],
        }
    )
    meta = kv_first_write(
        final,
        sample_ids=[f"u{i}" for i in range(n)],
        dp_client=client,
        partition_id="train",
    )
    out = read_columns(client, meta, select_fields=["pixel_values", "image_grid_thw"])
    # bf16 pixel_values + int64 image_grid_thw survive the wire intact.
    assert out["pixel_values"].dtype == torch.bfloat16
    assert out["image_grid_thw"].dtype == torch.long
    assert out["pixel_values"].shape[0] == n
