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
"""Shared-prefix packing on the driver, through ``shard_meta_for_dp``.

With ``shared_prefix_halo`` in the packing arguments and the two prompt tags on
every row, each rank gets one held count per row in ``extra_info["shared_prefix"]``.
The held count is the number of leading prompt tokens that the row leaves to the
holder row of its prompt, which is the first row of the microbatch with that prompt.
"""

from collections.abc import Iterator
from dataclasses import replace
from typing import Any

import pytest
import torch

from nemo_rl.data_plane import KVBatchMeta
from nemo_rl.data_plane.preshard import shard_meta_for_dp
from nemo_rl.data_plane.schema import (
    ELEM_COUNTS_PER_GB,
    GLOBAL_FORWARD_PAD_SEQLEN,
    MICRO_BATCH_INDICES,
    MICRO_BATCH_LENGTHS,
    PROMPT_DIGEST_TAG,
    PROMPT_LENGTH_TAG,
    SHARED_PREFIX,
)
from nemo_rl.data_plane.worker_mixin import TQWorkerMixin
from nemo_rl.distributed.batched_data_dict import BatchedDataDict
from tests.unit.models.policy.test_policy_validation import (
    construct_policy_with_mocks,
    create_megatron_config,
)
from tests.unit.models.policy.test_split_api_wrappers import _make_tq_policy

_PACKING_ARGS: dict[str, Any] = {
    "algorithm": "modified_first_fit_decreasing",
    "sequence_length_pad_multiple": 1,
    "input_key": "input_ids",
    "input_lengths_key": "input_lengths",
    "max_tokens_per_microbatch": 256,
}
_PAD_SEQLEN = 128
# One (prompt digest, prompt length, row length) triple per row.
_Rows = list[tuple[int, int, int]]


def _meta(rows: _Rows) -> KVBatchMeta:
    """A batch whose row ``i`` has sample id ``row{i}`` and repeats it in a tag."""
    sample_ids = [f"row{row}" for row in range(len(rows))]
    return KVBatchMeta(
        partition_id="rollout_data",
        task_name="train",
        sample_ids=sample_ids,
        fields=["input_ids"],
        sequence_lengths=[length for _, _, length in rows],
        extra_info={GLOBAL_FORWARD_PAD_SEQLEN: _PAD_SEQLEN},
        tags=[
            {PROMPT_LENGTH_TAG: prompt_length, PROMPT_DIGEST_TAG: digest, "id": name}
            for name, (digest, prompt_length, _) in zip(sample_ids, rows, strict=True)
        ],
    )


def _grouped_rows(num_prompts: int, rows_per_prompt: int) -> _Rows:
    """Rows of ``num_prompts`` prompts, interleaved so that no prompt is contiguous."""
    return [
        (prompt, 20 + 5 * prompt, 30 + 6 * prompt + 7 * row)
        for row in range(rows_per_prompt)
        for prompt in range(num_prompts)
    ]


def _shard(
    meta: KVBatchMeta,
    dp_world: int,
    *,
    batch_size: int | None = None,
    **packing_args: Any,
) -> list[KVBatchMeta]:
    return shard_meta_for_dp(
        meta,
        dp_world=dp_world,
        batch_size=batch_size,
        sequence_packing_args={
            **_PACKING_ARGS,
            "shared_prefix_halo": 1,
            **packing_args,
        },
    )


def _forwards(shard: KVBatchMeta) -> Iterator[tuple[int, list[int], list[int], int]]:
    """Each forward of a rank as its worker sees it.

    Yields:
        The global batch, the rows, their held counts and the packed length.
    """
    rows = [int(sample_id.removeprefix("row")) for sample_id in shard.sample_ids]
    data = BatchedDataDict({"row": torch.tensor(rows)})
    data, _ = TQWorkerMixin()._attach_or_repack_with_order(data, shard)
    for global_batch in range(len(shard.extra_info[ELEM_COUNTS_PER_GB])):
        batch = data.get_batch(global_batch)
        for microbatch, length in zip(
            batch.make_microbatch_iterator_for_packable_sequences(),
            batch.micro_batch_lengths[0],
            strict=True,
        ):
            yield (
                global_batch,
                microbatch["row"].tolist(),
                microbatch[SHARED_PREFIX].tolist(),
                length,
            )


def _assert_packed_without_sharing(
    shards: list[KVBatchMeta], meta: KVBatchMeta
) -> None:
    """The shards equal what ordinary sequence packing gives for the same rows."""
    expected = shard_meta_for_dp(
        replace(meta, tags=None),
        dp_world=len(shards),
        sequence_packing_args=dict(_PACKING_ARGS),
    )
    for shard, ordinary in zip(shards, expected, strict=True):
        assert SHARED_PREFIX not in shard.extra_info
        assert shard.sample_ids == ordinary.sample_ids
        assert shard.extra_info == ordinary.extra_info


@pytest.mark.parametrize(
    "dp_world, halo, batch_size",
    [(1, 1, None), (2, 3, None), (4, 1, None), (2, 1, 16), (4, 3, 16)],
)
def test_each_rank_gets_the_held_count_of_its_rows(
    dp_world: int, halo: int, batch_size: int | None
) -> None:
    # Two rows of each of eight prompts, then the same 16 rows in the opposite order.
    table = _grouped_rows(8, 2) + _grouped_rows(8, 2)[::-1]
    meta = _meta(table)

    shards = _shard(
        meta,
        dp_world,
        batch_size=batch_size,
        shared_prefix_halo=halo,
        sequence_length_pad_multiple=8,
    )

    assert len(shards) == dp_world
    visited: list[int] = []
    dependent_rows = 0
    for shard in shards:
        assert set(shard.extra_info) == {
            GLOBAL_FORWARD_PAD_SEQLEN,
            MICRO_BATCH_INDICES,
            MICRO_BATCH_LENGTHS,
            ELEM_COUNTS_PER_GB,
            SHARED_PREFIX,
        }
        assert shard.extra_info[GLOBAL_FORWARD_PAD_SEQLEN] == _PAD_SEQLEN
        assert len(shard.extra_info[SHARED_PREFIX]) == len(shard.sample_ids)
        assert [tag["id"] for tag in shard.tags] == shard.sample_ids
        for global_batch, rows, held, length in _forwards(shard):
            # Global batches are packed apart.
            assert all(row // (batch_size or 32) == global_batch for row in rows)
            # Only the first row of a prompt stores it whole, and the packed length
            # is the sum of the stored lengths, each padded.
            seen: set[tuple[int, int]] = set()
            holder: tuple[int, int] | None = None
            stored = 0
            for row, left in zip(rows, held, strict=True):
                digest, prompt_length, row_length = table[row]
                is_dependent = (prompt_length, digest) in seen
                assert left == (prompt_length - halo if is_dependent else 0)
                # The worker pairs a dependent row with the nearest earlier holder row.
                holder = (prompt_length, digest) if left == 0 else holder
                assert holder == (prompt_length, digest)
                seen.add((prompt_length, digest))
                stored += -(-(row_length - left) // 8) * 8
            assert length == stored
            visited.extend(rows)
            dependent_rows += sum(left > 0 for left in held)
    assert sorted(visited) == list(range(len(table)))
    assert dependent_rows > 0
    # Every rank runs the same number of forwards in every global batch.
    for forwards in zip(*(shard.extra_info[MICRO_BATCH_INDICES] for shard in shards)):
        assert len({len(rank_forwards) for rank_forwards in forwards}) == 1
    assert meta.extra_info == {GLOBAL_FORWARD_PAD_SEQLEN: _PAD_SEQLEN}


@pytest.mark.parametrize("case", ["no_halo", "row_without_the_tag", "no_tags"])
def test_rows_are_packed_without_sharing(case: str) -> None:
    meta = _meta(_grouped_rows(8, 4))
    packing_args = {**_PACKING_ARGS, "shared_prefix_halo": 1}
    tags = [dict(tag) for tag in meta.tags]
    if case == "no_halo":
        del packing_args["shared_prefix_halo"]
    elif case == "row_without_the_tag":
        del tags[5][PROMPT_DIGEST_TAG]

    shards = shard_meta_for_dp(
        replace(meta, tags=None if case == "no_tags" else tags),
        dp_world=2,
        sequence_packing_args=packing_args,
    )

    _assert_packed_without_sharing(shards, meta)


def test_the_microbatch_order_is_honored() -> None:
    # Stored tokens: 100 + 21 for the first prompt, 100 + 21 + 21 for the second.
    meta = _meta([(1, 80, 100)] * 2 + [(2, 80, 100)] * 3)
    (in_order,) = _shard(meta, 1, max_tokens_per_microbatch=150)
    (largest_first,) = _shard(
        meta, 1, max_tokens_per_microbatch=150, microbatch_order="largest_first"
    )
    assert in_order.extra_info[MICRO_BATCH_LENGTHS] == [[121, 142]]
    assert in_order.extra_info[SHARED_PREFIX] == [0, 79, 0, 79, 79]
    assert largest_first.extra_info[MICRO_BATCH_LENGTHS] == [[142, 121]]
    assert largest_first.extra_info[SHARED_PREFIX] == [0, 79, 79, 0, 79]
    assert largest_first.sample_ids == ["row2", "row3", "row4", "row0", "row1"]


def test_the_padding_multiple_reaches_the_packer() -> None:
    # Unpadded the rows store 100 + 51 = 151 tokens and share one microbatch. Padded to
    # 16 they store 112 + 64 > 160: each gets a microbatch and stores its prompt whole.
    meta = _meta([(1, 70, 100), (1, 70, 120)])
    (unpadded,) = _shard(meta, 1, max_tokens_per_microbatch=160)
    (padded,) = _shard(
        meta, 1, max_tokens_per_microbatch=160, sequence_length_pad_multiple=16
    )
    assert unpadded.extra_info[MICRO_BATCH_LENGTHS] == [[151]]
    assert unpadded.extra_info[SHARED_PREFIX] == [0, 69]
    assert padded.extra_info[MICRO_BATCH_LENGTHS] == [[112, 128]]
    assert padded.extra_info[SHARED_PREFIX] == [0, 0]


@pytest.mark.parametrize(
    "share_prefixes, megatron_cfg, halo",
    [
        (False, {"mtp_num_layers": 2}, None),
        (True, {}, 1),
        (True, {"mtp_num_layers": None}, 1),
        (True, {"mtp_num_layers": 2}, 3),
    ],
    ids=["option_off", "no_mtp_key", "mtp_null", "mtp_depth_2"],
)
def test_policy_passes_a_halo_of_mtp_depth_plus_one_with_the_option(
    share_prefixes: bool, megatron_cfg: dict[str, Any], halo: int | None
) -> None:
    config = create_megatron_config("test-model", tp=1)
    config["megatron_cfg"].update(megatron_cfg)
    config["dynamic_batching"]["enabled"] = False
    config["make_sequence_length_divisible_by"] = 1
    config["sequence_packing"] = {
        "enabled": True,
        "algorithm": "modified_first_fit_decreasing",
        "train_mb_tokens": 256,
        "logprob_mb_tokens": 256,
        "share_prefixes": share_prefixes,
    }

    policy = construct_policy_with_mocks(config)

    assert policy.sequence_packing_args.get("shared_prefix_halo") == halo
    # Every dispatch of ``TQPolicy`` hands the halo and the row tags to the packer.
    tq_policy, worker_group = _make_tq_policy()
    tq_policy.cfg["sequence_packing"] = policy.cfg["sequence_packing"]
    tq_policy.use_sequence_packing = policy.use_sequence_packing
    tq_policy.sequence_packing_args = policy.sequence_packing_args
    tq_policy.sharding_annotations.get_axis_size.return_value = 1
    expected = None if halo is None else [0, 70 - halo]
    for dispatch in (
        tq_policy.get_logprobs_from_meta,
        tq_policy.get_reference_policy_logprobs_from_meta,
        tq_policy.train_microbatches_from_meta,
    ):
        dispatch(_meta([(1, 70, 100), (1, 70, 120)]))
        (shard,) = worker_group.run_all_workers_sharded_data.call_args.kwargs["meta"]
        assert shard.extra_info.get(SHARED_PREFIX) == expected
