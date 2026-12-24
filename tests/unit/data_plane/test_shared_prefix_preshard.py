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

import logging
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
    SHARED_PREFIX,
    SHARED_PREFIX_PARENT,
)
from nemo_rl.data_plane.worker_mixin import TQWorkerMixin
from nemo_rl.distributed.batched_data_dict import BatchedDataDict
from nemo_rl.experience.rollout_reassembler import prefix_block_digests
from tests.unit.models.megatron.shared_prefix_builders import (
    packing_args,
    tagged_meta,
)

_PAD_SEQLEN = 128
# One (prompt length, prompt digest, row length) triple per row.
_Rows = list[tuple[int, int, int]]


def _meta(rows: _Rows) -> KVBatchMeta:
    return tagged_meta(
        [length for *_, length in rows],
        [prompt for *prompt, _ in rows],
        extra_info={GLOBAL_FORWARD_PAD_SEQLEN: _PAD_SEQLEN},
    )


def _grouped_rows(num_prompts: int, rows_per_prompt: int) -> _Rows:
    """Rows of ``num_prompts`` prompts, interleaved so that no prompt is contiguous."""
    return [
        (20 + 5 * prompt, prompt, 30 + 6 * prompt + 7 * row)
        for row in range(rows_per_prompt)
        for prompt in range(num_prompts)
    ]


def _shard(
    meta: KVBatchMeta,
    dp_world: int,
    *,
    batch_size: int | None = None,
    max_tokens: int = 256,
    halo: int | None = 1,
    **more: Any,
) -> list[KVBatchMeta]:
    shards, _ = shard_meta_for_dp(
        meta,
        dp_world=dp_world,
        batch_size=batch_size,
        sequence_packing_args=packing_args(max_tokens=max_tokens, halo=halo, **more),
    )
    return shards


def _forwards(
    shard: KVBatchMeta,
) -> Iterator[tuple[int, list[int], list[int], list[int] | None]]:
    """Each forward of a rank as its worker sees it.

    Yields:
        The global batch, the rows, their held counts and, in a multi-level pack,
        the position of each row's parent in the microbatch.
    """
    rows = [int(sample_id) for sample_id in shard.sample_ids]
    data = BatchedDataDict({"row": torch.tensor(rows)})
    data, _ = TQWorkerMixin()._attach_or_repack_with_order(data, shard)
    for global_batch in range(len(shard.extra_info[ELEM_COUNTS_PER_GB])):
        batch = data.get_batch(global_batch)
        for microbatch in batch.make_microbatch_iterator_for_packable_sequences():
            parents = microbatch.get(SHARED_PREFIX_PARENT)
            yield (
                global_batch,
                microbatch["row"].tolist(),
                microbatch[SHARED_PREFIX].tolist(),
                None if parents is None else parents.tolist(),
            )


@pytest.mark.parametrize(
    "dp_world, halo, batch_size, more",
    [
        (1, 1, None, {"microbatch_order": "largest_first"}),
        (2, 3, None, {}),
        (4, 1, None, {}),
        (2, 1, 16, {}),
        (4, 3, 16, {}),
    ],
)
def test_each_rank_gets_the_held_count_of_its_rows(
    dp_world: int, halo: int, batch_size: int | None, more: dict[str, Any]
) -> None:
    # Two rows of each of eight prompts, then the same 16 rows in the opposite order.
    table = _grouped_rows(8, 2) + _grouped_rows(8, 2)[::-1]

    shards = _shard(_meta(table), dp_world, batch_size=batch_size, halo=halo, **more)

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
        for global_batch, rows, held, parents in _forwards(shard):
            assert parents is None
            # Global batches are packed apart.
            assert all(row // (batch_size or 32) == global_batch for row in rows)
            # The worker pairs a dependent row with the nearest earlier holder row.
            holder: tuple[int, int] | None = None
            for row, left in zip(rows, held, strict=True):
                prompt = table[row][:2]
                holder = prompt if left == 0 else holder
                assert holder == prompt
                assert left in (0, prompt[0] - halo)
            visited.extend(rows)
            dependent_rows += sum(left > 0 for left in held)
    assert sorted(visited) == list(range(len(table)))
    assert dependent_rows > 0
    if more:
        # The option moved a microbatch, and the held counts moved with its rows.
        (in_packer_order,) = _shard(_meta(table), dp_world, halo=halo)
        assert shards[0].sample_ids != in_packer_order.sample_ids


@pytest.mark.parametrize("dp_world, batch_size", [(1, None), (2, None), (2, 16)])
def test_each_rank_gets_the_parent_positions_of_a_multi_level_pack(
    dp_world: int, batch_size: int | None
) -> None:
    # Four trajectories of eight calls, each call the previous one and 70 new tokens,
    # interleaved so that no trajectory is contiguous.
    table = [
        [1000 * trajectory + token for token in range(130 + 70 * call)]
        for call in range(8)
        for trajectory in range(4)
    ]
    meta = tagged_meta(
        [len(row) for row in table],
        [(len(row) - 20, index) for index, row in enumerate(table)],
        blocks=[prefix_block_digests(torch.tensor(row)) for row in table],
        extra_info={GLOBAL_FORWARD_PAD_SEQLEN: _PAD_SEQLEN},
    )

    shards = _shard(
        meta,
        dp_world,
        batch_size=batch_size,
        max_tokens=1024,
        halo=3,
        shared_prefix_max_depth=8,
        shared_prefix_max_reads=4096,
    )

    visited: list[int] = []
    deep = 0
    for shard in shards:
        assert SHARED_PREFIX_PARENT in shard.extra_info
        for global_batch, rows, held, parents in _forwards(shard):
            assert all(row // (batch_size or 32) == global_batch for row in rows)
            assert parents is not None
            for position, (row, left, parent) in enumerate(zip(rows, held, parents)):
                if left == 0:
                    assert parent == -1
                    continue
                # The parent is an earlier row of the microbatch that holds less, and
                # the two rows agree on the held tokens and the halo after them.
                assert 0 <= parent < position
                assert held[parent] < left
                assert table[row][: left + 3] == table[rows[parent]][: left + 3]
                deep += held[parent] > 0
            visited.extend(rows)
    assert sorted(visited) == list(range(len(table)))
    assert deep > 0, "some parent reads from a row itself"


@pytest.mark.parametrize("case", ["no_halo", "row_without_the_tag", "no_tags"])
def test_rows_are_packed_without_sharing(case: str) -> None:
    meta = _meta(_grouped_rows(8, 4))
    tags = [dict(tag) for tag in meta.tags]
    if case == "row_without_the_tag":
        del tags[5][PROMPT_DIGEST_TAG]

    shards = _shard(
        replace(meta, tags=None if case == "no_tags" else tags),
        2,
        halo=None if case == "no_halo" else 1,
    )

    # The shards equal what ordinary sequence packing gives for the same rows.
    expected = _shard(replace(meta, tags=None), 2, halo=None)
    for shard, ordinary in zip(shards, expected, strict=True):
        assert SHARED_PREFIX not in shard.extra_info
        assert shard.sample_ids == ordinary.sample_ids
        assert shard.extra_info == ordinary.extra_info


def test_the_padding_multiple_reaches_the_packer(
    caplog: pytest.LogCaptureFixture,
) -> None:
    # Unpadded the rows store 100 + 51 = 151 tokens and share one microbatch. Padded to
    # 16 they store 112 + 64 > 160: each gets a microbatch and stores its prompt whole.
    meta = _meta([(70, 1, 100), (70, 1, 120)])
    with caplog.at_level(logging.INFO, logger="nemo_rl.data_plane.preshard"):
        (unpadded,) = _shard(meta, 1, max_tokens=160)
        (padded,) = _shard(meta, 1, max_tokens=160, pad_multiple=16)
    assert unpadded.extra_info[MICRO_BATCH_LENGTHS] == [[151]]
    assert padded.extra_info[MICRO_BATCH_LENGTHS] == [[112, 128]]
    # The log tells a dispatch that shares a prompt from one that shares none.
    assert caplog.messages == [
        "share_prefixes (train): 1 of 2 rows reuse leading tokens of another row and skip 69 of 220 tokens.",
        "share_prefixes (train): 0 of 2 rows reuse leading tokens of another row and skip 0 of 220 tokens.",
    ]
