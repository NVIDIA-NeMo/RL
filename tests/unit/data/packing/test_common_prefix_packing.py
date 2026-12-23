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
"""``SequencePacker.pack_common_prefixes``: a row reads its longest common prefix.

Forest rows of one rollout share long prefixes when a harness rewrites its history
and starts a new row. A dependent row leaves the tokens it shares with its holder
row, at most its prompt minus ``halo``. The worker pairs a dependent with the
nearest earlier row of its microbatch that leaves nothing.
"""

import random

import pytest
import torch

from nemo_rl.data.packing import get_packer
from nemo_rl.data_plane.interfaces import KVBatchMeta
from nemo_rl.data_plane.preshard import shard_meta_for_dp
from nemo_rl.data_plane.schema import (
    PREFIX_BLOCK,
    PREFIX_BLOCKS_TAG,
    PROMPT_DIGEST_TAG,
    PROMPT_LENGTH_TAG,
    SHARED_PREFIX,
)
from nemo_rl.distributed.batched_data_dict import BatchedDataDict
from nemo_rl.experience.rollout_reassembler import prefix_block_digests


def _common(a: list[int], b: list[int]) -> int:
    count = 0
    for x, y in zip(a, b):
        if x != y:
            break
        count += 1
    return count


def _pack(
    rows,
    prompts,
    *,
    capacity,
    halo=1,
    pad_multiple=1,
    ranks=1,
    max_sequences_per_bin=None,
    min_saving=0.0,
    max_reads=None,
):
    packer = get_packer(
        "modified_first_fit_decreasing",
        bin_capacity=capacity,
        min_bin_count=ranks,
        bin_count_multiple=ranks,
        max_sequences_per_bin=max_sequences_per_bin,
    )
    blocks = [prefix_block_digests(torch.tensor(row)) for row in rows]
    return packer.pack_common_prefixes(
        [len(row) for row in rows],
        prompts,
        blocks,
        PREFIX_BLOCK,
        halo,
        pad_multiple,
        min_saving=min_saving,
        max_reads=max_reads,
    )


def _check(
    rows,
    prompts,
    bins,
    held,
    *,
    capacity,
    halo,
    pad_multiple,
    max_sequences_per_bin=None,
    max_reads=None,
):
    def padded(length):
        return -(-length // pad_multiple) * pad_multiple

    assert sorted(row for b in bins for row in b) == list(range(len(rows)))
    for b in bins:
        assert b, "no empty bin"
        assert sum(padded(len(rows[i]) - held[i]) for i in b) <= capacity
        if max_reads is not None:
            assert sum(padded(len(rows[i])) for i in b) <= max_reads
        if max_sequences_per_bin is not None:
            assert len(b) <= max_sequences_per_bin
        assert held[b[0]] == 0
        holder = b[0]
        for i in b:
            if held[i] == 0:
                holder = i
                continue
            # One level: the holder of a dependent leaves nothing itself.
            assert held[holder] == 0
            assert held[i] + halo <= prompts[i]
            assert held[i] + halo <= len(rows[holder])
            assert _common(rows[i], rows[holder]) >= held[i] + halo
            assert held[i] >= PREFIX_BLOCK and held[i] % PREFIX_BLOCK == 0


def _forest(rng: random.Random, episodes: int) -> tuple[list[list[int]], list[int]]:
    """Rows of rollouts whose later rows restart from a prefix of an earlier row."""
    rows, prompts = [], []
    system = [rng.randrange(1, 50) for _ in range(rng.choice([0, 70, 200]))]
    for _ in range(episodes):
        first = system + [rng.randrange(1, 50) for _ in range(rng.randrange(1, 150))]
        episode = [first + [rng.randrange(1, 50) for _ in range(rng.randrange(1, 200))]]
        prompts.append(len(first))
        for _ in range(rng.randrange(0, 5)):
            source = rng.choice(episode)
            cut = rng.randrange(1, len(source) + 1)
            prompt = source[:cut] + [
                rng.randrange(1, 50) for _ in range(rng.randrange(1, 90))
            ]
            episode.append(
                prompt + [rng.randrange(1, 50) for _ in range(rng.randrange(1, 120))]
            )
            prompts.append(len(prompt))
        rows += episode
    return rows, prompts


@pytest.mark.parametrize("halo", [1, 3])
@pytest.mark.parametrize("ranks", [1, 2])
def test_random_forests_keep_the_packing_invariants(ranks: int, halo: int) -> None:
    rng = random.Random(10 * ranks + halo)
    shared = 0
    for _ in range(60):
        rows, prompts = _forest(rng, rng.randrange(1, 6))
        if len(rows) < ranks:
            continue
        pad_multiple = rng.choice([1, 8, 64])
        capacity = max(-(-len(row) // pad_multiple) * pad_multiple for row in rows)
        capacity += rng.choice([0, 300, 2000])
        max_sequences_per_bin = rng.choice([None, None, 3])
        max_reads = rng.choice([None, capacity, 2 * capacity])
        try:
            bins, held = _pack(
                rows,
                prompts,
                capacity=capacity,
                halo=halo,
                pad_multiple=pad_multiple,
                ranks=ranks,
                max_sequences_per_bin=max_sequences_per_bin,
                max_reads=max_reads,
            )
        except ValueError as error:
            # One row per bin and an odd count of bins: no packer fills both ranks.
            assert "Cannot create" in str(error)
            continue
        _check(
            rows,
            prompts,
            bins,
            held,
            capacity=capacity,
            halo=halo,
            pad_multiple=pad_multiple,
            max_sequences_per_bin=max_sequences_per_bin,
            max_reads=max_reads,
        )
        shared += sum(held)
    assert shared > 0


def test_a_chain_shares_with_the_shortest_row() -> None:
    # Row 1 continues row 0 past its prompt, and row 2 continues row 1. One level of
    # sharing: rows 1 and 2 both read row 0, which a dependent row 0 could not hold.
    base = list(range(1, 400))
    rows = [base[:200], base[:300], base[:399]]
    prompts = [100, 260, 330]
    bins, held = _pack(rows, prompts, capacity=10_000, halo=3)
    _check(rows, prompts, bins, held, capacity=10_000, halo=3, pad_multiple=1)
    assert bins == [[0, 1, 2]]
    # 192 tokens in common with row 0, less the halo after the head, in whole blocks.
    assert held == [0, 128, 128]


def test_a_row_shares_no_more_than_its_prompt() -> None:
    base = list(range(1, 400))
    rows = [base[:399], base[:300]]
    bins, held = _pack(rows, [50, 60], capacity=10_000, halo=1)
    assert held == [0, 0], "a prompt shorter than one block is not shared"
    bins, held = _pack(rows, [100, 150], capacity=10_000, halo=1)
    assert held == [0, 128], "149 tokens of prompt, shared in whole blocks"


def test_a_bin_that_saves_little_stores_all_its_tokens() -> None:
    base = list(range(1, 400))
    rows = [base[:399], base[:300]]
    # The dependent leaves 128 of the 699 tokens of the bin, 18%.
    assert _pack(rows, [100, 150], capacity=10_000, min_saving=0.15)[1] == [0, 128]
    assert _pack(rows, [100, 150], capacity=10_000, min_saving=0.2)[1] == [0, 0]
    # Even when the rows then take two bins.
    bins, held = _pack(rows, [100, 150], capacity=600, min_saving=0.2)
    assert (len(bins), held) == (2, [0, 0])


def test_a_bin_reads_no_more_than_max_reads() -> None:
    # The three rows read 899 tokens. Under a 700 cap row 2 moves to its own bin
    # and stores all of its tokens, and row 1 still reads row 0.
    base = list(range(1, 400))
    rows = [base[:200], base[:300], base[:399]]
    prompts = [100, 260, 330]
    bins, held = _pack(rows, prompts, capacity=10_000, halo=3, max_reads=10_000)
    assert (bins, held) == ([[0, 1, 2]], [0, 128, 128])
    bins, held = _pack(rows, prompts, capacity=700, halo=3, max_reads=700)
    _check(
        rows, prompts, bins, held, capacity=700, halo=3, pad_multiple=1, max_reads=700
    )
    assert sorted(map(sorted, bins)) == [[0, 1], [2]]
    assert held == [0, 128, 0]


def test_rows_without_digests_store_all_their_tokens() -> None:
    packer = get_packer("modified_first_fit_decreasing", bin_capacity=1000)
    bins, held = packer.pack_common_prefixes([200, 200], [150, 150], [[], []], 64, 1, 1)
    assert held == [0, 0]


def test_the_digest_of_a_block_covers_every_earlier_token() -> None:
    a = torch.arange(1, 300)
    b = a.clone()
    b[3] = 0
    da, db = prefix_block_digests(a), prefix_block_digests(b)
    assert len(da) == 299 // PREFIX_BLOCK
    assert _common(da, db) == 0
    assert _common(da, prefix_block_digests(a[:200])) == 200 // PREFIX_BLOCK


def test_shard_by_batch_size_writes_the_held_counts() -> None:
    base = list(range(1, 400))
    rows = [base[:200], base[:300], base[:399], list(range(500, 700))]
    prompts = [100, 260, 330, 120]
    width = max(map(len, rows))
    input_ids = torch.zeros(len(rows), width, dtype=torch.long)
    for index, row in enumerate(rows):
        input_ids[index, : len(row)] = torch.tensor(row)
    data = BatchedDataDict(
        {
            "input_ids": input_ids,
            "input_lengths": torch.tensor([len(row) for row in rows]),
            PROMPT_LENGTH_TAG: torch.tensor(prompts),
            PROMPT_DIGEST_TAG: torch.arange(len(rows)),
            PREFIX_BLOCKS_TAG: [
                prefix_block_digests(torch.tensor(row)) for row in rows
            ],
        }
    )
    (shard,), order = data.shard_by_batch_size(
        1,
        sequence_packing_args={
            "algorithm": "modified_first_fit_decreasing",
            "input_key": "input_ids",
            "input_lengths_key": "input_lengths",
            "sequence_length_pad_multiple": 8,
            "max_tokens_per_microbatch": 2048,
            "shared_prefix_halo": 3,
        },
    )
    assert PREFIX_BLOCKS_TAG not in shard
    held = dict(zip(order, shard[SHARED_PREFIX].tolist()))
    assert held == {0: 0, 1: 128, 2: 128, 3: 0}
    # The stored lengths of the microbatch: padded, without the tokens left.
    assert shard.micro_batch_lengths == [[200 + 176 + 272 + 200]]


def test_preshard_ships_held_counts_and_drops_the_digests() -> None:
    base = list(range(1, 400))
    rows = [base[:200], base[:300], base[:399]]
    meta = KVBatchMeta(
        partition_id="train",
        task_name="train",
        sample_ids=[str(i) for i in range(len(rows))],
        sequence_lengths=[len(row) for row in rows],
        tags=[
            {
                PROMPT_LENGTH_TAG: prompt,
                PROMPT_DIGEST_TAG: i,
                PREFIX_BLOCKS_TAG: prefix_block_digests(torch.tensor(row)),
            }
            for i, (row, prompt) in enumerate(zip(rows, [100, 260, 330]))
        ],
    )
    (shard,), _ = shard_meta_for_dp(
        meta,
        dp_world=1,
        sequence_packing_args={
            "algorithm": "modified_first_fit_decreasing",
            "input_key": "input_ids",
            "input_lengths_key": "input_lengths",
            "sequence_length_pad_multiple": 1,
            "max_tokens_per_microbatch": 2048,
            "shared_prefix_halo": 3,
        },
    )
    assert sorted(shard.extra_info[SHARED_PREFIX]) == [0, 128, 128]
    assert all(PREFIX_BLOCKS_TAG not in tag for tag in shard.tags)
    assert PREFIX_BLOCKS_TAG in meta.tags[0], "the driver's meta keeps its digests"
