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
"""``SequencePacker.pack_prefix_trie``: a row reads its prefix from any earlier row.

The calls of one forest trajectory extend each other. A multi-level pack lets each
call read its common prefix from the previous call, which reads from the one before,
so each row stores little more than its new tokens. The worker finds a row's parent
by its position in the microbatch (``shared_prefix_parent``).
"""

import random

import pytest
import torch

from nemo_rl.data.packing import get_packer
from nemo_rl.data_plane.schema import (
    PREFIX_BLOCK,
    PREFIX_BLOCKS_TAG,
    PROMPT_DIGEST_TAG,
    PROMPT_LENGTH_TAG,
    SHARED_PREFIX,
    SHARED_PREFIX_PARENT,
)
from nemo_rl.distributed.batched_data_dict import BatchedDataDict
from nemo_rl.experience.rollout_reassembler import prefix_block_digests
from tests.unit.data.packing.test_common_prefix_packing import _check, _common, _forest

_BASE = list(range(1, 600))
# Row 1 continues row 0 past its prompt, and row 2 continues row 1.
_CHAIN = [_BASE[:200], _BASE[:300], _BASE[:399]]
_CHAIN_PROMPTS = [100, 260, 330]


def _packer(capacity, *, ranks=1, max_sequences_per_bin=None):
    return get_packer(
        "modified_first_fit_decreasing",
        bin_capacity=capacity,
        min_bin_count=ranks,
        bin_count_multiple=ranks,
        max_sequences_per_bin=max_sequences_per_bin,
    )


def _trie(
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
    max_depth=8,
):
    blocks = [prefix_block_digests(torch.tensor(row)) for row in rows]
    return _packer(
        capacity, ranks=ranks, max_sequences_per_bin=max_sequences_per_bin
    ).pack_prefix_trie(
        [len(row) for row in rows],
        prompts,
        blocks,
        PREFIX_BLOCK,
        halo,
        pad_multiple,
        min_saving=min_saving,
        max_reads=max_reads,
        max_depth=max_depth,
    )


def _check_trie(
    rows,
    prompts,
    bins,
    held,
    parent,
    *,
    capacity,
    halo,
    max_depth,
    pad_multiple=1,
    max_sequences_per_bin=None,
    max_reads=None,
) -> int:
    """Check every rule of a multi-level pack and rebuild each row from it.

    Returns:
        The largest depth of a row.
    """

    def padded(length):
        return -(-length // pad_multiple) * pad_multiple

    assert sorted(row for b in bins for row in b) == list(range(len(rows)))
    depth: dict[int, int] = {}
    rebuilt: dict[int, list[int]] = {}
    for b in bins:
        assert b, "no empty bin"
        assert sum(padded(len(rows[i]) - held[i]) for i in b) <= capacity
        if max_reads is not None:
            assert sum(padded(len(rows[i])) for i in b) <= max_reads
        if max_sequences_per_bin is not None:
            assert len(b) <= max_sequences_per_bin
        assert parent[b[0]] == -1, "the first row of a bin is a root"
        for position, i in enumerate(b):
            p = parent[i]
            assert (p == -1) == (held[i] == 0)
            # Only what the pack stores: the parent's rebuilt row, then the row's tokens.
            rebuilt[i] = (rebuilt[p][: held[i]] if p >= 0 else []) + rows[i][held[i] :]
            assert rebuilt[i] == rows[i]
            depth[i] = depth[p] + 1 if p >= 0 else 0
            if p == -1:
                continue
            assert p in b[:position], "the parent is earlier in its bin"
            assert held[p] < held[i]
            assert held[i] + halo <= prompts[i]
            assert held[i] + halo <= len(rows[p])
            assert _common(rows[i], rows[p]) >= held[i] + halo
            assert held[i] >= PREFIX_BLOCK and held[i] % PREFIX_BLOCK == 0
            assert depth[i] <= max_depth
    return max(depth.values())


def _chains(rng: random.Random, trajectories: int) -> tuple[list[list[int]], list[int]]:
    """Rows of trajectories whose calls extend the previous call, a few rewritten."""
    rows, prompts = [], []
    system = [rng.randrange(1, 50) for _ in range(rng.choice([0, 70, 200]))]
    for _ in range(trajectories):
        history = system + [rng.randrange(1, 50) for _ in range(rng.randrange(1, 150))]
        calls: list[list[int]] = []
        for _ in range(rng.randrange(1, 8)):
            if calls and rng.random() < 0.2:
                # A harness that rewrites its history restarts inside an earlier call.
                source = rng.choice(calls)
                history = source[: rng.randrange(1, len(source) + 1)]
            prompt = history + [
                rng.randrange(1, 50) for _ in range(rng.randrange(1, 90))
            ]
            calls.append(
                prompt + [rng.randrange(1, 50) for _ in range(rng.randrange(1, 120))]
            )
            prompts.append(len(prompt))
            history = calls[-1]
        rows += calls
    return rows, prompts


@pytest.mark.parametrize("max_depth", [1, 2, 8])
@pytest.mark.parametrize("halo", [1, 3])
@pytest.mark.parametrize("ranks", [1, 2])
def test_random_forests_and_chains_keep_the_trie_rules(
    ranks: int, halo: int, max_depth: int
) -> None:
    rng = random.Random(100 * ranks + 10 * halo + max_depth)
    shared = deepest = 0
    for _ in range(80):
        rows, prompts = (_chains if rng.random() < 0.6 else _forest)(
            rng, rng.randrange(1, 6)
        )
        order = list(range(len(rows)))
        rng.shuffle(order)
        rows, prompts = [rows[i] for i in order], [prompts[i] for i in order]
        if len(rows) < ranks:
            continue
        pad_multiple = rng.choice([1, 8, 64])
        capacity = max(-(-len(row) // pad_multiple) * pad_multiple for row in rows)
        capacity += rng.choice([0, 300, 2000])
        max_sequences_per_bin = rng.choice([None, None, 3])
        max_reads = rng.choice([None, capacity, 2 * capacity])
        min_saving = rng.choice([0.0, 0.0, 0.25])
        settings = dict(
            capacity=capacity,
            halo=halo,
            pad_multiple=pad_multiple,
            max_sequences_per_bin=max_sequences_per_bin,
            max_reads=max_reads,
        )
        try:
            bins, held, parent = _trie(
                rows,
                prompts,
                ranks=ranks,
                min_saving=min_saving,
                max_depth=max_depth,
                **settings,
            )
        except ValueError as error:
            # One row per bin and an odd count of bins: no packer fills both ranks.
            assert "Cannot create" in str(error)
            continue
        deepest = max(
            deepest,
            _check_trie(
                rows, prompts, bins, held, parent, max_depth=max_depth, **settings
            ),
        )
        if max_depth == 1:
            # One level: the worker's rule without the parent field finds each parent.
            _check(rows, prompts, bins, held, **settings)
        shared += sum(held)
    assert shared > 0
    assert deepest == max_depth if max_depth < 8 else deepest > 2


def test_a_chain_reads_from_the_previous_call() -> None:
    bins, held, parent = _trie(_CHAIN, _CHAIN_PROMPTS, capacity=10_000, halo=3)
    _check_trie(
        _CHAIN, _CHAIN_PROMPTS, bins, held, parent, capacity=10_000, halo=3, max_depth=8
    )
    assert bins == [[0, 1, 2]]
    # Row 2 has 256 tokens in common with row 1, less the halo, in whole blocks.
    assert (held, parent) == ([0, 128, 192], [-1, 0, 1])
    # One level: row 2 reads the 128 tokens of row 0, as pack_common_prefixes does.
    assert _trie(_CHAIN, _CHAIN_PROMPTS, capacity=10_000, halo=3, max_depth=1)[1:] == (
        [0, 128, 128],
        [-1, 0, 0],
    )
    star = _packer(10_000).pack_common_prefixes(
        [len(row) for row in _CHAIN],
        _CHAIN_PROMPTS,
        [prefix_block_digests(torch.tensor(row)) for row in _CHAIN],
        PREFIX_BLOCK,
        3,
        1,
    )
    assert star == ([[0, 1, 2]], [0, 128, 128])


def test_a_row_cut_from_its_parent_reads_from_a_row_of_its_part() -> None:
    rows = _CHAIN + [_BASE[:500]]
    prompts = _CHAIN_PROMPTS + [450]
    # Depth 2: compressing depth promotes row 2 as the depth-1 anchor so row 3 reads
    # 320 tokens at depth 2 (576 held total vs 512 if row 1 were kept as anchor).
    assert _trie(rows, prompts, capacity=10_000, max_depth=2)[1:] == (
        [0, 128, 128, 320],
        [-1, 0, 0, 2],
    )
    # Two rows per bin cut the chain after row 1. Row 2 becomes a root, and row 3
    # reads 320 tokens from row 2, the row of its part that it shares the most with.
    bins, held, parent = _trie(
        rows, prompts, capacity=10_000, max_depth=2, max_sequences_per_bin=2
    )
    _check_trie(
        rows,
        prompts,
        bins,
        held,
        parent,
        capacity=10_000,
        halo=1,
        max_depth=2,
        max_sequences_per_bin=2,
    )
    assert (bins, held, parent) == ([[2, 3], [0, 1]], [0, 128, 0, 320], [-1, 0, -1, 2])


def test_a_bin_reads_no_more_than_max_reads() -> None:
    # The chain reads 899 tokens. Under a 700 cap bottom-up carving detaches [1, 2]
    # (699 reads, 192 held) and leaves row 0 alone (200 reads).
    bins, held, parent = _trie(
        _CHAIN, _CHAIN_PROMPTS, capacity=700, halo=3, max_reads=700
    )
    _check_trie(
        _CHAIN,
        _CHAIN_PROMPTS,
        bins,
        held,
        parent,
        capacity=700,
        halo=3,
        max_depth=8,
        max_reads=700,
    )
    assert (bins, held, parent) == ([[1, 2], [0]], [0, 0, 192], [-1, -1, 1])


def test_a_tree_or_a_bin_that_saves_little_stores_all_its_tokens() -> None:
    # The chain stores 579 of the 899 tokens it reads, a saving of 36%.
    assert _trie(_CHAIN, _CHAIN_PROMPTS, capacity=10_000, halo=3, min_saving=0.3)[
        1
    ] == [0, 128, 192]
    bins, held, parent = _trie(
        _CHAIN, _CHAIN_PROMPTS, capacity=600, halo=3, min_saving=0.4
    )
    assert (len(bins), held, parent) == (2, [0, 0, 0], [-1, -1, -1])
    # A row of 800 other tokens in the same bin brings the bin's saving to 19%.
    rows, prompts = _CHAIN + [list(range(1000, 1800))], _CHAIN_PROMPTS + [100]
    bins, held, parent = _trie(rows, prompts, capacity=2_000, halo=3, min_saving=0.3)
    assert (len(bins), held, parent) == (1, [0] * 4, [-1] * 4)


def _batch(rows, prompts) -> BatchedDataDict:
    input_ids = torch.zeros(len(rows), max(map(len, rows)), dtype=torch.long)
    for index, row in enumerate(rows):
        input_ids[index, : len(row)] = torch.tensor(row)
    return BatchedDataDict(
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


def _shard(rows, prompts, shards=1, batch_size=None, **more):
    return _batch(rows, prompts).shard_by_batch_size(
        shards,
        batch_size=batch_size,
        sequence_packing_args={
            "algorithm": "modified_first_fit_decreasing",
            "input_key": "input_ids",
            "input_lengths_key": "input_lengths",
            "sequence_length_pad_multiple": 8,
            "max_tokens_per_microbatch": 2048,
            "shared_prefix_halo": 3,
            **more,
        },
    )


def test_the_default_depth_packs_one_level_without_parents() -> None:
    rows = _CHAIN + [list(range(500, 700))]
    prompts = _CHAIN_PROMPTS + [120]
    (default,), default_order = _shard(rows, prompts)
    (one,), one_order = _shard(rows, prompts, shared_prefix_max_depth=1)
    for shard in (default, one):
        assert SHARED_PREFIX_PARENT not in shard
    assert default_order == one_order
    assert torch.equal(default[SHARED_PREFIX], one[SHARED_PREFIX])
    assert dict(zip(default_order, default[SHARED_PREFIX].tolist())) == {
        0: 0,
        1: 128,
        2: 128,
        3: 0,
    }

    (trie,), order = _shard(rows, prompts, shared_prefix_max_depth=8)
    assert order == [0, 1, 2, 3]
    assert trie[SHARED_PREFIX].tolist() == [0, 128, 192, 0]
    assert trie[SHARED_PREFIX_PARENT].tolist() == [-1, 0, 1, -1]
    # Padded to 8: 200, 172 -> 176, 207 -> 208 and 200 tokens stored.
    assert trie.micro_batch_lengths == [[784]]


@pytest.mark.parametrize("shards, batch_size", [(1, None), (2, None), (2, 24)])
def test_parent_positions_rebuild_every_row_of_a_microbatch(
    shards: int, batch_size: int | None
) -> None:
    rng = random.Random(7)
    rows, prompts = [], []
    while len(rows) < 48:
        more_rows, more_prompts = _chains(rng, 1)
        rows, prompts = rows + more_rows, prompts + more_prompts
    rows, prompts = rows[:48], prompts[:48]
    sharded, _ = _shard(rows, prompts, shards, batch_size, shared_prefix_max_depth=8)
    deep = 0
    for shard in sharded:
        for global_batch in range(len(shard.elem_counts_per_gb)):
            for microbatch in shard.get_batch(
                global_batch
            ).make_microbatch_iterator_for_packable_sequences():
                ids = microbatch["input_ids"]
                lengths = microbatch["input_lengths"].tolist()
                held = microbatch[SHARED_PREFIX].tolist()
                parents = microbatch[SHARED_PREFIX_PARENT].tolist()
                rebuilt: list[list[int]] = []
                for row, (length, left, parent) in enumerate(
                    zip(lengths, held, parents)
                ):
                    own = ids[row, left:length].tolist()
                    if parent == -1:
                        assert left == 0
                        rebuilt.append(own)
                        continue
                    assert 0 <= parent < row and held[parent] < left
                    assert torch.equal(ids[row, : left + 3], ids[parent, : left + 3])
                    rebuilt.append(rebuilt[parent][:left] + own)
                    deep += held[parent] > 0
                assert rebuilt == [
                    ids[row, :length].tolist() for row, length in enumerate(lengths)
                ]
    assert deep > 0, "some parent reads from a row itself"


def test_zero_padded_savings_unshares_under_min_saving() -> None:
    rows = [_BASE[:200], _BASE[:200]]
    bins, held, parent = get_packer(
        "modified_first_fit_decreasing", bin_capacity=512
    ).pack_prefix_trie(
        sequence_lengths=[200, 200],
        prompt_lengths=[128, 128],
        prefix_blocks=[prefix_block_digests(torch.tensor(r)) for r in rows],
        block=PREFIX_BLOCK,
        halo=1,
        pad_multiple=128,
        min_saving=0.25,
        max_reads=512,
        max_depth=4,
    )
    assert bins == [[0, 1]]
    assert held == [0, 0]
    assert parent == [-1, -1]


def test_shard_by_batch_size_does_not_mutate_shared_prefix_keys() -> None:
    rows = [_BASE[:200], _BASE[:300]]
    batch = BatchedDataDict(
        {
            "input_ids": torch.zeros((2, 300), dtype=torch.int64),
            "input_lengths": torch.tensor([200, 300]),
            PROMPT_LENGTH_TAG: torch.tensor([160, 260]),
            PROMPT_DIGEST_TAG: torch.tensor([1, 2]),
            PREFIX_BLOCKS_TAG: [prefix_block_digests(torch.tensor(r)) for r in rows],
        }
    )
    shards, _ = batch.shard_by_batch_size(
        1,
        sequence_packing_args={
            "max_tokens_per_microbatch": 512,
            "input_key": "input_ids",
            "input_lengths_key": "input_lengths",
            "algorithm": "modified_first_fit_decreasing",
            "sequence_length_pad_multiple": 1,
            "shared_prefix_halo": 1,
            "shared_prefix_max_depth": 4,
            "shared_prefix_max_reads": 1024,
        },
    )
    assert SHARED_PREFIX in shards[0] and SHARED_PREFIX_PARENT in shards[0]
    assert SHARED_PREFIX not in batch and SHARED_PREFIX_PARENT not in batch
    assert PREFIX_BLOCKS_TAG in batch


def test_common_prefix_zero_padded_savings_bin_unshares() -> None:
    rows = [_BASE[:200], _BASE[:200], _BASE[:257]]
    bins, held = get_packer(
        "modified_first_fit_decreasing", bin_capacity=512
    ).pack_common_prefixes(
        sequence_lengths=[200, 200, 257],
        prompt_lengths=[128, 128, 128],
        prefix_blocks=[prefix_block_digests(torch.tensor(r)) for r in rows],
        block=PREFIX_BLOCK,
        halo=1,
        pad_multiple=256,
        min_saving=0.2,
        max_reads=1024,
    )
    for b in bins:
        if len(b) == 2 and sorted(b) == [0, 1]:
            assert [held[r] for r in b] == [0, 0]


def test_prompt_digest_fallback_respects_max_reads() -> None:
    bins, held = get_packer(
        "modified_first_fit_decreasing", bin_capacity=128
    ).pack_shared_prefixes(
        sequence_lengths=[96, 96],
        prompts=[(80, 1), (80, 1)],
        halo=1,
        pad_multiple=1,
        max_reads=128,
    )
    assert bins == [[0], [1]]
    assert held == [0, 0]
