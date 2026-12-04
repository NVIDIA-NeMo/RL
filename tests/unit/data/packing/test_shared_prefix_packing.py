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
"""``SequencePacker.pack_shared_prefixes``: a bin stores each prompt once.

The first row of a bin with a given prompt is its holder row and stores the prompt
whole. A later row of the bin with the same prompt is a dependent row: it stores the
last ``halo`` prompt tokens and its own tokens. Its held count is the number of
prompt tokens it leaves to the holder row. A holder row has held count 0.
"""

import random
from itertools import groupby
from typing import Any

import pytest

from nemo_rl.data.packing import get_packer


def _pack(
    lengths: list[int],
    prompts: list[tuple[int, int]],
    *,
    capacity: int,
    halo: int = 1,
    pad_multiple: int = 1,
    ranks: int = 1,
    max_sequences_per_bin: int | None = None,
) -> tuple[list[list[int]], list[int]]:
    """Pack with a packer built the way ``shard_by_batch_size`` builds it."""
    packer = get_packer(
        "modified_first_fit_decreasing",
        bin_capacity=capacity,
        min_bin_count=ranks,
        bin_count_multiple=ranks,
        max_sequences_per_bin=max_sequences_per_bin,
    )
    return packer.pack_shared_prefixes(lengths, prompts, halo, pad_multiple)


@pytest.mark.parametrize("halo", [1, 2])
@pytest.mark.parametrize("ranks", [1, 2, 4])
def test_random_batches_keep_the_packing_invariants(ranks: int, halo: int) -> None:
    rng = random.Random(10 * ranks + halo)
    for _ in range(200):
        pad_multiple = rng.choice([1, 4, 8])
        capacity = rng.choice([64, 100, 256])
        max_sequences_per_bin = rng.choice([None, None, 2, 5])
        keys = [
            (rng.choice([0, halo, halo + 1, rng.randint(1, 40)]), key)
            for key in range(rng.randint(1, 6))
        ]
        prompts = [rng.choice(keys) for _ in range(rng.randint(ranks, 40))]
        lengths = [prompt_length + rng.randint(1, 20) for prompt_length, _ in prompts]

        bins, held = _pack(
            lengths,
            prompts,
            capacity=capacity,
            halo=halo,
            pad_multiple=pad_multiple,
            ranks=ranks,
            max_sequences_per_bin=max_sequences_per_bin,
        )

        assert sorted(row for rows in bins for row in rows) == list(range(len(lengths)))
        assert len(bins) % ranks == 0
        for rows in bins:
            assert rows
            assert max_sequences_per_bin is None or len(rows) <= max_sequences_per_bin
            stored = [lengths[row] - held[row] for row in rows]
            assert sum(-(-n // pad_multiple) * pad_multiple for n in stored) <= capacity
            bin_keys = [prompts[row] for row in rows]
            # The worker pairs a dependent row with the nearest earlier holder row,
            # so the rows of one prompt must be adjacent.
            assert len(list(groupby(bin_keys))) == len(set(bin_keys))
            for position, row in enumerate(rows):
                is_holder = bin_keys.index(bin_keys[position]) == position
                leaves = max(prompts[row][0] - halo, 0)
                assert held[row] == (0 if is_holder else leaves)


_PROMPT = (10, 7)


@pytest.mark.parametrize(
    "lengths, prompts, options, bins, held",
    [
        # The fourth row would store 7 tokens and 2 are left: it opens a bin and
        # stores its prompt whole there.
        pytest.param(
            [16] * 4,
            [_PROMPT] * 4,
            {"capacity": 32},
            [[0, 1, 2], [3]],
            [0, 9, 9, 0],
            id="group_split_by_the_capacity",
        ),
        pytest.param(
            [16, 16, 12],
            [_PROMPT, _PROMPT, (10, 8)],
            {"capacity": 64},
            [[0, 1, 2]],
            [0, 9, 0],
            id="single_row_group",
        ),
        pytest.param(
            [16] * 3,
            [_PROMPT] * 3,
            {"capacity": 64, "halo": 3},
            [[0, 1, 2]],
            [0, 7, 7],
            id="dependent_rows_keep_the_halo",
        ),
        pytest.param(
            [8] * 3,
            [(2, 7)] * 3,
            {"capacity": 64, "halo": 2},
            [[0, 1, 2]],
            [0, 0, 0],
            id="prompt_not_longer_than_the_halo",
        ),
        # Stored rows are padded to 64 and 48 tokens. Unpadded, 62 + 33 would fit.
        pytest.param(
            [62, 62],
            [(30, 7)] * 2,
            {"capacity": 100, "pad_multiple": 16},
            [[0], [1]],
            [0, 0],
            id="capacity_not_a_multiple_of_the_padding_multiple",
        ),
        pytest.param(
            [16] * 4,
            [_PROMPT] * 4,
            {"capacity": 64, "max_sequences_per_bin": 2},
            [[0, 1], [2, 3]],
            [0, 9, 0, 9],
            id="max_sequences_per_bin",
        ),
        # One bin holds all four rows. The bin added for the second rank takes the
        # last row, which becomes a holder row.
        pytest.param(
            [16] * 4,
            [_PROMPT] * 4,
            {"capacity": 64, "ranks": 2},
            [[0, 1, 2], [3]],
            [0, 9, 9, 0],
            id="row_moved_to_a_bin_for_another_rank",
        ),
    ],
)
def test_fixed_batches(
    lengths: list[int],
    prompts: list[tuple[int, int]],
    options: dict[str, Any],
    bins: list[list[int]],
    held: list[int],
) -> None:
    assert _pack(lengths, prompts, **options) == (bins, held)


@pytest.mark.parametrize(
    "length, pad_multiple", [(41, 1), (36, 16)], ids=["unpadded", "padded_to_48"]
)
def test_a_row_longer_than_the_capacity_raises(length: int, pad_multiple: int) -> None:
    with pytest.raises(ValueError, match="exceeds bin capacity 40"):
        _pack([20, length], [_PROMPT] * 2, capacity=40, pad_multiple=pad_multiple)


def test_fewer_rows_than_ranks_raises() -> None:
    with pytest.raises(ValueError, match="Cannot create 4 bins with only 3 sequences"):
        _pack([16] * 3, [_PROMPT] * 3, capacity=64, ranks=4)
