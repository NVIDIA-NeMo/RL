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
)
from nemo_rl.data_plane.worker_mixin import TQWorkerMixin
from nemo_rl.distributed.batched_data_dict import BatchedDataDict
from tests.unit.models.megatron.shared_prefix_builders import (
    packing_args,
    tagged_meta,
)
from tests.unit.models.policy.test_policy_validation import (
    construct_policy_with_mocks,
    create_megatron_config,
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
    return shard_meta_for_dp(
        meta,
        dp_world=dp_world,
        batch_size=batch_size,
        sequence_packing_args=packing_args(max_tokens=max_tokens, halo=halo, **more),
    )


def _forwards(shard: KVBatchMeta) -> Iterator[tuple[int, list[int], list[int]]]:
    """Each forward of a rank as its worker sees it.

    Yields:
        The global batch, the rows and their held counts.
    """
    rows = [int(sample_id) for sample_id in shard.sample_ids]
    data = BatchedDataDict({"row": torch.tensor(rows)})
    data, _ = TQWorkerMixin()._attach_or_repack_with_order(data, shard)
    for global_batch in range(len(shard.extra_info[ELEM_COUNTS_PER_GB])):
        batch = data.get_batch(global_batch)
        for microbatch in batch.make_microbatch_iterator_for_packable_sequences():
            yield (
                global_batch,
                microbatch["row"].tolist(),
                microbatch[SHARED_PREFIX].tolist(),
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
        for global_batch, rows, held in _forwards(shard):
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
        "share_prefixes (train): 1 of 2 rows reuse the prompt of another row and skip 69 of 220 tokens.",
        "share_prefixes (train): 0 of 2 rows reuse the prompt of another row and skip 0 of 220 tokens.",
    ]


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
