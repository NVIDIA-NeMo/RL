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
"""Builders and checks for the tests of ``sequence_packing.share_prefixes``.

Driver-side test files import this module in lanes without Megatron-LM, so it
imports no Megatron-LM module at the top.
"""

import os
from collections.abc import Sequence
from typing import Any

import pytest
import torch

from nemo_rl.data_plane.interfaces import KVBatchMeta
from nemo_rl.data_plane.preshard import shard_meta_for_dp
from nemo_rl.data_plane.schema import (
    PREFIX_BLOCKS_TAG,
    PROMPT_DIGEST_TAG,
    PROMPT_LENGTH_TAG,
    SHARED_PREFIX,
    SHARED_PREFIX_PARENT,
)
from nemo_rl.data_plane.worker_mixin import TQWorkerMixin
from nemo_rl.distributed.batched_data_dict import BatchedDataDict

# The prompt length of a row's tag, its tokens, its column spans with loss and its
# sample mask.
Row = tuple[int, list[int], list[tuple[int, int]], float]
# The two tags of a row: its prompt length and the digest of its prompt.
Prompt = tuple[int, int]


def skip_or_fail(reason: str) -> None:
    """Skip a test that lacks its GPUs, or fail it where the lane must run it."""
    if os.environ.get("NRL_REQUIRE_SHARED_PREFIX_TESTS") == "1":
        pytest.fail(reason)
    pytest.skip(reason)


def packing_args(
    *, max_tokens: int, halo: int | None = None, pad_multiple: int = 1, **more: Any
) -> dict[str, Any]:
    """Return the packing arguments of a policy. The option adds ``halo``."""
    args = {
        "algorithm": "modified_first_fit_decreasing",
        "input_key": "input_ids",
        "input_lengths_key": "input_lengths",
        "sequence_length_pad_multiple": pad_multiple,
        "max_tokens_per_microbatch": max_tokens,
        **more,
    }
    if halo is not None:
        args["shared_prefix_halo"] = halo
    return args


def tagged_meta(
    lengths: Sequence[int],
    prompts: Sequence[Prompt],
    *,
    blocks: Sequence[list[int]] | None = None,
    **more: Any,
) -> KVBatchMeta:
    """Return a batch whose row ``i`` has sample id ``str(i)`` and its two prompt tags.

    With ``blocks``, the tag of a row also has its prefix block digests.
    """
    tags = [
        {PROMPT_LENGTH_TAG: length, PROMPT_DIGEST_TAG: digest}
        for length, digest in prompts
    ]
    if blocks is not None:
        for tag, row_blocks in zip(tags, blocks, strict=True):
            tag[PREFIX_BLOCKS_TAG] = row_blocks
    return KVBatchMeta(
        partition_id="train",
        task_name="train",
        sample_ids=[str(row) for row in range(len(lengths))],
        sequence_lengths=list(lengths),
        tags=tags,
        **more,
    )


def policy_cfg(
    *, divisible_by: int = 1, fuse_loss: bool = False, **megatron_cfg: Any
) -> dict[str, Any]:
    """Return the policy config keys that packing and the post-processors read."""
    return {
        "sequence_packing": {
            "enabled": True,
            "algorithm": "modified_first_fit_decreasing",
            "fuse_loss": fuse_loss,
        },
        "dynamic_batching": {"enabled": False},
        "make_sequence_length_divisible_by": divisible_by,
        "megatron_cfg": {
            "tensor_model_parallel_size": 1,
            "sequence_parallel": False,
            "context_parallel_size": 1,
            "pipeline_model_parallel_size": 1,
            "mtp_num_layers": 0,
            **megatron_cfg,
        },
    }


def build_rows(
    rows: Sequence[Row], *, width: int | None = None
) -> tuple[BatchedDataDict[Any], list[Prompt]]:
    """Return the rows as a batch, and the tags that the rollout reassembler gives them."""
    width = width or max(len(tokens) for _, tokens, *_ in rows)
    input_ids = torch.zeros(len(rows), width, dtype=torch.long)
    token_mask = torch.zeros(len(rows), width)
    for index, (_, tokens, loss_spans, _) in enumerate(rows):
        input_ids[index, : len(tokens)] = torch.tensor(tokens)
        for start, end in loss_spans:
            token_mask[index, start:end] = 1.0
    data = BatchedDataDict(
        {
            "input_ids": input_ids,
            "input_lengths": torch.tensor([len(tokens) for _, tokens, *_ in rows]),
            "token_mask": token_mask,
            "sample_mask": torch.tensor([row[3] for row in rows]),
        }
    )
    digests: dict[tuple[int, ...], int] = {}
    prompts = [
        (length, digests.setdefault(tuple(tokens[:length]), len(digests)))
        for length, tokens, *_ in rows
    ]
    return data, prompts


def pack_rows(
    rows: BatchedDataDict[Any],
    prompts: Sequence[Prompt],
    cfg: dict[str, Any],
    *,
    max_tokens: int,
    share: bool = True,
    blocks: Sequence[list[int]] | None = None,
    max_depth: int = 1,
) -> tuple[BatchedDataDict[Any], list[int]]:
    """Pack the rows as the driver does and attach the packing as the worker does.

    With ``blocks``, the prefix block digests of the rows, a row shares its longest
    common prefix, from a row up to ``max_depth`` rows deep.

    Returns the rows in the order of the shard, with the packing attached, and that
    order.
    """
    more = {} if max_depth == 1 else {"shared_prefix_max_depth": max_depth}
    (shard,), _ = shard_meta_for_dp(
        tagged_meta(rows["input_lengths"].tolist(), prompts, blocks=blocks),
        dp_world=1,
        sequence_packing_args=packing_args(
            max_tokens=max_tokens,
            halo=cfg["megatron_cfg"]["mtp_num_layers"] + 1 if share else None,
            pad_multiple=cfg["make_sequence_length_divisible_by"],
            **more,
        ),
    )
    order = [int(sample_id) for sample_id in shard.sample_ids]
    data = TQWorkerMixin()._attach_or_repack_pack_metadata(
        rows.select_indices(order), shard
    )
    assert (SHARED_PREFIX in data) == share
    multi_level = share and blocks is not None and max_depth > 1
    assert (SHARED_PREFIX_PARENT in data) == multi_level
    return data, order


def local_positions(bounds: Sequence[int], *, cp_rank: int, cp_size: int) -> list[int]:
    """Positions of a pack on one CP rank: chunks r and 2*CP-1-r of each segment."""
    return [
        position
        for start, end in zip(bounds, bounds[1:])
        for chunk in (cp_rank, 2 * cp_size - 1 - cp_rank)
        for position in range(start, end)
        if (position - start) * 2 * cp_size // (end - start) == chunk
    ]


def check_microbatch(
    microbatch: Any,
    rows: BatchedDataDict[Any],
    prompts: Sequence[Prompt],
    *,
    halo: int,
    cp_rank: int = 0,
    cp_size: int = 1,
) -> None:
    """Check what the worker's iterator emitted for one microbatch.

    Args:
        microbatch: The ``ProcessedMicrobatch``.
        rows: The rows of the microbatch as the worker held them, before the shift.
        prompts: The tags of these rows.
        halo: MTP depth + 1.
        cp_rank: The context-parallel rank that ran the iterator.
        cp_size: The number of context-parallel ranks.
    """
    # Deferred: the driver-side lanes that import this module have no Megatron-LM.
    from megatron.core.shared_prefix import get_shared_prefix_plan

    params = microbatch.packed_seq_params
    held = rows[SHARED_PREFIX].tolist() if SHARED_PREFIX in rows else [0] * rows.size
    if not any(held):
        # Nothing is shared: Megatron-LM gets an ordinary pack.
        assert params.seq_prefix is None
        assert SHARED_PREFIX not in microbatch.data_dict
        return
    assert params.seq_prefix_len.tolist() == held
    # A dependent row reads the first row of the microbatch with its tags.
    assert params.seq_prefix.tolist() == [
        prompts.index(prompt) if left else -1
        for prompt, left in zip(prompts, held, strict=True)
    ]
    assert params.seq_prefix_halo == halo
    # total_tokens counts the pack over all context-parallel ranks.
    bounds = params.cu_seqlens_q_padded.tolist()
    assert params.total_tokens == bounds[-1]
    assert microbatch.input_ids_cp_sharded.shape[1] * cp_size == bounds[-1]
    plan = get_shared_prefix_plan(params)
    # Megatron-LM sizes the rotary table from max_seqlen_q.
    assert params.max_seqlen_q >= plan.num_positions
    # A row attends to its own tokens, then to the padding of its slot.
    attended = microbatch.input_ids[0][plan.kv_index].tolist()
    cuts = plan.cu_seqlens_kv.tolist()
    lengths = rows["input_lengths"].tolist()
    tokens = rows["input_ids"].tolist()
    segments = zip(tokens, lengths, cuts[:-1], cuts[1:], strict=True)
    for row, length, first, last in segments:
        assert attended[first:last] == row[:length] + [0] * (last - first - length)

    local = local_positions(bounds, cp_rank=cp_rank, cp_size=cp_size)

    def stored(values: Sequence[Sequence[float]]) -> list[list[float]]:
        """Lay out what each row stores of ``values``, as this rank holds the pack."""
        pack: list[float] = [0] * bounds[-1]
        for start, left, size, value in zip(bounds, held, lengths, values):
            pack[start : start + size - left] = value[left:size]
        return [[pack[position] for position in local]]

    if halo > 1:
        # With MTP a dependent row starts at the position of its held count.
        positions = [range(size) for size in lengths]
        assert microbatch.position_ids.tolist() == stored(positions)
    if "mtp_loss_mask" in rows:
        assert microbatch.mtp_loss_mask.tolist() == stored(
            rows["mtp_loss_mask"].tolist()
        )
