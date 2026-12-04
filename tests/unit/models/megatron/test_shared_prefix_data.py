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
"""Tests of the Megatron microbatch iterator with ``sequence_packing.share_prefixes``.

The driver packs the rows with ``shard_meta_for_dp``. The worker's iterator then
builds each microbatch, and Megatron-LM's ``get_shared_prefix_plan`` reads its
``PackedSeqParams``. No model runs. A segment's ``kv_index`` rows must hold the
tokens of its row, so a field that changes its name or its meaning fails here.

The iterator moves each microbatch to CUDA, so its tests need one GPU. A test skips
without one. With ``NRL_REQUIRE_SHARED_PREFIX_TESTS=1``, which the Megatron lanes
set, it fails instead.
"""

import os
from collections.abc import Sequence
from typing import Any
from unittest.mock import patch

import pytest
import torch

# Probe the concrete module: test_modelopt_worker_utils.py leaves stub
# ``megatron.bridge`` packages in sys.modules that a package probe accepts.
pytest.importorskip("megatron.bridge.training.utils.packed_seq_utils")

from megatron.core.shared_prefix import get_shared_prefix_plan  # noqa: E402

from nemo_rl.data_plane.interfaces import KVBatchMeta  # noqa: E402
from nemo_rl.data_plane.preshard import shard_meta_for_dp  # noqa: E402
from nemo_rl.data_plane.schema import (  # noqa: E402
    PROMPT_DIGEST_TAG,
    PROMPT_LENGTH_TAG,
    ROUTER_EXCLUDED_ROWS,
    SHARED_PREFIX,
)
from nemo_rl.data_plane.worker_mixin import TQWorkerMixin  # noqa: E402
from nemo_rl.distributed.batched_data_dict import BatchedDataDict  # noqa: E402
from nemo_rl.models.megatron import data as megatron_data  # noqa: E402
from nemo_rl.models.megatron import hybridep  # noqa: E402

pytestmark = pytest.mark.mcore

# Each entry is a prompt and the completions of the rows that start with it.
_GROUPS = [
    ([11, 12, 13, 14, 15, 16], [[101, 102], [103], [104, 105, 106]]),
    ([21, 22, 23, 24], [[201], [202, 203]]),
    ([31, 32, 33, 34, 35], [[301, 302]]),
]
# Prompts longer than a halo of 6, the halo of MTP depth 5.
_LONG_PROMPT_GROUPS = [
    (list(range(11, 25)), [[101, 102], [103], [104, 105, 106]]),
    (list(range(31, 40)), [[201], [202, 203]]),
]
_HYBRIDEP_PREPADDING = {
    "moe_token_dispatcher_type": "flex",
    "moe_flex_dispatcher_backend": "hybridep",
    "moe_hybridep_prepad_packed_inputs": True,
}


def skip_or_fail(reason: str) -> None:
    """Skip a test that lacks its GPUs, or fail it where the lane must run it."""
    if os.environ.get("NRL_REQUIRE_SHARED_PREFIX_TESTS") == "1":
        pytest.fail(reason)
    pytest.skip(reason)


@pytest.fixture
def needs_cuda() -> None:
    if not torch.cuda.is_available():
        skip_or_fail("the microbatch iterator moves each microbatch to CUDA")


def _policy_cfg(*, divisible_by: int = 1, **megatron_cfg: Any) -> dict[str, Any]:
    """Return the policy config keys that packing reads."""
    return {
        "sequence_packing": {
            "enabled": True,
            "algorithm": "modified_first_fit_decreasing",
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


def _packed_rows(
    groups: list[tuple[list[int], list[list[int]]]],
    cfg: dict[str, Any],
    *,
    max_tokens: int = 64,
    skipped: Sequence[int] = (),
) -> BatchedDataDict[Any]:
    """Return one rank's rows as the worker holds them after the driver packed them.

    ``token_mask`` is 1 on every completion token. The rows of ``skipped`` are rows
    that the expert-bias statistics skip, such as execution-padding copies: they carry
    the flag and prompt length 0 in their tag.
    """
    rows = [prompt + completion for prompt, group in groups for completion in group]
    prompt_lengths = [len(prompt) for prompt, group in groups for _ in group]
    tag_lengths = [
        0 if row in skipped else length for row, length in enumerate(prompt_lengths)
    ]
    digests = [digest for digest, (_, group) in enumerate(groups) for _ in group]
    (shard,) = shard_meta_for_dp(
        KVBatchMeta(
            partition_id="train",
            task_name="train",
            sample_ids=[str(row) for row in range(len(rows))],
            sequence_lengths=[len(row) for row in rows],
            tags=[
                {PROMPT_LENGTH_TAG: length, PROMPT_DIGEST_TAG: digest}
                for length, digest in zip(tag_lengths, digests)
            ],
        ),
        dp_world=1,
        sequence_packing_args={
            "algorithm": cfg["sequence_packing"]["algorithm"],
            "input_key": "input_ids",
            "input_lengths_key": "input_lengths",
            "sequence_length_pad_multiple": cfg["make_sequence_length_divisible_by"],
            "max_tokens_per_microbatch": max_tokens,
            "shared_prefix_halo": cfg["megatron_cfg"]["mtp_num_layers"] + 1,
        },
    )
    order = [int(sample_id) for sample_id in shard.sample_ids]
    width = max(len(row) for row in rows)
    input_ids = torch.zeros(len(order), width, dtype=torch.long)
    token_mask = torch.zeros(len(order), width)
    for position, row in enumerate(order):
        input_ids[position, : len(rows[row])] = torch.tensor(rows[row])
        token_mask[position, prompt_lengths[row] : len(rows[row])] = 1.0
    fields = {
        "input_ids": input_ids,
        "input_lengths": torch.tensor([len(rows[row]) for row in order]),
        "token_mask": token_mask,
        "sample_mask": torch.ones(len(order)),
    }
    if skipped:
        fields[ROUTER_EXCLUDED_ROWS] = torch.tensor([row in skipped for row in order])
    data = BatchedDataDict(fields)
    return TQWorkerMixin()._attach_or_repack_pack_metadata(data, shard)


def _microbatches(
    data: BatchedDataDict[Any],
    cfg: dict[str, Any],
    *,
    cp_rank: int = 0,
    delegate_pack_to_model: bool = False,
    create_router_padding_mask: bool = False,
) -> list[megatron_data.ProcessedMicrobatch]:
    """Run the worker's iterator as one context-parallel rank."""
    megatron_cfg = cfg["megatron_cfg"]
    with (
        patch.object(megatron_data, "get_context_parallel_rank", return_value=cp_rank),
        patch.object(
            megatron_data,
            "get_context_parallel_world_size",
            return_value=megatron_cfg["context_parallel_size"],
        ),
    ):
        iterator, *_ = megatron_data.get_microbatch_iterator(
            data.get_batch(batch_idx=0),
            cfg,
            1,
            None,
            delegate_pack_to_model=delegate_pack_to_model,
            mtp_enabled=megatron_cfg["mtp_num_layers"] > 0,
            create_router_padding_mask=create_router_padding_mask,
        )
        return list(iterator)


def _checked_microbatches(
    data: BatchedDataDict[Any],
    cfg: dict[str, Any],
    *,
    create_router_padding_mask: bool = False,
) -> list[megatron_data.ProcessedMicrobatch]:
    """Check what Megatron-LM reads from each microbatch that carries the fields.

    The check runs as every context-parallel rank. It returns the microbatches of
    rank 0.
    """
    cp_size = cfg["megatron_cfg"]["context_parallel_size"]
    per_rank = [
        _microbatches(
            data,
            cfg,
            cp_rank=rank,
            create_router_padding_mask=create_router_padding_mask,
        )
        for rank in range(cp_size)
    ]
    for microbatches in per_rank:
        for (start, end), microbatch in zip(
            data.micro_batch_indices[0], microbatches, strict=True
        ):
            params = microbatch.packed_seq_params
            if params.seq_prefix is None:
                continue
            whole_pack = int(params.cu_seqlens_q_padded[-1])
            assert microbatch.input_ids_cp_sharded.shape[1] * cp_size == whole_pack
            assert params.total_tokens == whole_pack
            assert params.seq_prefix_halo == cfg["megatron_cfg"]["mtp_num_layers"] + 1
            plan = get_shared_prefix_plan(params)
            # Megatron-LM sizes the rotary table from max_seqlen_q.
            assert params.max_seqlen_q >= plan.num_positions
            # A row attends to its own tokens, then to the padding of its slot.
            attended = microbatch.input_ids[0][plan.kv_index].tolist()
            bounds = plan.cu_seqlens_kv.tolist()
            rows = data["input_ids"][start:end].tolist()
            lengths = data["input_lengths"][start:end].tolist()
            segments = zip(rows, lengths, bounds[:-1], bounds[1:], strict=True)
            for row, length, first, last in segments:
                padding = [0] * (last - first - length)
                assert attended[first:last] == row[:length] + padding
            if microbatch.padding_mask is not None and cp_size == 1:
                # The router weighs a row by the segments that read it, padding by 0.
                reads = torch.bincount(plan.kv_index, minlength=whole_pack)
                if ROUTER_EXCLUDED_ROWS in data:
                    # A row that the expert-bias statistics skip counts no token.
                    skipped = data[ROUTER_EXCLUDED_ROWS][start:end].tolist()
                    lengths = [n for n, skip in zip(lengths, skipped) if not skip]
                assert int(reads[~microbatch.padding_mask[0]].sum()) == sum(lengths)
    return per_rank[0]


@pytest.mark.usefixtures("needs_cuda")
@pytest.mark.parametrize("cp_rank", [0, 1])
def test_total_tokens_counts_every_context_parallel_rank(cp_rank: int) -> None:
    cfg = _policy_cfg(context_parallel_size=2, divisible_by=4)
    (microbatch,) = _microbatches(_packed_rows(_GROUPS, cfg), cfg, cp_rank=cp_rank)
    params = microbatch.packed_seq_params

    whole_pack = int(params.cu_seqlens_q_padded[-1])
    assert microbatch.input_ids_cp_sharded.shape[1] == whole_pack // 2
    assert params.total_tokens == whole_pack
    # The plan raises when total_tokens counts the tokens of one rank only.
    get_shared_prefix_plan(params)


@pytest.mark.usefixtures("needs_cuda")
@pytest.mark.parametrize(
    ("field", "column", "message"),
    [
        ("input_ids", 1, "starts with other tokens"),
        ("token_mask", 0, "token_mask is nonzero"),
        ("token_mask", 3, "token_mask is nonzero"),
    ],
    ids=["changed last head token", "loss on the head", "loss on the last halo token"],
)
def test_dependent_row_must_repeat_its_holder_row_without_loss(
    field: str, column: int, message: str
) -> None:
    # MTP depth 1: row 3 leaves two prompt tokens to row 2 and stores the next two.
    # The rows of the one-token prompt leave nothing and have loss within the halo.
    cfg = _policy_cfg(mtp_num_layers=1)
    data = _packed_rows([([41], [[401, 402], [403]]), *_GROUPS], cfg)
    assert data[SHARED_PREFIX].tolist() == [0, 0, 0, 2, 0, 0, 4, 4]
    assert _microbatches(data, cfg)

    data[field][3, column] += 1
    with pytest.raises(ValueError, match=message):
        _microbatches(data, cfg)


@pytest.mark.usefixtures("needs_cuda")
def test_rows_in_another_order_than_the_driver_packed_raise() -> None:
    cfg = _policy_cfg()
    data = _packed_rows(_GROUPS, cfg)
    for key in ("input_ids", "input_lengths", "token_mask"):
        data[key] = data[key].flip(0)

    with pytest.raises(ValueError, match="starts with other tokens"):
        _microbatches(data, cfg)


@pytest.mark.usefixtures("needs_cuda")
def test_dependent_row_without_a_holder_row_before_it_raises() -> None:
    cfg = _policy_cfg()
    data = _packed_rows(_GROUPS, cfg)
    assert data[SHARED_PREFIX].tolist() == [0, 3, 0, 0, 5, 5]
    # The first two rows have one prompt. Now both leave it to an earlier row.
    data[SHARED_PREFIX][0] = 3

    with pytest.raises(ValueError, match=r"Rows \[0, 1\] .* no earlier row"):
        _microbatches(data, cfg)


@pytest.mark.usefixtures("needs_cuda")
def test_microbatch_without_a_dependent_row_is_an_ordinary_pack() -> None:
    cfg = _policy_cfg()
    groups = [
        ([11, 12, 13, 14], [[101], [102]]),
        ([21, 22, 23, 24, 25], [[201]]),
        ([31, 32, 33, 34, 35, 36], [[301]]),
    ]
    # The first three rows fill one microbatch; the row of the last prompt is alone.
    data = _packed_rows(groups, cfg, max_tokens=13)
    assert data[SHARED_PREFIX].tolist() == [0, 3, 0, 0]

    shared, ordinary = _microbatches(data, cfg)

    assert shared.data_dict[SHARED_PREFIX].tolist() == [0, 3, 0]
    assert shared.packed_seq_params.seq_prefix.tolist() == [-1, 0, -1]
    assert SHARED_PREFIX not in ordinary.data_dict
    assert ordinary.packed_seq_params.seq_prefix is None


def test_shift_rows_fills_with_zeros_beside_a_non_finite_value() -> None:
    inf = float("inf")
    value = torch.tensor([[-inf, -1.0, -2.0, -inf]]).expand(3, -1)

    shifted = megatron_data.shift_rows(value, torch.tensor([1, -1, 0]))

    assert shifted.tolist() == [
        [-1.0, -2.0, -inf, 0.0],
        [0.0, -inf, -1.0, -2.0],
        [-inf, -1.0, -2.0, -inf],
    ]


@pytest.mark.parametrize(
    ("shape", "dtype"),
    [((3, 6), torch.long), ((3, 6), torch.bool), ((3, 6, 2), torch.float32)],
    ids=["int64", "bool", "float32 with a third dimension"],
)
def test_shift_rows_moves_each_row_and_fills_with_zeros(
    shape: tuple[int, ...], dtype: torch.dtype
) -> None:
    value = torch.arange(1, 1 + torch.Size(shape).numel()).reshape(shape).to(dtype)
    by = torch.tensor([0, 2, 5])

    shifted = megatron_data.shift_rows(value, by)
    restored = megatron_data.shift_rows(shifted, -by)

    assert shifted.dtype == restored.dtype == dtype
    for row, left in enumerate(by.tolist()):
        assert torch.equal(shifted[row, : 6 - left], value[row, left:])
        assert not shifted[row, 6 - left :].any()
        # The shift back restores the columns that the first shift kept.
        assert torch.equal(restored[row, left:], value[row, left:])
        assert not restored[row, :left].any()


@pytest.mark.usefixtures("needs_cuda")
def test_shared_microbatch_carries_the_three_fields() -> None:
    cfg = _policy_cfg()
    data = _packed_rows(_GROUPS, cfg)

    (microbatch,) = _checked_microbatches(data, cfg)

    # The driver orders rows by prompt: two rows with 4 prompt tokens, one with 5,
    # three with 6. The first row of each prompt is its holder row.
    params = microbatch.packed_seq_params
    assert params.seq_prefix.tolist() == [-1, 0, -1, -1, 3, 3]
    assert params.seq_prefix_len.tolist() == [0, 3, 0, 0, 5, 5]
    assert params.seq_prefix_halo == 1


@pytest.mark.usefixtures("needs_cuda")
@pytest.mark.parametrize(
    ("megatron_cfg", "divisible_by", "max_tokens", "stored", "packed"),
    [
        # Every microbatch of a step is padded to the length of the longest one.
        ({"pipeline_model_parallel_size": 2}, 1, 24, [13, 22], [22, 22]),
        # The patched alignment stands for a longer pack on another rank of the group.
        (_HYBRIDEP_PREPADDING, 1, 64, [35], [256]),
        ({"context_parallel_size": 4, "mtp_num_layers": 5}, 8, 64, [64], [64]),
    ],
    ids=["pipeline parallel 2", "HybridEP prepadding", "context parallel 4, halo 6"],
)
def test_megatron_lm_reads_packs_of_other_parallel_settings(
    megatron_cfg: dict[str, Any],
    divisible_by: int,
    max_tokens: int,
    stored: list[int],
    packed: list[int],
) -> None:
    cfg = _policy_cfg(divisible_by=divisible_by, **megatron_cfg)
    data = _packed_rows(_LONG_PROMPT_GROUPS, cfg, max_tokens=max_tokens)
    assert data.micro_batch_lengths == [stored]

    with patch.object(hybridep, "_get_hybridep_aligned_seq_len", return_value=256):
        microbatches = _checked_microbatches(data, cfg)

    # Padding beyond the stored tokens lengthens the slot of the last row.
    params = [microbatch.packed_seq_params for microbatch in microbatches]
    assert all(each.seq_prefix is not None for each in params)
    assert [int(each.cu_seqlens_q[-1]) for each in params] == packed


@pytest.mark.usefixtures("needs_cuda")
def test_mtp_inputs_follow_the_shift() -> None:
    cfg = _policy_cfg(mtp_num_layers=1)
    data = _packed_rows(_GROUPS, cfg)
    data["mtp_loss_mask"] = data["token_mask"] * data["sample_mask"].unsqueeze(-1)

    (microbatch,) = _microbatches(data, cfg)

    # A dependent row starts at the position of its held count.
    positions: list[int] = []
    loss_mask: list[float] = []
    for held, length, mask in zip(
        data[SHARED_PREFIX].tolist(),
        data["input_lengths"].tolist(),
        data["mtp_loss_mask"].tolist(),
        strict=True,
    ):
        positions += range(held, length)
        loss_mask += mask[held:length]
    assert microbatch.position_ids.tolist() == [positions]
    assert microbatch.mtp_loss_mask.tolist() == [loss_mask]


@pytest.mark.usefixtures("needs_cuda")
def test_router_padding_mask_follows_the_shift() -> None:
    # Each row is padded from the tokens that it stores to a multiple of 4 tokens.
    cfg = _policy_cfg(divisible_by=4)
    data = _packed_rows(_GROUPS, cfg)
    assert data[SHARED_PREFIX].tolist() == [0, 3, 0, 0, 5, 5]

    # Training asks for the mask when the model updates an expert bias.
    (microbatch,) = _checked_microbatches(data, cfg, create_router_padding_mask=True)

    # Every token id of the rows is nonzero, and padding is 0.
    assert microbatch.padding_mask is not None
    assert microbatch.padding_mask.any()
    assert torch.equal(microbatch.padding_mask, microbatch.input_ids == 0)


@pytest.mark.usefixtures("needs_cuda")
def test_router_padding_mask_covers_a_skipped_row() -> None:
    # Row 2 has the shape of an execution-padding copy of a row that shares its prompt.
    cfg = _policy_cfg(divisible_by=4)
    data = _packed_rows(_GROUPS, cfg, skipped=[2])
    # It comes first and stores all its tokens. The other rows share as without it.
    assert data[ROUTER_EXCLUDED_ROWS].tolist() == [True] + [False] * 5
    assert data[SHARED_PREFIX].tolist() == [0, 0, 3, 0, 0, 5]

    # The check counts what the router reads: the tokens of the five other rows.
    (microbatch,) = _checked_microbatches(data, cfg, create_router_padding_mask=True)

    assert microbatch.padding_mask is not None
    slot = int(microbatch.packed_seq_params.cu_seqlens_q_padded[1])
    assert microbatch.padding_mask[0, :slot].all()
    assert torch.equal(
        microbatch.padding_mask[0, slot:], microbatch.input_ids[0, slot:] == 0
    )


@pytest.mark.usefixtures("needs_cuda")
@pytest.mark.parametrize("position", [0, 1], ids=["holder", "dependent"])
def test_skipped_row_that_shares_a_prompt_raises(position: int) -> None:
    cfg = _policy_cfg()
    data = _packed_rows(_GROUPS, cfg)
    # The row at position 0 holds the prompt of the row at position 1.
    assert data[SHARED_PREFIX].tolist()[:2] == [0, 3]
    data[ROUTER_EXCLUDED_ROWS] = torch.arange(6) == position

    with pytest.raises(ValueError, match="must store all its tokens"):
        _microbatches(data, cfg)


@pytest.mark.usefixtures("needs_cuda")
def test_model_that_packs_its_own_sequences_raises() -> None:
    cfg = _policy_cfg()
    data = _packed_rows(_GROUPS, cfg)

    with pytest.raises(NotImplementedError, match="Shared prefixes require"):
        _microbatches(data, cfg, delegate_pack_to_model=True)
