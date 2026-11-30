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
``PackedSeqParams``. No model runs.

The iterator moves each microbatch to CUDA, so its tests need one GPU. A test skips
without one. With ``NRL_REQUIRE_SHARED_PREFIX_TESTS=1``, which the Megatron lanes
set, it fails instead.
"""

import os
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
    SHARED_PREFIX,
)
from nemo_rl.data_plane.worker_mixin import TQWorkerMixin  # noqa: E402
from nemo_rl.distributed.batched_data_dict import BatchedDataDict  # noqa: E402
from nemo_rl.models.megatron import data as megatron_data  # noqa: E402

pytestmark = pytest.mark.mcore

# Each entry is a prompt and the completions of the rows that start with it.
_GROUPS = [
    ([11, 12, 13, 14, 15, 16], [[101, 102], [103], [104, 105, 106]]),
    ([21, 22, 23, 24], [[201], [202, 203]]),
    ([31, 32, 33, 34, 35], [[301, 302]]),
]


@pytest.fixture
def needs_cuda() -> None:
    """Skip a test that lacks its GPU, or fail it where the lane must run it."""
    if not torch.cuda.is_available():
        reason = "the microbatch iterator moves each microbatch to CUDA"
        if os.environ.get("NRL_REQUIRE_SHARED_PREFIX_TESTS") == "1":
            pytest.fail(reason)
        pytest.skip(reason)


def _policy_cfg(
    *, context_parallel_size: int = 1, mtp_num_layers: int = 0, divisible_by: int = 1
) -> dict[str, Any]:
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
            "context_parallel_size": context_parallel_size,
            "pipeline_model_parallel_size": 1,
            "mtp_num_layers": mtp_num_layers,
        },
    }


def _packed_rows(
    groups: list[tuple[list[int], list[list[int]]]],
    cfg: dict[str, Any],
    *,
    max_tokens: int = 64,
) -> BatchedDataDict[Any]:
    """Return one rank's rows as the worker holds them after the driver packed them.

    ``token_mask`` is 1 on every completion token.
    """
    rows = [prompt + completion for prompt, group in groups for completion in group]
    prompt_lengths = [len(prompt) for prompt, group in groups for _ in group]
    digests = [digest for digest, (_, group) in enumerate(groups) for _ in group]
    (shard,) = shard_meta_for_dp(
        KVBatchMeta(
            partition_id="train",
            task_name="train",
            sample_ids=[str(row) for row in range(len(rows))],
            sequence_lengths=[len(row) for row in rows],
            tags=[
                {PROMPT_LENGTH_TAG: length, PROMPT_DIGEST_TAG: digest}
                for length, digest in zip(prompt_lengths, digests)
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
    data = BatchedDataDict(
        {
            "input_ids": input_ids,
            "input_lengths": torch.tensor([len(rows[row]) for row in order]),
            "token_mask": token_mask,
            "sample_mask": torch.ones(len(order)),
        }
    )
    return TQWorkerMixin()._attach_or_repack_pack_metadata(data, shard)


def _microbatches(
    data: BatchedDataDict[Any], cfg: dict[str, Any], *, cp_rank: int = 0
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
            mtp_enabled=megatron_cfg["mtp_num_layers"] > 0,
        )
        return list(iterator)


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
        ("input_ids", 0, "starts with other tokens"),
        ("token_mask", 0, "token_mask is nonzero"),
        ("token_mask", 3, "token_mask is nonzero"),
    ],
    ids=["changed prompt token", "loss on the head", "loss on the last halo token"],
)
def test_dependent_row_must_repeat_its_holder_row_without_loss(
    field: str, column: int, message: str
) -> None:
    # MTP depth 1: row 1 leaves two prompt tokens to row 0 and stores the next two.
    cfg = _policy_cfg(mtp_num_layers=1)
    data = _packed_rows(_GROUPS, cfg)
    assert data[SHARED_PREFIX].tolist() == [0, 2, 0, 0, 4, 4]
    assert _microbatches(data, cfg)

    data[field][1, column] += 1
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
