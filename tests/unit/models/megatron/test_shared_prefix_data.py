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

``test_shared_prefix_parity.py`` checks what the iterator emits for the rows that it
runs through a model. This file holds what a parity run does not reach: the guards
that raise, a microbatch without a dependent row, ``shift_rows`` on values that no
row of a run holds, the router padding mask, a pack that is padded at its end, and
four context-parallel ranks. No model runs.

The iterator moves each microbatch to CUDA, so its tests need one GPU. A test skips
without one. With ``NRL_REQUIRE_SHARED_PREFIX_TESTS=1``, which the Megatron lanes
set, it fails instead.
"""

from collections.abc import Sequence
from typing import Any
from unittest.mock import patch

import pytest
import torch

# Probe the concrete module: test_modelopt_worker_utils.py leaves stub
# ``megatron.bridge`` packages in sys.modules that a package probe accepts.
pytest.importorskip("megatron.bridge.training.utils.packed_seq_utils")

import megatron.core.shared_prefix as megatron_shared_prefix  # noqa: E402
from megatron.core.shared_prefix import get_shared_prefix_plan  # noqa: E402

from nemo_rl.data_plane.schema import (  # noqa: E402
    ROUTER_EXCLUDED_ROWS,
    SHARED_PREFIX,
    SHARED_PREFIX_PARENT,
)
from nemo_rl.distributed.batched_data_dict import BatchedDataDict  # noqa: E402
from nemo_rl.experience.rollout_reassembler import prefix_block_digests  # noqa: E402
from nemo_rl.models.megatron import data as megatron_data  # noqa: E402
from nemo_rl.models.policy.shared_prefix import (  # noqa: E402
    validate_shared_prefix_model,
)
from tests.unit.models.megatron.shared_prefix_builders import (  # noqa: E402
    Prompt,
    Row,
    build_rows,
    check_microbatch,
    pack_rows,
    policy_cfg,
    skip_or_fail,
)

pytestmark = pytest.mark.mcore

# Each entry is a prompt and the completions of the rows that start with it.
_Groups = list[tuple[list[int], list[list[int]]]]
_GROUPS: _Groups = [
    ([11, 12, 13, 14, 15, 16], [[101, 102], [103], [104, 105, 106]]),
    ([21, 22, 23, 24], [[201], [202, 203]]),
    ([31, 32, 33, 34, 35], [[301, 302]]),
]
# Prompts longer than a halo of 6, the halo of MTP depth 5.
_LONG_PROMPT_GROUPS: _Groups = [
    (list(range(11, 25)), [[101, 102], [103], [104, 105, 106]]),
    (list(range(31, 40)), [[201], [202, 203]]),
]


@pytest.fixture
def needs_cuda() -> None:
    if not torch.cuda.is_available():
        skip_or_fail("the microbatch iterator moves each microbatch to CUDA")


def _packed_rows(
    groups: _Groups,
    cfg: dict[str, Any],
    *,
    max_tokens: int = 64,
    skipped: Sequence[int] = (),
) -> tuple[BatchedDataDict[Any], list[Prompt]]:
    """Return one rank's rows as the worker holds them after the driver packed them.

    ``token_mask`` is 1 on every completion token. The rows of ``skipped`` are rows
    that the expert-bias statistics skip, such as execution-padding copies: they carry
    the flag and prompt length 0 in their tag. Also returns the tags of the rows.
    """
    rows: list[Row] = []
    for prompt, group in groups:
        for completion in group:
            tokens = prompt + completion
            length = 0 if len(rows) in skipped else len(prompt)
            rows.append((length, tokens, [(len(prompt), len(tokens))], 1.0))
    data, prompts = build_rows(rows)
    flags = [row in skipped for row in range(len(rows))]
    data[ROUTER_EXCLUDED_ROWS] = torch.tensor(flags)
    data, order = pack_rows(data, prompts, cfg, max_tokens=max_tokens)
    return data, [prompts[row] for row in order]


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


@pytest.mark.usefixtures("needs_cuda")
@pytest.mark.parametrize(
    ("key", "index", "value", "error", "message"),
    [
        (SHARED_PREFIX, slice(2), 1, ValueError, r"Rows \[0, 1\] .* no earlier row"),
        ("input_ids", (3, 1), 9, ValueError, "starts with other tokens"),
        ("token_mask", (3, 0), 1.0, ValueError, "token_mask is nonzero"),
        ("token_mask", (3, 3), 1.0, ValueError, "token_mask is nonzero"),
        (ROUTER_EXCLUDED_ROWS, 2, True, ValueError, "must store all its tokens"),
        (ROUTER_EXCLUDED_ROWS, 3, True, ValueError, "must store all its tokens"),
        # No value changes: the model packs its own sequences.
        (None, None, None, NotImplementedError, "Shared prefixes require"),
    ],
    ids=[
        "no holder row",
        "changed head token",
        "loss on the head",
        "loss on the last halo token",
        "skipped holder row",
        "skipped dependent row",
        "model packs its own sequences",
    ],
)
def test_iterator_refuses_rows_that_cannot_share(
    key: str | None, index: Any, value: Any, error: type[Exception], message: str
) -> None:
    # MTP depth 1: row 3 leaves two prompt tokens to row 2 and stores the next two.
    # The rows of the one-token prompt leave nothing and have loss within the halo.
    cfg = policy_cfg(mtp_num_layers=1)
    data, _ = _packed_rows([([41], [[401, 402], [403]]), *_GROUPS], cfg)
    assert data[SHARED_PREFIX].tolist() == [0, 0, 0, 2, 0, 0, 4, 4]
    assert _microbatches(data, cfg)

    if key is not None:
        data[key][index] = value
    with pytest.raises(error, match=message):
        _microbatches(data, cfg, delegate_pack_to_model=key is None)


def _chain_rows(
    cfg: dict[str, Any], max_depth: int
) -> tuple[BatchedDataDict[Any], list[int]]:
    """Three calls that extend each other, packed with their prefix block digests.

    Returns the rows as the worker holds them and the held count of each.
    """
    base = list(range(1, 400))
    rows: list[Row] = [
        (prompt, base[:length], [(prompt, length)], 1.0)
        for length, prompt in [(200, 100), (300, 260), (399, 330)]
    ]
    data, prompts = build_rows(rows)
    data[ROUTER_EXCLUDED_ROWS] = torch.zeros(len(rows), dtype=torch.bool)
    blocks = [prefix_block_digests(torch.tensor(tokens)) for _, tokens, *_ in rows]
    data, order = pack_rows(
        data, prompts, cfg, max_tokens=2048, blocks=blocks, max_depth=max_depth
    )
    assert order == [0, 1, 2]
    return data, data[SHARED_PREFIX].tolist()


@pytest.mark.usefixtures("needs_cuda")
@pytest.mark.parametrize(
    ("max_depth", "held", "seq_prefix"),
    [(1, [0, 128, 128], [-1, 0, 0]), (8, [0, 128, 192], [-1, 0, 1])],
    ids=["one level", "multi-level"],
)
def test_iterator_reads_a_row_from_its_parent(
    max_depth: int, held: list[int], seq_prefix: list[int]
) -> None:
    # MTP depth 2, halo 3. Without the parent field a row reads from the nearest
    # earlier row that holds nothing, with it from the row that the field names.
    cfg = policy_cfg(mtp_num_layers=2)
    data, shared = _chain_rows(cfg, max_depth)
    assert shared == held
    tokens = data["input_ids"].tolist()
    lengths = data["input_lengths"].tolist()

    (microbatch,) = _microbatches(data, cfg)

    params = microbatch.packed_seq_params
    assert params.seq_prefix.tolist() == seq_prefix
    assert params.seq_prefix_len.tolist() == held
    assert params.seq_prefix_halo == 3
    # A row stores its tokens after the held ones, at positions that start there.
    bounds = params.cu_seqlens_q_padded.tolist()
    pack = microbatch.input_ids[0].tolist()
    positions = microbatch.position_ids[0].tolist()
    for start, row, left, length in zip(bounds, tokens, held, lengths, strict=False):
        end = start + length - left
        assert pack[start:end] == row[left:length]
        assert positions[start:end] == list(range(left, length))
    if max_depth > 1:
        assert microbatch.data_dict[SHARED_PREFIX_PARENT].tolist() == seq_prefix


@pytest.mark.usefixtures("needs_cuda")
@pytest.mark.parametrize(
    ("key", "index", "value", "message"),
    [
        (SHARED_PREFIX_PARENT, 1, 2, "not earlier in the microbatch"),
        (SHARED_PREFIX_PARENT, 2, -1, "not earlier in the microbatch"),
        (SHARED_PREFIX, 2, 128, "leaves as many tokens itself"),
        ("input_lengths", 1, 194, "ends within the halo"),
        ("input_ids", (2, 150), 9, "starts with other tokens"),
        ("input_ids", (2, 194), 9, "starts with other tokens"),
        (ROUTER_EXCLUDED_ROWS, 1, True, "must store all its tokens"),
    ],
    ids=[
        "later parent",
        "no parent",
        "held does not increase",
        "parent ends within the halo",
        "changed held token",
        "changed halo token",
        "skipped parent that reads itself",
    ],
)
def test_iterator_refuses_a_multi_level_pack_that_breaks_a_rule(
    key: str, index: Any, value: Any, message: str
) -> None:
    cfg = policy_cfg(mtp_num_layers=2)
    data, _ = _chain_rows(cfg, max_depth=8)
    assert _microbatches(data, cfg)

    data[key][index] = value
    with pytest.raises(ValueError, match=message):
        _microbatches(data, cfg)


@pytest.mark.parametrize("multi_level", [False, True])
def test_a_multi_level_pack_needs_a_multi_level_plan(
    monkeypatch: pytest.MonkeyPatch, multi_level: bool
) -> None:
    if multi_level:
        monkeypatch.setattr(
            megatron_shared_prefix, "SHARED_PREFIX_MULTI_LEVEL", True, raising=False
        )
    else:
        monkeypatch.delattr(
            megatron_shared_prefix, "SHARED_PREFIX_MULTI_LEVEL", raising=False
        )
    cfg = policy_cfg()
    cfg["sequence_packing"]["share_prefixes_max_depth"] = 8

    def validate() -> None:
        validate_shared_prefix_model(
            cfg, model_mtp_num_layers=0, model_slices_inputs=False, model_is_hybrid=True
        )

    if multi_level:
        validate()
    else:
        with pytest.raises(NotImplementedError, match="SHARED_PREFIX_MULTI_LEVEL"):
            validate()
    # Depth 1 runs on a one-level plan.
    cfg["sequence_packing"]["share_prefixes_max_depth"] = 1
    validate()


@pytest.mark.usefixtures("needs_cuda")
def test_microbatch_without_a_dependent_row_is_an_ordinary_pack() -> None:
    cfg = policy_cfg()
    groups = [
        ([11, 12, 13, 14], [[101], [102]]),
        ([21, 22, 23, 24, 25], [[201]]),
        ([31, 32, 33, 34, 35, 36], [[301]]),
    ]
    # The first three rows fill one microbatch; the row of the last prompt is alone.
    data, _ = _packed_rows(groups, cfg, max_tokens=13)

    shared, ordinary = _microbatches(data, cfg)

    assert shared.packed_seq_params.seq_prefix.tolist() == [-1, 0, -1]
    assert SHARED_PREFIX not in ordinary.data_dict
    assert ordinary.packed_seq_params.seq_prefix is None


def test_shift_rows_fills_with_zeros() -> None:
    inf = float("inf")
    value = torch.tensor([[-inf, -1.0, -2.0, -inf]]).expand(3, -1)
    by = torch.tensor([1, -1, 0])

    shifted = megatron_data.shift_rows(value, by)

    # A product with a mask would give nan beside a non-finite value.
    assert shifted.tolist() == [
        [-1.0, -2.0, -inf, 0.0],
        [0.0, -inf, -1.0, -2.0],
        [-inf, -1.0, -2.0, -inf],
    ]
    # A bool column moves the same way and stays bool.
    flags = megatron_data.shift_rows(value == -1.0, by)
    assert flags.dtype == torch.bool
    assert torch.equal(flags, shifted == -1.0)


@pytest.mark.usefixtures("needs_cuda")
@pytest.mark.parametrize(
    ("megatron_cfg", "divisible_by", "stored", "packed"),
    [
        # The token alignment of FP8 pads the pack behind its last row, a dependent row.
        ({"fp8_cfg": {"enabled": True, "fp8_recipe": "delayed"}}, 1, 35, 48),
        ({"context_parallel_size": 4, "mtp_num_layers": 5}, 8, 64, 64),
    ],
    ids=["fp8 token alignment", "context parallel 4, halo 6"],
)
def test_megatron_lm_reads_packs_of_other_settings(
    megatron_cfg: dict[str, Any], divisible_by: int, stored: int, packed: int
) -> None:
    cfg = policy_cfg(divisible_by=divisible_by, **megatron_cfg)
    data, prompts = _packed_rows(_LONG_PROMPT_GROUPS, cfg)
    assert data.micro_batch_lengths == [[stored]]
    assert data[SHARED_PREFIX][-1] > 0

    cp_size = cfg["megatron_cfg"]["context_parallel_size"]
    for cp_rank in range(cp_size):
        (microbatch,) = _microbatches(data, cfg, cp_rank=cp_rank)
        check_microbatch(
            microbatch,
            data,
            prompts,
            halo=cfg["megatron_cfg"]["mtp_num_layers"] + 1,
            cp_rank=cp_rank,
            cp_size=cp_size,
        )
        # Padding beyond the stored tokens lengthens the slot of the last row.
        assert int(microbatch.packed_seq_params.cu_seqlens_q[-1]) == packed


@pytest.mark.usefixtures("needs_cuda")
@pytest.mark.parametrize("skipped", [(), (2,)], ids=["no skipped row", "skipped row"])
def test_router_padding_mask_follows_the_shift(skipped: tuple[int, ...]) -> None:
    # Each row is padded from the tokens that it stores to a multiple of 4 tokens.
    # Row 2 gets the shape of an execution-padding copy of a row that shares its prompt.
    cfg = policy_cfg(divisible_by=4)
    data, prompts = _packed_rows(_GROUPS, cfg, skipped=skipped)
    # A skipped row comes first and stores all its tokens.
    assert data[ROUTER_EXCLUDED_ROWS].tolist() == [
        row < len(skipped) for row in range(6)
    ]

    # Training asks for the mask when the model updates an expert bias.
    (microbatch,) = _microbatches(data, cfg, create_router_padding_mask=True)

    check_microbatch(microbatch, data, prompts, halo=1)
    params = microbatch.packed_seq_params
    mask = microbatch.padding_mask[0]
    # The mask covers the slot of a skipped row and, behind it, the padding. Every
    # token id of the rows is nonzero, and padding is 0.
    slot = int(params.cu_seqlens_q_padded[len(skipped)])
    assert mask[:slot].all()
    assert mask[slot:].any()
    assert torch.equal(mask[slot:], microbatch.input_ids[0, slot:] == 0)
    # The router weighs a row by the segments that read it, and a masked row by 0.
    reads = torch.bincount(get_shared_prefix_plan(params).kv_index, minlength=len(mask))
    assert int(reads[~mask].sum()) == int(data["input_lengths"][len(skipped) :].sum())
