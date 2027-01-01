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

"""Behavioral contract tests for vectorized DFlash batch planning."""

from __future__ import annotations

import ast
import dataclasses
import importlib.util
import inspect
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest
import torch
from torch import Tensor

pytestmark = pytest.mark.mcore

_PLAN_MODULE = "nemo_rl.models.megatron.draft.block_plan"
_REPO_ROOT = Path(__file__).resolve().parents[4]
_PLAN_PATH = _REPO_ROOT / "nemo_rl/models/megatron/draft/block_plan.py"
_LAYOUT_MODULE = "nemo_rl.models.megatron.draft.sequence_layout"
_LAYOUT_PATH = _REPO_ROOT / "nemo_rl/models/megatron/draft/sequence_layout.py"


def _load_module(module_name: str, path: Path) -> ModuleType:
    if not path.is_file():
        pytest.fail(f"Production contract is missing: {path}", pytrace=False)
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None:
        raise RuntimeError(f"Unable to create a module spec for {path}")
    if spec.loader is None:
        raise RuntimeError(f"Module spec has no loader for {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def _load_plan_module() -> ModuleType:
    return _load_module(_PLAN_MODULE, _PLAN_PATH)


def _build_layout(
    *,
    cp_rank: int,
    cp_size: int = 2,
    cu_seqlens_q: list[int] | None = None,
    cu_seqlens_q_padded: list[int] | None = None,
) -> Any:
    module = _load_module(_LAYOUT_MODULE, _LAYOUT_PATH)
    return module.build_draft_sequence_layout(
        logical_sample_ids=torch.tensor([11, 22], dtype=torch.int64),
        cu_seqlens_q=torch.tensor(
            cu_seqlens_q if cu_seqlens_q is not None else [0, 7, 12],
            dtype=torch.int64,
        ),
        cu_seqlens_q_padded=torch.tensor(
            cu_seqlens_q_padded if cu_seqlens_q_padded is not None else [0, 8, 16],
            dtype=torch.int64,
        ),
        cp_rank=cp_rank,
        cp_size=cp_size,
        tp_rank=0,
        tp_size=1,
        device=torch.device("cpu"),
    )


def _build_plan(
    token_valid_mask: Tensor,
    sample_ids: Tensor,
    *,
    anchors_per_sample: int,
    gamma: int,
    optimizer_step: int,
    seed: int,
    sequence_layout: Any | None = None,
) -> Any:
    module = _load_plan_module()
    kwargs: dict[str, Any] = {}
    if sequence_layout is not None:
        kwargs["sequence_layout"] = sequence_layout
    return module.build_dflash_batch_plan(
        token_valid_mask,
        sample_ids,
        anchors_per_sample=anchors_per_sample,
        gamma=gamma,
        optimizer_step=optimizer_step,
        seed=seed,
        **kwargs,
    )


def test_plan_has_fixed_shapes_and_excludes_conditioning_slot_from_loss() -> None:
    """Catches reordered slots, mutable metadata, and loss on the anchor slot."""
    token_valid_mask = torch.ones((2, 17), dtype=torch.bool)
    sample_ids = torch.tensor([101, 102], dtype=torch.int64)

    plan = _build_plan(
        token_valid_mask,
        sample_ids,
        anchors_per_sample=3,
        gamma=3,
        optimizer_step=7,
        seed=11,
    )

    assert dataclasses.is_dataclass(plan)
    assert type(plan).__dataclass_params__.frozen
    assert not hasattr(plan, "__dict__")
    with pytest.raises(dataclasses.FrozenInstanceError):
        plan.gamma = 9

    assert plan.batch_size == 2
    assert plan.sequence_length == 17
    assert plan.anchors_per_sample == 3
    assert plan.gamma == 3
    assert plan.block_size == 4
    assert plan.token_valid_mask.shape == (2, 17)
    assert plan.sample_rows.shape == (6,)
    assert plan.anchor_positions.shape == (6,)
    assert plan.query_positions.shape == (6, 4)
    assert plan.label_positions.shape == (6, 4)
    assert plan.slot_valid.shape == (6, 4)
    assert plan.loss_mask.shape == (6, 4)

    assert torch.equal(plan.sample_rows, torch.tensor([0, 0, 0, 1, 1, 1]))
    assert torch.equal(plan.anchor_positions, torch.tensor([7, 4, 6, 7, 1, 7]))
    assert torch.equal(
        plan.query_positions,
        torch.tensor(
            [
                [7, 8, 9, 10],
                [4, 5, 6, 7],
                [6, 7, 8, 9],
                [7, 8, 9, 10],
                [1, 2, 3, 4],
                [7, 8, 9, 10],
            ]
        ),
    )
    assert torch.equal(plan.label_positions, plan.query_positions)
    assert plan.slot_valid.all()
    assert torch.equal(
        plan.loss_mask,
        torch.tensor([[False, True, True, True]]).expand(6, -1),
    )
    assert plan.anchor_positions.device == token_valid_mask.device


def test_anchor_identity_is_stable_across_batch_permutation_and_slicing() -> None:
    """Catches accidental use of transient batch-row indices as sample identity."""
    token_valid_mask = torch.tensor(
        [
            [True] * 12,
            [True] * 10 + [False] * 2,
            [True] * 11 + [False],
        ]
    )
    sample_ids = torch.tensor([101, 303, 202], dtype=torch.int64)
    full = _build_plan(
        token_valid_mask,
        sample_ids,
        anchors_per_sample=2,
        gamma=2,
        optimizer_step=19,
        seed=5,
    )

    permutation = torch.tensor([2, 0, 1])
    permuted = _build_plan(
        token_valid_mask[permutation],
        sample_ids[permutation],
        anchors_per_sample=2,
        gamma=2,
        optimizer_step=19,
        seed=5,
    )
    sliced = _build_plan(
        token_valid_mask[1:],
        sample_ids[1:],
        anchors_per_sample=2,
        gamma=2,
        optimizer_step=19,
        seed=5,
    )

    full_positions = full.anchor_positions.reshape(3, 2)
    assert torch.equal(
        permuted.anchor_positions.reshape(3, 2),
        full_positions[permutation],
    )
    assert torch.equal(sliced.anchor_positions.reshape(2, 2), full_positions[1:])


def test_duplicate_sample_ids_intentionally_repeat_anchor_schedule() -> None:
    """Catches hidden row-dependent entropy for duplicate stable sample IDs."""
    token_valid_mask = torch.ones((3, 9), dtype=torch.bool)
    sample_ids = torch.tensor([44, 9, 44], dtype=torch.int64)

    plan = _build_plan(
        token_valid_mask,
        sample_ids,
        anchors_per_sample=4,
        gamma=2,
        optimizer_step=3,
        seed=8,
    )

    anchors = plan.anchor_positions.reshape(3, 4)
    assert torch.equal(anchors[0], anchors[2])
    assert not torch.equal(anchors[0], anchors[1])


def test_optimizer_step_and_seed_change_stable_anchor_identity() -> None:
    """Catches a supposedly random schedule that ignores seed or training step."""
    token_valid_mask = torch.ones((1, 17), dtype=torch.bool)
    sample_ids = torch.tensor([101], dtype=torch.int64)
    base = _build_plan(
        token_valid_mask,
        sample_ids,
        anchors_per_sample=3,
        gamma=3,
        optimizer_step=7,
        seed=11,
    )
    next_step = _build_plan(
        token_valid_mask,
        sample_ids,
        anchors_per_sample=3,
        gamma=3,
        optimizer_step=8,
        seed=11,
    )
    next_seed = _build_plan(
        token_valid_mask,
        sample_ids,
        anchors_per_sample=3,
        gamma=3,
        optimizer_step=7,
        seed=12,
    )

    assert not torch.equal(next_step.anchor_positions, base.anchor_positions)
    assert not torch.equal(next_seed.anchor_positions, base.anchor_positions)


def test_anchor_schedule_does_not_alias_when_candidate_count_divides_stride() -> None:
    """Catches a linear modulo schedule collapsing every anchor to one position."""
    gamma = 3
    block_size = gamma + 1
    candidate_count = 59
    sequence_length = candidate_count + block_size - 1

    plan = _build_plan(
        torch.ones((1, sequence_length), dtype=torch.bool),
        torch.tensor([101], dtype=torch.int64),
        anchors_per_sample=8,
        gamma=gamma,
        optimizer_step=7,
        seed=11,
    )

    assert plan.anchor_positions.unique().numel() > 1


def test_tail_and_empty_rows_emit_only_safe_invalid_slots() -> None:
    """Catches tail-crossing anchors and out-of-range gathers for short rows."""
    token_valid_mask = torch.tensor(
        [
            [True, True, True, True, True, False],
            [True, True, True, False, False, False],
            [False, False, False, False, False, False],
        ]
    )
    sample_ids = torch.tensor([1, 2, 3], dtype=torch.int64)

    plan = _build_plan(
        token_valid_mask,
        sample_ids,
        anchors_per_sample=2,
        gamma=3,
        optimizer_step=0,
        seed=0,
    )

    assert torch.equal(
        plan.query_positions[:2],
        torch.tensor([[1, 2, 3, 4], [0, 1, 2, 3]]),
    )
    assert torch.equal(plan.query_positions[2:], torch.zeros((4, 4), dtype=torch.int64))
    assert torch.equal(plan.label_positions[2:], torch.zeros((4, 4), dtype=torch.int64))
    assert plan.slot_valid[:2].all()
    assert not plan.slot_valid[2:].any()
    assert not plan.loss_mask[:, 0].any()
    assert not plan.loss_mask[2:].any()
    assert torch.all(plan.query_positions >= 0)
    assert torch.all(plan.query_positions < token_valid_mask.shape[1])


def test_noncontiguous_masks_schedule_only_full_valid_windows() -> None:
    token_valid_mask = torch.tensor(
        [[False, True, True, True, False, True, True, True]]
    )

    plan = _build_plan(
        token_valid_mask,
        torch.tensor([7], dtype=torch.int64),
        anchors_per_sample=8,
        gamma=2,
        optimizer_step=0,
        seed=0,
    )

    assert set(plan.anchor_positions.tolist()) <= {1, 5}
    assert plan.slot_valid.all()


def test_noncontiguous_mask_without_full_window_emits_safe_invalid_blocks() -> None:
    token_valid_mask = torch.tensor([[True, False, True]])

    plan = _build_plan(
        token_valid_mask,
        torch.tensor([7], dtype=torch.int64),
        anchors_per_sample=2,
        gamma=1,
        optimizer_step=0,
        seed=0,
    )

    assert torch.equal(plan.anchor_positions, torch.zeros(2, dtype=torch.int64))
    assert torch.equal(plan.query_positions, torch.zeros((2, 2), dtype=torch.int64))
    assert not plan.slot_valid.any()
    assert not plan.loss_mask.any()


def test_packed_cp_plans_execute_each_window_once_without_crossing_boundaries() -> None:
    """Catches duplicated CP work and draft windows crossing a packed segment."""
    token_valid_mask = torch.tensor(
        [
            [True, True, True, True, True, True, True, False],
            [True, True, True, True, True, False, False, False],
        ]
    )
    sample_ids = torch.tensor([11, 22], dtype=torch.int64)
    plans = [
        _build_plan(
            token_valid_mask,
            sample_ids,
            anchors_per_sample=3,
            gamma=2,
            optimizer_step=4,
            seed=17,
            sequence_layout=_build_layout(cp_rank=cp_rank),
        )
        for cp_rank in range(2)
    ]

    assert plans[0].sample_rows.numel() == 0
    assert plans[1].sample_rows.numel() == 6
    assert plans[1].logical_sample_ids.tolist() == [11, 11, 11, 22, 22, 22]
    assert set(plans[1].logical_anchor_positions[:3].tolist()) <= {2, 3}
    assert set(plans[1].logical_anchor_positions[3:].tolist()) == {2}
    assert plans[1].owner_cp_ranks.eq(1).all()
    assert plans[1].local_query_positions.ge(0).all()

    assert plans[0].excluded_window_count.item() == 5
    assert plans[1].excluded_window_count.item() == 5
    assert plans[0].eligible_window_count.item() == 3
    assert plans[1].eligible_window_count.item() == 3

    for plan in plans:
        assert plan.boundary_valid_mask.all()
        assert torch.all(
            plan.global_query_positions >= plan.packed_segment_starts[:, None]
        )
        assert torch.all(
            plan.global_query_positions < plan.packed_segment_ends[:, None]
        )
        assert torch.equal(
            plan.packed_rope_positions,
            plan.logical_anchor_positions[:, None] + torch.arange(3)[None, :],
        )


def test_packed_cp_plan_does_not_index_past_a_short_padded_segment() -> None:
    """Catches candidate mapping through a later segment or past packed storage."""
    token_valid_mask = torch.tensor(
        [
            [True] * 16,
            [True, True, True] + [False] * 13,
        ]
    )
    plan = _build_plan(
        token_valid_mask,
        torch.tensor([11, 22], dtype=torch.int64),
        anchors_per_sample=2,
        gamma=2,
        optimizer_step=1,
        seed=3,
        sequence_layout=_build_layout(
            cp_rank=0,
            cp_size=1,
            cu_seqlens_q=[0, 16, 19],
            cu_seqlens_q_padded=[0, 16, 20],
        ),
    )

    second_sample = plan.logical_sample_ids == 22
    assert second_sample.any()
    assert torch.all(plan.global_query_positions[second_sample] >= 16)
    assert torch.all(plan.global_query_positions[second_sample] < 19)


def test_plan_builder_has_no_host_sync_or_python_row_anchor_loops() -> None:
    """Catches capture-hostile scalar extraction, host copies, and Python loops."""
    module = _load_plan_module()
    source = inspect.getsource(module.build_dflash_batch_plan)
    tree = ast.parse(source)

    forbidden_attributes = {"cpu", "item", "tolist"}
    used_forbidden_attributes = {
        node.attr
        for node in ast.walk(tree)
        if isinstance(node, ast.Attribute) and node.attr in forbidden_attributes
    }
    loop_nodes = (
        ast.For,
        ast.AsyncFor,
        ast.While,
        ast.ListComp,
        ast.SetComp,
        ast.DictComp,
        ast.GeneratorExp,
    )

    assert not used_forbidden_attributes
    assert not any(isinstance(node, loop_nodes) for node in ast.walk(tree))


def _two_row_inputs() -> tuple[Tensor, Tensor]:
    return (
        torch.ones((2, 8), dtype=torch.bool),
        torch.tensor([11, 22], dtype=torch.int64),
    )


@pytest.mark.parametrize(
    ("sample_ids", "token_valid_mask", "message"),
    [
        (
            torch.tensor([11], dtype=torch.int64),
            torch.ones((1, 8), dtype=torch.bool),
            "every logical sample row",
        ),
        (
            torch.tensor([22, 11], dtype=torch.int64),
            torch.ones((2, 8), dtype=torch.bool),
            "sample IDs must match",
        ),
        (
            torch.tensor([11, 22], dtype=torch.int64),
            torch.ones((2, 4), dtype=torch.bool),
            "exceeds the logical plan width",
        ),
    ],
)
def test_partitioned_plan_rejects_layout_that_disagrees_with_rows(
    sample_ids: Tensor,
    token_valid_mask: Tensor,
    message: str,
) -> None:
    """Catches a CP layout built for another microbatch or row order."""
    with pytest.raises(ValueError, match=message):
        _build_plan(
            token_valid_mask,
            sample_ids,
            anchors_per_sample=1,
            gamma=1,
            optimizer_step=0,
            seed=0,
            sequence_layout=_build_layout(cp_rank=0),
        )


def test_partitioned_plan_rejects_layout_on_another_device() -> None:
    """Catches a CPU layout paired with device-resident plan inputs."""
    layout = dataclasses.replace(
        _build_layout(cp_rank=0),
        logical_sample_ids=torch.tensor([11, 22], dtype=torch.int64, device="meta"),
    )
    token_valid_mask, sample_ids = _two_row_inputs()

    with pytest.raises(ValueError, match="share a device"):
        _build_plan(
            token_valid_mask,
            sample_ids,
            anchors_per_sample=1,
            gamma=1,
            optimizer_step=0,
            seed=0,
            sequence_layout=layout,
        )


@pytest.mark.parametrize("partitioned", [False, True])
def test_rows_shorter_than_one_block_emit_no_valid_slots(partitioned: bool) -> None:
    """Catches unfold errors or stray anchors when no full window fits."""
    token_valid_mask = torch.ones((2, 3), dtype=torch.bool)
    sample_ids = torch.tensor([11, 22], dtype=torch.int64)
    layout = (
        _build_layout(
            cp_rank=0,
            cp_size=1,
            cu_seqlens_q=[0, 3, 6],
            cu_seqlens_q_padded=[0, 3, 6],
        )
        if partitioned
        else None
    )

    plan = _build_plan(
        token_valid_mask,
        sample_ids,
        anchors_per_sample=2,
        gamma=3,
        optimizer_step=0,
        seed=0,
        sequence_layout=layout,
    )

    assert not plan.slot_valid.any()
    assert not plan.loss_mask.any()


def test_partitioned_plan_with_empty_packed_stream_emits_no_valid_slots() -> None:
    """Catches out-of-range owner lookups when every packed segment is empty."""
    layout = _build_layout(
        cp_rank=0,
        cp_size=1,
        cu_seqlens_q=[0, 0, 0],
        cu_seqlens_q_padded=[0, 0, 0],
    )
    token_valid_mask, sample_ids = _two_row_inputs()

    plan = _build_plan(
        token_valid_mask,
        sample_ids,
        anchors_per_sample=2,
        gamma=1,
        optimizer_step=0,
        seed=0,
        sequence_layout=layout,
    )

    assert not plan.slot_valid.any()
    assert not plan.loss_mask.any()
    assert torch.all(plan.owner_cp_ranks == -1)


@pytest.mark.parametrize("cp_size", [1, 2])
@pytest.mark.parametrize("method", ["dflash", "dspark"])
def test_trailing_empty_segment_preserves_valid_anchors(
    method: str, cp_size: int
) -> None:
    """An empty final sample starts one past the end of the packed owner map."""
    module = _load_plan_module()
    sample_ids = torch.tensor([11, 22])
    mask = torch.tensor([[True] * 8, [False] * 8])
    rows = []
    for rank in range(cp_size):
        layout = _build_layout(
            cp_rank=rank,
            cp_size=cp_size,
            cu_seqlens_q=[0, 8, 8],
            cu_seqlens_q_padded=[0, 8, 8],
        )
        kwargs = dict(
            anchors_per_sample=1,
            optimizer_step=0,
            seed=0,
            sequence_layout=layout,
        )
        if method == "dflash":
            plan = module.build_dflash_batch_plan(mask, sample_ids, gamma=1, **kwargs)
        else:
            plan = module.build_dspark_batch_plan(
                mask, sample_ids, block_size=1, **kwargs
            )
        assert torch.all(plan.owner_cp_ranks == rank)
        rows.extend(plan.sample_rows.tolist())
    assert rows == [0]


def test_dspark_plan_rejects_non_positive_block_size() -> None:
    """Catches a zero-slot DSpark plan that would train on nothing."""
    token_valid_mask, sample_ids = _two_row_inputs()

    with pytest.raises(ValueError, match="block_size must be positive"):
        _load_plan_module().build_dspark_batch_plan(
            token_valid_mask,
            sample_ids,
            anchors_per_sample=1,
            block_size=0,
            optimizer_step=0,
            seed=0,
        )
