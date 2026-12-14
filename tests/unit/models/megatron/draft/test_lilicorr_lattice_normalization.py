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
"""The LiLiCorr lattice bin is normalized identically on both training paths."""

import pytest
import torch

from nemo_rl.algorithms.loss.draft import DraftLossStats
from nemo_rl.models.megatron.draft.step_state import DraftStepState

ALPHA = 0.7
SLOT_WEIGHTS = torch.tensor([1.0, 0.6, 0.36])


def _microbatch(slot_counts, slot_sums, lattice_sum):
    """Per-slot backbone bins plus the trailing lattice bin LiLiCorr appends."""
    numerators = torch.tensor([*slot_sums, lattice_sum], requires_grad=True)
    counts = torch.tensor([*slot_counts, 0.0])
    weights = torch.cat([SLOT_WEIGHTS, (ALPHA * SLOT_WEIGHTS.sum()).reshape(1)])
    return DraftLossStats(numerators=numerators, counts=counts, weights=weights)


def _batch(full_blocks: bool):
    if full_blocks:
        # Every block fully in the loss: each slot counts once per block.
        return [
            _microbatch([3.0, 3.0, 3.0], [1.5, 2.0, 2.5], 4.0),
            _microbatch([5.0, 5.0, 5.0], [0.5, 1.0, 3.0], 6.0),
        ]
    return [
        _microbatch([3.0, 2.0, 1.0], [1.5, 2.0, 2.5], 4.0),
        _microbatch([5.0, 5.0, 0.0], [0.5, 1.0, 0.0], 0.0),
    ]


@pytest.mark.parametrize("full_blocks", [True, False])
def test_train_and_split_paths_give_the_same_draft_gradient(full_blocks):
    # train(): every microbatch normalized by the precomputed global counts.
    train_mbs = _batch(full_blocks)
    global_counts = sum(mb.counts for mb in train_mbs)
    train_loss = sum(
        mb.normalized(normalization_counts=global_counts) for mb in train_mbs
    )
    train_loss.backward()

    # Split path: raw weighted sums in backward, one global correction at finish.
    split_mbs = _batch(full_blocks)
    state = DraftStepState()
    for mb in split_mbs:
        (mb.numerators * mb.weights).sum().backward()
        state.accumulate(DraftStepState.metric_payload(mb))
    state.set_global_counts(sum(mb.counts for mb in split_mbs))
    scale = state._normalization_scale()

    for train_mb, split_mb in zip(train_mbs, split_mbs):
        torch.testing.assert_close(
            train_mb.numerators.grad, split_mb.numerators.grad * scale
        )


def test_full_blocks_weight_the_lattice_by_alpha_over_blocks():
    mbs = _batch(full_blocks=True)
    global_counts = sum(mb.counts for mb in mbs)
    loss = sum(mb.normalized(normalization_counts=global_counts) for mb in mbs)
    loss.backward()
    blocks = 3.0 + 5.0
    for mb in mbs:
        # d loss / d lattice_sum == alpha / blocks: a per-block mean, independent of the
        # microbatch count, and the backbone bins keep DFlash's per-slot denominator.
        assert mb.numerators.grad[-1].item() == pytest.approx(ALPHA / blocks)
        expected_slot = SLOT_WEIGHTS / (blocks * SLOT_WEIGHTS.sum())
        torch.testing.assert_close(mb.numerators.grad[:-1], expected_slot)
