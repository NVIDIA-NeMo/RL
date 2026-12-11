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
"""An empty rank (no anchor blocks) must still give a drafter-owned head a gradient."""

import pytest
import torch

from nemo_rl.algorithms.loss.draft import dflash_projected_vocab_parallel_soft_ce


@pytest.mark.parametrize("num_blocks", [2, 0])
def test_owned_output_head_gets_grad_with_and_without_blocks(num_blocks):
    """Megatron DDP expects a (zero) grad for every parameter on every rank."""
    hidden_size, vocab, gamma = 8, 32, 3
    weight = torch.nn.Parameter(torch.randn(vocab, hidden_size))
    hidden = torch.randn(num_blocks, gamma + 1, hidden_size, requires_grad=True)
    stats = dflash_projected_vocab_parallel_soft_ce(
        draft_hidden=hidden,
        output_weight=weight,
        teacher_logits=torch.randn(max(num_blocks, 1), gamma, vocab),
        sample_rows=torch.arange(num_blocks),
        label_positions=torch.arange(gamma + 1).expand(num_blocks, -1).contiguous(),
        loss_mask=torch.ones(num_blocks, gamma + 1, dtype=torch.bool),
        position_decay=1.0,
        token_chunk_size=64,
        tp_group=None,
        train_output_weight=True,
    )
    stats.normalized(normalization_counts=torch.ones_like(stats.counts)).backward()

    assert weight.grad is not None
    assert weight.grad.shape == (vocab, hidden_size)
    if num_blocks == 0:
        assert torch.count_nonzero(weight.grad) == 0
