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

import pytest
import torch

from nemo_rl.algorithms.loss.utils import compute_draft_pass_valid_counts
from nemo_rl.algorithms.loss.wrapper import DraftLossWrapper
from nemo_rl.distributed.batched_data_dict import BatchedDataDict


@pytest.mark.parametrize("length", [3, 9])
def test_ttt_loss_and_gradients_match_shifted_targets(length):
    """Compare against dense CE including masked rows, short tails and a second DP shard."""
    torch.manual_seed(7)
    teacher = torch.randn(3, length, 8, requires_grad=True)
    students = [torch.randn(3, length, 4, requires_grad=True) for _ in range(3)]
    token_mask = torch.ones(3, length)
    token_mask[0, 2::2] = 0
    sample_mask = torch.tensor([1.0, 0.0, 1.0])
    data = BatchedDataDict(
        {
            "token_mask": token_mask,
            "sample_mask": sample_mask,
            "student_logits_by_pass": students,
        }
    )
    counts = compute_draft_pass_valid_counts(token_mask, sample_mask, ttt_steps=3)
    mask = token_mask * sample_mask[:, None]
    expected_counts = torch.stack([mask[:, d + 1 :].sum() for d in (1, 2, 3)])
    torch.testing.assert_close(counts, expected_counts)
    counts *= 2
    ids = torch.tensor([0, 2, 5, 7])
    wrapper = DraftLossWrapper(
        loss_fn=lambda *_: (0.0, {"loss": 0.0}),
        prepare_fn=None,
        data_dict=data,
        d2t=ids - torch.arange(4),
        token_chunk_size=3,
        global_draft_pass_counts=counts,
        ttt_step_loss_decay=0.5,
    )
    loss, metrics = wrapper(teacher, data, None, sample_mask.sum())
    weights = torch.tensor([1.0, 0.5, 0.25])
    expected = teacher.new_zeros(())
    for d, student in enumerate(students, 1):
        # Align student predictions to target positions in the original sequence.
        logp = student.roll(d + 1, dims=1).log_softmax(-1)
        probs = teacher.detach()[:, :, ids].roll(1, dims=1).softmax(-1)
        ce = -(probs * logp).sum(-1) * mask
        numerator = ce[:, d + 1 :].sum()
        expected += weights[d - 1] * numerator
        assert metrics[f"draft_loss_pass_{d}"] == pytest.approx(
            (numerator / counts[d - 1].clamp_min(1)).item()
        )
    expected = expected / counts.dot(weights)
    torch.testing.assert_close(loss, expected)
    *grads, teacher_grad = torch.autograd.grad(
        loss, [*students, teacher], allow_unused=True
    )
    assert teacher_grad is None
    torch.testing.assert_close(grads, list(torch.autograd.grad(expected, students)))


def test_pass_counts_accumulate_in_fp32():
    mask = torch.ones(2, 4099, dtype=torch.bfloat16)
    counts = compute_draft_pass_valid_counts(mask, mask[:, 0], ttt_steps=3)
    torch.testing.assert_close(counts, torch.tensor([8194.0, 8192.0, 8190.0]))
