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

from unittest.mock import MagicMock, patch

import pytest
import torch

from nemo_rl.algorithms.loss.draft import DEFAULT_DRAFT_TOKEN_CHUNK_SIZE
from nemo_rl.algorithms.loss.loss_functions import DraftCrossEntropyLossFn
from nemo_rl.algorithms.loss.utils import compute_draft_pass_valid_counts
from nemo_rl.algorithms.loss.wrapper import DraftLossWrapper
from nemo_rl.distributed.batched_data_dict import BatchedDataDict


@patch("nemo_rl.algorithms.loss.loss_functions.streaming_vocab_parallel_soft_ce")
def test_draft_cross_entropy_loss_uses_streaming_path(
    mock_streaming_ce,
):
    """DraftCrossEntropyLossFn should consume one-bin streaming statistics."""
    teacher_logits = torch.randn(2, 3, 5)
    student_logits = torch.randn(2, 3, 5)
    token_mask = torch.ones(2, 3)
    sample_mask = torch.ones(2)
    global_valid = torch.tensor(6.0)
    stats = MagicMock()
    stats.normalized.return_value = torch.tensor(2.0)
    mock_streaming_ce.return_value = stats

    loss_fn = DraftCrossEntropyLossFn(vocab_parallel_group=MagicMock())
    loss = loss_fn(
        teacher_logits=teacher_logits,
        student_logits=student_logits,
        token_mask=token_mask,
        data=BatchedDataDict({"sample_mask": sample_mask}),
        global_valid_seqs=global_valid,
        global_valid_toks=global_valid,
    )

    mock_streaming_ce.assert_called_once()
    call_kwargs = mock_streaming_ce.call_args.kwargs
    assert call_kwargs["student_logits"] is student_logits
    assert call_kwargs["teacher_logits"] is teacher_logits
    assert call_kwargs["token_chunk_size"] == DEFAULT_DRAFT_TOKEN_CHUNK_SIZE
    assert call_kwargs["tp_group"] is loss_fn.vocab_parallel_group
    torch.testing.assert_close(
        call_kwargs["mask"],
        token_mask * sample_mask.unsqueeze(-1),
    )
    stats.normalized.assert_called_once()
    normalization_counts = stats.normalized.call_args.kwargs["normalization_counts"]
    assert normalization_counts.shape == (1,)
    torch.testing.assert_close(
        normalization_counts,
        global_valid.reshape(1),
    )
    assert loss.item() == 2.0


@pytest.mark.parametrize("pruned", [False, True])
def test_first_pass_matches_zero_decay_and_packed_documents(pruned):
    """The same first-pass logits must train exactly the same anchors at every depth."""
    torch.manual_seed(17)
    teacher = torch.randn(3, 5, 8, requires_grad=True)
    ids = torch.tensor([0, 2, 5, 7]) if pruned else torch.arange(8)
    d2t = ids - torch.arange(len(ids)) if pruned else None
    first = torch.randn(3, 5, len(ids), requires_grad=True)
    # Nonzero document starts catch leakage from the preceding packed document.
    mask = torch.tensor(
        [
            [0.0, 0.0, 1.0, 1.0, 1.0],
            [1.0, 1.0, 1.0, 1.0, 0.0],
            [1.0, 1.0, 1.0, 1.0, 1.0],
        ]
    )
    samples = torch.tensor([1.0, 1.0, 0.0])
    data = BatchedDataDict({"token_mask": mask, "sample_mask": samples})
    expected = torch.nn.functional.cross_entropy(
        torch.cat([first[0, :3], first[1, :2]]),
        torch.cat([teacher[0, 1:4], teacher[1, 1:3]])[:, ids].detach().softmax(-1),
    )
    (expected_grad,) = torch.autograd.grad(expected, first)

    def pack(t):
        return torch.cat(
            [t[0], t[1, :4], t.new_zeros(2, t.size(-1)), t[2]], dim=0
        ).unsqueeze(0)

    for depth, packed in [(1, False), (3, False), (1, True)]:
        students = [pack(first) if packed else first] + [
            torch.randn_like(first) for _ in range(depth - 1)
        ]
        wrapper = DraftLossWrapper(
            loss_fn=lambda *_: (0.0, {"loss": 0.0}),
            student_logits_by_pass=students,
            cu_seqlens_q=torch.tensor([0, 5, 9, 14]) if packed else None,
            cu_seqlens_q_padded=torch.tensor([0, 5, 11, 16]) if packed else None,
            d2t=d2t,
            token_chunk_size=3,
            ttt_step_loss_decay=0.0,
            global_draft_pass_counts=compute_draft_pass_valid_counts(
                mask, samples, ttt_steps=depth
            ),
        )
        loss, metrics = wrapper(
            pack(teacher) if packed else teacher, data, None, mask.sum()
        )
        torch.testing.assert_close(loss, expected)
        assert metrics["draft_loss"] == pytest.approx(expected.item())
        grad, target_grad = torch.autograd.grad(
            loss, (first, teacher), allow_unused=True
        )
        torch.testing.assert_close(grad, expected_grad)
        assert target_grad is None


@pytest.mark.mcore
@pytest.mark.parametrize("packed", [False, True])
def test_split_step_defers_shifted_counts(packed):
    from nemo_rl.models.megatron.draft.step_state import DRAFT_STEP_PAYLOAD_KEY

    data = BatchedDataDict(
        {"token_mask": torch.ones(1, 3), "sample_mask": torch.ones(1)}
    )
    student = torch.randn(1, 5 if packed else 3, 4, requires_grad=True)
    teacher = torch.randn_like(student)
    policy_loss = torch.tensor(5.0, requires_grad=True)
    wrapper = DraftLossWrapper(
        loss_fn=lambda *_: (policy_loss, {}),
        student_logits_by_pass=[student],
        cu_seqlens_q=torch.tensor([0, 5]) if packed else None,
        loss_weight=0.5,
        defer_normalization=True,
    )
    loss, metrics = wrapper(teacher, data, None, torch.tensor(1.0))
    stats = metrics[DRAFT_STEP_PAYLOAD_KEY].stats
    assert stats.counts.item() == 1
    assert not stats.numerators.requires_grad and "total_loss" not in metrics
    expected = torch.nn.functional.cross_entropy(
        student[0, 0], teacher[0, 1].softmax(-1)
    )
    torch.testing.assert_close(loss, policy_loss + 0.5 * expected)
    torch.testing.assert_close(
        torch.autograd.grad(loss, student)[0],
        0.5 * torch.autograd.grad(expected, student)[0],
    )


def test_draft_weight_zero_keeps_metrics_and_policy_gradient():
    policy_loss = torch.tensor(3.0, requires_grad=True)
    student = torch.randn(1, 4, 3, requires_grad=True)
    data = BatchedDataDict(
        {"token_mask": torch.ones(1, 4), "sample_mask": torch.ones(1)}
    )
    wrapper = DraftLossWrapper(
        loss_fn=lambda *_: (policy_loss, {"loss": 3.0}),
        student_logits_by_pass=[student],
        loss_weight=0.0,
        global_draft_pass_counts=torch.tensor([2.0]),
        token_chunk_size=2,
    )
    assert wrapper.draft_loss_fn.token_chunk_size == 2
    loss, metrics = wrapper(torch.randn_like(student), data, None, torch.tensor(4.0))
    loss.backward()
    assert metrics["total_loss"] == 3.0 and metrics["draft_loss"] > 0
    assert policy_loss.grad.item() == 1 and student.grad.count_nonzero() == 0
