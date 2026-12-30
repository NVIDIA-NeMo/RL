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


def _check_packed_draft(rank: int, world_size: int) -> None:
    from nemo_rl.algorithms.loss.wrapper import DraftLossWrapper
    from nemo_rl.distributed.batched_data_dict import BatchedDataDict

    group = torch.distributed.group.WORLD
    torch.manual_seed(12)
    cu = torch.tensor([0, 7, 23], device="cuda", dtype=torch.int32)
    padded = torch.tensor([0, 8, 24], device="cuda", dtype=torch.int32)
    indices = []
    for segment in torch.arange(24, device="cuda").split([8, 16]):
        pieces = segment.chunk(2 * world_size)
        indices.extend([pieces[rank], pieces[-1 - rank]])
    rows = torch.cat(indices)
    teacher = torch.randn(1, 24, 16, device="cuda", requires_grad=True)
    student = torch.randn_like(teacher, requires_grad=True)
    mask = torch.ones(2, 16, device="cuda")
    mask[0, 7:] = 0
    data = BatchedDataDict({"token_mask": mask, "sample_mask": mask[:, 0]})
    # Both starts are marked valid, so crossing a document boundary is observable.
    valid = torch.tensor([*range(6), *range(8, 23)], device="cuda")
    expected = torch.nn.functional.cross_entropy(
        student[0, valid], teacher.detach()[0, valid + 1].softmax(-1), reduction="sum"
    )
    expected.backward()
    for deferred in (False, True):
        local = student.detach()[:, rows].requires_grad_()
        wrapper = DraftLossWrapper(
            loss_fn=lambda *_: (0.0, {"loss": 0.0}),
            prepare_fn=None,
            data_dict=data,
            context_parallel_group=group,
            cu_seqlens_q=cu,
            cu_seqlens_q_padded=padded,
            student_logits=local,
            defer_normalization=deferred,
            token_chunk_size=3,
        )
        loss, metrics = wrapper(teacher[:, rows], data, None, mask.sum())
        divisor = 1 if deferred else mask.sum()
        torch.testing.assert_close(loss, expected / divisor)
        if deferred:
            stats = metrics["_draft_step_payload"].stats
            assert stats.counts.item() == valid.numel()
            torch.testing.assert_close(stats.numerators.sum(), expected)
        # Match LossPostProcessor's scaling before DDP sums the CP shards.
        (loss / world_size).backward()
        torch.testing.assert_close(local.grad, student.grad[:, rows] / divisor)
        assert teacher.grad is None


@pytest.mark.mcore
@pytest.mark.parametrize("cp_size", [2, 4])
def test_packed_draft_cp_matches_full_sequence(distributed_test_runner, cp_size):
    distributed_test_runner(_check_packed_draft, world_size=cp_size)
