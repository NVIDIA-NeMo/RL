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
"""Unit tests for X-Token IPC buffer helpers and Automodel worker post-processors."""

from unittest.mock import MagicMock, patch

import pytest
import torch
from cross_tokenizer_distillation.policy import (
    aggregate_per_sample_handles,
    ensure_teacher_ipc_buffer,
)
from cross_tokenizer_distillation.worker_extension import (
    FullLogitsPostProcessor,
    XTokenLossPostProcessor,
)

from nemo_rl.algorithms.loss.interfaces import LossInputType
from nemo_rl.distributed.batched_data_dict import BatchedDataDict


class TestAggregatePerSampleHandles:
    def test_orders_by_dp_rank(self):
        out = aggregate_per_sample_handles(
            [
                {"dp_rank": 1, "per_sample_handles": ["b0", "b1"]},
                {"dp_rank": 0, "per_sample_handles": ["a0", "a1"]},
            ]
        )
        assert [e["teacher_shards"] for e in out] == [["a0"], ["a1"], ["b0"], ["b1"]]

    def test_collects_replicas_per_sample(self):
        out = aggregate_per_sample_handles(
            [
                {"dp_rank": 0, "per_sample_handles": ["r0s0", "r0s1"]},
                {"dp_rank": 0, "per_sample_handles": ["r1s0", "r1s1"]},
            ]
        )
        assert [e["teacher_shards"] for e in out] == [
            ["r0s0", "r1s0"],
            ["r0s1", "r1s1"],
        ]

    def test_length_mismatch_raises(self):
        with pytest.raises(AssertionError):
            aggregate_per_sample_handles(
                [
                    {"dp_rank": 0, "per_sample_handles": ["a0", "a1"]},
                    {"dp_rank": 0, "per_sample_handles": ["b0"]},
                ]
            )


class TestEnsureTeacherIpcBuffer:
    def test_alloc_reuse_and_grow(self):
        dev = torch.device("cpu")
        s, h = ensure_teacher_ipc_buffer(None, None, 2, 1, 4, 8, torch.float32, dev)
        assert s.shape == (2, 1, 4, 8) and h is not None
        s2, h2 = ensure_teacher_ipc_buffer(s, h, 2, 1, 4, 8, torch.float32, dev)
        assert s2 is s and h2 is h
        s3, _ = ensure_teacher_ipc_buffer(s, h, 3, 1, 4, 8, torch.float32, dev)
        assert s3 is not s and s3.shape == (3, 1, 4, 8)


def test_full_logits_postprocessor_gathers_and_slices_cp_window() -> None:
    local_logits = torch.randn(1, 3, 4, dtype=torch.bfloat16)
    full_logits = torch.randn(1, 6, 4, dtype=torch.bfloat16)
    cp_group = MagicMock()
    cp_mesh = MagicMock()
    cp_mesh.get_group.return_value = cp_group
    cp_sharder = MagicMock()
    cp_sharder.gather_token_tensor.return_value = full_logits
    processor = FullLogitsPostProcessor(
        cfg={},
        cp_mesh=cp_mesh,
        cp_size=2,
    )

    with patch("torch.distributed.get_rank", return_value=1) as get_rank:
        actual = processor(
            logits=local_logits,
            data_dict=BatchedDataDict({}),
            processed_inputs=MagicMock(),
            original_batch_size=1,
            original_seq_len=6,
            cp_sharder=cp_sharder,
        )

    torch.testing.assert_close(actual, full_logits[:, 3:6].float())
    gathered_logits = cp_sharder.gather_token_tensor.call_args.args[0]
    torch.testing.assert_close(gathered_logits, local_logits.float())
    assert cp_sharder.gather_token_tensor.call_args.kwargs == {
        "seq_dim": 1,
        "trim": True,
    }
    get_rank.assert_called_once_with(cp_group)


def test_full_logits_postprocessor_rejects_non_divisible_cp_sequence() -> None:
    local_logits = torch.randn(1, 3, 4)
    cp_mesh = MagicMock()
    cp_sharder = MagicMock()
    cp_sharder.gather_token_tensor.return_value = torch.randn(1, 5, 4)
    processor = FullLogitsPostProcessor(
        cfg={},
        cp_mesh=cp_mesh,
        cp_size=2,
    )

    with pytest.raises(
        ValueError,
        match=(
            "X-token teacher sequence length must be divisible by the teacher "
            "context parallel size"
        ),
    ):
        processor(
            logits=local_logits,
            data_dict=BatchedDataDict({}),
            processed_inputs=MagicMock(),
            original_batch_size=1,
            original_seq_len=5,
            cp_sharder=cp_sharder,
        )

    cp_sharder.gather_token_tensor.assert_called_once_with(
        local_logits.float(), seq_dim=1, trim=True
    )
    cp_mesh.get_group.assert_not_called()


def test_xtoken_loss_postprocessor_cp_gradient_fanout_is_one() -> None:
    loss_fn = MagicMock(input_type=LossInputType.LOGIT)
    processor = XTokenLossPostProcessor(
        loss_fn=loss_fn,
        cfg={},
        cp_mesh=None,
        cp_size=2,
        dp_size=1,
    )
    assert processor.cp_gradient_fanout == 1
