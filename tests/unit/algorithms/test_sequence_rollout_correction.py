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
import math

import pytest
import torch

from nemo_rl.algorithms.grpo import GRPOConfig, MasterConfig
from nemo_rl.algorithms.loss import ClippedPGLossConfig, ClippedPGLossFn
from nemo_rl.config import EntryPoint
from nemo_rl.config.validation.incompatible_checks.algo import check_common

from .test_loss_functions import _setup_clipped_pg_test_data


@pytest.mark.parametrize(
    "reduction,length,delta,expected",
    [
        ("sum", 2, math.log(0.5), 0.25),
        ("mean", 2, math.log(0.5), 0.5),
        ("mean", 8192, -0.005, math.exp(-0.005)),
        ("sum", 8192, 0.02, 2.0),
        ("sum", 2, math.inf, 0.0),
    ],
)
def test_sequence_rollout_correction(
    reduction: str, length: int, delta: float, expected: float
) -> None:
    """Only the detached rollout correction changes when the log-ratio reduction changes."""
    data, _, _, _ = _setup_clipped_pg_test_data(
        batch_size=2, seq_len=length + 2, device="cpu"
    )
    data["advantages"].fill_(1.0)
    data["prev_logprobs"].fill_(-1.0)
    data["generation_logprobs"].fill_(-1.0 - delta)
    data["token_mask"][0, -1] = 0
    data["generation_logprobs"][0, -1] = -100.0
    data["token_mask"][1].zero_()
    data["generation_logprobs"].requires_grad_()
    current = torch.full((2, length + 1), -1.0 + math.log(0.9), requires_grad=True)
    loss_fn = ClippedPGLossFn(
        ClippedPGLossConfig(
            reference_policy_kl_penalty=0.0,
            use_importance_sampling_correction=True,
            sequence_level_importance_ratios=True,
            normalization="sequence_mean",
            sequence_is_log_ratio_reduction=reduction,
            truncated_importance_sampling_type="tis",
            truncated_importance_sampling_ratio=2.0,
        )
    )
    loss, metrics = loss_fn(
        next_token_logprobs=current,
        data=data,
        global_valid_seqs=torch.tensor(1),
        global_valid_toks=torch.tensor(length),
    )
    assert metrics["sampling_importance_ratio"] == pytest.approx(expected)
    assert metrics["is_oob_ratio"] == pytest.approx(float(expected == 2.0))
    assert loss.item() == pytest.approx(-0.9 * expected)
    loss.backward()
    assert data["generation_logprobs"].grad is None
    assert current.grad[0, :length].sum().item() == pytest.approx(-0.9 * expected)
    assert current.grad[0, -1] == 0
    assert torch.count_nonzero(current.grad[1]) == 0


@pytest.mark.parametrize("sequence_ratios,correction", [(False, True), (True, False)])
def test_mean_sequence_correction_requires_both_flags(
    sequence_ratios: bool, correction: bool
) -> None:
    cfg = ClippedPGLossConfig(
        normalization="sequence_mean",
        sequence_level_importance_ratios=sequence_ratios,
        use_importance_sampling_correction=correction,
        sequence_is_log_ratio_reduction="mean",
    )
    with pytest.raises(
        ValueError, match="sequence_is_log_ratio_reduction=mean requires"
    ):
        check_common(
            MasterConfig.model_construct(grpo=GRPOConfig(), loss_fn=cfg),
            entrypoint=EntryPoint.GRPO,
        )
