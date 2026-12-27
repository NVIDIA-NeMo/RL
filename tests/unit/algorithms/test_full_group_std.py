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

from nemo_rl.algorithms.advantage_estimator import (
    AdvEstimatorConfig,
    GRPOAdvantageEstimator,
)
from nemo_rl.algorithms.grpo import GRPOConfig, MasterConfig
from nemo_rl.algorithms.loss import ClippedPGLossConfig
from nemo_rl.algorithms.opd import OnPolicyDistillationConfig
from nemo_rl.algorithms.utils import calculate_baseline_and_std_per_prompt
from nemo_rl.config import EntryPoint
from nemo_rl.config.validation.incompatible_checks.algo import check_common


@pytest.mark.parametrize(
    "values",
    [[0.8] * 64, [0.8] * 63 + [0.9], [-2.0, 0.0, 0.25, 1.0], [0.8] * 63 + [0.80001]],
)
def test_full_group_std_preserves_leave_one_out_mean(values):
    rewards = torch.tensor(values)
    groups = torch.zeros((len(values), 1), dtype=torch.long)
    baseline, std, _ = calculate_baseline_and_std_per_prompt(
        groups, rewards, torch.ones_like(rewards), full_group_std=True
    )
    expected_baseline = torch.stack(
        [torch.cat((rewards[:i], rewards[i + 1 :])).mean() for i in range(len(values))]
    )
    torch.testing.assert_close(baseline, expected_baseline)
    torch.testing.assert_close(
        std,
        (rewards.std() if min(values) != max(values) else torch.tensor(0.0)).expand_as(
            std
        ),
    )


def test_full_group_std_masks_invalid_rewards_and_distinguishes_groups():
    rewards = torch.tensor([0.8, 0.9, -100.0, 0.8, 0.8])
    groups = torch.tensor([[0], [0], [0], [1], [1]])
    valid = torch.tensor([1, 1, 0, 1, 1])
    baseline, std, _ = calculate_baseline_and_std_per_prompt(
        groups, rewards, valid, full_group_std=True
    )
    torch.testing.assert_close(baseline[:2], torch.tensor([0.9, 0.8]))
    torch.testing.assert_close(std[:3], rewards[:2].std().expand(3))
    assert torch.equal(std[3:], torch.zeros(2))


def test_grpo_full_group_outlier_advantage_and_legacy_default():
    rewards = torch.tensor([0.8] * 63 + [0.9])
    groups = torch.zeros((64, 1), dtype=torch.long)
    mask = torch.ones((64, 3))
    estimator = GRPOAdvantageEstimator(
        AdvEstimatorConfig(
            full_group_std=True, normalize_rewards=True, use_leave_one_out_baseline=True
        ),
        ClippedPGLossConfig(),
    )
    advantage = estimator.compute_advantage(groups, rewards, mask)
    assert advantage[-1, 0].item() == pytest.approx(8.0, abs=0.001)
    torch.testing.assert_close(advantage[:, 0], advantage[:, 2])
    legacy = GRPOAdvantageEstimator(
        AdvEstimatorConfig(normalize_rewards=True, use_leave_one_out_baseline=True),
        ClippedPGLossConfig(),
    )
    assert legacy.compute_advantage(groups, rewards, mask)[
        -1, 0
    ].item() == pytest.approx(0.1, abs=1e-6)


def _check_estimator(**settings) -> None:
    estimator = AdvEstimatorConfig(**settings)
    config = MasterConfig.model_construct(
        grpo=GRPOConfig(adv_estimator=estimator),
        on_policy_distillation=OnPolicyDistillationConfig(
            enabled=estimator.name == "opd"
        ),
        loss_fn=ClippedPGLossConfig(),
    )
    check_common(config, entrypoint=EntryPoint.GRPO)


@pytest.mark.parametrize("name", ["gdpo", "opd", "reinforce_plus_plus"])
def test_full_group_std_rejects_non_grpo_estimators(name):
    with pytest.raises(ValueError, match="only supported for name='grpo'"):
        _check_estimator(name=name, full_group_std=True)
    _check_estimator(name=name)


def test_full_group_std_requires_normalize_rewards():
    with pytest.raises(ValueError, match="requires normalize_rewards=true"):
        _check_estimator(full_group_std=True, normalize_rewards=False)
    _check_estimator(normalize_rewards=False)


@pytest.mark.parametrize("full_group_std", [True, False])
def test_full_group_std_requires_leave_one_out_baseline(full_group_std):
    with pytest.raises(ValueError, match="requires use_leave_one_out_baseline=true"):
        _check_estimator(
            full_group_std=full_group_std, use_leave_one_out_baseline=False
        )
    _check_estimator(use_leave_one_out_baseline=False)


@pytest.mark.parametrize("valid", [[1] * 64, [0] * 64, [1] + [0] * 63])
def test_full_group_constant_or_undersized_advantages_are_exactly_zero(valid):
    estimator = GRPOAdvantageEstimator(
        AdvEstimatorConfig(
            full_group_std=True, normalize_rewards=True, use_leave_one_out_baseline=True
        ),
        ClippedPGLossConfig(),
    )
    advantage = estimator.compute_advantage(
        torch.zeros((64, 1), dtype=torch.long),
        torch.full((64,), 0.8),
        torch.ones((64, 2)),
        valid_mask=torch.tensor(valid),
    )
    assert torch.equal(advantage, torch.zeros_like(advantage))


def test_full_group_std_is_computed_per_group_id():
    rewards = torch.tensor([0.0, 1.0, 2.0, 10.0, 10.0, 10.0])
    groups = torch.tensor([0, 0, 0, 1, 1, 1])
    baseline, std, _ = calculate_baseline_and_std_per_prompt(
        groups.unsqueeze(-1),
        rewards,
        torch.ones_like(rewards),
        full_group_std=True,
    )
    torch.testing.assert_close(
        baseline, torch.tensor([1.5, 1.0, 0.5, 10.0, 10.0, 10.0])
    )
    torch.testing.assert_close(std, torch.tensor([1.0, 1.0, 1.0, 0.0, 0.0, 0.0]))
