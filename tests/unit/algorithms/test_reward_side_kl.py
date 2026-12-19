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

"""Reward-side reference KL (``loss_fn.use_kl_in_reward``) for GRPO and GDPO."""

from typing import Literal

import pytest
import torch

from nemo_rl.algorithms.advantage_estimator import (
    AdvEstimatorConfig,
    RewardKLPenalty,
    create_advantage_estimator,
)
from nemo_rl.algorithms.loss import ClippedPGLossConfig, ClippedPGLossFn
from nemo_rl.algorithms.utils import calculate_kl
from nemo_rl.distributed.batched_data_dict import BatchedDataDict

KL_COEF = 0.3
GROUPS, GROUP_SIZE, SEQ = 3, 4, 6
BATCH = GROUPS * GROUP_SIZE
EstimatorName = Literal["grpo", "gdpo"]


def _loss_config(
    *,
    use_kl_in_reward: bool,
    coef: float = KL_COEF,
    kl_type: Literal["k1", "k2", "k3"] = "k3",
    kl_input_clamp_value: float | None = 20.0,
    kl_output_clamp_value: float | None = 10.0,
) -> ClippedPGLossConfig:
    return ClippedPGLossConfig(
        use_kl_in_reward=use_kl_in_reward,
        reference_policy_kl_penalty=coef,
        reference_policy_kl_type=kl_type,
        kl_input_clamp_value=kl_input_clamp_value,
        kl_output_clamp_value=kl_output_clamp_value,
    )


def _inputs(
    seed: int = 0,
) -> tuple[
    torch.Tensor,
    dict[str, torch.Tensor],
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    gen = torch.Generator().manual_seed(seed)
    prompt_ids = torch.arange(GROUPS).repeat_interleave(GROUP_SIZE).unsqueeze(-1)
    # Two reward components with distinct scales, matching GDPO's multi-reward setting.
    components = {
        "reward/correctness": torch.randint(0, 2, (BATCH,), generator=gen).float(),
        "reward/format": torch.rand(BATCH, generator=gen) * 5.0,
    }
    mask = torch.ones(BATCH, SEQ)
    mask[:, 0] = 0  # prompt position
    mask[3, 4:] = 0  # short response
    logprobs_policy = -torch.rand(BATCH, SEQ, generator=gen) * 2.0
    logprobs_reference = logprobs_policy + torch.randn(BATCH, SEQ, generator=gen) * 0.5
    return prompt_ids, components, mask, logprobs_policy, logprobs_reference


def _compute_advantages(
    name: EstimatorName,
    loss_config: ClippedPGLossConfig,
    *,
    scale: float = 1.0,
    valid_mask: torch.Tensor | None = None,
    logprobs_policy: torch.Tensor | None = None,
    logprobs_reference: torch.Tensor | None = None,
) -> torch.Tensor:
    prompt_ids, components, mask, _, _ = _inputs()
    estimator = create_advantage_estimator(AdvEstimatorConfig(name=name), loss_config)
    batch = {key: value * scale for key, value in components.items()}
    rewards = batch["reward/correctness"] + batch["reward/format"]
    advantages = estimator.compute_advantage(
        prompt_ids=prompt_ids,
        rewards=rewards,
        mask=mask,
        repeated_batch=batch,
        valid_mask=valid_mask,
        logprobs_policy=logprobs_policy,
        logprobs_reference=logprobs_reference,
    )
    assert isinstance(advantages, torch.Tensor)
    return advantages


def _expected_penalty(
    mask: torch.Tensor,
    logprobs_policy: torch.Tensor,
    logprobs_reference: torch.Tensor,
    coef: float = KL_COEF,
) -> torch.Tensor:
    kl = calculate_kl(
        logprobs_policy,
        logprobs_reference,
        kl_type="k3",
        input_clamp_value=20.0,
        output_clamp_value=10.0,
    )
    return coef * kl * mask


def _run_loss_and_grad(
    name: EstimatorName, loss_config: ClippedPGLossConfig
) -> tuple[torch.Tensor, torch.Tensor, dict[str, float], torch.Tensor]:
    """Run estimator -> ClippedPGLossFn forward/backward and return training signals."""
    _, _, mask, logprobs_policy, logprobs_reference = _inputs()
    advantages = _compute_advantages(
        name,
        loss_config,
        logprobs_policy=logprobs_policy,
        logprobs_reference=logprobs_reference,
    )
    curr_logprobs = logprobs_policy[:, 1:].detach().clone().requires_grad_(True)
    data = BatchedDataDict(
        {
            "advantages": advantages,
            "prev_logprobs": logprobs_policy,
            "generation_logprobs": logprobs_policy.clone(),
            "reference_policy_logprobs": logprobs_reference,
            "token_mask": mask,
            "sample_mask": torch.ones(BATCH),
        }
    )
    loss_fn = ClippedPGLossFn(loss_config)
    loss, metrics = loss_fn(
        next_token_logprobs=curr_logprobs,
        data=data,
        global_valid_seqs=torch.tensor(float(BATCH)),
        global_valid_toks=mask[:, 1:].sum(),
    )
    loss.backward()
    assert curr_logprobs.grad is not None
    return advantages, loss.detach(), metrics, curr_logprobs.grad.detach().clone()


@pytest.mark.parametrize("name", ["grpo", "gdpo"])
def test_nonzero_coefficient_subtracts_token_level_kl_once(name: EstimatorName) -> None:
    _, _, mask, logprobs_policy, logprobs_reference = _inputs()

    baseline = _compute_advantages(
        name,
        _loss_config(use_kl_in_reward=True, coef=0.0),
        logprobs_policy=logprobs_policy,
        logprobs_reference=logprobs_reference,
    )
    shaped = _compute_advantages(
        name,
        _loss_config(use_kl_in_reward=True),
        logprobs_policy=logprobs_policy,
        logprobs_reference=logprobs_reference,
    )

    penalty = _expected_penalty(mask, logprobs_policy, logprobs_reference)
    assert penalty.abs().sum() > 0
    torch.testing.assert_close(baseline - shaped, penalty)
    torch.testing.assert_close(shaped[mask == 0], baseline[mask == 0])


@pytest.mark.parametrize("name", ["grpo", "gdpo"])
def test_nonzero_coefficient_affects_training_signal_once_and_zero_preserves_baseline(
    name: EstimatorName,
) -> None:
    """Verify end-to-end training signal (loss, metrics, and gradients) for GRPO and GDPO."""
    _, _, mask, logprobs_policy, logprobs_reference = _inputs()
    valid_next_mask = mask[:, 1:]
    valid_toks = valid_next_mask.sum()
    expected_token_penalty = _expected_penalty(
        mask, logprobs_policy, logprobs_reference
    )[:, 1:]
    expected_mean_penalty = expected_token_penalty.sum() / valid_toks

    adv_base, loss_base, metrics_base, grad_base = _run_loss_and_grad(
        name, _loss_config(use_kl_in_reward=False, coef=0.0)
    )
    adv_zero_reward_kl, loss_zero_reward_kl, metrics_zero_reward_kl, grad_zero = (
        _run_loss_and_grad(name, _loss_config(use_kl_in_reward=True, coef=0.0))
    )

    # Zero coefficient with use_kl_in_reward=True preserves the baseline exactly.
    torch.testing.assert_close(adv_zero_reward_kl, adv_base)
    torch.testing.assert_close(loss_zero_reward_kl, loss_base)
    torch.testing.assert_close(grad_zero, grad_base)
    assert metrics_zero_reward_kl["kl_penalty"] == 0.0

    # Nonzero coefficient with use_kl_in_reward=True shifts the actor loss and
    # per-token logprob gradient by +coef * KL exactly once, with zero loss-side KL.
    _, loss_reward_kl, metrics_reward_kl, grad_reward_kl = _run_loss_and_grad(
        name, _loss_config(use_kl_in_reward=True, coef=KL_COEF)
    )
    assert metrics_reward_kl["kl_penalty"] == 0.0
    torch.testing.assert_close(loss_reward_kl - loss_base, expected_mean_penalty)
    torch.testing.assert_close(
        grad_reward_kl - grad_base, expected_token_penalty / valid_toks
    )

    # Nonzero coefficient with use_kl_in_reward=False leaves advantages untouched
    # and applies the KL penalty once on the loss side instead.
    adv_loss_kl, loss_loss_kl, metrics_loss_kl, _ = _run_loss_and_grad(
        name, _loss_config(use_kl_in_reward=False, coef=KL_COEF)
    )
    torch.testing.assert_close(adv_loss_kl, adv_base)
    assert metrics_loss_kl["kl_penalty"] == pytest.approx(
        float(expected_mean_penalty / KL_COEF), rel=1e-5
    )
    torch.testing.assert_close(loss_loss_kl - loss_base, expected_mean_penalty)


@pytest.mark.parametrize("name", ["grpo", "gdpo"])
def test_zero_coefficient_preserves_baseline_without_logprobs(
    name: EstimatorName,
) -> None:
    _, _, _, logprobs_policy, logprobs_reference = _inputs()
    plain = _compute_advantages(name, _loss_config(use_kl_in_reward=False, coef=0.0))
    torch.testing.assert_close(
        _compute_advantages(name, _loss_config(use_kl_in_reward=True, coef=0.0)), plain
    )
    torch.testing.assert_close(
        _compute_advantages(
            name,
            _loss_config(use_kl_in_reward=True, coef=0.0),
            logprobs_policy=logprobs_policy,
            logprobs_reference=logprobs_reference,
        ),
        plain,
    )


@pytest.mark.parametrize("name", ["grpo", "gdpo"])
def test_estimator_is_inert_when_penalty_stays_in_the_loss(
    name: EstimatorName,
) -> None:
    _, _, _, logprobs_policy, logprobs_reference = _inputs()
    plain = _compute_advantages(name, _loss_config(use_kl_in_reward=False, coef=0.0))
    torch.testing.assert_close(
        _compute_advantages(
            name,
            _loss_config(use_kl_in_reward=False),
            logprobs_policy=logprobs_policy,
            logprobs_reference=logprobs_reference,
        ),
        plain,
    )


def test_gdpo_penalty_is_not_rescaled_by_reward_scale() -> None:
    """The KL is subtracted after GDPO's per-component and batch normalization."""
    _, _, _, logprobs_policy, logprobs_reference = _inputs()
    penalties = []
    for scale in (1.0, 100.0):
        baseline = _compute_advantages(
            "gdpo",
            _loss_config(use_kl_in_reward=True, coef=0.0),
            scale=scale,
            logprobs_policy=logprobs_policy,
            logprobs_reference=logprobs_reference,
        )
        shaped = _compute_advantages(
            "gdpo",
            _loss_config(use_kl_in_reward=True),
            scale=scale,
            logprobs_policy=logprobs_policy,
            logprobs_reference=logprobs_reference,
        )
        penalties.append(baseline - shaped)
    torch.testing.assert_close(penalties[0], penalties[1])


def test_gdpo_penalty_applies_when_every_row_but_one_is_excluded() -> None:
    """The degenerate-batch branch must not skip the penalty either."""
    _, _, mask, logprobs_policy, logprobs_reference = _inputs()
    valid_mask = torch.zeros(BATCH)
    valid_mask[0] = 1.0
    baseline = _compute_advantages(
        "gdpo",
        _loss_config(use_kl_in_reward=True, coef=0.0),
        valid_mask=valid_mask,
        logprobs_policy=logprobs_policy,
        logprobs_reference=logprobs_reference,
    )
    shaped = _compute_advantages(
        "gdpo",
        _loss_config(use_kl_in_reward=True),
        valid_mask=valid_mask,
        logprobs_policy=logprobs_policy,
        logprobs_reference=logprobs_reference,
    )
    assert baseline.abs().sum() == 0
    torch.testing.assert_close(
        baseline - shaped,
        _expected_penalty(mask, logprobs_policy, logprobs_reference),
    )


@pytest.mark.parametrize("name", ["grpo", "gdpo"])
def test_tokens_outside_the_policy_support_get_no_penalty(
    name: EstimatorName,
) -> None:
    _, _, _, logprobs_policy, logprobs_reference = _inputs()
    logprobs_policy = logprobs_policy.clone()
    logprobs_policy[1, 2] = float("-inf")  # inside the mask, outside top-k/top-p
    logprobs_policy[3, 5] = float("-inf")  # outside the mask
    logprobs_reference = logprobs_reference.clone()
    logprobs_reference[0, 0] = float("nan")  # masked prompt token must be sanitized

    baseline = _compute_advantages(
        name,
        _loss_config(use_kl_in_reward=True, coef=0.0),
        logprobs_policy=logprobs_policy,
        logprobs_reference=logprobs_reference,
    )
    shaped = _compute_advantages(
        name,
        _loss_config(use_kl_in_reward=True),
        logprobs_policy=logprobs_policy,
        logprobs_reference=logprobs_reference,
    )

    assert torch.isfinite(shaped).all()
    assert shaped[1, 2] == baseline[1, 2]
    assert shaped[3, 5] == baseline[3, 5]
    assert shaped[0, 0] == baseline[0, 0]
    assert shaped[1, 3] != baseline[1, 3]


@pytest.mark.parametrize("name", ["grpo", "gdpo"])
@pytest.mark.parametrize("missing", ["logprobs_policy", "logprobs_reference"])
def test_missing_logprobs_fail_loudly_instead_of_dropping_the_penalty(
    name: EstimatorName, missing: str
) -> None:
    _, _, _, logprobs_policy, logprobs_reference = _inputs()
    policy_arg = None if missing == "logprobs_policy" else logprobs_policy
    ref_arg = None if missing == "logprobs_reference" else logprobs_reference
    with pytest.raises(ValueError, match="needs policy and reference logprobs"):
        _compute_advantages(
            name,
            _loss_config(use_kl_in_reward=True),
            logprobs_policy=policy_arg,
            logprobs_reference=ref_arg,
        )


def test_mismatched_logprob_shape_is_rejected() -> None:
    penalty = RewardKLPenalty(_loss_config(use_kl_in_reward=True))
    mask = torch.ones(2, 5)
    with pytest.raises(ValueError, match="must match the response mask shape"):
        penalty.apply(
            torch.zeros(2, 5),
            mask=mask,
            logprobs_policy=torch.zeros(2, 4),
            logprobs_reference=torch.zeros(2, 5),
        )


@pytest.mark.parametrize(
    ("kl_type", "expected_clamped_kl"),
    [
        # logr = ref - policy = [0.0, 0.5, 4.0, -8.0], clamped to [-1.0, 1.0] -> [0.0, 0.5, 1.0, -1.0]
        # k1 = -logr -> [0.0, -0.5, -1.0, 1.0], clamped to [-0.5, 0.5] -> [0.0, -0.5, -0.5, 0.5]
        ("k1", [0.0, -0.5, -0.5, 0.5]),
        # k2 = logr^2 / 2 -> [0.0, 0.125, 0.5, 0.5], clamped to [-0.5, 0.5]
        ("k2", [0.0, 0.125, 0.5, 0.5]),
        # k3 = exp(logr) - 1 - logr -> [0.0, exp(0.5)-1.5, e-2 (>0.5), 1/e (>0.3678)]
        (
            "k3",
            [
                0.0,
                float(torch.exp(torch.tensor(0.5)) - 1.5),
                0.5,
                float(torch.exp(torch.tensor(-1.0))),
            ],
        ),
    ],
)
def test_penalty_follows_closed_form_kl_estimator_and_clamps(
    kl_type: Literal["k1", "k2", "k3"], expected_clamped_kl: list[float]
) -> None:
    config = _loss_config(
        use_kl_in_reward=True,
        kl_type=kl_type,
        kl_input_clamp_value=1.0,
        kl_output_clamp_value=0.5,
    )
    mask = torch.ones(1, 4)
    policy = torch.tensor([[-1.0, -1.0, -1.0, -1.0]])
    reference = torch.tensor([[-1.0, -0.5, 3.0, -9.0]])
    shaped = RewardKLPenalty(config).apply(
        torch.zeros(1, 4),
        mask=mask,
        logprobs_policy=policy,
        logprobs_reference=reference,
    )
    expected = -KL_COEF * torch.tensor([expected_clamped_kl])
    torch.testing.assert_close(shaped, expected)
