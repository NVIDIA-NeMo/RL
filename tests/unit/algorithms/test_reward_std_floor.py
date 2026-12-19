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

"""grpo.adv_estimator.reward_std_floor: floor the group reward std when normalizing advantages."""

import pytest
import torch
from pydantic import ValidationError

from nemo_rl.algorithms.advantage_estimator import (
    AdvEstimatorConfig,
    GDPOAdvantageEstimator,
    GRPOAdvantageEstimator,
    floor_reward_std,
)
from nemo_rl.algorithms.grpo import GRPOConfig
from nemo_rl.algorithms.utils import calculate_baseline_and_std_per_prompt

FLOOR = 0.1
GROUP = 16
EPS = 1e-6
# Non-dyadic tie values: their float32 leave-one-out variance does not cancel to 0.
TIE_VALUES = [0.1, 0.15, 0.2, 0.3, 0.33, 0.45, 0.6, 0.7, 0.85, 0.9, 0.123, 0.4567]
ODD_VALUES = [0.0, 0.25, 0.5, 0.8, 1.0]


def _grpo(
    floor: float | None,
    normalize: bool = True,
    leave_one_out: bool = True,
    full_group_std: bool | None = None,
) -> GRPOAdvantageEstimator:
    config = AdvEstimatorConfig(
        normalize_rewards=normalize,
        use_leave_one_out_baseline=leave_one_out,
        full_group_std=full_group_std,
        reward_std_floor=floor,
    )
    return GRPOAdvantageEstimator(config, loss_config=None)


def _unfloored_grpo_advantage(prompt_ids, rewards, valid_mask, leave_one_out):
    """The GRPO estimator's normalization before reward_std_floor existed."""
    baseline, std, is_trivial = calculate_baseline_and_std_per_prompt(
        prompt_ids, rewards, valid_mask, leave_one_out_baseline=leave_one_out
    )
    advantages = (rewards - baseline).unsqueeze(-1)
    normalize_mask = (std > 0) & ~is_trivial
    advantages[normalize_mask] = advantages[normalize_mask] / (
        std.unsqueeze(-1)[normalize_mask] + EPS
    )
    return advantages


def _tie_group(tie: float, odd: float, odd_row: int = 3) -> torch.Tensor:
    rewards = torch.full((GROUP,), tie, dtype=torch.float32)
    rewards[odd_row] = odd
    return rewards


def _row_advantages(estimator, prompt_ids, rewards, valid_mask=None, **kwargs):
    mask = torch.ones(rewards.shape[0], 3)
    advantages = estimator.compute_advantage(
        prompt_ids, rewards, mask, valid_mask=valid_mask, **kwargs
    )
    assert advantages.shape == mask.shape
    return advantages[:, 0]


def _random_batch(seed: int):
    generator = torch.Generator().manual_seed(seed)
    groups = 6
    prompt_ids = torch.arange(groups).repeat_interleave(GROUP).unsqueeze(-1)
    # Judge-like scores: multiples of 1/7, 1/9 and 1/13 (non-dyadic), with ties.
    denominators = torch.tensor([7.0, 9.0, 13.0])
    denominator = denominators[
        torch.randint(0, 3, (groups * GROUP,), generator=generator)
    ]
    numerator = torch.floor(
        torch.rand(groups * GROUP, generator=generator) * (denominator + 1)
    )
    rewards = (numerator / denominator).float()
    rewards[:GROUP] = 0.33  # one all-tied group
    rewards[GROUP : 2 * GROUP] = 0.33  # one exactly tied group but one row
    rewards[GROUP + 5] = 1.0
    rewards[2 * GROUP : 3 * GROUP] = 0.33  # one nearly tied group
    rewards[2 * GROUP + 5] = 1.0
    rewards[2 * GROUP + 6] = 0.34
    valid_mask = (torch.rand(groups * GROUP, generator=generator) > 0.2).float()
    return prompt_ids, rewards, valid_mask


@pytest.mark.parametrize("leave_one_out", [True, False])
@pytest.mark.parametrize("seed", range(5))
def test_floor_off_is_bit_identical_to_unfloored(
    seed: int, leave_one_out: bool
) -> None:
    prompt_ids, rewards, valid_mask = _random_batch(seed)
    reference = _unfloored_grpo_advantage(
        prompt_ids, rewards, valid_mask, leave_one_out
    )
    advantages = _row_advantages(
        _grpo(None, leave_one_out=leave_one_out), prompt_ids, rewards, valid_mask
    )
    assert advantages.dtype == torch.float32
    assert torch.equal(advantages, reference[:, 0])


def test_near_tie_blows_up_without_floor() -> None:
    """A comparison set that is nearly, not exactly, tied escapes the exact-tie rule."""
    prompt_ids = torch.zeros(GROUP, 1, dtype=torch.long)
    rewards = _tie_group(0.33, 1.0)
    rewards[7] = 0.34
    off = _row_advantages(_grpo(None), prompt_ids, rewards)
    on = _row_advantages(_grpo(FLOOR), prompt_ids, rewards)
    reward_range = (rewards.max() - rewards.min()).item()
    assert off.abs().max().item() > 100.0
    assert on.abs().max().item() <= reward_range / FLOOR + 1e-5
    assert torch.isfinite(on).all()


@pytest.mark.parametrize("tie", TIE_VALUES)
@pytest.mark.parametrize("odd", ODD_VALUES)
def test_floor_bounds_the_exact_tie_group(tie: float, odd: float) -> None:
    prompt_ids = torch.zeros(GROUP, 1, dtype=torch.long)
    rewards = _tie_group(tie, odd)
    advantages = _row_advantages(_grpo(FLOOR), prompt_ids, rewards)
    reward_range = (rewards.max() - rewards.min()).item()
    assert advantages.dtype == torch.float32
    assert torch.isfinite(advantages).all()
    assert advantages.abs().max().item() <= reward_range / FLOOR + 1e-5
    # The odd row's comparison rewards are all equal, so it is divided by the
    # floor (unfloored, it would keep its raw reward-scale advantage).
    baseline, _, is_trivial = calculate_baseline_and_std_per_prompt(
        prompt_ids, rewards, torch.ones(GROUP), leave_one_out_baseline=True
    )
    assert is_trivial[3]
    expected_odd = (rewards[3] - baseline[3]) / (torch.tensor(FLOOR) + EPS)
    torch.testing.assert_close(advantages[3], expected_odd)
    if odd != tie:
        assert torch.sign(advantages[3]) == torch.sign(torch.tensor(odd - tie))


def test_floor_ignores_rounding_noise_on_trivial_rows() -> None:
    """A floor below float32 rounding noise still floors an all-equal comparison set."""
    prompt_ids = torch.zeros(GROUP, 1, dtype=torch.long)
    tiny_floor = 1e-7
    for tie in TIE_VALUES:
        rewards = _tie_group(tie, 1.0)
        baseline, std, is_trivial = calculate_baseline_and_std_per_prompt(
            prompt_ids, rewards, torch.ones(GROUP), leave_one_out_baseline=True
        )
        advantages = _row_advantages(_grpo(tiny_floor), prompt_ids, rewards)
        expected = (rewards[3] - baseline[3]) / (torch.tensor(tiny_floor) + EPS)
        torch.testing.assert_close(advantages[3], expected)
        assert is_trivial[3]
        if std[3] > tiny_floor:
            # Dividing by the noise instead would give a different value.
            noisy = (rewards[3] - baseline[3]) / (std[3] + EPS)
            assert not torch.isclose(advantages[3], noisy)


def test_all_tied_group_stays_near_zero_with_floor() -> None:
    prompt_ids = torch.zeros(GROUP, 1, dtype=torch.long)
    for tie in TIE_VALUES:
        rewards = torch.full((GROUP,), tie, dtype=torch.float32)
        advantages = _row_advantages(_grpo(FLOOR), prompt_ids, rewards)
        assert advantages.abs().max().item() < 1e-5


@pytest.mark.parametrize("floor", [0.1, 0.01])
def test_floor_amplifies_lone_binary_outliers(floor: float) -> None:
    """Deliberate trade-off: with leave-one-out, a lone success or failure in a
    binary group has an all-equal comparison set, so it is divided by the floor
    (|A| = 1 / floor) instead of keeping its raw +-1; a smaller floor amplifies
    it more. Its siblings have spread above the floor and are unchanged."""
    one_of_8, seven_of_8 = torch.zeros(8), torch.ones(8)
    one_of_8[0], seven_of_8[0] = 1.0, 0.0
    rewards = torch.cat([one_of_8, seven_of_8, torch.tensor([1.0, 0.0])])
    prompt_ids = torch.tensor([[0]] * 8 + [[1]] * 8 + [[2]] * 2)
    advantages = _row_advantages(_grpo(floor), prompt_ids, rewards)
    lone = 1.0 / (floor + EPS)
    # Siblings: +-(1/7) / std({1, 0 x 6}) = +-1/sqrt(7) ~ 0.378, above both floors.
    sibling = (1 / 7) / ((1 / 7) ** 0.5 + EPS)
    expected = torch.tensor(
        [lone] + [-sibling] * 7 + [-lone] + [sibling] * 7 + [lone, -lone]
    )
    torch.testing.assert_close(advantages, expected)


@pytest.mark.parametrize("leave_one_out", [True, False])
def test_groups_with_real_spread_are_unchanged(leave_one_out: bool) -> None:
    # Two groups whose every (leave-one-out) std is well above the floor.
    rewards = torch.tensor(
        [0.0, 0.25, 0.5, 1.0, 0.75, 0.1, 0.9, 0.33]
        + [1 / 7, 3 / 7, 6 / 7, 0.0, 1.0, 2 / 9, 5 / 9, 8 / 9],
        dtype=torch.float32,
    )
    prompt_ids = torch.tensor([[0]] * 8 + [[1]] * 8)
    _, std, _ = calculate_baseline_and_std_per_prompt(
        prompt_ids, rewards, torch.ones(16), leave_one_out_baseline=leave_one_out
    )
    assert std.min().item() > FLOOR
    off = _row_advantages(_grpo(None, leave_one_out=leave_one_out), prompt_ids, rewards)
    on = _row_advantages(_grpo(FLOOR, leave_one_out=leave_one_out), prompt_ids, rewards)
    assert torch.equal(on, off)


def test_mixed_batch_only_rows_below_the_floor_change() -> None:
    spread = torch.tensor([0.0, 0.25, 0.5, 1.0, 0.75, 0.1, 0.9, 0.33])
    near_tie = torch.full((8,), 0.33)
    near_tie[2] = 0.9
    near_tie[5] = 0.335
    rewards = torch.cat([spread, near_tie]).float()
    prompt_ids = torch.tensor([[0]] * 8 + [[1]] * 8)
    baseline, std, _ = calculate_baseline_and_std_per_prompt(
        prompt_ids, rewards, torch.ones(16), leave_one_out_baseline=True
    )
    off = _row_advantages(_grpo(None), prompt_ids, rewards)
    on = _row_advantages(_grpo(FLOOR), prompt_ids, rewards)
    above = std >= FLOOR
    assert above[:8].all() and not above.all()
    assert torch.equal(on[above], off[above])
    expected_below = (rewards - baseline)[~above] / (torch.tensor(FLOOR) + EPS)
    torch.testing.assert_close(on[~above], expected_below)


def test_invalid_rows_still_excluded_with_floor() -> None:
    prompt_ids = torch.zeros(4, 1, dtype=torch.long)
    rewards = torch.tensor([1.0, 3.0, 2.0, 100.0])
    valid_mask = torch.tensor([1.0, 1.0, 1.0, 0.0])
    advantages = _row_advantages(
        _grpo(FLOOR, leave_one_out=False), prompt_ids, rewards, valid_mask
    )
    # Baseline and std over the valid rows only: mean 2, std 1 (> floor).
    torch.testing.assert_close(
        advantages[:3], torch.tensor([-1.0, 1.0, 0.0]) / (1.0 + EPS)
    )


def test_floor_applies_only_to_rows_selected_by_normalize_rows() -> None:
    """grpo.agent_overrides: rows left unnormalized keep their raw advantage."""
    prompt_ids = torch.tensor([[0]] * GROUP + [[1]] * GROUP)
    rewards = torch.cat([_tie_group(0.33, 1.0), _tie_group(0.45, 0.0)])
    normalize_rows = torch.tensor([True] * GROUP + [False] * GROUP)
    for normalize in (True, False):
        advantages = _row_advantages(
            _grpo(FLOOR, normalize=normalize),
            prompt_ids,
            rewards,
            normalize_rows=normalize_rows,
        )
        floored = _row_advantages(_grpo(FLOOR), prompt_ids, rewards)
        raw = _row_advantages(_grpo(None, normalize=False), prompt_ids, rewards)
        assert torch.equal(advantages[:GROUP], floored[:GROUP])
        assert torch.equal(advantages[GROUP:], raw[GROUP:])


def test_floor_composes_with_full_group_std() -> None:
    prompt_ids = torch.tensor([[0]] * GROUP + [[1]] * GROUP + [[2]] * GROUP)
    near_tie = _tie_group(0.33, 0.34)
    spread = (torch.arange(GROUP, dtype=torch.float32) % 5) / 4
    all_tied = torch.full((GROUP,), 0.45)
    rewards = torch.cat([near_tie, spread, all_tied])
    baseline, std, _ = calculate_baseline_and_std_per_prompt(
        prompt_ids,
        rewards,
        torch.ones(3 * GROUP),
        leave_one_out_baseline=True,
        full_group_std=True,
    )
    assert std[0] < FLOOR < std[GROUP]
    off = _row_advantages(_grpo(None, full_group_std=True), prompt_ids, rewards)
    on = _row_advantages(_grpo(FLOOR, full_group_std=True), prompt_ids, rewards)
    # The near-tie group's shared std is floored; the spread group is unchanged.
    torch.testing.assert_close(
        on[:GROUP], (rewards - baseline)[:GROUP] / (torch.tensor(FLOOR) + EPS)
    )
    assert torch.equal(on[GROUP : 2 * GROUP], off[GROUP : 2 * GROUP])
    # A group whose valid rewards are all equal still gets exact zeros.
    assert torch.equal(on[2 * GROUP :], torch.zeros(GROUP))


def test_floor_reward_std_is_nan_and_zero_safe() -> None:
    std = torch.tensor(
        [float("nan"), 0.0, -0.0, 1.3e-4, -1e-3, FLOOR, 0.5, float("inf"), 0.5],
        dtype=torch.float32,
    )
    trivial = torch.tensor([False] * 8 + [True])
    floored = floor_reward_std(std, trivial, FLOOR)
    assert floored.dtype == torch.float32
    expected = torch.tensor(
        [FLOOR] * 5 + [FLOOR, 0.5, float("inf"), FLOOR], dtype=torch.float32
    )
    assert torch.equal(floored, expected)


def test_gdpo_floor_bounds_each_component() -> None:
    prompt_ids = torch.zeros(GROUP, 1, dtype=torch.long)
    # Component a is near-tied (its odd row's comparison rewards are all equal);
    # component b has real spread (every std above the floor). GDPO
    # re-standardizes the sum, which hides the scale of a lone outlier, so b is
    # what makes the floor visible.
    spread = (torch.arange(GROUP, dtype=torch.float32) % 5) / 4
    batch = {"reward/a": _tie_group(0.33, 1.0), "reward/b": spread}
    mask = torch.ones(GROUP, 2)
    _, spread_std, _ = calculate_baseline_and_std_per_prompt(
        prompt_ids, spread, torch.ones(GROUP), leave_one_out_baseline=True
    )
    assert spread_std.min().item() > FLOOR

    def run(floor):
        config = AdvEstimatorConfig(
            name="gdpo", normalize_rewards=True, reward_std_floor=floor
        )
        return GDPOAdvantageEstimator(config, None).compute_advantage(
            prompt_ids, None, mask, repeated_batch=batch
        )

    on, off = run(FLOOR), run(None)
    assert torch.isfinite(on).all()
    # GDPO re-standardizes the sum, so compare against the floored components.
    expected = []
    for key in ("reward/a", "reward/b"):
        base, std, trivial = calculate_baseline_and_std_per_prompt(
            prompt_ids, batch[key], torch.ones(GROUP), leave_one_out_baseline=True
        )
        scale = floor_reward_std(std, trivial, FLOOR)
        expected.append((batch[key] - base).unsqueeze(-1) / (scale.unsqueeze(-1) + EPS))
    total = expected[0] + expected[1]
    total = (total - total.mean()) / total.std()
    torch.testing.assert_close(on, total.expand(mask.shape))
    # Unfloored, a's odd row keeps its raw 0.67; floored, it is divided by 0.1.
    assert (on - off).abs().max().item() > 0.5


@pytest.mark.parametrize("bad", [0.0, -0.1, float("nan"), float("inf")])
def test_config_rejects_a_non_positive_floor(bad: float) -> None:
    with pytest.raises(ValidationError, match="reward_std_floor"):
        AdvEstimatorConfig(normalize_rewards=True, reward_std_floor=bad)


def test_config_rejects_a_floor_that_would_be_ignored() -> None:
    for name in ("reinforce_plus_plus", "opd"):
        with pytest.raises(ValidationError, match=name):
            AdvEstimatorConfig(name=name, reward_std_floor=FLOOR)
    for name in ("grpo", "gdpo"):
        AdvEstimatorConfig(name=name, normalize_rewards=True, reward_std_floor=FLOOR)


def test_grpo_config_floor_needs_normalization() -> None:
    GRPOConfig(
        adv_estimator=AdvEstimatorConfig(normalize_rewards=True, reward_std_floor=FLOOR)
    )
    no_norm = AdvEstimatorConfig(normalize_rewards=False, reward_std_floor=FLOOR)
    with pytest.raises(ValidationError, match="reward_std_floor needs"):
        GRPOConfig(adv_estimator=no_norm)
    # An agent override that turns normalization on makes the floor reachable.
    GRPOConfig(
        adv_estimator=no_norm,
        agent_overrides={"rubric_judge_agent": {"normalize_rewards": True}},
    )
    with pytest.raises(ValidationError, match="reward_std_floor needs"):
        GRPOConfig(
            adv_estimator=no_norm,
            agent_overrides={"rubric_judge_agent": {"normalize_rewards": False}},
        )
