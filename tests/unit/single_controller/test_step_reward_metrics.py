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

"""Per-step reward tallies that make dynamic sampling visible on the SC path."""

from types import SimpleNamespace

import pytest

from nemo_rl.data_plane.schema import MASK_SAMPLE
from nemo_rl.experience.dynamic_sampling import (
    rewards_carry_no_signal,
    voting_rewards,
    voting_rewards_from_finalized,
    voting_rewards_from_record,
)
from nemo_rl.experience.interfaces import FAILURE_KIND
from nemo_rl.experience.rollout_manager import RolloutManager
from nemo_rl.experience.rollouts import infra_failure_flags

_POLICY_FAILURE_KINDS = frozenset({"agent_timeout"})


def _manager(
    masked_reward_policy: str | None = None,
    overlong_filtering: bool = False,
    policy_failure_kinds: frozenset[str] | None = None,
) -> RolloutManager:
    # The tally methods touch one dict and nothing else, so a full manager (tokenizer,
    # policy, Ray) is not needed to exercise them.
    manager = RolloutManager.__new__(RolloutManager)
    manager._step_rewards = {}
    manager._masked_reward_policy = masked_reward_policy
    manager._overlong_filtering = overlong_filtering
    manager._policy_failure_kinds = policy_failure_kinds
    return manager


@pytest.mark.parametrize(
    ("rewards", "expected"),
    [
        ([], True),
        ([1.0], True),
        ([0.0, 0.0, 0.0], True),
        ([1.0, 1.0], True),
        ([0.0, 1.0], False),
        ([0.5, 0.5, 0.25], False),
        ([1.0, 1.0 + 2**-52], False),
    ],
)
def test_rewards_carry_no_signal(rewards, expected):
    assert rewards_carry_no_signal(rewards) is expected


def _completion(
    reward,
    *,
    truncated=False,
    mask_sample=False,
    reward_original=None,
    failure_kind=None,
):
    env_extras = {MASK_SAMPLE: True} if mask_sample else None
    if env_extras is not None and failure_kind is not None:
        env_extras[FAILURE_KIND] = failure_kind
    return SimpleNamespace(
        reward=reward,
        reward_original=reward_original,
        truncated=truncated,
        env_extras=env_extras,
    )


def _record(completions, *, loss_multiplier=1.0):
    return SimpleNamespace(completions=completions, loss_multiplier=loss_multiplier)


def test_zero_variance_group_predicate_reads_completion_rewards():
    record = _record([_completion(1.0), _completion(1.0)])
    assert rewards_carry_no_signal(_manager()._voting_rewards(record)) is True
    record.completions.append(_completion(0.0))
    assert rewards_carry_no_signal(_manager()._voting_rewards(record)) is False


def test_only_the_voting_rows_decide_whether_a_group_is_trivial():
    """The bug this guards: spread that comes only from non-voting rows.

    Under exclude with overlong_filtering the truncated 0.0 does not reach the
    baseline, so the three rows that do are uniform and the group has no signal --
    even though the full list has spread.
    """
    record = _record(
        [_completion(0.0, truncated=True)] + [_completion(1.0) for _ in range(3)]
    )

    excluding = _manager("exclude", overlong_filtering=True)
    including = _manager("include", overlong_filtering=True)

    assert rewards_carry_no_signal(excluding._voting_rewards(record)) is True
    assert rewards_carry_no_signal(including._voting_rewards(record)) is False


def test_a_flagged_row_only_votes_under_include():
    record = _record([_completion(0.0, mask_sample=True), _completion(1.0)])

    assert rewards_carry_no_signal(_manager("exclude")._voting_rewards(record)) is True
    assert rewards_carry_no_signal(_manager("include")._voting_rewards(record)) is False


def test_an_infra_failed_row_only_votes_outside_exclude_infra():
    """Under exclude_infra the zero-variance check drops the rows the advantage stage drops.

    A mask with no failure_kind (OSWorld's evaluator error) is an infrastructure
    failure; a mask with a listed policy kind still votes.
    """
    record = _record(
        [_completion(0.0, mask_sample=True), _completion(1.0), _completion(1.0)]
    )
    excluding_infra = _manager(
        "exclude_infra", policy_failure_kinds=_POLICY_FAILURE_KINDS
    )

    assert rewards_carry_no_signal(excluding_infra._voting_rewards(record)) is True
    assert rewards_carry_no_signal(_manager("include")._voting_rewards(record)) is False

    record.completions[0] = _completion(
        0.0, mask_sample=True, failure_kind="agent_timeout"
    )
    assert rewards_carry_no_signal(excluding_infra._voting_rewards(record)) is False


def test_a_zero_weight_group_is_trivial_under_either_policy():
    """processors.py gives an unusable prompt loss_multiplier=0 before any rollout,
    so its rewards are placeholders and no row votes."""
    record = _record([_completion(0.0), _completion(1.0)], loss_multiplier=0.0)

    for policy in ("include", "exclude", None):
        assert rewards_carry_no_signal(_manager(policy)._voting_rewards(record)) is True


@pytest.mark.parametrize(
    ("policy", "overlong_filtering", "expected"),
    [
        ("include", False, [0.0, 1.0, 0.5, 0.25]),
        ("include", True, [0.0, 1.0, 0.5, 0.25]),
        ("exclude", False, [0.0, 0.5, 0.25]),
        ("exclude", True, [0.5, 0.25]),
        # The masked 1.0 has no failure_kind, so it is an infrastructure failure.
        ("exclude_infra", False, [0.0, 0.5, 0.25]),
        ("exclude_infra", True, [0.0, 0.5, 0.25]),
        (None, True, [0.0, 1.0, 0.5, 0.25]),
    ],
)
def test_the_record_and_finalized_adapters_pick_the_same_voters(
    policy, overlong_filtering, expected
):
    """The capture path has a finalized group, not a record; both must pick the same voters."""
    completions = [
        _completion(0.0, truncated=True),
        _completion(1.0, mask_sample=True),
        _completion(0.5),
        _completion(0.25),
    ]
    infra_failure = (
        infra_failure_flags(
            [c.env_extras for c in completions], _POLICY_FAILURE_KINDS
        ).tolist()
        if policy == "exclude_infra"
        else None
    )

    from_flags = voting_rewards(
        [c.reward for c in completions],
        mask_sample=[c.env_extras is not None for c in completions],
        truncated=[c.truncated for c in completions],
        loss_multiplier=1.0,
        masked_reward_policy=policy,
        overlong_filtering=overlong_filtering,
        infra_failure=infra_failure,
    )

    assert from_flags == expected
    assert from_flags == voting_rewards_from_record(
        _record(completions),
        masked_reward_policy=policy,
        overlong_filtering=overlong_filtering,
        infra_failure=infra_failure,
    )
    finalized = SimpleNamespace(
        reward_original=[c.reward for c in completions],
        reward_mask_sample=[c.env_extras is not None for c in completions],
        reward_truncated=[c.truncated for c in completions],
        reward_infra_failure=infra_failure,
        loss_multiplier=1.0,
    )
    assert from_flags == voting_rewards_from_finalized(
        finalized,
        masked_reward_policy=policy,
        overlong_filtering=overlong_filtering,
    )


def test_voting_rewards_read_the_original_reward_when_a_completion_has_one():
    """Effort shaping and penalties rewrite ``reward``; voting reads the Gym value."""
    completions = [
        _completion(1.9, reward_original=1.0),
        _completion(0.0, reward_original=1.0),
        _completion(0.5),
    ]

    assert voting_rewards_from_record(
        _record(completions),
        masked_reward_policy="include",
        overlong_filtering=False,
    ) == [1.0, 1.0, 0.5]


def test_unfiltered_reward_counts_kept_and_dropped_groups():
    manager = _manager()
    # Two original groups: one mixed (kept), one all-zero (dropped by dynamic sampling).
    manager.record_group_rewards(
        0,
        [1.0, 0.0, 1.0, 0.0],
        replacement_index=0,
        zero_variance=rewards_carry_no_signal([1.0, 0.0, 1.0, 0.0]),
    )
    manager.record_group_rewards(
        0,
        [0.0, 0.0, 0.0, 0.0],
        replacement_index=0,
        zero_variance=rewards_carry_no_signal([0.0, 0.0, 0.0, 0.0]),
    )
    # Its replacement: mixed, and the second slot's replacement: all-one (dropped).
    manager.record_group_rewards(
        0,
        [1.0, 1.0, 1.0, 0.0],
        replacement_index=1,
        zero_variance=rewards_carry_no_signal([1.0, 1.0, 1.0, 0.0]),
    )
    manager.record_group_rewards(
        0,
        [1.0, 1.0, 1.0, 1.0],
        replacement_index=1,
        zero_variance=rewards_carry_no_signal([1.0, 1.0, 1.0, 1.0]),
    )

    metrics = manager.drain_step_reward_metrics(0)

    assert metrics["generated_prompt_groups"] == 4.0
    assert metrics["zero_variance_prompt_groups"] == 2.0
    assert metrics["zero_variance_fraction"] == pytest.approx(0.5)
    # (2 + 0 + 3 + 4) / 16 over every generated group, not just the two kept ones.
    assert metrics["unfiltered_reward"] == pytest.approx(9 / 16)
    # Only the two original groups: (2 + 0) / 8.
    assert metrics["first_attempt_reward"] == pytest.approx(2 / 8)


def test_kept_groups_alone_would_hide_the_signal():
    manager = _manager()
    manager.record_group_rewards(
        0,
        [1.0, 0.0],
        replacement_index=0,
        zero_variance=rewards_carry_no_signal([1.0, 0.0]),
    )
    manager.record_group_rewards(
        0,
        [1.0, 1.0],
        replacement_index=0,
        zero_variance=rewards_carry_no_signal([1.0, 1.0]),
    )
    manager.record_group_rewards(
        0,
        [1.0, 1.0],
        replacement_index=0,
        zero_variance=rewards_carry_no_signal([1.0, 1.0]),
    )
    manager.record_group_rewards(
        0,
        [0.0, 0.0],
        replacement_index=0,
        zero_variance=rewards_carry_no_signal([0.0, 0.0]),
    )

    metrics = manager.drain_step_reward_metrics(0)

    # The one mixed group alone averages 0.5; the whole batch is 5/8.
    assert metrics["unfiltered_reward"] == pytest.approx(5 / 8)
    assert metrics["zero_variance_fraction"] == pytest.approx(0.75)


def test_unstamped_groups_are_not_recorded_without_a_provider():
    manager = _manager()
    manager.record_group_rewards(
        None,
        [1.0, 0.0],
        replacement_index=0,
        zero_variance=rewards_carry_no_signal([1.0, 0.0]),
    )
    assert manager._step_rewards == {}


def test_unstamped_groups_are_tallied_under_the_step_being_assembled():
    manager = _manager()
    manager.set_tally_step_provider(lambda: 4)
    manager.record_group_rewards(
        None, [1.0, 0.0], replacement_index=0, zero_variance=False
    )
    manager.record_group_rewards(
        3, [1.0, 1.0], replacement_index=0, zero_variance=False
    )

    assert manager.drain_step_reward_metrics(3)["generated_prompt_groups"] == 1.0
    metrics = manager.drain_step_reward_metrics(4)
    assert metrics["generated_prompt_groups"] == 1.0
    assert metrics["unfiltered_reward"] == pytest.approx(0.5)


def test_the_provider_is_read_when_the_group_is_recorded():
    manager = _manager()
    assembling = {"step": 2}
    manager.set_tally_step_provider(lambda: assembling["step"])
    manager.record_group_rewards(
        None, [1.0, 0.0], replacement_index=0, zero_variance=False
    )
    assembling["step"] = 3
    manager.record_group_rewards(
        None, [0.0, 0.0], replacement_index=0, zero_variance=False
    )

    assert manager.drain_step_reward_metrics(2)["generated_prompt_groups"] == 1.0
    assert manager.drain_step_reward_metrics(3)["generated_prompt_groups"] == 1.0


def test_empty_reward_list_is_not_recorded():
    manager = _manager()
    manager.record_group_rewards(
        0,
        [],
        replacement_index=0,
        zero_variance=rewards_carry_no_signal([]),
    )
    assert manager.drain_step_reward_metrics(0) == {}


def test_replacement_only_step_has_no_first_attempt_reward():
    manager = _manager()
    manager.record_group_rewards(
        0,
        [1.0, 0.0],
        replacement_index=2,
        zero_variance=rewards_carry_no_signal([1.0, 0.0]),
    )

    metrics = manager.drain_step_reward_metrics(0)

    assert "first_attempt_reward" not in metrics
    assert metrics["unfiltered_reward"] == pytest.approx(0.5)


def test_pop_forgets_the_closed_step_and_older_ones_only():
    manager = _manager()
    manager.record_group_rewards(
        0,
        [1.0, 0.0],
        replacement_index=0,
        zero_variance=rewards_carry_no_signal([1.0, 0.0]),
    )
    manager.record_group_rewards(
        1,
        [0.0, 0.0],
        replacement_index=0,
        zero_variance=rewards_carry_no_signal([0.0, 0.0]),
    )
    manager.record_group_rewards(
        2,
        [1.0, 1.0],
        replacement_index=0,
        zero_variance=rewards_carry_no_signal([1.0, 1.0]),
    )

    assert manager.drain_step_reward_metrics(1)["unfiltered_reward"] == 0.0
    # Step 0 was older than the closed step, so it is gone without having been read.
    assert manager.drain_step_reward_metrics(0) == {}
    # Step 2 was generated ahead (lookahead) and survives until its own step closes.
    assert manager.drain_step_reward_metrics(2)["unfiltered_reward"] == 1.0
    assert manager.drain_step_reward_metrics(2) == {}


def test_step_with_nothing_generated_reports_nothing():
    assert _manager().drain_step_reward_metrics(5) == {}
