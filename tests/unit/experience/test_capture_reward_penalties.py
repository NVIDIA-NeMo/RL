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

"""Capture reward parity with the standard path (think-tag checks use a stub decoder)."""

import json
from collections.abc import Sequence
from itertools import product

import pytest
import torch

from nemo_rl.algorithms.grpo import RewardPenaltyConfig, RewardPenaltyTokenIdsConfig
from nemo_rl.experience.reward_penalties import (
    CaptureRewardSettings,
    FinalizedReward,
    RewardLogContext,
    aggregate_capture_reward_metrics,
    capture_reward_result_tables,
    compute_reward_checks,
    finalize_capture_reward,
    has_duplicated_reasoning,
    has_empty_final_answer,
    has_malformed_think_tag,
    pool_capture_root_metrics,
    scored_text_checks,
)
from nemo_rl.experience.rollouts import (
    EffortLevelsConfig,
    _apply_effort_shaping,
    apply_reward_penalties,
    resolve_reward_penalty_config,
)
from nemo_rl.models.generation.openai_server_utils import ThinkTagIds

OUTPUTS = [
    ([], False, True),
    ([{"type": "message", "content": "  answer "}], False, False),
    ([{"type": "message", "content": [{"text": "  "}]}], False, True),
    (
        [{"type": "reasoning", "summary": [{"text": " a "}]}, {"content": "a"}],
        True,
        False,
    ),
    (
        [
            {"type": "reasoning", "summary": [{"text": " a "}]},
            {"content": [{"text": " a "}]},
        ],
        True,
        False,
    ),
    (
        [{"type": "reasoning", "summary": [{"text": " "}]}, {"content": " "}],
        False,
        True,
    ),
    ([{"type": "reasoning", "summary": []}, {"content": "a"}], False, False),
    (
        [
            {"type": "reasoning", "summary": [{"text": "a"}]},
            {"type": "function_call"},
            {"content": "a"},
        ],
        False,
        False,
    ),
    ([{"content": "a"}, {"content": []}], False, False),
    ([{"content": "a"}, {"content": [{}]}], False, False),
    ([{"content": {"text": "a"}}], False, True),
    (
        [{"type": "reasoning", "summary": [{"text": "a"}]}, {"type": "function_call"}],
        False,
        False,
    ),
]


@pytest.mark.parametrize("output,duplicated,empty", OUTPUTS)
def test_text_detector_contract(output, duplicated, empty):
    assert has_duplicated_reasoning(output) is duplicated
    assert has_empty_final_answer(output) is empty


@pytest.mark.parametrize("output,duplicated,empty", OUTPUTS)
def test_scored_text_checks_flatten_transition_snapshots(output, duplicated, empty):
    # Each transition snapshot repeats the items before it.
    items = [dict(item, id=f"item-{index}") for index, item in enumerate(output)]
    snapshots = [items[: end + 1] for end in range(len(items))]
    response = {"output": snapshots, "contains_transitions": True}
    assert scored_text_checks({"response": response}) == (duplicated, empty)


@pytest.mark.parametrize("flags", list(product([False, True], repeat=3)))
@pytest.mark.parametrize("reward", [-2.0, 0.0, 1.5])
@pytest.mark.parametrize("output,duplicated,empty", OUTPUTS)
def test_inline_and_capture_reward_parity(flags, reward, output, duplicated, empty):
    resolved = resolve_reward_penalty_config(
        {
            "penalize_duplicated_reasoning": flags[0],
            "penalize_empty_final_answer": flags[1],
            "penalize_unwanted_tokens": flags[2],
            "token_ids": {"unwanted": [99]},
        },
        None,
    )
    config = RewardPenaltyConfig.model_validate(resolved)
    result = {
        "full_result": {"reward": reward, "response": {"output": output}},
        "message_log": [
            {"role": "user", "token_ids": [99, 10]},
            {"role": "assistant", "token_ids": [11]},
            {"role": "user", "token_ids": [99]},
            {"role": "assistant", "token_ids": [12, 99]},
        ],
    }
    expected = apply_reward_penalties([result], resolved)
    checks = compute_reward_checks({}, None, scored_text_checks(result["full_result"]))
    actual_reward, counts, _ = finalize_capture_reward(
        reward,
        checks=checks,
        penalty_config=config,
        effort_config=None,
        token_ids=[99, 10, 11, 99, 12, 99],
        link_spans=[("c1", 2, 1), ("c2", 1, 2)],
    )
    assert actual_reward == result["full_result"]["reward"]
    assert counts == {k: expected[k] for k in counts}


@pytest.mark.parametrize(
    "ids,expected",
    [
        ([99, 10, 11, 99, 12, 13], False),
        ([10, 11, 99, 20, 12, 13], True),
        ([10, 11, 12, 20, 13, 99], True),
    ],
)
def test_generated_spans_only_including_each_terminal(ids, expected):
    reward, counts, _ = finalize_capture_reward(
        -1.0,
        checks=None,
        effort_config=None,
        penalty_config=RewardPenaltyConfig(
            penalize_unwanted_tokens=True, token_ids={"unwanted": [99]}
        ),
        token_ids=ids,
        link_spans=[("c1", 2, 1), ("c2", 1, 2)],
    )
    assert reward == (0.0 if expected else -1.0)
    assert counts["unwanted_token"] == int(expected)


THINK_OPEN, THINK_CLOSE = 1, 2
_THINK_VOCAB = {THINK_OPEN: "<think>", THINK_CLOSE: "</think>"}


def _decode(token_ids) -> str:
    return "".join(_THINK_VOCAB.get(token, f"t{token} ") for token in token_ids)


# (turn-1 prompt, turn-1 generation, turn-2 prompt, turn-2 generation)
THINK_TURNS = [
    # thinking on: trailing open tag in the prompt, one close tag generated
    ([10, 1], [11, 2, 12], [13, 1], [14, 2, 15]),
    # thinking off: balanced tags in the prompt, no tags generated
    ([10, 1, 2], [11], [13, 1, 2], [14]),
    # a second close tag in one turn
    ([10, 1], [11, 2, 12], [13, 1], [14, 2, 2]),
    # an open tag generated
    ([10, 1], [11, 2, 12], [13, 1], [1, 14, 2]),
    # thinking on but the close tag never generated
    ([10, 1], [11], [13], [14]),
    # unexpected prompt pattern
    ([1, 1, 10], [11, 2], [13], [14]),
]


@pytest.mark.parametrize("with_ids", [True, False])
@pytest.mark.parametrize("turns", THINK_TURNS)
def test_malformed_think_tag_parity(turns, with_ids):
    """Capture spans hit the echo path's per-turn ID and string checks."""
    prompt_1, gen_1, prompt_2, gen_2 = turns
    penalties: dict = {
        "penalize_malformed_think_tag": True,
        "thinking_tags": ["<think>", "</think>"],
    }
    if with_ids:
        penalties["token_ids"] = {"think_open": THINK_OPEN, "think_close": THINK_CLOSE}
    result = {
        "full_result": {
            "reward": 1.0,
            "response": {
                "output": [
                    {"type": "message", "generation_str": _decode(gen_1)},
                    {"type": "message", "generation_str": _decode(gen_2)},
                ]
            },
        },
        "message_log": [
            {"role": "user", "token_ids": torch.tensor(prompt_1)},
            {"role": "assistant", "token_ids": torch.tensor(gen_1)},
            {"role": "user", "token_ids": torch.tensor(prompt_2)},
            {"role": "assistant", "token_ids": torch.tensor(gen_2)},
        ],
    }
    expected = apply_reward_penalties([result], penalties)
    reward, counts, _ = finalize_capture_reward(
        1.0,
        checks=None,
        penalty_config=RewardPenaltyConfig.model_validate(penalties),
        effort_config=None,
        token_ids=[*prompt_1, *gen_1, *prompt_2, *gen_2],
        link_spans=[
            ("c1", len(prompt_1), len(gen_1)),
            ("c2", len(prompt_2), len(gen_2)),
        ],
        decode=_decode,
        thinking_tags=penalties["thinking_tags"],
    )
    assert counts["malformed_think_tag"] == expected["malformed_think_tag"]
    assert reward == result["full_result"]["reward"]


def test_malformed_think_tag_string_check_catches_spelled_out_tags():
    """Ordinary tokens that decode to a tag bypass the ID check but not the string check."""
    vocab = {30: "</th", 31: "ink>"}
    assert has_malformed_think_tag(
        [10, THINK_OPEN],
        [11, THINK_CLOSE, 30, 31],
        think_tag_ids=(THINK_OPEN, THINK_CLOSE),
        thinking_tags=["<think>", "</think>"],
        decode=lambda ids: "".join(
            vocab.get(token, _THINK_VOCAB.get(token, "x")) for token in ids
        ),
    )


@pytest.mark.parametrize(
    "markers",
    [
        pytest.param(None, id="no-markers"),
        pytest.param(
            ThinkTagIds(open=THINK_OPEN, close=THINK_CLOSE, turn_end=None),
            id="no-turn-end",
        ),
        pytest.param(
            ThinkTagIds(open=5, close=THINK_CLOSE, turn_end=11),
            id="open-marker-mismatch",
        ),
        pytest.param(
            ThinkTagIds(open=THINK_OPEN, close=6, turn_end=11),
            id="close-marker-mismatch",
        ),
    ],
)
def test_cutoff_credit_requires_matching_markers(
    markers: ThinkTagIds | None,
) -> None:
    closing = markers.close if markers else THINK_CLOSE
    reward, counts, _ = finalize_capture_reward(
        0.75,
        checks=None,
        penalty_config=RewardPenaltyConfig(
            penalize_malformed_think_tag=True,
            token_ids=RewardPenaltyTokenIdsConfig(
                think_open=THINK_OPEN, think_close=THINK_CLOSE
            ),
        ),
        effort_config=None,
        token_ids=[10, THINK_OPEN, 30, closing, 11, 10, THINK_OPEN, 31, THINK_CLOSE],
        link_spans=[("a", 2, 1), ("b", 4, 2)],
        cutoff_call_ids=frozenset({"a"}),
        thinking_markers=markers,
        decode=_decode,
        thinking_tags=["<think>", "</think>"],
    )
    assert (reward, counts["malformed_think_tag"]) == (0.0, 1)


@pytest.mark.parametrize(
    ("first", "retry_prompt", "retry", "expected"),
    [
        ([30], [2, 11, 10, 1], [31, 2], 0.75),
        ([30, 2], [11, 10, 1], [31, 2], 0.75),
        ([30], [2, 11, 10, 1, 2], [31], 0.75),
        ([30], [11, 10, 1], [31, 2], 0.0),
        ([30], [2, 99, 10, 1], [31, 2], 0.0),
        ([30], [99, 2, 11, 10, 1], [31, 2], 0.0),
        ([30], [2], [11, 31], 0.0),
        ([30], [2, 11, 10, 1], [31], 0.0),
        ([30], [2, 11, 10, 1], [31, 2, 2], 0.0),
        ([1, 30], [2, 11, 10, 1], [31, 2], 0.0),
        ([30, 2], [2, 11, 10, 1], [31], 0.0),
        ([30, 33], [2, 11, 10, 1], [31, 2], 0.0),
        ([30], [2, 11, 10, 1], [], 0.0),
        ([], [2, 11, 10, 1], [31, 2], 0.0),
        ([30], [2, 11, 10, 1, 2], [], 0.0),
    ],
)
def test_cutoff_only_accepts_one_template_close(
    first: list[int], retry_prompt: list[int], retry: list[int], expected: float
) -> None:
    def decode(ids: Sequence[int]) -> str:
        return "".join("</think>" if t == 33 else _decode([t]) for t in ids)

    reward, counts, _ = finalize_capture_reward(
        0.75,
        checks=None,
        penalty_config=RewardPenaltyConfig(
            penalize_malformed_think_tag=True,
            token_ids=RewardPenaltyTokenIdsConfig(
                think_open=THINK_OPEN, think_close=THINK_CLOSE
            ),
        ),
        effort_config=None,
        token_ids=[10, THINK_OPEN] + first + retry_prompt + retry,
        link_spans=[("a", 2, len(first)), ("b", len(retry_prompt), len(retry))],
        cutoff_call_ids=frozenset({"a"}),
        thinking_markers=ThinkTagIds(open=THINK_OPEN, close=THINK_CLOSE, turn_end=11),
        decode=decode,
        thinking_tags=["<think>", "</think>"],
    )
    assert (reward, counts["malformed_think_tag"]) == (expected, int(expected == 0))


@pytest.mark.parametrize("unwanted", [30, 31, 32, 99])
def test_consecutive_cutoffs_keep_sampled_token_penalties(unwanted: int) -> None:
    reward, counts, _ = finalize_capture_reward(
        0.75,
        checks=None,
        penalty_config=RewardPenaltyConfig(
            penalize_malformed_think_tag=True,
            penalize_unwanted_tokens=True,
            token_ids=RewardPenaltyTokenIdsConfig(
                think_open=THINK_OPEN, think_close=THINK_CLOSE, unwanted=[unwanted]
            ),
        ),
        effort_config=None,
        token_ids=[10, 1, 30, 2, 11, 10, 1, 31, 2, 11, 10, 1, 32, 2],
        link_spans=[("a", 2, 1), ("b", 4, 1), ("c", 4, 2)],
        cutoff_call_ids=frozenset({"a", "b"}),
        thinking_markers=ThinkTagIds(open=THINK_OPEN, close=THINK_CLOSE, turn_end=11),
        decode=_decode,
        thinking_tags=["<think>", "</think>"],
    )
    assert counts["malformed_think_tag"] == 0
    assert counts["unwanted_token"] == int(unwanted != 99)
    assert reward == (0.75 if unwanted == 99 else 0.0)


def test_malformed_think_tag_requires_decode():
    reward, counts, _ = finalize_capture_reward(
        1.0,
        checks=None,
        penalty_config=RewardPenaltyConfig(penalize_malformed_think_tag=True),
        effort_config=None,
        token_ids=[10, 11],
        link_spans=[("c1", 1, 1)],
        decode=_decode,
        thinking_tags=["<think>", "</think>"],
    )
    assert (reward, counts["malformed_think_tag"]) == (1.0, 0)
    with pytest.raises(RuntimeError, match="needs decode"):
        finalize_capture_reward(
            1.0,
            checks=None,
            penalty_config=RewardPenaltyConfig(penalize_malformed_think_tag=True),
            effort_config=None,
            token_ids=[10, 11],
            link_spans=[("c1", 1, 1)],
            thinking_tags=["<think>", "</think>"],
        )


def _observations(*rewards: float) -> list[FinalizedReward]:
    return [
        FinalizedReward(f"sample-{i}", f"attempt-{i}", value, None)
        for i, value in enumerate(rewards)
    ]


def test_metric_pooling_uses_valid_rollouts_and_legacy_names():
    # Three groups with 1, 3 and 0 valid rows; rates use rows, not groups.
    metrics = aggregate_capture_reward_metrics(
        {"finalize/penalty_count/empty_final_answer": [1, 0, 0]},
        _observations(0.0, 2.0, 2.0, 2.0),
    )
    assert metrics == {
        "finalize/reward_count": 4,
        "finalize/penalty_count/empty_final_answer": 1,
        "empty_final_answer_rate": 0.25,
        "total_reward/mean": 1.5,
        "total_reward/stddev": 1.0,
        "total_reward/min": 0.0,
        "total_reward/max": 2.0,
        "total_reward/median": 2.0,
        "total_reward/histogram": [0.0, 2.0, 2.0, 2.0],
    }
    assert aggregate_capture_reward_metrics({}, []) == {}


def test_termination_rates_pool_truncated_valid_rows():
    # Two groups with 1 and 3 valid rows; 2 of the 4 rows hit max_seq_len.
    observations = [
        FinalizedReward(f"sample-{i}", f"attempt-{i}", 1.0, context)
        for i, context in enumerate(
            [RewardLogContext("a", None)] * 3 + [RewardLogContext("b", None)]
        )
    ]
    metrics = aggregate_capture_reward_metrics(
        {
            "finalize/truncated_count": [1.0, 1.0],
            "finalize/truncated_count/a": [1.0, 0.0],
            "finalize/truncated_count/b": [1.0],
        },
        observations,
    )
    assert metrics["truncation_rate"] == 0.5
    assert metrics["natural_termination_rate"] == 0.5
    assert metrics["a/truncation_rate"] == pytest.approx(1 / 3)
    assert metrics["b/truncation_rate"] == 1.0
    # No finalizer counts (echo path): termination rates come from completions.
    assert "truncation_rate" not in aggregate_capture_reward_metrics({}, observations)


def test_capture_root_rates_pool_counts_over_calls():
    # Group 1: one OpenCode rollout (10 calls). Group 2: one OpenCode rollout
    # (10 calls) and two Pi rollouts (20 calls).
    metrics = pool_capture_root_metrics(
        {
            "finalize/capture_call_count": [10.0, 30.0],
            "finalize/capture_call_count/opencode": [10.0, 10.0],
            "finalize/capture_call_count/pi": [20.0],
            "finalize/capture_root_count/first_call": [1.0, 3.0],
            "finalize/capture_root_count/first_call/opencode": [1.0, 1.0],
            "finalize/capture_root_count/first_call/pi": [2.0],
            "finalize/capture_root_count/worker_rooted": [3.0, 1.0],
            "finalize/capture_root_count/worker_rooted/opencode": [3.0, 1.0],
            "finalize/token_in_rate": [0.6, 0.9],
        }
    )
    assert metrics == {
        "capture_root_count/first_call": 4.0,
        "capture_root_rate/first_call": 0.1,
        "capture_root_count/worker_rooted": 4.0,
        "capture_root_rate/worker_rooted": 0.1,
        "opencode/capture_root_count/first_call": 2.0,
        "opencode/capture_root_rate/first_call": 0.1,
        "opencode/capture_root_count/worker_rooted": 4.0,
        "opencode/capture_root_rate/worker_rooted": 0.2,
        # A reason the agent never hit reads as zero, not as a gap.
        "pi/capture_root_count/first_call": 2.0,
        "pi/capture_root_rate/first_call": 0.1,
        "pi/capture_root_count/worker_rooted": 0.0,
        "pi/capture_root_rate/worker_rooted": 0.0,
    }
    assert pool_capture_root_metrics({}) == {}


def _input(*messages):
    return {"responses_create_params": {"input": list(messages)}}


LOW = _input({"role": "user", "content": "budget"})
CONFIG = EffortLevelsConfig(
    low_weight=1, low_penalty=1, low_ub=1000, low_string="budget"
)


@pytest.mark.parametrize("reward", [-2.0, 0.0, 2.0])
@pytest.mark.parametrize("length", [1, 100, 900, 1000, 1200, 2500])
@pytest.mark.parametrize("weight", [0.0, -1.0, 1.0, 3.0])
@pytest.mark.parametrize("low", [True, False])
def test_finalized_effort_matches_inline_formula_and_metrics(
    reward, length, weight, low
):
    config = CONFIG.model_copy(update={"low_weight": weight})
    prompt = LOW if low else _input({"role": "user", "content": "explain fully"})
    inline = {
        "message_log": [
            {"role": "assistant", "token_ids": [9] * 900},
            {"role": "user", "token_ids": [4] * 17},
            {"role": "assistant", "token_ids": [8] * length},
        ],
        "full_result": {"reward": reward},
    }
    expected_metrics = _apply_effort_shaping([inline], [prompt], config)
    checks = compute_reward_checks(prompt, config, scored_text_checks({}))
    actual, _, metrics = finalize_capture_reward(
        reward,
        checks=checks,
        effort_config=config,
        penalty_config=None,
        token_ids=[9] * 900 + [8] * length,
        link_spans=[("c1", 0, 900), ("c2", 0, length)],
    )
    assert actual == inline["full_result"]["reward"]
    if weight > 0:
        bucket = "low" if low else "high"
        assert metrics[f"finalize/effort/{bucket}/{length}"] == 1
        if low:
            assert (
                metrics["finalize/effort/reward_sum"] == expected_metrics.rewards_low[0]
            )
            assert (
                metrics["finalize/effort/length_reward_sum"]
                == expected_metrics.length_rewards_low[0]
            )
    else:
        assert metrics == {}
    if weight > 0 and low:
        term = min(1, weight * (1 - length / 1000))
        assert actual == reward + reward * max(term, 0) + min(term, 0)


@pytest.mark.parametrize(
    "messages,expected",
    [
        (
            [
                {"role": "user", "content": "budget"},
                {"role": "assistant", "content": "tools"},
            ],
            True,
        ),
        (
            [
                {"role": "user", "content": "budget"},
                {"role": "user", "content": "long"},
            ],
            False,
        ),
        ([{"role": "user", "content": "budget"}, {"role": "user"}], True),
        ([{"role": "system", "content": "budget"}], False),
        (
            [{"role": "user", "content": [{"type": "input_text", "text": "budget"}]}],
            False,
        ),
    ],
)
@pytest.mark.parametrize("materialized", [False, True], ids=["flat", "materialized"])
def test_classification_retains_original_last_user_membership_rule(
    messages, expected, materialized
):
    prompt = _input(*messages)
    if materialized:
        prompt = {
            "task_id": {"taskset": "math:train", "task_id": "1"},
            "task_input": prompt,
        }
    checks = compute_reward_checks(prompt, CONFIG, scored_text_checks({}))
    assert checks.low_effort is expected


@pytest.mark.parametrize("bound", [0, -1])
def test_active_effort_requires_positive_bound(bound):
    with pytest.raises(ValueError, match="low_ub"):
        EffortLevelsConfig(low_weight=1, low_string="budget", low_ub=bound)
    EffortLevelsConfig(low_weight=0, low_string="budget", low_ub=bound)


def test_metric_pooling_single_row_reports_nan_stddev_and_no_disabled_keys():
    import math

    metrics = aggregate_capture_reward_metrics({}, _observations(2.0))
    assert math.isnan(metrics.pop("total_reward/stddev"))
    assert metrics == {
        "finalize/reward_count": 1.0,
        "total_reward/mean": 2.0,
        "total_reward/min": 2.0,
        "total_reward/max": 2.0,
        "total_reward/median": 2.0,
        "total_reward/histogram": [2.0],
    }


def test_metric_pooling_mixes_low_and_high_effort_groups():
    metrics = aggregate_capture_reward_metrics(
        {
            # Group 0: two low rows (lengths 100, 300); group 1: one high row.
            "finalize/effort/low/100": [1.0],
            "finalize/effort/low/300": [1.0],
            "finalize/effort/high/700": [0.0, 1.0],
            "finalize/effort/length_reward_sum": [1.6],
            "finalize/effort/reward_sum": [3.0],
        },
        _observations(1.0, 2.0, 1.0),
    )
    assert metrics["mean_length_low"] == 200
    assert metrics["median_length_low"] == 200
    assert metrics["mean_length_high"] == 700
    assert metrics["median_length_high"] == 700
    assert metrics["mean_length_reward_low"] == pytest.approx(0.8)
    assert metrics["mean_reward_low"] == 1.5
    assert "mean_reward_high" not in metrics


def test_reward_settings_ignore_extras_and_inactive_options():
    baseline = CaptureRewardSettings.from_configs(RewardPenaltyConfig(), None, None)
    config = RewardPenaltyConfig.model_validate(
        {
            "experiment_note": "retry",
            "token_ids": {"unwanted": [42], "think_open": 1, "note": "unused"},
        }
    )
    inactive_effort = EffortLevelsConfig(
        low_weight=0, low_string="changed", low_ub=123, note="unused"
    )
    assert CaptureRewardSettings.from_configs(config, inactive_effort, None) == baseline
    assert (
        CaptureRewardSettings.from_state({"version": 1, "penalties": {}, "effort": {}})
        == baseline
    )
    assert CaptureRewardSettings.from_state(baseline.to_state()) == baseline


def test_reward_settings_normalize_active_tokens_and_nested_extras():
    settings = CaptureRewardSettings.from_configs(
        RewardPenaltyConfig(
            penalize_unwanted_tokens=True, token_ids={"unwanted": [42, 7, 42]}
        ),
        EffortLevelsConfig(low_weight=1, low_string="budget"),
        None,
    )
    restored = CaptureRewardSettings.from_state(
        {
            "version": 1,
            "penalties": {
                "penalize_unwanted_tokens": True,
                "token_ids": {"unwanted": [7, 42], "note": "unused"},
                "note": "unused",
            },
            "effort": {"low_weight": 1, "low_string": "budget", "note": "unused"},
        }
    )
    assert restored == settings
    restored.require_compatible(settings)


@pytest.mark.parametrize(
    "change,expected",
    [
        (
            {"penalties": {"penalize_empty_final_answer": True}},
            "reward_penalties.penalize_empty_final_answer",
        ),
        (
            {
                "penalties": {
                    "penalize_unwanted_tokens": True,
                    "token_ids": {"unwanted": [2]},
                }
            },
            "reward_penalties.token_ids.unwanted",
        ),
        (
            {"effort": {"low_weight": 1, "low_string": "budget", "low_ub": 100}},
            "env.nemo_gym.effort_levels.low_ub",
        ),
        ({"effort": None}, "env.nemo_gym.effort_levels$"),
        (
            {
                "penalties": {
                    "penalize_malformed_think_tag": True,
                    "thinking_tags": ["<think>", "</think>"],
                }
            },
            "reward_penalties.penalize_malformed_think_tag",
        ),
    ],
)
def test_reward_settings_reject_semantic_changes_with_field_names(change, expected):
    settings = CaptureRewardSettings.from_configs(
        RewardPenaltyConfig(),
        EffortLevelsConfig(low_weight=1, low_string="budget"),
        None,
    )
    changed = CaptureRewardSettings.from_state({**settings.to_state(), **change})
    with pytest.raises(ValueError, match=expected):
        settings.require_compatible(changed)


@pytest.mark.parametrize(
    "state",
    [
        None,
        {},
        {"penalties": {}, "effort": None},
        {"version": 1, "penalties": None, "effort": None},
        {"version": 2, "penalties": {}, "effort": None},
        {"version": True, "penalties": {}, "effort": None},
        {"version": 1, "penalties": {"penalize_unwanted_tokens": True}, "effort": None},
        # The think-tag penalty without its resolved tags.
        {
            "version": 1,
            "penalties": {"penalize_malformed_think_tag": True},
            "effort": None,
        },
        {
            "version": 1,
            "penalties": {},
            "effort": {"low_weight": 1, "low_string": "budget", "low_ub": 0},
        },
    ],
)
def test_reward_settings_reject_invalid_records(state):
    with pytest.raises(ValueError):
        CaptureRewardSettings.from_state(state)


@pytest.mark.parametrize("token_ids", [None, {}, {"unwanted": None}, {"unwanted": []}])
def test_saved_unwanted_token_penalty_requires_ids(token_ids):
    state = {
        "version": 2,
        "penalties": {"penalize_unwanted_tokens": True, "token_ids": token_ids},
        "effort": None,
        "length_penalty": None,
    }
    with pytest.raises(ValueError, match=r"reward_penalties\.token_ids\.unwanted"):
        CaptureRewardSettings.from_state(state)


def _think_settings(open_id, close_id, tags=("<think>", "</think>")):
    return CaptureRewardSettings.from_configs(
        RewardPenaltyConfig(
            penalize_malformed_think_tag=True,
            token_ids={"think_open": open_id, "think_close": close_id},
        ),
        None,
        tags,
    )


def test_reward_settings_persist_think_tag_rules():
    saved = CaptureRewardSettings.from_state(_think_settings(1, 2).to_state())
    assert saved == _think_settings(1, 2)
    saved.require_compatible(_think_settings(1, 2))
    with pytest.raises(ValueError, match="think_open/think_close"):
        saved.require_compatible(_think_settings(3, 4))
    with pytest.raises(ValueError, match="env.nemo_gym.thinking_tags"):
        saved.require_compatible(_think_settings(1, 2, ("<t>", "</t>")))
    # Inferred IDs (none configured) differ from configured ones.
    with pytest.raises(ValueError, match="think_open/think_close"):
        saved.require_compatible(_think_settings(None, None))
    # Rules are only part of the identity while the penalty is on.
    off = CaptureRewardSettings.from_configs(
        RewardPenaltyConfig(token_ids={"think_open": 3, "think_close": 4}),
        None,
        ("<t>", "</t>"),
    )
    assert off == CaptureRewardSettings.from_configs(RewardPenaltyConfig(), None, None)


def test_forest_penalty_scope_is_compared_only_while_a_token_penalty_runs():
    def settings(scope, **penalties):
        return CaptureRewardSettings.from_configs(
            RewardPenaltyConfig(**penalties), None, None, forest_penalty_scope=scope
        )

    unwanted = {"penalize_unwanted_tokens": True, "token_ids": {"unwanted": [7]}}
    saved = CaptureRewardSettings.from_state(
        settings("all_segments", **unwanted).to_state()
    )
    assert saved.forest_penalty_scope == "all_segments"
    saved.require_compatible(settings("all_segments", **unwanted))
    with pytest.raises(ValueError, match="token_capture.forest.penalty_scope"):
        saved.require_compatible(settings("scored_segment", **unwanted))
    # Text checks read the scored call only, so the scope is not a rule there.
    text_only = settings("all_segments", penalize_empty_final_answer=True)
    assert "forest_penalty_scope" not in text_only.to_state()
    CaptureRewardSettings.from_state(text_only.to_state()).require_compatible(
        settings("scored_segment", penalize_empty_final_answer=True)
    )


@pytest.mark.parametrize("attribution_key", ["agent", "math:train"])
def test_final_reward_distribution_and_agent_tables_are_pooled_exactly(attribution_key):
    # Unequal groups: averaging their medians (0 and 2) would incorrectly give 1.
    context = RewardLogContext(attribution_key, '{"answer":"ok","reward":99}')
    observations = [
        FinalizedReward(
            f"sample-{i}",
            f"attempt-{i}",
            value,
            context if i == 0 else RewardLogContext("other", None),
        )
        for i, value in enumerate([0.0, 2.0, 2.0, 8.0])
    ]
    metrics = aggregate_capture_reward_metrics({}, observations)
    assert metrics["total_reward/mean"] == 3.0
    assert metrics["total_reward/median"] == 2.0
    assert metrics["total_reward/histogram"] == [0.0, 2.0, 2.0, 8.0]
    assert metrics["other/reward/mean"] == 4.0
    assert metrics[f"{attribution_key}/reward/histogram"] == [0.0]
    tables = capture_reward_result_tables(observations)
    assert set(tables) == {f"{attribution_key}/full_result"}
    assert json.loads(tables[f"{attribution_key}/full_result"][0][0]) == {
        "answer": "ok",
        "reward": 0.0,
        "ng_rollout_id": "attempt-0",
        "sample_id": "sample-0",
    }
    assert aggregate_capture_reward_metrics({}, []) == {}


def test_length_penalty_reward_settings_roundtrip_and_detect_changes():
    from nemo_rl.utils.length_penalty import LengthPenaltyConfig, LengthPenaltyParams

    def settings_for(length_penalty):
        return CaptureRewardSettings.from_configs(
            RewardPenaltyConfig(), None, None, length_penalty
        )

    config = LengthPenaltyConfig(
        default=LengthPenaltyParams(length_type="chars", total_bonus=0.2)
    )
    settings = settings_for(config)
    assert settings.to_state()["version"] == 2
    restored = CaptureRewardSettings.from_state(settings.to_state())
    assert restored == settings
    restored.require_compatible(settings)

    # A logging-only change (verbose) is excluded from the saved rules, so resume
    # is allowed.
    restored.require_compatible(
        settings_for(
            LengthPenaltyConfig(
                verbose=True,
                default=LengthPenaltyParams(length_type="chars", total_bonus=0.2),
            )
        )
    )

    # A changed coefficient, or enabling the penalty where it was absent, is rejected.
    with pytest.raises(ValueError, match="grpo.length_penalty"):
        restored.require_compatible(
            settings_for(
                LengthPenaltyConfig(
                    default=LengthPenaltyParams(length_type="chars", total_bonus=0.3)
                )
            )
        )
    with pytest.raises(ValueError, match="grpo.length_penalty"):
        restored.require_compatible(
            CaptureRewardSettings.from_configs(RewardPenaltyConfig(), None, None)
        )


def test_length_penalty_settings_preserve_partial_agent_overrides():
    from nemo_rl.utils.length_penalty import LengthPenaltyConfig, LengthPenaltyParams

    config = LengthPenaltyConfig(
        default=LengthPenaltyParams(
            length_type="chars", group_total_length_penalty_coeff=0.2
        ),
        agent_overrides={"agent": LengthPenaltyParams(total_bonus=0.1)},
    )
    settings = CaptureRewardSettings.from_configs(
        RewardPenaltyConfig(), None, None, config
    )
    restored = CaptureRewardSettings.from_state(settings.to_state())
    assert restored == settings
    # The exclude_unset projection keeps only the override field the user set, not
    # the model defaults, so a partial override still inherits the rest on restore.
    assert restored.length_penalty.rules["agent_overrides"]["agent"] == {
        "total_bonus": 0.1
    }


def test_length_metrics_pool_valid_rollouts_across_unequal_groups():
    observations = [
        FinalizedReward(f"row{i}", f"rollout{i}", reward, None)
        for i, reward in enumerate((1.1, 0.9, 1.0))
    ]
    metrics = aggregate_capture_reward_metrics(
        {
            "finalize/length_penalty/env_reward_mean_sum": [2.0, 1.0],
            "finalize/length_penalty/adjusted_frac_sum": [2.0, 0.0],
        },
        observations,
    )
    assert metrics["length_penalty/env_reward_mean"] == 1.0
    assert metrics["length_penalty/adjusted_frac"] == pytest.approx(2 / 3)


def test_checkpoint_inventory_retains_length_penalty_settings():
    from nemo_rl.algorithms.grpo import GRPOConfig
    from nemo_rl.algorithms.rollout_checkpointing.inventory import (
        capture_reward_settings,
    )
    from nemo_rl.algorithms.single_controller_utils.config import (
        MasterConfig,
        TokenCaptureConfig,
    )
    from nemo_rl.utils.length_penalty import LengthPenaltyConfig, LengthPenaltyParams

    config = LengthPenaltyConfig(
        default=LengthPenaltyParams(length_type="chars", total_bonus=0.2)
    )
    master = MasterConfig.model_construct(
        grpo=GRPOConfig(length_penalty=config),
        ppo=None,
        token_capture=TokenCaptureConfig(enabled=True),
        reward_penalties=RewardPenaltyConfig(),
        env={},
    )
    saved = capture_reward_settings(master)
    assert saved.length_penalty.rules == {
        "default": {"length_type": "chars", "total_bonus": 0.2}
    }
    restored = CaptureRewardSettings.from_state(saved.to_state())
    restored.require_compatible(saved)
