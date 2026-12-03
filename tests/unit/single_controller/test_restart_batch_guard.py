# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from dataclasses import asdict

import pytest

from nemo_rl.algorithms.grpo import _get_grpo_save_state
from nemo_rl.algorithms.single_controller_utils.restart_batch_guard import (
    CandidateLengths,
    RestartBatchGuard,
    RestartBatchGuardConfig,
)
from nemo_rl.data_plane import KVBatchMeta
from nemo_rl.data_plane.schema import GROUP_ID_TAG, ROLLOUT_METRICS


def candidate(*lengths):
    return CandidateLengths(rows=len(lengths), lengths=list(lengths))


def test_history_roundtrip_and_frozen_restart_reference():
    cfg = RestartBatchGuardConfig(
        history_steps=2, candidate_batches=2, discard_long=True
    )
    state = _get_grpo_save_state({"current_step": 10})
    collecting = RestartBatchGuard(
        cfg, state.restart_batch_length_history, restarting=False
    )
    for n in (80, 90, 110):
        assert not collecting.evaluate(candidate(n), n, full=True)[0]
        collecting.committed(n)
    resumed = _get_grpo_save_state(asdict(state))
    assert resumed.restart_batch_length_history == [90, 110]
    guard = RestartBatchGuard(
        cfg, resumed.restart_batch_length_history, restarting=True
    )
    _, first = guard.evaluate(candidate(20), 20, full=True)
    guard.committed(20)
    discard, second = guard.evaluate(candidate(600), 600, full=True)
    assert first["baseline_tokens"] == second["baseline_tokens"]
    assert first["short_flag"] == 1 and not first["discarded"]
    assert discard and second["long_flag"] == 1
    discard, third = guard.evaluate(candidate(600), 600, full=True)
    assert not discard and not third["in_restart_window"]
    assert resumed.restart_batch_length_history == [110, 20]


@pytest.mark.parametrize(
    ("history", "lengths", "full"),
    [
        ([100], candidate(1), True),
        ([100, None], candidate(1), True),
        ([100, 100], candidate(1), True),
        ([90, 110], CandidateLengths(rows=2, lengths=[1]), True),
        ([90, 110], candidate(1), False),
    ],
)
def test_unscorable_batch_passes(history, lengths, full):
    cfg = RestartBatchGuardConfig(
        history_steps=2, discard_short=True, discard_long=True
    )
    discard, metrics = RestartBatchGuard(cfg, history, True).evaluate(
        lengths, lengths.median(), full=full
    )
    assert not discard and not metrics["scored"]


def test_collect_lengths_from_complete_histogram_and_report_origins_and_routes():
    meta = KVBatchMeta(
        partition_id="rollout_data",
        task_name="train",
        sample_ids=["a0", "a1", "b0"],
        tags=[{GROUP_ID_TAG: "a"}, {GROUP_ID_TAG: "a"}, {GROUP_ID_TAG: "b"}],
        extra_info={
            ROLLOUT_METRICS: [
                {
                    "gen_tokens_per_sample/histogram": [20, 40],
                    "math/gen_tokens_per_sample/histogram": [20, 40],
                },
                {"gen_tokens_per_sample/histogram": [60]},
            ]
        },
    )
    lengths = CandidateLengths()
    lengths.add(meta, {"a": "restored_ready"})
    assert lengths.median() == 40
    _, metrics = RestartBatchGuard(RestartBatchGuardConfig(), [], True).evaluate(
        lengths, lengths.median(), full=True
    )
    assert metrics["groups/restored_ready"] == metrics["groups/fresh"] == 1
    assert metrics["route/math/p50_tokens"] == 20
    assert metrics["route/math/rows"] == 2


def test_requires_both_relative_change_and_standard_deviation():
    cfg = RestartBatchGuardConfig(history_steps=2, discard_long=True)
    for history, median in [([99, 101], 110), ([10, 300], 400)]:
        discard, metrics = RestartBatchGuard(cfg, history, True).evaluate(
            candidate(median), median, full=True
        )
        assert metrics["scored"] and not metrics["long_flag"] and not discard


def test_forest_histogram_counts_logical_rollouts_once():
    meta = KVBatchMeta(
        partition_id="rollout_data",
        task_name="train",
        sample_ids=["a0", "a1", "pad", "b0"],
        tags=[
            {
                "logical_rollout_id": owner,
                "is_execution_padding": owner is None,
                GROUP_ID_TAG: "g",
            }
            for owner in ("a", "a", None, "b")
        ],
        extra_info={ROLLOUT_METRICS: [{"gen_tokens_per_sample/histogram": [20, 200]}]},
    )
    lengths = CandidateLengths()
    lengths.add(meta, {})
    assert lengths.rows == 2 and lengths.median() == 20
    assert lengths.origins["fresh"] == 1
