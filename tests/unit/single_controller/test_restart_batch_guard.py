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
        decision = collecting.evaluate(candidate(n), full=True)
        assert not decision.discard
        collecting.committed(decision.history_median)
    resumed = _get_grpo_save_state(asdict(state))
    assert resumed.restart_batch_length_history == [90, 110]
    guard = RestartBatchGuard(
        cfg, resumed.restart_batch_length_history, restarting=True
    )
    first = guard.evaluate(candidate(20), full=True)
    guard.committed(first.history_median)
    second = guard.evaluate(candidate(600), full=True)
    assert first.metrics["baseline_tokens"] == second.metrics["baseline_tokens"]
    assert first.metrics["short_flag"] == 1 and not first.discard
    assert second.discard and second.metrics["long_flag"] == 1
    third = guard.evaluate(candidate(600), full=True)
    assert not third.discard and not third.metrics["in_restart_window"]
    assert resumed.restart_batch_length_history == [110, 20]


@pytest.mark.parametrize(
    "history,lengths,full,scored",
    [
        ([100], candidate(1), True, False),
        ([100, None], candidate(1), True, False),
        ([100, 100], candidate(1), True, False),
        ([90, 110], CandidateLengths(rows=2, lengths=[1]), True, False),
        ([90, 110], candidate(1), False, False),
        ([99, 101], candidate(110), True, True),  # Small relative increase.
        ([10, 300], candidate(400), True, True),  # Wide reference variation.
    ],
)
def test_incomplete_or_below_threshold_candidate_passes(history, lengths, full, scored):
    cfg = RestartBatchGuardConfig(
        history_steps=2, discard_short=True, discard_long=True
    )
    decision = RestartBatchGuard(cfg, history, True).evaluate(lengths, full=full)
    assert decision.metrics["scored"] == scored
    assert not decision.discard and not decision.metrics["long_flag"]


@pytest.mark.parametrize("forest", [False, True])
def test_histograms_count_logical_rollouts_and_groups_once(forest):
    tags = [{GROUP_ID_TAG: group} for group in ("a", "a", "b")]
    histograms = [
        {
            "gen_tokens_per_sample/histogram": [20, 40],
            "math/gen_tokens_per_sample/histogram": [20, 40],
        }
    ]
    if forest:
        owners = ["a0", "a0", None, "b0"]
        tags = [
            {
                GROUP_ID_TAG: "b" if owner == "b0" else "a",
                "logical_rollout_id": owner,
                "is_execution_padding": owner is None,
            }
            for owner in owners
        ]
    else:
        histograms.append({"gen_tokens_per_sample/histogram": [60]})
    meta = KVBatchMeta(
        "rollout_data",
        "train",
        [str(i) for i in range(len(tags))],
        tags=tags,
        extra_info={ROLLOUT_METRICS: histograms},
    )
    lengths = CandidateLengths()
    lengths.add(meta, {"a": "restored_ready"})
    assert (lengths.rows, lengths.median()) == ((2, 20) if forest else (3, 40))
    metrics = (
        RestartBatchGuard(RestartBatchGuardConfig(), [], True)
        .evaluate(lengths, full=True)
        .metrics
    )
    assert metrics["groups/restored_ready"] == metrics["groups/fresh"] == 1
    assert metrics["route/math/p50_tokens"] == 20
    assert metrics["route/math/rows"] == 2
