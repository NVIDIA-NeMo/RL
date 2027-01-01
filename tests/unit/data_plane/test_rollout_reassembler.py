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

"""S4: RolloutReassembler against a live TQ simple backend.

Drives the S1 golden call sequences end to end: stage the fixture's delta
rows via TQTokenSink, hand the fixture receipt to the finalizer, and require
the published canonical rows to match the fixture's frozen training row.
Every rejection path (missing rows, digest corruption, poisoned receipts)
must yield a masked placeholder — always N rows — and the group publisher's
min/max weight versions and staging cleanup must hold.

Marked nemo_gym (run with ``--nemo-gym-only``): the finalizer delegates
rebuild semantics to Gym's staging package.
"""

from __future__ import annotations

import subprocess
import sys
from collections import Counter
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
import torch

nemo_gym = pytest.importorskip("nemo_gym.token_id_capture.staging")

from nemo_gym.token_id_capture.staging.digest import (  # noqa: E402
    compute_extras_digest,
    compute_staging_digest,
)
from nemo_gym.token_id_capture.staging.records import (  # noqa: E402
    CallRecord,
    RolloutReceipt,
    StagedCallRecord,
)

from nemo_rl.data.captured_media import MediaColumnSpec  # noqa: E402
from nemo_rl.data.multimodal_utils import (  # noqa: E402
    WIRE_MULTIMODAL_FIELDS,
    PackedTensor,
    reassemble_packed_multimodal,
    row_shapes_key,
)
from nemo_rl.data_plane.schema import (  # noqa: E402
    ROUTE_PASSTHROUGH_FLAG,
    ROUTE_PLAN_TAG,
    SAMPLER_TOPK_FIELDS,
    SAMPLER_TOPK_LOGPROBS_FIELD,
    SAMPLER_TOPK_TOKEN_IDS_FIELD,
)
from nemo_rl.data_plane.tq_token_sink import (  # noqa: E402
    MEDIA_STAGING_FIELDS,
    STAGING_FIELDS,
    TQTokenSink,
    TQTokenSource,
)
from nemo_rl.data_plane.worker_mixin import TQWorkerMixin  # noqa: E402
from nemo_rl.experience.reward_penalties import RewardLogContext  # noqa: E402
from nemo_rl.experience.rollout_reassembler import RolloutReassembler  # noqa: E402
from nemo_rl.experience.route_assembly import RouteLayout  # noqa: E402
from nemo_rl.experience.route_plan import decode_route_plan  # noqa: E402
from nemo_rl.models.generation.megatron.token_capture import (  # noqa: E402
    TQMegatronTokenStager,
)
from tests.unit.data_plane.token_capture_test_fixtures import (  # noqa: E402
    build_fixture_artifacts,
    f32,
)

pytestmark = pytest.mark.nemo_gym

STAGING_PARTITION = "rollout_staging_fin_test"
CANONICAL_PARTITION = "rollout_data_fin_test"
PAD = 0


@pytest.fixture()
def partitions(tq_client):
    tq_client.register_partition(
        partition_id=STAGING_PARTITION,
        fields=list(STAGING_FIELDS),
        num_samples=64,
        consumer_tasks=["finalize"],
    )
    tq_client.register_partition(
        partition_id=CANONICAL_PARTITION,
        fields=[
            "input_ids",
            "input_lengths",
            "generation_logprobs",
            "token_mask",
            "sample_mask",
            "is_placeholder",
            "prompt_ids_for_adv",
            "total_reward",
            "mask_sample",
            "truncated",
        ],
        num_samples=64,
        consumer_tasks=["train"],
    )
    yield
    tq_client.clear_samples(sample_ids=None, partition_id=STAGING_PARTITION)
    tq_client.clear_samples(sample_ids=None, partition_id=CANONICAL_PARTITION)


def _finalizer(tq_client, **overrides) -> RolloutReassembler:
    kwargs = dict(
        partition_id=CANONICAL_PARTITION,
        staging_partition=STAGING_PARTITION,
        pad_token_id=PAD,
        # Well above every fixture's real row length (a handful of tokens),
        # so truncated defaults to False everywhere unless a test overrides
        # this to exercise the truncation-detection path deliberately.
        max_seq_len=4096,
    )
    kwargs.update(overrides)
    return RolloutReassembler(tq_client, **kwargs)


def _stage_fixture(tq_client, name: str, *, rollout_id: str | None = None):
    """Stage one golden fixture's rows (optionally re-keyed to rollout_id)
    and return (receipt_dict, expected LinearizedRow)."""
    records, receipt, row = build_fixture_artifacts(name, rollout_id=rollout_id)
    sink = TQTokenSink(tq_client, staging_partition=STAGING_PARTITION)
    for record in records:
        assert sink.stage(record).ok
    return receipt.model_dump(), row


def test_finalize_rollout_reproduces_the_golden_row(tq_client, partitions):
    receipt, expected = _stage_fixture(tq_client, "worked_example")
    finalizer = _finalizer(tq_client)
    row = finalizer.finalize_rollout("g7_r0", receipt, reward=1.0)
    assert row.valid, row.rejection_reason
    assert row.token_ids == expected.token_ids
    assert row.token_mask == [f32(m) for m in expected.token_mask]
    assert row.logprobs == [f32(p) for p in expected.logprobs]
    assert row.prompt_len == expected.prompt_len
    # The worked example spans a single weight version (wv 4 throughout).
    assert (row.min_wv, row.max_wv) == (4, 4)


def test_finalize_rollout_rejections(tq_client, partitions):
    finalizer = _finalizer(tq_client)
    assert (
        finalizer.finalize_rollout("r", None, reward=0.0).rejection_reason
        == "missing_receipt"
    )

    receipt, _ = _stage_fixture(tq_client, "single_call", rollout_id="rej_a")
    poisoned = dict(receipt, capture_poisoned=True)
    assert (
        finalizer.finalize_rollout("rej_a", poisoned, reward=0.0).rejection_reason
        == "capture_poisoned"
    )
    # Gym (since #2823) rejects an unpoisoned receipt with no terminal call, so
    # an empty manifest only reaches the finalizer poisoned, the way
    # ``nemo_gym.py`` emits it (``failure_reason="missing_terminal_row"``).
    unpoisoned_empty = dict(receipt, manifest=[], terminal_model_call_id=None)
    assert (
        finalizer.finalize_rollout(
            "rej_a", unpoisoned_empty, reward=0.0
        ).rejection_reason
        or ""
    ).startswith("invalid_receipt:")
    empty = dict(
        receipt,
        manifest=[],
        terminal_model_call_id=None,
        terminal_selection=None,
        capture_poisoned=True,
        failure_reason="missing_terminal_row",
    )
    assert (
        finalizer.finalize_rollout("rej_a", empty, reward=0.0).rejection_reason
        == "rollout_failed:missing_terminal_row"
    )
    wrong_identity = finalizer.finalize_rollout("someone_else", receipt, reward=0.0)
    assert (wrong_identity.rejection_reason or "").startswith("identity_mismatch")

    # A manifest naming rows that were never staged.
    ghost = dict(receipt)
    ghost["manifest"] = [
        {**entry, "staging_key": "ghost/row"} for entry in receipt["manifest"]
    ]
    missing = finalizer.finalize_rollout("rej_a", ghost, reward=0.0)
    assert (missing.rejection_reason or "").startswith("missing_staging_row")

    # Digest corruption: break the manifest digest. Gym's verifier owns the
    # comparison, so the rejection surfaces through rebuild_failed.
    corrupted = dict(receipt)
    corrupted["manifest"] = [
        {**entry, "digest": "0" * 64} for entry in receipt["manifest"]
    ]
    bad = finalizer.finalize_rollout("rej_a", corrupted, reward=0.0)
    assert (bad.rejection_reason or "").startswith("rebuild_failed:wrong_digest")


def _fetch_rows(tq_client, sample_ids):
    return tq_client.get_samples(
        sample_ids=sample_ids,
        partition_id=CANONICAL_PARTITION,
        select_fields=[
            "is_placeholder",
            "input_ids",
            "input_lengths",
            "generation_logprobs",
            "token_mask",
            "sample_mask",
            "prompt_ids_for_adv",
            "total_reward",
            "mask_sample",
            "truncated",
        ],
    )


def test_finalize_group_publishes_reward_components(tq_client, partitions):
    group_id = "grp_components"
    receipt, _ = _stage_fixture(
        tq_client, "worked_example", rollout_id=f"{group_id}_g0"
    )
    receipt["capture_key"] = f"{group_id}_g0"
    rollout_ids = [f"{group_id}_g0", f"{group_id}_g1"]

    _finalizer(tq_client).finalize_group(
        group_id,
        rollout_ids,
        [receipt, None],  # second rollout lost its receipt -> placeholder
        [1.5, 0.5],
        mask_sample=[False, False],
        fallback_weight_version=9,
        prompt_idx=17,
        reward_components=[
            {"reward/correctness": 1.0, "reward/format": 0.5},
            {"reward/correctness": 0.5, "reward/format": 0.0},
        ],
    )

    rows = tq_client.get_samples(
        sample_ids=rollout_ids,
        partition_id=CANONICAL_PARTITION,
        select_fields=["sample_mask", "reward/correctness", "reward/format"],
    )
    assert torch.as_tensor(rows["sample_mask"]).flatten().tolist() == [1.0, 0.0]
    correctness = torch.as_tensor(rows["reward/correctness"]).flatten()
    assert correctness.tolist() == [1.0, 0.5]
    assert correctness.dtype == torch.float32
    assert torch.as_tensor(rows["reward/format"]).flatten().tolist() == [0.5, 0.0]


def test_finalize_group_zero_fills_missing_reward_components(tq_client, partitions):
    group_id = "grp_partial_components"
    rollout_ids = [f"{group_id}_g0", f"{group_id}_g1", f"{group_id}_g2"]

    _finalizer(tq_client).finalize_group(
        group_id,
        rollout_ids,
        [None, None, None],
        [1.5, 0.0, 1.0],
        mask_sample=[False, False, False],
        fallback_weight_version=9,
        prompt_idx=17,
        # A sealed rollout has no components when its verifier omitted them or
        # when it was restored from a schema 11 or earlier ledger.
        reward_components=[
            {"reward/correctness": 1.0, "reward/format": 0.5},
            None,
            {"reward/correctness": 1.0},
        ],
    )

    rows = tq_client.get_samples(
        sample_ids=rollout_ids,
        partition_id=CANONICAL_PARTITION,
        select_fields=["reward/correctness", "reward/format"],
    )
    correctness = torch.as_tensor(rows["reward/correctness"]).flatten()
    assert correctness.tolist() == [1.0, 0.0, 1.0]
    assert torch.as_tensor(rows["reward/format"]).flatten().tolist() == [0.5, 0.0, 0.0]


def test_finalize_group_rejects_reward_components_for_forest_rows(tq_client):
    with pytest.raises(ValueError, match="Forest rows do not carry reward components"):
        _finalizer(tq_client).finalize_group(
            "grp_forest",
            ["grp_forest_g0"],
            [None],
            [1.0],
            mask_sample=[False],
            fallback_weight_version=9,
            prompt_idx=17,
            logical_selections=[],
            reward_components=[{"reward/correctness": 1.0}],
        )


def test_finalize_group_publishes_n_rows_with_placeholder(tq_client, partitions):
    group_id = "grp1"
    receipt, expected = _stage_fixture(
        tq_client, "worked_example", rollout_id=f"{group_id}_g0"
    )
    receipt["capture_key"] = f"{group_id}_g0"
    # Mark this receipt's terminal as heuristically selected so the group
    # metric sees a mixed declared/heuristic population.
    receipt["terminal_selection"] = "heuristic"
    rollout_ids = [f"{group_id}_g0", f"{group_id}_g1"]

    # max_seq_len pinned to the valid row's real length so the finalizer's
    # own truncation computation (seq_len == max_seq_len) has something real
    # to detect: the valid row should read truncated, the placeholder
    # (seq_len floored to 1) should not.
    valid_len = len(expected.token_ids)
    finalizer = _finalizer(tq_client, max_seq_len=valid_len)
    finalized = finalizer.finalize_group(
        group_id,
        rollout_ids,
        [receipt, None],  # second rollout lost its receipt -> placeholder
        [1.0, 0.0],
        mask_sample=[True, False],
        fallback_weight_version=9,
        prompt_idx=17,
        loss_multiplier=0.25,
        reward_log_contexts=[RewardLogContext("agent", None)] * 2,
    )
    assert not finalized.dropped
    assert finalized.meta is not None
    assert finalized.meta.sample_ids == rollout_ids
    assert [tag["prompt_idx"] for tag in finalized.meta.tags] == [17, 17]
    # Group staleness comes from the valid rollout's calls (wv 4), not the fallback.
    assert (finalized.group_min_wv, finalized.group_max_wv) == (4, 4)
    assert finalized.metrics["finalize/invalid_row_rate"] == 0.5
    # Only the valid row counts toward truncation; it fills max_seq_len.
    assert finalized.metrics["finalize/truncated_count"] == 1.0
    assert finalized.metrics["finalize/truncated_count/agent"] == 1.0
    # Text-only rollouts never carry media.
    assert finalized.metrics["finalize/media_row_rate"] == 0.0
    assert finalized.metrics["finalize/terminal_selection_heuristic_count"] == 1.0
    assert finalized.metrics["finalize/terminal_selection_heuristic_fraction"] == 0.5
    assert finalized.metrics["finalize/terminal_selection_declared_count"] == 0.0
    assert {
        key
        for key in finalized.metrics
        if key.startswith("finalize/terminal_selection_") and key.endswith("_count")
    } == {
        f"finalize/terminal_selection_{method}_count"
        for method in ("declared", "response_id", "content", "heuristic")
    }
    assert finalized.metrics["finalize/terminal_witness_disagreement_count"] == 0.0
    assert finalized.canonical_output_tokens == sum(expected.token_mask)

    rows = _fetch_rows(tq_client, rollout_ids)
    sample_mask = torch.as_tensor(rows["sample_mask"]).flatten()
    assert sample_mask.tolist() == [0.25, 0.0]
    assert torch.as_tensor(rows["is_placeholder"]).flatten().tolist() == [False, True]
    input_ids = torch.as_tensor(rows["input_ids"][0]).flatten()
    assert input_ids[:valid_len].tolist() == expected.token_ids
    # Placeholder borrows the valid sibling's prompt for baseline grouping.
    prompt = expected.token_ids[: expected.prompt_len]
    adv_prompt_valid = torch.as_tensor(rows["prompt_ids_for_adv"][0]).flatten()
    adv_prompt_placeholder = torch.as_tensor(rows["prompt_ids_for_adv"][1]).flatten()
    assert adv_prompt_valid.tolist() == prompt
    assert adv_prompt_placeholder.tolist() == prompt
    placeholder_mask = torch.as_tensor(rows["token_mask"][1]).flatten()
    assert placeholder_mask.sum().item() == 0.0
    rewards = torch.as_tensor(rows["total_reward"]).flatten()
    assert rewards.tolist() == [1.0, 0.0]
    # mask_sample rides along unchanged from the dispatcher; truncated is
    # computed here from each row's rebuilt length against max_seq_len (the
    # valid row's real length, pinned above) -- the placeholder's length is
    # floored to 1 and never matches, so only the valid row reads truncated.
    assert torch.as_tensor(rows["mask_sample"]).flatten().tolist() == [True, False]
    assert torch.as_tensor(rows["truncated"]).flatten().tolist() == [True, False]

    # The finalizer cleared its staged rows after publishing.
    with pytest.raises(KeyError):
        finalizer._source.fetch([receipt["manifest"][0]["staging_key"]])


@pytest.mark.parametrize(
    "infra_failure, expected, expected_rate",
    [(None, 0.25, None), ([True], 0.0, 1.0), ([False], 0.25, 0.0)],
)
def test_finalize_group_zeroes_infra_failure_weight(
    tq_client, partitions, infra_failure, expected, expected_rate
):
    """Under exclude_infra the dispatcher flags an infrastructure-failed row;
    it publishes with the dataset weight of an unusable row (0), as the native
    payload path does, while mask_sample still rides along unchanged. The
    group reports the flagged share as infra_failure_sample_rate, like the
    other trainers."""
    group_id = "grp_infra"
    receipt, expected_row = _stage_fixture(
        tq_client, "worked_example", rollout_id=f"{group_id}_g0"
    )
    receipt["capture_key"] = f"{group_id}_g0"
    finalizer = _finalizer(tq_client, max_seq_len=len(expected_row.token_ids) + 1)
    finalized = finalizer.finalize_group(
        group_id,
        [f"{group_id}_g0"],
        [receipt],
        [0.0],
        mask_sample=[True],
        fallback_weight_version=9,
        prompt_idx=17,
        loss_multiplier=0.25,
        infra_failure=infra_failure,
    )

    assert not finalized.dropped
    rows = _fetch_rows(tq_client, [f"{group_id}_g0"])
    assert torch.as_tensor(rows["sample_mask"]).flatten().tolist() == [expected]
    assert torch.as_tensor(rows["is_placeholder"]).flatten().tolist() == [False]
    assert torch.as_tensor(rows["mask_sample"]).flatten().tolist() == [True]
    assert finalized.metrics.get("infra_failure_sample_rate") == expected_rate
    # The zero-variance check reads the same flag per reward row.
    assert finalized.reward_infra_failure == infra_failure


def test_finalize_group_stamps_agent_names_for_agent_overrides(tq_client, partitions):
    """grpo.agent_overrides: every published row's tag names its rollout's agent."""
    group_id = "grp_agent_tags"
    rollout_ids = [f"{group_id}_g{i}" for i in range(3)]
    receipts = []
    for rollout_id in rollout_ids:
        receipt, _ = _stage_fixture(tq_client, "worked_example", rollout_id=rollout_id)
        receipt["capture_key"] = rollout_id
        receipts.append(receipt)
    contexts = [
        RewardLogContext("rubric_judge_agent", None),
        None,
        RewardLogContext("rubric_judge_agent", None),
    ]
    finalized = _finalizer(tq_client, stamp_agent_names=True).finalize_group(
        group_id,
        rollout_ids,
        receipts,
        [1.0, 0.0, 1.0],
        mask_sample=[False, False, False],
        fallback_weight_version=9,
        prompt_idx=3,
        reward_log_contexts=contexts,
    )
    # The row without a context takes its group's agent.
    assert [tag["agent_name"] for tag in finalized.meta.tags] == [
        "rubric_judge_agent"
    ] * 3


def test_finalize_group_does_not_stamp_agent_names_by_default(tq_client, partitions):
    group_id = "grp_no_agent_tags"
    rollout_ids = [f"{group_id}_g{i}" for i in range(2)]
    receipts = []
    for rollout_id in rollout_ids:
        receipt, _ = _stage_fixture(tq_client, "worked_example", rollout_id=rollout_id)
        receipt["capture_key"] = rollout_id
        receipts.append(receipt)
    finalized = _finalizer(tq_client).finalize_group(
        group_id,
        rollout_ids,
        receipts,
        [1.0, 0.0],
        mask_sample=[False, False],
        fallback_weight_version=9,
        prompt_idx=3,
        reward_log_contexts=[RewardLogContext("rubric_judge_agent", None)] * 2,
    )
    assert all("agent_name" not in tag for tag in finalized.meta.tags)


@pytest.mark.parametrize(
    ("stopped_call", "finish_reason", "attribution_reason", "truncated"),
    [
        # The scored terminal stopped at its output-token cap: truncated even
        # though the row is far shorter than max_seq_len.
        ("terminal", "length", None, True),
        # Token-identical retries of the terminal recorded different finish
        # reasons: Gym gives no verdict, so the row is not truncated.
        ("terminal", "length", "finish_reason_disagreement", False),
        # A normal stop, or a cap hit on an earlier call that the terminal
        # continued from, is not truncation.
        ("terminal", "stop", None, False),
        ("parent", "length", None, False),
    ],
)
def test_finalize_group_counts_output_cap_stops_as_truncated(
    tq_client, partitions, stopped_call, finish_reason, attribution_reason, truncated
):
    group_id = "grpcap"
    rollout_id = f"{group_id}_g0"
    receipt, expected = _stage_fixture(
        tq_client, "worked_example", rollout_id=rollout_id
    )
    receipt["capture_key"] = rollout_id
    if attribution_reason is not None:
        receipt["terminal_attribution_reason"] = attribution_reason
    terminal = receipt["terminal_model_call_id"]
    target = next(
        record
        for record in receipt["manifest"]
        if (record["model_call_id"] == terminal) == (stopped_call == "terminal")
    )
    target["response_status"] = "completed" if finish_reason == "stop" else "incomplete"
    target["finish_reason"] = finish_reason
    finalizer = _finalizer(tq_client)
    assert len(expected.token_ids) < 4096

    finalized = finalizer.finalize_group(
        group_id,
        [rollout_id],
        [receipt],
        [0.5],
        mask_sample=[False],
        fallback_weight_version=0,
        prompt_idx=0,
        reward_log_contexts=[RewardLogContext("agent", None)],
    )

    assert finalized.metrics["finalize/invalid_row_rate"] == 0.0
    assert finalized.metrics["finalize/truncated_count"] == float(truncated)
    assert finalized.metrics["finalize/truncated_count/agent"] == float(truncated)
    assert finalized.reward_truncated == [truncated]
    rows = _fetch_rows(tq_client, [rollout_id])
    assert torch.as_tensor(rows["truncated"]).flatten().tolist() == [truncated]


def test_finalize_group_skips_unset_terminal_selection(tq_client, partitions):
    group_id = "grp_unset"
    receipt, expected = _stage_fixture(
        tq_client, "worked_example", rollout_id=f"{group_id}_g0"
    )
    receipt["capture_key"] = f"{group_id}_g0"
    assert receipt["terminal_selection"] == "declared"
    # A manifest that never parsed ran no attribution stage, so the receipt
    # carries terminal_selection=None (Gym #2823, pinned 9fc05c0f) rather than a method.
    unset = {
        "capture_key": f"{group_id}_g1",
        "reward": 0.0,
        "terminal_model_call_id": None,
        "manifest": [],
        "capture_poisoned": True,
        "failure_reason": "invalid_manifest_row",
        "terminal_selection": None,
        "terminal_attribution_reason": None,
    }
    rollout_ids = [f"{group_id}_g0", f"{group_id}_g1"]

    finalizer = _finalizer(tq_client, max_seq_len=len(expected.token_ids))
    finalized = finalizer.finalize_group(
        group_id,
        rollout_ids,
        [receipt, unset],
        [1.0, 0.0],
        mask_sample=[True, False],
        fallback_weight_version=9,
        prompt_idx=3,
        loss_multiplier=1.0,
    )
    assert not finalized.dropped
    metrics = finalized.metrics
    # The unset receipt still counts toward the group-wide totals ...
    assert metrics["finalize/invalid_row_rate"] == 0.5
    assert metrics["finalize/capture_poisoned_rollouts"] == 1.0
    assert metrics["finalize/capture_failure_reason_rollout_failed_count"] == 1.0
    assert metrics["finalize/terminal_selection_declared_count"] == 1.0
    assert metrics["finalize/terminal_selection_declared_fraction"] == 0.5
    assert metrics["finalize/terminal_selection_heuristic_count"] == 0.0
    # ... but lands in no per-method bucket: None is not a method, so the
    # buckets sum to the attributed receipts only and no None key is emitted.
    assert not [key for key in metrics if "terminal_selection_None" in key]
    bucket_counts = [
        value
        for key, value in metrics.items()
        if key.startswith("finalize/terminal_selection_") and key.endswith("_count")
    ]
    assert sum(bucket_counts) == 1.0


STAGING_PARTITION_TOPK = "rollout_staging_topk_fin_test"
CANONICAL_PARTITION_TOPK = "rollout_data_topk_fin_test"
TOPK = 3


@pytest.fixture()
def topk_partitions(tq_client):
    tq_client.register_partition(
        partition_id=STAGING_PARTITION_TOPK,
        fields=list(STAGING_FIELDS) + list(SAMPLER_TOPK_FIELDS),
        num_samples=64,
        consumer_tasks=["finalize"],
    )
    tq_client.register_partition(
        partition_id=CANONICAL_PARTITION_TOPK,
        fields=[
            "input_ids",
            "input_lengths",
            "generation_logprobs",
            "token_mask",
            "sample_mask",
            "prompt_ids_for_adv",
            "total_reward",
            "mask_sample",
            "truncated",
            *SAMPLER_TOPK_FIELDS,
        ],
        num_samples=64,
        consumer_tasks=["train"],
    )
    yield
    tq_client.clear_samples(sample_ids=None, partition_id=STAGING_PARTITION_TOPK)
    tq_client.clear_samples(sample_ids=None, partition_id=CANONICAL_PARTITION_TOPK)


def _topk_finalizer(tq_client) -> RolloutReassembler:
    return RolloutReassembler(
        tq_client,
        partition_id=CANONICAL_PARTITION_TOPK,
        staging_partition=STAGING_PARTITION_TOPK,
        pad_token_id=PAD,
        max_seq_len=4096,
        top_logprobs=TOPK,
    )


def _stage_fixture_with_topk(
    tq_client, name: str, *, rollout_id: str, short_call: str | None = None
):
    """Stage a fixture plus a distinct top-k per call.

    Returns (receipt_dict, expected LinearizedRow, expected row ids, expected
    row log-probs); the expectation follows the row's link spans: zeros for
    each span's carried tokens, then that call's fragment. ``short_call``
    stages one row too few for that call.
    """
    records, receipt, row = build_fixture_artifacts(name, rollout_id=rollout_id)
    sink = TQTokenSink(tq_client, staging_partition=STAGING_PARTITION_TOPK)
    fragments = {}
    for call_idx, record in enumerate(records):
        generated = int(sum(record.token_mask_delta))
        ids = torch.arange(generated * TOPK, dtype=torch.int32).reshape(generated, TOPK)
        ids = ids + 100 * (call_idx + 1)
        logprobs = -(torch.arange(generated * TOPK, dtype=torch.float32) + call_idx + 1)
        logprobs = logprobs.reshape(generated, TOPK) / 10
        if record.model_call_id == short_call:
            ids, logprobs = ids[:-1], logprobs[:-1]
        assert sink.stage(
            record,
            attachments={
                "sampler_topk_token_ids": ids,
                "sampler_topk_logprobs": logprobs,
            },
        ).ok
        fragments[record.model_call_id] = (ids, logprobs)
    expected_ids, expected_logprobs = [], []
    for call_id, carry_len, _generation_len in row.link_spans:
        ids, logprobs = fragments[call_id]
        expected_ids += [torch.zeros((carry_len, TOPK), dtype=torch.int32), ids]
        expected_logprobs += [torch.zeros((carry_len, TOPK)), logprobs]
    return (
        receipt.model_dump(),
        row,
        torch.cat(expected_ids),
        torch.cat(expected_logprobs),
    )


def test_finalize_group_publishes_the_sampler_topk(tq_client, topk_partitions):
    group_id = "topk_grp"
    receipt, expected, expected_ids, expected_logprobs = _stage_fixture_with_topk(
        tq_client, "worked_example", rollout_id=f"{group_id}_g0"
    )
    rollout_ids = [f"{group_id}_g0", f"{group_id}_g1"]

    finalized = _topk_finalizer(tq_client).finalize_group(
        group_id,
        rollout_ids,
        [receipt, None],  # second rollout lost its receipt -> placeholder
        [1.0, 0.0],
        mask_sample=[True, False],
        fallback_weight_version=9,
        prompt_idx=3,
    )

    assert not finalized.dropped
    assert set(SAMPLER_TOPK_FIELDS) <= set(finalized.meta.fields)
    rows = tq_client.get_samples(
        sample_ids=rollout_ids,
        partition_id=CANONICAL_PARTITION_TOPK,
        select_fields=["token_mask", *SAMPLER_TOPK_FIELDS],
    )
    length = len(expected.token_ids)
    ids = torch.as_tensor(rows[SAMPLER_TOPK_TOKEN_IDS_FIELD][0])
    logprobs = torch.as_tensor(rows[SAMPLER_TOPK_LOGPROBS_FIELD][0])
    assert ids.dtype == torch.int32
    assert logprobs.dtype == torch.float32
    assert torch.equal(ids[:length], expected_ids)
    assert torch.equal(logprobs[:length], expected_logprobs)
    # Token-aligned: zeros exactly on the carried (mask 0) positions.
    generated = torch.as_tensor(rows["token_mask"][0]).flatten()[:length].bool()
    assert not ids[:length][~generated].any()
    assert ids[:length][generated].all()
    placeholder = torch.as_tensor(rows[SAMPLER_TOPK_TOKEN_IDS_FIELD][1])
    assert tuple(placeholder.shape) == (1, TOPK)
    assert not placeholder.any()


def test_finalize_rollout_rejects_a_topk_fragment_of_the_wrong_length(
    tq_client, topk_partitions
):
    receipt, _, _, _ = _stage_fixture_with_topk(
        tq_client, "worked_example", rollout_id="topk_short", short_call="c2"
    )
    row = _topk_finalizer(tq_client).finalize_rollout("topk_short", receipt, reward=1.0)
    assert row.rejection_reason == "topk_length_mismatch:c2"


def test_finalize_rollout_rejects_a_row_without_topk(tq_client, topk_partitions):
    records, receipt, _ = build_fixture_artifacts("single_call", rollout_id="topk_none")
    sink = TQTokenSink(tq_client, staging_partition=STAGING_PARTITION_TOPK)
    for record in records:
        assert sink.stage(record).ok
    row = _topk_finalizer(tq_client).finalize_rollout(
        "topk_none", receipt.model_dump(), reward=0.0
    )
    assert (row.rejection_reason or "").startswith("missing_staging_row")


def test_finalize_group_maps_physical_attempt_to_stable_canonical_id(
    tq_client, partitions
):
    group_id = "stable"
    physical_id = f"{group_id}_g0_aattempt"
    canonical_id = f"{group_id}_g0"
    receipt, _ = _stage_fixture(
        tq_client,
        "worked_example",
        rollout_id=physical_id,
    )
    receipt["capture_key"] = physical_id

    finalized = _finalizer(tq_client).finalize_group(
        group_id,
        [physical_id],
        [receipt],
        [1.0],
        mask_sample=[False],
        fallback_weight_version=4,
        prompt_idx=17,
        canonical_sample_ids=[canonical_id],
    )

    assert finalized.meta is not None
    assert finalized.meta.sample_ids == [canonical_id]
    assert _fetch_rows(tq_client, [canonical_id])["input_ids"] is not None


def test_finalize_group_reports_valid_and_total_row_counts(tq_client, partitions):
    """The finalizer reports validity; the controller owns replacement policy."""
    group_id = "grp2"
    rollout_ids = [f"{group_id}_g0", f"{group_id}_g1"]
    finalizer = _finalizer(tq_client)
    finalized = finalizer.finalize_group(
        group_id,
        rollout_ids,
        [None, None],
        [0.0, 0.0],
        mask_sample=[False] * 2,
        fallback_weight_version=3,
        prompt_idx=17,
    )
    assert not finalized.dropped
    assert finalized.meta is not None
    assert finalized.valid_row_count == 0
    assert finalized.total_row_count == 2
    assert (finalized.group_min_wv, finalized.group_max_wv) == (3, 3)
    rows = _fetch_rows(tq_client, rollout_ids)
    sample_mask = torch.as_tensor(rows["sample_mask"]).flatten()
    assert sample_mask.tolist() == [0.0, 0.0]  # published as placeholders, not dropped


def _count_staging_reads(finalizer, monkeypatch) -> list[list[str]]:
    reads: list[list[str]] = []
    fetch = finalizer._source.fetch_for_finalization

    def counting_fetch(staging_keys, **kwargs):
        reads.append(list(staging_keys))
        return fetch(staging_keys, **kwargs)

    monkeypatch.setattr(finalizer._source, "fetch_for_finalization", counting_fetch)
    return reads


def _stage_group(tq_client, group_id: str, size: int):
    rollout_ids = [f"{group_id}_g{i}" for i in range(size)]
    staged = [
        _stage_fixture(tq_client, "worked_example", rollout_id=rollout_id)
        for rollout_id in rollout_ids
    ]
    receipts = [receipt for receipt, _ in staged]
    for rollout_id, receipt in zip(rollout_ids, receipts):
        receipt["capture_key"] = rollout_id
    return rollout_ids, receipts, [row for _, row in staged]


def _finalize_text_group(finalizer, group_id, rollout_ids, receipts):
    return finalizer.finalize_group(
        group_id,
        rollout_ids,
        receipts,
        [1.0] * len(rollout_ids),
        mask_sample=[True] * len(rollout_ids),
        fallback_weight_version=0,
        prompt_idx=0,
    )


def test_finalize_group_reads_all_staged_calls_in_one_fetch(
    tq_client, partitions, monkeypatch
):
    rollout_ids, receipts, expected = _stage_group(tq_client, "grp_batch", 3)
    finalizer = _finalizer(tq_client)
    reads = _count_staging_reads(finalizer, monkeypatch)

    finalized = _finalize_text_group(finalizer, "grp_batch", rollout_ids, receipts)

    assert reads == [
        [entry["staging_key"] for receipt in receipts for entry in receipt["manifest"]]
    ]
    assert finalized.valid_row_count == 3
    rows = _fetch_rows(tq_client, rollout_ids)
    for index, row in enumerate(expected):
        input_ids = torch.as_tensor(rows["input_ids"][index]).flatten()
        assert input_ids[: len(row.token_ids)].tolist() == row.token_ids


def test_finalize_group_falls_back_to_per_rollout_reads_on_a_missing_row(
    tq_client, partitions, monkeypatch
):
    rollout_ids, receipts, _ = _stage_group(tq_client, "grp_miss", 2)
    tq_client.clear_samples(
        sample_ids=[receipts[1]["manifest"][0]["staging_key"]],
        partition_id=STAGING_PARTITION,
    )
    finalizer = _finalizer(tq_client)
    reads = _count_staging_reads(finalizer, monkeypatch)

    finalized = _finalize_text_group(finalizer, "grp_miss", rollout_ids, receipts)

    assert len(reads) == 3
    assert finalized.valid_row_count == 1
    rows = _fetch_rows(tq_client, rollout_ids)
    assert torch.as_tensor(rows["is_placeholder"]).flatten().tolist() == [False, True]


# ---------------------------------------------------------------------------
# Router replay (R3): routed_experts rebuilt from staged extras and published
# ---------------------------------------------------------------------------

_R3_PARTITION = "rollout_data_fin_r3_test"
_R3_STAGING = "rollout_staging_fin_r3_test"


@pytest.fixture()
def r3_partitions(tq_client):
    from nemo_rl.data_plane.tq_token_sink import ROUTED_EXPERTS_FIELD

    tq_client.register_partition(
        partition_id=_R3_STAGING,
        fields=list(STAGING_FIELDS) + [ROUTED_EXPERTS_FIELD],
        num_samples=64,
        consumer_tasks=["finalize"],
    )
    tq_client.register_partition(
        partition_id=_R3_PARTITION,
        fields=[
            "input_ids",
            "input_lengths",
            "generation_logprobs",
            "token_mask",
            "sample_mask",
            "prompt_ids_for_adv",
            "total_reward",
            "mask_sample",
            "truncated",
            "routed_experts",
        ],
        num_samples=64,
        consumer_tasks=["train"],
    )
    yield
    tq_client.clear_samples(sample_ids=None, partition_id=_R3_STAGING)
    tq_client.clear_samples(sample_ids=None, partition_id=_R3_PARTITION)


def _staged_routes_for(call_idx: int, record: StagedCallRecord) -> list:
    """Fake routes for one call, saved the same way as the vLLM worker saves them.

    Shape: [rows][2 layers][top-2]. Each new token gets an easy-to-spot route
    (``call*1000 + pos``). The last token gets ``-1``, because vLLM has no route
    for it. A call with a parent starts with one extra row (``call*1000 + 900``):
    the real route of the parent's last token.
    """
    routes = [
        [[call_idx * 1000 + pos, call_idx * 1000 + pos + 500] for _ in range(2)]
        for pos in range(len(record.token_ids_delta))
    ]
    routes[-1] = [[-1, -1]] * 2
    if record.prev_len > 0:
        boundary_row = [[call_idx * 1000 + 900, call_idx * 1000 + 900]] * 2
        routes = [boundary_row] + routes
    return routes


def _assembled_routes(call_ids: list[str], routes_by_call: dict) -> list:
    """Expected training routes for a linear chain of staged calls.

    Each call contributes its delta rows; each child's leading boundary row
    replaces the parent's last row (vLLM's placeholder for the last sampled token).
    """
    assembled: list = []
    for index, call_id in enumerate(call_ids):
        staged = routes_by_call[call_id]
        if index > 0:
            assembled[-1] = staged[0]
            staged = staged[1:]
        assembled.extend(staged)
    return assembled


def _record_with_routes(record: StagedCallRecord, routes: list) -> StagedCallRecord:
    extras = {"routed_experts": routes}
    extras_digest = compute_extras_digest(extras)
    digest = compute_staging_digest(
        schema_version=record.schema_version,
        digest_version=record.digest_version,
        extras_digest_version=record.extras_digest_version,
        capture_key=record.capture_key,
        model_call_id=record.model_call_id,
        parent_call_id=record.parent_call_id,
        mode=record.mode,
        prev_len=record.prev_len,
        delta_len=record.delta_len,
        cum_len=record.cum_len,
        weight_version=record.weight_version,
        token_ids_delta=record.token_ids_delta,
        token_mask_delta=record.token_mask_delta,
        generation_log_probs_delta=record.generation_log_probs_delta,
        extras_digest=extras_digest,
        chain_hash=record.chain_hash,
        cumulative_hash=record.cumulative_hash,
    )
    return StagedCallRecord.model_validate(
        record.model_dump()
        | {"extras": extras, "extras_digest": extras_digest, "digest": digest}
    )


def _receipt_with_staged_records(receipt, records):
    manifest_by_id = {record.model_call_id: record for record in receipt.manifest}
    return receipt.model_copy(
        update={
            "manifest": [
                manifest_by_id[record.model_call_id].model_copy(
                    update={
                        "digest": record.digest,
                        "extras_digest": record.extras_digest,
                    }
                )
                for record in records
            ]
        }
    )


def _stage_fixture_with_routes(tq_client, name: str, *, rollout_id: str):
    """Stage the golden fixture with per-call routed_experts extras attached.

    Returns (receipt_dict, expected LinearizedRow, routes_by_call).
    """
    records, receipt, row = build_fixture_artifacts(name, rollout_id=rollout_id)
    sink = TQTokenSink(tq_client, staging_partition=_R3_STAGING)
    routes_by_call = {}
    staged_records = []
    for idx, record in enumerate(records):
        routes = _staged_routes_for(idx, record)
        routes_by_call[record.model_call_id] = routes
        staged = _record_with_routes(record, routes)
        staged_records.append(staged)
        assert sink.stage(staged).ok
    receipt = _receipt_with_staged_records(receipt, staged_records)
    return receipt.model_dump(), row, routes_by_call


def test_finalize_group_publishes_routed_experts(tq_client, r3_partitions):
    group_id = "grpr3"
    rollout_ids = [f"{group_id}_g0", f"{group_id}_g1"]
    receipt, expected, routes_by_call = _stage_fixture_with_routes(
        tq_client, "worked_example", rollout_id=rollout_ids[0]
    )

    finalizer = RolloutReassembler(
        tq_client,
        partition_id=_R3_PARTITION,
        staging_partition=_R3_STAGING,
        pad_token_id=PAD,
        max_seq_len=4096,
        router_replay_enabled=True,
    )
    finalized = finalizer.finalize_group(
        group_id,
        rollout_ids,
        [receipt, None],  # second rollout -> placeholder
        [1.0, 0.0],
        mask_sample=[False] * 2,
        fallback_weight_version=9,
        prompt_idx=17,
    )
    assert not finalized.dropped
    assert "routed_experts" in finalized.meta.fields
    assert finalized.metrics["finalize/routed_experts_row_coverage"] == 1.0
    assert finalized.metrics["finalize/routed_experts_sentinel_token_fraction"] == 0.0

    rows = tq_client.get_samples(
        sample_ids=rollout_ids,
        partition_id=_R3_PARTITION,
        select_fields=["routed_experts", "input_lengths"],
    )
    # Valid row: the delivered chain's staged extras in chain order, with each
    # turn's last token carrying the next call's route (the golden fixture is
    # a single linear chain).
    expected_routes = _assembled_routes(expected.call_ids, routes_by_call)
    valid_len = len(expected.token_ids)
    assert len(expected_routes) == valid_len
    published = torch.as_tensor(rows["routed_experts"][0]).reshape(-1, 2, 2)
    assert published[:valid_len].tolist() == expected_routes
    # Placeholder row: all-sentinel (Megatron self-routes; sample_mask 0).
    placeholder = torch.as_tensor(rows["routed_experts"][1])
    assert bool(placeholder.eq(-1).all().item())


def _stage_minf_call(stager, admission, *, prompt, generated, routes):
    """Stage one MInf call the way the serving worker does and return its coords."""
    result = stager.stage(
        f"minf-{admission.model_call_id}",
        SimpleNamespace(
            prompt_token_ids=prompt,
            generated_token_ids=generated,
            generated_log_probs=[-0.1] * len(generated),
            # MInf hands routes over as a numpy int16 array, not a torch tensor.
            routing_indices=routes,
        ),
        finished_metadata=SimpleNamespace(policy_epoch=[(0, 4)]),
        offload_params={"ng_capture": admission.model_dump(mode="json")},
    )
    assert result is not None
    coords = result.response_metadata["ng_commit_coords"]
    assert coords["disposition"] == "staged", coords
    return coords


def _manifest_from_coords(coords: dict, *, mode: str) -> CallRecord:
    return CallRecord(
        model_call_id=coords["model_call_id"],
        parent_call_id=coords["parent_call_id"],
        mode=mode,
        prev_len=coords["prev_len"],
        delta_len=coords["delta_len"],
        cum_len=coords["cum_len"],
        weight_version=coords["weight_version"],
        digest=coords["digest"],
        extras_digest=coords["extras_digest"],
        staging_key=coords["staging_key"],
        chain_hash=coords["chain_hash"],
        cumulative_hash=coords["cumulative_hash"],
        response_id=f"chatcmpl-{coords['model_call_id']}",
    )


def test_finalize_group_publishes_minf_routes_staged_through_the_stager(
    tq_client, r3_partitions
):
    """MInf ``[T - 1, L, K]`` routes survive stager -> TQ -> reassembler end to end.

    Stages a two-call chain through TQMegatronTokenStager (the only path that
    runs _delta_align_minf_routing_indices) and asserts the published
    ``[B, S, L, K]`` tensor. Call 1's last token is sampled but never fed in,
    so only call 2's prefill routes it; call 2's leading boundary row fills
    that slot, leaving ``-1`` only on the row's final token.
    """
    group_id = "grpr3minf"
    rollout_id = f"{group_id}_g0"
    stager = TQMegatronTokenStager(
        TQTokenSink(tq_client, staging_partition=_R3_STAGING),
        require_routed_experts=True,
    )
    # Call 1: text root, prompt [10, 11] + generated [12, 13] -> 4 tokens, 3 routed.
    routes_c1 = np.arange(3 * 2 * 2, dtype=np.int16).reshape(3, 2, 2)
    coords_c1 = _stage_minf_call(
        stager,
        nemo_gym.CaptureAdmission(
            capture_key=rollout_id, model_call_id="c1", mode="text"
        ),
        prompt=[10, 11],
        generated=[12, 13],
        routes=routes_c1,
    )
    # Call 2: continuation over the 4-token prefix plus a new user turn
    # [20, 21] and generated [22] -> 7 tokens, 6 routed, staged rows 3..6
    # (row 3 is the boundary row for call 1's last token).
    routes_c2 = (100 + np.arange(6 * 2 * 2, dtype=np.int16)).reshape(6, 2, 2)
    coords_c2 = _stage_minf_call(
        stager,
        nemo_gym.CaptureAdmission(
            capture_key=rollout_id,
            model_call_id="c2",
            parent_call_id="c1",
            prev_len=4,
            mode="token_in",
            required_prefix_token_ids=[10, 11, 12, 13],
            parent_chain_hash=coords_c1["chain_hash"],
        ),
        prompt=[10, 11, 12, 13, 20, 21],
        generated=[22],
        routes=routes_c2,
    )
    receipt = nemo_gym.RolloutReceipt(
        capture_key=rollout_id,
        terminal_model_call_id="c2",
        manifest=[
            _manifest_from_coords(coords_c1, mode="text"),
            _manifest_from_coords(coords_c2, mode="token_in"),
        ],
        terminal_selection="declared",
    )

    finalizer = RolloutReassembler(
        tq_client,
        partition_id=_R3_PARTITION,
        staging_partition=_R3_STAGING,
        pad_token_id=PAD,
        max_seq_len=4096,
        router_replay_enabled=True,
    )
    finalized = finalizer.finalize_group(
        group_id,
        [rollout_id],
        [receipt.model_dump()],
        [1.0],
        mask_sample=[False],
        fallback_weight_version=4,
        prompt_idx=3,
    )
    assert not finalized.dropped
    assert finalized.metrics["finalize/routed_experts_row_coverage"] == 1.0
    # Only the final token lacks a route, and it is not counted.
    assert finalized.metrics["finalize/routed_experts_sentinel_token_fraction"] == 0

    rows = tq_client.get_samples(
        sample_ids=[rollout_id],
        partition_id=_R3_PARTITION,
        select_fields=["input_ids", "input_lengths", "routed_experts"],
    )
    seq_len = int(torch.as_tensor(rows["input_lengths"][0]).reshape(-1)[0])
    assert seq_len == 7
    assert torch.as_tensor(rows["input_ids"][0])[:seq_len].tolist() == [
        10,
        11,
        12,
        13,
        20,
        21,
        22,
    ]
    sentinel = [[-1, -1], [-1, -1]]
    published = torch.as_tensor(rows["routed_experts"][0]).reshape(-1, 2, 2)
    assert published[:seq_len].tolist() == [
        *routes_c1.tolist(),
        routes_c2[3].tolist(),
        routes_c2[4].tolist(),
        routes_c2[5].tolist(),
        sentinel,
    ]


def test_finalize_group_router_replay_without_routes_fails_loudly(
    tq_client, r3_partitions
):
    group_id = "grpr3b"
    rollout_id = f"{group_id}_g0"
    records, receipt, _ = build_fixture_artifacts(
        "worked_example", rollout_id=rollout_id
    )
    sink = TQTokenSink(tq_client, staging_partition=_R3_STAGING)
    for record in records:
        assert sink.stage(record).ok  # no extras staged

    finalizer = RolloutReassembler(
        tq_client,
        partition_id=_R3_PARTITION,
        staging_partition=_R3_STAGING,
        pad_token_id=PAD,
        max_seq_len=4096,
        router_replay_enabled=True,
    )
    with pytest.raises(RuntimeError, match="routed_experts"):
        finalizer.finalize_group(
            group_id,
            [rollout_id],
            [receipt.model_dump()],
            [1.0],
            mask_sample=[False],
            fallback_weight_version=9,
            prompt_idx=17,
        )


# ---------------------------------------------------------------------------
# Deferred router replay: canonical small rows + strict plans, worker assembly
# ---------------------------------------------------------------------------

_R3_DEFERRED_PARTITION = "rollout_data_fin_r3_deferred_test"
_R3_DEFERRED_STAGING = "rollout_staging_fin_r3_deferred_test"


@pytest.fixture()
def r3_deferred_partitions(tq_client):
    from nemo_rl.data_plane.tq_token_sink import ROUTED_EXPERTS_FIELD

    tq_client.register_partition(
        partition_id=_R3_DEFERRED_STAGING,
        fields=list(STAGING_FIELDS) + [ROUTED_EXPERTS_FIELD],
        num_samples=64,
        consumer_tasks=["finalize", "prev_lp", "train"],
    )
    tq_client.register_partition(
        partition_id=_R3_DEFERRED_PARTITION,
        fields=[
            "input_ids",
            "input_lengths",
            "generation_logprobs",
            "token_mask",
            "sample_mask",
            "prompt_ids_for_adv",
            "total_reward",
            "mask_sample",
            "truncated",
        ],
        num_samples=64,
        consumer_tasks=["train"],
    )
    yield
    tq_client.clear_samples(sample_ids=None, partition_id=_R3_DEFERRED_STAGING)
    tq_client.clear_samples(sample_ids=None, partition_id=_R3_DEFERRED_PARTITION)


def _stage_deferred_fixture(tq_client, *, rollout_id: str):
    records, receipt, row = build_fixture_artifacts(
        "worked_example", rollout_id=rollout_id
    )
    sink = TQTokenSink(tq_client, staging_partition=_R3_DEFERRED_STAGING)
    routes_by_call = {}
    staged_records = []
    for idx, record in enumerate(records):
        routes = _staged_routes_for(idx, record)
        routes_by_call[record.model_call_id] = routes
        staged = _record_with_routes(record, routes)
        staged_records.append(staged)
        assert sink.stage(staged).ok
    receipt = _receipt_with_staged_records(receipt, staged_records)
    return receipt.model_dump(), row, routes_by_call


class _DeferredRouteWorker(TQWorkerMixin):
    def __init__(self, client):
        self._dp_client = client
        self._route_fallback_counts = Counter()

    def _routed_experts_layout(self) -> RouteLayout:
        return RouteLayout.compressed(num_moe_layers=2, top_k=2)


def test_deferred_finalizer_publishes_plans_and_worker_replays_routes(
    tq_client, r3_deferred_partitions
):
    group_id = "grpr3deferred"
    rollout_ids = [f"{group_id}_g0", f"{group_id}_g1"]
    receipt, expected, routes_by_call = _stage_deferred_fixture(
        tq_client, rollout_id=rollout_ids[0]
    )
    finalizer = RolloutReassembler(
        tq_client,
        partition_id=_R3_DEFERRED_PARTITION,
        staging_partition=_R3_DEFERRED_STAGING,
        pad_token_id=PAD,
        max_seq_len=4096,
        router_replay_enabled=True,
        defer_routed_experts_to_policy=True,
    )

    finalized = finalizer.finalize_group(
        group_id,
        rollout_ids,
        [receipt, None],
        [1.0, 0.0],
        mask_sample=[False] * 2,
        fallback_weight_version=9,
        prompt_idx=17,
    )

    assert finalized.meta is not None
    assert "routed_experts" not in finalized.meta.fields
    assert len(finalized.staging_keys) == len(receipt["manifest"])
    plans = [decode_route_plan(tag[ROUTE_PLAN_TAG]) for tag in finalized.meta.tags]
    assert plans[0].expected_token_length == len(expected.token_ids)
    assert set(plans[0].cleanup_staging_keys) == set(finalized.staging_keys)
    assert not plans[1].spans
    # Deferred finalization deliberately retains staging through consumption.
    source = TQTokenSource(tq_client, staging_partition=_R3_DEFERRED_STAGING)
    assert len(source.fetch_for_finalization(finalized.staging_keys)) == len(
        finalized.staging_keys
    )

    worker_meta = replace(
        finalized.meta,
        extra_info={ROUTE_PASSTHROUGH_FLAG: True},
        task_name="train",
    )
    materialized = _DeferredRouteWorker(tq_client)._fetch(
        worker_meta,
        dp_aligned_seq_len=False,
    )
    expected_routes = _assembled_routes(expected.call_ids, routes_by_call)
    valid_len = len(expected.token_ids)
    routed_rows = materialized["routed_experts"].unbind()
    assert routed_rows[0][:valid_len].tolist() == expected_routes
    assert bool(routed_rows[1].eq(-1).all())


@pytest.mark.parametrize(
    ("call_index", "bad_routed_len"),
    [(0, -1), (0, 999), (1, 3)],
    ids=["negative", "oversized", "child_without_boundary_row"],
)
def test_deferred_finalizer_rejects_invalid_routed_len(
    tq_client, r3_deferred_partitions, call_index, bad_routed_len
):
    from dataclasses import replace as dataclass_replace

    rollout_id = "bad_route_len_g0"
    receipt, _, _ = _stage_deferred_fixture(tq_client, rollout_id=rollout_id)
    finalizer = RolloutReassembler(
        tq_client,
        partition_id=_R3_DEFERRED_PARTITION,
        staging_partition=_R3_DEFERRED_STAGING,
        pad_token_id=PAD,
        max_seq_len=4096,
        router_replay_enabled=True,
        defer_routed_experts_to_policy=True,
    )
    fetched = finalizer._source.fetch_for_finalization(
        [record["staging_key"] for record in receipt["manifest"]]
    )
    # Call 1 is a child with 3 new tokens, so it must stage 4 rows.
    fetched[call_index] = dataclass_replace(
        fetched[call_index], routed_len=bad_routed_len
    )

    class _InjectedSource:
        def fetch_for_finalization(
            self,
            staging_keys,
            *,
            include_route_fragments=False,
            include_sampler_topk=False,
        ):
            del staging_keys, include_route_fragments, include_sampler_topk
            return fetched

    finalizer._source = _InjectedSource()
    row = finalizer.finalize_rollout(rollout_id, receipt, reward=0.0)

    assert not row.valid
    assert (row.rejection_reason or "").startswith("routed_len_mismatch")


# ---------------------------------------------------------------------------
# Unified flow: direct and deferred share one plan and one executor
# ---------------------------------------------------------------------------


def _mode_finalizer(tq_client, *, deferred: bool) -> RolloutReassembler:
    return RolloutReassembler(
        tq_client,
        partition_id=_R3_DEFERRED_PARTITION,
        staging_partition=_R3_DEFERRED_STAGING,
        pad_token_id=PAD,
        max_seq_len=4096,
        router_replay_enabled=True,
        defer_routed_experts_to_policy=deferred,
    )


def test_direct_and_deferred_build_identical_plans_and_tensors(
    tq_client, r3_deferred_partitions
):
    """Both modes construct byte-identical plans; the shared executor driven
    from the worker's inputs reproduces the direct-mode tensor exactly."""
    from nemo_rl.experience.route_assembly import RouteLayout, execute_route_plan
    from nemo_rl.experience.route_plan import encode_route_plan

    rollout_id = "unified_g0"
    receipt, expected, _ = _stage_deferred_fixture(tq_client, rollout_id=rollout_id)

    direct_row = _mode_finalizer(tq_client, deferred=False).finalize_rollout(
        rollout_id, receipt, reward=1.0
    )
    deferred_row = _mode_finalizer(tq_client, deferred=True).finalize_rollout(
        rollout_id, receipt, reward=1.0
    )
    assert direct_row.valid, direct_row.rejection_reason
    assert deferred_row.valid, deferred_row.rejection_reason

    # Same canonical token row in both modes.
    assert direct_row.token_ids == deferred_row.token_ids == expected.token_ids
    assert direct_row.token_mask == deferred_row.token_mask
    assert direct_row.logprobs == deferred_row.logprobs

    # Byte-identical RouteAssemblyPlans.
    assert direct_row.route_plan is not None and deferred_row.route_plan is not None
    assert encode_route_plan(direct_row.route_plan) == encode_route_plan(
        deferred_row.route_plan
    )
    # The plan carries exactly the receipt-bound extras commitments.
    committed = {
        entry["staging_key"]: entry["extras_digest"] for entry in receipt["manifest"]
    }
    for span in deferred_row.route_plan.spans:
        assert span.extras_digest == committed[span.staging_key]

    # Executor equivalence: driving the shared executor with worker-side
    # fragments and the deferred plan reproduces the direct-mode tensor.
    source = TQTokenSource(tq_client, staging_partition=_R3_DEFERRED_STAGING)
    fetched = source.fetch_for_finalization(
        list(deferred_row.route_plan.cleanup_staging_keys),
        include_route_fragments=True,
    )
    fragments = {
        item.staging_key: item.fragment for item in fetched if item.fragment is not None
    }
    tensor, reason = execute_route_plan(
        deferred_row.route_plan,
        fragments,
        layout=RouteLayout.compressed(num_moe_layers=2, top_k=2),
        canonical_len=len(expected.token_ids),
    )
    assert reason is None
    assert direct_row.routed_experts is not None
    assert torch.equal(tensor, direct_row.routed_experts)


def test_direct_extras_corruption_rejects_before_publication(
    tq_client, r3_deferred_partitions
):
    from dataclasses import replace as dataclass_replace

    rollout_id = "corrupt_direct_g0"
    receipt, _, _ = _stage_deferred_fixture(tq_client, rollout_id=rollout_id)
    finalizer = _mode_finalizer(tq_client, deferred=False)
    fetched = finalizer._source.fetch_for_finalization(
        [record["staging_key"] for record in receipt["manifest"]],
        include_route_fragments=True,
    )
    tampered = fetched[0].fragment.routes.clone()
    tampered[0, 0, 0] = 9999
    fetched[0] = dataclass_replace(
        fetched[0],
        fragment=dataclass_replace(fetched[0].fragment, routes=tampered),
    )

    class _InjectedSource:
        def fetch_for_finalization(
            self,
            staging_keys,
            *,
            include_route_fragments=False,
            include_sampler_topk=False,
        ):
            del staging_keys, include_route_fragments, include_sampler_topk
            return fetched

    finalizer._source = _InjectedSource()
    row = finalizer.finalize_rollout(rollout_id, receipt, reward=0.0)

    assert not row.valid
    assert row.rejection_reason == "route_assembly:fragment_integrity"


def test_deferred_chain_hash_corruption_rejects_the_row(
    tq_client, r3_deferred_partitions
):
    """The deferred path now recomputes parent-chain and cumulative hashes
    (previously skipped by RL's local metadata-only linearizer)."""
    from nemo_gym.token_id_capture.staging.digest import compute_chain_hash

    from tests.unit.data_plane.token_capture_test_fixtures import (
        _manifest,
        _record,
    )

    rollout_id = "corrupt_chain_g0"
    root = _record(
        rollout_id=rollout_id,
        model_call_id="c1",
        parent_call_id=None,
        prev_len=0,
        token_ids=[10, 11, 12, 13],
        token_mask=[0.0, 0.0, 1.0, 1.0],
        logprobs=[0.0, 0.0, -0.1, -0.2],
        weight_version=4,
    )
    # The child's chain hash extends a fabricated parent chain, with all
    # digests self-consistent — only chain replay can catch it.
    child = _record(
        rollout_id=rollout_id,
        model_call_id="c2",
        parent_call_id="c1",
        prev_len=root.cum_len,
        token_ids=[20, 21, 22],
        token_mask=[0.0, 1.0, 1.0],
        logprobs=[0.0, -0.3, -0.4],
        weight_version=4,
        parent_chain_hash=compute_chain_hash(None, [99, 98]),
        cumulative_prefix=root.token_ids_delta,
    )
    from nemo_gym.token_id_capture.staging.records import RolloutReceipt

    receipt = RolloutReceipt(
        capture_key=rollout_id,
        terminal_model_call_id="c2",
        manifest=[_manifest(root), _manifest(child)],
        terminal_selection="declared",
    )
    sink = TQTokenSink(tq_client, staging_partition=_R3_DEFERRED_STAGING)
    for record in (root, child):
        assert sink.stage(record).ok

    row = _mode_finalizer(tq_client, deferred=True).finalize_rollout(
        rollout_id, receipt.model_dump(), reward=0.0
    )
    assert not row.valid
    assert (row.rejection_reason or "").startswith("rebuild_failed:chain_hash_mismatch")


# ── media rows ──────────────────────────────────────────────────────────────

MEDIA_CANONICAL_PARTITION = "rollout_data_media_fin_test"
MEDIA_STAGING_PARTITION = "rollout_staging_media_fin_test"
MEDIA_PIXEL_DTYPE = torch.bfloat16
MEDIA_PATCH = 2
MEDIA_COLUMNS = MediaColumnSpec(pixel_dtype=MEDIA_PIXEL_DTYPE, patch_size=MEDIA_PATCH)


@pytest.fixture()
def media_partitions(tq_client):
    tq_client.register_partition(
        partition_id=MEDIA_STAGING_PARTITION,
        fields=list(STAGING_FIELDS) + list(MEDIA_STAGING_FIELDS),
        num_samples=64,
        consumer_tasks=["finalize"],
    )
    tq_client.register_partition(
        partition_id=MEDIA_CANONICAL_PARTITION,
        fields=[
            "input_ids",
            "input_lengths",
            "generation_logprobs",
            "token_mask",
            "sample_mask",
            "prompt_ids_for_adv",
            "total_reward",
            "mask_sample",
            "truncated",
            # Mirrors _register_single_controller_partitions(include_multimodal_fields).
            *sorted(WIRE_MULTIMODAL_FIELDS),
        ],
        num_samples=64,
        consumer_tasks=["train"],
    )
    yield
    tq_client.clear_samples(sample_ids=None, partition_id=MEDIA_STAGING_PARTITION)
    tq_client.clear_samples(sample_ids=None, partition_id=MEDIA_CANONICAL_PARTITION)


def _still_images(
    *sizes: tuple[int, int], seed: int, dtype: torch.dtype = MEDIA_PIXEL_DTYPE
) -> dict[str, torch.Tensor]:
    """MInf packed patches for ``sizes`` (h, w) still images: ``[1, patches, 3*P*P]``."""
    sizes_t = torch.tensor(sizes, dtype=torch.int32)
    patches = int((sizes_t[:, 0] * sizes_t[:, 1]).sum()) // MEDIA_PATCH**2
    generator = torch.Generator().manual_seed(seed)
    imgs = torch.randn(1, patches, 3 * MEDIA_PATCH**2, generator=generator)
    return {"imgs": imgs.to(dtype), "imgs_sizes": sizes_t}


def _stage_media_rollout(
    tq_client,
    rollout_id: str,
    *,
    media: bool = True,
    second_turn: bool = False,
    pixel_dtype: torch.dtype = MEDIA_PIXEL_DTYPE,
):
    """Stage a rollout on the media partition; each call carries only its new image.

    Returns ``(receipt_dict, expected_row, [per-call bundle or None])``. With
    ``second_turn`` the chain is the two-call golden fixture, and the second
    call carries a second image, so the finalizer must concatenate the two
    calls' pixels in chain order. ``pixel_dtype`` is the partition's pinned
    pixel dtype (the vision encoder's weight dtype on both workers; fp32 covers
    a config that keeps the vision tower in full precision).
    """
    records, receipt, row = build_fixture_artifacts(
        "worked_example" if second_turn else "single_call", rollout_id=rollout_id
    )
    sink = TQTokenSink(
        tq_client,
        staging_partition=MEDIA_STAGING_PARTITION,
        capture_media=True,
        media_pixel_dtype=pixel_dtype,
    )
    bundles = [
        _still_images((4, 4), seed=index, dtype=pixel_dtype) if media else None
        for index in range(len(records))
    ]
    for record, bundle in zip(records, bundles, strict=True):
        assert sink.stage(record, attachments=bundle).ok
    return receipt.model_dump(), row, bundles


def _media_finalizer(tq_client, **overrides) -> RolloutReassembler:
    kwargs = dict(
        partition_id=MEDIA_CANONICAL_PARTITION,
        staging_partition=MEDIA_STAGING_PARTITION,
        pad_token_id=PAD,
        max_seq_len=4096,
        capture_media=True,
    )
    kwargs.update(overrides)
    if kwargs["capture_media"]:
        kwargs.setdefault("media_columns", MEDIA_COLUMNS)
    return RolloutReassembler(tq_client, **kwargs)


def test_media_finalizer_requires_the_media_column_spec(tq_client, media_partitions):
    """The spec is what empty media rows are minted from, so a media run
    cannot be built without it (the sink refuses a missing dtype the same way)."""
    with pytest.raises(ValueError, match="media_columns"):
        _media_finalizer(tq_client, media_columns=None)


def _assert_staging_cleared(tq_client, staging_keys: list[str]) -> None:
    source = TQTokenSource(
        tq_client, staging_partition=MEDIA_STAGING_PARTITION, capture_media=True
    )
    for key in staging_keys:
        with pytest.raises(KeyError):
            source.fetch_for_finalization([key])


@pytest.mark.parametrize(
    ("case", "pixel_dtype"),
    [
        ("attached", torch.bfloat16),
        ("attached", torch.float32),
        ("two-call-chain", torch.bfloat16),
        ("no-media-tensors", torch.bfloat16),
    ],
    ids=["attached-bf16", "attached-f32", "two-call-chain", "no-media-tensors"],
)
def test_finalize_rollout_media(tq_client, media_partitions, case, pixel_dtype):
    """Media on the call rows: each call's row says whether it carries media,
    the per-call deltas are concatenated along the chain, and the packed-patch
    layout (and dtype) is handed to the trainer unchanged (one frame per still
    image)."""
    receipt, expected, bundles = _stage_media_rollout(
        tq_client,
        "mm",
        media=case != "no-media-tensors",
        second_turn=case == "two-call-chain",
        pixel_dtype=pixel_dtype,
    )

    row = _media_finalizer(tq_client).finalize_rollout("mm", receipt, reward=1.0)

    assert row.valid, row.rejection_reason
    assert row.token_ids == expected.token_ids
    # Media rides the call rows: no extra staging key to clean up.
    assert row.staging_keys == [r["staging_key"] for r in receipt["manifest"]]
    if case == "no-media-tensors":
        assert row.media is None  # text rollout on a media partition
        return
    assert set(row.media) == {"pixel_values", "imgs_sizes", "num_frames"}
    expected_pixels = torch.cat([bundle["imgs"] for bundle in bundles], dim=1)
    pixels = row.media["pixel_values"].as_tensor()
    # [1, total_patches, F] squeezed to [total_patches, F]; 4 patches per image.
    assert pixels.shape == (4 * len(bundles), 3 * MEDIA_PATCH**2)
    assert pixels.dtype == pixel_dtype
    assert torch.equal(pixels, expected_pixels.squeeze(0))
    assert row.media["imgs_sizes"].as_tensor().tolist() == [[4, 4]] * len(bundles)
    assert row.media["num_frames"].as_tensor().tolist() == [1] * len(bundles)


def test_megatron_capture_two_turn_media_finalizes_to_the_engine_pixels(
    tq_client, media_partitions
):
    """Stager -> preparer -> stager -> finalizer with real media: each call
    stages only the images new to it, and the finalized row carries the
    engine's pixels once each, in prompt order. Images differ in size so a
    fixed per-image cut in the slicer would also fail."""
    # Deferred import: megatron-core is a heavy, optional dependency.
    from megatron.core.inference.inference_request import (
        PREFIX_EOS_TOKEN_ID_FIELD,
        PREFIX_MEDIA_COUNT_FIELD,
        PREFIX_TEMPLATE_TOKEN_IDS_FIELD,
    )

    from nemo_rl.models.generation.megatron.token_capture import (
        TQMegatronPromptPreparer,
        TQMegatronTokenStager,
    )

    rollout_id = "minf-mm-e2e"
    image1_patches, image2_patches = 4, 2  # 4x4 and 2x4 images, patch 2
    engine_imgs = torch.arange(
        (image1_patches + image2_patches) * 12, dtype=torch.float32
    ).reshape(1, image1_patches + image2_patches, 12)
    engine_sizes = torch.tensor([[4, 4], [2, 4]], dtype=torch.int32)
    sink = TQTokenSink(
        tq_client,
        staging_partition=MEDIA_STAGING_PARTITION,
        capture_media=True,
        media_pixel_dtype=torch.float32,
    )
    stager = TQMegatronTokenStager(sink)
    preparer = TQMegatronPromptPreparer(
        TQTokenSource(
            tq_client, staging_partition=MEDIA_STAGING_PARTITION, capture_media=True
        )
    )

    def stage(call_id, prompt, generated, media_tensors, offload_params):
        result = stager.stage(
            f"minf-{call_id}",
            SimpleNamespace(
                prompt_token_ids=prompt,
                generated_token_ids=generated,
                generated_log_probs=[-0.5] * len(generated),
                media_tensors=media_tensors,
            ),
            finished_metadata=SimpleNamespace(policy_epoch=[(0, 3)]),
            offload_params=offload_params,
        )
        coords = result.response_metadata["ng_commit_coords"]
        assert coords["disposition"] == "staged", coords
        return coords

    root = nemo_gym.CaptureAdmission(
        capture_key=rollout_id, model_call_id="c1", mode="text"
    )
    c1 = stage(
        "c1",
        [80, 99, 99, 99, 81],
        [12, 2],
        {"imgs": engine_imgs[:, :image1_patches], "imgs_sizes": engine_sizes[:1]},
        {"ng_capture": root.model_dump(mode="json")},
    )
    child = nemo_gym.CaptureAdmission(
        capture_key=rollout_id,
        model_call_id="c2",
        parent_call_id="c1",
        prev_len=c1["cum_len"],
        mode="token_in",
        staging_chain=[c1["staging_key"]],
        parent_chain_hash=c1["chain_hash"],
    )
    prepared = preparer.prepare_prompt(
        [80, 99, 81, 13, 2, 20, 99, 21],
        offload_params={
            "ng_capture": child.model_dump(mode="json"),
            PREFIX_TEMPLATE_TOKEN_IDS_FIELD: [80, 99, 81, 13, 2],
            PREFIX_EOS_TOKEN_ID_FIELD: [2],
            PREFIX_MEDIA_COUNT_FIELD: 1,
        },
    )
    c2 = stage(
        "c2",
        [80, 99, 99, 99, 81, 12, 2, 20, 99, 99, 21],
        [30, 2],
        {"imgs": engine_imgs, "imgs_sizes": engine_sizes},
        prepared.offload_params,
    )

    manifest = [
        CallRecord(
            **{name: c[name] for name in CallRecord.model_fields if name in c},
            mode="text" if c["parent_call_id"] is None else "token_in",
            response_id=f"chatcmpl-{c['model_call_id']}",
        )
        for c in (c1, c2)
    ]
    receipt = RolloutReceipt(
        capture_key=rollout_id,
        terminal_model_call_id="c2",
        manifest=manifest,
        terminal_selection="declared",
    )
    row = _media_finalizer(tq_client).finalize_rollout(
        rollout_id, receipt.model_dump(), reward=1.0
    )

    assert row.valid, row.rejection_reason
    assert row.token_ids == [80, 99, 99, 99, 81, 12, 2, 20, 99, 99, 21, 30, 2]
    pixels = row.media["pixel_values"].as_tensor()
    assert pixels.dtype == torch.float32
    assert torch.equal(pixels, engine_imgs.squeeze(0))
    assert row.media["imgs_sizes"].as_tensor().tolist() == [[4, 4], [2, 4]]
    assert row.media["num_frames"].as_tensor().tolist() == [1, 1]


def test_finalize_group_publishes_media_with_empty_rows_for_text_siblings(
    tq_client, media_partitions
):
    group_id = "mmgrp"
    rollout_ids = [f"{group_id}_g0", f"{group_id}_g1"]
    receipt, _, [bundle] = _stage_media_rollout(tq_client, rollout_ids[0])

    finalized = _media_finalizer(tq_client).finalize_group(
        group_id,
        rollout_ids,
        [receipt, None],  # sibling lost its receipt -> placeholder without media
        [1.0, 0.0],
        mask_sample=[False, False],
        fallback_weight_version=4,
        prompt_idx=3,
    )

    assert not finalized.dropped
    assert finalized.meta is not None
    assert finalized.metrics["finalize/media_row_rate"] == 1.0
    assert {"pixel_values", "imgs_sizes", "num_frames"} <= set(finalized.meta.fields)
    tags = finalized.meta.tags
    assert tags[0][row_shapes_key("pixel_values")]["shapes"] == [[4, 12]]
    # Text siblings still carry the companion tag, with no segments to rebuild.
    assert tags[1][row_shapes_key("pixel_values")]["shapes"] == []

    rows = tq_client.get_samples(
        sample_ids=rollout_ids,
        partition_id=MEDIA_CANONICAL_PARTITION,
        select_fields=["input_ids", "pixel_values", "imgs_sizes", "num_frames"],
    )
    fields = {
        name: rows.get(name) for name in ("pixel_values", "imgs_sizes", "num_frames")
    }
    reassemble_packed_multimodal(fields, tags)
    pixels = fields["pixel_values"]
    assert isinstance(pixels, PackedTensor)
    assert pixels.logical_segment_counts_by_row() == [1, 0]
    assert torch.equal(pixels.as_tensor(), bundle["imgs"].squeeze(0))
    assert fields["imgs_sizes"].as_tensor().tolist() == [[4, 4]]
    assert fields["num_frames"].as_tensor().tolist() == [1]

    # The call row (tokens and media columns alike) was cleared after publishing.
    _assert_staging_cleared(tq_client, [receipt["manifest"][0]["staging_key"]])


@pytest.mark.parametrize(
    ("case", "capture_media"),
    [
        ("all-placeholders", True),
        ("valid-text-row", True),
        ("all-placeholders", False),
    ],
    ids=["media-all-placeholders", "media-valid-text-row", "text-all-placeholders"],
)
def test_finalize_group_without_any_media_row_publishes_empty_media_rows(
    tq_client, media_partitions, case, capture_media
):
    """A media capture run publishes a group whose valid rows carry no media
    with empty media rows in the partition's pinned geometry.

    Without them the group would land in the canonical partition without the
    media columns; TransferQueue answers a batch fetch with only the fields
    every requested key produced, so a train shard mixing its keys with media
    keys would lose ``pixel_values`` for the media rows too and run
    image-blind. The empty rows are zero-row segments, not segment-less rows:
    the latter ship nothing, so the column would still be absent. Text-only
    runs (``capture_media=False``) publish no media columns at all.
    """
    group_id = f"mm-empty-{case}-{capture_media}"
    rollout_ids = [f"{group_id}_g0", f"{group_id}_g1"]
    if case == "valid-text-row":
        # A staged rollout whose engine payload carried no media: valid, but text.
        receipt, _, _ = _stage_media_rollout(tq_client, rollout_ids[0], media=False)
        receipts = [receipt, None]
    else:
        receipts = [None, None]  # every rollout poisoned -> placeholders only

    finalized = _media_finalizer(tq_client, capture_media=capture_media).finalize_group(
        group_id,
        rollout_ids,
        receipts,
        [1.0, 0.0],
        mask_sample=[False, False],
        fallback_weight_version=4,
        prompt_idx=3,
    )

    assert not finalized.dropped
    assert finalized.meta is not None
    assert finalized.meta.sample_ids == rollout_ids
    assert "finalize/group_dropped" not in finalized.metrics
    if not capture_media:
        assert set(finalized.meta.fields).isdisjoint(WIRE_MULTIMODAL_FIELDS)
        return

    assert finalized.metrics["finalize/media_row_rate"] == 0.0
    assert {"pixel_values", "imgs_sizes", "num_frames"} <= set(finalized.meta.fields)
    feature_dim = 3 * MEDIA_PATCH**2
    tags = finalized.meta.tags
    for tag in tags:
        assert tag[row_shapes_key("pixel_values")]["shapes"] == [[0, feature_dim]]
    if case == "valid-text-row":
        # Published like any other group: the staged call rows are released.
        _assert_staging_cleared(
            tq_client, [r["staging_key"] for r in receipts[0]["manifest"]]
        )

    rows = tq_client.get_samples(
        sample_ids=rollout_ids,
        partition_id=MEDIA_CANONICAL_PARTITION,
        select_fields=["input_ids", "pixel_values", "imgs_sizes", "num_frames"],
    )
    fields = {
        name: rows.get(name) for name in ("pixel_values", "imgs_sizes", "num_frames")
    }
    reassemble_packed_multimodal(fields, tags)
    pixels = fields["pixel_values"]
    assert isinstance(pixels, PackedTensor)
    assert pixels.logical_segment_counts_by_row() == [1, 1]
    # Rebuilds as a zero-row tensor in the pinned dtype and patch width, which
    # the Omni model treats as "no images" (``images.numel() > 0`` gate).
    dense = pixels.as_tensor()
    assert dense.shape == (0, feature_dim)
    assert dense.dtype == MEDIA_PIXEL_DTYPE
    assert fields["imgs_sizes"].as_tensor().shape == (0, 2)
    assert fields["num_frames"].as_tensor().shape == (0,)


def test_all_text_group_shares_a_train_fetch_with_a_media_group(
    tq_client, media_partitions
):
    """The point of the empty rows: keys of an all-text group and a media
    group fetched together return every media column (no TQ narrowing), and
    the rebuilt ``pixel_values`` carries exactly the media group's pixels."""
    text_ids = ["mm-mixed-text_g0", "mm-mixed-text_g1"]
    media_ids = ["mm-mixed-media_g0", "mm-mixed-media_g1"]
    text_receipt, _, _ = _stage_media_rollout(tq_client, text_ids[0], media=False)
    media_receipt, _, bundles = _stage_media_rollout(tq_client, media_ids[0])
    finalizer = _media_finalizer(tq_client)
    finalize = dict(mask_sample=[False, False], fallback_weight_version=4, prompt_idx=3)
    text_group = finalizer.finalize_group(
        "mm-mixed-text", text_ids, [text_receipt, None], [1.0, 0.0], **finalize
    )
    media_group = finalizer.finalize_group(
        "mm-mixed-media", media_ids, [media_receipt, None], [1.0, 0.0], **finalize
    )
    assert not text_group.dropped and not media_group.dropped

    sample_ids = text_ids + media_ids
    rows = tq_client.get_samples(
        sample_ids=sample_ids,
        partition_id=MEDIA_CANONICAL_PARTITION,
        select_fields=["input_ids", "pixel_values", "imgs_sizes", "num_frames"],
    )
    fields = {
        name: rows.get(name) for name in ("pixel_values", "imgs_sizes", "num_frames")
    }
    tags = list(text_group.meta.tags) + list(media_group.meta.tags)
    reassemble_packed_multimodal(fields, tags)
    pixels = fields["pixel_values"]
    # Empty rows hold one zero-row segment; the media row one image; the media
    # group's placeholder sibling none (padded by _media_fields_for_group).
    assert pixels.logical_segment_counts_by_row() == [1, 1, 1, 0]
    assert torch.equal(pixels.as_tensor(), bundles[0]["imgs"].squeeze(0))
    assert fields["imgs_sizes"].as_tensor().tolist() == [[4, 4]]
    assert fields["num_frames"].as_tensor().tolist() == [1]


@pytest.mark.parametrize(
    "unwanted,expected_reward",
    [(10, -2.0), (20, -2.0), (12, 0.0), (13, 0.0), (21, 0.0), (22, 0.0), (99, -2.0)],
)
def test_penalties_use_only_verified_selected_generations(
    tq_client, partitions, unwanted, expected_reward
):
    from nemo_rl.algorithms.grpo import RewardPenaltyConfig
    from tests.unit.data_plane.token_capture_test_fixtures import _manifest, _record

    records, receipt, expected = build_fixture_artifacts(
        "worked_example", rollout_id="r"
    )
    # A committed but abandoned root is verified and cleaned; it is not scored.
    dead = _record(
        rollout_id="r",
        model_call_id="dead",
        parent_call_id=None,
        prev_len=0,
        token_ids=[30, 99],
        token_mask=[0.0, 1.0],
        logprobs=[0.0, -0.5],
        weight_version=4,
    )
    records.append(dead)
    receipt = receipt.model_copy(
        update={"manifest": [*receipt.manifest, _manifest(dead)]}
    )
    sink = TQTokenSink(tq_client, staging_partition=STAGING_PARTITION)
    for record in records:
        assert sink.stage(record).ok
    finalizer = _finalizer(
        tq_client,
        reward_penalty_config=RewardPenaltyConfig(
            penalize_unwanted_tokens=True, token_ids={"unwanted": [unwanted]}
        ),
    )
    for _ in range(2):
        row = finalizer.finalize_rollout("r", receipt.model_dump(), reward=-2.0)
        assert row.valid, row.rejection_reason
        assert row.reward == expected_reward
        assert row.token_ids == expected.token_ids
        assert row.logprobs == expected.logprobs
        assert row.token_mask == expected.token_mask
        assert row.penalty_counts["unwanted_token"] == int(expected_reward == 0.0)


class _TagTokenizer:
    """Decodes every generation to ``text``; records what it was asked to decode."""

    def __init__(self, text: str) -> None:
        self.text = text
        self.decoded: list[list[int]] = []

    def decode(self, token_ids, skip_special_tokens: bool) -> str:
        assert skip_special_tokens is False
        self.decoded.append(list(token_ids))
        return self.text


def test_reassembler_import_skips_generation_workers() -> None:
    subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys\n"
            "import nemo_rl.experience.rollout_reassembler\n"
            "assert 'nemo_rl.models.generation.vllm' not in sys.modules",
        ],
        check=True,
    )


@pytest.mark.parametrize(
    ("vocab", "enabled", "warning"),
    [
        ({}, True, "single-token thinking tags"),
        ({"<t>": 12, "</t>": 13}, True, "<|im_end|>"),
        ({"<t>": 14, "</t>": 13, "<|im_end|>": 11}, True, "think_open=14"),
        ({"<t>": 12, "</t>": 13, "<|im_end|>": 11}, True, None),
        ({}, False, None),
    ],
)
def test_thinking_close_warning(
    vocab: dict[str, int],
    enabled: bool,
    warning: str | None,
    caplog: pytest.LogCaptureFixture,
) -> None:
    from nemo_rl.algorithms.grpo import RewardPenaltyConfig, RewardPenaltyTokenIdsConfig

    _finalizer(
        None,
        tokenizer=SimpleNamespace(get_added_vocab=lambda: vocab),
        thinking_tags=("<t>", "</t>"),
        reward_penalty_config=RewardPenaltyConfig(
            penalize_malformed_think_tag=enabled,
            token_ids=RewardPenaltyTokenIdsConfig(think_open=12, think_close=13),
        ),
    )
    messages = [m for m in caplog.messages if "Thinking-cutoff close credit" in m]
    if warning is None:
        assert not messages
    else:
        assert len(messages) == 1
        assert warning in messages[0]


@pytest.mark.parametrize(
    ("finish_reason", "reward_call_id", "expected", "forest_training"),
    [
        ("length", None, 0.75, False),
        ("max_tokens", None, 0.75, False),
        ("max_output_tokens", None, 0.75, False),
        ("stop", None, 0.0, False),
        ("content_filter", None, 0.0, False),
        (None, None, 0.0, False),
        ("length", "c1", 0.0, False),
        ("length", None, 0.75, True),
    ],
)
def test_thinking_close_belongs_to_the_selected_cutoff(
    finish_reason: str | None,
    reward_call_id: str | None,
    expected: float,
    forest_training: bool,
) -> None:
    from nemo_rl.algorithms.grpo import RewardPenaltyConfig, RewardPenaltyTokenIdsConfig
    from tests.unit.data_plane.token_capture_test_fixtures import _manifest, _record
    from tests.unit.experience.test_logical_owner_finalization import MemoryDataPlane

    class Tokenizer(_TagTokenizer):
        def get_added_vocab(self) -> dict[str, int]:
            return {"<|im_start|>": 10, "<think>": 12, "</think>": 13, "<|im_end|>": 11}

    root = _record(
        rollout_id="r",
        model_call_id="c1",
        parent_call_id=None,
        prev_len=0,
        token_ids=[10, 12, 30],
        token_mask=[0, 0, 1],
        logprobs=[0, 0, -0.5],
        weight_version=1,
    )
    retry = _record(
        rollout_id="r",
        model_call_id="c2",
        parent_call_id="c1",
        prev_len=root.cum_len,
        parent_chain_hash=root.chain_hash,
        cumulative_prefix=root.token_ids_delta,
        token_ids=[13, 11, 10, 12, 31, 13, 32],
        token_mask=[0, 0, 0, 0, 1, 1, 1],
        logprobs=[0, 0, 0, 0, -0.5, -0.5, -0.5],
        weight_version=1,
    )
    client = MemoryDataPlane()
    sink = TQTokenSink(client, staging_partition=STAGING_PARTITION)
    for record in (root, retry):
        assert sink.stage(record).ok
    receipt = RolloutReceipt(
        capture_key="r",
        terminal_model_call_id="c2",
        terminal_selection="declared",
        manifest=[
            _manifest(retry),
            _manifest(root).model_copy(update={"finish_reason": finish_reason}),
        ],
    )
    finalizer = _finalizer(
        client,
        forest_penalty_scope="all_segments" if forest_training else None,
        tokenizer=Tokenizer("text"),
        thinking_tags=("<think>", "</think>"),
        reward_penalty_config=RewardPenaltyConfig(
            penalize_malformed_think_tag=True,
            token_ids=RewardPenaltyTokenIdsConfig(think_open=12, think_close=13),
        ),
    )
    row = finalizer.finalize_rollout(
        "r",
        receipt.model_dump(),
        reward=0.75,
        reward_call_id=reward_call_id,
        forest_training=forest_training,
    )
    assert row.valid, row.rejection_reason
    assert row.token_ids == root.token_ids_delta + retry.token_ids_delta
    assert row.token_mask == root.token_mask_delta + retry.token_mask_delta
    assert row.reward == expected
    assert row.penalty_counts["malformed_think_tag"] == int(expected == 0)


@pytest.mark.parametrize(
    "decoded_text,expected_reward", [("plain answer", -2.0), ("<think>", 0.0)]
)
def test_malformed_think_tag_penalty_decodes_each_generation(
    tq_client, partitions, decoded_text, expected_reward
):
    from nemo_rl.algorithms.grpo import RewardPenaltyConfig

    receipt, expected = _stage_fixture(tq_client, "worked_example", rollout_id="r")
    tokenizer = _TagTokenizer(decoded_text)
    finalizer = _finalizer(
        tq_client,
        reward_penalty_config=RewardPenaltyConfig(penalize_malformed_think_tag=True),
        tokenizer=tokenizer,
        thinking_tags=("<think>", "</think>"),
    )
    row = finalizer.finalize_rollout("r", receipt, reward=-2.0)
    assert row.valid, row.rejection_reason
    assert row.reward == expected_reward
    assert row.penalty_counts["malformed_think_tag"] == int(expected_reward == 0.0)
    # Only generated spans are decoded, never the carried prompt tokens.
    generated = {
        token for token, mask in zip(expected.token_ids, expected.token_mask) if mask
    }
    assert tokenizer.decoded
    assert all(set(ids) <= generated for ids in tokenizer.decoded)


def test_penalized_rewards_reach_grpo_advantages_without_token_changes(
    tq_client, partitions
):
    from nemo_rl.algorithms.advantage_estimator import GRPOAdvantageEstimator
    from nemo_rl.algorithms.grpo import RewardPenaltyConfig
    from nemo_rl.experience.reward_penalties import (
        aggregate_capture_reward_metrics,
        compute_reward_checks,
        scored_text_checks,
    )
    from nemo_rl.experience.rollouts import EffortLevelsConfig

    effort = EffortLevelsConfig(
        low_weight=1, low_penalty=1, low_ub=4, low_string="budget"
    )
    config = RewardPenaltyConfig(
        penalize_duplicated_reasoning=True, penalize_empty_final_answer=True
    )
    ids = ["penalty_g0", "penalty_g1", "penalty_g2"]
    receipts, expected = [], []
    for rid in ids[:2]:
        receipt, row = _stage_fixture(tq_client, "worked_example", rollout_id=rid)
        receipts.append(receipt)
        expected.append(row)
    prompt = {
        "responses_create_params": {"input": [{"role": "user", "content": "budget"}]}
    }
    checks = [
        compute_reward_checks(
            prompt, effort, scored_text_checks({"response": {"output": output}})
        )
        for output in ([], [{"content": "ok"}], [])
    ]
    finalizer = _finalizer(
        tq_client, reward_penalty_config=config, effort_config=effort
    )
    finalized = finalizer.finalize_group(
        "penalty",
        ids,
        [*receipts, None],
        [-2.0, 2.0, 9.0],
        mask_sample=[False] * 3,
        fallback_weight_version=4,
        prompt_idx=7,
        reward_checks=checks,
    )
    assert finalized.valid_row_count == 2
    rows = _fetch_rows(tq_client, ids)
    rewards = torch.as_tensor(rows["total_reward"]).flatten()
    assert rewards[:2].tolist() == [0.0, 3.0]
    for i in range(2):
        assert torch.as_tensor(rows["input_ids"][i]).tolist() == expected[i].token_ids
        assert (
            torch.as_tensor(rows["generation_logprobs"][i]).tolist()
            == expected[i].logprobs
        )
        assert torch.as_tensor(rows["token_mask"][i]).tolist() == expected[i].token_mask
    estimator = object.__new__(GRPOAdvantageEstimator)
    estimator.use_leave_one_out_baseline = False
    estimator.normalize_rewards = False
    estimator.full_group_std = False
    advantages = estimator.compute_advantage(
        torch.stack(
            [torch.as_tensor(prompt).flatten() for prompt in rows["prompt_ids_for_adv"]]
        ),
        rewards,
        torch.ones(3, 7),
        valid_mask=torch.tensor([1, 1, 0]),
    )
    assert advantages[:2, 0].tolist() == [-1.5, 1.5]
    metrics = aggregate_capture_reward_metrics(
        {k: [v] for k, v in finalized.metrics.items()}, finalized.reward_observations
    )
    assert metrics["empty_final_answer_rate"] == 0.5
    assert metrics["total_reward/mean"] == 1.5
    assert metrics["total_reward/median"] == 1.5
    assert metrics["total_reward/histogram"] == [0.0, 3.0]
    assert [row.sample_id for row in finalized.reward_observations] == ids[:2]
    assert metrics["mean_reward_low"] == 0.0  # -3 and +3, before zeroing.
    assert metrics["mean_length_low"] == 2
    assert metrics["median_length_low"] == 2


@pytest.mark.parametrize("shaping", [False, True])
def test_missing_reward_checks_reject_before_publication(
    tq_client, partitions, shaping
):
    from nemo_rl.algorithms.grpo import RewardPenaltyConfig
    from nemo_rl.experience.rollouts import EffortLevelsConfig

    receipt, _ = _stage_fixture(tq_client, "single_call", rollout_id="r")
    row = _finalizer(
        tq_client,
        reward_penalty_config=None
        if shaping
        else RewardPenaltyConfig(penalize_empty_final_answer=True),
        effort_config=EffortLevelsConfig(low_weight=1, low_string="budget")
        if shaping
        else None,
    ).finalize_rollout("r", receipt, reward=1.0)
    assert not row.valid
    assert row.rejection_reason == "reward_processing:missing_reward_checks"


@pytest.mark.parametrize("flags", range(8))
@pytest.mark.parametrize("incoming_reward", [-2.0, 0.0, 2.0])
@pytest.mark.parametrize("effort_mode", ["disabled", "low", "high"])
def test_staged_penalties_match_non_capture_all_flags(
    tq_client, partitions, flags, incoming_reward, effort_mode
):
    from nemo_rl.algorithms.grpo import RewardPenaltyConfig
    from nemo_rl.experience.reward_penalties import (
        compute_reward_checks,
        scored_text_checks,
    )
    from nemo_rl.experience.rollouts import (
        EffortLevelsConfig,
        _apply_effort_shaping,
        apply_reward_penalties,
        resolve_reward_penalty_config,
    )

    effort = (
        None
        if effort_mode == "disabled"
        else EffortLevelsConfig(
            low_weight=1, low_penalty=1, low_ub=1, low_string="budget"
        )
    )
    prompt = {
        "responses_create_params": {
            "input": [
                {
                    "role": "user",
                    "content": "budget" if effort_mode == "low" else "explain",
                }
            ]
        }
    }
    output = [
        {"type": "reasoning", "summary": [{"text": " same "}]},
        {"content": "same"},
        {"content": "  "},
    ]
    resolved = resolve_reward_penalty_config(
        {
            "penalize_duplicated_reasoning": bool(flags & 1),
            "penalize_empty_final_answer": bool(flags & 2),
            "penalize_unwanted_tokens": bool(flags & 4),
            "token_ids": {"unwanted": [22]},
        },
        None,
    )
    config = RewardPenaltyConfig.model_validate(resolved)
    receipt, expected = _stage_fixture(tq_client, "worked_example", rollout_id="parity")
    inline = {
        "full_result": {"reward": incoming_reward, "response": {"output": output}},
        "message_log": [
            {"role": "user", "token_ids": [10, 11]},
            {"role": "assistant", "token_ids": [12, 13]},
            {"role": "user", "token_ids": [20]},
            {"role": "assistant", "token_ids": [21, 22]},
        ],
    }
    _apply_effort_shaping([inline], [prompt], effort)
    counts = apply_reward_penalties([inline], resolved)
    checks = compute_reward_checks(
        prompt, effort, scored_text_checks(inline["full_result"])
    )
    actual = _finalizer(
        tq_client, reward_penalty_config=config, effort_config=effort
    ).finalize_rollout(
        "parity",
        receipt,
        reward=incoming_reward,
        reward_checks=checks,
    )
    assert actual.valid, actual.rejection_reason
    assert actual.reward == inline["full_result"]["reward"]
    assert actual.penalty_counts == {key: counts[key] for key in actual.penalty_counts}
    assert actual.token_ids == expected.token_ids
    assert actual.logprobs == expected.logprobs


@pytest.mark.parametrize("generations", [(100,), (900, 100), (100, 900), (900, 1200)])
@pytest.mark.parametrize("raw_reward", [-1.0, 0.0, 1.0])
def test_effort_uses_terminal_call_with_carries_and_abandoned_branch(
    tq_client, partitions, generations, raw_reward
):
    from nemo_gym.token_id_capture.staging.records import RolloutReceipt

    from nemo_rl.experience.reward_penalties import (
        compute_reward_checks,
        scored_text_checks,
    )
    from nemo_rl.experience.rollouts import EffortLevelsConfig, _apply_effort_shaping
    from tests.unit.data_plane.token_capture_test_fixtures import _manifest, _record

    records, full_tokens, messages, masks, logprobs = [], [], [], [], []
    for index, length in enumerate(generations):
        carry = [20] * (4 if index == 0 else 7)
        generated = [30] * (length - 1) + [31]  # Include the terminal token.
        parent = records[-1] if records else None
        record = _record(
            rollout_id="effort",
            model_call_id=f"c{index}",
            parent_call_id=parent.model_call_id if parent else None,
            prev_len=len(full_tokens),
            token_ids=carry + generated,
            token_mask=[0.0] * len(carry) + [1.0] * length,
            logprobs=[0.0] * len(carry) + [-0.1] * length,
            weight_version=4,
            parent_chain_hash=parent.chain_hash if parent else None,
            cumulative_prefix=full_tokens,
        )
        records.append(record)
        full_tokens += carry + generated
        masks += record.token_mask_delta
        logprobs += record.generation_log_probs_delta
        messages += [
            {"role": "user", "token_ids": carry},
            {"role": "assistant", "token_ids": generated},
        ]
    records.append(
        _record(
            rollout_id="effort",
            model_call_id="dead",
            parent_call_id=None,
            prev_len=0,
            token_ids=[40] + [50] * 5000,
            token_mask=[0.0] + [1.0] * 5000,
            logprobs=[0.0] + [-0.1] * 5000,
            weight_version=4,
        )
    )
    receipt = RolloutReceipt(
        capture_key="effort",
        reward=raw_reward,
        terminal_model_call_id=f"c{len(generations) - 1}",
        manifest=[_manifest(record) for record in records],
        terminal_selection="declared",
    )
    sink = TQTokenSink(tq_client, staging_partition=STAGING_PARTITION)
    for record in records:
        assert sink.stage(record).ok
    config = EffortLevelsConfig(
        low_weight=1, low_penalty=1, low_ub=1000, low_string="budget"
    )
    prompt = {
        "responses_create_params": {"input": [{"role": "user", "content": "budget"}]}
    }
    inline = {"message_log": messages, "full_result": {"reward": raw_reward}}
    shaping = _apply_effort_shaping([inline], [prompt], config)
    finalizer = _finalizer(tq_client, effort_config=config)
    checks = compute_reward_checks(
        prompt, config, scored_text_checks(inline["full_result"])
    )
    for _ in range(2):
        actual = finalizer.finalize_rollout(
            "effort", receipt.model_dump(), reward=raw_reward, reward_checks=checks
        )
        assert actual.valid, actual.rejection_reason
        assert actual.reward == inline["full_result"]["reward"]
        assert actual.reward_metrics == {
            f"finalize/effort/low/{generations[-1]}": 1.0,
            "finalize/effort/length_reward_sum": shaping.length_rewards_low[0],
            "finalize/effort/reward_sum": shaping.rewards_low[0],
        }
        assert actual.token_ids == full_tokens
        assert actual.token_mask == masks
        assert actual.logprobs == logprobs


@pytest.mark.parametrize("length_type", ["chars", "all_generated_tokens"])
def test_length_penalty_published_rewards_match_shared_hook(
    tq_client, partitions, length_type
):
    from nemo_rl.experience.reward_penalties import RewardChecks
    from nemo_rl.utils.length_penalty import (
        LengthPenaltyConfig,
        LengthPenaltyParams,
        apply_group_length_penalties,
        prepare_length_penalty_input,
    )

    group_id = "length-penalty"
    rollout_ids = [f"{group_id}_g{i}" for i in range(3)]
    receipts, rows, results = [], [], []
    for i in range(2):
        receipt, _ = _stage_fixture(
            tq_client, "worked_example", rollout_id=rollout_ids[i]
        )
        receipts.append(receipt)
        rows.append(
            _finalizer(tq_client).finalize_rollout(rollout_ids[i], receipt, reward=1.0)
        )
        results.append(
            {
                "agent_ref": {"name": "agent"},
                "full_result": {
                    "reward": 1.0,
                    "response": {
                        "output": [
                            {
                                "type": "message",
                                "content": [{"text": "x" * (i + 1) * 10}],
                            }
                        ]
                    },
                },
                "message_log": [
                    {
                        "role": "assistant",
                        "token_ids": [
                            token
                            for token, mask in zip(
                                rows[-1].token_ids, rows[-1].token_mask
                            )
                            if mask
                        ],
                    }
                ],
            }
        )
    config = LengthPenaltyConfig(
        default=LengthPenaltyParams(
            length_type=length_type, group_total_length_penalty_coeff=0.2
        )
    )
    checks = [
        RewardChecks(
            False,
            False,
            False,
            prepare_length_penalty_input(result, result, config, None),
        )
        for result in results
    ]
    expected_metrics = apply_group_length_penalties(results, config, 2)
    finalizer = _finalizer(tq_client, length_penalty_config=config)
    finalized = finalizer.finalize_group(
        group_id,
        rollout_ids,
        receipts + [None],
        [1.0, 1.0, 0.0],
        mask_sample=[False] * 3,
        fallback_weight_version=0,
        prompt_idx=7,
        reward_checks=checks + [None],
    )
    batch = _fetch_rows(tq_client, rollout_ids)
    expected = [result["full_result"]["reward"] for result in results]
    assert batch["total_reward"].flatten().tolist() == pytest.approx(expected + [0.0])
    assert [
        observation.reward for observation in finalized.reward_observations
    ] == pytest.approx(expected)
    assert {
        key: finalized.metrics[f"finalize/{key}_sum"] / len(results)
        for key in expected_metrics
    } == pytest.approx(expected_metrics)
    assert finalized.valid_row_count == 2
    assert finalized.total_row_count == 3
