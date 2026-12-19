# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Selected forests, with real capture and synthetic model outputs.

Strict xfails document deferred provider shapes, not required forest behavior.
"""

import asyncio
from collections import Counter
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock

import pytest
import torch

pytest.importorskip("nemo_gym", reason="requires the paired Gym checkout")

from responses_api_models.vllm_model.tests import test_framework_context as gym

from nemo_rl.algorithms.async_utils.replay_buffer import DataPlaneCheckpointBarrier
from nemo_rl.algorithms.forest_utils.logical_advantage import build_logical_owner_batch
from nemo_rl.algorithms.forest_utils.utils import pad_forest_step_rows
from nemo_rl.algorithms.grpo import RewardPenaltyConfig
from nemo_rl.data_plane.privilege_prefix import (
    prepend_privilege_prefix,
    values_to_policy_layout,
)
from nemo_rl.data_plane.schema import ROLLOUT_METRICS, ROUTER_EXCLUDED_ROWS
from nemo_rl.data_plane.tq_token_sink import TQTokenSink, TQTokenSource
from nemo_rl.distributed.batched_data_dict import BatchedDataDict
from nemo_rl.environments.call_selection import select_captured_calls
from nemo_rl.experience.reward_penalties import (
    RewardChecks,
    RewardLogContext,
    compute_reward_checks,
)
from nemo_rl.experience.rollout_reassembler import (
    ActionOutputFlags,
    RolloutReassembler,
    RolloutSelection,
    SegmentReceipt,
)
from nemo_rl.experience.rollout_reassembler_actor import (
    ReassemblyRequest,
    RolloutReassemblerActor,
)
from nemo_rl.experience.rollouts import EffortLevelsConfig
from nemo_rl.models.generation.capture_context import decide_capture_input
from nemo_rl.utils.length_penalty import (
    LengthPenaltyConfig,
    LengthPenaltyParams,
    apply_group_length_penalties_from_inputs,
    prepare_length_penalty_input,
)
from nemo_rl.utils.rpc_guard import assert_metadata_only
from tests.unit.algorithms.test_privileged_value import _store
from tests.unit.experience.test_forest_dispatch import _env
from tests.unit.experience.test_logical_owner_finalization import PublicationDataPlane

pytestmark = pytest.mark.nemo_gym


@dataclass
class ForestCapture:
    harness: Any
    plane: PublicationDataPlane
    finalizer: RolloutReassembler

    def capture(
        self, parents: list[int | None], *, owner: str = "attempt"
    ) -> tuple[list, list[dict]]:
        contexts, replies = [], []
        for index, parent in enumerate(parents):
            prompt = (
                [{"role": "user", "content": f"independent root {index}"}]
                if parent is None
                else contexts[parent]
                + replies[parent]["output"]
                + [{"role": "user", "content": f"observation {index}"}]
            )
            contexts.append(prompt)
            replies.append(gym.assert_clean(self.harness.post(owner, prompt)))
        records = list(self.harness.manifest(owner).records)
        # Parent edges must come from production inference, never injected hints.
        assert [r.parent_call_id for r in records] == [
            records[parent].model_call_id if parent is not None else None
            for parent in parents
        ]
        return records, replies


def _forest(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Any, **harness_kwargs: Any
) -> ForestCapture:
    plane = PublicationDataPlane()
    source = TQTokenSource(plane, staging_partition="staged")
    harness = gym.make_capture_harness(
        monkeypatch,
        tmp_path,
        sink=TQTokenSink(plane, staging_partition="staged"),
        fetch_prefix=lambda keys: source.fetch_prefix_chains(keys).expanded,
        decide_input=decide_capture_input,
        **harness_kwargs,
    )
    return ForestCapture(
        harness,
        plane,
        RolloutReassembler(
            plane,
            partition_id="canonical",
            staging_partition="staged",
            pad_token_id=0,
            max_seq_len=1024,
        ),
    )


@pytest.fixture
def forest(monkeypatch: pytest.MonkeyPatch, tmp_path: Any) -> ForestCapture:
    return _forest(monkeypatch, tmp_path)


def ordinary(replies: list[dict], *, terminal: str | None = None) -> dict:
    return {
        "response": {
            "id": terminal or replies[-1]["id"],
            "output": [item for reply in replies for item in reply["output"]],
        }
    }


def receipt(records: list, *, terminal: Any) -> dict:
    return {
        "capture_key": "attempt",
        "manifest": [r.model_dump() for r in records],
        "terminal_model_call_id": terminal.model_call_id,
        "terminal_selection": "declared",
    }


def selection(records: list) -> RolloutSelection:
    return RolloutSelection(
        tuple(r.response_id for r in records),
        tuple(ActionOutputFlags(False, False) for _ in records),
    )


def publish(forest: ForestCapture, records: list, selected: list) -> Any:
    return forest.finalizer.finalize_group(
        "group",
        ["attempt"],
        [receipt(records, terminal=selected[-1])],
        [1.0],
        mask_sample=[False],
        fallback_weight_version=7,
        prompt_idx=99,
        canonical_sample_ids=["group_g0"],
        logical_selections=[selection(selected)],
    )


def assert_loss_once(forest: ForestCapture, selected: list, all_records: list) -> None:
    counts = Counter()
    for (partition, _), fields in forest.plane.rows.items():
        if partition == "canonical":
            tokens = fields["input_ids"].tolist()[0]
            mask = fields["token_mask"].tolist()[0]
            counts.update(
                token for token, active in zip(tokens, mask, strict=True) if active
            )
    expected = Counter(1001 + all_records.index(r) for r in selected)
    assert counts == expected


def test_privileged_forest_rows_preserve_loss_ownership_and_padding(
    forest: ForestCapture,
) -> None:
    records, _ = forest.capture([None, 0, 0])
    finalized = publish(forest, records, records)
    assert finalized.meta is not None
    assert finalized.meta.size == 2
    assert_loss_once(forest, records, records)
    store = _store()
    meta = asyncio.run(store.enrich(finalized.meta, {"answer": "reference"}))
    padded, pad_meta = asyncio.run(
        pad_forest_step_rows(forest.plane, DataPlaneCheckpointBarrier(), meta, 4)
    )
    assert pad_meta is not None and pad_meta.size == 2
    restored = _store()
    restored.restore(store.state_dict(), [meta])
    prefixes = restored.prefixes_for(padded)
    assert len(prefixes) == 1
    prefix = next(iter(prefixes.values()))
    active_tokens = Counter()
    for row_index, sample_id in enumerate(padded.sample_ids):
        row_meta = padded.subset([row_index])
        original = forest.plane.rows["canonical", sample_id]
        fields = {name: value.clone() for name, value in original.items()}
        policy_ids = fields["input_ids"].clone()
        policy_mask = fields["token_mask"].clone()
        length = int(fields["input_lengths"][0])
        for name in ("input_ids", "token_mask"):
            fields[name] = torch.nn.functional.pad(fields[name], (0, prefix.numel()))
        fields["values"] = (
            torch.arange(fields["input_ids"].shape[1]).float().unsqueeze(0)
        )
        fields["returns"] = fields["values"] + 1
        old_values = fields["values"].clone()
        old_returns = fields["returns"].clone()
        data = prepend_privilege_prefix(
            BatchedDataDict(fields),
            row_meta,
            prefixes,
            shift_fields=("values", "returns"),
        )
        prefix_len = prefix.numel()
        torch.testing.assert_close(
            data["input_ids"][0, :prefix_len], prefix.to(policy_ids.dtype)
        )
        torch.testing.assert_close(
            data["input_ids"][:, prefix_len : prefix_len + length],
            policy_ids[:, :length],
        )
        torch.testing.assert_close(
            data["token_mask"][:, prefix_len : prefix_len + length],
            policy_mask[:, :length],
        )
        assert data["token_mask"][:, :prefix_len].count_nonzero() == 0
        for name, expected in (("values", old_values), ("returns", old_returns)):
            unshifted = values_to_policy_layout(
                data[name], row_meta, torch.tensor([length])
            )
            torch.testing.assert_close(unshifted[:, :length], expected[:, :length])
        if data["sample_mask"].item():
            active_tokens.update(data["input_ids"][data["token_mask"].bool()].tolist())
        else:
            assert sample_id in pad_meta.sample_ids
            assert data[ROUTER_EXCLUDED_ROWS].item()
        torch.testing.assert_close(original["input_ids"], policy_ids)
        torch.testing.assert_close(original["token_mask"], policy_mask)
    assert active_tokens == Counter(1001 + index for index in range(len(records)))
    restored.release([padded])
    assert restored.state_dict()["prefixes"] == {}


@pytest.mark.parametrize("policy", ["returned_history", "all_captured"])
@pytest.mark.parametrize("reverse_manifest", [False, True])
def test_selection_policy_reuses_forest_publication(forest, policy, reverse_manifest):
    # A -> abandoned B; A -> scored C; independent D -> E.
    records, replies = forest.capture([None, 0, 0, None, 3])
    accepted = [records[i] for i in (0, 2, 3, 4)]
    env = _env(forest.harness)
    env._selection_policy = policy
    original = env._drained_manifest

    async def drained(owner):
        manifest = await original(owner)
        if reverse_manifest:
            manifest["records"].reverse()
        return manifest

    env._drained_manifest = drained
    output = ordinary([replies[i] for i in (0, 2, 3, 4)], terminal=replies[2]["id"])
    output["reward"] = 1.0
    processed = asyncio.run(
        env._postprocess_receipt_mode({"_ng_rollout_id": "attempt"}, output)
    )
    assert processed["receipt"]["terminal_model_call_id"] == records[2].model_call_id
    selected = records if policy == "all_captured" else accepted
    assert set(processed["logical_selection"].response_ids) == {
        r.response_id for r in selected
    }
    result = forest.finalizer.finalize_group(
        "group",
        ["attempt"],
        [processed["receipt"]],
        [1.0],
        mask_sample=[False],
        fallback_weight_version=7,
        prompt_idx=99,
        canonical_sample_ids=["group_g0"],
        logical_selections=[processed["logical_selection"]],
    )
    assert result.meta is not None
    assert_loss_once(forest, selected, records)


@pytest.mark.parametrize("policy", ["returned_history", "all_captured"])
@pytest.mark.parametrize("interleaved", [False, True])
@pytest.mark.parametrize("max_rows", [None, 1, 2])
def test_forest_restart_retains_selection_terminal_and_once_only_loss(
    forest: ForestCapture,
    tmp_path: Path,
    policy: str,
    interleaved: bool,
    max_rows: int | None,
) -> None:
    from nemo_rl.experience.rollout_recovery import RolloutRecoveryLedger
    from tests.unit.experience.test_rollout_recovery import _mutate, _prompt, _reserve

    ledger = RolloutRecoveryLedger()
    group = _reserve(
        ledger,
        group_id="group",
        prompt_id="7",
        prompt_payload=_prompt(),
        expected_generations=1,
        target_step=0,
        start_weight_version=7,
    )
    owner = group.gate_rollout_id(0)
    _mutate(lambda cut: ledger.mark_group_dispatched(cut, "group"))
    # Shared ancestor, omitted retry, and an independent post-compaction context.
    parents = [None, 0, 0, None, 3]
    accepted_indices, scored_index = (0, 2, 3, 4), 2
    expected_rows = 3 if policy == "all_captured" else 2
    if interleaved:
        # Main A -> retry C / accepted E; worker B -> D / H;
        # the main agent compacts into independent F -> scored G.
        parents = [None, None, 0, 1, 0, None, 5, 1]
        accepted_indices, scored_index = (0, 1, 3, 4, 5, 6, 7), 6
        expected_rows = 5 if policy == "all_captured" else 4
    if max_rows is not None:
        expected_rows = min(expected_rows, max_rows)
    records, replies = forest.capture(parents, owner=owner)
    env = _env(forest.harness)
    env._selection_policy = policy
    env._max_rows_per_rollout = max_rows
    output = ordinary(
        [replies[i] for i in accepted_indices], terminal=replies[scored_index]["id"]
    )
    output["reward"] = 1.0
    processed = asyncio.run(
        env._postprocess_receipt_mode({"_ng_rollout_id": owner}, output)
    )
    processed["receipt"]["manifest"].reverse()
    checks = RewardChecks(False, False, False)
    context = RewardLogContext("agent", '{"answer":"done"}')
    _mutate(
        lambda cut: ledger.mark_sibling_sealed(
            cut,
            "group",
            generation_index=0,
            gate_rollout_id=owner,
            receipt=processed["receipt"],
            reward=1.0,
            mask_sample=False,
            logical_selection=processed["logical_selection"],
            reward_checks=checks,
            reward_log_context=context,
        )
    )
    path = tmp_path / "forest-recovery.pt"
    torch.save(ledger.state_dict(), path)
    restored = RolloutRecoveryLedger.from_state_dict(
        torch.load(path, weights_only=True)
    )
    _mutate(lambda cut: restored.prepare_for_restart(cut))
    attempt = restored.get_group("group").siblings[0].current_attempt
    assert attempt == ledger.get_group("group").siblings[0].current_attempt
    assert attempt.logical_selection.max_rows_per_rollout == max_rows
    assert (
        attempt.receipt["terminal_model_call_id"] == records[scored_index].model_call_id
    )
    (
        owners,
        sample_ids,
        receipts,
        rewards,
        masks,
        reward_checks,
        log_contexts,
        _failure_kinds,
    ) = restored.finalization_inputs("group")
    assert reward_checks == [checks] and log_contexts == [context]
    result = forest.finalizer.finalize_group(
        "group",
        owners,
        receipts,
        rewards,
        mask_sample=masks,
        fallback_weight_version=7,
        prompt_idx=7,
        canonical_sample_ids=sample_ids,
        logical_selections=[attempt.logical_selection],
        reward_checks=reward_checks,
        reward_log_contexts=log_contexts,
    )
    assert result.meta is not None
    assert result.meta.size == expected_rows
    assert result.total_row_count == result.valid_row_count == expected_rows
    selected = (
        records if policy == "all_captured" else [records[i] for i in accepted_indices]
    )
    if max_rows is not None:
        plans = forest.finalizer._plan_selected_calls(
            owners, receipts, [attempt.logical_selection]
        )[0]
        kept = {response for plan in plans for response in plan.selected_response_ids}
        selected = [record for record in selected if record.response_id in kept]
    assert_loss_once(forest, selected, records)
    assert not any(partition == "staged" for partition, _ in forest.plane.rows)


@pytest.mark.parametrize("policy", ["returned_history", "all_captured"])
@pytest.mark.parametrize("reverse_manifest", [False, True])
@pytest.mark.parametrize(
    "failure",
    [
        "none",
        "failed_leaf",
        "unknown_leaf",
        "filtered_leaf",
        "length_leaf",
        "max_tokens_leaf",
        "max_output_tokens_leaf",
        "failed_parent",
        "failed_terminal",
        "uncommitted",
        "capture_lost",
        "pending",
        "cancel_after_commit",
        "selected_parent_capture_failure",
        "selected_terminal_capture_failure",
        "uncommitted_without_record",
        "settled_capture_lost",
        "refused",
    ],
)
def test_subagent_failures_reach_final_training_rows(
    forest: ForestCapture,
    monkeypatch: pytest.MonkeyPatch,
    policy: str,
    reverse_manifest: bool,
    failure: str,
) -> None:
    from nemo_gym.token_id_capture import UNCOMMITTED_CALL_REASON

    # Main A -> B / retry C; worker D -> E / H;
    # main compacts into F -> scored G. H completes after G.
    records, replies = forest.capture([None, 0, 0, None, 3, None, 5, 3])
    completion_failure = {
        "failed_leaf": (2, "failed", "stop"),
        "unknown_leaf": (2, "unknown", None),
        "filtered_leaf": (2, "incomplete", "content_filter"),
        "length_leaf": (2, "incomplete", "length"),
        "max_tokens_leaf": (2, "incomplete", "max_tokens"),
        "max_output_tokens_leaf": (2, "incomplete", "max_output_tokens"),
        "failed_parent": (3, "failed", "stop"),
        "failed_terminal": (6, "failed", "stop"),
    }.get(failure)
    pending = failure in ("uncommitted", "capture_lost", "pending")
    if pending:
        asyncio.run(forest.harness.ledger.begin_call("attempt", "lost"))
        if failure != "pending":
            asyncio.run(
                forest.harness.ledger.record_failure(
                    "attempt",
                    "lost",
                    "capture_lost"
                    if failure == "capture_lost"
                    else UNCOMMITTED_CALL_REASON,
                )
            )
        # A failure does not acknowledge the worker's possible late write.
        assert forest.harness.manifest("attempt").pending_call_ids == ["lost"]
        forest.plane.rows["staged", "attempt/lost"] = forest.plane.rows[
            "staged", records[0].staging_key
        ].clone()
    if failure == "cancel_after_commit":
        record_commit = forest.harness.ledger.record

        async def commit_then_cancel(commit: Any) -> None:
            # Cancel after the durable write, before the request observes success.
            await record_commit(commit)
            raise asyncio.CancelledError

        monkeypatch.setattr(forest.harness.ledger, "record", commit_then_cancel)
        assert (
            forest.harness.post(
                "attempt", [{"role": "user", "content": "cancelled auxiliary task"}]
            ).status_code
            == 500
        )
        settled = forest.harness.manifest("attempt")
        records = list(settled.records)
        assert len(records) == 9 and not settled.pending_call_ids
        assert settled.failures and all(
            f.model_call_id == records[-1].model_call_id
            and f.reason == UNCOMMITTED_CALL_REASON
            for f in settled.failures
        )
    elif failure in (
        "selected_parent_capture_failure",
        "selected_terminal_capture_failure",
        "uncommitted_without_record",
        "settled_capture_lost",
    ):
        failed_call = {
            "selected_parent_capture_failure": records[3].model_call_id,
            "selected_terminal_capture_failure": records[6].model_call_id,
            "uncommitted_without_record": "untracked",
            "settled_capture_lost": records[2].model_call_id,
        }[failure]
        asyncio.run(
            forest.harness.ledger.record_failure(
                "attempt",
                failed_call,
                "capture_lost"
                if failure == "settled_capture_lost"
                else UNCOMMITTED_CALL_REASON,
            )
        )
        assert not forest.harness.manifest("attempt").pending_call_ids
    elif failure == "refused":
        asyncio.run(forest.harness.ledger.begin_call("attempt", "refused"))
        asyncio.run(forest.harness.ledger.refuse_call("attempt", "refused"))
        assert not forest.harness.manifest("attempt").pending_call_ids
    if failure == "pending":
        monkeypatch.setattr("nemo_rl.environments.nemo_gym._CAPTURE_DRAIN_TIMEOUT_S", 0)
    env = _env(forest.harness)
    env._selection_policy = policy
    control = env._control

    async def capture_control(method: str, path: str) -> dict:
        manifest = await control(method, path)
        if completion_failure is not None:
            index, status, reason = completion_failure
            for record in manifest["records"]:
                if record["model_call_id"] == records[index].model_call_id:
                    record.update(response_status=status, finish_reason=reason)
                    if failure in ("unknown_leaf", "filtered_leaf"):
                        record["last_output_item"] = None
        if reverse_manifest:
            manifest["records"].reverse()
        return manifest

    env._control = AsyncMock(side_effect=capture_control)
    accepted_indices = (0, 1, 3, 4, 5, 6, 7)
    output = ordinary([replies[i] for i in accepted_indices], terminal=replies[6]["id"])
    output["reward"] = 1.0
    processed = asyncio.run(
        env._postprocess_receipt_mode({"_ng_rollout_id": "attempt"}, output)
    )
    masked = (
        pending
        or failure
        in (
            "failed_parent",
            "failed_terminal",
            "selected_parent_capture_failure",
            "selected_terminal_capture_failure",
            "uncommitted_without_record",
            "settled_capture_lost",
        )
        or (failure == "cancel_after_commit" and policy == "all_captured")
    )
    assert processed["receipt"]["capture_poisoned"] is masked
    truncated = policy == "all_captured" and failure in (
        "length_leaf",
        "max_tokens_leaf",
        "max_output_tokens_leaf",
    )
    assert processed["truncated"] is truncated
    result = forest.finalizer.finalize_group(
        "group",
        ["attempt"],
        [processed["receipt"]],
        [1.0],
        mask_sample=[False],
        fallback_weight_version=7,
        prompt_idx=99,
        canonical_sample_ids=["group_g0"],
        logical_selections=[processed["logical_selection"]],
    )
    selected = (
        records
        if policy == "all_captured"
        and failure not in ("failed_leaf", "unknown_leaf", "filtered_leaf")
        else [records[i] for i in accepted_indices]
    )
    assert_loss_once(forest, [] if masked else selected, records)
    assert result.valid_row_count == (0 if masked else (5 if len(selected) == 8 else 4))
    # Termination rates count the rollout once, not once per segment row.
    assert result.metrics["finalize/truncated_count"] == float(truncated and not masked)
    if result.meta is not None:
        for key in result.meta.sample_ids:
            row = forest.plane.rows["canonical", key]
            assert row["truncated"].item() == truncated
    assert {key for partition, key in forest.plane.rows if partition == "staged"} == (
        {"attempt/lost"} if pending else set()
    )


def test_all_captured_does_not_require_returned_execution_history(forest):
    records, replies = forest.capture([None, 0, None])
    env = _env(forest.harness)
    env._selection_policy = "all_captured"
    # Explicit scored identity suffices; no output history is supplied.
    result = {"terminal_response_id": replies[1]["id"], "reward": 1.0}
    processed = asyncio.run(
        env._postprocess_receipt_mode({"_ng_rollout_id": "attempt"}, result)
    )
    assert set(processed["logical_selection"].response_ids) == {
        r.response_id for r in records
    }
    assert processed["receipt"]["terminal_model_call_id"] == records[1].model_call_id


@pytest.mark.parametrize("policy", ["returned_history", "all_captured"])
@pytest.mark.parametrize(
    "status,reason,empty_output",
    [
        ("failed", "stop", False),
        ("failed", "stop", True),
        ("unknown", None, False),
        ("unknown", None, True),
        ("incomplete", "content_filter", False),
        ("incomplete", "content_filter", True),
    ],
)
@pytest.mark.parametrize("failure_index", [0, -1])
def test_unsuccessful_selected_completion_masks_the_owner(
    forest, policy, status, reason, empty_output, failure_index
):
    records, replies = forest.capture([None, 0, None, 2])
    env = _env(forest.harness)
    env._selection_policy = policy
    manifest = forest.harness.manifest("attempt").model_dump(mode="json")
    manifest["records"][failure_index]["response_status"] = status
    manifest["records"][failure_index]["finish_reason"] = reason
    if empty_output:
        manifest["records"][failure_index]["last_output_item"] = None
    env._control = AsyncMock(return_value=manifest)
    output = ordinary(replies)
    output["reward"] = 1.0
    processed = asyncio.run(
        env._postprocess_receipt_mode({"_ng_rollout_id": "attempt"}, output)
    )
    assert processed["receipt"]["capture_poisoned"] is True
    assert processed["receipt"]["failure_reason"] == "logical_execution_failure"
    result = forest.finalizer.finalize_group(
        "group",
        ["attempt"],
        [processed["receipt"]],
        [1.0],
        mask_sample=[False],
        fallback_weight_version=7,
        prompt_idx=99,
        canonical_sample_ids=["group_g0"],
        logical_selections=[processed["logical_selection"]],
    )
    assert result.valid_row_count == 0
    assert_loss_once(forest, [], records)


@pytest.mark.parametrize(
    "field,value,error",
    [
        ("response_status", None, "completion metadata"),
        ("last_output_item", None, "output validation evidence"),
        ("response_status", "incomplete", "finish reason"),
        ("finish_reason", "", "finish reason"),
    ],
)
def test_all_captured_does_not_hide_missing_leaf_completion_evidence(
    forest: ForestCapture, field: str, value: Any, error: str
) -> None:
    _, replies = forest.capture([None, 0, None])
    manifest = forest.harness.manifest("attempt").model_dump(mode="json")
    leaf = manifest["records"][-1]
    leaf[field] = value
    if field == "finish_reason":
        leaf["response_status"] = "incomplete"
    if field == "response_status" and value == "incomplete":
        leaf["finish_reason"] = None
    env = _env(forest.harness)
    env._selection_policy = "all_captured"
    env._control = AsyncMock(return_value=manifest)
    with pytest.raises(ValueError, match=error):
        asyncio.run(
            env._postprocess_receipt_mode(
                {"_ng_rollout_id": "attempt"}, ordinary(replies[:2]) | {"reward": 1.0}
            )
        )


def test_ordinary_capture_reconstructs_without_framework_output_metadata(
    monkeypatch, tmp_path
):
    from nemo_gym.token_id_capture.staging.rebuild import verify_and_linearize
    from nemo_gym.token_id_capture.staging.records import (
        RolloutReceipt,
        StagedCallBaseSnapshot,
    )

    harness = gym.make_capture_harness(
        monkeypatch,
        tmp_path,
        decide_input=decide_capture_input,
        parent_resolution_mode="fingerprint",
    )
    history = [{"role": "user", "content": "task"}]
    first = gym.assert_clean(harness.post("attempt", history))
    second = gym.assert_clean(
        harness.post(
            "attempt",
            history + first["output"] + [{"role": "user", "content": "continue"}],
        )
    )
    manifest = harness.manifest("attempt")
    assert len(manifest.records) == 2
    assert manifest.records[1].parent_call_id == manifest.records[0].model_call_id
    assert all(
        r.output_items is None
        and r.response_status is None
        and r.last_output_item is None
        for r in manifest.records
    )
    env = _env(harness)
    env._forest_training = False
    processed = asyncio.run(
        env._postprocess_receipt_mode(
            {"_ng_rollout_id": "attempt"}, {"response": second, "reward": 1.0}
        )
    )
    captured_receipt = RolloutReceipt.model_validate(processed["receipt"])
    assert not captured_receipt.capture_poisoned
    snapshots = [
        StagedCallBaseSnapshot.model_validate(r.model_dump(exclude={"extras"}))
        for r in harness.sink.records.values()
    ]
    row = verify_and_linearize(captured_receipt, snapshots)
    assert row.token_ids == [10, 11, 1001, 20, 21, 1002]
    assert row.token_mask == [0.0, 0.0, 1.0, 0.0, 0.0, 1.0]


@pytest.mark.parametrize("policy", ["returned_history", "all_captured"])
@pytest.mark.parametrize("continuation", [False, True])
def test_calls_after_lost_ack_remain_masked_and_preserve_uncertain_staging(
    forest, policy, continuation
):
    _, replies = forest.capture([None])
    forest.harness.omit_coords = True
    assert (
        forest.harness.post(
            "attempt", [{"role": "user", "content": "subagent task"}]
        ).status_code
        == 500
    )
    failed = forest.harness.manifest("attempt")
    assert len(failed.records) == 1 and len(failed.pending_call_ids) == 1
    uncertain_key = f"attempt/{failed.pending_call_ids[0]}"
    assert ("staged", uncertain_key) in forest.plane.rows

    forest.harness.omit_coords = False
    history = (
        [{"role": "user", "content": "independent root 0"}]
        + replies[0]["output"]
        + [{"role": "user", "content": "continue healthy branch"}]
        if continuation
        else [{"role": "user", "content": "another independent task"}]
    )
    replies.append(gym.assert_clean(forest.harness.post("attempt", history)))
    manifest = forest.harness.manifest("attempt")
    assert len(manifest.records) == 2
    assert manifest.pending_call_ids == failed.pending_call_ids
    assert manifest.failures == failed.failures
    assert manifest.records[1].parent_call_id == (
        manifest.records[0].model_call_id if continuation else None
    )

    env = _env(forest.harness)
    env._selection_policy = policy
    output = ordinary(replies)
    output["reward"] = 1.0
    processed = asyncio.run(
        env._postprocess_receipt_mode({"_ng_rollout_id": "attempt"}, output)
    )
    assert processed["receipt"]["capture_poisoned"]
    assert processed["receipt"]["pending_call_ids"] == failed.pending_call_ids
    result = forest.finalizer.finalize_group(
        "group",
        ["attempt"],
        [processed["receipt"]],
        [1.0],
        mask_sample=[False],
        fallback_weight_version=7,
        prompt_idx=99,
        canonical_sample_ids=["group_g0"],
        logical_selections=[processed["logical_selection"]],
    )
    assert result.valid_row_count == 0
    assert_loss_once(forest, [], manifest.records)
    assert {key for partition, key in forest.plane.rows if partition == "staged"} == {
        uncertain_key
    }


@pytest.mark.parametrize("response_id", [None, "exporter-local-response"])
@pytest.mark.parametrize("cumulative", [False, True])
@pytest.mark.parametrize("unique_output", [False, True])
def test_all_captured_attributes_exported_content(
    forest, monkeypatch, response_id, cumulative, unique_output
):
    # The scored conversation ends before an independent worker completes.
    # Exporter-local identities must not force selection of that later leaf.
    if unique_output:
        worker = gym.NeMoGymAsyncOpenAI.create_chat_completion

        async def distinct_worker(client, **body):
            payload = await worker(client, **body)
            payload["choices"][0]["message"]["content"] += payload["id"]
            return payload

        monkeypatch.setattr(
            gym.NeMoGymAsyncOpenAI, "create_chat_completion", distinct_worker
        )
    records, replies = forest.capture([None, 0, None])
    env = _env(forest.harness)
    env._selection_policy = "all_captured"
    result = ordinary(replies[:2] if cumulative else [replies[1]])
    result["response"]["id"] = response_id
    result["response"]["output"] = [
        {**item, "id": f"exporter-local-item-{index}"}
        for index, item in enumerate(result["response"]["output"])
    ]
    result["reward"] = 1.0
    processed = asyncio.run(
        env._postprocess_receipt_mode({"_ng_rollout_id": "attempt"}, result)
    )
    assert processed["receipt"]["terminal_model_call_id"] == records[1].model_call_id
    # The fixture returns the same "answer" on every call, so the final text
    # alone is ambiguous; the parent-link heuristic then names the continued leaf.
    ambiguous = not cumulative and not unique_output
    assert processed["receipt"]["terminal_selection"] == (
        "heuristic" if ambiguous else "content"
    )
    assert not processed["receipt"]["capture_poisoned"]
    assert set(processed["logical_selection"].response_ids) == {
        record.response_id for record in records
    }
    finalized = forest.finalizer.finalize_group(
        "group",
        ["attempt"],
        [processed["receipt"]],
        [1.0],
        mask_sample=[False],
        fallback_weight_version=7,
        prompt_idx=99,
        canonical_sample_ids=["group_g0"],
        logical_selections=[processed["logical_selection"]],
    )
    assert finalized.valid_row_count == 2
    assert_loss_once(forest, records, records)


@pytest.mark.parametrize(
    "parents,contradictory,terminal",
    [
        # No witness: the heuristic follows the continued root to its leaf.
        ([None, 0, None], False, 1),
        # Several continued roots: the earliest-admitted one is followed.
        ([None, 0, None, 2], False, 1),
        # No witness and a fork with two leaves: the heuristic cannot choose.
        ([None, 0, 0], False, None),
        # A declared terminal that the scored response contradicts never falls back.
        ([None, None], True, None),
    ],
)
def test_unattributed_terminal_falls_back_or_masks(
    forest, parents, contradictory, terminal
):
    records, replies = forest.capture(parents)
    env = _env(forest.harness)
    env._selection_policy = "all_captured"
    result = {"reward": 1.0}
    if contradictory:
        result.update(response=replies[0], terminal_response_id=replies[1]["id"])
    processed = asyncio.run(
        env._postprocess_receipt_mode({"_ng_rollout_id": "attempt"}, result)
    )
    receipt = processed["receipt"]
    if terminal is None:
        assert receipt["capture_poisoned"]
        assert receipt["failure_reason"] == "terminal_not_identified"
        assert receipt["terminal_model_call_id"] is None
        assert receipt["terminal_selection"] == (
            "declared" if contradictory else "heuristic"
        )
        assert processed["logical_selection"].response_ids == ()
        finalized = forest.finalizer.finalize_group(
            "group",
            ["attempt"],
            [receipt],
            [1.0],
            mask_sample=[False],
            fallback_weight_version=7,
            prompt_idx=99,
            canonical_sample_ids=["group_g0"],
            logical_selections=[processed["logical_selection"]],
        )
        assert finalized.metrics["finalize/terminal_not_identified_rollouts"] == 1
    else:
        assert not receipt["capture_poisoned"]
        assert receipt["terminal_selection"] == "heuristic"
        assert receipt["terminal_model_call_id"] == records[terminal].model_call_id


@pytest.mark.parametrize("final_text,empty", [("Done.", False), ("", True)])
def test_forest_reward_checks_read_the_scored_response(forest, final_text, empty):
    records, replies = forest.capture([None, 0])
    env = _env(forest.harness)
    env._selection_policy = "all_captured"
    result = ordinary(replies)
    result["reward"] = 1.0
    result["reward_components"] = {"accuracy": 1.0}
    result["response"]["output"].append(
        {
            "type": "message",
            "role": "assistant",
            "content": [{"type": "output_text", "text": final_text}],
        }
    )
    processed = asyncio.run(
        env._postprocess_receipt_mode({"_ng_rollout_id": "attempt"}, result)
    )
    # Forest results stay metadata-only, so the checks are taken from the
    # scored response before it is dropped.
    assert "response" not in processed["full_result"]
    assert_metadata_only(processed)
    assert processed["scored_text_checks"] == (False, empty)
    checks = compute_reward_checks({}, None, processed["scored_text_checks"])
    assert checks.empty_final_answer is empty
    assert not checks.duplicated_reasoning
    # grpo.length_penalty measures the same text as with the response present.
    config = LengthPenaltyConfig(
        default=LengthPenaltyParams(
            length_type="chars", group_total_length_penalty_coeff=0.2
        )
    )
    row = {"agent_ref": {"name": "agent"}}
    measured = prepare_length_penalty_input(
        processed, row, config, None, scored_text=processed["scored_length_text"]
    )
    assert measured == prepare_length_penalty_input(
        {"full_result": result}, row, config, None
    )
    assert measured.answer_length > 0
    assert measured.has_reward_components


@pytest.mark.parametrize("compact", [False, True])
def test_twenty_calls_keep_baseline_rows(forest: ForestCapture, compact: bool) -> None:
    parents = [None] + list(range(19))
    if compact:
        parents[10] = None
    records, replies = forest.capture(parents)
    selected = select_captured_calls(records, ordinary(replies))[0]
    result = publish(forest, records, selected)
    assert result.valid_row_count == (2 if compact else 1)
    assert_loss_once(forest, selected, records)
    assert not any(partition == "staged" for partition, _ in forest.plane.rows)


@pytest.mark.parametrize(
    "parents,expected_rows",
    [
        ([None, None, 0, 1], 2),
        ([None, 0, 0], 2),
        ([None, None, 0, None, 1, 3], 3),
        ([None, None, None, 1, 2, 0], 3),
        ([None, None, 0, None, 1, 3, 2], 3),
        ([None, None, 0, None, 3, None, 4, 5], 4),
        ([None, 0, 0, 1, 1, 2], 3),
    ],
    ids=[
        "interleaved",
        "shared-fork",
        "interleaved-with-compaction",
        "two-workers-parent-resumes",
        "worker-compacts-parent-resumes",
        "both-compact",
        "nested-forks",
    ],
)
def test_selected_forest_publishes_once(
    forest: ForestCapture, parents: list[int | None], expected_rows: int
) -> None:
    records, replies = forest.capture(parents)
    selected = select_captured_calls(records, ordinary(replies))[0]
    assert selected == records
    result = publish(forest, records, selected)
    assert result.valid_row_count == expected_rows
    assert_loss_once(forest, selected, records)


def _continued_request(records: list, terminal: Any) -> ReassemblyRequest:
    # A turn restore continued rollout "attempt" as "attempt-a1".
    return ReassemblyRequest(
        group_id="group",
        rollout_ids=("attempt-a1",),
        canonical_sample_ids=("group_g0",),
        receipts=(
            {**receipt(records, terminal=terminal), "capture_key": "attempt-a1"},
        ),
        rewards=(1.0,),
        fallback_weight_version=7,
        prompt_idx=99,
        mask_sample=(False,),
        logical_selections=(selection(records),),
    )


def test_continued_attempt_trains_calls_its_earlier_attempt_staged(
    forest: ForestCapture,
) -> None:
    before, _ = forest.capture([None])
    after, _ = forest.capture([None], owner="attempt-a1")
    # The restore carried the earlier call over, stamped with its staging owner.
    carried = [r.model_copy(update={"source_capture_key": "attempt"}) for r in before]
    records = carried + after
    actor = object.__new__(RolloutReassemblerActor.__ray_metadata__.modified_class)
    actor._finalizer = forest.finalizer

    request = _continued_request(records, after[-1])
    # Cleanup reads capture_receipts; finalize() alone never checks it.
    assert request.capture_receipts == request.receipts
    result = actor.finalize(request)

    assert result.valid_row_count == 2
    assert_loss_once(forest, records, records)


@pytest.mark.parametrize("first", ["another_rollout", "unstamped"])
def test_continued_attempt_refuses_rows_it_cannot_own(
    forest: ForestCapture, first: str
) -> None:
    owner = "other" if first == "another_rollout" else "attempt"
    before, _ = forest.capture([None], owner=owner)
    after, _ = forest.capture([None], owner="attempt-a1")
    if first == "another_rollout":
        before = [r.model_copy(update={"source_capture_key": owner}) for r in before]

    with pytest.raises(ValueError, match="Foreign capture scope"):
        _continued_request(before + after, after[-1]).capture_receipts


def test_shared_action_masks_counts_and_prompt_are_owned_once(
    forest: ForestCapture,
) -> None:
    records, replies = forest.capture([None, 0, 0])
    selected = select_captured_calls(records, ordinary(replies))[0]
    flags = (
        ActionOutputFlags(True, True),
        ActionOutputFlags(False, False),
        ActionOutputFlags(False, True),
    )
    result = forest.finalizer.finalize_group(
        "group",
        ["attempt"],
        [receipt(records, terminal=records[-1])],
        [1.0],
        mask_sample=[False],
        fallback_weight_version=7,
        prompt_idx=99,
        canonical_sample_ids=["group_g0"],
        logical_selections=[
            RolloutSelection(tuple(r.response_id for r in selected), flags)
        ],
    )
    assert result.valid_row_count == 2
    rows = [forest.plane.rows["canonical", key] for key in result.meta.sample_ids]
    assert rows[0]["token_mask"].tolist() == [[0, 0, 1, 0, 0, 1]]
    assert rows[1]["token_mask"].tolist() == [[0, 0, 0, 0, 0, 1]]
    assert rows[0]["invalid_tool_call_mask"].tolist() == [
        [False, False, True, False, False, False]
    ]
    assert not rows[1]["invalid_tool_call_mask"].any()
    assert rows[0]["malformed_thinking_mask"].sum() == 1
    assert rows[1]["malformed_thinking_mask"].tolist() == [
        [False, False, False, False, False, True]
    ]
    assert sum(tag["num_invalid_tool_calls"] for tag in result.meta.tags) == 1
    assert sum(tag["num_malformed_thinking"] for tag in result.meta.tags) == 2
    assert [tag["num_assistant_messages"] for tag in result.meta.tags] == [2, 1]
    assert {tag["logical_rollout_id"] for tag in result.meta.tags} == {"group_g0"}
    assert_loss_once(forest, selected, records)
    assert not any(partition == "staged" for partition, _ in forest.plane.rows)


def test_shared_forest_loss_and_gradient_match_independent_calls(
    forest: ForestCapture,
) -> None:
    records, replies = forest.capture([None, 0, 0])
    selected = select_captured_calls(records, ordinary(replies))[0]
    reference = [
        forest.finalizer.finalize_rollout(
            "attempt",
            receipt([records[i] for i in indices], terminal=records[indices[-1]]),
            reward=1.0,
            forest_training=True,
        )
        for indices in ([0], [0, 1], [0, 2])
    ]
    result = publish(forest, records, selected)
    # A small causal scorer: each position sees only the tokens up to that point.
    # The reference scores each call's final generated token independently.
    embedding = (
        torch.sin(torch.arange(2048 * 4, dtype=torch.float64))
        .reshape(2048, 4)
        .requires_grad_()
    )
    head = (
        torch.cos(torch.arange(4 * 2048, dtype=torch.float64))
        .reshape(4, 2048)
        .requires_grad_()
    )

    def losses(tokens: list[int]) -> torch.Tensor:
        ids = torch.tensor(tokens)
        logits = torch.tanh(embedding[ids].cumsum(0)) @ head
        return torch.nn.functional.cross_entropy(logits[:-1], ids[1:], reduction="none")

    expected = sum(losses(row.token_ids)[-1] for row in reference)
    actual = sum(
        (
            losses(forest.plane.rows["canonical", key]["input_ids"][0].tolist())
            * forest.plane.rows["canonical", key]["token_mask"][0, 1:]
        ).sum()
        for key in result.meta.sample_ids
    )
    torch.testing.assert_close(actual, expected, atol=1e-12, rtol=1e-12)
    for got, want in zip(
        torch.autograd.grad(actual, (embedding, head)),
        torch.autograd.grad(expected, (embedding, head)),
        strict=True,
    ):
        torch.testing.assert_close(got, want, atol=1e-12, rtol=1e-12)


def test_omitted_ancestor_stays_rejected(forest: ForestCapture) -> None:
    records, replies = forest.capture([None, 0, 1])
    selected = select_captured_calls(records, ordinary([replies[0], replies[2]]))[0]
    with pytest.raises(ValueError, match="selected predecessor"):
        publish(forest, records, selected)
    assert not any(partition == "canonical" for partition, _ in forest.plane.rows)


@pytest.mark.parametrize("indices", [(2,), (0, 2), (0, 1, 2)])
@pytest.mark.parametrize("custom_policy", [False, True])
def test_incomplete_history_masks_only_its_owner(
    forest: ForestCapture,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Any,
    indices: tuple[int, ...],
    custom_policy: bool,
) -> None:
    records, replies = forest.capture([None, 0, 1])
    healthy = [gym.assert_clean(forest.harness.post("healthy", gym.HISTORY))]
    healthy.append(
        gym.assert_clean(
            forest.harness.post(
                "healthy",
                gym.HISTORY
                + healthy[0]["output"]
                + [{"role": "user", "content": "next observation"}],
            )
        )
    )
    healthy_records = list(forest.harness.manifest("healthy").records)
    env = _env(forest.harness)
    if custom_policy:
        (tmp_path / "closure_selection.py").write_text(
            "def choose(records, result):\n"
            "    ids = result['selected_response_ids']\n"
            "    return [r for r in records if r.response_id in ids], result['response']['id']\n"
        )
        monkeypatch.syspath_prepend(str(tmp_path))
        env._selection_policy = "closure_selection:choose"
    processed = []
    for owner, history, expected, reward in (
        ("attempt", [replies[i] for i in indices], [records[i] for i in indices], 1.0),
        ("healthy", healthy, healthy_records, 0.75),
    ):
        output = ordinary(history) | {
            "reward": reward,
            "selected_response_ids": [r.response_id for r in expected],
        }
        item = asyncio.run(
            env._postprocess_receipt_mode({"_ng_rollout_id": owner}, output)
        )
        assert item["logical_selection"].response_ids == tuple(
            r.response_id for r in expected
        )
        processed.append(item)
    incomplete = len(indices) < len(records)
    assert processed[0]["receipt"]["capture_poisoned"] is incomplete
    if incomplete:
        assert processed[0]["receipt"]["failure_reason"] == "selection_not_closed"
    assert not processed[1]["receipt"]["capture_poisoned"]
    reference = forest.finalizer.finalize_rollout(
        "healthy", processed[1]["receipt"], reward=0.75, forest_training=True
    )
    assert reference.valid
    request = ReassemblyRequest(
        group_id="group",
        rollout_ids=("attempt", "healthy"),
        canonical_sample_ids=("group_g0", "group_g1"),
        receipts=tuple(item["receipt"] for item in processed),
        rewards=(1.0, 0.75),
        fallback_weight_version=7,
        prompt_idx=99,
        mask_sample=(False, False),
        logical_selections=tuple(item["logical_selection"] for item in processed),
    )
    cleanup_ids = request.cleanup_sample_ids
    actor = object.__new__(RolloutReassemblerActor.__ray_metadata__.modified_class)
    actor._finalizer = forest.finalizer
    result = actor.finalize(request)
    assert result.meta is not None and not result.dropped
    assert tuple(result.meta.sample_ids) == cleanup_ids
    assert result.valid_row_count == (1 if incomplete else 2)
    assert result.metrics["finalize/selection_not_closed_rollouts"] == int(incomplete)
    assert result.metrics["finalize/logical_owner_count"] == 2
    assert result.metrics["finalize/valid_logical_owner_count"] == (
        1 if incomplete else 2
    )
    for key, tag in zip(result.meta.sample_ids, result.meta.tags, strict=True):
        row = forest.plane.rows["canonical", key]
        if tag["logical_slot"] == 1:
            length = row["input_lengths"].item()
            assert row["input_ids"][0, :length].tolist() == reference.token_ids
            assert row["token_mask"][0, :length].tolist() == reference.token_mask
            assert row["generation_logprobs"][0, :length].tolist() == reference.logprobs
            assert row["total_reward"].item() == 0.75
            assert row["sample_mask"].item() == 1
        elif incomplete:
            assert row["sample_mask"].item() == 0
            assert row["token_mask"].count_nonzero().item() == 0
    assert_loss_once(
        forest,
        healthy_records if incomplete else records + healthy_records,
        records + healthy_records,
    )
    assert not any(partition == "staged" for partition, _ in forest.plane.rows)


def test_excluded_leaf_preserves_selected_ancestor(forest: ForestCapture) -> None:
    records, replies = forest.capture([None, 0, None])
    selected = select_captured_calls(records, ordinary([replies[0], replies[2]]))[0]
    result = publish(forest, records, selected)
    assert result.valid_row_count == 2
    assert_loss_once(forest, selected, records)
    assert not any(partition == "staged" for partition, _ in forest.plane.rows)


def test_per_chain_envelopes_preserve_membership(forest: ForestCapture) -> None:
    records, replies = forest.capture([None, None, 0, 1])
    result = {
        "responses": [
            ordinary([replies[0], replies[2]])["response"],
            ordinary([replies[1], replies[3]])["response"],
        ]
    }
    selected = select_captured_calls(records, result)[0]
    assert {r.model_call_id for r in selected} == {r.model_call_id for r in records}


def test_explicit_scored_parent_can_precede_worker(forest: ForestCapture) -> None:
    records, replies = forest.capture([None, None, 0, 1])
    result = ordinary(replies)
    result["terminal_response_id"] = records[2].response_id
    # Synthetic aggregate envelope ID leaves explicit terminal as authority.
    result["response"]["id"] = "aggregate"
    selected = select_captured_calls(records, result)[0]
    assert selected == records
    plan = forest.finalizer._plan_selected_calls(
        ["attempt"], [receipt(records, terminal=records[2])], [selection(selected)]
    )
    assert len(plan[0]) == 2


def test_shared_paths_need_loss_ownership_beyond_planning(
    forest: ForestCapture,
) -> None:
    records, _ = forest.capture([None, 0, 0])
    segments = []
    for indices in ([0, 1], [0, 2]):
        path = [records[i] for i in indices]
        row_receipt = receipt(path, terminal=path[-1])
        flags = selection(path).action_flags
        # Isolate the downstream boundary with explicit path receipts. This is
        # NOT a provider-derived selection or a proposed parallel planner.
        row = forest.finalizer.finalize_rollout(
            "attempt",
            row_receipt,
            reward=1.0,
            forest_training=True,
            action_flags=flags,
        )
        assert row.valid
        assert row.token_ids == [
            10,
            11,
            1001,
            10 * (indices[-1] + 1),
            10 * (indices[-1] + 1) + 1,
            1001 + indices[-1],
        ]
        segments.append(
            SegmentReceipt(
                "attempt",
                row_receipt,
                tuple(r.response_id for r in path),
                action_flags=flags,
            )
        )
    prepared = forest.finalizer._finalize_logical_rows(
        "group",
        ["attempt"],
        [segments],
        [1.0],
        [False],
        canonical_sample_ids=["group_g0"],
        receipts=[receipt(records, terminal=records[-1])],
        reward_checks=(None,),
        dropped_segments=[[]],
    )
    assert prepared.valid_owner_count == 1
    assert all(row.valid for row in prepared.rows)
    loss_tokens = Counter(
        token
        for row in prepared.rows
        for token, active in zip(row.token_ids, row.token_mask, strict=True)
        if active
    )
    assert loss_tokens == Counter([1001, 1002, 1003])


@pytest.mark.parametrize("bad_parent", ["missing", "self", "future"])
def test_invalid_selected_edges_fail_before_publication(
    forest: ForestCapture, bad_parent: str
) -> None:
    records, _ = forest.capture([None, 0, 0])
    parent = {
        "missing": "not-captured",
        "self": records[1].model_call_id,
        "future": records[2].model_call_id,
    }[bad_parent]
    records[1] = records[1].model_copy(update={"parent_call_id": parent})
    if bad_parent == "future":
        # Completion order is no longer proof against this edge. The capture
        # digests still reject the forged parent and mask the owner.
        assert publish(forest, records, records).valid_row_count == 0
    else:
        with pytest.raises(ValueError, match="selected predecessor|cycle"):
            publish(forest, records, records)
    assert not any(partition == "canonical" for partition, _ in forest.plane.rows)


@pytest.mark.parametrize("broken_index", [0, 1, 2])
def test_one_corrupt_shared_path_masks_entire_owner(
    forest: ForestCapture, broken_index: int
) -> None:
    records, _ = forest.capture([None, 0, 0])
    # Alter captured tensor bytes without changing the authenticated record.
    key = records[broken_index].staging_key
    staged = forest.plane.rows["staged", key]
    staged["token_ids_delta"][0, -1] += 1
    if broken_index == 0:
        with pytest.raises(ValueError, match="unverifiable initial prompt"):
            publish(forest, records, records)
    else:
        result = publish(forest, records, records)
        assert result.valid_row_count == 0
        assert result.meta is None
        assert not any(partition == "staged" for partition, _ in forest.plane.rows)
    assert not any(partition == "canonical" for partition, _ in forest.plane.rows)


def test_shared_plan_and_masks_survive_selection_serialization(
    forest: ForestCapture,
) -> None:
    import json
    from dataclasses import asdict

    records, _ = forest.capture([None, 0, 0, None, 3])
    selected = selection(records)
    saved = json.loads(json.dumps(asdict(selected)))
    restored = RolloutSelection(
        tuple(saved["response_ids"]),
        tuple(ActionOutputFlags(**flags) for flags in saved["action_flags"]),
        truncated=saved["truncated"],
    )
    wire = receipt(records, terminal=records[-1])
    plans = [
        forest.finalizer._plan_selected_calls(["attempt"], [wire], [value])
        for value in (selected, restored)
    ]
    assert plans[0] == plans[1]
    prepared = [
        forest.finalizer._finalize_logical_rows(
            "group",
            ["attempt"],
            plan,
            [1.0],
            [False],
            canonical_sample_ids=["group_g0"],
            receipts=[wire],
            reward_checks=(None,),
            dropped_segments=[[]],
        )
        for plan in plans
    ]
    assert prepared[0] == prepared[1]
    assert prepared[0].valid_owner_count == 1


@pytest.mark.parametrize("parents", [[None, 0, 0], [None, 0, None], [None, None, 0, 1]])
@pytest.mark.parametrize("reverse", [False, True])
def test_completion_order_does_not_change_selected_forest(
    forest: ForestCapture, parents: list[int | None], reverse: bool
) -> None:
    records, replies = forest.capture(parents)
    manifest = list(reversed(records)) if reverse else records
    # Deliberately exercise a stronger permutation than real completion order:
    # storage order is not an ancestry or accepted-history contract.
    selected = select_captured_calls(manifest, ordinary(replies))[0]
    result = publish(forest, manifest, selected)
    assert result.valid_row_count == 2
    assert_loss_once(forest, selected, records)
    first = forest.plane.rows["canonical", result.meta.sample_ids[0]]
    assert first["input_ids"].tolist()[0][:2] == [10, 11]


def test_all_captured_membership_uses_existing_planner_boundary(
    forest: ForestCapture,
) -> None:
    records, _ = forest.capture([None, 0, 0, None, 3])
    # A provider supplies membership directly; ordinary-history matching is
    # not required by the shared planner. Terminal and membership are separate.
    selected = [records[i] for i in (1, 2, 0, 4, 3)]
    result = forest.finalizer.finalize_group(
        "group",
        ["attempt"],
        [receipt(list(reversed(records)), terminal=records[1])],
        [1.0],
        mask_sample=[False],
        fallback_weight_version=7,
        prompt_idx=99,
        canonical_sample_ids=["group_g0"],
        logical_selections=[selection(selected)],
    )
    assert result.valid_row_count == 3
    assert_loss_once(forest, selected, records)


@pytest.mark.parametrize("scored_index", [0, 1, 2, 3])
def test_forest_shaping_and_observations_are_per_owner(
    forest: ForestCapture, scored_index: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A shared root with two leaves plus a new root (compaction). The scored
    # call can precede either endpoint, and must shape this owner's reward once.
    complete = gym.RolloutTokenCapture.complete_call

    def variable_completion(capture: Any, active: Any, **kwargs: Any) -> Any:
        generated = kwargs["generated_token_ids"]
        generated *= generated[0] - 1000
        kwargs["generated_logprobs"] = [-0.25] * len(generated)
        return complete(capture, active, **kwargs)

    monkeypatch.setattr(gym.RolloutTokenCapture, "complete_call", variable_completion)
    records, _ = forest.capture([None, 0, 0, None])
    forest.finalizer._effort_config = EffortLevelsConfig(
        low_weight=1, low_penalty=1, low_ub=10, low_string="budget"
    )
    result = forest.finalizer.finalize_group(
        "group",
        ["attempt"],
        [receipt(records, terminal=records[scored_index])],
        [1.0],
        mask_sample=[False],
        fallback_weight_version=7,
        prompt_idx=99,
        canonical_sample_ids=["group_g0"],
        logical_selections=[selection(records)],
        reward_checks=[RewardChecks(False, False, True)],
        reward_log_contexts=[RewardLogContext("test-agent", None)],
    )
    assert result.valid_row_count == 3
    assert len(result.meta.sample_ids) == 3
    assert len(result.reward_observations) == 1
    observation = result.reward_observations[0]
    assert observation.sample_id == "group_g0"
    assert observation.rollout_id == "attempt"
    assert observation.reward == pytest.approx(2.0 - (scored_index + 1) / 10)
    assert observation.log_context.agent_name == "test-agent"
    # Raw voting flags ride beside the observation, one per observation.
    assert result.reward_mask_sample == [False]
    assert len(result.reward_truncated) == 1
    # The Gym reward is the dispatcher's input, before effort shaping.
    assert result.reward_original == [1.0]
    assert result.loss_multiplier == 1.0
    assert result.metrics[f"finalize/effort/low/{scored_index + 1}"] == 1
    for key in result.meta.sample_ids:
        assert forest.plane.rows["canonical", key][
            "total_reward"
        ].item() == pytest.approx(2.0 - (scored_index + 1) / 10)


def test_forest_rows_flag_borrowed_inputs_for_router_statistics(
    forest: ForestCapture,
) -> None:
    records, _ = forest.capture([None, 0, None])
    failed, _ = forest.capture([None], owner="failed")
    result = forest.finalizer.finalize_group(
        "group",
        ["attempt", "failed"],
        [
            receipt(records, terminal=records[1]),
            {
                **receipt(failed, terminal=failed[-1]),
                "capture_key": "failed",
                "capture_poisoned": True,
                "failure_reason": "logical_execution_failure",
            },
        ],
        [1.0, 0.0],
        mask_sample=[False, False],
        fallback_weight_version=7,
        prompt_idx=99,
        canonical_sample_ids=["group_g0", "group_g1"],
        logical_selections=[selection(records), RolloutSelection((), ())],
    )
    # The failed owner's row borrows a verified row's input; routers skip it.
    assert [tag["uses_borrowed_input"] for tag in result.meta.tags] == [
        False,
        False,
        True,
    ]
    flags = [
        forest.plane.rows["canonical", key][ROUTER_EXCLUDED_ROWS].item()
        for key in result.meta.sample_ids
    ]
    assert flags == [False, False, True]


def test_ordinary_finalize_carries_nondefault_voting_fields(
    forest: ForestCapture, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The finalizer ships the raw per-row voting fields the controller classifies on.

    An ordinary (non-Forest) group with a masked valid row, an invalid row and a
    truncated valid row, under a non-unit dataset loss weight, must return those exact
    flags, the pre-shaping Gym rewards and the loss_multiplier for the valid rows only
    -- all away from their defaults -- so the controller's zero-variance filter reads
    real signal, not placeholders, and the invalid row never votes.
    """
    # Two independent single-call rollouts, each its own ordinary reward row.
    records_a, _ = forest.capture([None], owner="attempt")
    records_b, _ = forest.capture([None], owner="healthy")

    # Keep truncation mixed across the two valid reward rows.
    monkeypatch.setattr(
        forest.finalizer,
        "_truncated_flags",
        lambda rows, logical: [False, False, True],
    )

    result = forest.finalizer.finalize_group(
        "group",
        ["attempt", "bad", "healthy"],
        [
            receipt(records_a, terminal=records_a[-1]),
            # An invalid row between the two valid ones: the voting lists must skip it.
            None,
            # capture_key must match the rollout_id "healthy" or finalize rejects the row.
            {**receipt(records_b, terminal=records_b[-1]), "capture_key": "healthy"},
        ],
        [0.25, 7.0, 0.75],
        mask_sample=[True, False, False],
        fallback_weight_version=7,
        prompt_idx=99,
        loss_multiplier=0.5,
        canonical_sample_ids=["group_g0", "group_g1", "group_g2"],
    )

    assert result.total_row_count == 3
    assert result.valid_row_count == 2
    assert len(result.reward_observations) == 2
    # The raw voting flags ride one-per-valid-row, in rollout order, not their
    # defaults, so the controller classifies the real group.
    assert result.reward_mask_sample == [True, False]
    assert result.reward_truncated == [False, True]
    # The Gym rewards, before any effort shaping or penalties.
    assert result.reward_original == [0.25, 0.75]
    # The dataset-level weight is carried through unchanged (non-unit).
    assert result.loss_multiplier == 0.5


_UNWANTED = 54321


@pytest.mark.parametrize("cap", [None, 1])
@pytest.mark.parametrize("scope", ["scored_segment", "all_segments"])
@pytest.mark.parametrize("hit", [None, "scored", "other", "both"])
def test_forest_penalty_scope_combines_segment_token_checks(
    forest: ForestCapture,
    monkeypatch: pytest.MonkeyPatch,
    scope: str,
    hit: str | None,
    cap: int | None,
) -> None:
    # Calls 0-1 form the scored segment; call 2 opens an independent root,
    # which a cap of 1 drops: all_segments still checks it.
    complete = gym.RolloutTokenCapture.complete_call
    completed: list[None] = []
    hit_calls = {None: (), "scored": (2,), "other": (3,), "both": (2, 3)}[hit]

    def tagged_completion(capture: Any, active: Any, **kwargs: Any) -> Any:
        completed.append(None)
        if len(completed) in hit_calls:
            kwargs["generated_token_ids"] = [_UNWANTED] * len(
                kwargs["generated_token_ids"]
            )
        return complete(capture, active, **kwargs)

    monkeypatch.setattr(gym.RolloutTokenCapture, "complete_call", tagged_completion)
    records, _ = forest.capture([None, 0, None])
    forest.finalizer._reward_penalty_config = RewardPenaltyConfig(
        penalize_unwanted_tokens=True, token_ids={"unwanted": [_UNWANTED]}
    )
    forest.finalizer._forest_penalty_scope = scope
    result = forest.finalizer.finalize_group(
        "group",
        ["attempt"],
        [receipt(records, terminal=records[1])],
        [1.0],
        mask_sample=[False],
        fallback_weight_version=7,
        prompt_idx=99,
        canonical_sample_ids=["group_g0"],
        logical_selections=[replace(selection(records), max_rows_per_rollout=cap)],
    )
    penalized = hit in ("scored", "both") or (
        hit == "other" and scope == "all_segments"
    )
    assert result.valid_row_count == (2 if cap is None else 1)
    assert [obs.reward for obs in result.reward_observations] == [
        0.0 if penalized else 1.0
    ]
    for key in result.meta.sample_ids:
        assert forest.plane.rows["canonical", key]["total_reward"].item() == (
            0.0 if penalized else 1.0
        )
    # Counted once per owner, however many segments hit.
    assert result.metrics["finalize/penalty_count/unwanted_token"] == float(penalized)


def test_forest_length_penalty_counts_each_rollout_once(forest: ForestCapture) -> None:
    # Rollout 0 forks after its first call: two rows share the prompt and call 0,
    # whose token trains in the first row only. Ordinary capture trains the same
    # rollout lengths (3, 1 and 2 generated tokens) as one row each.
    config = LengthPenaltyConfig(
        default=LengthPenaltyParams(
            length_type="all_generated_tokens", group_total_length_penalty_coeff=0.2
        )
    )
    forest.finalizer._length_penalty_config = config
    length_input = prepare_length_penalty_input(
        {"full_result": {"reward": 1.0}}, {"agent_ref": {"name": "agent"}}, config, None
    )

    def run(group: str, shapes: list[list[int | None]], forest_training: bool) -> Any:
        owners = [f"{group}-{index}" for index in range(len(shapes))]
        captured = [
            forest.capture(parents, owner=owner)[0]
            for owner, parents in zip(owners, shapes, strict=True)
        ]
        return forest.finalizer.finalize_group(
            group,
            owners,
            [
                {**receipt(records, terminal=records[-1]), "capture_key": owner}
                for owner, records in zip(owners, captured, strict=True)
            ],
            [1.0] * len(owners),
            mask_sample=[False] * len(owners),
            fallback_weight_version=7,
            prompt_idx=99,
            canonical_sample_ids=[f"{group}_g{index}" for index in range(len(owners))],
            logical_selections=(
                [selection(records) for records in captured]
                if forest_training
                else None
            ),
            reward_checks=[RewardChecks(False, False, False, length_input)]
            * len(owners),
        )

    tree = run("forest", [[None, 0, 0], [None], [None, 0]], forest_training=True)
    flat = run("flat", [[None, 0, 1], [None], [None, 0]], forest_training=False)

    slots = [tag["logical_slot"] for tag in tree.meta.tags]
    assert slots == [0, 0, 1, 2]
    assert tree.token_metrics["mean_gen_tokens_per_sample"] == 2.0
    assert flat.token_metrics["mean_gen_tokens_per_sample"] == 2.0
    expected = [observation.reward for observation in flat.reward_observations]
    assert len(set(expected)) == 3
    assert [
        observation.reward for observation in tree.reward_observations
    ] == pytest.approx(expected)
    # Every row of a rollout carries the rollout's one adjusted reward.
    rewards = torch.tensor(
        [
            forest.plane.rows["canonical", key]["total_reward"].item()
            for key in tree.meta.sample_ids
        ]
    )
    assert rewards.tolist() == pytest.approx([expected[slot] for slot in slots])
    length_metrics = [
        name for name in flat.metrics if name.startswith("finalize/length_penalty/")
    ]
    assert length_metrics
    assert [tree.metrics[name] for name in length_metrics] == pytest.approx(
        [flat.metrics[name] for name in length_metrics]
    )
    # The advantage stage accepts the rows: one reward and one prompt per rollout.
    owners = build_logical_owner_batch(
        tree.meta,
        prompt_ids=torch.cat(
            [
                forest.plane.rows["canonical", key]["prompt_ids_for_adv"]
                for key in tree.meta.sample_ids
            ]
        ),
        rewards=rewards,
        sample_mask=torch.ones(len(slots)),
        expected_group_size=3,
    )
    assert owners.row_owner.tolist() == slots


@pytest.mark.parametrize("broken", [1, 2])
def test_forest_length_penalty_skips_failed_rows_but_adjusts_them(
    forest: ForestCapture, monkeypatch: pytest.MonkeyPatch, broken: int
) -> None:
    # Under row scope, rollout 0 (paths 0 -> 1 and root 2) survives one failed
    # path. Its length counts only the verified path, but the failed row still
    # carries the rollout's adjusted reward. broken=1 fails the first row.
    config = LengthPenaltyConfig(
        default=LengthPenaltyParams(
            length_type="all_generated_tokens", group_total_length_penalty_coeff=0.2
        )
    )
    forest.finalizer._length_penalty_config = config
    forest.finalizer._owner_failure_scope = "row"
    length_input = prepare_length_penalty_input(
        {"full_result": {"reward": 1.0}}, {"agent_ref": {"name": "agent"}}, config, None
    )
    owners = [f"group-{index}" for index in range(3)]
    captured = [
        forest.capture(parents, owner=owner)[0]
        for owner, parents in zip(
            owners, [[None, 0, None], [None], [None, 0, 1, 2]], strict=True
        )
    ]
    finalize = forest.finalizer.finalize_rollout

    def reject(*args: Any, **kwargs: Any) -> Any:
        row = finalize(*args, **kwargs)
        if captured[0][broken].model_call_id in row.model_call_ids:
            return replace(row, valid=False, rejection_reason="corrupt")
        return row

    monkeypatch.setattr(forest.finalizer, "finalize_rollout", reject)
    # Rollout 0 is scored on the path that did not fail.
    terminals = [captured[0][3 - broken], captured[1][0], captured[2][-1]]
    result = forest.finalizer.finalize_group(
        "group",
        owners,
        [
            {**receipt(records, terminal=terminal), "capture_key": owner}
            for owner, records, terminal in zip(
                owners, captured, terminals, strict=True
            )
        ],
        [1.0] * 3,
        mask_sample=[False] * 3,
        fallback_weight_version=7,
        prompt_idx=99,
        canonical_sample_ids=[f"group_g{index}" for index in range(3)],
        logical_selections=[selection(records) for records in captured],
        reward_checks=[RewardChecks(False, False, False, length_input)] * 3,
    )
    expected, _ = apply_group_length_penalties_from_inputs(
        [length_input] * 3,
        [1.0] * 3,
        generated_lengths=[2 if broken == 2 else 1, 1, 4],
        low_effort=[False] * 3,
        config=config,
    )
    assert expected[0] != 1.0
    assert [
        observation.reward for observation in result.reward_observations
    ] == pytest.approx(expected)
    rows = [forest.plane.rows["canonical", key] for key in result.meta.sample_ids]
    slots = [tag["logical_slot"] for tag in result.meta.tags]
    assert slots == [0, 0, 1, 2]
    sample_mask = torch.tensor([row["sample_mask"].item() for row in rows])
    assert sample_mask.tolist() == [float(broken == 2), float(broken == 1), 1.0, 1.0]
    rewards = torch.tensor([row["total_reward"].item() for row in rows])
    assert rewards.tolist() == pytest.approx([expected[slot] for slot in slots])
    # The advantage stage needs one reward per rollout, failed rows included.
    build_logical_owner_batch(
        result.meta,
        prompt_ids=torch.cat([row["prompt_ids_for_adv"] for row in rows]),
        rewards=rewards,
        sample_mask=sample_mask,
        expected_group_size=3,
        live_mask=sample_mask,
        failure_scope="row",
    )


@pytest.mark.parametrize("mask_uncontinued_roots", [False, True])
def test_forest_length_penalty_counts_only_trained_rows(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Any, mask_uncontinued_roots: bool
) -> None:
    # Rollout 0 retries its first request: root A, retry A' with the same prompt,
    # then A -> B. A masked A' has no loss, so rollout 0 counts only A and B.
    forest = _forest(monkeypatch, tmp_path, root_prompt=[7, 8])
    config = LengthPenaltyConfig(
        default=LengthPenaltyParams(
            length_type="all_generated_tokens", group_total_length_penalty_coeff=0.2
        )
    )
    forest.finalizer._length_penalty_config = config
    forest.finalizer._mask_uncontinued_roots = mask_uncontinued_roots
    owners = [f"group-{index}" for index in range(3)]
    prompt = [{"role": "user", "content": "retried request"}]
    first = gym.assert_clean(forest.harness.post(owners[0], prompt))
    gym.assert_clean(forest.harness.post(owners[0], prompt))
    gym.assert_clean(
        forest.harness.post(
            owners[0],
            prompt + first["output"] + [{"role": "user", "content": "observation"}],
        )
    )
    captured = [
        list(forest.harness.manifest(owners[0]).records),
        forest.capture([None], owner=owners[1])[0],
        forest.capture([None, 0, 1], owner=owners[2])[0],
    ]
    length_input = prepare_length_penalty_input(
        {"full_result": {"reward": 1.0}}, {"agent_ref": {"name": "agent"}}, config, None
    )
    result = forest.finalizer.finalize_group(
        "group",
        owners,
        [
            {**receipt(records, terminal=records[-1]), "capture_key": owner}
            for owner, records in zip(owners, captured, strict=True)
        ],
        [1.0] * 3,
        mask_sample=[False] * 3,
        fallback_weight_version=7,
        prompt_idx=99,
        canonical_sample_ids=[f"group_g{index}" for index in range(3)],
        logical_selections=[selection(records) for records in captured],
        reward_checks=[RewardChecks(False, False, False, length_input)] * 3,
    )
    lengths = [2 if mask_uncontinued_roots else 3, 1, 3]
    expected, _ = apply_group_length_penalties_from_inputs(
        [length_input] * 3,
        [1.0] * 3,
        generated_lengths=lengths,
        low_effort=[False] * 3,
        config=config,
    )
    assert len(set(expected)) == len(set(lengths))
    assert [
        observation.reward for observation in result.reward_observations
    ] == pytest.approx(expected)
    rows = [forest.plane.rows["canonical", key] for key in result.meta.sample_ids]
    slots = [tag["logical_slot"] for tag in result.meta.tags]
    assert slots == [0, 0, 1, 2]
    # Row 1 is the retry A'; it keeps the rollout's reward either way.
    assert rows[1]["sample_mask"].item() == (0.0 if mask_uncontinued_roots else 1.0)
    assert [row["total_reward"].item() for row in rows] == pytest.approx(
        [expected[slot] for slot in slots]
    )


@pytest.mark.parametrize("length_type", ["chars", "all_generated_tokens"])
def test_forest_length_penalty_reads_each_rollouts_own_inputs(
    forest: ForestCapture, monkeypatch: pytest.MonkeyPatch, length_type: str
) -> None:
    # Rollout 0 fails, so the adjusted rollouts sit at slots 1 and 2. Each must
    # read its own saved length input (10 and 20 chars) and its own generated
    # tokens (3 and 1); rollout 0's input (30 chars) would flip the order.
    config = LengthPenaltyConfig(
        default=LengthPenaltyParams(
            length_type=length_type, group_total_length_penalty_coeff=0.2
        )
    )
    forest.finalizer._length_penalty_config = config
    owners = [f"group-{index}" for index in range(3)]
    captured = [
        forest.capture(parents, owner=owner)[0]
        for owner, parents in zip(
            owners, [[None, 0], [None, 0, 1], [None]], strict=True
        )
    ]
    finalize = forest.finalizer.finalize_rollout

    def reject(*args: Any, **kwargs: Any) -> Any:
        row = finalize(*args, **kwargs)
        if captured[0][1].model_call_id in row.model_call_ids:
            return replace(row, valid=False, rejection_reason="corrupt")
        return row

    monkeypatch.setattr(forest.finalizer, "finalize_rollout", reject)
    length_inputs = [
        prepare_length_penalty_input(
            {
                "full_result": {
                    "reward": 1.0,
                    "response": {
                        "output": [
                            {"type": "message", "content": [{"text": "x" * chars}]}
                        ]
                    },
                }
            },
            {"agent_ref": {"name": "agent"}},
            config,
            None,
        )
        for chars in (30, 10, 20)
    ]
    result = forest.finalizer.finalize_group(
        "group",
        owners,
        [
            {**receipt(records, terminal=records[-1]), "capture_key": owner}
            for owner, records in zip(owners, captured, strict=True)
        ],
        [1.0] * 3,
        mask_sample=[False] * 3,
        fallback_weight_version=7,
        prompt_idx=99,
        canonical_sample_ids=[f"group_g{index}" for index in range(3)],
        logical_selections=[selection(records) for records in captured],
        reward_checks=[
            RewardChecks(False, False, False, length_input)
            for length_input in length_inputs
        ],
    )
    expected, _ = apply_group_length_penalties_from_inputs(
        length_inputs[1:],
        [1.0, 1.0],
        generated_lengths=[3, 1],
        low_effort=[False, False],
        config=config,
    )
    assert expected[0] != expected[1]
    assert [
        observation.reward for observation in result.reward_observations
    ] == pytest.approx(expected)


@pytest.mark.parametrize("scope", ["scored_segment", "all_segments"])
def test_corrupt_row_dropped_by_the_cap_masks_the_owner_when_checked(
    forest: ForestCapture, scope: str
) -> None:
    # Calls 0-1 form the scored segment; a cap of 1 drops call 2's root.
    records, _ = forest.capture([None, 0, None])
    forest.plane.rows["staged", records[2].staging_key]["token_ids_delta"][0, -1] += 1
    forest.finalizer._reward_penalty_config = RewardPenaltyConfig(
        penalize_unwanted_tokens=True, token_ids={"unwanted": [_UNWANTED]}
    )
    forest.finalizer._forest_penalty_scope = scope
    result = forest.finalizer.finalize_group(
        "group",
        ["attempt"],
        [receipt(records, terminal=records[1])],
        [1.0],
        mask_sample=[False],
        fallback_weight_version=7,
        prompt_idx=99,
        canonical_sample_ids=["group_g0"],
        logical_selections=[replace(selection(records), max_rows_per_rollout=1)],
    )
    assert result.valid_row_count == (0 if scope == "all_segments" else 1)


@pytest.mark.parametrize("policy", ["returned_history", "all_captured"])
@pytest.mark.parametrize(
    "limit,scored,expected",
    [
        (None, 3, [1, 2, 3, 5]),
        (4, 3, [1, 2, 3, 5]),
        (8, 3, [1, 2, 3, 5]),
        (1, 3, [3]),
        (2, 3, [1, 3]),
        (3, 3, [1, 2, 3]),
        (2, 5, [1, 5]),
        (1, 0, [1]),
        (2, 0, [1, 2]),
        (1, 5, [5]),
    ],
)
def test_physical_row_cap_keeps_the_scored_row_in_plan_order(
    forest: ForestCapture,
    policy: str,
    limit: int | None,
    scored: int,
    expected: list[int],
) -> None:
    records, replies = forest.capture([None, 0, 0, 0, None, 4])
    env = _env(forest.harness)
    env._selection_policy = policy
    env._max_rows_per_rollout = limit
    output = ordinary(replies, terminal=replies[scored]["id"])
    output["reward"] = 1.0
    processed = asyncio.run(
        env._postprocess_receipt_mode({"_ng_rollout_id": "attempt"}, output)
    )
    descriptor = processed["logical_selection"]
    assert descriptor.max_rows_per_rollout == limit
    assert descriptor.response_ids == tuple(record.response_id for record in records)
    plans = forest.finalizer._plan_selected_calls(
        ["attempt"], [processed["receipt"]], [descriptor]
    )[0]
    assert [plan.selected_response_ids[-1] for plan in plans] == [
        records[index].response_id for index in expected
    ]
    request = ReassemblyRequest(
        group_id="group",
        rollout_ids=("attempt",),
        canonical_sample_ids=("group_g0",),
        receipts=(processed["receipt"],),
        rewards=(1.0,),
        fallback_weight_version=7,
        prompt_idx=99,
        mask_sample=(False,),
        logical_selections=(descriptor,),
    )
    cleanup_ids = request.cleanup_sample_ids
    result = forest.finalizer.finalize_group(
        "group",
        ["attempt"],
        [processed["receipt"]],
        [1.0],
        mask_sample=[False],
        fallback_weight_version=7,
        prompt_idx=99,
        canonical_sample_ids=["group_g0"],
        logical_selections=[descriptor],
    )
    assert result.valid_row_count == len(expected)
    assert result.metrics["finalize/segments_dropped_by_cap"] == 4 - len(expected)
    assert tuple(result.meta.sample_ids) == cleanup_ids
    assert not any(partition == "staged" for partition, _ in forest.plane.rows)
    kept_responses = {
        response for plan in plans for response in plan.selected_response_ids
    }
    assert records[scored].response_id in kept_responses
    assert_loss_once(
        forest,
        [record for record in records if record.response_id in kept_responses],
        records,
    )


@pytest.mark.parametrize("limit", [None, 1])
@pytest.mark.parametrize("parents,scored", [([None, None, 1], 2), ([None, 0, None], 1)])
def test_terminal_fallback_and_row_cap_share_a_rollout(
    forest: ForestCapture,
    limit: int | None,
    parents: list[int | None],
    scored: int,
) -> None:
    records, _ = forest.capture(parents)
    env = _env(forest.harness)
    env._selection_policy = "all_captured"
    env._max_rows_per_rollout = limit
    output = {
        "reward": 1.0,
        "response": {"id": "unmatched-response", "output": []},
    }
    processed = asyncio.run(
        env._postprocess_receipt_mode({"_ng_rollout_id": "attempt"}, output)
    )
    owner_receipt = processed["receipt"]
    assert not owner_receipt["capture_poisoned"]
    assert owner_receipt["terminal_selection"] == "heuristic"
    assert owner_receipt["terminal_model_call_id"] == records[scored].model_call_id
    descriptor = processed["logical_selection"]
    assert descriptor.response_ids == tuple(record.response_id for record in records)
    uncapped = forest.finalizer._plan_selected_calls(
        ["attempt"],
        [owner_receipt],
        [replace(descriptor, max_rows_per_rollout=None)],
    )[0]
    assert len(uncapped) == 2
    plans = forest.finalizer._plan_selected_calls(
        ["attempt"], [owner_receipt], [descriptor]
    )[0]
    assert len(plans) == (2 if limit is None else 1)
    retained = {
        response_id for plan in plans for response_id in plan.selected_response_ids
    }
    assert records[scored].response_id in retained
    finalized = forest.finalizer.finalize_group(
        "group",
        ["attempt"],
        [owner_receipt],
        [1.0],
        mask_sample=[False],
        fallback_weight_version=7,
        prompt_idx=99,
        canonical_sample_ids=["group_g0"],
        logical_selections=[descriptor],
    )
    assert finalized.valid_row_count == len(plans)
    assert finalized.metrics["finalize/segments_dropped_by_cap"] == 2 - len(plans)
    assert_loss_once(
        forest,
        [record for record in records if record.response_id in retained],
        records,
    )


@pytest.mark.parametrize("scope", ["scored_segment", "all_segments"])
def test_owner_reward_penalty_reaches_reinforce_pp_after_step_padding(
    forest: ForestCapture, scope: str
) -> None:
    from nemo_rl.algorithms.async_utils.replay_buffer import DataPlaneCheckpointBarrier
    from nemo_rl.algorithms.forest_utils.utils import pad_forest_step_rows
    from tests.unit.single_controller.test_logical_advantage import (
        _controller,
        _forest_reinforce_pp_settings,
    )

    # The first owner's second (unscored) root emits token 1002. Only
    # all_segments should change its reward from 3 to 0, below its sibling's 1.
    owners = ["attempt", "filtered", "healthy"]
    records = [
        forest.capture(parents, owner=owner)[0]
        for owner, parents in zip(owners, ([None, None], [None], [None]), strict=True)
    ]
    forest.finalizer._reward_penalty_config = RewardPenaltyConfig(
        penalize_unwanted_tokens=True, token_ids={"unwanted": [1002]}
    )
    forest.finalizer._forest_penalty_scope = scope
    result = forest.finalizer.finalize_group(
        "group",
        owners,
        [
            {**receipt(calls, terminal=calls[0]), "capture_key": owner}
            for owner, calls in zip(owners, records, strict=True)
        ],
        [3.0, 2.0, 1.0],
        mask_sample=[False, True, False],
        fallback_weight_version=7,
        prompt_idx=99,
        canonical_sample_ids=[f"group_g{i}" for i in range(len(owners))],
        logical_selections=[selection(calls) for calls in records],
    )
    penalized = scope == "all_segments"
    assert result.metrics["finalize/penalty_count/unwanted_token"] == int(penalized)
    assert result.meta is not None and result.meta.size == 4
    padded, pads = asyncio.run(
        pad_forest_step_rows(forest.plane, DataPlaneCheckpointBarrier(), result.meta, 6)
    )
    assert pads is not None and pads.size == 2
    data = forest.plane.get_samples(
        sample_ids=padded.sample_ids,
        partition_id=padded.partition_id,
        select_fields=padded.fields,
    )
    grpo, loss = _forest_reinforce_pp_settings()
    ctrl = _controller(padded, data, grpo=grpo, loss=loss)
    _, valid = asyncio.run(ctrl._advantage_stage(padded))
    assert valid

    # Two eligible tokens from the first owner, one from the last. The two
    # copies of that last live token and the filtered owner's token have no
    # whitening weight. Switching penalty scope must reverse both advantages.
    sign = -1 if penalized else 1
    expected = {0: sign * 2**-0.5, 1: 0.0, 2: -sign * 2**0.5, None: 0.0}
    for row, tag in enumerate(padded.tags):
        slot = tag["logical_slot"]
        assert data["sample_mask"][row].item() == (slot in (0, 2))
        adv = data["advantages"][row]
        torch.testing.assert_close(adv, torch.full_like(adv, expected[slot]))
    partial = ctrl._step_log_dict["reward_partials"][0]
    assert partial.weight == 2 and partial.weighted_total == (1 if penalized else 4)


def test_publication_identity_drift_preserves_staging(forest, monkeypatch):
    records, _ = forest.capture([None, 0, None])
    original = forest.finalizer._finalize_logical_rows

    def corrupt_ids(*args, **kwargs):
        prepared = original(*args, **kwargs)
        prepared.rows[0] = replace(prepared.rows[0], rollout_id="wrong")
        return prepared

    monkeypatch.setattr(forest.finalizer, "_finalize_logical_rows", corrupt_ids)
    before = set(forest.plane.rows)
    with pytest.raises(ValueError, match="publication IDs differ"):
        publish(forest, records, records)
    assert set(forest.plane.rows) == before


@pytest.mark.parametrize(
    "parents,omitted",
    [
        ([None, 0, 1, None, 3, 4], None),
        ([None, 0, 0, None, 3], None),
        ([None, 0, 0, None, 3], 1),
    ],
)
@pytest.mark.parametrize("masked", [False, True])
def test_capture_lengths_count_unique_generations(
    forest: ForestCapture, parents: list[int | None], omitted: int | None, masked: bool
) -> None:
    records, _ = forest.capture(parents)
    selected = [record for index, record in enumerate(records) if index != omitted]
    result = forest.finalizer.finalize_group(
        "group",
        ["attempt"],
        [receipt(records, terminal=records[-1])],
        [1.0],
        mask_sample=[masked],
        fallback_weight_version=7,
        prompt_idx=0,
        canonical_sample_ids=["group_g0"],
        logical_selections=[selection(selected)],
        reward_log_contexts=[RewardLogContext("agent", None)],
    )
    assert result.meta is not None
    assert ROLLOUT_METRICS not in result.meta.extra_info
    metrics = result.token_metrics
    # This harness generates exactly one token per model call. Contexts and
    # duplicated ancestors in sibling rows must not change that population.
    assert metrics["gen_tokens_per_sample/histogram"] == [len(selected)]
    assert metrics["agent/gen_tokens_per_sample/mean"] == len(selected)
    assert metrics["max_gen_tokens_per_turn/max"] == 1
    assert metrics["total_tokens_per_sample/max"] == max(r.cum_len for r in selected)
    assert result.canonical_output_tokens == len(selected)


def _publish_with_broken_segment(forest, monkeypatch, *, broken: int):
    """Two roots, scored first; the finalizer rejects the segment holding ``broken``."""
    records, _ = forest.capture([None, 0, None])
    finalize = forest.finalizer.finalize_rollout

    def reject_one(*args: Any, **kwargs: Any) -> Any:
        row = finalize(*args, **kwargs)
        if records[broken].model_call_id in row.model_call_ids:
            return replace(row, valid=False, rejection_reason="corrupt")
        return row

    monkeypatch.setattr(forest.finalizer, "finalize_rollout", reject_one)
    return forest.finalizer.finalize_group(
        "group",
        ["attempt"],
        [receipt(records, terminal=records[1])],
        [1.0],
        mask_sample=[False],
        fallback_weight_version=7,
        prompt_idx=99,
        canonical_sample_ids=["group_g0"],
        logical_selections=[selection(records)],
    )


@pytest.mark.parametrize("scope", ["owner", "row"])
@pytest.mark.parametrize("broken", [1, 2])
def test_owner_failure_scope(forest, monkeypatch, scope, broken):
    forest.finalizer._owner_failure_scope = scope
    result = _publish_with_broken_segment(forest, monkeypatch, broken=broken)
    # Row scope keeps the owner unless the scored segment broke.
    owner_kept = scope == "row" and broken == 2
    assert result.valid_row_count == (1 if owner_kept else 0)
    assert len(result.reward_observations) == int(owner_kept)
    if not owner_kept:
        # The group's only owner failed, so the group is dropped.
        assert result.meta is None
        return
    rows = [forest.plane.rows["canonical", key] for key in result.meta.sample_ids]
    assert [row["sample_mask"].item() for row in rows] == [1.0, 0.0]
    # The masked segment still shares its owner's reward.
    assert [row["total_reward"].item() for row in rows] == [1.0, 1.0]


@pytest.mark.parametrize("scope", ["owner", "row"])
@pytest.mark.parametrize("cap", [None, 1])
@pytest.mark.parametrize("broken", [False, True])
def test_capped_segment_verification_and_penalties(
    forest, monkeypatch, scope, cap, broken
):
    records, _ = forest.capture([None, 0, None])
    forest.finalizer._owner_failure_scope = scope
    forest.finalizer._forest_penalty_scope = "all_segments"
    forest.finalizer._reward_penalty_config = RewardPenaltyConfig(
        penalize_unwanted_tokens=True, token_ids={"unwanted": [_UNWANTED]}
    )
    finalize = forest.finalizer.finalize_rollout

    def rejected_penalty(*args: Any, **kwargs: Any) -> Any:
        row = finalize(*args, **kwargs)
        if records[2].model_call_id in row.model_call_ids:
            return replace(
                row,
                valid=not broken,
                rejection_reason="corrupt" if broken else None,
                penalty_counts={"unwanted_tokens": 1},
            )
        return row

    monkeypatch.setattr(forest.finalizer, "finalize_rollout", rejected_penalty)
    result = forest.finalizer.finalize_group(
        "group",
        ["attempt"],
        [receipt(records, terminal=records[1])],
        [1.0],
        mask_sample=[False],
        fallback_weight_version=7,
        prompt_idx=99,
        canonical_sample_ids=["group_g0"],
        logical_selections=[replace(selection(records), max_rows_per_rollout=cap)],
    )
    if scope == "owner" and broken:
        assert result.meta is None
    else:
        assert result.meta is not None
        if scope == "row" and broken:
            scored = forest.plane.rows["canonical", result.meta.sample_ids[0]]
            assert scored["sample_mask"].item() == 1.0
        assert [observation.reward for observation in result.reward_observations] == [
            1.0 if broken else 0.0
        ]


def test_reward_observations_survive_invalid_first_segment(forest, monkeypatch):
    records, _ = forest.capture([None, 0, None])
    records[1] = records[1].model_copy(
        update={"finish_reason": "length", "response_status": "incomplete"}
    )
    forest.finalizer._owner_failure_scope = "row"
    finalize = forest.finalizer.finalize_rollout

    def reject_first_path(*args: Any, **kwargs: Any) -> Any:
        row = finalize(*args, **kwargs)
        if records[1].model_call_id in row.model_call_ids:
            return replace(row, valid=False, rejection_reason="corrupt")
        return row

    monkeypatch.setattr(forest.finalizer, "finalize_rollout", reject_first_path)
    result = publish(forest, records, records)
    assert result.meta is not None
    assert result.valid_row_count == 1
    assert [observation.reward for observation in result.reward_observations] == [1.0]
    assert result.reward_truncated == [True]
    assert result.metrics["finalize/truncated_count"] == 1
    rows = [forest.plane.rows["canonical", key] for key in result.meta.sample_ids]
    assert [row["sample_mask"].item() for row in rows] == [0.0, 1.0]


@pytest.mark.parametrize("scope", ["owner", "row"])
@pytest.mark.parametrize("reason", ["length", "max_tokens", "max_output_tokens"])
def test_length_stops_are_per_path_but_metrics_are_per_owner(forest, scope, reason):
    records, _ = forest.capture([None, 0, None])
    records[2] = records[2].model_copy(
        update={"finish_reason": reason, "response_status": "incomplete"}
    )
    forest.finalizer._owner_failure_scope = scope
    result = forest.finalizer.finalize_group(
        "group",
        ["attempt"],
        [receipt(records, terminal=records[1])],
        [1.0],
        mask_sample=[False],
        fallback_weight_version=7,
        prompt_idx=99,
        canonical_sample_ids=["group_g0"],
        logical_selections=[selection(records)],
    )
    assert result.meta is not None
    assert result.valid_row_count == 2
    rows = [forest.plane.rows["canonical", key] for key in result.meta.sample_ids]
    assert [row["truncated"].item() for row in rows] == (
        [False, True] if scope == "row" else [True, True]
    )
    assert result.reward_truncated == [True]
    assert result.metrics["finalize/truncated_count"] == 1


@pytest.mark.parametrize("scope", ["owner", "row"])
def test_aggregate_truncation_does_not_override_path_flags(forest, scope):
    records, _ = forest.capture([None, 0, None])
    forest.finalizer._owner_failure_scope = scope
    result = forest.finalizer.finalize_group(
        "group",
        ["attempt"],
        [receipt(records, terminal=records[1])],
        [1.0],
        mask_sample=[False],
        fallback_weight_version=7,
        prompt_idx=99,
        canonical_sample_ids=["group_g0"],
        logical_selections=[replace(selection(records), truncated=True)],
    )
    assert result.meta is not None
    rows = [forest.plane.rows["canonical", key] for key in result.meta.sample_ids]
    assert [row["truncated"].item() for row in rows] == [scope == "owner"] * 2
    assert result.reward_truncated == [True]
    assert result.metrics["finalize/truncated_count"] == 1


def test_uncontinued_root_rows_mask_only_uncontinued_duplicates():
    from nemo_rl.experience.rollout_reassembler import (
        FinalizedRollout,
        _uncontinued_root_rows,
    )

    def row(prompt, calls):
        return FinalizedRollout(
            rollout_id="r",
            valid=True,
            rejection_reason=None,
            token_ids=[*prompt, 99],
            token_mask=[0.0] * len(prompt) + [1.0],
            logprobs=[0.0] * (len(prompt) + 1),
            prompt_len=len(prompt),
            reward=1.0,
            staging_keys=[],
            model_call_ids=tuple(calls),
        )

    rows = [
        row([1, 2], ["scored"]),  # Scored single call: continued by definition.
        row([1, 2], ["retry"]),  # Same prompt, never continued: masked.
        row([3], ["a", "b"]),  # Continued subagent.
        row([3], ["c"]),  # Its abandoned first attempt: masked.
        row([4], ["d"]),  # A genuine single-call subagent: kept.
        row([5], ["e"]),  # Duplicates without a continued member: kept.
        row([5], ["f"]),
    ]
    assert _uncontinued_root_rows(rows, [True] * len(rows), "scored") == {1, 3}
    # An already-failed row neither masks nor gets masked.
    assert _uncontinued_root_rows(rows, [True, False, *[True] * 5], "scored") == {3}


@pytest.mark.parametrize("mask_uncontinued_roots", [False, True])
@pytest.mark.parametrize("cap", [None, 1])
def test_uncontinued_root_is_masked_and_skips_all_segments_penalties(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Any,
    mask_uncontinued_roots: bool,
    cap: int | None,
) -> None:
    # Root A is retried as A' with the same prompt; the session continues A -> B.
    # Only the abandoned retry A' (the second completion) emits an unwanted token.
    # The fake engine mints distinct root prompt tokens unless root_prompt is set.
    forest = _forest(monkeypatch, tmp_path, root_prompt=[7, 8])
    complete = gym.RolloutTokenCapture.complete_call
    completed: list[None] = []

    def tagged_completion(capture: Any, active: Any, **kwargs: Any) -> Any:
        completed.append(None)
        if len(completed) == 2:
            kwargs["generated_token_ids"] = [_UNWANTED] * len(
                kwargs["generated_token_ids"]
            )
        return complete(capture, active, **kwargs)

    monkeypatch.setattr(gym.RolloutTokenCapture, "complete_call", tagged_completion)
    prompt = [{"role": "user", "content": "retried request"}]
    first = gym.assert_clean(forest.harness.post("attempt", prompt))
    gym.assert_clean(forest.harness.post("attempt", prompt))
    gym.assert_clean(
        forest.harness.post(
            "attempt",
            prompt + first["output"] + [{"role": "user", "content": "observation"}],
        )
    )
    records = list(forest.harness.manifest("attempt").records)
    assert [r.parent_call_id for r in records] == [None, None, records[0].model_call_id]
    forest.finalizer._reward_penalty_config = RewardPenaltyConfig(
        penalize_unwanted_tokens=True, token_ids={"unwanted": [_UNWANTED]}
    )
    forest.finalizer._forest_penalty_scope = "all_segments"
    forest.finalizer._mask_uncontinued_roots = mask_uncontinued_roots
    original = forest.finalizer.finalize_rollout(
        "attempt",
        receipt([records[1]], terminal=records[1]),
        reward=1.0,
        forest_training=True,
    )
    result = forest.finalizer.finalize_group(
        "group",
        ["attempt"],
        [receipt(records, terminal=records[2])],
        [1.0],
        mask_sample=[False],
        fallback_weight_version=7,
        prompt_idx=99,
        canonical_sample_ids=["group_g0"],
        logical_selections=[replace(selection(records), max_rows_per_rollout=cap)],
    )
    # A masked retry neither trains nor zeroes the owner's reward.
    assert result.valid_row_count == (2 if cap is None else 1)
    assert [obs.reward for obs in result.reward_observations] == [
        1.0 if mask_uncontinued_roots else 0.0
    ]
    assert result.meta is not None
    rows = [forest.plane.rows["canonical", key] for key in result.meta.sample_ids]
    if cap is None:
        abandoned = rows[1]
        length = len(original.token_ids)
        assert abandoned["input_ids"][0, :length].tolist() == original.token_ids
        assert abandoned["token_mask"][0, :length].tolist() == original.token_mask
        torch.testing.assert_close(
            abandoned["generation_logprobs"][0, :length],
            torch.tensor(original.logprobs),
        )
        assert abandoned["sample_mask"].item() == (
            0.0 if mask_uncontinued_roots else 1.0
        )
        assert not abandoned["is_placeholder"].item()


def test_forest_rows_take_their_rollouts_infra_failure_flag(forest):
    # Under exclude_infra, every segment row of a flagged rollout gets a
    # sample_mask of 0; the rate counts rollouts, not rows.
    receipts, selections = [], []
    for owner, roots in (("group_g0", [None]), ("group_g1", [None, None])):
        # g1 has two segment rows and g0 one, so a per-row rate (2/3) would
        # differ from the per-rollout rate (1/2) this test checks.
        records, _ = forest.capture(roots, owner=owner)
        owner_receipt = receipt(records, terminal=records[-1])
        owner_receipt["capture_key"] = owner
        receipts.append(owner_receipt)
        selections.append(selection(records))
    result = forest.finalizer.finalize_group(
        "group",
        ["group_g0", "group_g1"],
        receipts,
        [1.0, 0.0],
        mask_sample=[False, True],
        fallback_weight_version=7,
        prompt_idx=99,
        canonical_sample_ids=["group_g0", "group_g1"],
        logical_selections=selections,
        infra_failure=[False, True],
    )
    assert result.metrics["infra_failure_sample_rate"] == 0.5
    assert result.reward_infra_failure == [False, True]
    assert [tag["logical_slot"] for tag in result.meta.tags] == [0, 1, 1]
    sample_mask = [
        forest.plane.rows["canonical", sample_id]["sample_mask"].item()
        for sample_id in result.meta.sample_ids
    ]
    assert sample_mask == [1.0, 0.0, 0.0]
