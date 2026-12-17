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

from __future__ import annotations

import asyncio
import copy
import dataclasses
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any, TypeVar

import pytest
import torch
from torchdata.stateful_dataloader import StatefulDataLoader

from nemo_rl.algorithms.async_utils.replay_buffer import (
    DataPlaneCheckpointBarrier,
    DataPlaneMutationCut,
)
from nemo_rl.algorithms.single_controller_utils.config import RolloutRecoveryConfig
from nemo_rl.data.interfaces import DatumSpec
from nemo_rl.environments.gym_checkpoint_adapter import GymCheckpointEpisode
from nemo_rl.experience import rollout_reassembler
from nemo_rl.experience.rollout_reassembler import ActionOutputFlags, RolloutSelection
from nemo_rl.experience.rollout_recovery import (
    _ATTEMPT_STATE_FIELDS,
    _ATTEMPT_STATE_KEYS,
    _GROUP_STATE_FIELDS,
    _PROMPT_REF_STATE_FIELDS,
    _SIBLING_STATE_FIELDS,
    ROLLOUT_RECOVERY_SCHEMA_VERSION,
    PromptGroupPhase,
    PromptGroupRecoveryRecord,
    PromptGroupStatus,
    PromptRef,
    RecoveryGranularity,
    RecoveryTargetLevel,
    RolloutAttemptRecord,
    RolloutAttemptStatus,
    RolloutRecoveryLedger,
    RolloutSiblingRecord,
    SiblingSealResult,
    _attempt_staging_keys,
    _capture_staging_key,
    _receipt_staging_keys,
    _selection_from_state,
    build_rollout_recovery_state,
    parse_rollout_recovery_state,
)

_T = TypeVar("_T")


def test_selection_restore_preserves_new_defaulted_fields(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    selection_type = dataclasses.make_dataclass(
        "ExtendedSelection",
        [("extra_state", int, dataclasses.field(default=0))],
        bases=(RolloutSelection,),
        frozen=True,
    )
    monkeypatch.setattr(rollout_reassembler, "RolloutSelection", selection_type)
    selection = selection_type(
        ("response0",), (ActionOutputFlags(False, False),), extra_state=7
    )
    assert _selection_from_state(dataclasses.asdict(selection)) == selection


@pytest.mark.parametrize("limit", [None, 1, 3])
def test_selection_restore_preserves_physical_row_cap(limit: int | None) -> None:
    selection = RolloutSelection(
        ("response0",), (ActionOutputFlags(False, False),), max_rows_per_rollout=limit
    )
    assert _selection_from_state(dataclasses.asdict(selection)) == selection


@pytest.mark.nemo_gym
@pytest.mark.parametrize("version", [7, 8, 9, 10])
def test_forest_recovery_upgrades_uncapped_selection(version: int) -> None:
    state = _relabelled(_forest_sealed_ledger().state_dict(), version)
    attempt = state["groups"][0]["siblings"][0]["attempts"][0]
    descriptor = attempt["logical_selection"]
    del descriptor["max_rows_per_rollout"]
    restored = RolloutRecoveryLedger.from_state_dict(state)
    selection = restored.get_group("g7").siblings[0].current_attempt.logical_selection
    assert selection is not None
    assert selection.max_rows_per_rollout is None


@pytest.mark.nemo_gym
def test_forest_recovery_requires_saved_row_cap() -> None:
    state = _forest_sealed_ledger().state_dict()
    descriptor = state["groups"][0]["siblings"][0]["attempts"][0]["logical_selection"]
    del descriptor["max_rows_per_rollout"]
    with pytest.raises(ValueError, match="every descriptor field"):
        RolloutRecoveryLedger.from_state_dict(state)


def _forest_sealed_ledger() -> RolloutRecoveryLedger:
    from nemo_rl.experience.reward_penalties import RewardChecks, RewardLogContext

    ledger = RolloutRecoveryLedger()
    group = _reserve(
        ledger,
        group_id="g7",
        prompt_id="7",
        prompt_payload=_prompt(),
        expected_generations=2,
        target_step=7,
        start_weight_version=6,
    )
    _mutate(lambda cut: ledger.mark_group_dispatched(cut, "g7"))
    owner = group.gate_rollout_id(0)
    _mutate(
        lambda cut: ledger.mark_sibling_sealed(
            cut,
            "g7",
            generation_index=0,
            gate_rollout_id=owner,
            receipt={
                "capture_key": owner,
                "manifest": [
                    {"model_call_id": f"call{i}", "staging_key": f"{owner}/call{i}"}
                    for i in range(3)
                ],
                "attempted_call_ids": ["call0", "call1", "call2", "failed"],
            },
            reward=0.5,
            mask_sample=True,
            reward_checks=RewardChecks(False, True, False),
            reward_log_context=RewardLogContext("agent", '{"answer":"empty"}'),
            logical_selection=RolloutSelection(
                ("response0", "response2"),
                (ActionOutputFlags(True, False), ActionOutputFlags(False, True)),
                truncated=True,
            ),
        )
    )
    return ledger


@pytest.fixture
def partially_sealed_ledger() -> RolloutRecoveryLedger:
    ledger = RolloutRecoveryLedger()
    group = _reserve(
        ledger,
        group_id="g7",
        prompt_id="7",
        prompt_payload=_prompt(),
        expected_generations=2,
        target_step=7,
        start_weight_version=6,
    )
    _mutate(lambda cut: ledger.mark_group_dispatched(cut, "g7"))
    owner = group.gate_rollout_id(0)
    _mutate(
        lambda cut: ledger.mark_sibling_sealed(
            cut,
            "g7",
            generation_index=0,
            gate_rollout_id=owner,
            receipt={
                "capture_key": owner,
                "manifest": [{"staging_key": f"{owner}/call"}],
            },
            reward=0.5,
            mask_sample=False,
            resolved_agent_name="agent",
            attribution_key="dataset:train",
        )
    )
    return ledger


def test_narrow_identity_and_routing_reads_do_not_copy_siblings(
    monkeypatch: pytest.MonkeyPatch,
    partially_sealed_ledger: RolloutRecoveryLedger,
) -> None:
    ledger = partially_sealed_ledger
    group = ledger.get_group("g7")

    def unexpected_copy(record: PromptGroupRecoveryRecord) -> None:
        pytest.fail("identity/routing lookup copied the sibling group")

    monkeypatch.setattr(ledger, "_copy_group", unexpected_copy)
    assert ledger.current_gate_rollout_id("g7", 0) == group.gate_rollout_id(0)
    assert ledger.finalization_routing("g7") == (
        group.resolved_agent_name,
        group.attribution_key,
    )
    for index in (-1, 2):
        with pytest.raises(ValueError, match="outside group"):
            ledger.current_gate_rollout_id("g7", index)
    with pytest.raises(ValueError, match="unknown recovery group_id"):
        ledger.current_gate_rollout_id("missing", 0)
    with pytest.raises(ValueError, match="unknown recovery group_id"):
        ledger.finalization_routing("missing")


def test_narrow_identity_read_follows_replaced_dispatch(
    partially_sealed_ledger: RolloutRecoveryLedger,
) -> None:
    ledger = partially_sealed_ledger
    sealed = ledger.current_gate_rollout_id("g7", 0)
    dropped = ledger.current_gate_rollout_id("g7", 1)
    _mutate(
        lambda cut: ledger.replace_dropped_dispatch(cut, "g7", generation_indices=[1])
    )
    assert ledger.current_gate_rollout_id("g7", 0) == sealed
    assert ledger.current_gate_rollout_id("g7", 1) != dropped
    assert ledger.current_gate_rollout_id("g7", 1) == ledger.get_group(
        "g7"
    ).gate_rollout_id(1)


@pytest.mark.nemo_gym
def test_forest_recovery_disk_round_trip_retains_completed_evidence(
    tmp_path: Path,
) -> None:
    ledger = _forest_sealed_ledger()
    state = ledger.state_dict()
    path = tmp_path / "recovery.pt"
    torch.save(state, path)
    restored = RolloutRecoveryLedger.from_state_dict(
        torch.load(path, weights_only=True)
    )
    _bind(restored, "g7", _prompt())
    assert restored.state_dict() == state
    owner = ledger.get_group("g7").gate_rollout_id(0)
    # Unselected and failed calls remain cleanup-owned, but aren't selected for loss.
    assert restored.expected_staging_keys() == {
        f"{owner}/{call}" for call in ("call0", "call1", "call2", "failed")
    }
    before = ledger.get_group("g7").siblings[0].current_attempt
    _mutate(lambda cut: restored.prepare_for_restart(cut))
    retried = _mutate(lambda cut: restored.prepare_incomplete_retry(cut, "g7"))
    assert retried.siblings[0].current_attempt == before
    assert (
        retried.siblings[1].current_attempt.attempt_id
        != ledger.get_group("g7").siblings[1].current_attempt.attempt_id
    )
    assert retried.siblings[1].current_attempt.logical_selection is None


@pytest.mark.parametrize("pending", [False, True])
@pytest.mark.nemo_gym
def test_masked_forest_sibling_round_trip_preserves_pending_custody(
    tmp_path: Path, pending: bool
) -> None:
    ledger = _forest_sealed_ledger()
    owner = ledger.get_group("g7").gate_rollout_id(1)
    receipt = {
        "capture_key": owner,
        "manifest": [{"model_call_id": "done", "staging_key": f"{owner}/done"}],
        "attempted_call_ids": ["done", "failed"],
        "pending_call_ids": ["failed"] if pending else [],
        "capture_poisoned": True,
        "failure_reason": "capture_incomplete",
    }
    _mutate(
        lambda cut: ledger.mark_sibling_sealed(
            cut,
            "g7",
            generation_index=1,
            gate_rollout_id=owner,
            receipt=receipt,
            reward=0.0,
            mask_sample=True,
            logical_selection=RolloutSelection((), ()),
        )
    )
    state = ledger.state_dict()
    path = tmp_path / "masked-recovery.pt"
    torch.save(state, path)
    restored = RolloutRecoveryLedger.from_state_dict(
        torch.load(path, weights_only=True)
    )
    _bind(restored, "g7", _prompt())
    assert restored.state_dict() == state
    _mutate(lambda cut: restored.prepare_for_restart(cut))
    group = restored.get_group("g7")
    assert group.status is PromptGroupStatus.READY_TO_FINALIZE
    assert group.siblings == ledger.get_group("g7").siblings
    assert group.siblings[1].current_attempt.receipt == receipt
    assert group.siblings[1].current_attempt.logical_selection == RolloutSelection(
        (), ()
    )
    assert f"{owner}/done" in restored.expected_staging_keys(required_only=True)
    assert (f"{owner}/failed" in restored.expected_staging_keys()) is not pending
    assert f"{owner}/failed" not in restored.expected_staging_keys(required_only=True)


@pytest.mark.nemo_gym
def test_empty_forest_selection_requires_poisoned_receipt_on_seal_and_restore() -> None:
    ledger = _forest_sealed_ledger()
    group = ledger.get_group("g7")
    owner = group.gate_rollout_id(1)
    state = ledger.state_dict()
    with pytest.raises(
        ValueError, match="Empty Forest selection requires poisoned capture"
    ):
        _mutate(
            lambda cut: ledger.mark_sibling_sealed(
                cut,
                "g7",
                generation_index=1,
                gate_rollout_id=owner,
                receipt={"capture_key": owner, "manifest": []},
                reward=1.0,
                mask_sample=False,
                logical_selection=RolloutSelection((), ()),
            )
        )
    assert ledger.state_dict() == state
    saved = state["groups"][0]["siblings"][0]["attempts"][0]
    saved["logical_selection"] = dataclasses.asdict(RolloutSelection((), ()))
    with pytest.raises(
        ValueError, match="Empty Forest selection requires poisoned capture"
    ):
        RolloutRecoveryLedger.from_state_dict(state)


@pytest.mark.parametrize(
    "damage",
    [
        "missing_field",
        "foreign_receipt",
        "foreign_staging",
        "wrong_call",
        "missing_call",
        "staging",
        "duplicate",
        "unsealed",
        "unknown_field",
        "missing_descriptor_field",
        "tensor",
        "flags",
        "duplicate_selection",
        "pending",
    ],
)
@pytest.mark.nemo_gym
def test_forest_recovery_rejects_malformed_saved_ownership(damage: str) -> None:
    state = _forest_sealed_ledger().state_dict()
    attempt = state["groups"][0]["siblings"][0]["attempts"][0]
    selection, receipt = attempt["logical_selection"], attempt["receipt"]
    if damage == "missing_field":
        del attempt["logical_selection"]
    elif damage == "foreign_receipt":
        receipt["capture_key"] = "foreign"
    elif damage in {"foreign_staging", "wrong_call", "missing_call"}:
        entry = receipt["manifest"][0]
        if damage == "foreign_staging":
            entry["staging_key"] = "foreign/call0"
        elif damage == "wrong_call":
            entry["model_call_id"] = "other"
        else:
            del entry["model_call_id"]
        attempt["staging_keys"][0] = entry["staging_key"]
    elif damage == "staging":
        attempt["staging_keys"] = []
    elif damage == "duplicate":
        receipt["manifest"].append(dict(receipt["manifest"][0]))
    elif damage == "unsealed":
        attempt["status"] = "abandoned"
    elif damage == "missing_descriptor_field":
        del selection["action_flags"]
    elif damage == "tensor":
        selection["truncated"] = torch.tensor(True)
    elif damage == "flags":
        selection["action_flags"][0]["invalid_tool_call"] = 1
    elif damage == "duplicate_selection":
        selection["response_ids"] = ("response0", "response0")
    elif damage == "pending":
        receipt["pending_call_ids"] = ["inflight"]
    else:
        selection["unknown"] = 1
    with pytest.raises((ValueError, TypeError)):
        RolloutRecoveryLedger.from_state_dict(state)


def _continued_forest_state(
    carried_owner: Callable[[str], str] = lambda first_owner: first_owner,
    *,
    attempt: int = 1,
    stamped: bool = True,
) -> dict[str, Any]:
    """A sealed Forest attempt a turn restore continued as ``-a<attempt>``.

    ``call0`` was captured before the first restore, so it stays under the key
    ``carried_owner`` builds from attempt 0's key. At ``attempt=2``, ``call1``
    was captured by ``-a1`` and stays under that key.
    """
    state = _forest_sealed_ledger().state_dict()
    attempt_state = state["groups"][0]["siblings"][0]["attempts"][0]
    receipt = attempt_state["receipt"]
    first_owner = receipt["capture_key"]
    owner = f"{first_owner}-a{attempt}"
    attempt_state["gym_instance_id"] = "nemo_gym/replica-0"
    attempt_state["gym_attempt"] = attempt
    receipt["capture_key"] = owner
    carried = {"call0": carried_owner(first_owner)}
    if attempt == 2:
        carried["call1"] = f"{first_owner}-a1"
    for entry in receipt["manifest"]:
        source = carried.get(entry["model_call_id"], owner)
        entry["staging_key"] = f"{source}/{entry['model_call_id']}"
        if stamped and source != owner:
            entry["source_capture_key"] = source
    attempt_state["staging_keys"] = _receipt_staging_keys(receipt)
    return state


@pytest.mark.parametrize("attempt", [1, 2])
@pytest.mark.nemo_gym
def test_continued_forest_attempt_keeps_calls_captured_before_the_restore(
    attempt: int,
) -> None:
    state = _continued_forest_state(attempt=attempt)
    ledger = RolloutRecoveryLedger.from_state_dict(state)

    keys = ledger.get_group("g7").siblings[0].current_attempt.staging_keys
    assert keys[0].endswith("/call0")
    assert "-a" not in keys[0]
    if attempt == 2:
        assert keys[1].endswith("-a1/call1")


@pytest.mark.parametrize("call0", ["later_attempt", "other_rollout", "unstamped"])
@pytest.mark.nemo_gym
def test_continued_forest_attempt_rejects_rows_it_cannot_own(call0: str) -> None:
    if call0 == "unstamped":
        state = _continued_forest_state(stamped=False)
    elif call0 == "later_attempt":
        state = _continued_forest_state(lambda first_owner: f"{first_owner}-a2")
    else:
        state = _continued_forest_state(lambda _: "g8_g0_aother")
    with pytest.raises(ValueError, match="foreign staging ownership"):
        RolloutRecoveryLedger.from_state_dict(state)


@pytest.mark.parametrize("schema", [2, 3, 4])
def test_legacy_ordinary_recovery_still_loads(schema: int) -> None:
    ledger = RolloutRecoveryLedger()
    _reserve(
        ledger,
        group_id="g7",
        prompt_id="7",
        prompt_payload=_prompt(),
        expected_generations=1,
        target_step=7,
        start_weight_version=6,
    )
    state = _pre_turn_recovery_state(ledger.state_dict(), schema)
    attempt = state["groups"][0]["siblings"][0]["attempts"][0]
    del attempt["logical_selection"]
    restored = RolloutRecoveryLedger.from_state_dict(state)
    assert (
        restored.get_group("g7").siblings[0].current_attempt.logical_selection is None
    )


@pytest.mark.nemo_gym
def test_obsolete_cc_snapshot_has_explicit_error() -> None:
    state = _pre_turn_recovery_state(_forest_sealed_ledger().state_dict(), 3)
    for sibling in state["groups"][0]["siblings"]:
        for attempt in sibling["attempts"]:
            attempt["logical_segments"] = (
                [{}] if attempt.pop("logical_selection") else None
            )
    with pytest.raises(ValueError, match="unknown fields"):
        RolloutRecoveryLedger.from_state_dict(state)


def _mutate(callback: Callable[[DataPlaneMutationCut], _T]) -> _T:
    async def apply() -> _T:
        async with DataPlaneCheckpointBarrier().mutation() as cut:
            return callback(cut)

    return asyncio.run(apply())


def _reserve(ledger: RolloutRecoveryLedger, **kwargs: Any):
    return _mutate(lambda cut: ledger.reserve_group(cut, **kwargs))


def _load(ledger: RolloutRecoveryLedger, state) -> None:
    _mutate(lambda cut: ledger.load_state_dict(cut, state))


def _mark(ledger: RolloutRecoveryLedger, group_id: str, **kwargs: Any) -> None:
    _mutate(lambda cut: ledger.mark_group_admitted(cut, group_id, **kwargs))


def _bind(ledger: RolloutRecoveryLedger, group_id: str, prompt: DatumSpec) -> None:
    _mutate(lambda cut: ledger.bind_runtime_prompt(cut, group_id, prompt))


def _prompt(idx: int = 7) -> DatumSpec:
    return {
        "idx": idx,
        "message_log": [{"role": "user", "content": f"prompt {idx}"}],
        "length": 1,
        "extra_env_info": None,
        "loss_multiplier": 1.0,
    }


def _single_prompt_batch(batch: list[DatumSpec]) -> DatumSpec:
    assert len(batch) == 1
    return batch[0]


def _shuffled_prompt_loader(seed: int = 123) -> StatefulDataLoader:
    return StatefulDataLoader(
        [_prompt(idx) for idx in range(12)],
        batch_size=1,
        shuffle=True,
        generator=torch.Generator().manual_seed(seed),
        collate_fn=_single_prompt_batch,
        num_workers=0,
    )


def test_ledger_round_trip_preserves_group_ownership() -> None:
    ledger = RolloutRecoveryLedger()
    _reserve(
        ledger,
        group_id="g7",
        admission_id="batch-7",
        prompt_id="7",
        prompt_payload=_prompt(),
        expected_generations=2,
        target_step=7,
        start_weight_version=6,
        task_source=None,
        restore_level=RecoveryTargetLevel.SIBLING,
        admitted=True,
    )

    state = ledger.state_dict()
    assert "open_train_step" not in state
    assert {
        "canonical_meta",
        "group_min_weight_version",
        "group_max_weight_version",
        "claimed_train_step",
    }.isdisjoint(state["groups"][0])
    restored = RolloutRecoveryLedger()
    _load(restored, state)

    with pytest.raises(RuntimeError, match="has not rehydrated prompt"):
        _ = restored.get_group("g7").prompt_payload
    _bind(restored, "g7", _prompt())

    assert restored.state_dict() == state
    assert restored.get_group("g7").phase is PromptGroupPhase.ADMITTED


def test_serialized_state_fields_match_recovery_dataclasses() -> None:
    """Require every durable dataclass field to be classified explicitly."""
    assert _PROMPT_REF_STATE_FIELDS == {
        field.name for field in dataclasses.fields(PromptRef)
    }
    assert _SIBLING_STATE_FIELDS == {
        field.name for field in dataclasses.fields(RolloutSiblingRecord)
    }
    assert _ATTEMPT_STATE_FIELDS == {
        _ATTEMPT_STATE_KEYS.get(field.name, field.name)
        for field in dataclasses.fields(RolloutAttemptRecord)
    }
    assert _GROUP_STATE_FIELDS == {
        field.name for field in dataclasses.fields(PromptGroupRecoveryRecord)
    } - {"runtime_prompt_payload"}


@pytest.mark.parametrize(
    ("path", "context"),
    [
        ((), "rollout recovery state"),
        (("groups", 0), "rollout-recovery group"),
        (("groups", 0, "prompt_ref"), "rollout-recovery prompt_ref"),
        (("groups", 0, "siblings", 0), "rollout-recovery sibling"),
        (("groups", 0, "siblings", 0, "attempts", 0), "rollout-recovery attempt"),
    ],
)
def test_ledger_restore_rejects_unknown_fields(
    path: tuple[object, ...], context: str
) -> None:
    ledger = RolloutRecoveryLedger()
    _reserve(
        ledger,
        group_id="g7",
        admission_id="batch-7",
        prompt_id="7",
        prompt_payload=_prompt(),
        expected_generations=1,
        target_step=7,
        start_weight_version=6,
        admitted=True,
    )
    state = ledger.state_dict()
    target: Any = state
    for component in path:
        target = target[component]
    assert isinstance(target, dict)
    target["unexpected"] = True

    with pytest.raises(ValueError, match=rf"{context} contains unknown fields"):
        RolloutRecoveryLedger.from_state_dict(state)


@pytest.mark.parametrize("field", ["gym_instance_id", "gym_attempt"])
def test_ledger_restore_rejects_an_attempt_missing_a_gym_field(field: str) -> None:
    """None and 0 are valid values, so a missing field must not default to them."""
    ledger = RolloutRecoveryLedger()
    _reserve(
        ledger,
        group_id="g7",
        admission_id="batch-7",
        prompt_id="7",
        prompt_payload=_prompt(),
        expected_generations=1,
        target_step=7,
        start_weight_version=6,
        admitted=True,
    )
    state = ledger.state_dict()
    del state["groups"][0]["siblings"][0]["attempts"][0][field]

    with pytest.raises(
        ValueError, match=rf"rollout-recovery attempt is missing {field}"
    ):
        RolloutRecoveryLedger.from_state_dict(state)


def _sealed_attempt_state(**seal_kwargs: Any) -> dict[str, Any]:
    ledger = RolloutRecoveryLedger()
    group = _reserve(
        ledger,
        group_id="g7",
        admission_id="batch-7",
        prompt_id="7",
        prompt_payload=_prompt(),
        expected_generations=1,
        target_step=7,
        start_weight_version=6,
        admitted=True,
    )
    _mutate(lambda cut: ledger.mark_group_dispatched(cut, "g7"))
    gate_id = group.gate_rollout_id(0)
    _mutate(
        lambda cut: ledger.mark_sibling_sealed(
            cut,
            "g7",
            generation_index=0,
            gate_rollout_id=gate_id,
            receipt={
                "capture_key": gate_id,
                "manifest": [{"staging_key": "g7/sibling-0/call-0"}],
            },
            reward=1.0,
            mask_sample=True,
            **seal_kwargs,
        )
    )
    return ledger.state_dict()


def _sealed_attempt(ledger: RolloutRecoveryLedger) -> RolloutAttemptRecord:
    return ledger.get_group("g7").siblings[0].current_attempt


def test_sealed_reward_components_survive_a_round_trip() -> None:
    components = {"reward/correctness": 0.5, "reward/format": 0.5}
    state = _sealed_attempt_state(reward_components=components)
    attempt_state = state["groups"][0]["siblings"][0]["attempts"][0]
    assert attempt_state["reward_components"] == components

    restored = RolloutRecoveryLedger.from_state_dict(state)
    assert _sealed_attempt(restored).reward_components == components


@pytest.mark.parametrize("version", [8, 9, 10, 11])
def test_older_schema_loads_without_reward_components(version: int) -> None:
    state = _relabelled(_sealed_attempt_state(), version)
    restored = RolloutRecoveryLedger.from_state_dict(state)
    assert _sealed_attempt(restored).reward_components is None


def test_restore_rejects_an_attempt_missing_reward_components() -> None:
    state = _sealed_attempt_state()
    del state["groups"][0]["siblings"][0]["attempts"][0]["reward_components"]
    with pytest.raises(ValueError, match="missing reward_components"):
        RolloutRecoveryLedger.from_state_dict(state)


@pytest.mark.parametrize("schema", [2, 3])
def test_restore_rejects_capture_receipts_before_v4(schema: int) -> None:
    state = _pre_turn_recovery_state(_sealed_attempt_state(), schema)
    attempt = state["groups"][0]["siblings"][0]["attempts"][0]
    del attempt["logical_selection"]
    receipt = attempt["receipt"]
    receipt["rollout_id"] = receipt.pop("capture_key")

    with pytest.raises(
        ValueError,
        match="Token-capture rollout checkpoints from before schema v4 cannot be resumed",
    ):
        RolloutRecoveryLedger.from_state_dict(state)
    assert "rollout_id" in receipt
    assert "capture_key" not in receipt


@pytest.mark.parametrize("schema", [2, 3, 4, 5])
@pytest.mark.parametrize("sealed", [False, True])
def test_receipt_free_recovery_still_loads(schema: int, sealed: bool) -> None:
    state = _pre_turn_recovery_state(_sealed_attempt_state(), schema)
    attempt = state["groups"][0]["siblings"][0]["attempts"][0]
    attempt["receipt"] = None
    attempt["staging_keys"] = []
    if schema < 5:
        del attempt["logical_selection"]
    if not sealed:
        state["groups"][0]["status"] = "generating"
        attempt.update(status="dispatched", reward=None, mask_sample=None)
    if schema == 2:
        for key in ("reward_checks", "reward_log_context"):
            attempt.pop(key)

    sidecar = {
        **state,
        "batch_shortfall": {7: 1},
        "sampler_stamps_target_steps": True,
    }
    if schema >= 3:
        sidecar.update(
            reward_settings=None,
            finalizer_metrics_by_group={},
            finalizer_rewards_by_group={},
        )
    parsed = parse_rollout_recovery_state(sidecar)
    restored = RolloutRecoveryLedger.from_state_dict(parsed.ledger_state)
    current = restored.get_group("g7").siblings[0].current_attempt
    assert current.receipt is None
    assert current.reward == (1.0 if sealed else None)
    assert parsed.batch_shortfall == {7: 1}
    assert parsed.steps_allowed_short == set()
    _bind(restored, "g7", _prompt())
    assert restored.state_dict()["schema_version"] == ROLLOUT_RECOVERY_SCHEMA_VERSION


def test_v4_capture_receipt_restores_without_forest_selection() -> None:
    state = _pre_turn_recovery_state(_sealed_attempt_state(), 4)
    attempt = state["groups"][0]["siblings"][0]["attempts"][0]
    del attempt["logical_selection"]
    restored = RolloutRecoveryLedger.from_state_dict(state)
    current = restored.get_group("g7").siblings[0].current_attempt
    assert current.receipt == attempt["receipt"]
    assert current.logical_selection is None
    assert restored.expected_staging_keys() == set(attempt["staging_keys"])


@pytest.mark.parametrize(
    ("case", "error_fragment"),
    [
        ("attempt_uuid", "attempt_uuid must contain exactly 16 bytes"),
        ("status_type", "invalid rollout attempt status"),
        ("status_value", "invalid rollout attempt status"),
        ("staging_keys", "staging_keys must be a list of strings"),
        ("reward", "sealed attempts require a reward"),
        ("mask_sample", "sealed attempts require a boolean mask_sample"),
        (
            "missing_receipt_staging",
            "sealed missing-receipt attempt cannot own staging keys",
        ),
        ("receipt_type", "sealed attempt receipt must be a mapping or None"),
        ("receipt_manifest_type", "receipt must contain a manifest list"),
        ("receipt_identity", "sealed receipt identity mismatch"),
        ("receipt_manifest", "sealed receipt staging manifest mismatch"),
        ("unsealed_payload", "only sealed attempts may retain receipt data"),
    ],
)
def test_restore_rejects_malformed_attempt_fields(
    case: str, error_fragment: str
) -> None:
    state = _sealed_attempt_state()
    attempt = state["groups"][0]["siblings"][0]["attempts"][0]

    if case == "attempt_uuid":
        attempt["attempt_uuid"] = b"short"
    elif case == "status_type":
        attempt["status"] = None
    elif case == "status_value":
        attempt["status"] = "unknown"
    elif case == "staging_keys":
        attempt["staging_keys"] = ["valid", 7]
    elif case == "reward":
        attempt["reward"] = None
    elif case == "mask_sample":
        attempt["mask_sample"] = "yes"
    elif case == "missing_receipt_staging":
        attempt["receipt"] = None
    elif case == "receipt_type":
        attempt["receipt"] = []
    elif case == "receipt_manifest_type":
        attempt["receipt"]["manifest"] = None
    elif case == "receipt_identity":
        attempt["receipt"]["capture_key"] = "wrong"
    elif case == "receipt_manifest":
        attempt["receipt"]["manifest"] = [{"staging_key": "wrong"}]
    elif case == "unsealed_payload":
        attempt["status"] = RolloutAttemptStatus.DISPATCHED.value
    else:  # pragma: no cover - the parameter table above owns the cases.
        raise AssertionError(f"unknown malformed-attempt case={case!r}")

    with pytest.raises(ValueError, match=error_fragment):
        RolloutRecoveryLedger.from_state_dict(state)


def test_restore_rejects_non_mapping_attempt() -> None:
    state = _sealed_attempt_state()
    state["groups"][0]["siblings"][0]["attempts"][0] = None

    with pytest.raises(ValueError, match="rollout-recovery attempt must be a mapping"):
        RolloutRecoveryLedger.from_state_dict(state)


def test_restore_rejects_duplicate_attempt_identity() -> None:
    ledger = RolloutRecoveryLedger()
    _reserve(
        ledger,
        group_id="g7",
        admission_id="batch-7",
        prompt_id="7",
        prompt_payload=_prompt(),
        expected_generations=2,
        target_step=7,
        start_weight_version=6,
        admitted=True,
    )
    state = ledger.state_dict()
    siblings = state["groups"][0]["siblings"]
    siblings[1]["attempts"][0]["attempt_uuid"] = siblings[0]["attempts"][0][
        "attempt_uuid"
    ]

    with pytest.raises(ValueError, match="duplicate rollout attempt identity"):
        RolloutRecoveryLedger.from_state_dict(state)


def test_checkpoint_state_round_trip_preserves_controller_and_ledger_state() -> None:
    ledger = RolloutRecoveryLedger()
    _reserve(
        ledger,
        group_id="g7",
        admission_id="batch-7",
        prompt_id="7",
        prompt_payload=_prompt(),
        expected_generations=2,
        target_step=7,
        start_weight_version=6,
        admitted=True,
    )

    state = build_rollout_recovery_state(
        ledger,
        batch_shortfall={7: 1},
        steps_allowed_short={7},
        sampler_stamps_target_steps=True,
    )
    parsed = parse_rollout_recovery_state(state)
    restored = RolloutRecoveryLedger()
    _load(restored, parsed.ledger_state)

    assert [group.group_id for group in restored.groups()] == ["g7"]
    assert parsed.batch_shortfall == {7: 1}
    assert parsed.steps_allowed_short == {7}
    assert parsed.sampler_stamps_target_steps is True


def test_checkpoint_parser_rejects_unknown_sidecar_fields() -> None:
    state = build_rollout_recovery_state(
        RolloutRecoveryLedger(),
        batch_shortfall={},
        steps_allowed_short=set(),
        sampler_stamps_target_steps=True,
    )
    state["unexpected"] = True

    with pytest.raises(
        ValueError, match="rollout recovery sidecar contains unknown fields"
    ):
        parse_rollout_recovery_state(state)


def _sidecar_state(ledger: RolloutRecoveryLedger) -> dict[str, object]:
    """Ledger state plus the controller-owned keys every sidecar must carry."""
    return {
        **ledger.state_dict(),
        "steps_allowed_short": [],
        "reward_settings": None,
        "finalizer_metrics_by_group": {},
        "finalizer_rewards_by_group": {},
    }


def test_checkpoint_parser_defaults_optional_controller_fields() -> None:
    parsed = parse_rollout_recovery_state(_sidecar_state(RolloutRecoveryLedger()))

    assert parsed.batch_shortfall == {}
    assert parsed.sampler_stamps_target_steps is None


def test_sidecar_records_the_multi_harness_routes_it_ran_with() -> None:
    routes = {
        "selection": "nemo-rl-multi-harness-v1",
        "candidates": [
            [
                "swe",
                [["opencode_agent", "swe_opencode", 2.0], ["pi_agent", "swe_pi", 1.0]],
            ]
        ],
    }
    state = build_rollout_recovery_state(
        RolloutRecoveryLedger(),
        batch_shortfall={},
        steps_allowed_short=set(),
        sampler_stamps_target_steps=True,
        multi_harness_routes=routes,
    )

    assert parse_rollout_recovery_state(state).multi_harness_routes == routes
    # A sidecar saved before routes were recorded reads as saved without them.
    old = parse_rollout_recovery_state(_sidecar_state(RolloutRecoveryLedger()))
    assert old.multi_harness_routes is None
    state["multi_harness_routes"] = {
        "selection": "nemo-rl-multi-harness-v1",
        "candidates": [["swe", [["opencode_agent", 2.0]]]],
    }
    with pytest.raises(TypeError, match="multi_harness_routes"):
        parse_rollout_recovery_state(state)


@pytest.mark.parametrize(
    ("field", "value", "error_type"),
    [
        ("batch_shortfall", [], TypeError),
        ("batch_shortfall", {True: 1}, ValueError),
        ("batch_shortfall", {7: -1}, ValueError),
        ("sampler_stamps_target_steps", "yes", TypeError),
    ],
)
def test_checkpoint_parser_rejects_malformed_controller_state(
    field: str,
    value: object,
    error_type: type[Exception],
) -> None:
    state = _sidecar_state(RolloutRecoveryLedger())
    state[field] = value

    with pytest.raises(error_type):
        parse_rollout_recovery_state(state)


def test_ledger_rejects_an_expired_mutation_cut() -> None:
    async def exercise() -> None:
        barrier = DataPlaneCheckpointBarrier()
        ledger = RolloutRecoveryLedger()
        async with barrier.mutation() as cut:
            ledger.reserve_group(
                cut,
                group_id="g7",
                admission_id="batch-7",
                prompt_id="7",
                prompt_payload=_prompt(),
                expected_generations=2,
                target_step=7,
                start_weight_version=6,
                admitted=True,
            )

        with pytest.raises(RuntimeError, match="no longer active"):
            ledger.discard_group(cut, "g7")

    asyncio.run(exercise())


def test_checkpoint_cut_can_guard_a_ledger_mutation() -> None:
    async def exercise() -> None:
        ledger = RolloutRecoveryLedger()
        async with DataPlaneCheckpointBarrier().checkpoint() as cut:
            ledger.reserve_group(
                cut,
                group_id="g7",
                admission_id="batch-7",
                prompt_id="7",
                prompt_payload=_prompt(),
                expected_generations=2,
                target_step=7,
                start_weight_version=6,
                admitted=True,
            )

        assert [group.group_id for group in ledger.groups()] == ["g7"]

    asyncio.run(exercise())


def test_recovery_config_resolves_agent_then_task_source_then_default() -> None:
    config = RolloutRecoveryConfig(
        target_level=RecoveryTargetLevel.SIBLING,
        task_source_target_level_overrides={
            "genrm_compare": RecoveryTargetLevel.PROMPT_GROUP,
        },
        agent_target_level_overrides={
            "legacy_genrm_agent": RecoveryTargetLevel.PROMPT_GROUP,
            "sibling_agent": RecoveryTargetLevel.SIBLING,
        },
    )

    source_policy = config.resolve_for_prompt(
        {
            "extra_env_info": {
                "task_source": "genrm_compare",
                "agent_ref": {"name": "unmapped_agent"},
            }
        }
    )
    agent_policy = config.resolve_for_prompt(
        {
            "extra_env_info": {
                "task_source": "genrm_compare",
                "agent_ref": {"name": "sibling_agent"},
            }
        }
    )
    default_policy = config.resolve_for_prompt(
        {
            "extra_env_info": {
                "task_source": "other",
                "agent_ref": {"name": "unmapped_agent"},
            }
        }
    )
    with pytest.warns(FutureWarning, match="legacy agent_ref"):
        legacy_policy = config.resolve_for_prompt(
            {"extra_env_info": {"agent_ref": {"name": "legacy_genrm_agent"}}}
        )

    assert source_policy.task_source == "genrm_compare"
    assert source_policy.granularity is RecoveryGranularity.PROMPT_GROUP
    assert source_policy.restore_level is RecoveryTargetLevel.PROMPT_GROUP
    assert agent_policy.task_source == "genrm_compare"
    assert agent_policy.granularity is RecoveryGranularity.SIBLING
    assert agent_policy.restore_level is RecoveryTargetLevel.SIBLING
    assert default_policy.task_source == "other"
    assert default_policy.granularity is RecoveryGranularity.SIBLING
    assert default_policy.restore_level is RecoveryTargetLevel.SIBLING
    assert legacy_policy.task_source is None
    assert legacy_policy.granularity is RecoveryGranularity.PROMPT_GROUP
    assert legacy_policy.restore_level is RecoveryTargetLevel.PROMPT_GROUP


def test_recovery_overrides_may_only_make_the_target_coarser() -> None:
    with pytest.raises(ValueError, match="may only force a coarser recovery level"):
        RolloutRecoveryConfig(
            target_level=RecoveryTargetLevel.SIBLING,
            agent_target_level_overrides={
                "too-fine": RecoveryTargetLevel.TURN,
            },
        )


@pytest.mark.parametrize(
    ("taskset", "expected"),
    [
        ("weather:train", RecoveryTargetLevel.PROMPT_GROUP),
        ("weather:eval", RecoveryTargetLevel.SIBLING),
        ("other:train", RecoveryTargetLevel.SIBLING),
    ],
)
def test_recovery_config_resolves_materialized_taskset(
    taskset: str, expected: RecoveryTargetLevel
) -> None:
    config = RolloutRecoveryConfig(
        target_level=RecoveryTargetLevel.SIBLING,
        task_source_target_level_overrides={
            "weather:train": RecoveryTargetLevel.PROMPT_GROUP,
            "weather:eval": RecoveryTargetLevel.SIBLING,
            "stale_source": RecoveryTargetLevel.PROMPT_GROUP,
        },
        agent_target_level_overrides={
            "shared_agent": RecoveryTargetLevel.PROMPT_GROUP,
        },
    )
    policy = config.resolve_for_prompt(
        {
            "extra_env_info": {
                "task_id": {"taskset": taskset, "task_id": "1"},
                "task_input": {},
                "task_source": "stale_source",
                "agent_ref": {"name": "shared_agent"},
            }
        }
    )

    assert policy.task_source == taskset
    assert policy.restore_level is expected
    assert policy.granularity is expected.granularity


@pytest.mark.parametrize("agent_ref", [None, {"name": "shared_agent"}])
def test_recovery_config_materialized_task_uses_configured_default(
    agent_ref: dict[str, str] | None,
) -> None:
    config = RolloutRecoveryConfig(
        target_level=RecoveryTargetLevel.SIBLING,
        task_source_target_level_overrides={
            "another:train": RecoveryTargetLevel.PROMPT_GROUP,
        },
        agent_target_level_overrides={"shared_agent": RecoveryTargetLevel.PROMPT_GROUP},
    )
    policy = config.resolve_for_prompt(
        {
            "extra_env_info": {
                "task_id": {"taskset": "weather:train", "task_id": "1"},
                "task_input": {},
                "agent_ref": agent_ref,
            }
        }
    )

    assert policy.task_source == "weather:train"
    assert policy.restore_level is RecoveryTargetLevel.SIBLING


@pytest.mark.parametrize("taskset", [None, "", 7])
def test_recovery_config_rejects_malformed_materialized_taskset(taskset: Any) -> None:
    with pytest.raises(ValueError, match="non-empty task_id.taskset"):
        RolloutRecoveryConfig().resolve_for_prompt(
            {
                "extra_env_info": {
                    "task_id": {"taskset": taskset, "task_id": "1"},
                    "task_input": {},
                }
            }
        )


@pytest.mark.parametrize(
    ("prompt", "error_fragment"),
    [
        (
            {"extra_env_info": {"task_source": 7}},
            "task_source must be a string or None",
        ),
        (
            {"extra_env_info": {"agent_ref": "legacy_agent"}},
            "agent_ref must be a mapping or None",
        ),
        (
            {"extra_env_info": {"agent_ref": {"name": 7}}},
            "agent_ref.name must be a string or None",
        ),
    ],
)
def test_recovery_config_rejects_malformed_prompt_identity(
    prompt: dict[str, Any], error_fragment: str
) -> None:
    with pytest.raises(TypeError, match=error_fragment):
        RolloutRecoveryConfig().resolve_for_prompt(prompt)


@pytest.mark.parametrize(
    "target_level", [RecoveryTargetLevel.TURN, RecoveryTargetLevel.PREFIX]
)
@pytest.mark.parametrize(
    "overrides",
    [
        {"task_source_target_level_overrides": {"genrm_compare": "prompt_group"}},
        {"agent_target_level_overrides": {"genrm_agent": "prompt_group"}},
        {"task_source_target_level_overrides": {"restart-call": "turn"}},
    ],
)
def test_gym_state_recovery_rejects_target_overrides(
    target_level: RecoveryTargetLevel, overrides: dict[str, Any]
) -> None:
    """A coarser route on a checkpointing Gym would fall outside the commit scope."""
    with pytest.raises(
        ValueError, match=f"not supported with target_level='{target_level.value}'"
    ):
        RolloutRecoveryConfig(target_level=target_level, **overrides)


@pytest.mark.parametrize(
    "target_level", [RecoveryTargetLevel.SIBLING, RecoveryTargetLevel.PROMPT_GROUP]
)
def test_restart_only_gym_servers_opt_in_requires_gym_checkpoints(
    target_level: RecoveryTargetLevel,
) -> None:
    """Below turn level every unfinished rollout starts over anyway."""
    with pytest.raises(ValueError, match="applies only to target_level='turn'"):
        RolloutRecoveryConfig(
            target_level=target_level, allow_restart_only_gym_servers=True
        )


@pytest.mark.parametrize(
    "target_level", [RecoveryTargetLevel.TURN, RecoveryTargetLevel.PREFIX]
)
def test_restart_only_gym_servers_opt_in_accepts_gym_checkpoint_levels(
    target_level: RecoveryTargetLevel,
) -> None:
    """Prefix checks Gym servers at startup too, so it must accept the opt-in."""
    config = RolloutRecoveryConfig(
        target_level=target_level, allow_restart_only_gym_servers=True
    )

    assert config.allow_restart_only_gym_servers


@pytest.mark.parametrize("timeout_s", [0.0, -1.0])
def test_recovery_config_rejects_a_non_positive_gym_prepare_timeout(
    timeout_s: float,
) -> None:
    with pytest.raises(ValueError, match="gym_prepare_timeout_s"):
        RolloutRecoveryConfig(gym_prepare_timeout_s=timeout_s)


def test_target_step_none_does_not_mean_unadmitted() -> None:
    ledger = RolloutRecoveryLedger()
    record = _reserve(
        ledger,
        group_id="windowed",
        admission_id="batch-windowed",
        prompt_id="7",
        prompt_payload=_prompt(),
        expected_generations=2,
        target_step=None,
        start_weight_version=6,
        task_source=None,
        restore_level=RecoveryTargetLevel.SIBLING,
        admitted=True,
    )

    assert record.phase is PromptGroupPhase.ADMITTED
    assert record.target_step is None


def test_reserved_group_can_be_admitted_exactly_once() -> None:
    ledger = RolloutRecoveryLedger()
    _reserve(
        ledger,
        group_id="g7",
        admission_id="batch-7",
        prompt_id="7",
        prompt_payload=_prompt(),
        expected_generations=2,
        target_step=None,
        start_weight_version=6,
        task_source=None,
        restore_level=RecoveryTargetLevel.SIBLING,
        admitted=False,
    )

    _mark(
        ledger,
        "g7",
        target_step=7,
        start_weight_version=7,
    )

    record = ledger.get_group("g7")
    assert record.phase is PromptGroupPhase.ADMITTED
    assert record.target_step == 7
    assert record.start_weight_version == 7
    with pytest.raises(ValueError, match="already admitted"):
        _mark(
            ledger,
            "g7",
            target_step=8,
            start_weight_version=8,
        )


def test_canonical_groups_are_discarded_without_touching_unfinished_groups() -> None:
    ledger = RolloutRecoveryLedger()
    for idx, group_id in enumerate(("canonical", "unfinished"), start=7):
        _reserve(
            ledger,
            group_id=group_id,
            admission_id="batch-7",
            prompt_id=str(idx),
            prompt_payload=_prompt(idx),
            expected_generations=2,
            target_step=7,
            start_weight_version=7,
            task_source=None,
            restore_level=RecoveryTargetLevel.SIBLING,
            admitted=True,
        )

    assert _mutate(lambda cut: ledger.discard_canonical_groups(cut, {"canonical"})) == 1
    assert [group.group_id for group in ledger.groups()] == ["unfinished"]


def test_state_dict_stores_a_prompt_ref_without_the_full_payload() -> None:
    ledger = RolloutRecoveryLedger()
    prompt = _prompt()
    _reserve(
        ledger,
        group_id="g7",
        admission_id="batch-7",
        prompt_id="7",
        prompt_payload=prompt,
        expected_generations=2,
        target_step=7,
        start_weight_version=7,
        task_source=None,
        restore_level=RecoveryTargetLevel.SIBLING,
        admitted=True,
    )

    state = ledger.state_dict()
    group_state = state["groups"][0]
    assert "prompt_payload" not in group_state
    assert group_state["prompt_ref"] == {
        "sample_id": "7",
        "task_name": None,
    }
    group_state["prompt_ref"]["sample_id"] = "100"

    assert ledger.get_group("g7").prompt_ref.sample_id == "7"


def test_bind_runtime_prompt_accepts_changed_content_with_the_same_identity() -> None:
    ledger = RolloutRecoveryLedger()
    original = _prompt()
    _reserve(
        ledger,
        group_id="g7",
        admission_id="batch-7",
        prompt_id="7",
        prompt_payload=original,
        expected_generations=2,
        target_step=7,
        start_weight_version=7,
        task_source=None,
        restore_level=RecoveryTargetLevel.SIBLING,
        admitted=True,
    )
    restored = RolloutRecoveryLedger()
    _load(restored, ledger.state_dict())

    changed = _prompt()
    changed["message_log"][0]["content"] = "different prompt"
    _bind(restored, "g7", changed)

    assert restored.get_group("g7").prompt_payload == changed


def test_bind_runtime_prompt_rejects_the_wrong_dataset_sample() -> None:
    ledger = RolloutRecoveryLedger()
    _reserve(
        ledger,
        group_id="g7",
        admission_id="batch-7",
        prompt_id="7",
        prompt_payload=_prompt(),
        expected_generations=2,
        target_step=7,
        start_weight_version=7,
        task_source=None,
        restore_level=RecoveryTargetLevel.SIBLING,
        admitted=True,
    )
    restored = RolloutRecoveryLedger()
    _load(restored, ledger.state_dict())

    with pytest.raises(ValueError, match="expected '7'"):
        _bind(restored, "g7", _prompt(8))


def test_prompt_ref_rehydrates_through_a_restored_shuffled_dataloader() -> None:
    """Shuffle position and prompt identity are independent recovery assets."""

    dataloader = _shuffled_prompt_loader()
    iterator = iter(dataloader)
    fetched = [next(iterator) for _ in range(3)]
    owned_prompt = fetched[-1]

    ledger = RolloutRecoveryLedger()
    _reserve(
        ledger,
        group_id="unfinished",
        admission_id="shuffled-batch",
        prompt_id=str(owned_prompt["idx"]),
        prompt_payload=owned_prompt,
        expected_generations=2,
        target_step=1,
        start_weight_version=0,
        task_source=None,
        restore_level=RecoveryTargetLevel.SIBLING,
        admitted=True,
    )
    ledger_state = ledger.state_dict()
    dataloader_state = dataloader.state_dict()
    expected_next_prompt = next(iterator)

    restored_dataloader = _shuffled_prompt_loader()
    restored_dataloader.load_state_dict(dataloader_state)
    assert next(iter(restored_dataloader)) == expected_next_prompt

    restored_ledger = RolloutRecoveryLedger()
    _load(restored_ledger, ledger_state)
    restored_group = restored_ledger.get_group("unfinished")
    dataset_prompt = restored_dataloader.dataset[
        int(restored_group.prompt_ref.sample_id)
    ]
    _bind(restored_ledger, "unfinished", dataset_prompt)

    assert restored_ledger.get_group("unfinished").prompt_payload == owned_prompt


def test_restart_preserves_sealed_sibling_and_retries_only_interrupted_one() -> None:
    ledger = RolloutRecoveryLedger()
    group = _reserve(
        ledger,
        group_id="g7",
        admission_id="batch-7",
        prompt_id="7",
        prompt_payload=_prompt(),
        expected_generations=2,
        target_step=7,
        start_weight_version=6,
        task_source=None,
        restore_level=RecoveryTargetLevel.SIBLING,
        admitted=True,
    )
    _mutate(lambda cut: ledger.mark_group_dispatched(cut, "g7"))
    sealed_attempt_id = group.siblings[0].current_attempt.attempt_id
    sealed_id = group.gate_rollout_id(0)
    _mutate(
        lambda cut: ledger.mark_sibling_sealed(
            cut,
            "g7",
            generation_index=0,
            gate_rollout_id=sealed_id,
            receipt={
                "capture_key": sealed_id,
                "manifest": [{"staging_key": "g7/sibling-0/call-0"}],
            },
            reward=1.0,
            mask_sample=True,
        )
    )

    restored = RolloutRecoveryLedger.from_state_dict(ledger.state_dict())
    _mutate(lambda cut: restored.prepare_for_restart(cut))
    recovered_group = restored.get_group("g7")

    assert (
        recovered_group.siblings[0].current_attempt.status
        is RolloutAttemptStatus.SEALED
    )
    assert (
        recovered_group.siblings[1].current_attempt.status
        is RolloutAttemptStatus.ABANDONED
    )
    assert restored.expected_staging_keys() == {"g7/sibling-0/call-0"}

    retry = _mutate(lambda cut: restored.prepare_incomplete_retry(cut, "g7"))
    assert retry.siblings[0].current_attempt.attempt_id == sealed_attempt_id
    assert retry.siblings[0].current_attempt.status is RolloutAttemptStatus.SEALED
    assert retry.siblings[1].current_attempt.status is RolloutAttemptStatus.RESERVED


@pytest.mark.parametrize(
    "restore_level", [RecoveryTargetLevel.PREFIX, RecoveryTargetLevel.TURN]
)
def test_gym_state_restart_preserves_sealed_sibling_and_restores_other_from_gym(
    restore_level: RecoveryTargetLevel,
) -> None:
    ledger = RolloutRecoveryLedger()
    group = _reserve(
        ledger,
        group_id="g7",
        admission_id="batch-7",
        prompt_id="7",
        prompt_payload=_prompt(),
        expected_generations=2,
        target_step=7,
        start_weight_version=6,
        restore_level=restore_level,
        admitted=True,
    )
    _mutate(
        lambda cut: ledger.mark_group_dispatched(
            cut,
            "g7",
            environment_instance_id="tools/replica-0",
        )
    )
    sealed_attempt_id = group.siblings[0].current_attempt.attempt_id
    sealed_id = group.gate_rollout_id(0)
    _mutate(
        lambda cut: ledger.mark_sibling_sealed(
            cut,
            "g7",
            generation_index=0,
            gate_rollout_id=sealed_id,
            receipt={
                "capture_key": sealed_id,
                "manifest": [{"staging_key": "g7/sibling-0/call-0"}],
            },
            reward=1.0,
            mask_sample=False,
        )
    )

    restored = RolloutRecoveryLedger.from_state_dict(ledger.state_dict())
    inventory = restored.environment_inventory({"tools/replica-0"})
    (unfinished_episode,) = inventory["tools/replica-0"]

    _mutate(
        lambda cut: restored.prepare_for_restart(
            cut,
            continued_attempts={
                (
                    "tools/replica-0",
                    unfinished_episode.rollout_id,
                    unfinished_episode.attempt,
                ),
            },
        )
    )
    recovered = restored.get_group("g7")

    assert recovered.siblings[0].current_attempt.attempt_id == sealed_attempt_id
    assert recovered.siblings[0].current_attempt.status is RolloutAttemptStatus.SEALED
    resumed = recovered.siblings[1].current_attempt
    assert resumed.status is RolloutAttemptStatus.RESERVED
    assert resumed.environment_instance_id == "tools/replica-0"
    assert resumed.environment_attempt == 1
    assert restored.expected_staging_keys() == {"g7/sibling-0/call-0"}

    retry = _mutate(lambda cut: restored.prepare_incomplete_retry(cut, "g7"))
    assert retry.siblings[0].current_attempt.status is RolloutAttemptStatus.SEALED
    assert retry.siblings[1].current_attempt.status is RolloutAttemptStatus.RESERVED


@pytest.mark.parametrize(
    "recovery_granularity",
    [RecoveryGranularity.SIBLING, RecoveryGranularity.PROMPT_GROUP],
)
def test_missing_receipt_is_a_restart_safe_sealed_placeholder(
    recovery_granularity: RecoveryGranularity,
) -> None:
    ledger = RolloutRecoveryLedger()
    group = _reserve(
        ledger,
        group_id="g7",
        admission_id="batch-7",
        prompt_id="7",
        prompt_payload=_prompt(),
        expected_generations=2,
        target_step=7,
        start_weight_version=6,
        task_source=None,
        restore_level=RecoveryTargetLevel(recovery_granularity.value),
        admitted=True,
    )
    _mutate(lambda cut: ledger.mark_group_dispatched(cut, "g7"))
    gate_ids = group.gate_rollout_ids
    receipts = [
        None,
        {
            "capture_key": gate_ids[1],
            "manifest": [{"staging_key": f"{gate_ids[1]}/call"}],
        },
    ]

    if recovery_granularity is RecoveryGranularity.SIBLING:
        for generation_index, receipt in enumerate(receipts):
            _mutate(
                lambda cut, generation_index=generation_index, receipt=receipt: (
                    ledger.mark_sibling_sealed(
                        cut,
                        "g7",
                        generation_index=generation_index,
                        gate_rollout_id=gate_ids[generation_index],
                        receipt=receipt,
                        reward=float(generation_index),
                        mask_sample=generation_index == 0,
                        failure_kind="verifier_error"
                        if generation_index == 0
                        else None,
                    )
                )
            )
    else:
        _mutate(
            lambda cut: ledger.mark_group_sealed(
                cut,
                "g7",
                {
                    generation_index: SiblingSealResult(
                        gate_rollout_id=gate_ids[generation_index],
                        receipt=receipt,
                        reward=float(generation_index),
                        mask_sample=generation_index == 0,
                        failure_kind="verifier_error"
                        if generation_index == 0
                        else None,
                    )
                    for generation_index, receipt in enumerate(receipts)
                },
            )
        )

    state = ledger.state_dict()
    restored = RolloutRecoveryLedger.from_state_dict(state)
    (
        physical_ids,
        _,
        restored_receipts,
        rewards,
        mask_sample,
        evidence,
        log_contexts,
        failure_kinds,
    ) = restored.finalization_inputs("g7")

    assert physical_ids == gate_ids
    assert restored_receipts[0] is None
    assert restored_receipts[1] == receipts[1]
    assert rewards == [0.0, 1.0]
    assert mask_sample == [True, False]
    assert log_contexts == [None, None]
    # The raw kind survives a restart, so finalization can still tell an
    # infrastructure failure from a policy-caused mask (exclude_infra).
    assert failure_kinds == ["verifier_error", None]

    # A version-8 ledger predates failure_kind and still loads, without one.
    v8_state = copy.deepcopy(state)
    v8_state["schema_version"] = 8
    for group in v8_state["groups"]:
        for sibling in group["siblings"]:
            for attempt in sibling["attempts"]:
                del (
                    attempt["failure_kind"],
                    attempt["environment_task_index"],
                    attempt["reward_components"],
                )
    assert RolloutRecoveryLedger.from_state_dict(v8_state).finalization_inputs("g7")[
        7
    ] == [None, None]

    state["schema_version"] = ROLLOUT_RECOVERY_SCHEMA_VERSION + 1
    with pytest.raises(ValueError, match="Unsupported rollout-recovery schema version"):
        RolloutRecoveryLedger.from_state_dict(state)


def test_prompt_group_restart_retries_every_sibling_when_one_is_unfinished() -> None:
    ledger = RolloutRecoveryLedger()
    _reserve(
        ledger,
        group_id="g7",
        admission_id="batch-7",
        prompt_id="7",
        prompt_payload=_prompt(),
        expected_generations=2,
        target_step=7,
        start_weight_version=6,
        task_source="genrm_compare",
        restore_level=RecoveryTargetLevel.PROMPT_GROUP,
        admitted=True,
    )
    _mutate(lambda cut: ledger.mark_group_dispatched(cut, "g7"))

    state = ledger.state_dict()
    assert state["groups"][0]["task_source"] == "genrm_compare"
    # Granularity follows from the restore level, so only the level is saved.
    assert "recovery_granularity" not in state["groups"][0]
    assert state["groups"][0]["restore_level"] == "prompt_group"

    restored = RolloutRecoveryLedger.from_state_dict(state)
    _mutate(lambda cut: restored.prepare_for_restart(cut))
    recovered = restored.get_group("g7")

    assert recovered.task_source == "genrm_compare"
    assert recovered.recovery_granularity is RecoveryGranularity.PROMPT_GROUP
    assert recovered.restore_level is RecoveryTargetLevel.PROMPT_GROUP
    assert [sibling.current_attempt.status for sibling in recovered.siblings] == [
        RolloutAttemptStatus.ABANDONED,
        RolloutAttemptStatus.ABANDONED,
    ]
    assert restored.expected_staging_keys() == set()

    retry = _mutate(lambda cut: restored.prepare_incomplete_retry(cut, "g7"))
    assert [sibling.current_attempt.status for sibling in retry.siblings] == [
        RolloutAttemptStatus.RESERVED,
        RolloutAttemptStatus.RESERVED,
    ]


def test_turn_restore_target_is_persisted_separately_from_live_retry() -> None:
    ledger = RolloutRecoveryLedger()
    _reserve(
        ledger,
        group_id="g7",
        admission_id="batch-7",
        prompt_id="7",
        prompt_payload=_prompt(),
        expected_generations=2,
        target_step=7,
        start_weight_version=6,
        restore_level=RecoveryTargetLevel.TURN,
        admitted=True,
    )

    state = ledger.state_dict()
    assert state["groups"][0]["restore_level"] == "turn"

    restored = RolloutRecoveryLedger.from_state_dict(state).get_group("g7")
    assert restored.recovery_granularity is RecoveryGranularity.SIBLING
    assert restored.restore_level is RecoveryTargetLevel.TURN


def _relabelled(state: dict[str, Any], version: int) -> dict[str, Any]:
    """Return ``state`` labelled ``version`` (6 or later), without newer fields."""
    old = copy.deepcopy(state)
    old["schema_version"] = version
    if version < 12:
        for group in old["groups"]:
            for sibling in group["siblings"]:
                for attempt in sibling["attempts"]:
                    del attempt["reward_components"]
                    if version < 10:
                        del attempt["environment_task_index"]
    return old


def _pre_turn_recovery_state(state: dict[str, Any], version: int) -> dict[str, Any]:
    """Return ``state`` without turn-level recovery fields, labelled ``version``.

    Callers drop fields newer than ``version`` themselves, such as
    ``logical_selection`` before schema 5.
    """
    old = copy.deepcopy(state)
    old["schema_version"] = version
    for group in old["groups"]:
        group.pop("attribution_key", None)
        group["recovery_granularity"] = group.pop("restore_level")
        for sibling in group["siblings"]:
            for attempt in sibling["attempts"]:
                del (
                    attempt["gym_instance_id"],
                    attempt["gym_attempt"],
                    attempt["reward_components"],
                )
                del attempt["environment_task_index"]
    return old


def _written_by_schema(state: dict[str, Any], version: int) -> dict[str, Any]:
    """Return ``state`` as schemas 2 to 5 wrote it."""
    old = _pre_turn_recovery_state(state, version)
    if version < 5:
        for group in old["groups"]:
            for sibling in group["siblings"]:
                for attempt in sibling["attempts"]:
                    del attempt["logical_selection"]
    return old


@pytest.mark.parametrize("schema_version", [2, 3, 4, 5])
@pytest.mark.parametrize(
    "level", [RecoveryTargetLevel.SIBLING, RecoveryTargetLevel.PROMPT_GROUP]
)
def test_pre_turn_recovery_schemas_upgrade(
    schema_version: int, level: RecoveryTargetLevel
) -> None:
    """A checkpoint from before turn-level recovery keeps its retry unit."""
    ledger = RolloutRecoveryLedger()
    _reserve(
        ledger,
        group_id="g7",
        admission_id="batch-7",
        prompt_id="7",
        prompt_payload=_prompt(),
        expected_generations=1,
        target_step=7,
        start_weight_version=6,
        restore_level=level,
        admitted=True,
    )
    _mutate(lambda cut: ledger.mark_group_dispatched(cut, "g7"))
    current = ledger.state_dict()

    restored = RolloutRecoveryLedger.from_state_dict(
        _written_by_schema(current, schema_version)
    )

    group = restored.get_group("g7")
    assert group.restore_level is level
    attempt = group.siblings[0].current_attempt
    assert (attempt.environment_instance_id, attempt.environment_attempt) == (None, 0)
    _bind(restored, "g7", _prompt())
    assert restored.state_dict() == current


@pytest.mark.parametrize("schema_version", [2, 3, 4, 5])
@pytest.mark.parametrize(
    "damage, match",
    [
        ("restore_level", "must record recovery_granularity"),
        ("gym_attempt", "cannot carry Gym turn state"),
        ("turn", "invalid recovery_granularity"),
    ],
)
def test_pre_turn_recovery_schemas_refuse_turn_recovery_state(
    schema_version: int, damage: str, match: str
) -> None:
    """Turn-level state cannot come from a schema that predates it."""
    state = _written_by_schema(_sealed_attempt_state(), schema_version)
    group = state["groups"][0]
    if damage == "restore_level":
        group["restore_level"] = group["recovery_granularity"]
    elif damage == "gym_attempt":
        group["siblings"][0]["attempts"][0]["gym_attempt"] = 0
    else:
        group["recovery_granularity"] = "turn"

    with pytest.raises(ValueError, match=match):
        RolloutRecoveryLedger.from_state_dict(state)


@pytest.mark.parametrize("version", [6, ROLLOUT_RECOVERY_SCHEMA_VERSION])
def test_turn_restart_preserves_gym_owner_and_advances_attempt(version: int) -> None:
    ledger = RolloutRecoveryLedger()
    _reserve(
        ledger,
        group_id="g7",
        admission_id="batch-7",
        prompt_id="7",
        prompt_payload=_prompt(),
        expected_generations=1,
        target_step=7,
        start_weight_version=6,
        restore_level=RecoveryTargetLevel.TURN,
        admitted=True,
    )
    _mutate(
        lambda cut: ledger.mark_group_dispatched(
            cut,
            "g7",
            environment_instance_id="tools/replica-1",
        )
    )

    state = _relabelled(ledger.state_dict(), version)
    if version == 6:
        state["groups"][0].pop("attribution_key")
    attempt_state = state["groups"][0]["siblings"][0]["attempts"][0]
    assert attempt_state["gym_instance_id"] == "tools/replica-1"
    assert attempt_state["gym_attempt"] == 0

    restored = RolloutRecoveryLedger.from_state_dict(state)
    assert restored.get_group("g7").restore_level is RecoveryTargetLevel.TURN
    inventory = restored.environment_inventory({"judge/replica-0", "tools/replica-1"})
    (episode,) = inventory["tools/replica-1"]
    rollout_id, attempt = episode.rollout_id, episode.attempt
    assert inventory["judge/replica-0"] == ()
    assert attempt == 0

    _mutate(
        lambda cut: restored.prepare_for_restart(
            cut,
            continued_attempts={
                ("tools/replica-1", rollout_id, attempt),
            },
        )
    )
    recovered = restored.get_group("g7")
    current = recovered.siblings[0].current_attempt
    assert current.status is RolloutAttemptStatus.RESERVED
    assert current.environment_instance_id == "tools/replica-1"
    assert current.environment_attempt == 1
    assert recovered.gate_rollout_id(0) == f"{rollout_id}-a1"

    repeated_inventory = restored.environment_inventory(
        {"judge/replica-0", "tools/replica-1"}
    )
    assert repeated_inventory["tools/replica-1"] == (
        GymCheckpointEpisode(rollout_id, 1),
    )

    _mutate(
        lambda cut: restored.prepare_for_restart(
            cut,
            continued_attempts={
                ("tools/replica-1", rollout_id, 1),
            },
        )
    )
    recovered = restored.get_group("g7")
    current = recovered.siblings[0].current_attempt
    assert current.status is RolloutAttemptStatus.RESERVED
    assert current.environment_attempt == 2
    assert recovered.gate_rollout_id(0) == f"{rollout_id}-a2"

    with pytest.raises(ValueError, match="checkpoint owner"):
        _mutate(
            lambda cut: restored.mark_group_dispatched(
                cut,
                "g7",
                environment_instance_id="judge/replica-0",
            )
        )


def test_turn_restart_without_gym_state_starts_a_restored_attempt_over() -> None:
    """A restored attempt continues Gym state; a restart without it cannot."""
    ledger = RolloutRecoveryLedger()
    _reserve(
        ledger,
        group_id="g7",
        admission_id="batch-7",
        prompt_id="7",
        prompt_payload=_prompt(),
        expected_generations=1,
        target_step=7,
        start_weight_version=6,
        restore_level=RecoveryTargetLevel.TURN,
        admitted=True,
    )
    _mutate(
        lambda cut: ledger.mark_group_dispatched(
            cut, "g7", environment_instance_id="tools/replica-0"
        )
    )
    episode = ledger.get_group("g7").environment_episode(0)
    rollout_id, attempt = episode.rollout_id, episode.attempt
    _mutate(
        lambda cut: ledger.prepare_for_restart(
            cut,
            continued_attempts={("tools/replica-0", rollout_id, attempt)},
        )
    )
    assert ledger.get_group("g7").siblings[0].current_attempt.environment_attempt == 1

    # Crash again; this restart has no Gym state to continue from.
    restarted = RolloutRecoveryLedger.from_state_dict(ledger.state_dict())
    _mutate(lambda cut: restarted.prepare_for_restart(cut))

    current = restarted.get_group("g7").siblings[0].current_attempt
    assert current.status is RolloutAttemptStatus.ABANDONED


def _seal_g7(ledger: RolloutRecoveryLedger) -> None:
    gate_id = ledger.get_group("g7").gate_rollout_id(0)
    _mutate(
        lambda cut: ledger.mark_sibling_sealed(
            cut,
            "g7",
            generation_index=0,
            gate_rollout_id=gate_id,
            receipt=None,
            reward=1.0,
            mask_sample=False,
        )
    )


def test_a_retired_gym_rollout_is_queued_for_forget_until_gym_forgets_it() -> None:
    ledger = RolloutRecoveryLedger()
    episode = _dispatched_turn_group(ledger, generations=1).environment_episode(0)
    _mutate(lambda cut: ledger.abandon_unsealed(cut, "g7"))
    instances = frozenset({"tools/replica-0"})
    retired = ledger.environment_retirements(instances)
    assert retired == {"tools/replica-0": (episode,)}
    # Nothing to forget until Gym has retired it.
    assert ledger.environment_forgets(instances) == {"tools/replica-0": ()}

    ledger.mark_environment_retired(retired)

    assert ledger.environment_forgets(instances) == {"tools/replica-0": (episode,)}
    ledger.mark_environment_forgotten({"tools/replica-0": (episode,)})
    assert ledger.environment_forgets(instances) == {"tools/replica-0": ()}


@pytest.mark.parametrize("restored", [False, True])
def test_a_restored_gym_rollout_is_queued_for_forget_once_it_seals(
    restored: bool,
) -> None:
    """Gym's restore refuses the replaced attempt until RL forgets the rollout."""
    ledger = RolloutRecoveryLedger()
    episode = _dispatched_turn_group(ledger, generations=1).environment_episode(0)
    if restored:
        _mutate(
            lambda cut: ledger.prepare_for_restart(
                cut,
                continued_attempts={
                    ("tools/replica-0", episode.rollout_id, episode.attempt)
                },
            )
        )
        _mutate(
            lambda cut: ledger.mark_group_dispatched(
                cut, "g7", environment_instance_id="tools/replica-0"
            )
        )
    instances = frozenset({"tools/replica-0"})
    assert ledger.environment_forgets(instances) == {"tools/replica-0": ()}

    _seal_g7(ledger)

    expected = (episode.next_attempt(),) if restored else ()
    assert ledger.environment_forgets(instances) == {"tools/replica-0": expected}


def test_turn_restart_falls_back_to_sibling_when_gym_episode_is_absent() -> None:
    ledger = RolloutRecoveryLedger()
    _reserve(
        ledger,
        group_id="g7",
        admission_id="batch-7",
        prompt_id="7",
        prompt_payload=_prompt(),
        expected_generations=1,
        target_step=7,
        start_weight_version=6,
        restore_level=RecoveryTargetLevel.TURN,
        admitted=True,
    )
    _mutate(
        lambda cut: ledger.mark_group_dispatched(
            cut,
            "g7",
            environment_instance_id="tools/replica-0",
        )
    )

    _mutate(lambda cut: ledger.prepare_for_restart(cut))

    current = ledger.get_group("g7").siblings[0].current_attempt
    assert current.status is RolloutAttemptStatus.ABANDONED


def test_turn_dispatch_requires_a_gym_owner() -> None:
    ledger = RolloutRecoveryLedger()
    _reserve(
        ledger,
        group_id="g7",
        admission_id="batch-7",
        prompt_id="7",
        prompt_payload=_prompt(),
        expected_generations=1,
        target_step=7,
        start_weight_version=6,
        restore_level=RecoveryTargetLevel.TURN,
        admitted=True,
    )

    with pytest.raises(ValueError, match="requires an environment checkpoint owner"):
        _mutate(lambda cut: ledger.mark_group_dispatched(cut, "g7"))


def test_prompt_group_restart_keeps_a_fully_sealed_group() -> None:
    ledger = RolloutRecoveryLedger()
    group = _reserve(
        ledger,
        group_id="g7",
        admission_id="batch-7",
        prompt_id="7",
        prompt_payload=_prompt(),
        expected_generations=2,
        target_step=7,
        start_weight_version=6,
        task_source="genrm_compare",
        restore_level=RecoveryTargetLevel.PROMPT_GROUP,
        admitted=True,
    )
    _mutate(lambda cut: ledger.mark_group_dispatched(cut, "g7"))
    results = {}
    for generation_index in range(2):
        gate_id = group.gate_rollout_id(generation_index)
        results[generation_index] = SiblingSealResult(
            gate_rollout_id=gate_id,
            receipt={
                "capture_key": gate_id,
                "manifest": [{"staging_key": f"g7/sibling-{generation_index}/call-0"}],
            },
            reward=1.0,
            mask_sample=False,
        )
    _mutate(lambda cut: ledger.mark_group_sealed(cut, "g7", results))

    state = ledger.state_dict()
    restored = RolloutRecoveryLedger.from_state_dict(state)
    _bind(restored, "g7", _prompt())

    assert restored.state_dict() == state

    _mutate(lambda cut: restored.prepare_for_restart(cut))

    assert restored.get_group("g7").sealed_generation_indices == [0, 1]
    assert restored.expected_staging_keys() == {
        "g7/sibling-0/call-0",
        "g7/sibling-1/call-0",
    }


def test_prompt_group_seal_is_atomic() -> None:
    ledger = RolloutRecoveryLedger()
    group = _reserve(
        ledger,
        group_id="g7",
        admission_id="batch-7",
        prompt_id="7",
        prompt_payload=_prompt(),
        expected_generations=2,
        target_step=7,
        start_weight_version=6,
        task_source="genrm_compare",
        restore_level=RecoveryTargetLevel.PROMPT_GROUP,
        admitted=True,
    )
    _mutate(lambda cut: ledger.mark_group_dispatched(cut, "g7"))
    gate_id = group.gate_rollout_id(0)
    partial = {
        0: SiblingSealResult(
            gate_rollout_id=gate_id,
            receipt={
                "capture_key": gate_id,
                "manifest": [{"staging_key": "g7/sibling-0/call-0"}],
            },
            reward=1.0,
            mask_sample=False,
        )
    }

    with pytest.raises(ValueError, match="requires every logical sibling"):
        _mutate(lambda cut: ledger.mark_group_sealed(cut, "g7", partial))

    assert [
        sibling.current_attempt.status for sibling in ledger.get_group("g7").siblings
    ] == [RolloutAttemptStatus.DISPATCHED, RolloutAttemptStatus.DISPATCHED]
    assert ledger.expected_staging_keys() == set()


@pytest.mark.parametrize("unknown_outcome", [False, True])
def test_checkpoint_rejects_ambiguous_finalization_state(
    unknown_outcome: bool,
) -> None:
    ledger = RolloutRecoveryLedger()
    group = _reserve(
        ledger,
        group_id="g7",
        admission_id="batch-7",
        prompt_id="7",
        prompt_payload=_prompt(),
        expected_generations=1,
        target_step=7,
        start_weight_version=6,
        task_source=None,
        restore_level=RecoveryTargetLevel.SIBLING,
        admitted=True,
    )
    _mutate(lambda cut: ledger.mark_group_dispatched(cut, "g7"))
    gate_id = group.gate_rollout_id(0)
    _mutate(
        lambda cut: ledger.mark_sibling_sealed(
            cut,
            "g7",
            generation_index=0,
            gate_rollout_id=gate_id,
            receipt={
                "capture_key": gate_id,
                "manifest": [{"staging_key": "g7/sibling-0/call-0"}],
            },
            reward=1.0,
            mask_sample=False,
        )
    )
    _mutate(lambda cut: ledger.mark_finalization_started(cut, "g7"))
    if unknown_outcome:
        _mutate(lambda cut: ledger.mark_finalization_unknown(cut, "g7"))

    with pytest.raises(RuntimeError, match="checkpoint-unsafe group states"):
        ledger.state_dict()


@pytest.mark.parametrize(
    ("field", "value", "error_fragment"),
    [
        ("restore_level", "banana", "invalid restore_level"),
        ("restore_level", None, "restore_level must be a string"),
        ("task_source", 123, "task_source must be a string or None"),
    ],
)
def test_restore_rejects_malformed_recovery_policy_fields(
    field: str, value: Any, error_fragment: str
) -> None:
    ledger = RolloutRecoveryLedger()
    _reserve(
        ledger,
        group_id="g7",
        admission_id="batch-7",
        prompt_id="7",
        prompt_payload=_prompt(),
        expected_generations=1,
        target_step=7,
        start_weight_version=6,
        task_source=None,
        restore_level=RecoveryTargetLevel.SIBLING,
        admitted=True,
    )
    state = ledger.state_dict()
    group_state = state["groups"][0]
    if value is None:
        del group_state[field]
    else:
        group_state[field] = value

    with pytest.raises(ValueError, match=error_fragment):
        _load(RolloutRecoveryLedger(), state)


@pytest.mark.parametrize("version", [1, ROLLOUT_RECOVERY_SCHEMA_VERSION + 1])
def test_restore_rejects_unsupported_schema_version(version: int) -> None:
    state = {
        "schema_version": version,
        "groups": [],
    }

    with pytest.raises(ValueError, match="Unsupported rollout-recovery schema"):
        _load(RolloutRecoveryLedger(), state)  # type: ignore[arg-type]


@pytest.mark.parametrize("version", [2, 3, 4, 5, 6, ROLLOUT_RECOVERY_SCHEMA_VERSION])
def test_restore_accepts_empty_compatible_sidecar(version: int) -> None:
    state = {
        "schema_version": version,
        "groups": [],
        "batch_shortfall": {},
        "steps_allowed_short": [],
        "sampler_stamps_target_steps": False,
    }
    if version >= 3:
        state.update(
            reward_settings=None,
            finalizer_metrics_by_group={},
            finalizer_rewards_by_group={},
        )
    parsed = parse_rollout_recovery_state(state)
    assert parsed.reward_settings is None
    assert parsed.finalizer_metrics_by_group == {}
    assert parsed.finalizer_rewards_by_group == {}
    assert len(RolloutRecoveryLedger.from_state_dict(parsed.ledger_state)) == 0
    assert parsed.batch_shortfall == {}
    assert parsed.sampler_stamps_target_steps is False


@pytest.mark.parametrize("version", [2, 3, 4, 5, 6, ROLLOUT_RECOVERY_SCHEMA_VERSION])
def test_restore_without_agent_name_preserves_sealed_inputs(version: int) -> None:
    state = _sealed_attempt_state()
    if version < 6:
        state = _pre_turn_recovery_state(state, version)
    else:
        state = _relabelled(state, version)
    for group in state["groups"]:
        group.pop("resolved_agent_name", None)
        group.pop("attribution_key", None)
        if version < 5:
            for sibling in group["siblings"]:
                for attempt in sibling["attempts"]:
                    attempt.pop("logical_selection")
    if version < 4:
        attempt = state["groups"][0]["siblings"][0]["attempts"][0]
        attempt["receipt"] = None
        attempt["staging_keys"] = []
    ledger = RolloutRecoveryLedger.from_state_dict(state)
    group_id = state["groups"][0]["group_id"]
    before = ledger.finalization_inputs(group_id)
    _mutate(lambda cut: ledger.prepare_for_restart(cut))
    assert ledger.get_group(group_id).resolved_agent_name is None
    assert ledger.finalization_inputs(group_id) == before
    _bind(ledger, group_id, _prompt())
    upgraded = ledger.state_dict()
    assert upgraded["schema_version"] == ROLLOUT_RECOVERY_SCHEMA_VERSION
    assert upgraded["groups"][0]["resolved_agent_name"] is None
    assert upgraded["groups"][0]["attribution_key"] is None


@pytest.mark.parametrize("version", [2, 3, 4, 5, 6])
def test_legacy_flat_checkpoint_restores_attribution_from_agent_name(
    version: int,
) -> None:
    state = _sealed_attempt_state()
    if version < 6:
        state = _written_by_schema(state, version)
    else:
        state = _relabelled(state, version)
    group_state = state["groups"][0]
    group_state["resolved_agent_name"] = "flat-agent"
    group_state.pop("attribution_key", None)
    if version < 4:
        attempt = group_state["siblings"][0]["attempts"][0]
        attempt["receipt"] = None
        attempt["staging_keys"] = []
    ledger = RolloutRecoveryLedger.from_state_dict(state)
    group_id = group_state["group_id"]
    before = ledger.finalization_inputs(group_id)
    _mutate(lambda cut: ledger.prepare_for_restart(cut))
    group = ledger.get_group(group_id)
    assert group.resolved_agent_name == "flat-agent"
    assert group.attribution_key == "flat-agent"
    assert ledger.finalization_inputs(group_id) == before
    _bind(ledger, group_id, _prompt())
    upgraded = ledger.state_dict()
    assert upgraded["schema_version"] == ROLLOUT_RECOVERY_SCHEMA_VERSION
    assert upgraded["groups"][0]["attribution_key"] == "flat-agent"


@pytest.mark.parametrize("granularity", list(RecoveryGranularity))
@pytest.mark.parametrize("materialized", [False, True])
def test_seal_rejects_conflicting_attribution_atomically(
    granularity, materialized
) -> None:
    ledger = RolloutRecoveryLedger()
    group = _reserve(
        ledger,
        group_id="g7",
        admission_id="batch-7",
        prompt_id="7",
        prompt_payload=_prompt(),
        expected_generations=2,
        target_step=7,
        start_weight_version=6,
        restore_level=RecoveryTargetLevel(granularity),
        admitted=True,
    )
    _mutate(lambda cut: ledger.mark_group_dispatched(cut, "g7"))
    results = {
        index: SiblingSealResult(
            gate_rollout_id=group.gate_rollout_id(index),
            receipt=None,
            reward=0.0,
            mask_sample=True,
            resolved_agent_name=None if materialized else f"agent-{index}",
            attribution_key=f"usersim:split-{index}" if materialized else None,
        )
        for index in range(2)
    }
    if granularity is RecoveryGranularity.SIBLING:
        _mutate(
            lambda cut: ledger.mark_sibling_sealed(
                cut, "g7", generation_index=0, **dataclasses.asdict(results[0])
            )
        )
        # Preserve the route even when only the first sibling survived restart.
        ledger = RolloutRecoveryLedger.from_state_dict(ledger.state_dict())
        _bind(ledger, "g7", _prompt())
        assert ledger.get_group("g7").resolved_agent_name == (
            None if materialized else "agent-0"
        )
        assert ledger.get_group("g7").attribution_key == (
            "usersim:split-0" if materialized else "agent-0"
        )
    before = ledger.state_dict()
    expected = "attribution keys" if materialized else "agents"
    with pytest.raises(ValueError, match=f"siblings resolved to different {expected}"):
        _mutate(
            lambda cut: (
                ledger.mark_group_sealed(cut, "g7", results)
                if granularity is RecoveryGranularity.PROMPT_GROUP
                else ledger.mark_sibling_sealed(
                    cut, "g7", generation_index=1, **dataclasses.asdict(results[1])
                )
            )
        )
    assert ledger.state_dict() == before


@pytest.mark.parametrize("agent_name", ["", 42, {"name": "agent"}])
def test_restore_rejects_invalid_resolved_agent_name(agent_name) -> None:
    state = _sealed_attempt_state()
    state["groups"][0]["resolved_agent_name"] = agent_name
    with pytest.raises(ValueError, match="resolved_agent_name"):
        RolloutRecoveryLedger.from_state_dict(state)


@pytest.mark.parametrize("attribution_key", ["", 42, {"name": "taskset"}])
def test_restore_rejects_invalid_attribution_key(attribution_key) -> None:
    state = _sealed_attempt_state()
    state["groups"][0]["attribution_key"] = attribution_key
    with pytest.raises(ValueError, match="attribution_key"):
        RolloutRecoveryLedger.from_state_dict(state)


def test_restore_rejects_non_list_groups() -> None:
    state = {
        "schema_version": ROLLOUT_RECOVERY_SCHEMA_VERSION,
        "groups": {},
    }

    with pytest.raises(ValueError, match="must contain a groups list"):
        _load(RolloutRecoveryLedger(), state)  # type: ignore[arg-type]


def test_restore_rejects_invalid_prompt_group_phase() -> None:
    ledger = RolloutRecoveryLedger()
    _reserve(
        ledger,
        group_id="g7",
        admission_id="batch-7",
        prompt_id="7",
        prompt_payload=_prompt(),
        expected_generations=1,
        target_step=7,
        start_weight_version=6,
        admitted=True,
    )
    state = ledger.state_dict()
    state["groups"][0]["phase"] = "unknown"

    with pytest.raises(ValueError, match="invalid prompt group phase"):
        _load(RolloutRecoveryLedger(), state)


def test_restore_rejects_inconsistent_shared_admission_state() -> None:
    ledger = RolloutRecoveryLedger()
    for idx in (7, 8):
        _reserve(
            ledger,
            group_id=f"g{idx}",
            admission_id="batch-7",
            prompt_id=str(idx),
            prompt_payload=_prompt(idx),
            expected_generations=1,
            target_step=7,
            start_weight_version=6,
            admitted=True,
        )
    state = ledger.state_dict()
    state["groups"][0]["target_step"] = None
    state["groups"][0]["phase"] = "reserved"

    with pytest.raises(ValueError, match="disagree on phase or target_step"):
        _load(RolloutRecoveryLedger(), state)


@pytest.mark.parametrize("granularity", list(RecoveryGranularity))
def test_reward_checks_seals_and_survives_checkpoint(granularity):
    from nemo_rl.experience.reward_penalties import RewardChecks, RewardLogContext

    ledger = RolloutRecoveryLedger()
    group = _reserve(
        ledger,
        prompt_id="7",
        prompt_payload=_prompt(),
        expected_generations=1,
        target_step=0,
        start_weight_version=4,
        group_id="g7",
        restore_level=RecoveryTargetLevel(granularity.value),
    )
    _mutate(lambda cut: ledger.mark_group_dispatched(cut, "g7"))
    rollout_id = group.gate_rollout_ids[0]
    evidence = RewardChecks(True, True, True)
    context = RewardLogContext("agent", '{"answer":"ok"}')
    result = SiblingSealResult(
        rollout_id,
        {"capture_key": rollout_id, "manifest": []},
        -2.0,
        False,
        evidence,
        context,
    )
    if granularity == RecoveryGranularity.SIBLING:

        def seal(e):
            _mutate(
                lambda cut: ledger.mark_sibling_sealed(
                    cut,
                    "g7",
                    generation_index=0,
                    gate_rollout_id=rollout_id,
                    receipt=result.receipt,
                    reward=result.reward,
                    mask_sample=False,
                    reward_checks=e,
                    reward_log_context=context,
                )
            )

        seal(evidence)
        seal(evidence)
        for field in dataclasses.fields(evidence):
            if field.name == "length_penalty":
                continue
            with pytest.raises(ValueError, match="conflicting duplicate"):
                seal(dataclasses.replace(evidence, **{field.name: False}))
    else:
        _mutate(lambda cut: ledger.mark_group_sealed(cut, "g7", {0: result}))
    state = ledger.state_dict()
    restored = RolloutRecoveryLedger.from_state_dict(state)
    _bind(restored, "g7", _prompt())
    assert restored.state_dict() == state
    assert restored.finalization_inputs("g7")[3] == [-2.0]
    assert restored.finalization_inputs("g7")[5] == [evidence]
    assert restored.finalization_inputs("g7")[6] == [context]


def test_checkpoint_preserves_pending_finalizer_metrics_independently_of_sealed_groups():
    metrics = {
        "canonical_group": {
            "finalize/invalid_row_rate": 0.5,
            "finalize/penalty_count/empty_final_answer": 1.0,
        }
    }
    state = build_rollout_recovery_state(
        RolloutRecoveryLedger(),
        batch_shortfall={},
        steps_allowed_short=set(),
        sampler_stamps_target_steps=True,
        finalizer_metrics_by_group=metrics,
    )
    parsed = parse_rollout_recovery_state(state)
    assert parsed.finalizer_metrics_by_group == metrics
    metrics["canonical_group"]["finalize/invalid_row_rate"] = 99.0
    assert (
        parsed.finalizer_metrics_by_group["canonical_group"][
            "finalize/invalid_row_rate"
        ]
        == 0.5
    )
    del state["finalizer_metrics_by_group"]
    with pytest.raises(ValueError, match="missing 'finalizer_metrics_by_group'"):
        parse_rollout_recovery_state(state)


def test_checkpoint_validates_reward_settings_and_observations():
    from nemo_rl.algorithms.grpo import RewardPenaltyConfig
    from nemo_rl.experience.reward_penalties import (
        CaptureRewardSettings,
        FinalizedReward,
        RewardLogContext,
    )

    settings = CaptureRewardSettings.from_configs(
        RewardPenaltyConfig(penalize_empty_final_answer=True), None, None
    )
    observation = FinalizedReward(
        "sample", "attempt", 0.0, RewardLogContext("agent", '{"answer":"empty"}')
    )
    state = build_rollout_recovery_state(
        RolloutRecoveryLedger(),
        batch_shortfall={},
        steps_allowed_short=set(),
        sampler_stamps_target_steps=True,
        reward_settings=settings,
        finalizer_rewards_by_group={"kept": [observation], "stale": [observation]},
        finalizer_metrics_by_group={
            "kept": {"finalize/invalid_row_rate": 0.0},
            "stale": {"finalize/invalid_row_rate": 0.0},
        },
        canonical_group_ids={"kept"},
    )
    parsed = parse_rollout_recovery_state(state)
    assert parsed.reward_settings == settings
    assert parsed.finalizer_rewards_by_group == {"kept": [observation]}
    assert set(parsed.finalizer_metrics_by_group) == {"kept"}
    saved_row = dict(state["finalizer_rewards_by_group"]["kept"][0])
    state["finalizer_rewards_by_group"]["kept"][0]["reward"] = "bad"
    with pytest.raises(ValueError, match="reward must be numeric"):
        parse_rollout_recovery_state(state)
    state["finalizer_rewards_by_group"] = {"orphan": [saved_row]}
    with pytest.raises(ValueError, match="matching group metrics"):
        parse_rollout_recovery_state(state)
    state["finalizer_rewards_by_group"] = {}
    state["reward_settings"]["version"] = 999
    with pytest.raises(ValueError, match="unsupported capture reward_settings"):
        parse_rollout_recovery_state(state)


@pytest.mark.parametrize(
    "key",
    ["reward_settings", "finalizer_metrics_by_group", "finalizer_rewards_by_group"],
)
def test_sidecar_requires_every_current_schema_key(key):
    state = build_rollout_recovery_state(
        RolloutRecoveryLedger(),
        batch_shortfall={},
        steps_allowed_short=set(),
        sampler_stamps_target_steps=True,
    )
    assert state["schema_version"] == ROLLOUT_RECOVERY_SCHEMA_VERSION
    assert parse_rollout_recovery_state(state).reward_settings is None
    del state[key]
    with pytest.raises(ValueError, match=f"missing {key!r}"):
        parse_rollout_recovery_state(state)


def _dispatched_turn_group(
    ledger: RolloutRecoveryLedger, *, generations: int = 2
) -> PromptGroupRecoveryRecord:
    group = _reserve(
        ledger,
        group_id="g7",
        admission_id="batch-7",
        prompt_id="7",
        prompt_payload=_prompt(),
        expected_generations=generations,
        target_step=7,
        start_weight_version=6,
        restore_level=RecoveryTargetLevel.TURN,
        admitted=True,
    )
    _mutate(
        lambda cut: ledger.mark_group_dispatched(
            cut, "g7", environment_instance_id="tools/replica-0"
        )
    )
    return group


@pytest.mark.parametrize(
    ("restore_level", "expected"),
    [(RecoveryTargetLevel.PREFIX, True), (RecoveryTargetLevel.TURN, False)],
)
def test_only_a_dispatched_prefix_attempt_grows_a_recoverable_prefix(
    restore_level: RecoveryTargetLevel, expected: bool
) -> None:
    """Decoding advances only dispatched prefix-level attempts between mutations."""
    ledger = RolloutRecoveryLedger()
    _reserve(
        ledger,
        group_id="g7",
        admission_id="batch-7",
        prompt_id="7",
        prompt_payload=_prompt(),
        expected_generations=2,
        target_step=7,
        start_weight_version=6,
        restore_level=restore_level,
        admitted=True,
    )
    assert not ledger.has_dispatched_generation_prefix()

    _mutate(
        lambda cut: ledger.mark_group_dispatched(
            cut, "g7", environment_instance_id="tools/replica-0"
        )
    )
    assert ledger.has_dispatched_generation_prefix() is expected

    _mutate(lambda cut: ledger.abandon_unsealed(cut, "g7"))
    assert not ledger.has_dispatched_generation_prefix()


def test_refused_fresh_dispatch_keeps_identity_and_leaves_gym_inventory() -> None:
    """Gym recorded nothing for a refused /run, so a checkpoint must not wait on it."""
    ledger = RolloutRecoveryLedger()
    group = _dispatched_turn_group(ledger)
    refused_attempt_id = group.siblings[1].current_attempt.attempt_id
    refused_rollout_id = group.gate_rollout_id(1)
    assert (
        len(ledger.environment_inventory({"tools/replica-0"})["tools/replica-0"]) == 2
    )

    _mutate(lambda cut: ledger.release_refused_dispatch(cut, "g7", generation_index=1))

    released = ledger.get_group("g7")
    attempt = released.siblings[1].current_attempt
    assert attempt.status is RolloutAttemptStatus.RESERVED
    assert attempt.attempt_id == refused_attempt_id
    assert released.gate_rollout_id(1) == refused_rollout_id
    assert (
        released.siblings[0].current_attempt.status is RolloutAttemptStatus.DISPATCHED
    )
    (remaining,) = ledger.environment_inventory({"tools/replica-0"})["tools/replica-0"]
    assert remaining == group.environment_episode(0)

    # The same attempt is re-sent once admission reopens.
    _mutate(
        lambda cut: ledger.mark_group_dispatched(
            cut, "g7", generation_indices=[1], environment_instance_id="tools/replica-0"
        )
    )
    assert (
        ledger.get_group("g7").siblings[1].current_attempt.status
        is RolloutAttemptStatus.DISPATCHED
    )


def test_refused_restored_turn_stays_gym_owned() -> None:
    """A restored turn waiting to be re-sent must keep its committed continuation."""
    ledger = RolloutRecoveryLedger()
    _dispatched_turn_group(ledger)
    restored = RolloutRecoveryLedger.from_state_dict(ledger.state_dict())
    episodes = restored.environment_inventory({"tools/replica-0"})["tools/replica-0"]
    _mutate(
        lambda cut: restored.prepare_for_restart(
            cut,
            continued_attempts={
                ("tools/replica-0", episode.rollout_id, episode.attempt)
                for episode in episodes
            },
        )
    )
    _mutate(
        lambda cut: restored.mark_group_dispatched(
            cut, "g7", environment_instance_id="tools/replica-0"
        )
    )

    _mutate(
        lambda cut: restored.release_refused_dispatch(cut, "g7", generation_index=1)
    )

    attempt = restored.get_group("g7").siblings[1].current_attempt
    assert attempt.status is RolloutAttemptStatus.RESERVED
    assert attempt.environment_attempt == 1
    assert (
        restored.get_group("g7").environment_episode(1)
        in restored.environment_inventory({"tools/replica-0"})["tools/replica-0"]
    )


def _restored_turn_group_with_task_index(task_index: int) -> RolloutRecoveryLedger:
    """Dispatch a turn group under ``task_index``, checkpoint it, and continue it."""
    ledger = RolloutRecoveryLedger()
    _reserve(
        ledger,
        group_id="g7",
        admission_id="batch-7",
        prompt_id="7",
        prompt_payload=_prompt(),
        expected_generations=2,
        target_step=7,
        start_weight_version=6,
        restore_level=RecoveryTargetLevel.TURN,
        admitted=True,
    )
    _mutate(
        lambda cut: ledger.mark_group_dispatched(
            cut,
            "g7",
            environment_instance_id="tools/replica-0",
            environment_task_indices={0: task_index, 1: task_index},
        )
    )
    restored = RolloutRecoveryLedger.from_state_dict(ledger.state_dict())
    _bind(restored, "g7", _prompt())
    episodes = restored.environment_inventory({"tools/replica-0"})["tools/replica-0"]
    _mutate(
        lambda cut: restored.prepare_for_restart(
            cut,
            continued_attempts={
                ("tools/replica-0", episode.rollout_id, episode.attempt)
                for episode in episodes
            },
        )
    )
    return restored


def test_continued_turn_keeps_the_task_index_it_was_dispatched_with() -> None:
    """Gym resumes a restored episode only for the task it recorded."""
    restored = _restored_turn_group_with_task_index(5)

    for sibling in restored.get_group("g7").siblings:
        assert sibling.current_attempt.environment_attempt == 1
        assert sibling.current_attempt.environment_task_index == 5

    _mutate(
        lambda cut: restored.mark_group_dispatched(
            cut,
            "g7",
            environment_instance_id="tools/replica-0",
            environment_task_indices={0: 5, 1: 5},
        )
    )
    assert all(
        sibling.current_attempt.environment_task_index == 5
        for sibling in restored.get_group("g7").siblings
    )


def test_continued_turn_refuses_a_new_task_index() -> None:
    restored = _restored_turn_group_with_task_index(5)

    with pytest.raises(ValueError, match="must keep its task index"):
        _mutate(
            lambda cut: restored.mark_group_dispatched(
                cut,
                "g7",
                environment_instance_id="tools/replica-0",
                environment_task_indices={0: 5, 1: 9},
            )
        )


def test_task_index_must_be_recorded_for_every_dispatched_row() -> None:
    ledger = RolloutRecoveryLedger()
    _reserve(
        ledger,
        group_id="g7",
        admission_id="batch-7",
        prompt_id="7",
        prompt_payload=_prompt(),
        expected_generations=2,
        target_step=7,
        start_weight_version=6,
        restore_level=RecoveryTargetLevel.TURN,
        admitted=True,
    )

    with pytest.raises(ValueError, match="must cover every dispatched"):
        _mutate(
            lambda cut: ledger.mark_group_dispatched(
                cut,
                "g7",
                environment_instance_id="tools/replica-0",
                environment_task_indices={0: 5},
            )
        )


def test_schema_9_attempts_restore_without_a_task_index() -> None:
    """A checkpoint from before the field restores; its continuations start over."""
    ledger = RolloutRecoveryLedger()
    _dispatched_turn_group(ledger)
    state = _relabelled(ledger.state_dict(), 9)

    restored = RolloutRecoveryLedger.from_state_dict(state)

    assert all(
        sibling.current_attempt.environment_task_index is None
        for sibling in restored.get_group("g7").siblings
    )


def test_current_schema_requires_the_task_index_field() -> None:
    ledger = RolloutRecoveryLedger()
    _dispatched_turn_group(ledger)
    state = ledger.state_dict()
    del state["groups"][0]["siblings"][0]["attempts"][0]["environment_task_index"]

    with pytest.raises(ValueError, match="missing environment_task_index"):
        RolloutRecoveryLedger.from_state_dict(state)


def test_refusal_requires_a_dispatched_attempt() -> None:
    ledger = RolloutRecoveryLedger()
    _dispatched_turn_group(ledger)
    _mutate(lambda cut: ledger.release_refused_dispatch(cut, "g7", generation_index=0))

    with pytest.raises(ValueError, match="only a dispatched rollout attempt"):
        _mutate(
            lambda cut: ledger.release_refused_dispatch(cut, "g7", generation_index=0)
        )


def test_dropping_a_dispatched_group_records_its_gym_episodes_for_retirement() -> None:
    """Gym keeps running what it admitted, so the next checkpoint must retire it."""
    abandoned_ledger = RolloutRecoveryLedger()
    abandoned = _dispatched_turn_group(abandoned_ledger)
    _mutate(lambda cut: abandoned_ledger.abandon_unsealed(cut, "g7"))

    discarded_ledger = RolloutRecoveryLedger()
    discarded = _dispatched_turn_group(discarded_ledger)
    _mutate(lambda cut: discarded_ledger.discard_group(cut, "g7"))

    for ledger, group in ((abandoned_ledger, abandoned), (discarded_ledger, discarded)):
        assert ledger.environment_retirements({"tools/replica-0"}) == {
            "tools/replica-0": tuple(
                sorted(group.environment_episode(index) for index in (0, 1))
            )
        }
    # Bookkeeping for this process's Gym executions, never persisted.
    reloaded = RolloutRecoveryLedger.from_state_dict(abandoned_ledger.state_dict())
    assert reloaded.environment_retirements({"tools/replica-0"}) == {
        "tools/replica-0": ()
    }


def test_attempts_that_never_reached_gym_are_not_retired() -> None:
    ledger = RolloutRecoveryLedger()
    _reserve(
        ledger,
        group_id="g7",
        admission_id="batch-7",
        prompt_id="7",
        prompt_payload=_prompt(),
        expected_generations=2,
        target_step=7,
        start_weight_version=6,
        restore_level=RecoveryTargetLevel.TURN,
        admitted=True,
    )
    _mutate(lambda cut: ledger.abandon_unsealed(cut, "g7"))

    assert ledger.environment_retirements({"tools/replica-0"}) == {
        "tools/replica-0": ()
    }


def test_dropping_a_restored_reserved_attempt_retires_its_restored_gym_state() -> None:
    ledger = RolloutRecoveryLedger()
    _dispatched_turn_group(ledger)
    restored = RolloutRecoveryLedger.from_state_dict(ledger.state_dict())
    episodes = restored.environment_inventory({"tools/replica-0"})["tools/replica-0"]
    _mutate(
        lambda cut: restored.prepare_for_restart(
            cut,
            continued_attempts={
                ("tools/replica-0", episode.rollout_id, episode.attempt)
                for episode in episodes
            },
        )
    )
    group = restored.get_group("g7")

    _mutate(lambda cut: restored.discard_group(cut, "g7"))

    retired = restored.environment_retirements({"tools/replica-0"})["tools/replica-0"]
    assert set(retired) == {group.environment_episode(index) for index in (0, 1)}
    assert {episode.attempt for episode in retired} == {1}


def test_mark_environment_retired_keeps_drops_recorded_after_the_retire_was_sent() -> (
    None
):
    ledger = RolloutRecoveryLedger()
    first = _dispatched_turn_group(ledger)
    _mutate(lambda cut: ledger.abandon_unsealed(cut, "g7"))
    sent = ledger.environment_retirements({"tools/replica-0"})

    later = _mutate(
        lambda cut: ledger.reserve_group(
            cut,
            group_id="g8",
            admission_id="batch-8",
            prompt_id="8",
            prompt_payload=_prompt(8),
            expected_generations=1,
            target_step=8,
            start_weight_version=7,
            restore_level=RecoveryTargetLevel.TURN,
            admitted=True,
        )
    )
    _mutate(
        lambda cut: ledger.mark_group_dispatched(
            cut, "g8", environment_instance_id="tools/replica-0"
        )
    )
    later = ledger.get_group("g8")
    _mutate(lambda cut: ledger.abandon_unsealed(cut, "g8"))

    ledger.mark_environment_retired(sent)

    assert ledger.environment_retirements({"tools/replica-0"}) == {
        "tools/replica-0": (later.environment_episode(0),)
    }
    assert (
        first.environment_episode(0)
        not in ledger.environment_retirements({"tools/replica-0"})["tools/replica-0"]
    )


def test_a_dropped_dispatch_is_queued_for_retirement_and_replaced() -> None:
    """A broken stream leaves the row running in Gym; its re-send needs a new ID."""
    ledger = RolloutRecoveryLedger()
    group = _dispatched_turn_group(ledger)

    _mutate(
        lambda cut: ledger.replace_dropped_dispatch(cut, "g7", generation_indices=[1])
    )

    assert ledger.environment_retirements({"tools/replica-0"}) == {
        "tools/replica-0": (group.environment_episode(1),)
    }
    replaced = ledger.get_group("g7")
    assert replaced.siblings[1].attempts[0].status is RolloutAttemptStatus.ABANDONED
    assert replaced.siblings[1].current_attempt.status is RolloutAttemptStatus.RESERVED
    assert replaced.gate_rollout_id(1) != group.gate_rollout_id(1)
    # The sibling that returned keeps its attempt and is not Gym-retired.
    assert replaced.gate_rollout_id(0) == group.gate_rollout_id(0)
    assert ledger.environment_inventory({"tools/replica-0"}) == {
        "tools/replica-0": (group.environment_episode(0),)
    }


def test_a_dropped_attempt_that_never_reached_gym_keeps_its_identity() -> None:
    ledger = RolloutRecoveryLedger()
    group = _dispatched_turn_group(ledger)
    _mutate(lambda cut: ledger.release_refused_dispatch(cut, "g7", generation_index=1))

    _mutate(
        lambda cut: ledger.replace_dropped_dispatch(cut, "g7", generation_indices=[1])
    )

    assert ledger.get_group("g7").gate_rollout_id(1) == group.gate_rollout_id(1)
    assert ledger.environment_retirements({"tools/replica-0"}) == {
        "tools/replica-0": ()
    }


def test_a_prompt_group_cannot_replace_one_dropped_sibling() -> None:
    ledger = RolloutRecoveryLedger()
    _reserve(
        ledger,
        group_id="g7",
        admission_id="batch-7",
        prompt_id="7",
        prompt_payload=_prompt(),
        expected_generations=2,
        target_step=7,
        start_weight_version=6,
        restore_level=RecoveryTargetLevel.PROMPT_GROUP,
        admitted=True,
    )
    _mutate(
        lambda cut: ledger.mark_group_dispatched(
            cut, "g7", environment_instance_id="tools/replica-0"
        )
    )

    with pytest.raises(ValueError, match="replaces the whole cohort"):
        _mutate(
            lambda cut: ledger.replace_dropped_dispatch(
                cut, "g7", generation_indices=[1]
            )
        )


def test_environment_episodes_still_held_looks_up_only_live_attempts() -> None:
    ledger = RolloutRecoveryLedger()
    group = _dispatched_turn_group(ledger)
    first, second = group.environment_episode(0), group.environment_episode(1)
    # Sibling 1's stream broke: its old attempt is abandoned and re-minted.
    _mutate(
        lambda cut: ledger.replace_dropped_dispatch(cut, "g7", generation_indices=[1])
    )

    held = ledger.environment_episodes_still_held(
        {
            "tools/replica-0": [
                first,
                second,
                GymCheckpointEpisode("not-a-rollout-id", 0),
            ],
            "tools/replica-1": [first],
        }
    )

    assert held == {"tools/replica-0": {first}, "tools/replica-1": set()}
    # It agrees with the full inventory it stands in for.
    inventory = ledger.environment_inventory({"tools/replica-0", "tools/replica-1"})
    assert held["tools/replica-0"] == set(inventory["tools/replica-0"]) & {
        first,
        second,
    }


def test_an_abandoned_episode_is_not_held_by_its_redispatched_replacement() -> None:
    """The on-wire reply drain must not wait on an episode a re-send replaced."""
    ledger = RolloutRecoveryLedger()
    group = _dispatched_turn_group(ledger)
    old = group.environment_episode(1)
    _mutate(
        lambda cut: ledger.replace_dropped_dispatch(cut, "g7", generation_indices=[1])
    )
    _mutate(
        lambda cut: ledger.mark_group_dispatched(
            cut,
            "g7",
            generation_indices=[1],
            environment_instance_id="tools/replica-0",
        )
    )
    new = ledger.get_group("g7").environment_episode(1)

    held = ledger.environment_episodes_still_held({"tools/replica-0": [old, new]})

    assert held == {"tools/replica-0": {new}}


@pytest.mark.parametrize("value", [None, {}, [True], [-1], [1.0], [1, 1]])
def test_checkpoint_rejects_invalid_short_step_permissions(value) -> None:
    state = _sidecar_state(RolloutRecoveryLedger())
    state["steps_allowed_short"] = value
    with pytest.raises((TypeError, ValueError), match="steps_allowed_short"):
        parse_rollout_recovery_state(state)


def test_checkpoint_requires_short_step_permissions_for_new_schema() -> None:
    state = _sidecar_state(RolloutRecoveryLedger())
    del state["steps_allowed_short"]
    with pytest.raises(ValueError, match="steps_allowed_short"):
        parse_rollout_recovery_state(state)
    state["schema_version"] = 7
    assert parse_rollout_recovery_state(state).steps_allowed_short == set()


@pytest.mark.nemo_gym
def test_length_penalty_metadata_survives_sealed_attempt_restore():
    from nemo_rl.experience.reward_penalties import RewardChecks
    from nemo_rl.utils.length_penalty import LengthPenaltyInput

    ledger = _forest_sealed_ledger()
    state = ledger.state_dict()
    sample = LengthPenaltyInput(
        "agent",
        2,
        4,
        False,
        False,
        [1.0, 1.0],
        [3.0, 5.0],
        {"total": {"a": 3, "b": 6, "f": 0.5}},
    )
    evidence = RewardChecks(False, True, False, sample)
    state["groups"][0]["siblings"][0]["attempts"][0]["reward_checks"] = (
        dataclasses.asdict(evidence)
    )
    restored = RolloutRecoveryLedger.from_state_dict(state)
    _bind(restored, "g7", _prompt())
    assert restored.state_dict() == state
    assert (
        restored.get_group("g7").siblings[0].current_attempt.reward_checks == evidence
    )


@pytest.mark.nemo_gym
@pytest.mark.parametrize(
    "capture_key,model_call_id",
    [("owner", "call0"), ("group_g0-attempt", "c1"), ("", "call0"), ("owner", "")],
)
def test_capture_staging_key_matches_gym(capture_key: str, model_call_id: str) -> None:
    from nemo_gym.token_id_capture.staging.records import staging_key

    if capture_key and model_call_id:
        assert _capture_staging_key(capture_key, model_call_id) == staging_key(
            capture_key, model_call_id
        )
        return
    for build in (staging_key, _capture_staging_key):
        with pytest.raises(ValueError, match="must be non-empty"):
            build(capture_key, model_call_id)


def test_forest_seal_keys_without_gym(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in [
        n for n in sys.modules if n == "nemo_gym" or n.startswith("nemo_gym.")
    ]:
        monkeypatch.setitem(sys.modules, name, None)
    monkeypatch.setitem(sys.modules, "nemo_gym", None)
    receipt = {
        "capture_key": "owner",
        "manifest": [
            {
                "model_call_id": "call0",
                "response_id": "r0",
                "staging_key": "owner/call0",
            }
        ],
        "attempted_call_ids": ["call0", "lost"],
    }
    selection = RolloutSelection(("r0",), (ActionOutputFlags(False, False),))
    assert _attempt_staging_keys("owner", receipt, selection) == [
        "owner/call0",
        "owner/lost",
    ]
