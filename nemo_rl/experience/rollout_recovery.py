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

"""Controller-owned lineage for recoverable token-capture prompt groups.

The ledger deliberately contains control-plane metadata only. Token tensors and
router-replay payloads remain in TQ. The versioned ``state_dict`` boundary here is
what the controller writes into ``rollout_recovery.pt`` at each checkpoint and
reads back on restore.
"""

from __future__ import annotations

import copy
import dataclasses
import uuid
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from enum import StrEnum
from typing import TYPE_CHECKING, Any, Literal, Optional, Self, TypeAlias

from nemo_rl.environments.checkpointing.interfaces import EnvironmentEpisode
from nemo_rl.experience.reward_penalties import (
    CaptureRewardSettings,
    FinalizedReward,
    RewardChecks,
    RewardLogContext,
    parse_reward_log_context,
)
from nemo_rl.utils.length_penalty import LengthPenaltyInput

if TYPE_CHECKING:
    from nemo_rl.algorithms.async_utils.replay_buffer import DataPlaneMutationCut
    from nemo_rl.data.interfaces import DatumSpec
    from nemo_rl.experience.rollout_reassembler import RolloutSelection

# Version 9 adds each sealed attempt's ``failure_kind``. Older ledgers
# predate it and load with ``failure_kind=None``. Version 11 adds the Forest
# selection's ``max_rows_per_rollout``; older selections load uncapped.
# Version 12 records the reward components of each sealed attempt.
ROLLOUT_RECOVERY_SCHEMA_VERSION = 12
# Schemas 2 to 5 predate turn-level recovery; they load through
# _upgrade_pre_turn_recovery_groups.
_PRE_TURN_RECOVERY_SCHEMA_VERSIONS = frozenset({2, 3, 4, 5})
# The first schema that records each attempt's environment task index.
_ENVIRONMENT_TASK_INDEX_SCHEMA_VERSION = 10
SUPPORTED_ROLLOUT_RECOVERY_SCHEMA_VERSIONS = {
    *_PRE_TURN_RECOVERY_SCHEMA_VERSIONS,
    6,
    7,
    8,
    9,
    10,
    11,
    ROLLOUT_RECOVERY_SCHEMA_VERSION,
}
ROLLOUT_RECOVERY_STATE_FILENAME = "rollout_recovery.pt"
RolloutRecoveryState: TypeAlias = dict[str, Any]

_LEDGER_STATE_FIELDS = frozenset({"schema_version", "groups"})
_SIDECAR_STATE_FIELDS = frozenset(
    {
        *_LEDGER_STATE_FIELDS,
        "batch_shortfall",
        "steps_allowed_short",
        "finalizer_metrics_by_group",
        "finalizer_rewards_by_group",
        "reward_settings",
        "sampler_stamps_target_steps",
        "multi_harness_routes",
    }
)
_GROUP_STATE_FIELDS = frozenset(
    {
        "group_id",
        "admission_id",
        "prompt_id",
        "prompt_ref",
        "task_source",
        "resolved_agent_name",
        "attribution_key",
        "restore_level",
        "expected_generations",
        "target_step",
        "start_weight_version",
        "status",
        "phase",
        "siblings",
    }
)
_PROMPT_REF_STATE_FIELDS = frozenset({"sample_id", "task_name"})
_SIBLING_STATE_FIELDS = frozenset({"generation_index", "attempts"})
# Attempt fields saved under a different key. They keep the keys they had
# before the ledger's environment fields were renamed, so checkpoints written
# before the rename still restore without a schema bump.
_ATTEMPT_STATE_KEYS = {
    "environment_instance_id": "gym_instance_id",
    "environment_attempt": "gym_attempt",
}
_ATTEMPT_STATE_FIELDS = frozenset(
    {
        "attempt_uuid",
        "status",
        "receipt",
        "reward",
        "mask_sample",
        "failure_kind",
        "reward_checks",
        "reward_log_context",
        "reward_components",
        "staging_keys",
        "logical_selection",
        "environment_task_index",
        *_ATTEMPT_STATE_KEYS.values(),
    }
)

_IMMUTABLE_RECEIPT_TYPES = frozenset(
    {str, bytes, int, float, bool, complex, type(None)}
)


def _copy_checkpoint_value(value: Any, memo: dict[int, Any] | None = None) -> Any:
    """Detach receipt containers while sharing immutable scalar leaves.

    Preserve shared containers and cycles within a receipt. Other types,
    including container subclasses, retain their custom deepcopy behavior.
    """
    value_type = type(value)
    if value_type in _IMMUTABLE_RECEIPT_TYPES:
        return value
    if memo is None:
        memo = {}
    identity = id(value)
    if identity in memo:
        return memo[identity]
    if value_type is dict:
        copied_dict: dict[Any, Any] = {}
        memo[identity] = copied_dict
        for key, item in value.items():
            copied_dict[_copy_checkpoint_value(key, memo)] = _copy_checkpoint_value(
                item, memo
            )
        return copied_dict
    if value_type is list:
        copied_list: list[Any] = []
        memo[identity] = copied_list
        copied_list.extend(_copy_checkpoint_value(item, memo) for item in value)
        return copied_list
    return copy.deepcopy(value, memo)


def _reward_checks_state(checks: RewardChecks) -> dict[str, Any]:
    """Project reward checks into an owned checkpoint dictionary."""
    if type(checks) is not RewardChecks:
        return dataclasses.asdict(checks)
    return {
        "duplicated_reasoning": _copy_checkpoint_value(checks.duplicated_reasoning),
        "empty_final_answer": _copy_checkpoint_value(checks.empty_final_answer),
        "low_effort": _copy_checkpoint_value(checks.low_effort),
        "length_penalty": dataclasses.asdict(checks.length_penalty)
        if checks.length_penalty is not None
        else None,
    }


def _reward_log_context_state(context: RewardLogContext) -> dict[str, Any]:
    """Copy the reward-log envelope while sharing immutable strings."""
    if type(context) is not RewardLogContext:
        return dataclasses.asdict(context)
    return {
        "agent_name": _copy_checkpoint_value(context.agent_name),
        "full_result_json": _copy_checkpoint_value(context.full_result_json),
    }


def _finalized_reward_state(reward: FinalizedReward) -> dict[str, Any]:
    """Project finalized rewards into the checkpoint schema."""
    if type(reward) is not FinalizedReward:
        return dataclasses.asdict(reward)
    return {
        "sample_id": _copy_checkpoint_value(reward.sample_id),
        "rollout_id": _copy_checkpoint_value(reward.rollout_id),
        "reward": _copy_checkpoint_value(reward.reward),
        "log_context": _reward_log_context_state(reward.log_context)
        if reward.log_context is not None
        else None,
    }


def _reject_unknown_fields(
    mapping: Mapping[Any, Any],
    *,
    expected: frozenset[str],
    context: str,
) -> None:
    """Reject fields that are not part of the current versioned schema."""
    unknown = set(mapping) - expected
    if unknown:
        raise ValueError(
            f"{context} contains unknown fields: {sorted(unknown, key=repr)!r}"
        )


def _upgrade_pre_turn_recovery_groups(raw_groups: list[Any]) -> list[Any]:
    """Rewrite schema 2 to 5 groups in the schema 6 shape.

    Those schemas recorded a group's retry unit as ``recovery_granularity``,
    whose values are also restore levels, and had no Gym turn state, so each
    attempt starts with none, as a fresh attempt does. Anything already in the
    schema 6 shape is refused rather than guessed at. Shapes this does not
    recognize pass through for ``_group_from_state`` to reject.
    """
    upgraded: list[Any] = []
    for raw_group in raw_groups:
        if not isinstance(raw_group, dict):
            upgraded.append(raw_group)
            continue
        if "restore_level" in raw_group or "recovery_granularity" not in raw_group:
            raise ValueError(
                "rollout-recovery group from schemas 2 to 5 must record "
                "recovery_granularity, not restore_level"
            )
        raw_granularity = raw_group["recovery_granularity"]
        try:
            RecoveryGranularity(raw_granularity)
        except ValueError as error:
            raise ValueError(
                f"invalid recovery_granularity={raw_granularity!r}"
            ) from error
        group = {
            key: value
            for key, value in raw_group.items()
            if key != "recovery_granularity"
        }
        group["restore_level"] = raw_granularity
        siblings = raw_group.get("siblings")
        if isinstance(siblings, list):
            group["siblings"] = [
                {
                    **sibling,
                    "attempts": [
                        _upgrade_pre_turn_recovery_attempt(attempt)
                        for attempt in sibling["attempts"]
                    ],
                }
                if isinstance(sibling, dict)
                and isinstance(sibling.get("attempts"), list)
                else sibling
                for sibling in siblings
            ]
        upgraded.append(group)
    return upgraded


def _upgrade_pre_turn_recovery_attempt(raw_attempt: Any) -> Any:
    if not isinstance(raw_attempt, dict):
        return raw_attempt
    if "gym_instance_id" in raw_attempt or "gym_attempt" in raw_attempt:
        raise ValueError(
            "rollout-recovery attempt from schemas 2 to 5 cannot carry Gym turn state"
        )
    return {**raw_attempt, "gym_instance_id": None, "gym_attempt": 0}


class PromptGroupPhase(StrEnum):
    """Durable sampler-admission phase for an unfinished prompt group."""

    RESERVED = "reserved"
    ADMITTED = "admitted"


class RecoveryGranularity(StrEnum):
    """Unit retried after a live rollout failure."""

    SIBLING = "sibling"
    PROMPT_GROUP = "prompt_group"


class RecoveryTargetLevel(StrEnum):
    """Finest requested restart boundary for an unfinished rollout."""

    PREFIX = "prefix"
    TURN = "turn"
    SIBLING = "sibling"
    PROMPT_GROUP = "prompt_group"

    @property
    def granularity(self) -> RecoveryGranularity:
        """``prompt_group`` retries every sibling; finer levels keep sealed ones."""
        return (
            RecoveryGranularity.PROMPT_GROUP
            if self is RecoveryTargetLevel.PROMPT_GROUP
            else RecoveryGranularity.SIBLING
        )

    @property
    def rank(self) -> int:
        """0 for ``prefix``; a larger rank restarts more work. Follows declaration order."""
        return list(RecoveryTargetLevel.__members__.values()).index(self)

    @property
    def requires_environment_checkpoint(self) -> bool:
        """Whether recovery needs environment checkpoint state for the active episode."""
        return self in {RecoveryTargetLevel.PREFIX, RecoveryTargetLevel.TURN}

    @property
    def preserves_generation_prefix(self) -> bool:
        """Whether recovery continues an active model call from decoded tokens."""
        return self is RecoveryTargetLevel.PREFIX


class RolloutAttemptStatus(StrEnum):
    """Lifecycle of one physical Gate execution attempt."""

    RESERVED = "reserved"
    DISPATCHED = "dispatched"
    SEALED = "sealed"
    FAILED = "failed"
    ABANDONED = "abandoned"


class PromptGroupStatus(StrEnum):
    """Ownership lifecycle of one logical prompt group."""

    GENERATING = "generating"
    READY_TO_FINALIZE = "ready_to_finalize"
    FINALIZING = "finalizing"
    FINALIZATION_UNKNOWN = "finalization_unknown"


@dataclass(frozen=True)
class PromptRef:
    """Small durable locator for a prompt owned by the input dataset.

    The persistence layer will resolve this reference and validate the dataset
    identity before redispatch. The full ``DatumSpec`` is runtime-only state and
    is deliberately excluded from the serialized ledger.
    """

    sample_id: str
    task_name: Optional[str] = None

    def __post_init__(self) -> None:
        if not self.sample_id:
            raise ValueError("prompt sample_id must not be empty")


def validate_prompt_identity(
    prompt_ref: PromptRef,
    prompt_payload: DatumSpec,
    *,
    group_id: str,
) -> None:
    """Require a runtime prompt to resolve the ledger's durable dataset key."""
    sample_id = prompt_payload.get("idx")
    if isinstance(sample_id, bool) or not isinstance(sample_id, int):
        raise ValueError(
            f"recovery group {group_id!r} prompt payload must contain an integer idx"
        )
    if str(sample_id) != prompt_ref.sample_id:
        raise ValueError(
            f"recovery group {group_id!r} resolved sample_id={sample_id!r}; "
            f"expected {prompt_ref.sample_id!r}"
        )
    task_name = prompt_payload.get("task_name")
    if task_name is not None and not isinstance(task_name, str):
        raise TypeError("prompt task_name must be a string or None")
    if task_name != prompt_ref.task_name:
        raise ValueError(
            f"recovery group {group_id!r} resolved task_name={task_name!r}; "
            f"expected {prompt_ref.task_name!r}"
        )


@dataclass
class RolloutAttemptRecord:
    """One physical attempt for a stable logical sibling."""

    attempt_uuid: uuid.UUID
    status: RolloutAttemptStatus
    receipt: Optional[dict[str, Any]] = None
    reward: Optional[float] = None
    mask_sample: Optional[bool] = None
    # The environment's top-level failure_kind, if any. Finalization reads it
    # to tell infrastructure failures from policy-caused masks under
    # grpo.masked_reward_policy=exclude_infra.
    failure_kind: Optional[str] = None
    reward_checks: RewardChecks | None = None
    reward_log_context: RewardLogContext | None = None
    reward_components: Optional[dict[str, float]] = None
    staging_keys: list[str] = field(default_factory=list)
    logical_selection: RolloutSelection | None = None
    environment_instance_id: Optional[str] = None
    environment_attempt: int = 0
    # The Gym task index (``_ng_task_index``) this attempt was dispatched with.
    # A row without its own task ID takes its Gym task ID from it, and Gym
    # resumes a restored episode only for the task it recorded, so a continued
    # attempt is re-sent with the same index.
    environment_task_index: Optional[int] = None

    @property
    def attempt_id(self) -> str:
        """Return the compact external representation of this attempt UUID."""
        return self.attempt_uuid.hex

    @property
    def holds_environment_state(self) -> bool:
        """A dispatched or reserved restored attempt may have live environment state."""
        return self.status is RolloutAttemptStatus.DISPATCHED or (
            self.status is RolloutAttemptStatus.RESERVED
            and self.environment_attempt > 0
        )


@dataclass
class RolloutSiblingRecord:
    """One stable GRPO generation slot and its physical attempts."""

    generation_index: int
    attempts: list[RolloutAttemptRecord]

    @property
    def current_attempt(self) -> RolloutAttemptRecord:
        if not self.attempts:
            raise RuntimeError(
                f"generation index {self.generation_index} has no attempts"
            )
        return self.attempts[-1]


@dataclass
class PromptGroupRecoveryRecord:
    """Lineage and ownership for one logical prompt group."""

    group_id: str
    admission_id: str
    prompt_id: str
    prompt_ref: PromptRef
    task_source: Optional[str]
    restore_level: RecoveryTargetLevel
    runtime_prompt_payload: Optional[DatumSpec]
    expected_generations: int
    target_step: Optional[int]
    start_weight_version: int
    siblings: list[RolloutSiblingRecord]
    phase: PromptGroupPhase
    status: PromptGroupStatus = PromptGroupStatus.GENERATING
    # Flat-row agent identity is retained for compatibility. Materialized tasks
    # have taskset attribution instead of a single agent.
    resolved_agent_name: Optional[str] = None
    # Sealed with receipts so all-sealed recovery retains teacher/metric routing.
    attribution_key: Optional[str] = None

    @property
    def recovery_granularity(self) -> RecoveryGranularity:
        """The unit retried after a live failure, set by the restore level."""
        return self.restore_level.granularity

    @property
    def prompt_payload(self) -> DatumSpec:
        """Return the runtime prompt required to redispatch unfinished work."""
        if self.runtime_prompt_payload is None:
            raise RuntimeError(
                f"recovery group {self.group_id!r} has not rehydrated prompt "
                f"sample_id={self.prompt_ref.sample_id!r}"
            )
        return self.runtime_prompt_payload

    @property
    def logical_rollout_ids(self) -> list[str]:
        return [
            self.logical_rollout_id(sibling.generation_index)
            for sibling in self.siblings
        ]

    @property
    def gate_rollout_ids(self) -> list[str]:
        return [
            self.gate_rollout_id(sibling.generation_index) for sibling in self.siblings
        ]

    def logical_rollout_id(self, generation_index: int) -> str:
        """Derive the stable sibling ID instead of storing another UUID string."""
        return f"{self.group_id}_g{generation_index}"

    def gate_rollout_id(self, generation_index: int) -> str:
        """Return one environment episode's string form, as a rollout row carries it.

        Durable checkpoint state uses :meth:`environment_episode`; this is its
        capture key (see ``EnvironmentEpisode.capture_key``).
        """
        return self.environment_episode(generation_index).capture_key

    def environment_episode(self, generation_index: int) -> EnvironmentEpisode:
        """Return one sibling's base rollout ID and environment attempt number."""
        sibling = self.siblings[generation_index]
        return EnvironmentEpisode(
            f"{self.logical_rollout_id(generation_index)}"
            f"_a{sibling.current_attempt.attempt_id}",
            sibling.current_attempt.environment_attempt,
        )

    @property
    def sealed_generation_indices(self) -> list[int]:
        return [
            sibling.generation_index
            for sibling in self.siblings
            if sibling.current_attempt.status == RolloutAttemptStatus.SEALED
        ]

    @property
    def continued_generation_indices(self) -> list[int]:
        """Siblings a restart continues from environment state, not their prompt."""
        return [
            sibling.generation_index
            for sibling in self.siblings
            if sibling.current_attempt.status is RolloutAttemptStatus.RESERVED
            and sibling.current_attempt.environment_attempt > 0
        ]


@dataclass(frozen=True)
class ParsedRolloutRecoveryState:
    """Validated controller and ledger state loaded from one checkpoint sidecar."""

    ledger_state: RolloutRecoveryState
    batch_shortfall: dict[int, int]
    steps_allowed_short: set[int]
    sampler_stamps_target_steps: Optional[bool]
    finalizer_metrics_by_group: dict[str, dict[str, float]]
    finalizer_rewards_by_group: dict[str, list[FinalizedReward]]
    reward_settings: CaptureRewardSettings | None
    # The env.nemo_gym.multi_harness routes the run resolved, or None without them.
    multi_harness_routes: dict[str, Any] | None = None


@dataclass(frozen=True)
class SiblingSealResult:
    """One terminal sibling result waiting for an atomic prompt-group seal."""

    gate_rollout_id: str
    # None is an explicit terminal capture failure. The finalizer turns it
    # into a masked placeholder, matching the base token-capture contract.
    receipt: Optional[dict[str, Any]]
    reward: float
    mask_sample: bool
    reward_checks: RewardChecks | None = None
    reward_log_context: RewardLogContext | None = None
    failure_kind: Optional[str] = None
    logical_selection: RolloutSelection | None = None
    resolved_agent_name: Optional[str] = field(default=None, kw_only=True)
    attribution_key: Optional[str] = field(default=None, kw_only=True)
    reward_components: Optional[dict[str, float]] = field(default=None, kw_only=True)


class UnresolvedCaptureAcknowledgement(ValueError):
    """Capture custody is ambiguous; stop rather than redispatch or discard it."""


def _holds_environment_episode(
    record: PromptGroupRecoveryRecord, sibling: RolloutSiblingRecord
) -> bool:
    """Whether this sibling's current attempt is live turn/prefix environment state."""
    return (
        record.status is PromptGroupStatus.GENERATING
        and record.restore_level.requires_environment_checkpoint
        and sibling.current_attempt.holds_environment_state
    )


def _parse_environment_rollout_id(rollout_id: str) -> Optional[tuple[str, int]]:
    """Invert :meth:`PromptGroupRecoveryRecord.environment_episode`'s rollout ID.

    The ID is ``{group_id}_g{generation_index}_a{attempt_id}``. The index and
    the hex attempt ID never contain ``_``, so splitting from the right is
    unambiguous; callers still confirm the match against the live record.
    """
    logical_rollout_id, separator, _ = rollout_id.rpartition("_a")
    if not separator:
        return None
    group_id, separator, generation_index = logical_rollout_id.rpartition("_g")
    if not separator or not generation_index.isdigit():
        return None
    return group_id, int(generation_index)


# Receives each ledger transition as ``sink(event, **fields)``; see
# ``RolloutRecoveryLedger.set_event_sink``.
RolloutEventSink: TypeAlias = Callable[..., None]


def _new_attempt() -> RolloutAttemptRecord:
    return RolloutAttemptRecord(
        attempt_uuid=uuid.uuid4(),
        status=RolloutAttemptStatus.RESERVED,
    )


def _capture_staging_key(capture_key: str, model_call_id: str) -> str:
    """Gym's default staging key for one captured call.

    The controller venv may not install the nemo_gym extra. Without Gym this
    builds the same key, with the same check for empty values.
    """
    try:
        # Deferred: nemo_gym is an optional extra.
        from nemo_gym.token_id_capture.staging.records import staging_key
    except ModuleNotFoundError:
        if not capture_key or not model_call_id:
            raise ValueError("capture_key and model_call_id must be non-empty")
        return f"{capture_key}/{model_call_id}"
    return staging_key(capture_key, model_call_id)


def _receipt_staging_keys(receipt: Optional[dict[str, Any]]) -> list[str]:
    """Validate a terminal Gate receipt and return its ordered staging keys."""
    if receipt is None:
        return []
    pending = set(receipt.get("pending_call_ids", []))
    if pending and not receipt.get("capture_poisoned"):
        raise UnresolvedCaptureAcknowledgement(
            "Capture acknowledgement is unresolved; preserve staging until reconciliation: "
            f"capture_key={receipt.get('capture_key')!r}, pending_calls={len(pending)}"
        )
    manifest = receipt.get("manifest")
    if not isinstance(manifest, list):
        raise ValueError("sealed rollout receipt must contain a manifest list")
    staging_keys: list[str] = []
    for entry in manifest:
        if not isinstance(entry, dict) or not isinstance(entry.get("staging_key"), str):
            raise ValueError(
                "sealed rollout receipt manifest entries must contain string "
                "staging_key values"
            )
        staging_keys.append(entry["staging_key"])
    owner = receipt.get("capture_key", "")
    if not pending.issubset(receipt.get("attempted_call_ids", [])) or any(
        entry.get("model_call_id") in pending for entry in manifest
    ):
        raise ValueError("Pending calls must be attempted and uncommitted")
    for call_id in receipt.get("attempted_call_ids", []):
        if not isinstance(call_id, str) or not call_id or "/" in call_id:
            raise ValueError("Invalid attempted capture call identity")
        # Abandoned calls remain isolated by the attempt UUID. A worker may
        # still write them; leave those rows for staging-partition teardown,
        # as on the existing abandoned-dispatch path.
        if call_id not in pending:
            staging_keys.append(_capture_staging_key(owner, call_id))
    return list(dict.fromkeys(staging_keys))


def _owned_staging_key(
    owner: str, model_call_id: str, source_capture_key: str | None
) -> str | None:
    """Return the staging key one manifest call of ``owner``'s receipt must have.

    A call ``owner`` made is staged under ``owner``. A restore that continued
    the episode as ``owner`` carries earlier calls over, each stamped with the
    attempt that staged it in ``source_capture_key``. Gym's rebuild owns that
    rule (``_staging_owner``); this calls it so the two cannot drift. The
    ledger checks raw dicts, so plain namespaces stand in for Gym's models.
    Returns None when Gym refuses the stamp.
    """
    if source_capture_key is None:
        return _capture_staging_key(owner, model_call_id)
    from types import SimpleNamespace

    from nemo_gym.token_id_capture.staging.rebuild import (
        ReceiptVerificationError,
        _staging_owner,
    )
    from nemo_gym.token_id_capture.staging.records import staging_key

    try:
        source = _staging_owner(
            SimpleNamespace(capture_key=owner),
            SimpleNamespace(
                source_capture_key=source_capture_key, model_call_id=model_call_id
            ),
        )
    except ReceiptVerificationError:
        return None
    return staging_key(source, model_call_id)


def _attempt_staging_keys(
    gate_id: str,
    receipt: dict[str, Any] | None,
    selection: RolloutSelection | None,
) -> list[str]:
    """Prove cleanup custody now; leave selection/chain proofs to the finalizer."""
    if receipt is not None and receipt.get("capture_key") != gate_id:
        raise ValueError(
            "sealed receipt identity mismatch: "
            f"expected {gate_id!r}, receipt has {receipt.get('capture_key')!r}"
        )
    keys = _receipt_staging_keys(receipt)
    if selection is not None:
        # Round-trip validation also rejects tensor or malformed selection metadata.
        _selection_from_state(dataclasses.asdict(selection))
        if receipt is None:
            raise ValueError(
                f"Forest recovery requires an ordinary capture receipt: {gate_id=}"
            )
        if not selection.response_ids and not receipt.get("capture_poisoned"):
            raise ValueError(
                f"Empty Forest selection requires poisoned capture: {gate_id=}"
            )
        for entry in receipt["manifest"]:
            call_id = entry.get("model_call_id")
            if (
                not isinstance(call_id, str)
                or not call_id
                or "/" in call_id
                or entry["staging_key"]
                != _owned_staging_key(gate_id, call_id, entry.get("source_capture_key"))
            ):
                raise ValueError(
                    "Forest recovery has foreign staging ownership: "
                    f"{gate_id=}, staging_key={entry['staging_key']!r}"
                )
        manifest_keys = [entry["staging_key"] for entry in receipt["manifest"]]
        if len(manifest_keys) != len(set(manifest_keys)):
            raise ValueError(
                f"Forest recovery has duplicate staging ownership: {gate_id=}"
            )
    return keys


def _selection_from_state(raw: Any) -> RolloutSelection | None:
    """Restore the existing selection type from weights-only-safe metadata."""
    if raw is None:
        return None
    # Ordinary recovery need not import the optional capture/reassembly stack.
    from nemo_rl.experience.rollout_reassembler import (
        ActionOutputFlags,
        RolloutSelection,
    )

    expected_fields = {field.name for field in dataclasses.fields(RolloutSelection)}
    if not isinstance(raw, dict) or set(raw) != expected_fields:
        raise ValueError(
            "Forest recovery selection must contain every descriptor field: "
            f"expected={sorted(expected_fields)}, "
            f"found={sorted(map(str, raw)) if isinstance(raw, dict) else type(raw).__name__}"
        )
    responses, flags = raw["response_ids"], raw["action_flags"]
    if (
        not isinstance(responses, tuple)
        or not all(isinstance(response, str) and response for response in responses)
        or len(set(responses)) != len(responses)
        or not isinstance(flags, tuple)
        or len(flags) != len(responses)
        or not isinstance(raw["truncated"], bool)
        or any(
            not isinstance(flag, dict)
            or set(flag)
            != {field.name for field in dataclasses.fields(ActionOutputFlags)}
            or not all(isinstance(value, bool) for value in flag.values())
            for flag in flags
        )
    ):
        raise ValueError(
            "Forest recovery selection has invalid response IDs or action flags"
        )
    selection_state: dict[str, Any] = {
        **raw,
        "action_flags": tuple(ActionOutputFlags(**flag) for flag in flags),
    }
    return RolloutSelection(**selection_state)


class RolloutRecoveryLedger:
    """In-memory source of truth for token-capture rollout ownership.

    Controller-owned mutations require a live data-plane cut so lineage cannot
    change outside the checkpoint barrier's consistent snapshot boundary.
    """

    def __init__(self) -> None:
        self._groups: dict[str, PromptGroupRecoveryRecord] = {}
        # Environment episodes RL dropped after the environment may have
        # admitted them, by owning environment instance. In memory only: they
        # belong to this process's environment executions and must be retired
        # before the next checkpoint commit.
        self._environment_retirements: dict[str, set[EnvironmentEpisode]] = {}
        # Finished rollouts the environment still refuses by rollout ID, by
        # owning environment instance: retired ones, and restored ones whose
        # continued attempt sealed. The environment's marks live in its
        # processes, so these stay in memory too.
        self._environment_forgets: dict[str, set[EnvironmentEpisode]] = {}
        self._event_sink: Optional[RolloutEventSink] = None

    def set_event_sink(self, sink: Optional[RolloutEventSink]) -> None:
        """Report every attempt and group transition to ``sink``, or stop with ``None``.

        Restoring the ledger from a checkpoint reports nothing; the restart that
        follows reports which interrupted attempts resume and which start over.
        """
        self._event_sink = sink

    def _emit(
        self,
        event: str,
        record: PromptGroupRecoveryRecord,
        generation_index: Optional[int] = None,
        **fields: Any,
    ) -> None:
        if self._event_sink is None:
            return
        if generation_index is not None:
            sibling = record.siblings[generation_index]
            attempt = sibling.current_attempt
            fields = {
                "generation_index": generation_index,
                "attempt": len(sibling.attempts) - 1,
                "environment_attempt": attempt.environment_attempt,
                "environment_instance_id": attempt.environment_instance_id,
                **fields,
            }
        if record.prompt_ref.task_name is not None:
            fields = {**fields, "task_name": record.prompt_ref.task_name}
        self._event_sink(
            event, group_id=record.group_id, prompt_id=record.prompt_id, **fields
        )

    def groups(self) -> list[PromptGroupRecoveryRecord]:
        return [self._copy_group(group) for group in self._groups.values()]

    def reserve_group(
        self,
        cut: DataPlaneMutationCut,
        *,
        prompt_id: str,
        prompt_payload: DatumSpec,
        expected_generations: int,
        target_step: Optional[int],
        start_weight_version: int,
        task_source: Optional[str] = None,
        restore_level: RecoveryTargetLevel = RecoveryTargetLevel.SIBLING,
        admitted: bool = True,
        group_id: Optional[str] = None,
        admission_id: Optional[str] = None,
        prompt_ref: Optional[PromptRef] = None,
    ) -> PromptGroupRecoveryRecord:
        """Create one logical group and its first physical sibling attempts."""
        cut.require_live()
        if not prompt_id:
            raise ValueError("prompt_id must not be empty")
        if prompt_ref is None:
            task_name = prompt_payload.get("task_name")
            if task_name is not None and not isinstance(task_name, str):
                raise TypeError("prompt task_name must be a string or None")
            prompt_ref = PromptRef(sample_id=prompt_id, task_name=task_name)
        if prompt_ref.sample_id != prompt_id:
            raise ValueError(
                "dataset prompt reference must match prompt_id: "
                f"{prompt_ref.sample_id!r} != {prompt_id!r}"
            )
        if expected_generations < 1:
            raise ValueError("expected_generations must be at least one")
        group_id = group_id or str(uuid.uuid4())
        if group_id in self._groups:
            raise ValueError(f"duplicate recovery group_id={group_id!r}")
        admission_id = admission_id or group_id
        if not admission_id:
            raise ValueError("admission_id must not be empty")
        siblings = []
        for generation_index in range(expected_generations):
            siblings.append(
                RolloutSiblingRecord(
                    generation_index=generation_index,
                    attempts=[_new_attempt()],
                )
            )
        record = PromptGroupRecoveryRecord(
            group_id=group_id,
            admission_id=admission_id,
            prompt_id=prompt_id,
            prompt_ref=prompt_ref,
            task_source=task_source,
            restore_level=restore_level,
            # Retain the immutable dataloader sample by reference instead of copying
            # a potentially 131k-token payload. This cache is never serialized and
            # is released as soon as canonical rows take over recovery ownership.
            runtime_prompt_payload=prompt_payload,
            expected_generations=expected_generations,
            target_step=target_step,
            start_weight_version=start_weight_version,
            siblings=siblings,
            phase=(
                PromptGroupPhase.ADMITTED if admitted else PromptGroupPhase.RESERVED
            ),
        )
        self._groups[group_id] = record
        self._emit(
            "group_reserved",
            record,
            admission_id=admission_id,
            target_step=target_step,
            admitted=admitted,
            restore_level=restore_level.value,
            expected_generations=expected_generations,
        )
        return self._copy_group(record)

    def mark_group_admitted(
        self,
        cut: DataPlaneMutationCut,
        group_id: str,
        *,
        target_step: Optional[int],
        start_weight_version: int,
    ) -> None:
        """Commit sampler admission without replacing sibling lineage."""
        cut.require_live()
        record = self._require_group(group_id)
        if record.phase is not PromptGroupPhase.RESERVED:
            raise ValueError(
                f"recovery group {group_id!r} is already {record.phase.value}"
            )
        record.target_step = target_step
        record.start_weight_version = start_weight_version
        record.phase = PromptGroupPhase.ADMITTED
        self._emit("group_admitted", record, target_step=target_step)

    def bind_runtime_prompt(
        self,
        cut: DataPlaneMutationCut,
        group_id: str,
        prompt_payload: DatumSpec,
    ) -> None:
        """Attach a dataset-reconstructed prompt after identity validation."""
        cut.require_live()
        record = self._require_group(group_id)
        validate_prompt_identity(
            record.prompt_ref,
            prompt_payload,
            group_id=group_id,
        )
        record.runtime_prompt_payload = prompt_payload

    def prepare_for_restart(
        self,
        cut: DataPlaneMutationCut,
        *,
        continued_attempts: Optional[set[tuple[str, str, int]]] = None,
    ) -> None:
        """Apply each group's persisted restore policy to interrupted attempts.

        ``continued_attempts`` contains ``(instance_id, rollout_id, attempt)``
        triples the environment backend restored. Those attempts are re-issued
        as the environment's next attempt while keeping the same RL attempt and
        TQ lineage.
        """
        cut.require_live()
        self.assert_checkpoint_safe()
        restored = continued_attempts or set()
        consumed_restores: set[tuple[str, str, int]] = set()
        for record in self._groups.values():
            if record.status is PromptGroupStatus.GENERATING:
                if record.recovery_granularity is RecoveryGranularity.PROMPT_GROUP:
                    self._abandon_entire_group(record, reason="restart")
                else:
                    for sibling in record.siblings:
                        attempt = sibling.current_attempt
                        if attempt.status in {
                            RolloutAttemptStatus.SEALED,
                            # Given up before the stop; already reported.
                            RolloutAttemptStatus.ABANDONED,
                            RolloutAttemptStatus.FAILED,
                        }:
                            continue
                        episode = record.environment_episode(sibling.generation_index)
                        restore_key = (
                            attempt.environment_instance_id or "",
                            episode.rollout_id,
                            episode.attempt,
                        )
                        if (
                            record.restore_level.requires_environment_checkpoint
                            and attempt.status
                            in {
                                RolloutAttemptStatus.DISPATCHED,
                                RolloutAttemptStatus.RESERVED,
                            }
                            and attempt.environment_instance_id is not None
                            and restore_key in restored
                        ):
                            attempt.environment_attempt += 1
                            attempt.status = RolloutAttemptStatus.RESERVED
                            consumed_restores.add(restore_key)
                            self._emit(
                                "attempt_resumed", record, sibling.generation_index
                            )
                            continue
                        # A reserved restored attempt continues environment state; one
                        # this restart did not restore again starts over.
                        if (
                            attempt.status is RolloutAttemptStatus.RESERVED
                            and attempt.environment_attempt == 0
                        ):
                            continue
                        attempt.status = RolloutAttemptStatus.ABANDONED
                        self._emit(
                            "attempt_abandoned",
                            record,
                            sibling.generation_index,
                            reason="restart",
                        )
        unused_restores = restored - consumed_restores
        if unused_restores:
            raise ValueError(
                "environment restored episodes are not owned by dispatched environment-state "
                f"rollouts: {sorted(unused_restores)!r}"
            )

    def _abandon_entire_group(
        self, record: PromptGroupRecoveryRecord, *, reason: str
    ) -> None:
        """Discard every current sibling when an incomplete group is atomic.

        Sealed staging rows become unreferenced here. The controller's restore
        inventory pass removes those rows from TQ before redispatch.
        """
        for sibling in record.siblings:
            attempt = sibling.current_attempt
            # A try given up earlier was already reported.
            already_abandoned = attempt.status in {
                RolloutAttemptStatus.ABANDONED,
                RolloutAttemptStatus.FAILED,
            }
            attempt.status = RolloutAttemptStatus.ABANDONED
            if not already_abandoned:
                self._emit(
                    "attempt_abandoned",
                    record,
                    sibling.generation_index,
                    reason=reason,
                    whole_group=True,
                )
            attempt.receipt = None
            attempt.logical_selection = None
            attempt.reward = None
            attempt.mask_sample = None
            attempt.failure_kind = None
            attempt.reward_checks = None
            attempt.reward_log_context = None
            attempt.reward_components = None
            attempt.staging_keys.clear()
        record.status = PromptGroupStatus.GENERATING

    def assert_checkpoint_safe(self) -> None:
        """Reject states whose canonical publication outcome is ambiguous."""
        unsafe = [
            record.group_id
            for record in self._groups.values()
            if record.status
            in {
                PromptGroupStatus.FINALIZING,
                PromptGroupStatus.FINALIZATION_UNKNOWN,
            }
        ]
        if unsafe:
            raise RuntimeError(
                "rollout recovery contains checkpoint-unsafe group states: "
                f"groups={unsafe!r}"
            )

    def expected_staging_keys(self, *, required_only: bool = False) -> set[str]:
        """Return sealed custody, or just manifest rows proven to have been stored.

        Attempted calls without commits may never have written a row. Keep them
        cleanup-owned when present without requiring them in a cold snapshot.
        """
        return {
            staging_key
            for record in self._groups.values()
            for sibling in record.siblings
            for attempt in sibling.attempts[-1:]
            if attempt.status is RolloutAttemptStatus.SEALED
            for staging_key in (
                [
                    entry["staging_key"]
                    for entry in (attempt.receipt or {}).get("manifest", [])
                ]
                if required_only
                else attempt.staging_keys
            )
        }

    def environment_inventory(
        self,
        instance_ids: set[str] | frozenset[str],
    ) -> dict[str, tuple[EnvironmentEpisode, ...]]:
        """Return active turn/prefix environment episodes grouped by owning actor."""
        inventory: dict[str, list[EnvironmentEpisode]] = {
            instance_id: [] for instance_id in instance_ids
        }
        for record in self._groups.values():
            for sibling in record.siblings:
                if not _holds_environment_episode(record, sibling):
                    continue
                attempt = sibling.current_attempt
                instance_id = attempt.environment_instance_id
                if instance_id is None:
                    raise RuntimeError(
                        "cannot checkpoint a dispatched environment-state rollout without "
                        f"environment ownership: group={record.group_id!r}, "
                        f"generation_index={sibling.generation_index}"
                    )
                if instance_id not in inventory:
                    raise RuntimeError(
                        f"environment-state rollout references unavailable environment instance "
                        f"{instance_id!r}"
                    )
                inventory[instance_id].append(
                    record.environment_episode(sibling.generation_index)
                )
        return {
            instance_id: tuple(sorted(episodes))
            for instance_id, episodes in inventory.items()
        }

    def environment_episodes_still_held(
        self,
        episodes_by_instance: Mapping[str, Iterable[EnvironmentEpisode]],
    ) -> dict[str, set[EnvironmentEpisode]]:
        """Return which of these episodes the checkpoint inventory would still list.

        Looks up only the given episodes, so checking a few outstanding replies
        does not cost a scan of every live rollout.
        """
        held: dict[str, set[EnvironmentEpisode]] = {}
        for instance_id, episodes in episodes_by_instance.items():
            held[instance_id] = set()
            for episode in episodes:
                owner = _parse_environment_rollout_id(episode.rollout_id)
                if owner is None:
                    continue
                group_id, generation_index = owner
                record = self._groups.get(group_id)
                if record is None or not 0 <= generation_index < len(record.siblings):
                    continue
                sibling = record.siblings[generation_index]
                if (
                    _holds_environment_episode(record, sibling)
                    and sibling.current_attempt.environment_instance_id == instance_id
                    and record.environment_episode(generation_index) == episode
                ):
                    held[instance_id].add(episode)
        return held

    def has_dispatched_generation_prefix(self) -> bool:
        """Whether a dispatched attempt may be growing a recoverable prefix.

        Decoding advances such an attempt without mutating the data plane, so a
        snapshot cadence keyed only on data-plane mutations would never cut it.
        """
        return any(
            record.status is PromptGroupStatus.GENERATING
            and record.restore_level.preserves_generation_prefix
            and sibling.current_attempt.status is RolloutAttemptStatus.DISPATCHED
            for record in self._groups.values()
            for sibling in record.siblings
        )

    def _record_environment_retirements(
        self, record: PromptGroupRecoveryRecord
    ) -> None:
        """Remember each current attempt the environment may still be running.

        A dispatched attempt can have an admitted episode, and a reserved
        restored attempt has restored environment state. Dropping either from
        the ledger does not stop it in the environment, which would export it at
        the next commit.
        """
        for sibling in record.siblings:
            attempt = sibling.current_attempt
            if (
                not attempt.holds_environment_state
                or attempt.environment_instance_id is None
            ):
                continue
            self._environment_retirements.setdefault(
                attempt.environment_instance_id, set()
            ).add(record.environment_episode(sibling.generation_index))

    def environment_retirements(
        self,
        instance_ids: set[str] | frozenset[str],
    ) -> dict[str, tuple[EnvironmentEpisode, ...]]:
        """Return dropped environment episodes to retire before the next commit."""
        unknown = set(self._environment_retirements) - set(instance_ids)
        if unknown:
            raise RuntimeError(
                "dropped rollouts reference unavailable environment instances "
                f"{sorted(unknown)!r}"
            )
        return {
            instance_id: tuple(
                sorted(self._environment_retirements.get(instance_id, ()))
            )
            for instance_id in instance_ids
        }

    def mark_environment_retired(
        self, retired: Mapping[str, Iterable[EnvironmentEpisode]]
    ) -> None:
        """Queue episodes the environment retired for forget; later drops stay pending.

        RL never sends a dropped attempt's rollout ID again, so once its retire
        has completed nothing of it can still run.
        """
        for instance_id, episodes in retired.items():
            episodes = set(episodes)
            if episodes:
                self._environment_forgets.setdefault(instance_id, set()).update(
                    episodes
                )
            pending = self._environment_retirements.get(instance_id)
            if pending is None:
                continue
            pending.difference_update(episodes)
            if not pending:
                del self._environment_retirements[instance_id]

    def _record_environment_forget_if_restored(
        self, record: PromptGroupRecoveryRecord, generation_index: int
    ) -> None:
        """Queue a restored rollout for forget once its continued attempt sealed.

        The environment's restore refuses the attempts it replaced until RL forgets the
        rollout; a dropped one reaches the queue through its retire instead.
        """
        attempt = self._require_sibling(record, generation_index).current_attempt
        if (
            attempt.environment_attempt > 0
            and attempt.environment_instance_id is not None
        ):
            self._environment_forgets.setdefault(
                attempt.environment_instance_id, set()
            ).add(record.environment_episode(generation_index))

    def environment_forgets(
        self,
        instance_ids: set[str] | frozenset[str],
    ) -> dict[str, tuple[EnvironmentEpisode, ...]]:
        """Return finished rollouts the environment still refuses, to forget when idle."""
        unknown = set(self._environment_forgets) - set(instance_ids)
        if unknown:
            raise RuntimeError(
                "finished rollouts reference unavailable environment instances "
                f"{sorted(unknown)!r}"
            )
        return {
            instance_id: tuple(sorted(self._environment_forgets.get(instance_id, ())))
            for instance_id in instance_ids
        }

    def mark_environment_forgotten(
        self, forgotten: Mapping[str, Iterable[EnvironmentEpisode]]
    ) -> None:
        """Drop rollouts the environment forgot; ones queued meanwhile stay pending."""
        for instance_id, episodes in forgotten.items():
            pending = self._environment_forgets.get(instance_id)
            if pending is None:
                continue
            pending.difference_update(episodes)
            if not pending:
                del self._environment_forgets[instance_id]

    def prepare_incomplete_retry(
        self,
        cut: DataPlaneMutationCut,
        group_id: str,
    ) -> PromptGroupRecoveryRecord:
        """Mint fresh physical attempts according to the persisted granularity."""
        cut.require_live()
        record = self._require_group(group_id)
        if record.status != PromptGroupStatus.GENERATING:
            raise ValueError(
                f"cannot retry group {group_id!r} from status {record.status.value!r}"
            )
        current_statuses = [
            sibling.current_attempt.status for sibling in record.siblings
        ]
        retry_prompt_group = (
            record.recovery_granularity is RecoveryGranularity.PROMPT_GROUP
            and any(
                status
                in {
                    RolloutAttemptStatus.ABANDONED,
                    RolloutAttemptStatus.FAILED,
                }
                for status in current_statuses
            )
        )
        if retry_prompt_group and any(
            status
            not in {
                RolloutAttemptStatus.ABANDONED,
                RolloutAttemptStatus.FAILED,
            }
            for status in current_statuses
        ):
            raise ValueError(
                "prompt-group retry requires every sibling attempt to be abandoned "
                "or failed together"
            )

        for sibling in record.siblings:
            attempt = sibling.current_attempt
            if (
                record.recovery_granularity is RecoveryGranularity.SIBLING
                and attempt.status == RolloutAttemptStatus.SEALED
            ):
                continue
            if attempt.status == RolloutAttemptStatus.RESERVED:
                continue
            if attempt.status not in {
                RolloutAttemptStatus.ABANDONED,
                RolloutAttemptStatus.FAILED,
            }:
                raise ValueError(
                    "cannot retry logical rollout "
                    f"{record.logical_rollout_id(sibling.generation_index)!r} "
                    f"from status {attempt.status.value!r}"
                )
            sibling.attempts.append(_new_attempt())
        return self._copy_group(record)

    def mark_group_dispatched(
        self,
        cut: DataPlaneMutationCut,
        group_id: str,
        *,
        generation_indices: Optional[list[int]] = None,
        environment_instance_id: Optional[str] = None,
        environment_task_indices: Optional[Mapping[int, int]] = None,
    ) -> None:
        """Move the selected current sibling attempts to dispatched.

        ``environment_task_indices`` maps each dispatched generation index to the
        Gym task index its row carries, recorded so a restore can re-send it.
        """
        cut.require_live()
        record = self._require_group(group_id)
        if record.phase is not PromptGroupPhase.ADMITTED:
            raise ValueError(f"cannot dispatch unadmitted recovery group {group_id!r}")
        if record.status != PromptGroupStatus.GENERATING:
            raise ValueError(
                f"cannot dispatch group {group_id!r} from {record.status.value!r}"
            )
        indices = (
            generation_indices
            if generation_indices is not None
            else list(range(record.expected_generations))
        )
        attempts = [
            self._require_sibling(record, index).current_attempt for index in indices
        ]
        if any(attempt.status != RolloutAttemptStatus.RESERVED for attempt in attempts):
            raise ValueError("only reserved rollout attempts may be dispatched")
        if environment_task_indices is not None and set(indices) - set(
            environment_task_indices
        ):
            raise ValueError(
                "environment_task_indices must cover every dispatched generation index"
            )
        for index, attempt in zip(indices, attempts, strict=True):
            if environment_task_indices is not None:
                task_index = environment_task_indices[index]
                if (
                    attempt.environment_attempt > 0
                    and attempt.environment_task_index is not None
                    and task_index != attempt.environment_task_index
                ):
                    raise ValueError(
                        "restored environment rollout must keep its task index: "
                        f"expected={attempt.environment_task_index}, "
                        f"actual={task_index}"
                    )
                attempt.environment_task_index = task_index
            if (
                record.restore_level.requires_environment_checkpoint
                and attempt.environment_instance_id is None
                and environment_instance_id is None
            ):
                raise ValueError(
                    "turn/prefix rollout dispatch requires an environment checkpoint owner"
                )
            if attempt.environment_instance_id is not None:
                if environment_instance_id != attempt.environment_instance_id:
                    raise ValueError(
                        "restored environment rollout must return to its checkpoint owner: "
                        f"expected={attempt.environment_instance_id!r}, "
                        f"actual={environment_instance_id!r}"
                    )
            elif environment_instance_id is not None:
                attempt.environment_instance_id = environment_instance_id
            attempt.status = RolloutAttemptStatus.DISPATCHED
        for index in indices:
            self._emit("attempt_dispatched", record, index)

    def release_refused_dispatch(
        self,
        cut: DataPlaneMutationCut,
        group_id: str,
        *,
        generation_index: int,
    ) -> None:
        """Return one attempt the environment refused at admission to reserved.

        The environment refuses a rollout before recording anything for its
        episode, so the attempt keeps its identity and is re-dispatched as-is. A
        fresh attempt leaves the environment checkpoint inventory until then. A
        restored turn (``environment_attempt > 0``) stays environment-owned while
        reserved, so the next checkpoint carries its committed continuation
        forward.
        """
        cut.require_live()
        record = self._require_group(group_id)
        if record.status != PromptGroupStatus.GENERATING:
            raise ValueError(
                f"cannot release a refused dispatch of group {group_id!r} from "
                f"{record.status.value!r}"
            )
        attempt = self._require_sibling(record, generation_index).current_attempt
        if attempt.status != RolloutAttemptStatus.DISPATCHED:
            raise ValueError(
                "only a dispatched rollout attempt can be refused: "
                f"{record.logical_rollout_id(generation_index)!r} is "
                f"{attempt.status.value!r}"
            )
        attempt.status = RolloutAttemptStatus.RESERVED
        self._emit("attempt_refused", record, generation_index)

    def replace_dropped_dispatch(
        self,
        cut: DataPlaneMutationCut,
        group_id: str,
        *,
        generation_indices: Iterable[int],
    ) -> None:
        """Replace dispatched attempts that will not return a result.

        Covers rows an environment stream ended without and rows it failed. It runs
        every row of a ``/run`` as its own task, so a broken stream stops none
        of them. Each Gym-owned attempt is queued for the next checkpoint to
        retire, and its sibling gets a fresh attempt, so the re-send runs under
        a new rollout ID and never overlaps the old episode. Attempts that never
        reached the environment, or were already replaced, keep their identity.
        """
        cut.require_live()
        record = self._require_group(group_id)
        if record.status != PromptGroupStatus.GENERATING:
            raise ValueError(
                f"cannot drop dispatched attempts of group {group_id!r} from "
                f"{record.status.value!r}"
            )
        if record.recovery_granularity is RecoveryGranularity.PROMPT_GROUP:
            raise ValueError(
                "prompt-group recovery replaces the whole cohort, not single siblings"
            )
        for generation_index in generation_indices:
            sibling = self._require_sibling(record, generation_index)
            attempt = sibling.current_attempt
            if attempt.status is not RolloutAttemptStatus.DISPATCHED:
                continue
            if attempt.environment_instance_id is not None:
                self._environment_retirements.setdefault(
                    attempt.environment_instance_id, set()
                ).add(record.environment_episode(generation_index))
            attempt.status = RolloutAttemptStatus.ABANDONED
            self._emit("attempt_abandoned", record, generation_index, reason="dropped")
            sibling.attempts.append(_new_attempt())

    def mark_sibling_sealed(
        self,
        cut: DataPlaneMutationCut,
        group_id: str,
        *,
        generation_index: int,
        gate_rollout_id: str,
        receipt: Optional[dict[str, Any]],
        reward: float,
        mask_sample: bool,
        resolved_agent_name: Optional[str] = None,
        attribution_key: Optional[str] = None,
        reward_checks: RewardChecks | None = None,
        reward_log_context: RewardLogContext | None = None,
        failure_kind: Optional[str] = None,
        logical_selection: RolloutSelection | None = None,
        reward_components: Optional[dict[str, float]] = None,
    ) -> None:
        """Record one streamed sibling receipt as soon as the row arrives."""
        cut.require_live()
        record = self._require_group(group_id)
        if record.recovery_granularity is RecoveryGranularity.PROMPT_GROUP:
            raise ValueError("prompt-group recovery must seal every sibling atomically")
        sibling = self._require_sibling(record, generation_index)
        attempt = sibling.current_attempt
        expected_gate_rollout_id = record.gate_rollout_id(generation_index)
        staging_keys = _attempt_staging_keys(
            gate_rollout_id, receipt, logical_selection
        )
        if not isinstance(mask_sample, bool):
            raise TypeError("mask_sample must be a bool")
        self._validate_agent_name(record, resolved_agent_name)
        if failure_kind is not None and not isinstance(failure_kind, str):
            raise TypeError("failure_kind must be a string or None")
        if attribution_key is None:
            attribution_key = resolved_agent_name
        self._validate_attribution_key(record, attribution_key)
        if gate_rollout_id != expected_gate_rollout_id:
            raise ValueError(
                "streamed rollout identity mismatch: "
                f"result={gate_rollout_id!r}, expected={expected_gate_rollout_id!r}"
            )
        if receipt is not None and receipt.get("capture_key") != gate_rollout_id:
            raise ValueError(
                "receipt rollout identity mismatch: "
                f"receipt={receipt.get('capture_key')!r}, expected={gate_rollout_id!r}"
            )
        if attempt.status == RolloutAttemptStatus.SEALED:
            if (
                attempt.receipt == receipt
                and attempt.logical_selection == logical_selection
                and attempt.reward == float(reward)
                and attempt.mask_sample is mask_sample
                and attempt.failure_kind == failure_kind
                and attempt.reward_checks == reward_checks
                and attempt.reward_log_context == reward_log_context
                and attempt.reward_components == reward_components
                and attempt.staging_keys == staging_keys
            ):
                return
            raise ValueError(
                "conflicting duplicate seal for "
                f"{record.logical_rollout_id(generation_index)!r}"
            )
        if attempt.status != RolloutAttemptStatus.DISPATCHED:
            raise ValueError(
                "cannot seal logical rollout "
                f"{record.logical_rollout_id(generation_index)!r} "
                f"from status {attempt.status.value!r}"
            )

        record.resolved_agent_name = resolved_agent_name
        record.attribution_key = attribution_key
        attempt.receipt = copy.deepcopy(receipt)
        attempt.logical_selection = copy.deepcopy(logical_selection)
        attempt.reward = float(reward)
        attempt.mask_sample = mask_sample
        attempt.failure_kind = failure_kind
        attempt.reward_checks = reward_checks
        attempt.reward_log_context = reward_log_context
        attempt.reward_components = copy.deepcopy(reward_components)
        attempt.staging_keys = staging_keys
        attempt.status = RolloutAttemptStatus.SEALED
        self._record_environment_forget_if_restored(record, generation_index)
        self._emit("attempt_sealed", record, generation_index)
        if all(
            item.current_attempt.status == RolloutAttemptStatus.SEALED
            for item in record.siblings
        ):
            record.status = PromptGroupStatus.READY_TO_FINALIZE
            self._emit("group_sealed", record)

    def mark_group_sealed(
        self,
        cut: DataPlaneMutationCut,
        group_id: str,
        results: dict[int, SiblingSealResult],
    ) -> None:
        """Atomically seal one complete prompt-group-scoped physical cohort."""
        cut.require_live()
        record = self._require_group(group_id)
        if record.recovery_granularity is not RecoveryGranularity.PROMPT_GROUP:
            raise ValueError(
                "atomic group sealing requires prompt-group recovery granularity"
            )
        if record.status is not PromptGroupStatus.GENERATING:
            raise ValueError(
                f"cannot seal group {group_id!r} from status {record.status.value!r}"
            )
        expected_indices = set(range(record.expected_generations))
        if set(results) != expected_indices:
            raise ValueError(
                "prompt-group seal requires every logical sibling exactly once: "
                f"expected={sorted(expected_indices)}, actual={sorted(results)}"
            )

        agent_names = {result.resolved_agent_name for result in results.values()}
        if len(agent_names) != 1:
            raise ValueError("prompt-group siblings resolved to different agents")
        resolved_agent_name = next(iter(agent_names))
        self._validate_agent_name(record, resolved_agent_name)
        attribution_keys = {
            result.attribution_key
            if result.attribution_key is not None
            else result.resolved_agent_name
            for result in results.values()
        }
        if len(attribution_keys) != 1:
            raise ValueError(
                "prompt-group siblings resolved to different attribution keys"
            )
        attribution_key = next(iter(attribution_keys))
        self._validate_attribution_key(record, attribution_key)

        validated: list[tuple[RolloutAttemptRecord, SiblingSealResult, list[str]]] = []
        for generation_index in range(record.expected_generations):
            result = results[generation_index]
            sibling = self._require_sibling(record, generation_index)
            attempt = sibling.current_attempt
            expected_gate_rollout_id = record.gate_rollout_id(generation_index)
            if attempt.status is not RolloutAttemptStatus.DISPATCHED:
                raise ValueError(
                    "cannot seal logical rollout "
                    f"{record.logical_rollout_id(generation_index)!r} "
                    f"from status {attempt.status.value!r}"
                )
            if result.gate_rollout_id != expected_gate_rollout_id:
                raise ValueError(
                    "streamed rollout identity mismatch: "
                    f"result={result.gate_rollout_id!r}, "
                    f"expected={expected_gate_rollout_id!r}"
                )
            if (
                result.receipt is not None
                and result.receipt.get("capture_key") != expected_gate_rollout_id
            ):
                raise ValueError(
                    "receipt rollout identity mismatch: "
                    f"receipt={result.receipt.get('capture_key')!r}, "
                    f"expected={expected_gate_rollout_id!r}"
                )
            if not isinstance(result.mask_sample, bool):
                raise TypeError("mask_sample must be a bool")
            if result.failure_kind is not None and not isinstance(
                result.failure_kind, str
            ):
                raise TypeError("failure_kind must be a string or None")
            validated.append(
                (
                    attempt,
                    result,
                    _attempt_staging_keys(
                        result.gate_rollout_id, result.receipt, result.logical_selection
                    ),
                )
            )

        # Validate the complete cohort before changing any sibling. A checkpoint
        # therefore observes either no committed siblings or the complete group.
        record.resolved_agent_name = resolved_agent_name
        record.attribution_key = attribution_key
        for generation_index, (attempt, result, staging_keys) in enumerate(validated):
            attempt.receipt = copy.deepcopy(result.receipt)
            attempt.logical_selection = copy.deepcopy(result.logical_selection)
            attempt.reward = float(result.reward)
            attempt.mask_sample = result.mask_sample
            attempt.failure_kind = result.failure_kind
            attempt.reward_checks = result.reward_checks
            attempt.reward_log_context = result.reward_log_context
            attempt.reward_components = copy.deepcopy(result.reward_components)
            attempt.staging_keys = staging_keys
            attempt.status = RolloutAttemptStatus.SEALED
            self._record_environment_forget_if_restored(record, generation_index)
            self._emit("attempt_sealed", record, generation_index)
        record.status = PromptGroupStatus.READY_TO_FINALIZE
        self._emit("group_sealed", record)

    @staticmethod
    def _validate_agent_name(
        record: PromptGroupRecoveryRecord, agent_name: Optional[str]
    ) -> None:
        if agent_name is not None and (
            not isinstance(agent_name, str) or not agent_name
        ):
            raise ValueError("resolved_agent_name must be a non-empty string or None")
        if (
            record.resolved_agent_name is not None
            and record.resolved_agent_name != agent_name
        ):
            raise ValueError("prompt-group siblings resolved to different agents")

    @staticmethod
    def _validate_attribution_key(
        record: PromptGroupRecoveryRecord, attribution_key: Optional[str]
    ) -> None:
        if attribution_key is not None and (
            not isinstance(attribution_key, str) or not attribution_key
        ):
            raise ValueError("attribution_key must be a non-empty string or None")
        if (
            record.attribution_key is not None
            and record.attribution_key != attribution_key
        ):
            raise ValueError(
                "prompt-group siblings resolved to different attribution keys"
            )

    def abandon_unsealed(
        self,
        cut: DataPlaneMutationCut,
        group_id: str,
        *,
        reason: Literal["failed", "cancelled"] = "failed",
    ) -> None:
        """Abandon failed or cancelled work at the group's persisted recovery granularity.

        ``reason`` only labels the abandoned attempts for the event sink.
        """
        cut.require_live()
        record = self._require_group(group_id)
        if record.status not in {
            PromptGroupStatus.GENERATING,
            PromptGroupStatus.READY_TO_FINALIZE,
        }:
            raise ValueError(
                f"cannot abandon group {group_id!r} from {record.status.value!r}"
            )
        self._record_environment_retirements(record)
        if (
            record.recovery_granularity is RecoveryGranularity.PROMPT_GROUP
            and record.status is PromptGroupStatus.GENERATING
        ):
            self._abandon_entire_group(record, reason=reason)
            return
        for sibling in record.siblings:
            attempt = sibling.current_attempt
            if attempt.status == RolloutAttemptStatus.SEALED:
                continue
            attempt.status = RolloutAttemptStatus.ABANDONED
            self._emit(
                "attempt_abandoned", record, sibling.generation_index, reason=reason
            )
        record.status = (
            PromptGroupStatus.READY_TO_FINALIZE
            if all(
                sibling.current_attempt.status == RolloutAttemptStatus.SEALED
                for sibling in record.siblings
            )
            else PromptGroupStatus.GENERATING
        )

    def finalization_inputs(
        self, group_id: str
    ) -> tuple[
        list[str],
        list[str],
        list[Optional[dict[str, Any]]],
        list[float],
        list[bool],
        list[RewardChecks | None],
        list[RewardLogContext | None],
        list[Optional[str]],
    ]:
        """Return sealed finalization inputs in stable sibling order."""
        record = self._require_group(group_id)
        if record.status != PromptGroupStatus.READY_TO_FINALIZE:
            raise ValueError(
                f"group {group_id!r} is not ready to finalize: {record.status.value!r}"
            )
        receipts: list[Optional[dict[str, Any]]] = []
        rewards: list[float] = []
        mask_sample: list[bool] = []
        checks: list[RewardChecks | None] = []
        log_contexts: list[RewardLogContext | None] = []
        failure_kinds: list[Optional[str]] = []
        for sibling in record.siblings:
            attempt = sibling.current_attempt
            if (
                attempt.status != RolloutAttemptStatus.SEALED
                or attempt.reward is None
                or attempt.mask_sample is None
            ):
                raise ValueError(
                    "logical rollout "
                    f"{record.logical_rollout_id(sibling.generation_index)!r} "
                    "is not sealed"
                )
            receipts.append(copy.deepcopy(attempt.receipt))
            rewards.append(attempt.reward)
            mask_sample.append(attempt.mask_sample)
            checks.append(attempt.reward_checks)
            log_contexts.append(attempt.reward_log_context)
            failure_kinds.append(attempt.failure_kind)
        return (
            record.gate_rollout_ids,
            record.logical_rollout_ids,
            receipts,
            rewards,
            mask_sample,
            checks,
            log_contexts,
            failure_kinds,
        )

    def mark_finalization_started(
        self,
        cut: DataPlaneMutationCut,
        group_id: str,
    ) -> None:
        cut.require_live()
        record = self._require_group(group_id)
        self._require_group_status(
            record,
            allowed={PromptGroupStatus.READY_TO_FINALIZE},
            transition="start finalization",
        )
        record.status = PromptGroupStatus.FINALIZING

    def mark_finalization_unknown(
        self,
        cut: DataPlaneMutationCut,
        group_id: str,
    ) -> None:
        cut.require_live()
        record = self._require_group(group_id)
        self._require_group_status(
            record,
            allowed={PromptGroupStatus.FINALIZING},
            transition="mark finalization unknown",
        )
        record.status = PromptGroupStatus.FINALIZATION_UNKNOWN

    def discard_group(self, cut: DataPlaneMutationCut, group_id: str) -> None:
        """Drop a group only after its external TQ/Gate ownership is cleaned."""
        cut.require_live()
        record = self._require_group(group_id)
        self._record_environment_retirements(record)
        del self._groups[group_id]
        self._emit("group_discarded", record)

    def discard_canonical_groups(
        self,
        cut: DataPlaneMutationCut,
        group_ids: set[str],
    ) -> int:
        """Prefer canonical TQ ownership over a stale unfinished sidecar row."""
        cut.require_live()
        discarded = 0
        for group_id in list(self._groups):
            if group_id in group_ids:
                record = self._groups.pop(group_id)
                discarded += 1
                self._emit("group_discarded", record)
        return discarded

    def get_group(self, group_id: str) -> PromptGroupRecoveryRecord:
        return self._copy_group(self._require_group(group_id))

    def current_gate_rollout_id(self, group_id: str, generation_index: int) -> str:
        """Read the current physical sibling identity without copying its group."""
        record = self._require_group(group_id)
        self._require_sibling(record, generation_index)
        return record.gate_rollout_id(generation_index)

    def finalization_reward_components(
        self, group_id: str
    ) -> tuple[dict[str, float] | None, ...]:
        """Return detached reward components in sibling order without copying receipts."""
        record = self._require_group(group_id)
        return tuple(
            copy.deepcopy(sibling.current_attempt.reward_components)
            for sibling in record.siblings
        )

    def finalization_routing(self, group_id: str) -> tuple[str | None, str | None]:
        """Return immutable agent/task attribution without copying sibling receipts."""
        record = self._require_group(group_id)
        return record.resolved_agent_name, record.attribution_key

    def __len__(self) -> int:
        return len(self._groups)

    def __contains__(self, group_id: object) -> bool:
        return isinstance(group_id, str) and group_id in self._groups

    def state_dict(
        self, *, exclude_group_ids: set[str] | None = None
    ) -> dict[str, Any]:
        """Detach versioned metadata, omitting canonically owned groups.

        Excluded groups still undergo checkpoint-safety and prompt-identity
        checks, but their nested attempt metadata is not copied.
        """
        self.assert_checkpoint_safe()
        groups = []
        for record in self._groups.values():
            prompt_payload = record.runtime_prompt_payload
            if prompt_payload is None:
                raise RuntimeError(
                    f"cannot checkpoint recovery group {record.group_id!r} before "
                    "its prompt is rehydrated"
                )
            validate_prompt_identity(
                record.prompt_ref,
                prompt_payload,
                group_id=record.group_id,
            )
            if exclude_group_ids is not None and record.group_id in exclude_group_ids:
                continue
            groups.append(
                {
                    "group_id": record.group_id,
                    "admission_id": record.admission_id,
                    "prompt_id": record.prompt_id,
                    "prompt_ref": {
                        "sample_id": record.prompt_ref.sample_id,
                        "task_name": record.prompt_ref.task_name,
                    },
                    "task_source": record.task_source,
                    "resolved_agent_name": record.resolved_agent_name,
                    "attribution_key": record.attribution_key,
                    "restore_level": record.restore_level.value,
                    "expected_generations": record.expected_generations,
                    "target_step": record.target_step,
                    "start_weight_version": record.start_weight_version,
                    "status": record.status.value,
                    "phase": record.phase.value,
                    "siblings": [
                        {
                            "generation_index": sibling.generation_index,
                            "attempts": [
                                {
                                    "attempt_uuid": attempt.attempt_uuid.bytes,
                                    "status": attempt.status.value,
                                    "receipt": _copy_checkpoint_value(attempt.receipt),
                                    "logical_selection": (
                                        dataclasses.asdict(attempt.logical_selection)
                                        if attempt.logical_selection is not None
                                        else None
                                    ),
                                    "reward": attempt.reward,
                                    "mask_sample": attempt.mask_sample,
                                    "failure_kind": attempt.failure_kind,
                                    "reward_checks": _reward_checks_state(
                                        attempt.reward_checks
                                    )
                                    if attempt.reward_checks is not None
                                    else None,
                                    "reward_log_context": _reward_log_context_state(
                                        attempt.reward_log_context
                                    )
                                    if attempt.reward_log_context is not None
                                    else None,
                                    "reward_components": copy.deepcopy(
                                        attempt.reward_components
                                    ),
                                    "staging_keys": list(attempt.staging_keys),
                                    # Old key names, kept so checkpoints
                                    # written before the rename still restore.
                                    "gym_instance_id": attempt.environment_instance_id,
                                    "gym_attempt": attempt.environment_attempt,
                                    "environment_task_index": (
                                        attempt.environment_task_index
                                    ),
                                }
                                for attempt in sibling.attempts
                            ],
                        }
                        for sibling in record.siblings
                    ],
                }
            )
        return {
            "schema_version": ROLLOUT_RECOVERY_SCHEMA_VERSION,
            "groups": groups,
        }

    @classmethod
    def from_state_dict(cls, state: dict[str, Any]) -> Self:
        """Restore and validate a ledger metadata envelope."""
        if not isinstance(state, dict):
            raise TypeError(
                "rollout recovery state must be a dictionary, got "
                f"{type(state).__name__}"
            )
        _reject_unknown_fields(
            state,
            expected=_LEDGER_STATE_FIELDS,
            context="rollout recovery state",
        )
        schema_version = state.get("schema_version")
        if (
            isinstance(schema_version, bool)
            or not isinstance(schema_version, int)
            or schema_version not in SUPPORTED_ROLLOUT_RECOVERY_SCHEMA_VERSIONS
        ):
            raise ValueError(
                f"Unsupported rollout-recovery schema version: {schema_version!r}; "
                f"supported versions are "
                f"{sorted(SUPPORTED_ROLLOUT_RECOVERY_SCHEMA_VERSIONS)}"
            )
        raw_groups = state.get("groups")
        if not isinstance(raw_groups, list):
            raise ValueError("rollout-recovery state must contain a groups list")
        if schema_version in _PRE_TURN_RECOVERY_SCHEMA_VERSIONS:
            raw_groups = _upgrade_pre_turn_recovery_groups(raw_groups)

        ledger = cls()
        seen_attempt_uuids: set[uuid.UUID] = set()
        for raw_group in raw_groups:
            record = cls._group_from_state(
                raw_group,
                seen_attempt_uuids=seen_attempt_uuids,
                schema_version=schema_version,
            )
            if record.group_id in ledger._groups:
                raise ValueError(f"duplicate recovery group_id={record.group_id!r}")
            ledger._groups[record.group_id] = record

        admission_states: dict[str, tuple[PromptGroupPhase, Optional[int]]] = {}
        for record in ledger._groups.values():
            signature = (record.phase, record.target_step)
            previous = admission_states.setdefault(record.admission_id, signature)
            if previous != signature:
                raise ValueError(
                    "rollout recovery groups sharing admission_id="
                    f"{record.admission_id!r} disagree on phase or target_step"
                )
        return ledger

    def load_state_dict(
        self,
        cut: DataPlaneMutationCut,
        state: RolloutRecoveryState,
    ) -> None:
        """Replace this empty ledger from a validated checkpoint envelope."""
        cut.require_live()
        if self._groups:
            raise RuntimeError(
                "cannot restore into a non-empty rollout recovery ledger"
            )
        restored = self.from_state_dict(state)
        self._groups = restored._groups

    @classmethod
    def _group_from_state(
        cls,
        raw_group: Any,
        *,
        seen_attempt_uuids: set[uuid.UUID],
        schema_version: int,
    ) -> PromptGroupRecoveryRecord:
        if not isinstance(raw_group, dict):
            raise ValueError("rollout-recovery group must be a mapping")
        _reject_unknown_fields(
            raw_group,
            expected=_GROUP_STATE_FIELDS,
            context="rollout-recovery group",
        )
        group_id = raw_group.get("group_id")
        admission_id = raw_group.get("admission_id")
        prompt_id = raw_group.get("prompt_id")
        task_source = raw_group.get("task_source")
        resolved_agent_name = raw_group.get("resolved_agent_name")
        # Schemas 2 to 6 predate taskset attribution and stored only the flat agent.
        attribution_key = raw_group.get("attribution_key", resolved_agent_name)
        raw_restore_level = raw_group.get("restore_level")
        expected_generations = raw_group.get("expected_generations")
        siblings_state = raw_group.get("siblings")
        if not isinstance(group_id, str) or not group_id:
            raise ValueError("group_id must be a non-empty string")
        if not isinstance(admission_id, str) or not admission_id:
            raise ValueError("admission_id must be a non-empty string")
        if not isinstance(prompt_id, str) or not prompt_id:
            raise ValueError("prompt_id must be a non-empty string")
        if task_source is not None and not isinstance(task_source, str):
            raise ValueError("task_source must be a string or None")
        if resolved_agent_name is not None and (
            not isinstance(resolved_agent_name, str) or not resolved_agent_name
        ):
            raise ValueError("resolved_agent_name must be a non-empty string or None")
        if attribution_key is not None and (
            not isinstance(attribution_key, str) or not attribution_key
        ):
            raise ValueError("attribution_key must be a non-empty string or None")
        if not isinstance(raw_restore_level, str):
            raise ValueError("restore_level must be a string")
        try:
            restore_level = RecoveryTargetLevel(raw_restore_level)
        except ValueError as error:
            raise ValueError(f"invalid restore_level={raw_restore_level!r}") from error
        if not isinstance(expected_generations, int) or expected_generations < 1:
            raise ValueError("expected_generations must be a positive integer")
        if (
            not isinstance(siblings_state, list)
            or len(siblings_state) != expected_generations
        ):
            raise ValueError(
                f"recovery group {group_id!r} must contain "
                f"{expected_generations} siblings"
            )
        raw_status = raw_group.get("status")
        if not isinstance(raw_status, str):
            raise ValueError(f"invalid prompt group status={raw_status!r}")
        try:
            status = PromptGroupStatus(raw_status)
        except ValueError as error:
            raise ValueError(f"invalid prompt group status={raw_status!r}") from error
        raw_phase = raw_group.get("phase")
        if not isinstance(raw_phase, str):
            raise ValueError(f"invalid prompt group phase={raw_phase!r}")
        try:
            phase = PromptGroupPhase(raw_phase)
        except ValueError as error:
            raise ValueError(f"invalid prompt group phase={raw_phase!r}") from error

        siblings: list[RolloutSiblingRecord] = []
        for generation_index, sibling_state in enumerate(siblings_state):
            if not isinstance(sibling_state, dict):
                raise ValueError("rollout-recovery sibling must be a mapping")
            _reject_unknown_fields(
                sibling_state,
                expected=_SIBLING_STATE_FIELDS,
                context="rollout-recovery sibling",
            )
            if sibling_state.get("generation_index") != generation_index:
                raise ValueError("generation indices must be contiguous")
            logical_id = f"{group_id}_g{generation_index}"
            attempts_state = sibling_state.get("attempts")
            if not isinstance(attempts_state, list) or not attempts_state:
                raise ValueError(f"logical rollout {logical_id!r} has no attempts")
            attempts: list[RolloutAttemptRecord] = []
            for attempt_state in attempts_state:
                if not isinstance(attempt_state, dict):
                    raise ValueError("rollout-recovery attempt must be a mapping")
                expected_attempt_fields = _ATTEMPT_STATE_FIELDS
                if schema_version < 5:
                    expected_attempt_fields -= {"logical_selection"}
                if schema_version < _ENVIRONMENT_TASK_INDEX_SCHEMA_VERSION:
                    expected_attempt_fields -= {"environment_task_index"}
                if schema_version < 12:
                    expected_attempt_fields -= {"reward_components"}
                _reject_unknown_fields(
                    attempt_state,
                    expected=expected_attempt_fields,
                    context="rollout-recovery attempt",
                )
                raw_attempt_uuid = attempt_state.get("attempt_uuid")
                if (
                    not isinstance(raw_attempt_uuid, bytes)
                    or len(raw_attempt_uuid) != 16
                ):
                    raise ValueError("attempt_uuid must contain exactly 16 bytes")
                attempt_uuid = uuid.UUID(bytes=raw_attempt_uuid)
                if attempt_uuid in seen_attempt_uuids:
                    raise ValueError("duplicate rollout attempt identity")
                seen_attempt_uuids.add(attempt_uuid)
                base_gate_id = f"{logical_id}_a{attempt_uuid.hex}"
                raw_attempt_status = attempt_state.get("status")
                if not isinstance(raw_attempt_status, str):
                    raise ValueError(
                        f"invalid rollout attempt status={raw_attempt_status!r}"
                    )
                try:
                    attempt_status = RolloutAttemptStatus(raw_attempt_status)
                except ValueError as error:
                    raise ValueError(
                        f"invalid rollout attempt status={raw_attempt_status!r}"
                    ) from error
                receipt = attempt_state.get("receipt")
                if schema_version < 4 and receipt is not None:
                    raise ValueError(
                        "Token-capture rollout checkpoints from before schema v4 cannot be resumed "
                        f"(schema={schema_version}). Restart the rollouts."
                    )
                if schema_version >= 5 and "logical_selection" not in attempt_state:
                    raise ValueError(
                        f"recovery attempt is missing logical_selection: gate_id={base_gate_id!r}"
                    )
                selection_state = attempt_state.get("logical_selection")
                if schema_version < 11 and isinstance(selection_state, dict):
                    selection_state = {
                        "max_rows_per_rollout": None,
                        **selection_state,
                    }
                selection = _selection_from_state(selection_state)
                reward = attempt_state.get("reward")
                mask_sample = attempt_state.get("mask_sample")
                # Absent from ledgers before version 9.
                failure_kind = attempt_state.get("failure_kind")
                if failure_kind is not None and not isinstance(failure_kind, str):
                    raise ValueError("failure_kind must be a string or None")
                raw_checks = attempt_state.get("reward_checks")
                checks = None
                if raw_checks is not None:
                    saved_length = raw_checks.get("length_penalty")
                    checks = RewardChecks(
                        raw_checks["duplicated_reasoning"],
                        raw_checks["empty_final_answer"],
                        raw_checks["low_effort"],
                        LengthPenaltyInput(**saved_length)
                        if saved_length is not None
                        else None,
                    )
                log_context = parse_reward_log_context(
                    attempt_state.get("reward_log_context")
                )
                if schema_version >= 12 and "reward_components" not in attempt_state:
                    raise ValueError(
                        f"recovery attempt is missing reward_components: gate_id={base_gate_id!r}"
                    )
                raw_components = attempt_state.get("reward_components")
                if raw_components is not None and not isinstance(raw_components, dict):
                    raise ValueError(
                        "recovery attempt reward_components must be a mapping or None"
                    )
                reward_components = (
                    {str(name): float(value) for name, value in raw_components.items()}
                    if raw_components is not None
                    else None
                )
                staging_keys = attempt_state.get("staging_keys")
                # The writer always records both, and None/0 are valid values,
                # so a missing field means a damaged ledger, not an attempt
                # without environment state. The on-disk keys keep their old
                # names, so checkpoints written before the rename still restore.
                for name in ("gym_instance_id", "gym_attempt"):
                    if name not in attempt_state:
                        raise ValueError(f"rollout-recovery attempt is missing {name}")
                environment_instance_id = attempt_state["gym_instance_id"]
                environment_attempt = attempt_state["gym_attempt"]
                if environment_instance_id is not None and (
                    not isinstance(environment_instance_id, str)
                    or not environment_instance_id
                ):
                    raise ValueError(
                        "gym_instance_id must be a non-empty string or None"
                    )
                if (
                    not isinstance(environment_attempt, int)
                    or isinstance(environment_attempt, bool)
                    or environment_attempt < 0
                ):
                    raise ValueError("gym_attempt must be a non-negative integer")
                if environment_attempt > 0 and environment_instance_id is None:
                    raise ValueError(
                        "resumed environment attempts require gym_instance_id"
                    )
                # Older schemas never recorded it. They could only hold legacy_agent
                # episodes, which Gym continues without checking the task, so a
                # continued attempt from one resumes under a fresh task index.
                if (
                    schema_version >= _ENVIRONMENT_TASK_INDEX_SCHEMA_VERSION
                    and "environment_task_index" not in attempt_state
                ):
                    raise ValueError(
                        "rollout-recovery attempt is missing environment_task_index"
                    )
                environment_task_index = attempt_state.get("environment_task_index")
                if environment_task_index is not None and (
                    not isinstance(environment_task_index, int)
                    or isinstance(environment_task_index, bool)
                    or environment_task_index < 0
                ):
                    raise ValueError(
                        "environment_task_index must be a non-negative integer or None"
                    )
                gate_id = EnvironmentEpisode(
                    base_gate_id, environment_attempt
                ).capture_key
                if not isinstance(staging_keys, list) or not all(
                    isinstance(key, str) for key in staging_keys
                ):
                    raise ValueError("staging_keys must be a list of strings")
                if attempt_status == RolloutAttemptStatus.SEALED:
                    if not isinstance(reward, (int, float)):
                        raise ValueError("sealed attempts require a reward")
                    if not isinstance(mask_sample, bool):
                        raise ValueError(
                            "sealed attempts require a boolean mask_sample"
                        )
                    if receipt is None:
                        if staging_keys:
                            raise ValueError(
                                "sealed missing-receipt attempt cannot own staging keys"
                            )
                    elif isinstance(receipt, dict):
                        if receipt.get("capture_key") != gate_id:
                            raise ValueError("sealed receipt identity mismatch")
                    else:
                        raise ValueError(
                            "sealed attempt receipt must be a mapping or None"
                        )
                    if (
                        _attempt_staging_keys(gate_id, receipt, selection)
                        != staging_keys
                    ):
                        raise ValueError("sealed receipt staging manifest mismatch")
                elif (
                    receipt is not None
                    or selection is not None
                    or reward is not None
                    or mask_sample is not None
                    or failure_kind is not None
                    or checks is not None
                    or log_context is not None
                    or reward_components is not None
                    or staging_keys
                ):
                    raise ValueError("only sealed attempts may retain receipt data")
                attempts.append(
                    RolloutAttemptRecord(
                        attempt_uuid=attempt_uuid,
                        status=attempt_status,
                        receipt=copy.deepcopy(receipt),
                        logical_selection=selection,
                        reward=float(reward) if reward is not None else None,
                        mask_sample=mask_sample,
                        failure_kind=failure_kind,
                        reward_checks=checks,
                        reward_log_context=log_context,
                        reward_components=reward_components,
                        staging_keys=list(staging_keys),
                        environment_instance_id=environment_instance_id,
                        environment_attempt=environment_attempt,
                        environment_task_index=environment_task_index,
                    )
                )
            siblings.append(
                RolloutSiblingRecord(
                    generation_index=generation_index,
                    attempts=attempts,
                )
            )

        raw_prompt_ref = raw_group.get("prompt_ref")
        if not isinstance(raw_prompt_ref, dict):
            raise ValueError("prompt_ref must be a mapping")
        _reject_unknown_fields(
            raw_prompt_ref,
            expected=_PROMPT_REF_STATE_FIELDS,
            context="rollout-recovery prompt_ref",
        )
        sample_id = raw_prompt_ref.get("sample_id")
        task_name = raw_prompt_ref.get("task_name")
        if not isinstance(sample_id, str) or not sample_id:
            raise ValueError("prompt_ref sample_id must be a non-empty string")
        if task_name is not None and not isinstance(task_name, str):
            raise ValueError("prompt_ref task_name must be a string or None")
        if sample_id != prompt_id:
            raise ValueError("prompt_ref sample_id must match prompt_id")
        target_step = raw_group.get("target_step")
        if target_step is not None and not isinstance(target_step, int):
            raise ValueError("target_step must be an integer or None")
        start_weight = raw_group.get("start_weight_version")
        if not isinstance(start_weight, int):
            raise ValueError("start_weight_version must be an integer")
        prefinalization_sealed_states = {
            PromptGroupStatus.READY_TO_FINALIZE,
            PromptGroupStatus.FINALIZING,
            PromptGroupStatus.FINALIZATION_UNKNOWN,
        }
        all_current_attempts_sealed = all(
            sibling.current_attempt.status == RolloutAttemptStatus.SEALED
            for sibling in siblings
        )
        if status is PromptGroupStatus.GENERATING and all_current_attempts_sealed:
            raise ValueError("generating group must retain an unfinished sibling")
        if status in prefinalization_sealed_states and not all_current_attempts_sealed:
            raise ValueError(
                f"group state {status.value!r} requires every sibling to be sealed"
            )

        return PromptGroupRecoveryRecord(
            group_id=group_id,
            admission_id=admission_id,
            prompt_id=prompt_id,
            prompt_ref=PromptRef(sample_id=sample_id, task_name=task_name),
            task_source=task_source,
            restore_level=restore_level,
            runtime_prompt_payload=None,
            expected_generations=expected_generations,
            target_step=target_step,
            start_weight_version=start_weight,
            siblings=siblings,
            phase=phase,
            status=status,
            resolved_agent_name=resolved_agent_name,
            attribution_key=attribution_key,
        )

    def _require_group(self, group_id: str) -> PromptGroupRecoveryRecord:
        try:
            return self._groups[group_id]
        except KeyError as error:
            raise ValueError(f"unknown recovery group_id={group_id!r}") from error

    @staticmethod
    def _copy_group(record: PromptGroupRecoveryRecord) -> PromptGroupRecoveryRecord:
        """Copy mutable lineage metadata without duplicating the prompt payload."""
        return dataclasses.replace(
            record,
            siblings=copy.deepcopy(record.siblings),
        )

    @staticmethod
    def _require_sibling(
        record: PromptGroupRecoveryRecord, generation_index: int
    ) -> RolloutSiblingRecord:
        if not 0 <= generation_index < len(record.siblings):
            raise ValueError(
                f"generation_index={generation_index} is outside group "
                f"{record.group_id!r}"
            )
        return record.siblings[generation_index]

    @staticmethod
    def _require_group_status(
        record: PromptGroupRecoveryRecord,
        *,
        allowed: set[PromptGroupStatus],
        transition: str,
    ) -> None:
        if record.status not in allowed:
            raise ValueError(
                f"cannot {transition} group {record.group_id!r} from "
                f"{record.status.value!r}"
            )


def _validate_batch_shortfall(value: object) -> dict[int, int]:
    """Return a defensive copy of per-step permanent rollout losses."""
    if not isinstance(value, dict):
        raise TypeError("rollout recovery batch_shortfall must be a dictionary")
    batch_shortfall: dict[int, int] = {}
    for step, count in value.items():
        if (
            isinstance(step, bool)
            or not isinstance(step, int)
            or step < 0
            or isinstance(count, bool)
            or not isinstance(count, int)
            or count < 0
        ):
            raise ValueError(
                "rollout recovery batch_shortfall entries must contain "
                f"non-negative integer steps and counts, got {step!r}: {count!r}"
            )
        batch_shortfall[step] = count
    return batch_shortfall


def _validate_finalizer_metrics(value: object) -> dict[str, dict[str, float]]:
    """Copy checkpoint-owned per-group finalizer metrics."""
    if not isinstance(value, dict):
        raise ValueError("finalizer_metrics_by_group must be a mapping")
    result: dict[str, dict[str, float]] = {}
    for group_id, metrics in value.items():
        if not isinstance(group_id, str) or not isinstance(metrics, dict):
            raise ValueError("invalid finalizer metrics group")
        result[group_id] = {}
        for name, number in metrics.items():
            if not isinstance(name, str) or type(number) not in (int, float):
                raise ValueError("invalid finalizer metric name or value")
            result[group_id][name] = float(number)
    return result


def _validate_finalizer_rewards(value: object) -> dict[str, list[FinalizedReward]]:
    """Validate per-group observations without retaining checkpoint aliases."""
    if not isinstance(value, dict):
        raise ValueError("finalizer_rewards_by_group must be a mapping")
    result: dict[str, list[FinalizedReward]] = {}
    for group_id, rows in value.items():
        if not isinstance(group_id, str) or not isinstance(rows, list):
            raise ValueError("invalid finalized reward group")
        observations = [FinalizedReward.from_state(row) for row in rows]
        if len({row.sample_id for row in observations}) != len(observations):
            raise ValueError("duplicate finalized reward sample")
        result[group_id] = observations
    return result


def _validate_steps_allowed_short(value: object) -> set[int]:
    """Validate the exhausted steps whose short batch must reach the train pump."""
    if not isinstance(value, list):
        raise TypeError("rollout recovery steps_allowed_short must be a list")
    if any(
        isinstance(step, bool) or not isinstance(step, int) or step < 0
        for step in value
    ):
        raise ValueError(
            "rollout recovery steps_allowed_short must contain non-negative integers"
        )
    if len(value) != len(set(value)):
        raise ValueError(
            "rollout recovery steps_allowed_short contains duplicate steps"
        )
    return set(value)


def build_rollout_recovery_state(
    ledger: RolloutRecoveryLedger,
    *,
    batch_shortfall: dict[int, int],
    steps_allowed_short: set[int],
    sampler_stamps_target_steps: bool,
    finalizer_metrics_by_group: dict[str, dict[str, float]] | None = None,
    finalizer_rewards_by_group: dict[str, list[FinalizedReward]] | None = None,
    reward_settings: CaptureRewardSettings | None = None,
    multi_harness_routes: dict[str, Any] | None = None,
    canonical_group_ids: set[str] | None = None,
) -> RolloutRecoveryState:
    """Build the complete versioned sidecar from ledger and controller state."""
    if not isinstance(sampler_stamps_target_steps, bool):
        raise TypeError(
            "rollout recovery sampler_stamps_target_steps must be a boolean"
        )
    state = ledger.state_dict(exclude_group_ids=canonical_group_ids)
    state["batch_shortfall"] = _validate_batch_shortfall(batch_shortfall)
    state["steps_allowed_short"] = sorted(
        _validate_steps_allowed_short(list(steps_allowed_short))
    )
    state["sampler_stamps_target_steps"] = sampler_stamps_target_steps
    state["finalizer_metrics_by_group"] = _validate_finalizer_metrics(
        finalizer_metrics_by_group or {}
    )
    state["reward_settings"] = (
        reward_settings.to_state() if reward_settings is not None else None
    )
    state["multi_harness_routes"] = _validate_multi_harness_routes(multi_harness_routes)
    state["finalizer_rewards_by_group"] = {
        group_id: [_finalized_reward_state(row) for row in rows]
        for group_id, rows in (finalizer_rewards_by_group or {}).items()
        if canonical_group_ids is None or group_id in canonical_group_ids
    }
    if canonical_group_ids is not None:
        state["finalizer_metrics_by_group"] = {
            group_id: metrics
            for group_id, metrics in state["finalizer_metrics_by_group"].items()
            if group_id in canonical_group_ids
        }
    # Run the same validation seam used by readers before writing a sidecar.
    parse_rollout_recovery_state(state)
    return state


def _validate_multi_harness_routes(value: object) -> dict[str, Any] | None:
    """Check the multi-harness routes a sidecar records; None when it has none.

    The value is ``MultiHarnessRoutes.to_state()``: the selection rule and each
    taskset's ``[agent, environment_server, weight]`` candidates.
    """
    if value is None:
        return None
    candidates = value.get("candidates") if isinstance(value, dict) else None
    if (
        not isinstance(value, dict)
        or set(value) != {"selection", "candidates"}
        or not isinstance(value["selection"], str)
        or not isinstance(candidates, list)
        or not all(
            isinstance(entry, list)
            and len(entry) == 2
            and isinstance(entry[0], str)
            and isinstance(entry[1], list)
            and all(
                isinstance(pair, list)
                and len(pair) == 3
                and isinstance(pair[0], str)
                and isinstance(pair[1], str)
                and isinstance(pair[2], (int, float))
                and not isinstance(pair[2], bool)
                for pair in entry[1]
            )
            for entry in candidates
        )
    ):
        raise TypeError(
            "rollout recovery multi_harness_routes must hold the selection rule "
            "and each taskset's [agent, server, weight] candidates"
        )
    return value


def parse_rollout_recovery_state(state: object) -> ParsedRolloutRecoveryState:
    """Validate and split a complete checkpoint sidecar by runtime owner."""
    if not isinstance(state, dict):
        raise TypeError(
            "rollout recovery sidecar must contain a dictionary, got "
            f"{type(state).__name__}"
        )
    _reject_unknown_fields(
        state,
        expected=_SIDECAR_STATE_FIELDS,
        context="rollout recovery sidecar",
    )
    schema_version = state.get("schema_version")
    if (
        isinstance(schema_version, bool)
        or not isinstance(schema_version, int)
        or schema_version not in SUPPORTED_ROLLOUT_RECOVERY_SCHEMA_VERSIONS
    ):
        raise ValueError(
            "unsupported rollout recovery schema_version="
            f"{schema_version!r}; supported versions are "
            f"{sorted(SUPPORTED_ROLLOUT_RECOVERY_SCHEMA_VERSIONS)}"
        )
    groups = state.get("groups")
    if not isinstance(groups, list):
        raise TypeError("rollout recovery groups must be a list")

    raw_sampler_stamps = state.get("sampler_stamps_target_steps")
    if raw_sampler_stamps is not None and not isinstance(raw_sampler_stamps, bool):
        raise TypeError(
            "rollout recovery sampler_stamps_target_steps must be a boolean"
        )

    ledger_state: RolloutRecoveryState = {
        "schema_version": schema_version,
        "groups": groups,
    }
    # Schema 2 predates captured reward shaping and its checkpoint records.
    if schema_version == 2:
        state = {
            "reward_settings": None,
            "finalizer_metrics_by_group": {},
            "finalizer_rewards_by_group": {},
            **state,
        }
    for key in (
        "reward_settings",
        "finalizer_metrics_by_group",
        "finalizer_rewards_by_group",
    ):
        if schema_version >= 3 and key not in state:
            raise ValueError(f"rollout recovery sidecar is missing {key!r}")
    reward_settings = (
        CaptureRewardSettings.from_state(state["reward_settings"])
        if state.get("reward_settings") is not None
        else None
    )
    finalizer_metrics = _validate_finalizer_metrics(
        state.get("finalizer_metrics_by_group", {})
    )
    finalizer_rewards = _validate_finalizer_rewards(
        state.get("finalizer_rewards_by_group", {})
    )
    if set(finalizer_rewards) - set(finalizer_metrics):
        raise ValueError("finalized reward observations require matching group metrics")
    if schema_version >= 8 and "steps_allowed_short" not in state:
        raise ValueError("rollout recovery sidecar is missing 'steps_allowed_short'")
    return ParsedRolloutRecoveryState(
        ledger_state=ledger_state,
        batch_shortfall=_validate_batch_shortfall(state.get("batch_shortfall", {})),
        steps_allowed_short=_validate_steps_allowed_short(
            state.get("steps_allowed_short", [])
        ),
        sampler_stamps_target_steps=raw_sampler_stamps,
        finalizer_metrics_by_group=finalizer_metrics,
        finalizer_rewards_by_group=finalizer_rewards,
        reward_settings=reward_settings,
        # Sidecars saved before multi-harness routing lack the key: no routes.
        multi_harness_routes=_validate_multi_harness_routes(
            state.get("multi_harness_routes")
        ),
    )
