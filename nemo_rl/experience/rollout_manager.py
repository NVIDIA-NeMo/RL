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
import enum
import json
import math
import uuid
from collections.abc import (
    AsyncIterator,
    Awaitable,
    Callable,
    Collection,
    Coroutine,
    Mapping,
    Sequence,
)
from contextlib import AbstractAsyncContextManager, asynccontextmanager, nullcontext
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any, Optional, Protocol

import ray.exceptions
import torch
from transformers import PreTrainedTokenizerBase
from wandb import Table

from nemo_rl.algorithms.async_utils.replay_buffer import (
    CheckpointMutationKind,
    DataPlaneCheckpointBarrier,
    DataPlaneMutationCut,
    PostWriteEnrichmentError,
    TQReplayBuffer,
)
from nemo_rl.data.interfaces import DatumSpec, LLMMessageLogType
from nemo_rl.data.llm_message_utils import batched_message_log_to_flat_message
from nemo_rl.data.multimodal_utils import VLLM_CONTENT_KEY, VLLM_PROMPT_KEYS
from nemo_rl.data_plane.schema import MASK_SAMPLE
from nemo_rl.distributed.batched_data_dict import BatchedDataDict
from nemo_rl.environments.interfaces import EnvironmentInterface
from nemo_rl.environments.nemo_gym import (
    as_nemo_gym_shard_set,
    build_reward_component_columns,
    extract_reward_components,
)
from nemo_rl.environments.nemo_gym_multi_harness import (
    HARNESS_RESULT_KEY,
    MultiHarnessRoutes,
    harness_metric_namespace,
)
from nemo_rl.environments.nemo_gym_task import (
    get_nemo_gym_attribution_key,
    is_nemo_gym_task,
)
from nemo_rl.experience.dynamic_sampling import (
    StepRewardStats,
    drain_step_reward_metrics,
    mask_sample_flagged,
    record_group_rewards,
    rewards_carry_no_signal,
    voting_rewards_from_finalized,
    voting_rewards_from_record,
)
from nemo_rl.experience.failures import (
    FailureClass,
    GenerationUnavailable,
    GymAdmissionClosed,
    GymRowFailure,
    GymTransportError,
    RestoredHarnessChanged,
    RolloutDataFailure,
    RolloutFailure,
    RolloutRedispatchExhausted,
    RolloutTimeout,
    UnsupportedOutputCap,
    classify_rollout_failure,
    is_terminal_gym_episode_failure,
)
from nemo_rl.experience.interfaces import (
    FAILURE_KIND,
    NEMO_GYM_GROUP_ATTEMPT_KEY,
    NEMO_GYM_GROUP_ID_KEY,
    NEMO_GYM_MODEL_SAMPLING_KEY,
    NEMO_GYM_ROLLOUT_INDEX_KEY,
    NEMO_GYM_SKIP_TOKEN_CAPTURE_KEY,
    NEMO_GYM_TASK_INDEX_KEY,
    Completion,
    PromptGroupRecord,
)
from nemo_rl.experience.mask_sample_rules import (
    MaskRuleStepStats,
    MaskSampleRule,
    aggregate_mask_rule_metrics,
    calculate_mask_rule_metrics,
    matching_rules,
)
from nemo_rl.experience.metric_utils import (
    calculate_single_metric,
    pct,
    resolve_rollout_category,
)
from nemo_rl.experience.reward_penalties import (
    EPISODE_END_METRIC_PREFIX,
    RewardLogContext,
    compute_reward_checks,
)
from nemo_rl.experience.rollout_recovery import (
    PromptGroupPhase,
    PromptGroupRecoveryRecord,
    PromptGroupStatus,
    RecoveryGranularity,
    RolloutAttemptStatus,
    RolloutRecoveryLedger,
    SiblingSealResult,
    UnresolvedCaptureAcknowledgement,
)
from nemo_rl.experience.rollouts import (
    _SHARED_GENRM_METRICS,
    EffortLevelsConfig,
    _apply_effort_shaping,
    _attach_routed_experts_to_message_log_prefix,
    _dummy_routed_experts_for_tokens,
    _effort_shaping_metrics,
    _EffortShapingMetrics,
    _find_routed_experts_template,
    _nemo_gym_group_metrics,
    _output_caps,
    _tensorize_by_key,
    apply_reward_penalties,
    attach_static_multimodal_payload,
    calculate_rewards,
    compute_reward_penalty_metrics,
    infra_failure_flags,
    nemo_gym_rollout_hit_max_tokens,
)
from nemo_rl.models.generation.interfaces import (
    GenerationConfig,
    GenerationDatumSpec,
    GenerationInterface,
    GenerationSamplingParams,
)
from nemo_rl.telemetry.instrumentation import (
    dispatch_with_trace_context,
    in_per_prompt_scope,
)
from nemo_rl.utils.length_penalty import (
    LengthPenaltyConfig,
    apply_group_length_penalties_from_inputs,
    generated_token_count,
    prepare_length_penalty_input,
)
from nemo_rl.utils.routed_experts_codec import slice_routed_experts
from nemo_rl.utils.rpc_guard import assert_metadata_only
from nemo_rl.utils.timer import Timer

TokenizerType = PreTrainedTokenizerBase
RolloutCompletionCallback = Callable[[int, Completion], Awaitable[None]]

# Follow Gym's osworld_agent/trajectory.py (the resolver and its caller fields)
# when updating the Gym pin; keep the dataset preparation cleanup list in sync too.
_OSWORLD_LEGACY_IDENTITY_FIELDS = (
    "context_compaction_contract_version",
    "context_compaction_rollout_id",
    "context_compaction_group_id",
    "context_compaction_task_id",
    "context_compaction_rollout_index",
    "context_compaction_attempt_index",
)

if TYPE_CHECKING:
    from nemo_rl.algorithms.single_controller_utils.config import RolloutRecoveryConfig
    from nemo_rl.experience.rollout_reassembler import FinalizedGroup
    from nemo_rl.experience.rollout_reassembler_actor import ReassemblyRequest


def _osworld_task_id(row: Mapping[str, Any]) -> Optional[str]:
    """Return a consistent OSWorld task id, or ``None`` for another route."""
    agent_ref = row.get("agent_ref")
    agent_name = agent_ref.get("name") if isinstance(agent_ref, Mapping) else None
    metadata = row.get("verifier_metadata")
    nested_task = (
        metadata.get("osworld_task") if isinstance(metadata, Mapping) else None
    )
    legacy_task_id = row.get("context_compaction_task_id")
    is_osworld = (
        isinstance(nested_task, Mapping)
        or legacy_task_id is not None
        or (isinstance(agent_name, str) and "osworld" in agent_name.lower())
    )
    if not is_osworld:
        return None

    candidates = [
        legacy_task_id,
        metadata.get("task_id") if isinstance(metadata, Mapping) else None,
        nested_task.get("id") if isinstance(nested_task, Mapping) else None,
        metadata.get("id") if isinstance(metadata, Mapping) else None,
    ]
    task_ids = {value for value in candidates if isinstance(value, str) and value}
    if len(task_ids) != 1:
        raise ValueError(
            "OSWorld trajectory identity requires one consistent non-empty task id"
        )
    return task_ids.pop()


def _stamp_osworld_trajectory_identity(row: dict[str, Any]) -> None:
    """Give an OSWorld capture row the caller-owned identity Gym records.

    Partial legacy context-compaction coordinates in dataset rows are removed so
    Gym does not read dataset provenance as its legacy identity contract.
    """
    task_id = _osworld_task_id(row)
    if task_id is None:
        return
    if row.get("trajectory_identity") is not None:
        raise ValueError(
            "OSWorld trajectory_identity is runtime-owned and must not be present in dataset rows"
        )
    for field_name in _OSWORLD_LEGACY_IDENTITY_FIELDS:
        row.pop(field_name, None)
    row["trajectory_identity"] = {
        "schema_version": 1,
        "rollout_id": row["_ng_rollout_id"],
        "group_id": row[NEMO_GYM_GROUP_ID_KEY],
        "task_id": task_id,
        "rollout_index": row[NEMO_GYM_ROLLOUT_INDEX_KEY],
        "attempt_index": row[NEMO_GYM_GROUP_ATTEMPT_KEY],
    }


def _refresh_osworld_trajectory_identity(row: dict[str, Any]) -> None:
    """Keep a stamped identity on the row's current rollout id and attempt."""
    identity = row.get("trajectory_identity")
    if identity is None:
        return
    identity["rollout_id"] = row["_ng_rollout_id"]
    identity["attempt_index"] = row[NEMO_GYM_GROUP_ATTEMPT_KEY]


def _contains_post_write_enrichment_error(error: BaseException) -> bool:
    """Whether an error, including a rollback ExceptionGroup, is post-write."""
    if isinstance(error, PostWriteEnrichmentError):
        return True
    if isinstance(error, BaseExceptionGroup):
        return any(
            _contains_post_write_enrichment_error(child) for child in error.exceptions
        )
    return False


class RolloutDispatchRecorder(Protocol):
    """Recovery-ledger hooks around one physical Gym ``/run`` submission.

    A ledger attempt is ``DISPATCHED`` only while a ``/run`` is actually on its
    way to Gym. Marking it before the dispatch gate opened left an attempt that
    a checkpoint counted as Gym-owned, yet that could not reach Gym until the
    checkpoint released the gate, so the checkpoint drain could only time out.
    """

    def submitting(
        self, generation_indices: Sequence[int]
    ) -> AbstractAsyncContextManager[Callable[[], None]]:
        """Hold the ledger for one submission; call the yielded hook right after it.

        Entered inside the dispatch admission, so a checkpoint cannot close the
        gate between the submission and the mark. The yielded hook is
        synchronous so nothing can interleave once the RPC is in flight.
        """
        ...

    async def refused(self, generation_index: int) -> None:
        """Unwind one attempt Gym refused because a checkpoint closed admission."""
        ...

    async def replace_dropped(
        self, generation_indices: Sequence[int]
    ) -> Optional[ReplacedRows]:
        """Give rows a broken stream left running in Gym, or Gym failed, fresh attempts.

        Returns None once the group was discarded. The abandoned attempts wait
        for the next checkpoint to retire them.
        """
        ...


@dataclass(frozen=True)
class ReplacedRows:
    """Fresh identities for rows a broken Gym stream dropped."""

    # Replacement Gate rollout ID by row index.
    rollout_ids: Mapping[int, str]
    # The group's attempt coordinate after the replacement, as a restart would
    # rebuild it from the ledger.
    group_attempt: int


# First pause before re-sending rows Gym refused at checkpoint admission. Doubles
# per consecutive refusal; the prompt group's rollout deadline bounds the total.
_PARKED_REDISPATCH_BACKOFF_S = 0.5
_MAX_PARKED_REDISPATCH_BACKOFF_S = 5.0


def _nemo_gym_metric_namespace(row: Mapping[str, Any]) -> str:
    """Return the best available namespace for NeMo-Gym rollout metrics."""
    attribution_key = get_nemo_gym_attribution_key(row)
    if attribution_key is not None:
        return attribution_key

    task_source = row.get("task_source")
    if isinstance(task_source, str) and task_source:
        return f"task-source:{task_source}"
    return "nemo_gym"


class RolloutOutcome(str, enum.Enum):
    """How :meth:`RolloutManager.generate_and_push` finished for one prompt."""

    # The prompt group reached the replay buffer.
    COMMITTED = "committed"
    # The prompt was given up on within a budget: its data-failure budget within
    # max_skipped_prompts, or its infrastructure budget within
    # max_consecutive_dropped_prompts. No group was committed, so the caller owns
    # releasing its backpressure permit and atomically replacing the ledger owner or
    # crediting the step's shortfall.
    SKIPPED = "skipped"
    # Dynamic sampling dropped the group before commit: every generation scored the
    # same, so it carries no advantage signal. The rollout itself was healthy, which is
    # why this is not SKIPPED -- the caller must replace it out of the dynamic-sampling
    # budget rather than the rollout fault-tolerance budget, and credits the step short
    # only when the spare pool is dry.
    FILTERED = "filtered"


@dataclass(frozen=True)
class RolloutRetryPolicy:
    """Retry budgets for one prompt, resolved from ``async_rl.rollout_failure``.

    The attempt budgets are **required**. They previously defaulted to 1/1/1, which
    contradicted ``RolloutFailureConfig``'s 5/2/3 and put a second set of defaults in
    the codebase -- a reader here came away believing the shipped budget was 1. The only
    place a retry default lives is ``RolloutFailureConfig``; callers that need the
    historical no-retry behaviour ask for it by name via :meth:`single_attempt`.
    """

    # Attempts for infrastructure failures. 1 means no retry.
    max_infra_attempts: int
    # Attempts for deterministic, prompt-specific failures. 1 means no retry.
    max_data_attempts: int
    # Attempts to re-dispatch only the NeMo-Gym rows that never arrived, before the
    # whole prompt group is retried. 1 means no row-level retry.
    max_gym_row_attempts: int
    # These three do not contradict RolloutFailureConfig, so they keep their defaults.
    backoff_base_s: float = 1.0
    max_backoff_s: float = 30.0
    # Run-wide cap on prompts that may exhaust their data budget and be dropped,
    # enforced across every generate_and_push and generate_for_finalization call.
    # 0 means none may be: the first exhaustion propagates the original failure.
    max_skipped_prompts: int = 0
    # Cap on CONSECUTIVE prompts that may exhaust their infra budget and be dropped;
    # any commit resets the run of failures. 0 means none may be, so the first
    # exhaustion raises RolloutRedispatchExhausted as it did before this budget existed.
    max_consecutive_dropped_prompts: int = 0

    @classmethod
    def single_attempt(cls, **overrides: Any) -> "RolloutRetryPolicy":
        """The historical no-retry policy, with optional overrides.

        An explicit choice for callers constructing a ``RolloutManager`` directly, who
        must not silently gain retries -- not a second set of defaults.
        """
        budgets: dict[str, Any] = {
            "max_infra_attempts": 1,
            "max_data_attempts": 1,
            "max_gym_row_attempts": 1,
        }
        budgets.update(overrides)
        return cls(**budgets)

    def __post_init__(self) -> None:
        # A zero budget would mean "never attempt the rollout at all", which no caller
        # wants and which would leave the retry loop with nothing to report.
        if (
            self.max_infra_attempts < 1
            or self.max_data_attempts < 1
            or self.max_gym_row_attempts < 1
        ):
            raise ValueError(
                "RolloutRetryPolicy attempt budgets must be >= 1; got "
                f"max_infra_attempts={self.max_infra_attempts}, "
                f"max_data_attempts={self.max_data_attempts}, "
                f"max_gym_row_attempts={self.max_gym_row_attempts}"
            )

    def backoff_for(self, attempt: int) -> float:
        """Return the delay before infra attempt ``attempt`` + 1 (1-based attempts)."""
        return min(self.backoff_base_s * 2 ** (attempt - 1), self.max_backoff_s)


@dataclass
class RolloutStats:
    """Counters describing what the retry policy has been doing.

    Read by the SingleController for logging. A stall or a rising redispatch count is
    the only externally visible sign that the fleet is degrading, so these are not
    optional bookkeeping.
    """

    committed: int = 0
    skipped: int = 0
    # Groups dropped by dynamic sampling because all generations got the same reward.
    # Kept apart from the failure counts: the rollout was healthy, so counting it as a
    # failure would make the fleet look sick.
    zero_variance_groups: int = 0
    # Infra re-dispatches: the fleet is degrading. Kept apart from data retries because
    # conflating them defeats the whole point of the two-budget split -- an operator
    # watching redispatch_total climb needs to know whether the cluster is sick or the
    # dataset is.
    redispatches_by_reason: dict[str, int] = field(default_factory=dict)
    # Retries of a deterministic, prompt-specific failure.
    data_retries_by_reason: dict[str, int] = field(default_factory=dict)
    # Prompts that ran out of data budget entirely.
    data_failures_by_reason: dict[str, int] = field(default_factory=dict)
    # Prompts that ran out of INFRA budget and were dropped rather than failing the run.
    # Distinct from redispatches_by_reason, which counts attempts that were retried: a
    # fleet that recovers shows redispatches with this flat, and the two diverging is
    # what says the outage outlasted the per-prompt budget.
    infra_drops_by_reason: dict[str, int] = field(default_factory=dict)
    # Longest run of consecutive infra drops seen so far. The live counter resets on
    # every commit, so without this high-water mark a run that came within one prompt of
    # aborting is indistinguishable from one that never dropped anything.
    max_consecutive_infra_drops: int = 0
    # NeMo-Gym row-level re-dispatches. These recover a partial prompt group without
    # redoing the whole thing, so they never reached the counters above and gym could
    # retry rows all run with redispatch_total sitting flat.
    gym_row_redispatches: int = 0
    # Rows Gym refused because a checkpoint had admission closed. Re-sent without
    # spending any retry budget, so they are counted apart from every family above.
    gym_admission_closed_rows: int = 0

    def record_redispatch(self, reason: str) -> None:
        self.redispatches_by_reason[reason] = (
            self.redispatches_by_reason.get(reason, 0) + 1
        )

    def record_data_retry(self, reason: str) -> None:
        self.data_retries_by_reason[reason] = (
            self.data_retries_by_reason.get(reason, 0) + 1
        )

    def record_data_failure(self, reason: str) -> None:
        self.data_failures_by_reason[reason] = (
            self.data_failures_by_reason.get(reason, 0) + 1
        )

    def record_infra_drop(self, reason: str, consecutive: int) -> None:
        self.infra_drops_by_reason[reason] = (
            self.infra_drops_by_reason.get(reason, 0) + 1
        )
        self.max_consecutive_infra_drops = max(
            self.max_consecutive_infra_drops, consecutive
        )

    def record_gym_row_redispatch(self, rows: int = 1) -> None:
        self.gym_row_redispatches += rows

    def record_gym_admission_closed(self, rows: int = 1) -> None:
        self.gym_admission_closed_rows += rows

    def as_metrics(self) -> dict[str, float]:
        """Flatten into a metric dict for the SingleController logger."""
        # Every family gets an aggregate, not just per-exception series: alerting on
        # "any data failure" should not require knowing the exception names up front.
        metrics: dict[str, float] = {
            "rollout/committed_total": float(self.committed),
            "rollout/skipped_total": float(self.skipped),
            "rollout/zero_variance_groups_total": float(self.zero_variance_groups),
            "rollout/redispatch_total": float(
                sum(self.redispatches_by_reason.values())
            ),
            "rollout/data_retry_total": float(
                sum(self.data_retries_by_reason.values())
            ),
            "rollout/data_failures_total": float(
                sum(self.data_failures_by_reason.values())
            ),
            "rollout/gym_row_redispatch_total": float(self.gym_row_redispatches),
            "rollout/gym_admission_closed_rows_total": float(
                self.gym_admission_closed_rows
            ),
            "rollout/infra_drops_total": float(
                sum(self.infra_drops_by_reason.values())
            ),
            "rollout/max_consecutive_infra_drops": float(
                self.max_consecutive_infra_drops
            ),
        }
        for reason, count in self.redispatches_by_reason.items():
            metrics[f"rollout/redispatch_total/{reason}"] = float(count)
        for reason, count in self.data_retries_by_reason.items():
            metrics[f"rollout/data_retry_total/{reason}"] = float(count)
        for reason, count in self.data_failures_by_reason.items():
            metrics[f"rollout/data_failures_total/{reason}"] = float(count)
        for reason, count in self.infra_drops_by_reason.items():
            metrics[f"rollout/infra_drops_total/{reason}"] = float(count)
        return metrics


@dataclass(frozen=True)
class RolloutTimeouts:
    """Deadlines for the blocking waits inside one rollout.

    Resolved from ``async_rl.rollout_failure.nemo_gym.rollout_timeout_s`` and
    ``async_rl.rollout_failure.native.{generation,env}_timeout_s``, which own the
    user-facing defaults. ``None`` means no deadline,
    reproducing the historical behaviour of waiting indefinitely.
    """

    rollout_s: Optional[float] = None
    generation_s: Optional[float] = None
    env_s: Optional[float] = None


def _classify_generation_failure(
    exc: Exception, *, prompt_idx: Any, traj_idx: int
) -> RolloutFailure:
    """Wrap a generation error in the typed failure its class implies.

    The original exception is preserved as ``__cause__``; the prompt and trajectory
    coordinates are attached because a raw generation traceback does not say which
    rollout it belonged to.

    Any Ray-boundary error is infrastructure *here*, by context. An exception raised
    inside a still-living generation worker -- vLLM ``EngineDeadError``, a CUDA OOM --
    arrives as a bare ``RayTaskError`` whose cause the boundary degraded, so
    ``classify_rollout_failure`` can only fall through to DATA and the prompt gets two
    attempts instead of the five the fleet-failure path is built for.

    Scoped to this call site rather than widened in ``classify_rollout_failure``,
    deliberately. Globally, "unrecognized means DATA" is the right default: it is about
    exceptions we can inspect and do not recognize, and flipping it would retry genuine
    bugs everywhere. Here we have information the classifier does not -- this exception
    came from a *generation* RPC, so "that shard could not serve it" is the correct
    reading whatever the destroyed cause was, and re-dispatching to another shard is
    exactly the right response. A real bug in the worker still surfaces, chained, once
    the bounded infra budget runs out.

    This also makes the two paths agree: part 2/4's ``_generate_on_shard`` already maps
    ``ray.exceptions.RayError`` to ``GenerationUnavailable``, so without this the same
    exception classified INFRA there and DATA here.

    Args:
        exc: The exception raised while generating a turn.
        prompt_idx: Index of the prompt whose rollout failed.
        traj_idx: Index of the failing generation within the prompt group.

    Returns:
        ``GenerationUnavailable`` for infrastructure failures (retriable on another
        shard), ``RolloutDataFailure`` otherwise.
    """
    detail = f"prompt_idx={prompt_idx} traj_idx={traj_idx}: {type(exc).__name__}: {exc}"
    if (
        isinstance(exc, ray.exceptions.RayError)
        or classify_rollout_failure(exc) is FailureClass.INFRA
    ):
        return GenerationUnavailable(f"generation unavailable for {detail}")
    return RolloutDataFailure(f"generation failed for {detail}")


async def _gather_cancelling_siblings(coros: list[Any]) -> list[Any]:
    """Gather coroutines, cancelling the remainder as soon as one fails.

    ``asyncio.gather`` propagates the first exception but leaves the other awaitables
    running detached. On the rollout path those keep occupying generation capacity for
    a prompt group whose result is already being discarded, so they are cancelled and
    drained before unwinding.

    Args:
        coros: Coroutines to run concurrently.

    Returns:
        Their results, in input order.
    """
    tasks = [asyncio.ensure_future(coro) for coro in coros]
    try:
        return list(await asyncio.gather(*tasks))
    except BaseException:
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        raise


class RequestDeadlineRegistry:
    """Live request deadlines shared by independently pausable subsystems."""

    _DEFAULT_HOLDER = "generation_stand_down"

    def __init__(self) -> None:
        self._live: set["_Deadline"] = set()
        self._suspension_holders: set[str] = set()

    @property
    def suspended(self) -> bool:
        """Whether at least one subsystem still owns the deadline pause."""
        return bool(self._suspension_holders)

    def add(self, deadline: "_Deadline") -> None:
        self._live.add(deadline)
        if self.suspended:
            deadline.suspend()

    def discard(self, deadline: "_Deadline") -> None:
        self._live.discard(deadline)

    def suspend(self, holder: str = _DEFAULT_HOLDER) -> None:
        """Pause all deadline clocks for one idempotent owner."""
        if holder in self._suspension_holders:
            return
        already_suspended = self.suspended
        self._suspension_holders.add(holder)
        if already_suspended:
            return
        for deadline in self._live:
            deadline.suspend()

    def resume(self, holder: str = _DEFAULT_HOLDER) -> None:
        """Release one owner and resume clocks after the final owner leaves."""
        if holder not in self._suspension_holders:
            return
        self._suspension_holders.remove(holder)
        if self.suspended:
            return
        for deadline in self._live:
            deadline.resume()


class _Deadline:
    """``asyncio.timeout`` that reports expiry as a typed :class:`RolloutTimeout`.

    A bare ``asyncio.timeout`` surfaces expiry as ``TimeoutError``, which is
    indistinguishable from a ``TimeoutError`` raised by the wrapped code itself. This
    consults ``expired()`` so only a real deadline breach is relabelled, and anything
    else propagates untouched.

    ``seconds=None`` disables the deadline, matching ``asyncio.timeout`` semantics.
    ``registry`` puts the deadline clock in units of inference clock-time, not wall clock-time:
    When a colocated engine is suspended for training, inference deadlines should not tick down.
    """

    def __init__(
        self,
        seconds: Optional[float],
        description: str,
        registry: Optional[RequestDeadlineRegistry] = None,
    ) -> None:
        self._seconds = seconds
        self._description = description
        self._timeout: Optional[asyncio.Timeout] = None
        self._registry = registry
        self._remaining: Optional[float] = None

    async def __aenter__(self) -> "_Deadline":
        self._timeout = asyncio.timeout(self._seconds)
        await self._timeout.__aenter__()
        if self._registry is not None:
            self._registry.add(self)
        return self

    async def __aexit__(self, exc_type, exc, tb) -> Optional[bool]:
        assert self._timeout is not None
        if self._registry is not None:
            self._registry.discard(self)
        try:
            return await self._timeout.__aexit__(exc_type, exc, tb)
        except TimeoutError as timeout_error:
            if not self._timeout.expired():
                raise
            raise RolloutTimeout(
                f"{self._description} exceeded {self._seconds}s"
            ) from timeout_error

    def suspend(self) -> None:
        """Disarm the clock, banking whatever budget is left."""
        if (
            self._timeout is None
            or self._remaining is not None
            or self._timeout.expired()
        ):
            return
        when = self._timeout.when()
        if when is None:
            return
        self._remaining = max(0.0, when - asyncio.get_running_loop().time())
        self._timeout.reschedule(None)

    def resume(self) -> None:
        """Re-arm the clock with the banked budget."""
        if self._timeout is None or self._remaining is None:
            return
        self._timeout.reschedule(asyncio.get_running_loop().time() + self._remaining)
        self._remaining = None


@dataclass(frozen=True)
class ValidationRollout:
    """Per-request settings for an out-of-band validation rollout."""

    task_to_env: dict[str, EnvironmentInterface]
    num_generations_per_prompt: int
    sampling_params: GenerationSamplingParams


class AsyncRolloutImpl:
    """Manages per-prompt multi-turn rollouts, producing a PromptGroupRecord per call.

    Each run_rollout takes one prompt and returns num_generations_per_prompt completions
    generated concurrently via asyncio.gather.
    """

    def __init__(
        self,
        tokenizer: TokenizerType,
        task_to_env: dict[str, EnvironmentInterface],
        num_generations_per_prompt: int,
        max_seq_len: int,
        max_rollout_turns: int,
        policy_generation: GenerationInterface,
        timeouts: RolloutTimeouts = RolloutTimeouts(),
        deadline_registry: Optional[RequestDeadlineRegistry] = None,
        **kwargs: Any,
    ) -> None:
        self._tokenizer = tokenizer
        self._task_to_env = task_to_env
        self._num_generations_per_prompt = num_generations_per_prompt
        self._max_seq_len = max_seq_len
        self._max_rollout_turns = max_rollout_turns
        self._policy_generation = policy_generation
        self._timeouts = timeouts
        self._deadline_registry = deadline_registry

    def pop_mask_rule_metrics(self) -> dict[str, float]:
        """env.mask_sample_rules apply to NeMo-Gym responses only; nothing to report."""
        return {}

    async def run_rollout(
        self,
        input_sample: DatumSpec,
        *,
        rollout_ids: Optional[list[str]] = None,
        generation_indices: Optional[list[int]] = None,
        on_completion: Optional[RolloutCompletionCallback] = None,
        recovery_granularity: RecoveryGranularity = RecoveryGranularity.SIBLING,
        environment_instance_id: Optional[str] = None,
        dispatch_recorder: Optional[RolloutDispatchRecorder] = None,
        validation: ValidationRollout | None = None,
    ) -> PromptGroupRecord:
        """Run num_generations_per_prompt rollouts for one prompt.

        Args:
            input_sample: A single prompt (one DatumSpec entry).
            rollout_ids: Unsupported here — token capture is NeMo-Gym only.

        Returns:
            PromptGroupRecord with num_generations_per_prompt completions.
        """
        assert rollout_ids is None, (
            "token capture (rollout_ids) is only supported on the NeMo-Gym path"
        )
        assert generation_indices is None, (
            "partial sibling dispatch is only supported on the NeMo-Gym path"
        )
        assert on_completion is None, (
            "streamed completion callbacks are only supported on the NeMo-Gym path"
        )
        assert recovery_granularity is RecoveryGranularity.SIBLING, (
            "recovery granularity is only supported on the NeMo-Gym path"
        )
        assert environment_instance_id is None, (
            "Gym checkpoint ownership is only supported on the NeMo-Gym path"
        )
        assert dispatch_recorder is None, (
            "dispatch recording is only supported on the NeMo-Gym path"
        )
        timer = Timer()
        timer_prefix = "timing/rollout"
        timer.start(f"{timer_prefix}/total")

        with timer.time(f"{timer_prefix}/run_rollouts"):
            results = await _gather_cancelling_siblings(
                [
                    (
                        self._run_single_rollout(input_sample, traj_idx)
                        if validation is None
                        else self._run_single_rollout(
                            input_sample, traj_idx, validation=validation
                        )
                    )
                    for traj_idx in range(
                        self._num_generations_per_prompt
                        if validation is None
                        else validation.num_generations_per_prompt
                    )
                ]
            )
            completions = [c for c, _ in results]
            all_sample_metrics = [m for _, m in results]

        with timer.time(f"{timer_prefix}/aggregate_metrics"):
            rollout_metrics = self._aggregate_rollout_metrics(
                completions, all_sample_metrics
            )

        timer.stop(f"{timer_prefix}/total")
        rollout_metrics.update(timer.get_timing_metrics("sum"))

        return PromptGroupRecord(
            prompt_idx=input_sample["idx"],
            prompt=input_sample["message_log"],
            extra_env_info=input_sample["extra_env_info"],
            metadata={"task_name": input_sample["task_name"]},
            completions=completions,
            rollout_metrics=rollout_metrics,
            loss_multiplier=float(input_sample.get("loss_multiplier", 1.0)),
        )

    async def _run_single_rollout(
        self,
        input_sample: DatumSpec,
        traj_idx: int,
        *,
        validation: ValidationRollout | None = None,
    ) -> tuple[Completion, dict]:
        """Run one multi-turn rollout for a single generation index."""
        current_message_log = copy.deepcopy(input_sample["message_log"])
        input_sample_data: Mapping[str, Any] = input_sample
        native_generation_data = {
            key: input_sample_data[key]
            for key in VLLM_PROMPT_KEYS
            if key in input_sample_data
        }
        current_extra_env_info = copy.deepcopy(input_sample["extra_env_info"])
        current_stop_strings = input_sample.get("stop_strings", None)
        task_name = input_sample["task_name"]

        total_reward = 0.0
        reward_components: dict[str, float] = {}
        turn_count = 0
        # token statistics
        total_token_count = 0
        assistant_token_count = 0
        env_token_count = 0
        # truncated statistics
        terminated = False
        truncated = False
        max_turns_reached = False

        # Track per-turn metrics
        turn_gen_tokens = []
        turn_input_tokens = []
        turn_total_tokens = []
        # Track per-turn per-worker token accounting if available
        per_worker_token_counts = {}  # worker_idx -> token_count

        for _ in range(self._max_rollout_turns):
            if terminated or truncated:
                break

            turn_count += 1
            turn_native_generation_data = dict(native_generation_data)
            # Raw processor content describes only the original conversation.
            # Later turns keep the media but use the updated pre-tokenized prefix.
            if turn_count > 1 and VLLM_CONTENT_KEY in turn_native_generation_data:
                turn_native_generation_data[VLLM_CONTENT_KEY] = None

            output_caps = _output_caps(
                [current_extra_env_info], self._policy_generation
            )
            # Generate response for this sample using async generation.
            # A failure here must not be absorbed: returning a partial completion
            # would commit a zero-reward row that still counts toward this prompt
            # group's GRPO baseline, silently biasing every sibling's advantage.
            try:
                (
                    assistant_message,
                    input_lengths,
                    gen_metrics,
                ) = await self._generate_response(
                    current_message_log,
                    current_stop_strings,
                    native_generation_data=turn_native_generation_data,
                    output_caps=output_caps,
                    **(
                        {"sampling_params": validation.sampling_params}
                        if validation is not None
                        else {}
                    ),
                )
            except UnsupportedOutputCap:
                raise
            except Exception as e:
                raise _classify_generation_failure(
                    e, prompt_idx=input_sample["idx"], traj_idx=traj_idx
                ) from e

            current_message_log.append(assistant_message)

            # Check if response was truncated (hit max_tokens without stop token)
            response_truncated = gen_metrics.pop("_response_truncated", None)
            if response_truncated is not None and response_truncated[0]:
                truncated = True

            # Update token counts
            gen_token_count = len(assistant_message["token_ids"])
            assistant_token_count += gen_token_count
            total_token_count += gen_token_count
            turn_gen_tokens.append(gen_token_count)
            turn_input_tokens.append(int(input_lengths))
            turn_total_tokens.append(int(input_lengths) + gen_token_count)
            # Per-worker load accounting
            if "gen_leader_worker_idx" in gen_metrics:
                worker_idx = int(gen_metrics["gen_leader_worker_idx"])
                per_worker_token_counts[worker_idx] = (
                    per_worker_token_counts.get(worker_idx, 0) + gen_token_count
                )

            # Create single-sample batch for environment interaction
            sample_batch = BatchedDataDict[DatumSpec](
                {
                    "message_log": [current_message_log],
                    "extra_env_info": [current_extra_env_info],
                    "task_name": [task_name],
                }
            )
            # Get environment feedback.
            # calculate_rewards uses blocking ray.get internally. Running it
            # directly on the asyncio event loop (which this coroutine runs on)
            # blocks every other in-flight rollout coroutine for the entire env
            # step. In this case, need to wrap with asyncio.to_thread to make
            # this function yieldable.
            #
            # The deadline frees this rollout, not the thread: Python cannot kill a
            # running thread, so a hung env call keeps occupying a thread-pool slot
            # until its own ray.get returns. Unblocking the rollout is still what
            # matters -- otherwise it holds a max_inflight_prompts permit forever.
            async with _Deadline(self._timeouts.env_s, "environment step"):
                env_output = await asyncio.to_thread(
                    calculate_rewards,
                    sample_batch,
                    self._task_to_env if validation is None else validation.task_to_env,
                )

            # Update reward and termination statistics
            if isinstance(env_output.rewards, dict):
                for name, reward in env_output.rewards.items():
                    value = float(reward[0].item())
                    reward_components[name] = reward_components.get(name, 0.0) + value
                    total_reward += value
            else:
                total_reward += float(env_output.rewards[0].item())
            terminated = env_output.terminateds[0].item()
            env_obs_content = env_output.observations[0]["content"]
            tokenized_obs = self._tokenizer(
                env_obs_content, return_tensors="pt", add_special_tokens=False
            ).input_ids[0]

            # Check for sequence length overflow
            if (
                input_lengths + gen_token_count + len(tokenized_obs)
                >= self._max_seq_len
            ):
                # Truncate environment observation
                max_env_tokens = self._max_seq_len - input_lengths - gen_token_count
                if max_env_tokens > 0:
                    tokenized_obs = tokenized_obs[:max_env_tokens]
                else:
                    tokenized_obs = torch.empty(0, dtype=tokenized_obs.dtype)
                truncated = True

            env_message: dict[str, Any] = {
                "role": env_output.observations[0]["role"],
                "content": env_obs_content,
                "token_ids": tokenized_obs,
            }
            routed_template = _find_routed_experts_template(current_message_log)
            if routed_template is not None:
                env_message["routed_experts"] = _dummy_routed_experts_for_tokens(
                    tokenized_obs, routed_template
                )
            current_message_log.append(env_message)

            # Update token counts
            env_token_count += len(tokenized_obs)
            total_token_count += len(tokenized_obs)

            # Update sample state for next turn
            if not terminated and not truncated:
                if env_output.next_stop_strings[0] is not None:
                    current_stop_strings = env_output.next_stop_strings[0]
                if env_output.metadata[0] is not None:
                    current_extra_env_info = env_output.metadata[0]

        else:
            # Reached max turns without termination or truncation.
            max_turns_reached = True

        completion = Completion(
            message_log=current_message_log,
            env_extras=current_extra_env_info,
            truncated=truncated,
            reward=total_reward,
            reward_components=reward_components or None,
        )
        sample_metrics = {
            "turn_count": turn_count,
            "total_tokens": total_token_count,
            "assistant_tokens": assistant_token_count,
            "env_tokens": env_token_count,
            "terminated": terminated,
            "max_turns_reached": max_turns_reached,
            "turn_gen_tokens": turn_gen_tokens,
            "turn_input_tokens": turn_input_tokens,
            "turn_total_tokens": turn_total_tokens,
            "per_worker_token_counts": per_worker_token_counts,
        }
        return completion, sample_metrics

    async def _generate_response(
        self,
        message_log: list[dict],
        stop_strings: list[str] | None,
        *,
        native_generation_data: dict[str, Any] | None = None,
        output_caps: list[int | None] | None = None,
        sampling_params: GenerationSamplingParams | None = None,
    ) -> tuple[dict, torch.Tensor, dict[str, Any]]:
        """Generate a single-turn response for one sample.

        Returns:
            Tuple of (assistant_message, input_lengths, gen_metrics)
        """
        # Flatten both tokens and model-ready multimodal inputs. Building this
        # from token_ids alone leaves expanded media placeholders in the prompt
        # without the pixel tensors Megatron needs to project.
        flat_messages, input_lengths = batched_message_log_to_flat_message(
            [message_log],
            pad_value_dict={"token_ids": self._tokenizer.pad_token_id},
        )
        input_ids = flat_messages["token_ids"]
        generation_input_data = BatchedDataDict[GenerationDatumSpec](
            {
                "input_ids": input_ids,
                "input_lengths": input_lengths,
                "stop_strings": [stop_strings],
            }
        )
        generation_input_data.update(
            flat_messages.get_multimodal_dict(as_tensors=False)
        )
        if native_generation_data:
            # This method handles one sample; vLLM's formatter expects batched
            # native content/media side channels.
            generation_input_data.update(
                {key: [value] for key, value in native_generation_data.items()}
            )
        if output_caps is not None:
            generation_input_data["max_new_tokens_for_sample"] = output_caps

        if sampling_params is not None:
            generation_input_data["sampling_params"] = [sampling_params]

        # Generate response
        # TODO: update generate_async to return a single item directly
        output = None
        async with _Deadline(
            self._timeouts.generation_s,
            "generation turn",
            registry=self._deadline_registry,
        ):
            async for _idx, output in self._policy_generation.generate_async(
                generation_input_data
            ):
                pass

        # Build assistant message
        input_len = int(input_lengths[0].item())
        total_len = int(output["unpadded_sequence_lengths"][0].item())
        output_ids = output["output_ids"]
        generated_ids = output_ids[0, input_len:total_len]

        assistant_message: dict = {
            "role": "assistant",
            "content": self._tokenizer.decode(generated_ids, skip_special_tokens=True),
            "token_ids": generated_ids,
        }
        if "logprobs" in output:
            assistant_message["generation_logprobs"] = output["logprobs"][
                0, input_len:total_len
            ]
        if "routed_experts" in output:
            routed_experts = output["routed_experts"][0]
            prefix_length = _attach_routed_experts_to_message_log_prefix(
                message_log, routed_experts
            )
            if prefix_length != input_len:
                raise RuntimeError(
                    "message_log token length does not match generation input_length "
                    f"({prefix_length} != {input_len})."
                )
            assistant_message["routed_experts"] = slice_routed_experts(
                routed_experts, input_len, total_len
            )

        # Calculate generation metrics
        gen_metrics: dict[str, Any] = {}
        if "gen_leader_worker_idx" in output:
            v = output["gen_leader_worker_idx"][0]
            try:
                gen_metrics["gen_leader_worker_idx"] = (
                    int(v[0]) if isinstance(v, list) else int(v)
                )
            except (IndexError, TypeError, ValueError) as e:
                # Load-accounting metric only -- a malformed value must not fail the
                # rollout, but the catch stays narrow so a real error still surfaces.
                print(f"Error extracting gen_leader_worker_idx: {e}")
        if "truncated" in output:
            gen_metrics["_response_truncated"] = output["truncated"]

        return assistant_message, input_lengths, gen_metrics

    def _aggregate_rollout_metrics(
        self, completions: list[Completion], all_sample_metrics: list[dict]
    ) -> dict[str, Any]:
        """Aggregate per-sample metrics across all completions."""
        # Prepare lists of values for each metric.
        total_reward = [c.reward for c in completions]
        turn_count = [m["turn_count"] for m in all_sample_metrics]
        # token metrics
        total_tokens = [m["total_tokens"] for m in all_sample_metrics]
        assistant_tokens = [m["assistant_tokens"] for m in all_sample_metrics]
        env_tokens = [m["env_tokens"] for m in all_sample_metrics]
        # truncated metrics
        truncated = [c.truncated for c in completions]
        terminated = [m["terminated"] for m in all_sample_metrics]
        max_turns_reached = [m["max_turns_reached"] for m in all_sample_metrics]

        # max_gen_tokens_per_turn: Diagnostic for long single generations
        max_gen_tokens_per_turn = [
            max(m["turn_gen_tokens"]) if m["turn_gen_tokens"] else 0
            for m in all_sample_metrics
        ]

        # Aggregate metrics across all samples.
        n = len(all_sample_metrics)
        rollout_metrics: dict[str, Any] = {
            **calculate_single_metric(total_reward, n, "total_reward"),
            # turn metrics
            "total_turns": sum(turn_count),
            **calculate_single_metric(turn_count, n, "turns_per_sample"),
            "turns_per_sample/p95": pct(turn_count, 95),
            "turns_per_sample/p99": pct(turn_count, 99),
            # token metrics
            **calculate_single_metric(total_tokens, n, "total_tokens_per_sample"),
            **calculate_single_metric(assistant_tokens, n, "gen_tokens_per_sample"),
            **calculate_single_metric(env_tokens, n, "env_tokens_per_sample"),
            # max_gen_tokens_per_turn: Diagnostic for long single generations
            "max_gen_tokens_per_turn/max": max(max_gen_tokens_per_turn),
            "max_gen_tokens_per_turn/mean": sum(max_gen_tokens_per_turn) / n,
            "max_gen_tokens_per_turn/p95": pct(max_gen_tokens_per_turn, 95),
            # truncated metrics
            "truncation_rate": sum(truncated) / n,
            "natural_termination_rate": sum(terminated) / n,
            "max_turns_reached_rate": sum(max_turns_reached) / n,
        }

        if "per_worker_token_counts" in all_sample_metrics[0]:
            per_worker_token_counts: dict[int, int] = {}
            for m in all_sample_metrics:
                for k, v in m["per_worker_token_counts"].items():
                    per_worker_token_counts[k] = per_worker_token_counts.get(k, 0) + v
            rollout_metrics["per_worker_token_counts"] = per_worker_token_counts

        # Per-turn token histograms (flat across all turns, distinct from the
        # per-sample histograms emitted via calculate_single_metric above).
        rollout_metrics["histogram/gen_tokens_length"] = [
            t for m in all_sample_metrics for t in m["turn_gen_tokens"]
        ]
        rollout_metrics["histogram/input_tokens_length"] = [
            t for m in all_sample_metrics for t in m["turn_input_tokens"]
        ]
        rollout_metrics["histogram/total_tokens_length"] = [
            t for m in all_sample_metrics for t in m["turn_total_tokens"]
        ]

        # Necessary for downstream nemo rl logging/printing.
        rollout_metrics["mean_gen_tokens_per_sample"] = rollout_metrics[
            "gen_tokens_per_sample/mean"
        ]
        return rollout_metrics


class AsyncNemoGymRolloutImpl:
    """Manages per-prompt NeMo-Gym rollouts, producing a PromptGroupRecord per call.

    Each run_rollout takes one prompt and returns num_generations_per_prompt completions
    batched through a single NeMo-Gym run_rollouts call.
    """

    _forest_training: bool = False

    def __init__(
        self,
        tokenizer: TokenizerType,
        task_to_env: dict[str, EnvironmentInterface],
        num_generations_per_prompt: int,
        max_seq_len: int,
        max_rollout_turns: int,
        generation_config: GenerationConfig,
        mask_env_flagged_samples: bool = True,
        # Operator-side mask_sample rules over the Gym response (env.mask_sample_rules);
        # empty means the response is used as-is.
        mask_sample_rules: Sequence[MaskSampleRule] = (),
        reward_penalty_config: Optional[dict[str, Any]] = None,
        # Optional so direct construction does not have to carry the resiliency wiring;
        # RolloutManager always passes both explicitly.
        timeouts: Optional[RolloutTimeouts] = None,
        deadline_registry: Optional[RequestDeadlineRegistry] = None,
        retry_policy: Optional[RolloutRetryPolicy] = None,
        # Shared with the owning RolloutManager so row-level re-dispatches are visible
        # in the same counters as everything else. None when constructed directly.
        stats: Optional[RolloutStats] = None,
        # Length-based reward shaping for low-effort prompts; None disables it.
        effort_config: Optional[EffortLevelsConfig] = None,
        log_full_result_tables: bool = False,
        forest_training: bool = False,
        length_penalty_config: LengthPenaltyConfig | None = None,
        **kwargs: Any,
    ) -> None:
        self._tokenizer = tokenizer
        self._task_to_env = task_to_env
        self._num_generations_per_prompt = num_generations_per_prompt
        self._max_seq_len = max_seq_len
        self._generation_config = generation_config
        self._mask_env_flagged_samples = mask_env_flagged_samples
        self._mask_sample_rules = tuple(mask_sample_rules)
        # Rule hits since the last pop_mask_rule_metrics(). Unlike the per-group
        # rollout_metrics, these also count groups that are filtered or retried.
        self._mask_rule_step_stats = MaskRuleStepStats()
        self._log_full_result_tables = log_full_result_tables
        self._reward_penalty_config = reward_penalty_config
        self._forest_training = forest_training
        self._length_penalty_config = length_penalty_config
        self._timeouts = timeouts if timeouts is not None else RolloutTimeouts()
        self._deadline_registry = deadline_registry
        self._max_gym_row_attempts = (
            retry_policy
            if retry_policy is not None
            else RolloutRetryPolicy.single_attempt()
        ).max_gym_row_attempts
        self._stats = stats
        self._effort_config = effort_config
        # Small integers keep Gym task IDs safe for NumPy/W&B numeric metrics.
        self._next_nemo_gym_task_index = 0

        self._dispatch_admission_gate: DataPlaneCheckpointBarrier | None = None

        self._validate_init_params()

    def get_next_nemo_gym_task_index(self) -> int:
        """Return the next attempt ID for checkpointing."""
        return self._next_nemo_gym_task_index

    def set_next_nemo_gym_task_index(self, value: int) -> None:
        """Restore the next attempt ID before dispatching rollouts."""
        if not isinstance(value, int) or isinstance(value, bool) or value < 0:
            raise ValueError("next NeMo-Gym task index must be a non-negative integer")
        self._next_nemo_gym_task_index = value

    def take_nemo_gym_task_index(self) -> int:
        """Return a fresh Gym task index, one no earlier dispatch carried."""
        task_index = self._next_nemo_gym_task_index
        self._next_nemo_gym_task_index += 1
        return task_index

    def set_rollout_dispatch_admission_gate(
        self, gate: DataPlaneCheckpointBarrier
    ) -> None:
        """Bind the controller-owned dispatch barrier of Gym checkpoint coordination.

        A ``gym_dispatch`` section is held only while the Ray streaming RPC is
        submitted. The returned stream is consumed after it is released, so a
        checkpoint of this barrier does not wait for generation, completion
        callbacks, finalization, or TQ writes.
        """
        if self._dispatch_admission_gate is not None:
            raise RuntimeError("Gym rollout dispatch admission gate is already bound")
        self._dispatch_admission_gate = gate

    async def run_rollout(
        self,
        input_sample: DatumSpec,
        *,
        rollout_ids: Optional[list[str]] = None,
        generation_indices: Optional[list[int]] = None,
        on_completion: Optional[RolloutCompletionCallback] = None,
        recovery_granularity: RecoveryGranularity = RecoveryGranularity.SIBLING,
        environment_instance_id: Optional[str] = None,
        dispatch_recorder: Optional[RolloutDispatchRecorder] = None,
        task_indices: Optional[Mapping[int, int]] = None,
    ) -> PromptGroupRecord:
        """Run num_generations_per_prompt rollouts for one prompt.

        Args:
            input_sample: A single prompt (one DatumSpec entry).
            rollout_ids: Token-capture mode: gate-registered rollout ids, one
                per generation, riding each row's run body as the opaque
                ``_ng_rollout_id`` key (agents stamp /ng-rollout/<id> from it;
                zero agent changes).
            dispatch_recorder: Recovery-ledger hooks that mark each submission
                dispatched and unwind rows Gym refuses at checkpoint admission.
            task_indices: The Gym task index of each generation index's row.
                Without it, every row takes one fresh index.

        Returns:
            PromptGroupRecord with num_generations_per_prompt completions.
        """
        timer = Timer()
        timer_prefix = "timing/rollout"
        timer.start(f"{timer_prefix}/total")

        rollout_inputs = self._build_inputs(
            input_sample,
            task_index=(
                self.take_nemo_gym_task_index() if task_indices is None else None
            ),
            task_indices=task_indices,
            rollout_ids=rollout_ids,
            generation_indices=generation_indices,
        )
        # Stamping removes legacy task markers, so decide ownership from the
        # original sample. Other Gym agents can supply their own identity.
        source = input_sample["extra_env_info"]
        completions, prompt_message_log, rollout_metrics = await self._run_rollouts(
            rollout_inputs,
            timer,
            timer_prefix,
            owns_osworld_identity=rollout_ids is not None
            and source is not None
            and _osworld_task_id(source) is not None,
            on_completion=on_completion,
            recovery_granularity=recovery_granularity,
            gym_instance_id=environment_instance_id,
            dispatch_recorder=dispatch_recorder,
        )
        # Token-capture receipt rows carry empty message logs by design: the
        # finalizer rebuilds the canonical row (and its media) from the capture
        # ledger, and attach_static_multimodal_payload's fewer-user-turns guard
        # would reject every receipt group.
        receipt_mode = bool(completions) and "ng_receipt" in (
            completions[0].env_extras or {}
        )
        if not receipt_mode:
            source_message_log = input_sample["message_log"]
            # Prompt and completion logs may alias message dictionaries. Share
            # one identity set so rollout-matched media cannot be overwritten
            # through a second view after its marker is consumed.
            processed_target_ids: set[int] = set()
            attach_static_multimodal_payload(
                prompt_message_log,
                source_message_log,
                processed_target_ids=processed_target_ids,
                tokenizer=self._tokenizer,
            )
            for completion in completions:
                attach_static_multimodal_payload(
                    completion.message_log,
                    source_message_log,
                    processed_target_ids=processed_target_ids,
                    tokenizer=self._tokenizer,
                )

        timer.stop(f"{timer_prefix}/total")
        rollout_metrics.update(timer.get_timing_metrics("sum"))

        attribution_key = get_nemo_gym_attribution_key(rollout_inputs[0])
        if attribution_key is None:
            raise ValueError("NeMo-Gym did not return a resolved attribution key")
        if any(
            get_nemo_gym_attribution_key(row) != attribution_key
            for row in rollout_inputs[1:]
        ):
            raise ValueError(
                "NeMo-Gym resolved one prompt group to inconsistent attribution keys"
            )
        record_extra_env_info = copy.deepcopy(input_sample["extra_env_info"])
        record_extra_env_info["attribution_key"] = attribution_key
        resolved_agent_ref = rollout_inputs[0].get("agent_ref")
        if resolved_agent_ref is not None:
            record_extra_env_info["agent_ref"] = copy.deepcopy(resolved_agent_ref)
        else:
            record_extra_env_info.pop("agent_ref", None)

        return PromptGroupRecord(
            prompt_idx=input_sample["idx"],
            prompt=prompt_message_log,
            extra_env_info=record_extra_env_info,
            # Preserve dataset identity for prompt recycling and checkpoint resume.
            # Gym dispatch uses task_to_env["nemo_gym"], independently of this label.
            metadata={"task_name": input_sample.get("task_name")},
            completions=completions,
            rollout_metrics=rollout_metrics,
            loss_multiplier=float(input_sample.get("loss_multiplier", 1.0)),
        )

    async def run_validation_rollout(
        self, input_sample: DatumSpec, validation: ValidationRollout
    ) -> PromptGroupRecord:
        """Score one Gym prompt group from environment results."""
        inputs = self._build_inputs(
            input_sample,
            task_index=self.take_nemo_gym_task_index(),
            validation=validation,
        )
        count = len(inputs)
        shard_set = as_nemo_gym_shard_set(self._task_to_env["nemo_gym"])
        results: list[dict | None] = [None] * count
        async with _Deadline(self._timeouts.rollout_s, "Gym validation prompt"):
            await self._stream_rows(
                shard_set.pick_handle_for_group(inputs),
                inputs,
                results,
                [None] * count,
                count,
                "timing/validation/rollout",
                recovery_granularity=RecoveryGranularity.PROMPT_GROUP,
                skip_postprocess=True,
            )
        completions = []
        lengths: list[int] = []
        for result in results:
            if result is None:
                raise RuntimeError("NeMo-Gym validation returned an incomplete group")
            full_result = result["full_result"]
            response = full_result.get("response") or {}
            usage = response.get("usage") or {}
            output_tokens = usage.get("output_tokens")
            if isinstance(output_tokens, int):
                lengths.append(output_tokens)
            message_log = result["message_log"]
            if not message_log and response.get("output"):
                message_log = [
                    {
                        "role": "assistant",
                        "content": json.dumps(response["output"], ensure_ascii=False),
                    }
                ]
            completions.append(
                Completion(
                    message_log=message_log,
                    env_extras=None,
                    truncated=False,
                    reward=float(full_result["reward"]),
                )
            )
        metrics = {}
        if len(lengths) == count:
            metrics["mean_gen_tokens_per_sample"] = sum(lengths) / count
        return PromptGroupRecord(
            prompt_idx=input_sample["idx"],
            prompt=input_sample["message_log"],
            extra_env_info=None,
            metadata={"task_name": "nemo_gym"},
            completions=completions,
            rollout_metrics=metrics,
        )

    def _validate_init_params(self) -> None:
        """Validate initialization parameters."""
        # Validate generation config.
        for key in ["stop_strings", "stop_token_ids"]:
            assert not self._generation_config[key], (  # type: ignore
                f"{key} is not supported in the generation config in NeMo-Gym path!"
            )

    def _build_inputs(
        self,
        input_sample: DatumSpec,
        *,
        task_index: Optional[int] = None,
        task_indices: Optional[Mapping[int, int]] = None,
        rollout_ids: Optional[list[str]] = None,
        generation_indices: Optional[list[int]] = None,
        validation: ValidationRollout | None = None,
    ) -> list[dict]:
        """Build N row dicts from input_sample, applying generation config params.

        Rows take ``task_index``, or each its own entry of ``task_indices``.
        """
        if (task_index is None) == (task_indices is None):
            raise ValueError("pass exactly one of task_index and task_indices")
        # Build a template row from the input_sample's extra_env_info, applying generation params.
        template_row: dict = copy.deepcopy(input_sample["extra_env_info"])  # type: ignore
        # One fresh ID per run_rollout attempt, shared by all sibling rows.
        # Gym keys rollouts by task + rollout index (observability capture when
        # no _ng_rollout_id is set, Harbor job folders), so a repeated dataset
        # ID would reuse an earlier attempt's key. Unlike the async collector,
        # this is NOT the prompt's dataloader position. Do not mutate the source
        # sample. Row-level redispatch reuses these rows and keeps the same ID.
        # A row that continues a restored episode instead keeps the index it was
        # first sent with (``task_indices``): Gym resumes the episode only for
        # the task it recorded, whose ID a row without one takes from it.
        template_row[NEMO_GYM_TASK_INDEX_KEY] = task_index
        template_row.pop(NEMO_GYM_SKIP_TOKEN_CAPTURE_KEY, None)
        if validation is not None:
            template_row[NEMO_GYM_SKIP_TOKEN_CAPTURE_KEY] = True

        # Gym applies these to the agent's model calls. A row-level max_seq_len limit
        # would mean "max new tokens", not "total sequence length", so none is set.
        template_row[NEMO_GYM_MODEL_SAMPLING_KEY] = {
            "temperature": self._generation_config["temperature"]
            if validation is None
            else validation.sampling_params.temperature,
            "top_p": self._generation_config["top_p"]
            if validation is None
            else validation.sampling_params.top_p,
            "max_output_tokens": self._generation_config["max_new_tokens"],
        }

        num_generations = (
            self._num_generations_per_prompt
            if validation is None
            else validation.num_generations_per_prompt
        )
        # Build N rows with distinct rowidxs so run_rollouts can sort them correctly.
        if rollout_ids is not None:
            assert len(rollout_ids) == self._num_generations_per_prompt, (
                "token-capture rollout ids must be one per generation"
            )
        group_id = template_row.get(NEMO_GYM_GROUP_ID_KEY) or uuid.uuid4().hex
        group_attempt = template_row.get(NEMO_GYM_GROUP_ATTEMPT_KEY, 0)
        if (
            not isinstance(group_attempt, int)
            or isinstance(group_attempt, bool)
            or group_attempt < 0
        ):
            raise ValueError(
                f"{NEMO_GYM_GROUP_ATTEMPT_KEY} must be a non-negative integer"
            )
        indices = (
            list(range(num_generations))
            if generation_indices is None
            else list(generation_indices)
        )
        if len(indices) != len(set(indices)) or any(
            not 0 <= index < num_generations for index in indices
        ):
            raise ValueError(
                "generation_indices must be unique and within the prompt group"
            )
        if task_indices is not None and set(indices) - set(task_indices):
            raise ValueError("task_indices must cover every generation index")
        rows = []
        for i in indices:
            row = copy.deepcopy(template_row)
            if task_indices is not None:
                row[NEMO_GYM_TASK_INDEX_KEY] = task_indices[i]
            row["_rowidx"] = i
            row[NEMO_GYM_GROUP_ID_KEY] = group_id
            row[NEMO_GYM_GROUP_ATTEMPT_KEY] = group_attempt
            row[NEMO_GYM_ROLLOUT_INDEX_KEY] = i
            if rollout_ids is not None:
                # Opaque run-body carrier (Gym's _ng_rollout_id key): the agent
                # derives the id from the run body and stamps /ng-rollout/<id>
                # on every model call, so the TQ sample id IS the capture key.
                row["_ng_rollout_id"] = rollout_ids[i]
                _stamp_osworld_trajectory_identity(row)
            rows.append(row)
        return rows

    async def _stream_rows(
        self,
        nemo_gym_env: Any,
        pending: list[dict],
        results: list[Optional[dict]],
        shaping_by_rowidx: list[Optional[_EffortShapingMetrics]],
        total_rows: int,
        timer_prefix: str,
        on_completion: Optional[RolloutCompletionCallback] = None,
        dispatch_recorder: Optional[RolloutDispatchRecorder] = None,
        admission_closed_rows: Optional[set[int]] = None,
        recovery_granularity: RecoveryGranularity = RecoveryGranularity.SIBLING,
        *,
        skip_postprocess: bool = False,
    ) -> Optional[dict[str, Any]]:
        """Dispatch ``pending`` rows and fill their slots in ``results`` as they land.

        A row Gym refuses at checkpoint admission is re-sent on its own once
        dispatch admission reopens, while the other rows keep streaming.

        Args:
            nemo_gym_env: The NeMo-Gym environment actor handle.
            pending: Rows still awaiting a result; each carries its original ``_rowidx``.
            results: Full-length result list, mutated in place.
            shaping_by_rowidx: Per-row shaping metrics, populated before a
                completion can be published to the recovery ledger.
            total_rows: Size of the original prompt group, used to validate row indices.
            timer_prefix: Timer namespace forwarded to the environment.
            dispatch_recorder: Marks the submission dispatched in the recovery
                ledger and unwinds rows Gym refuses at checkpoint admission.
            admission_closed_rows: Rows Gym refused because a checkpoint had
                admission closed and that wait for their re-send; required with
                ``dispatch_recorder``.
            skip_postprocess: Return raw scoring results for validation.
            recovery_granularity: Whether a failed row is re-sent on its own or
                its whole prompt group is replaced.

        Returns:
            The environment's timing metrics, or None if the stream ended without them.

        Raises:
            A row's transport-shaped failure only once the stream has ended, and a
            data failure, or any row failure under prompt-group recovery, at once.
        """
        if dispatch_recorder is not None and admission_closed_rows is None:
            raise ValueError(
                "a dispatch recorder requires a admission_closed_rows collector"
            )
        env_timing_metrics: Optional[dict[str, Any]] = None
        row_failure: Optional[Exception] = None
        streams: set[asyncio.Task[None]] = set()
        finished: asyncio.Queue[asyncio.Task[None]] = asyncio.Queue()

        async def consume(pending_rows: list[dict], refusal_streak: int = 0) -> None:
            nonlocal env_timing_metrics, row_failure
            if refusal_streak:
                # The dispatch gate below waits out the checkpoint; the pause
                # only stops a hot loop if Gym stays closed after it opens.
                # Refusals spend no row attempt.
                await asyncio.sleep(
                    min(
                        _PARKED_REDISPATCH_BACKOFF_S * 2 ** min(refusal_streak - 1, 16),
                        _MAX_PARKED_REDISPATCH_BACKOFF_S,
                    )
                )
            dispatched = {row["_rowidx"] for row in pending_rows}
            inputs_by_rowidx = {row["_rowidx"]: row for row in pending_rows}
            received: set[int] = set()

            options: dict[str, Any] = {"num_returns": "streaming"}
            if self._forest_training:
                options["max_task_retries"] = 0
            # Forest groups are single-attempt. Read the scope here, not in the
            # actor: it is a ContextVar in this process, and NemoGym is a separate
            # Ray actor.
            remote_method = nemo_gym_env.run_rollouts.options(**options)
            validation_options = {"skip_postprocess": True} if skip_postprocess else {}
            gate = self._dispatch_admission_gate
            # ``dispatch_with_trace_context`` calls ``.remote`` synchronously.
            # Release admission immediately after Ray accepts the streaming RPC;
            # consuming the returned stream must remain live during Gym prepare.
            async with (
                gate.mutation("gym_dispatch") if gate is not None else nullcontext()
            ):
                if dispatch_recorder is None:
                    result_refs = dispatch_with_trace_context(
                        remote_method,
                        pending_rows,
                        timer_prefix,
                        per_prompt=in_per_prompt_scope(),
                        **validation_options,
                    )
                else:
                    # The ledger turns DISPATCHED only once Ray has accepted the
                    # RPC, and still inside the admission, so a checkpoint never
                    # counts an attempt that is waiting at the closed gate.
                    async with dispatch_recorder.submitting(
                        sorted(dispatched)
                    ) as mark_dispatched:
                        result_refs = dispatch_with_trace_context(
                            remote_method,
                            pending_rows,
                            timer_prefix,
                            per_prompt=in_per_prompt_scope(),
                        )
                        mark_dispatched()
                        assert admission_closed_rows is not None
                        admission_closed_rows.difference_update(dispatched)

            async for result_ref in result_refs:
                item = await result_ref
                if isinstance(item, GymAdmissionClosed):
                    rowidx = item.rowidx
                    if rowidx not in dispatched or rowidx in received:
                        raise ValueError(
                            f"NeMo-Gym refused row index {rowidx}, which is not an "
                            f"outstanding row of this attempt ({sorted(dispatched)})"
                        )
                    if dispatch_recorder is None:
                        raise item
                    received.add(rowidx)
                    # Unwound before the next row is read, so a checkpoint draining
                    # right now stops waiting on an episode Gym never admitted.
                    await dispatch_recorder.refused(rowidx)
                    assert admission_closed_rows is not None
                    admission_closed_rows.add(rowidx)
                    if item.timing_metrics is not None:
                        env_timing_metrics = item.timing_metrics
                    if self._stats is not None:
                        self._stats.record_gym_admission_closed()
                    # Re-sent on its own rather than after this stream ends: the
                    # admitted rows may sit in a cohort verifier, such as GenRM,
                    # that waits for this very row before any of them returns.
                    submit([inputs_by_rowidx[rowidx]], refusal_streak + 1)
                    continue
                if isinstance(item, GymRowFailure):
                    rowidx = item.rowidx
                    if rowidx not in dispatched or rowidx in received:
                        raise ValueError(
                            f"NeMo-Gym failed row index {rowidx}, which is not an "
                            f"outstanding row of this attempt ({sorted(dispatched)})"
                        )
                    received.add(rowidx)
                    if (
                        classify_rollout_failure(item.error) is not FailureClass.INFRA
                        or recovery_granularity is RecoveryGranularity.PROMPT_GROUP
                    ):
                        # The prompt fails as a whole, or its whole cohort is
                        # replaced; its other rows cannot save it.
                        raise item.error
                    if dispatch_recorder is not None:
                        # Released before the next row is read. A checkpoint
                        # draining right now waits on every dispatched attempt Gym
                        # did not export, while the siblings that would end this
                        # stream stay parked until it resumes.
                        await dispatch_recorder.replace_dropped([rowidx])
                    # Raised once the stream ends. The other rows keep running in
                    # Gym either way; ending the stream now would only re-send them
                    # while they still run.
                    if row_failure is None:
                        row_failure = item.error
                    continue
                rowidx, resolved_agent_ref, result, timing_metrics = item
                # Validated against the original group, not the pending subset: on a
                # re-dispatch the row keeps its original index so results stay ordered.
                if not isinstance(rowidx, int) or not 0 <= rowidx < total_rows:
                    raise ValueError(
                        f"NeMo-Gym returned invalid row index {rowidx!r} for "
                        f"{total_rows} inputs"
                    )
                if rowidx not in dispatched:
                    raise ValueError(
                        f"NeMo-Gym returned row index {rowidx}, which was not dispatched "
                        f"in this attempt ({sorted(dispatched)})"
                    )
                if rowidx in received:
                    raise ValueError(f"NeMo-Gym returned duplicate row index {rowidx}")
                received.add(rowidx)
                input_row = inputs_by_rowidx[rowidx]
                if input_row.get(NEMO_GYM_SKIP_TOKEN_CAPTURE_KEY) is True:
                    if result.get("receipt") is not None:
                        raise RuntimeError(
                            "Gym validation unexpectedly captured tokens"
                        )
                    results[rowidx] = result
                    continue
                if resolved_agent_ref is not None:
                    input_row["agent_ref"] = resolved_agent_ref
                    result["agent_ref"] = copy.deepcopy(resolved_agent_ref)
                else:
                    input_row.pop("agent_ref", None)
                    result.pop("agent_ref", None)
                attribution_key = get_nemo_gym_attribution_key(result)
                if attribution_key is None:
                    attribution_key = get_nemo_gym_attribution_key(input_row)
                if attribution_key is None:
                    raise ValueError(
                        "NeMo-Gym did not return a resolved attribution key"
                    )
                input_row["attribution_key"] = attribution_key
                result["attribution_key"] = attribution_key
                if "receipt" in result:
                    result["reward_checks"] = compute_reward_checks(
                        inputs_by_rowidx[rowidx],
                        self._effort_config,
                        text_checks=result["scored_text_checks"],
                    )
                    if self._length_penalty_config is not None:
                        result["reward_checks"] = replace(
                            result["reward_checks"],
                            length_penalty=prepare_length_penalty_input(
                                result,
                                inputs_by_rowidx[rowidx],
                                self._length_penalty_config,
                                self._tokenizer,
                            ),
                        )
                    logged_result = {
                        key: value
                        for key, value in result["full_result"].items()
                        if key != "reward"
                        and (
                            self._log_full_result_tables
                            or key.startswith(EPISODE_END_METRIC_PREFIX)
                        )
                    }
                    result["reward_log_context"] = RewardLogContext(
                        agent_name=harness_metric_namespace(
                            _nemo_gym_metric_namespace(inputs_by_rowidx[rowidx]),
                            result["full_result"],
                        ),
                        full_result_json=json.dumps(
                            logged_result, separators=(",", ":")
                        )
                        if logged_result
                        else None,
                    )
                else:
                    # Effort shaping and the penalties rewrite this reward in place.
                    result["reward_original"] = float(result["full_result"]["reward"])
                    shaping_by_rowidx[rowidx] = _apply_effort_shaping(
                        [result], [inputs_by_rowidx[rowidx]], self._effort_config
                    )
                results[rowidx] = result
                if on_completion is not None:
                    # Use the same conversion path as completed groups so streamed
                    # recovery records inherit the current mask and reward semantics.
                    # Completion callbacks are token-capture receipt-only, making this
                    # conversion lightweight and safe to repeat during group metrics.
                    row_completions, _, _ = self._results_to_completions([result])
                    await on_completion(rowidx, row_completions[0])
                if timing_metrics is not None:
                    env_timing_metrics = timing_metrics

        consume_stream: (
            Callable[[list[dict], int], Coroutine[Any, Any, None]] | None
        ) = consume

        def submit(pending_rows: list[dict], refusal_streak: int = 0) -> None:
            assert consume_stream is not None
            task = asyncio.create_task(consume_stream(pending_rows, refusal_streak))
            streams.add(task)
            # A re-send can fail while the original stream is still blocked;
            # see its failure without waiting for that stream to end.
            task.add_done_callback(finished.put_nowait)

        submit(pending)
        try:
            while streams:
                task = await finished.get()
                task.result()
                streams.remove(task)
        finally:
            # A failed stream or the group deadline must not leave a refused
            # row's re-send dispatching after the caller has moved on.
            try:
                for task in streams:
                    task.cancel()
                await asyncio.gather(*streams, return_exceptions=True)
            finally:
                # The mutually recursive closures, and a failed task's traceback,
                # otherwise retain receipt results until cyclic GC runs.
                consume_stream = None
                streams.clear()
                while not finished.empty():
                    finished.get_nowait()
                task = None

        if row_failure is not None:
            # The closure cell would otherwise hold the raised error, whose
            # traceback holds this frame.
            failure, row_failure = row_failure, None
            try:
                raise failure
            finally:
                failure = None
        return env_timing_metrics

    async def _replace_unreturned_rows(
        self,
        pending: list[dict],
        results: list[Optional[dict]],
        admission_closed_rows: set[int],
        *,
        dispatch_recorder: Optional[RolloutDispatchRecorder],
    ) -> None:
        """Re-stamp the rows a stream ended without with fresh rollout IDs.

        Gym runs every row of a ``/run`` as its own task, and an ended stream
        cancels none of them. A re-send under the same identity would run two
        copies of one episode. The old episodes keep running until the next
        checkpoint retires them.
        """
        if dispatch_recorder is None:
            return
        unreturned = [
            row
            for row in pending
            if results[row["_rowidx"]] is None
            and row["_rowidx"] not in admission_closed_rows
        ]
        if not unreturned:
            return
        replaced = await dispatch_recorder.replace_dropped(
            [row["_rowidx"] for row in unreturned]
        )
        if replaced is None:
            return
        for row in unreturned:
            row["_ng_rollout_id"] = replaced.rollout_ids[row["_rowidx"]]
        if len(pending) == len(results) and all(result is None for result in results):
            # No row of the cohort came back, so the whole cohort is replaced.
            # GenRM keeps failed group attempts, so new rollout IDs alone would
            # send every row straight back to the same failure. Refused rows,
            # which keep their rollout IDs, move to the new attempt too.
            for row in pending:
                row[NEMO_GYM_GROUP_ATTEMPT_KEY] = replaced.group_attempt

    async def _run_rollouts(
        self,
        inputs: list[dict],
        timer: Timer,
        timer_prefix: str,
        *,
        owns_osworld_identity: bool = False,
        on_completion: Optional[RolloutCompletionCallback] = None,
        recovery_granularity: RecoveryGranularity = RecoveryGranularity.SIBLING,
        gym_instance_id: Optional[str] = None,
        dispatch_recorder: Optional[RolloutDispatchRecorder] = None,
    ) -> tuple[list[Completion], LLMMessageLogType, dict[str, Any]]:
        """Dispatch rows to NeMo-Gym; return completions, prompt, and metrics.

        Sibling recovery re-dispatches only rows that never arrive. Prompt-group
        recovery performs one physical Gym dispatch here and delegates a complete
        cohort replacement to the outer recovery loop.
        """
        if not inputs:
            raise ValueError("NeMo-Gym rollout dispatch requires at least one row")
        # These rows are all one prompt's generations.
        # They share one Gym route and must stay on one instance.
        shard_set = as_nemo_gym_shard_set(self._task_to_env["nemo_gym"])
        nemo_gym_env = (
            shard_set.pick_handle_for_group(inputs)
            if gym_instance_id is None
            else shard_set.handle_for_checkpoint_instance(gym_instance_id)
        )
        instance_label = shard_set.instance_label(nemo_gym_env)
        instance_timer_prefix = f"{timer_prefix}/shard/{instance_label}"
        total_rows = self._num_generations_per_prompt
        # Re-dispatch maps NeMo-Gym's echoed _rowidx back onto the original group, so
        # the rows must carry the index _build_inputs stamped on them. Checked here
        # because the alternative is a KeyError several frames deeper.
        for row in inputs:
            rowidx = row.get("_rowidx")
            if not isinstance(rowidx, int) or not 0 <= rowidx < total_rows:
                raise ValueError(
                    f"NeMo-Gym input row carries invalid _rowidx={rowidx!r}; "
                    f"expected an index within {total_rows} generations"
                )
        expected_indices = [row["_rowidx"] for row in inputs]
        if len(expected_indices) != len(set(expected_indices)):
            raise ValueError("NeMo-Gym input rows contain duplicate _rowidx values")

        # Run generation and restore input order as results stream back.
        with timer.time(f"{timer_prefix}/run_rollouts"):
            results: list[dict | None] = [None for _ in range(total_rows)]
            shaping_by_rowidx: list[Optional[_EffortShapingMetrics]] = [
                None for _ in range(total_rows)
            ]
            env_timing_metrics: dict[str, Any] = {}
            # One deadline for the whole prompt group, re-dispatches included -- it is
            # the group that has a budget, not each attempt. It also spans the stream
            # rather than each await: NeMo-Gym yields rows as they finish, so a
            # per-await budget would reset every time a fast row landed and never fire
            # for the slow one holding the group up.
            # Kept across attempts so the failure below can name the transport error that
            # actually lost the rows. An intermediate attempt can absorb an INFRA error
            # and a later one end the stream cleanly-but-short, and without this the
            # operator reads "rows missing" with no cause attached at exactly the moment
            # they need one.
            # Exception, not BaseException: the only writer is the `except Exception`
            # below, and a wider annotation makes the `raise ... from last_error` at the
            # end unverifiable.
            last_error: Optional[Exception] = None
            max_row_attempts = (
                1
                if self._forest_training
                or recovery_granularity is RecoveryGranularity.PROMPT_GROUP
                else self._max_gym_row_attempts
            )
            async with _Deadline(
                self._timeouts.rollout_s,
                "NeMo-Gym prompt group",
                registry=self._deadline_registry,
            ):
                # Rows Gym refuses at checkpoint admission are re-sent inside
                # _stream_rows; only a lost or failed row spends an attempt.
                attempt = 1
                while attempt <= max_row_attempts:
                    pending = [row for row in inputs if results[row["_rowidx"]] is None]
                    if not pending:
                        break
                    if attempt > 1:
                        if owns_osworld_identity:
                            for row in pending:
                                _refresh_osworld_trajectory_identity(row)
                        print(
                            f"NeMo-Gym: re-dispatching {len(pending)}/{total_rows} "
                            f"row(s) (attempt {attempt}/{max_row_attempts})",
                            flush=True,
                        )
                        # Row re-dispatches are invisible in redispatch_total -- they
                        # recover a partial group instead of retrying the prompt -- so
                        # gym could retry rows all run with every counter flat.
                        if self._stats is not None:
                            self._stats.record_gym_row_redispatch(len(pending))
                    admission_closed_rows: set[int] = set()
                    try:
                        timing_metrics = await self._stream_rows(
                            nemo_gym_env,
                            pending,
                            results,
                            shaping_by_rowidx,
                            total_rows,
                            instance_timer_prefix,
                            on_completion=on_completion,
                            dispatch_recorder=dispatch_recorder,
                            admission_closed_rows=admission_closed_rows,
                            recovery_granularity=recovery_granularity,
                        )
                    except Exception as error:
                        last_error = error
                        # Only transport-shaped failures are worth another dispatch; a
                        # prompt NeMo-Gym cannot serve fails the same way every time.
                        resend = (
                            classify_rollout_failure(error) is FailureClass.INFRA
                            and attempt < max_row_attempts
                        )
                        if not resend:
                            # The group's abandon queues its unreturned rows for
                            # the next checkpoint to retire.
                            error.add_note(
                                f"NeMo-Gym instance '{instance_label}' failed during rollout collection"
                            )
                            raise
                        await self._replace_unreturned_rows(
                            pending,
                            results,
                            admission_closed_rows,
                            dispatch_recorder=dispatch_recorder,
                        )
                    else:
                        if timing_metrics is not None:
                            env_timing_metrics = timing_metrics
                        if attempt < max_row_attempts:
                            await self._replace_unreturned_rows(
                                pending,
                                results,
                                admission_closed_rows,
                                dispatch_recorder=dispatch_recorder,
                            )
                    attempt += 1

            missing = [index for index in expected_indices if results[index] is None]
            if missing:
                failure = GymTransportError(
                    f"NeMo-Gym instance '{instance_label}' rollout stream ended "
                    "before all rows arrived; missing "
                    f"rows {missing} of {total_rows} after "
                    f"{max_row_attempts} attempt(s)"
                )
                # Narrowed before the raise: pyrefly rejects an Optional in a `from`
                # clause, even though `raise ... from None` is legal at runtime.
                if last_error is None:
                    raise failure
                raise failure from last_error

            completed_results = [result for result in results if result is not None]
            completed_shaping = [
                metrics for metrics in shaping_by_rowidx if metrics is not None
            ]
            shaping = _EffortShapingMetrics(
                length_rewards_low=[
                    value
                    for metrics in completed_shaping
                    for value in metrics.length_rewards_low
                ],
                rewards_low=[
                    value
                    for metrics in completed_shaping
                    for value in metrics.rewards_low
                ],
                low_lengths=[
                    value
                    for metrics in completed_shaping
                    for value in metrics.low_lengths
                ],
                high_lengths=[
                    value
                    for metrics in completed_shaping
                    for value in metrics.high_lengths
                ],
            )
            # All N rollouts share the same input prompt; tensorize one copy.
            prompt_message_log = completed_results[0]["input_message_log"]
            _tensorize_by_key(prompt_message_log, "token_ids")
            # Apply per-row penalties before conversion, then group length adjustments below.
            completions, penalty_counts, mask_rule_stats = self._results_to_completions(
                completed_results, record_rule_hits=True
            )
            length_metrics: dict[str, float] = {}
            if (
                self._length_penalty_config is not None
                and "receipt" not in completed_results[0]
            ):
                length_inputs = [
                    prepare_length_penalty_input(
                        result,
                        inputs[index],
                        self._length_penalty_config,
                        self._tokenizer,
                    )
                    for index, result in enumerate(completed_results)
                ]
                adjusted, length_metrics = apply_group_length_penalties_from_inputs(
                    length_inputs,
                    [completion.reward for completion in completions],
                    generated_lengths=[
                        generated_token_count(result) for result in completed_results
                    ],
                    low_effort=[
                        bool(result.get("low_effort_applied"))
                        for result in completed_results
                    ],
                    config=self._length_penalty_config,
                )
                for completion, result, reward in zip(
                    completions, completed_results, adjusted, strict=True
                ):
                    completion.reward = reward
                    result["full_result"]["reward"] = reward

        # One group runs on one harness, so its first result names it.
        group_namespace = harness_metric_namespace(
            _nemo_gym_metric_namespace(inputs[0]),
            completed_results[0].get("full_result") if completed_results else None,
        )
        # Compute rollout metrics.
        with timer.time(f"{timer_prefix}/compute_metrics"):
            rollout_metrics = self._compute_rollout_metrics(
                completions,
                group_namespace,
                full_results=[
                    result.get("full_result") or {} for result in completed_results
                ],
            )
            # Receipt metrics come from their manifests, not token-bearing results.
            receipt_mode = bool(completed_results) and "receipt" in completed_results[0]
            if not receipt_mode:
                rollout_metrics.update(_nemo_gym_group_metrics(completed_results))
            # Same helper the batched path uses, so the two cannot drift apart.
            rollout_metrics.update(_effort_shaping_metrics(shaping))
            rollout_metrics.update(length_metrics)
            rollout_metrics.update(
                self._compute_reward_penalty_metrics(
                    penalty_counts,
                    sum("receipt" not in result for result in completed_results),
                )
            )
            mask_rule_counts, mask_rule_any_count = mask_rule_stats
            rollout_metrics.update(
                calculate_mask_rule_metrics(
                    mask_rule_counts,
                    self._mask_sample_rules,
                    len(completed_results),
                    any_count=mask_rule_any_count,
                )
            )

        rollout_metrics.update(env_timing_metrics)
        for handle in shard_set.all_handles:
            label = shard_set.instance_label(handle)
            rollout_metrics[f"{timer_prefix}/routing/group_share/{label}"] = 0
        rollout_metrics[f"{timer_prefix}/routing/group_share/{instance_label}"] = 1
        # 1 for this group's harness and 0 for the taskset's others; steps sum these.
        routes, taskset = (
            shard_set.multi_harness,
            get_nemo_gym_attribution_key(inputs[0]),
        )
        if routes is not None and taskset is not None and routes.covers(taskset):
            for agent in routes.agents_for(taskset):
                rollout_metrics[
                    f"{_nemo_gym_metric_namespace(inputs[0])}/{agent}/num_groups"
                ] = 0
        rollout_metrics[f"{group_namespace}/num_groups"] = 1

        return completions, prompt_message_log, rollout_metrics

    def multi_harness_routes(self) -> MultiHarnessRoutes | None:
        """Return the env.nemo_gym.multi_harness routes resolved at startup, if any."""
        return as_nemo_gym_shard_set(self._task_to_env["nemo_gym"]).multi_harness

    def metric_namespace_for_group(self, row: Mapping[str, Any], group_id: str) -> str:
        """Name the metric namespace a group gets under the current routes.

        This is the taskset, plus the agent the group runs for a multi-harness
        taskset, as each finished row records it in its reward log context.
        """
        namespace = _nemo_gym_metric_namespace(row)
        routes = self.multi_harness_routes()
        taskset = get_nemo_gym_attribution_key(row)
        if routes is None or taskset is None or not routes.covers(taskset):
            return namespace
        harness = routes.select(taskset, group_id).harness
        return harness_metric_namespace(namespace, {HARNESS_RESULT_KEY: harness})

    def select_checkpoint_instance(self, input_sample: DatumSpec) -> str:
        """Choose and return the durable Gym actor identity for one prompt group."""
        extra_env_info = input_sample.get("extra_env_info")
        if not isinstance(extra_env_info, Mapping):
            raise ValueError("NeMo-Gym input must contain extra_env_info")
        shard_set = as_nemo_gym_shard_set(self._task_to_env["nemo_gym"])
        handle = shard_set.pick_handle_for_group([dict(extra_env_info)])
        return shard_set.checkpoint_instance_for_handle(handle).instance_id

    def _results_to_completions(
        self, results: list[dict], *, record_rule_hits: bool = False
    ) -> tuple[list[Completion], dict[str, int], tuple[dict[str, int], int]]:
        """Apply configured penalties and convert a Gym result batch.

        Receipt-mode (token-capture) results are token-free — the message_log
        is empty and the canonical row is rebuilt by the finalizer from staged
        deltas — so they skip tensorization, truncation, and the token/text
        reward penalties; the receipt and rollout id ride env_extras for the
        finalize step.
        """
        token_results = [r for r in results if "receipt" not in r]
        for result in token_results:
            _tensorize_by_key(result["message_log"], "token_ids")
            _tensorize_by_key(
                [m for m in result["message_log"] if m["role"] == "assistant"],
                "generation_logprobs",
            )

        def completion_extras(full_result: dict) -> dict:
            # Same gate as the batched path: when masking is off, the completion
            # carries no env mask flag so later batch building never sees it.
            # Receipt rollouts take the same gate because the capture
            # finalization request reads the flag from the completion's
            # env_extras. The gate works on copies: the caller's result keeps
            # both forms of the flag, so the per-agent metrics still report the
            # flagged rate while the flag is not honored.
            if self._mask_env_flagged_samples:
                return full_result
            extras = dict(full_result)
            extras.pop(MASK_SAMPLE, None)
            instance_config = extras.get("instance_config")
            if isinstance(instance_config, dict):
                extras["instance_config"] = {
                    k: v for k, v in instance_config.items() if k != MASK_SAMPLE
                }
            return extras

        # Operator rules (env.mask_sample_rules) set the same flag from fields the
        # Gym response already carries. The flag is added to each completion's
        # env_extras after the gate above, so an explicit rule is honored even
        # when the environment's own flags are dropped. Matched against the raw
        # reward, before penalties. Idempotent: the streamed per-row conversion
        # and the group conversion see one result.
        rule_matches = [
            matching_rules(result["full_result"], self._mask_sample_rules)
            for result in results
        ]
        mask_rule_counts: dict[str, int] = {}
        mask_rule_reward_sums: dict[str, float] = {}
        mask_rule_any_count = 0
        for result, matched in zip(results, rule_matches):
            if not matched:
                continue
            mask_rule_any_count += 1
            reward = float(result["full_result"].get("reward") or 0.0)
            for rule_name in matched:
                mask_rule_counts[rule_name] = mask_rule_counts.get(rule_name, 0) + 1
                mask_rule_reward_sums[rule_name] = (
                    mask_rule_reward_sums.get(rule_name, 0.0) + reward
                )
        mask_rule_stats = (mask_rule_counts, mask_rule_any_count)
        if record_rule_hits and self._mask_sample_rules:
            # Only the group-level conversion records, so the streamed per-row
            # conversion of the same result does not double count.
            self._mask_rule_step_stats.rollouts_seen += len(results)
            self._mask_rule_step_stats.any_count += mask_rule_any_count
            for name, count in mask_rule_counts.items():
                self._mask_rule_step_stats.counts[name] = (
                    self._mask_rule_step_stats.counts.get(name, 0) + count
                )
                self._mask_rule_step_stats.reward_sums[name] = (
                    self._mask_rule_step_stats.reward_sums.get(name, 0.0)
                    + mask_rule_reward_sums.get(name, 0.0)
                )

        penalty_counts = apply_reward_penalties(
            token_results, self._reward_penalty_config
        )
        # A sample without components gets zeros, as on the legacy path, so a
        # verify result that omits them does not fail the group's payload.
        component_columns = build_reward_component_columns(
            [
                None
                if self._forest_training and "receipt" in result
                else extract_reward_components(result["full_result"])
                for result in results
            ]
        )
        completions = []
        for index, (result, matched) in enumerate(zip(results, rule_matches)):
            env_extras = dict(completion_extras(result["full_result"]))
            if matched:
                env_extras["instance_config"] = {
                    **(env_extras.get("instance_config") or {}),
                    MASK_SAMPLE: True,
                }
            attribution_key = get_nemo_gym_attribution_key(result)
            if attribution_key is not None:
                env_extras["attribution_key"] = attribution_key
            if result.get("agent_ref") is not None:
                env_extras["agent_ref"] = copy.deepcopy(result["agent_ref"])
            else:
                env_extras.pop("agent_ref", None)
            if "receipt" in result:
                env_extras["ng_receipt"] = result["receipt"]
                env_extras["ng_rollout_id"] = result["rollout_id"]
                if self._forest_training:
                    if "logical_selection" not in result:
                        raise ValueError(
                            "Forest dispatch requires an ordered response selection for every owner"
                        )
                    env_extras["ng_logical_selection"] = result["logical_selection"]
                env_extras["ng_reward_checks"] = result.get("reward_checks")
                env_extras["ng_reward_log_context"] = result.get("reward_log_context")
                completions.append(
                    Completion(
                        message_log=result["message_log"],
                        env_extras=env_extras,
                        truncated=bool(result.get("truncated")),
                        # Same defensive read the receipt producer uses
                        # (nemo_gym._postprocess_receipt_mode): a gym result with
                        # no reward finalizes as 0.0 rather than a KeyError.
                        reward=float(result["full_result"].get("reward") or 0.0),
                        reward_components={
                            name: float(column[index])
                            for name, column in component_columns.items()
                        }
                        or None,
                    )
                )
                continue
            truncated = nemo_gym_rollout_hit_max_tokens(
                result["full_result"],
                total_tokens=sum(len(m["token_ids"]) for m in result["message_log"]),
                max_total_tokens_per_sample=self._max_seq_len,
            )
            completions.append(
                Completion(
                    message_log=result["message_log"],
                    env_extras=env_extras,
                    truncated=truncated,
                    reward=float(result["full_result"]["reward"]),
                    reward_original=result.get("reward_original"),
                    reward_components={
                        name: float(column[index])
                        for name, column in component_columns.items()
                    }
                    or None,
                )
            )
        return completions, penalty_counts, mask_rule_stats

    def pop_mask_rule_metrics(self) -> dict[str, float]:
        """Drain the step-level env.mask_sample_rules hits as ``mask_rules/*`` metrics."""
        out = aggregate_mask_rule_metrics(
            self._mask_rule_step_stats, self._mask_sample_rules
        )
        self._mask_rule_step_stats = MaskRuleStepStats()
        return out

    def _compute_reward_penalty_metrics(
        self, penalty_counts: dict[str, int], num_results: int
    ) -> dict[str, float]:
        """Return enabled penalty rates using the legacy Gym metric names."""
        return compute_reward_penalty_metrics(
            penalty_counts,
            num_results,
            self._reward_penalty_config,
        )

    def _compute_rollout_metrics(
        self,
        completions: list[Completion],
        agent_name: str,
        full_results: Optional[list[dict[str, Any]]] = None,
    ) -> dict[str, Any]:
        """Aggregate per-sample and per-agent metrics.

        ``full_results`` are the Gym results the completions were built from,
        aligned with them. When given, the per-agent metrics aggregate those
        rather than the completions' env_extras, so a field the completion
        conversion drops on purpose (the env mask flag under
        ``env.should_mask_flagged_samples: false``) is still reported.
        """
        # Prepare lists of values for each metric.
        total_reward = [c.reward for c in completions]
        receipt_mode = bool(completions) and "ng_receipt" in (
            completions[0].env_extras or {}
        )
        if receipt_mode:
            # The finalizer reports all token metrics from the verified rows;
            # receipts only supply the turn count here.
            if self._forest_training:
                manifests = [
                    [
                        record
                        for record in ((c.env_extras or {})["ng_receipt"] or {}).get(
                            "manifest", []
                        )
                        if record.get("response_id")
                        in (c.env_extras or {})["ng_logical_selection"].response_ids
                    ]
                    for c in completions
                ]
            else:
                manifests = [
                    (
                        ((c.env_extras or {}).get("ng_receipt") or {}).get("manifest")
                        or []
                    )
                    for c in completions
                ]
            turn_count = [len(m) for m in manifests]
        else:
            turn_count = [
                sum(1 for m in c.message_log if m["role"] == "user")
                for c in completions
            ]
            # token metrics
            total_tokens = [
                sum(len(m["token_ids"]) for m in c.message_log) for c in completions
            ]
            assistant_tokens = [
                sum(
                    len(m["token_ids"])
                    for m in c.message_log
                    if m["role"] == "assistant"
                )
                for c in completions
            ]
            # max_gen_tokens_per_turn: Diagnostic for long single generations
            max_gen_tokens_per_turn = [
                max(
                    (
                        len(m["token_ids"])
                        for m in c.message_log
                        if m["role"] == "assistant"
                    ),
                    default=0,
                )
                for c in completions
            ]
        # Aggregate metrics across all samples.
        n = len(completions)
        # Receipt completions carry a placeholder truncated=False; the finalizer
        # reports capture termination rates from the rebuilt rows instead.
        termination_metrics: dict[str, float] = {}
        if not receipt_mode:
            truncation_rate = sum(c.truncated for c in completions) / n
            termination_metrics = {
                "natural_termination_rate": sum(not c.truncated for c in completions)
                / n,
                "truncation_rate": truncation_rate,
                f"{agent_name}/truncation_rate": truncation_rate,
            }
        rollout_metrics: dict[str, Any] = {
            **(
                calculate_single_metric(total_reward, n, "total_reward")
                if not receipt_mode
                else {}
            ),
            # turn metrics
            **calculate_single_metric(turn_count, n, "turns_per_sample"),
            "turns_per_sample/p95": pct(turn_count, 95),
            "turns_per_sample/p99": pct(turn_count, 99),
            # token metrics
            **(
                calculate_single_metric(total_tokens, n, "total_tokens_per_sample")
                if not receipt_mode
                else {}
            ),
            **termination_metrics,
        }

        # Agent-level metrics. Receipts are lineage records, not agent
        # results — keep them (and their manifests) out of the logged table.
        agent_results = (
            full_results
            if full_results is not None
            else [c.env_extras or {} for c in completions]
        )
        agent_extras = [
            {
                k: v
                for k, v in result.items()
                if k
                not in (
                    "ng_receipt",
                    "ng_logical_selection",
                    "ng_reward_checks",
                    "ng_reward_log_context",
                )
                and not (
                    receipt_mode
                    and k
                    in (
                        "reward",
                        "gen_tokens_per_sample",
                        "max_gen_tokens_per_turn",
                        "mean_gen_tokens_per_sample",
                        "total_tokens_per_sample",
                    )
                )
            }
            for result in agent_results
        ]
        for key in agent_extras[0].keys():
            if key in _SHARED_GENRM_METRICS:
                continue
            values = [
                float(r[key])  # type: ignore
                for r in agent_extras
                if isinstance(r.get(key), (bool, int, float))
            ]
            if values:
                rollout_metrics.update(
                    calculate_single_metric(values, n, f"{agent_name}/{key}")
                )

        # Emit authoritative live token metrics after full-result metrics so
        # similarly named environment metadata cannot overwrite them.
        if not receipt_mode:
            rollout_metrics.update(
                calculate_single_metric(
                    total_tokens, n, f"{agent_name}/total_tokens_per_sample"
                )
            )
            rollout_metrics.update(
                calculate_single_metric(assistant_tokens, n, "gen_tokens_per_sample")
            )
            rollout_metrics.update(
                calculate_single_metric(
                    max_gen_tokens_per_turn, n, "max_gen_tokens_per_turn"
                )
            )
            rollout_metrics["max_gen_tokens_per_turn/p95"] = pct(
                max_gen_tokens_per_turn, 95
            )
            rollout_metrics.update(
                calculate_single_metric(
                    assistant_tokens, n, f"{agent_name}/gen_tokens_per_sample"
                )
            )
        if self._log_full_result_tables and not receipt_mode:
            rollout_metrics[f"{agent_name}/full_result"] = Table(
                data=[[json.dumps(r, separators=(",", ":"))] for r in agent_extras],
                columns=["Full result"],
            )

        # Necessary for downstream nemo rl logging/printing.
        if not receipt_mode:
            rollout_metrics["mean_gen_tokens_per_sample"] = rollout_metrics[
                "gen_tokens_per_sample/mean"
            ]
        return rollout_metrics


def _nemo_gym_task_indices(
    record: PromptGroupRecoveryRecord,
    generation_indices: Sequence[int],
    impl: AsyncNemoGymRolloutImpl,
) -> dict[int, int]:
    """Choose the Gym task index each dispatched row carries.

    An attempt that continues a restored Gym episode keeps the index it was
    first sent with: Gym resumes the episode only for the task it recorded, and
    a row without its own task ID takes that ID from the index. Every other row
    shares one fresh index, so a restarted attempt never reuses keys the
    attempt it replaces may have left in Gym.
    """
    fresh: Optional[int] = None
    task_indices: dict[int, int] = {}
    for index in generation_indices:
        attempt = record.siblings[index].current_attempt
        if (
            attempt.environment_attempt > 0
            and attempt.environment_task_index is not None
        ):
            task_indices[index] = attempt.environment_task_index
            continue
        if fresh is None:
            fresh = impl.take_nemo_gym_task_index()
        task_indices[index] = fresh
    return task_indices


@dataclass(frozen=True)
class _LedgerDispatchRecorder:
    """Bind one prompt group's ledger attempts to its physical Gym submissions."""

    manager: RolloutManager
    group_id: str
    environment_instance_id: Optional[str]
    # The Gym task index each generation index's row carries.
    environment_task_indices: Optional[Mapping[int, int]] = None

    @asynccontextmanager
    async def submitting(
        self, generation_indices: Sequence[int]
    ) -> AsyncIterator[Callable[[], None]]:
        ledger = self.manager._recovery_ledger
        async with self.manager._recovery_mutation() as cut:
            record = ledger.get_group(self.group_id)
            # Rows a broken stream dropped were abandoned and re-minted, so a
            # re-send, like a first send, only moves reserved attempts.
            reserved = [
                index
                for index in generation_indices
                if record.siblings[index].current_attempt.status
                is RolloutAttemptStatus.RESERVED
            ]

            def mark_dispatched() -> None:
                if reserved:
                    ledger.mark_group_dispatched(
                        cut,
                        self.group_id,
                        generation_indices=reserved,
                        environment_instance_id=self.environment_instance_id,
                        environment_task_indices=self.environment_task_indices,
                    )

            yield mark_dispatched

    async def refused(self, generation_index: int) -> None:
        async with self.manager._recovery_mutation() as cut:
            self.manager._recovery_ledger.release_refused_dispatch(
                cut,
                self.group_id,
                generation_index=generation_index,
            )

    async def replace_dropped(
        self, generation_indices: Sequence[int]
    ) -> Optional[ReplacedRows]:
        ledger = self.manager._recovery_ledger
        async with self.manager._recovery_mutation() as cut:
            if self.group_id not in ledger:
                # Discarding the group already queued its Gym episodes.
                return None
            ledger.replace_dropped_dispatch(
                cut, self.group_id, generation_indices=generation_indices
            )
            record = ledger.get_group(self.group_id)
        return ReplacedRows(
            rollout_ids={
                index: record.gate_rollout_id(index) for index in generation_indices
            },
            group_attempt=max(len(sibling.attempts) for sibling in record.siblings) - 1,
        )


class RolloutManager:
    """Routes to AsyncRolloutImpl (native async) or AsyncNemoGymRolloutImpl (NeMo-Gym), and pushes results to a TQReplayBuffer."""

    # Set by the controller: finds the step a group without a target step is tallied
    # under. A class attribute so a manager built without a controller tallies only the
    # stamped groups.
    _tally_step_provider: Optional[Callable[[], int]] = None

    def __init__(
        self,
        tokenizer: TokenizerType,
        task_to_env: dict[str, EnvironmentInterface],
        num_generations_per_prompt: int,
        max_seq_len: int,
        rollout_recovery_config: RolloutRecoveryConfig,
        max_rollout_turns: int = 1,
        policy_generation: Optional[GenerationInterface] = None,
        generation_config: Optional[GenerationConfig] = None,
        use_nemo_gym: bool = False,
        mask_env_flagged_samples: bool = True,
        mask_sample_rules: Sequence[MaskSampleRule] = (),
        policy_failure_kinds: Collection[str] | None = None,
        reward_penalty_config: Optional[dict[str, Any]] = None,
        tq_buffer: Optional[TQReplayBuffer] = None,
        timeouts: Optional[RolloutTimeouts] = None,
        retry_policy: Optional[RolloutRetryPolicy] = None,
        effort_config: Optional[EffortLevelsConfig] = None,
        log_full_result_tables: bool = False,
        forest_training: bool = False,
        filter_zero_variance_groups: bool = False,
        # Which rows vote in a group's reward statistics. Read only when the filter
        # above is on or a step's rewards are tallied; setup always passes the run's
        # own grpo values, so these are not a second home for those defaults.
        masked_reward_policy: Optional[str] = None,
        overlong_filtering: bool = False,
        length_penalty_config: LengthPenaltyConfig | None = None,
    ) -> None:
        assert num_generations_per_prompt >= 1, (
            "num_generations_per_prompt must be >= 1"
        )
        # DAPO: drop a group whose voting generations all scored the same.
        self._filter_zero_variance_groups = filter_zero_variance_groups
        self._masked_reward_policy = masked_reward_policy
        self._overlong_filtering = overlong_filtering
        # Resolved before the impl is built: the NeMo-Gym impl reads its row-retry
        # budget out of it at construction time, and shares the counters so its
        # row-level re-dispatches land in the same place as everything else.
        self._retry_policy = (
            retry_policy
            if retry_policy is not None
            else RolloutRetryPolicy.single_attempt()
        )
        self._stats = RolloutStats()
        # Keyed by the step a group was generated for; the controller pops a step's
        # entry when that step closes.
        self._step_rewards: dict[int, StepRewardStats] = {}
        # Shared with the impl's request deadlines so the controller can pause their clocks
        # while a colocated engine is in training mode.
        self._request_deadlines = RequestDeadlineRegistry()
        self._forest_training = forest_training
        if forest_training and not use_nemo_gym:
            raise ValueError("forest training requires the NeMo-Gym rollout path")

        if not use_nemo_gym:
            rollout_cls = AsyncRolloutImpl
            assert policy_generation is not None, (
                "policy_generation is required for the native async path"
            )
        else:
            rollout_cls = AsyncNemoGymRolloutImpl
            assert generation_config is not None, (
                "generation_config is required for the NeMo-Gym path"
            )

        self._impl: AsyncRolloutImpl | AsyncNemoGymRolloutImpl = rollout_cls(
            tokenizer=tokenizer,
            task_to_env=task_to_env,
            num_generations_per_prompt=num_generations_per_prompt,
            max_seq_len=max_seq_len,
            max_rollout_turns=max_rollout_turns,
            policy_generation=policy_generation,  # type: ignore
            generation_config=generation_config,
            # Only used by AsyncNemoGymRolloutImpl; AsyncRolloutImpl ignores these.
            mask_env_flagged_samples=mask_env_flagged_samples,
            mask_sample_rules=mask_sample_rules,
            log_full_result_tables=log_full_result_tables,
            reward_penalty_config=reward_penalty_config,
            # None means "no deadlines", which is what async_rl's own defaults resolve
            # to; callers that have a config pass the resolved values in.
            timeouts=timeouts if timeouts is not None else RolloutTimeouts(),
            deadline_registry=self._request_deadlines,
            # Only the NeMo-Gym impl reads these; the native impl absorbs them via kwargs.
            retry_policy=self._retry_policy,
            stats=self._stats,
            effort_config=effort_config,
            forest_training=forest_training,
            length_penalty_config=length_penalty_config,
        )
        self._tokenizer = tokenizer
        self._num_generations_per_prompt = num_generations_per_prompt
        self._rollout_recovery_config = rollout_recovery_config
        # exclude_infra kinds for token-capture finalization and the zero-variance
        # check (see rollouts.infra_failure_flags).
        self._policy_failure_kinds = policy_failure_kinds
        self._tq_buffer = tq_buffer
        self._recovery_ledger = RolloutRecoveryLedger()
        self._data_plane_checkpoint_barrier: Optional[DataPlaneCheckpointBarrier] = None
        self._env_handles = task_to_env
        self._weight_version: int = 0
        self._canonical_groups_finalized = 0
        self._canonical_output_tokens = 0
        self._recovery_siblings_reused = 0
        self._recovery_siblings_redispatched = 0
        # Run-wide, shared across concurrent generate_and_push and
        # generate_for_finalization calls. Safe as a plain int: every caller runs on
        # the SingleController's single event loop.
        self._skipped_prompts: int = 0
        # Infra drops since the last commit. Shared for the same reason, and shared
        # deliberately: the question it answers -- "is the fleet still answering
        # anyone?" -- is about the fleet, not about one prompt's history.
        self._consecutive_infra_drops: int = 0

    @property
    def stats(self) -> RolloutStats:
        """Counters describing retry/skip activity so far."""
        return self._stats

    def suspend_request_deadlines(
        self,
        holder: str = RequestDeadlineRegistry._DEFAULT_HOLDER,
    ) -> None:
        """Pause live request-deadline clocks for one idempotent owner."""
        self._request_deadlines.suspend(holder)

    def resume_request_deadlines(
        self,
        holder: str = RequestDeadlineRegistry._DEFAULT_HOLDER,
    ) -> None:
        """Resume live clocks after one owner releases its pause."""
        self._request_deadlines.resume(holder)

    def pop_mask_rule_metrics(self) -> dict[str, float]:
        """Step-level ``mask_rules/*`` hits since the last call ({} on the native impl)."""
        return self._impl.pop_mask_rule_metrics()

    @property
    def recovery_ledger(self) -> RolloutRecoveryLedger:
        """Return the prompt-group ownership ledger shared with the controller."""
        return self._recovery_ledger

    def record_finalizer_dropped_prompt(self) -> None:
        """Count a controller-side drop after generation and finalization succeeded.

        A group whose valid-row fraction fell below
        ``token_capture.min_valid_fraction_per_group`` is not an infra failure
        of the kind the retry loop above tracks, but it is the same signal
        for an operator watching ``max_consecutive_dropped_prompts`` -- no
        rollout got committed for this prompt -- so it shares that budget's
        counters rather than going uncounted.
        """
        self._consecutive_infra_drops += 1
        self._stats.record_infra_drop(
            "finalizer_min_valid_fraction", self._consecutive_infra_drops
        )
        self._stats.skipped += 1

    def set_data_plane_checkpoint_barrier(
        self, barrier: DataPlaneCheckpointBarrier
    ) -> None:
        """Join streamed sibling transitions to the SC snapshot barrier."""
        if self._data_plane_checkpoint_barrier is not None:
            raise RuntimeError(
                "RolloutManager data-plane checkpoint barrier is already bound"
            )
        self._data_plane_checkpoint_barrier = barrier

    def set_rollout_dispatch_admission_gate(
        self, gate: DataPlaneCheckpointBarrier
    ) -> None:
        """Bind the narrow Gym RPC barrier used while a checkpoint is prepared."""
        if not isinstance(self._impl, AsyncNemoGymRolloutImpl):
            raise RuntimeError(
                "rollout dispatch admission is only supported on the NeMo-Gym path"
            )
        self._impl.set_rollout_dispatch_admission_gate(gate)

    @asynccontextmanager
    async def _recovery_mutation(
        self, kind: CheckpointMutationKind = "recovery_retries"
    ) -> AsyncIterator[DataPlaneMutationCut]:
        """Serialize short lineage transitions with native TQ snapshots."""
        barrier = self._data_plane_checkpoint_barrier
        if barrier is None:
            raise RuntimeError(
                "RolloutManager must be bound to the SingleController data-plane "
                "checkpoint barrier before mutating rollout recovery state"
            )
        async with barrier.mutation(kind) as cut:
            yield cut

    def telemetry_snapshot(self) -> dict[str, int]:
        """Return cumulative committed-publication and recovery counters."""
        return {
            "committed_groups": self._canonical_groups_finalized,
            "committed_output_tokens": self._canonical_output_tokens,
            "recovery_siblings_reused": self._recovery_siblings_reused,
            "recovery_siblings_rerun": self._recovery_siblings_redispatched,
        }

    def record_canonical_publication(self, output_tokens: int) -> None:
        """Count one prompt group after its canonical TQ commit succeeds."""
        self._canonical_groups_finalized += 1
        self._canonical_output_tokens += max(0, int(output_tokens))

    def record_recovery_siblings(self, *, reused: int, redispatched: int) -> None:
        """Count sibling work avoided and repeated after a process restart."""
        self._recovery_siblings_reused += max(0, int(reused))
        self._recovery_siblings_redispatched += max(0, int(redispatched))

    def reserve_prompt_group(
        self,
        cut: DataPlaneMutationCut,
        input_sample: DatumSpec,
        *,
        target_step: Optional[int],
        admitted: bool = True,
        admission_id: Optional[str] = None,
    ) -> str:
        """Own a prompt before controller dispatch can yield or checkpoint."""
        prompt_idx = input_sample.get("idx")
        if isinstance(prompt_idx, bool) or not isinstance(prompt_idx, int):
            raise ValueError(
                "rollout recovery requires every dataloader sample to contain "
                f"a stable integer idx, got {prompt_idx!r}"
            )
        recovery_policy = self._rollout_recovery_config.resolve_for_prompt(input_sample)
        record = self._recovery_ledger.reserve_group(
            cut,
            prompt_id=str(prompt_idx),
            prompt_payload=input_sample,
            expected_generations=self._num_generations_per_prompt,
            target_step=target_step,
            start_weight_version=self._weight_version,
            task_source=recovery_policy.task_source,
            restore_level=recovery_policy.restore_level,
            admitted=admitted,
            admission_id=admission_id,
        )
        return record.group_id

    def mark_prompt_group_admitted(
        self,
        cut: DataPlaneMutationCut,
        group_id: str,
        *,
        target_step: Optional[int],
    ) -> None:
        """Attach sampler admission state to a pre-admission reservation."""
        self._recovery_ledger.mark_group_admitted(
            cut,
            group_id,
            target_step=target_step,
            start_weight_version=self._weight_version,
        )

    def discard_prompt_group(
        self,
        cut: DataPlaneMutationCut,
        group_id: str,
    ) -> None:
        """Release a reservation that will intentionally never be dispatched."""
        self._recovery_ledger.discard_group(cut, group_id)

    def set_weight_version(self, version: int) -> None:
        """Set the weight_version used for rollout tags.

        Args:
            version: Trainer weight version to stamp on future rollout tags.
        """
        self._weight_version = int(version)

    def get_next_nemo_gym_task_index(self) -> int:
        """Return the Gym attempt counter, or zero for native rollouts."""
        if isinstance(self._impl, AsyncNemoGymRolloutImpl):
            return self._impl.get_next_nemo_gym_task_index()
        return 0

    def set_next_nemo_gym_task_index(self, value: int) -> None:
        """Restore the attempt counter for Gym rollouts only."""
        if isinstance(self._impl, AsyncNemoGymRolloutImpl):
            self._impl.set_next_nemo_gym_task_index(value)

    def set_tally_step_provider(self, provider: Callable[[], int]) -> None:
        """Set how a group with no target step finds the step it is tallied under.

        Args:
            provider: Zero-arg accessor for the step currently being assembled.
        """
        self._tally_step_provider = provider

    async def run_rollout(
        self,
        input_sample: DatumSpec,
        *,
        rollout_ids: Optional[list[str]] = None,
        generation_indices: Optional[list[int]] = None,
        on_completion: Optional[RolloutCompletionCallback] = None,
        recovery_granularity: RecoveryGranularity = RecoveryGranularity.SIBLING,
        environment_instance_id: Optional[str] = None,
        dispatch_recorder: Optional[RolloutDispatchRecorder] = None,
        task_indices: Optional[Mapping[int, int]] = None,
        validation: ValidationRollout | None = None,
    ) -> PromptGroupRecord:
        if rollout_ids is None:
            assert generation_indices is None
            assert on_completion is None
            assert recovery_granularity is RecoveryGranularity.SIBLING
            assert environment_instance_id is None
            assert dispatch_recorder is None
            assert task_indices is None
            if validation is not None:
                if isinstance(self._impl, AsyncNemoGymRolloutImpl):
                    return await self._impl.run_validation_rollout(
                        input_sample, validation
                    )
                return await self._impl.run_rollout(input_sample, validation=validation)
            # Legacy path: keep the impl call signature byte-identical.
            return await self._impl.run_rollout(input_sample)
        assert validation is None
        if task_indices is not None:
            assert isinstance(self._impl, AsyncNemoGymRolloutImpl)
            return await self._impl.run_rollout(
                input_sample,
                rollout_ids=rollout_ids,
                generation_indices=generation_indices,
                on_completion=on_completion,
                recovery_granularity=recovery_granularity,
                environment_instance_id=environment_instance_id,
                dispatch_recorder=dispatch_recorder,
                task_indices=task_indices,
            )
        return await self._impl.run_rollout(
            input_sample,
            rollout_ids=rollout_ids,
            generation_indices=generation_indices,
            on_completion=on_completion,
            recovery_granularity=recovery_granularity,
            environment_instance_id=environment_instance_id,
            dispatch_recorder=dispatch_recorder,
        )

    def _voting_rewards(self, record: PromptGroupRecord) -> list[float]:
        """This group's voting rewards under the run's masking policy."""
        return voting_rewards_from_record(
            record,
            masked_reward_policy=self._masked_reward_policy,
            overlong_filtering=self._overlong_filtering,
            infra_failure=(
                infra_failure_flags(
                    (completion.env_extras for completion in record.completions),
                    self._policy_failure_kinds,
                ).tolist()
                if self._policy_failure_kinds is not None
                else None
            ),
        )

    def _is_zero_variance_finalized(self, finalized: "FinalizedGroup") -> bool:
        """Whether a finalized capture group's voters leave every row zero advantage."""
        return rewards_carry_no_signal(
            voting_rewards_from_finalized(
                finalized,
                masked_reward_policy=self._masked_reward_policy,
                overlong_filtering=self._overlong_filtering,
            )
        )

    def record_group_rewards(
        self,
        target_step: Optional[int],
        rewards: Sequence[float],
        *,
        replacement_index: int,
        zero_variance: bool,
    ) -> None:
        """Record group rewards under its stamp or the supplied tally step."""
        if target_step is None and self._tally_step_provider is not None:
            target_step = self._tally_step_provider()
        record_group_rewards(
            self._step_rewards,
            target_step,
            rewards,
            replacement_index=replacement_index,
            zero_variance=zero_variance,
        )

    def drain_step_reward_metrics(self, step: int) -> dict[str, float]:
        """Report this step's rewards and retire this and older step tallies."""
        return drain_step_reward_metrics(self._step_rewards, step)

    async def generate_and_push(
        self,
        input_sample: DatumSpec,
        *,
        target_step: Optional[int] = None,
        inflight_registry: Optional[dict[str, tuple[asyncio.Task[None], int]]] = None,
        lineage_group_id: Optional[str] = None,
        replacement_index: int = 0,
    ) -> RolloutOutcome:
        """Roll out one prompt and commit it, re-dispatching on infrastructure failure.

        No prompt is discarded for infrastructure reasons. An infra failure means the
        fleet is unwell, not the prompt, so the attempt is retried -- and because each
        retry re-enters generation-shard selection, it naturally lands somewhere else
        without this method needing to know anything about shard health. Exhausting the
        infra budget therefore means the failure follows the prompt across the whole
        fleet, which is reported as fleet-wide failure rather than absorbed.

        Deterministic failures get their own, much smaller budget: another shard would
        reject the prompt identically, so retrying mostly burns time. One retry is still
        worth taking because a shard under memory pressure can return an empty
        generation that looks deterministic and is not.

        Args:
            input_sample: A single prompt (one DatumSpec entry).
            target_step: Training step this rollout targets, stamped on the buffer slot;
                ``None`` when the sampler stamps no step.
            inflight_registry: Optional controller-owned mapping from group ID to
                its dispatch task and start weight version.
            lineage_group_id: Stable group minted by the rollout ledger before
                dataloader dispatch. TQ records this same ID rather than minting one.
                ``None`` preserves the ordinary non-checkpointed fresh-ID retry path.
            replacement_index: 0 for the originally scheduled prompt, N for its N-th
                replacement after a group was dropped. Only used to separate first
                attempts in the per-step reward metrics.

        Returns:
            ``COMMITTED`` when the group reached the buffer, or ``SKIPPED`` when the
            prompt was given up on within a budget: its data budget within
            ``max_skipped_prompts``, or its infra budget within
            ``max_consecutive_dropped_prompts``. A ``SKIPPED`` prompt committed nothing,
            so the caller owns both its backpressure permit and the checkpoint-atomic
            transition from its retained ledger record to either a replacement prompt
            or the shortfall for the training step it is charged to.

            ``FILTERED`` when dynamic sampling dropped the group before commit because
            every generation scored the same reward. It carries the same two caller
            obligations as ``SKIPPED`` -- the backpressure permit and the ledger
            transition -- but the rollout itself succeeded, so its replacement is paid
            for out of ``grpo.dynamic_sampling_max_gen_batches`` rather than
            the rollout fault-tolerance budget.

        Raises:
            RolloutRedispatchExhausted: The infra budget ran out and the fleet has not
                committed anything since ``max_consecutive_dropped_prompts`` drops ago.
            RolloutDataFailure: The data budget ran out beyond ``max_skipped_prompts``.
        """
        assert self._tq_buffer is not None, (
            "generate_and_push requires tq_buffer to be set at __init__"
        )
        if lineage_group_id is not None:
            lineage_group = self._recovery_ledger.get_group(lineage_group_id)
            if lineage_group.phase is not PromptGroupPhase.ADMITTED:
                raise RuntimeError(
                    f"lineage group {lineage_group_id!r} must be admitted "
                    "before dispatch"
                )
            if lineage_group.expected_generations != self._num_generations_per_prompt:
                raise ValueError(
                    f"lineage group {lineage_group_id!r} expects "
                    f"{lineage_group.expected_generations} generation(s), but "
                    "the resumed configuration requests "
                    f"{self._num_generations_per_prompt}"
                )
        policy = self._retry_policy
        infra_attempts = 0
        data_attempts = 0
        last_infra_error: Optional[Exception] = None
        logical_group_id: Optional[str] = None
        group_attempt = 0
        extra_env_info = input_sample.get("extra_env_info")
        if isinstance(extra_env_info, dict):
            configured_group_id = extra_env_info.get(NEMO_GYM_GROUP_ID_KEY)
            if configured_group_id is not None and (
                not isinstance(configured_group_id, str) or not configured_group_id
            ):
                raise ValueError(f"{NEMO_GYM_GROUP_ID_KEY} must be a non-empty string")
            logical_group_id = configured_group_id or uuid.uuid4().hex
            configured_group_attempt = extra_env_info.get(NEMO_GYM_GROUP_ATTEMPT_KEY, 0)
            if (
                not isinstance(configured_group_attempt, int)
                or isinstance(configured_group_attempt, bool)
                or configured_group_attempt < 0
            ):
                raise ValueError(
                    f"{NEMO_GYM_GROUP_ATTEMPT_KEY} must be a non-negative integer"
                )
            group_attempt = configured_group_attempt

        # The loop condition is the infrastructure budget, so running out of it exits
        # here rather than raising from inside the handler. The data budget is tracked
        # separately and terminates from within, since exhausting it is a statement
        # about the prompt rather than about the fleet.
        while infra_attempts < policy.max_infra_attempts:
            start_version = self._weight_version
            # A lineage-tracked prompt reuses its durable logical ID only after the
            # prior attempt's buffer slot was removed successfully. Ordinary callers
            # get a fresh TQ group ID per attempt: rows a failed attempt may have
            # written cannot then collide with the retry's.
            tq_group_id = self._tq_buffer.reserve(
                weight_version=start_version,
                target_step=target_step,
                group_id=lineage_group_id,
            )
            try:
                # Registered per active attempt so cancellation follows the slot that
                # currently owns the stable recovery group ID.
                if inflight_registry is not None:
                    current_task = asyncio.current_task()
                    assert current_task is not None
                    inflight_registry[tq_group_id] = (current_task, start_version)
                # Unregister before commit so cancellation cannot interrupt it.
                try:
                    attempt_input_sample = input_sample
                    if logical_group_id is not None:
                        attempt_input_sample = copy.deepcopy(input_sample)
                        attempt_extra_env_info = attempt_input_sample["extra_env_info"]
                        attempt_extra_env_info[NEMO_GYM_GROUP_ID_KEY] = logical_group_id
                        attempt_extra_env_info[NEMO_GYM_GROUP_ATTEMPT_KEY] = (
                            group_attempt
                        )
                    record = await self.run_rollout(attempt_input_sample)
                finally:
                    if inflight_registry is not None:
                        inflight_registry.pop(tq_group_id, None)
                voting = self._voting_rewards(record)
                is_zero_variance = rewards_carry_no_signal(voting)
                if self._filter_zero_variance_groups and is_zero_variance:
                    # Filtering happens before commit, so removing the reservation writes no rows.
                    await self._tq_buffer.remove_group(tq_group_id)
                    # A filtered group is a healthy rollout and breaks a consecutive infrastructure-failure run.
                    self._consecutive_infra_drops = 0
                    self._stats.zero_variance_groups += 1
                    rewards = [c.reward for c in record.completions]
                    self.record_group_rewards(
                        target_step,
                        rewards,
                        replacement_index=replacement_index,
                        zero_variance=True,
                    )
                    # Report the voting rows; under exclude they differ from the group size.
                    scored = voting[0] if voting else float("nan")
                    print(
                        f"  dynamic sampling: dropped group {tq_group_id} "
                        f"(target_step={target_step}), {len(voting)} of "
                        f"{len(rewards)} generation(s) vote in the baseline and all "
                        f"scored {scored}; "
                        f"{self._stats.zero_variance_groups} dropped so far",
                        flush=True,
                    )
                    return RolloutOutcome.FILTERED
                end_version = self._weight_version
                await self._tq_buffer.commit(
                    tq_group_id,
                    record,
                    start_weight_version=start_version,
                    end_weight_version=end_version,
                )
                # After the commit, so a re-run on commit failure cannot count twice.
                self.record_group_rewards(
                    target_step,
                    [c.reward for c in record.completions],
                    replacement_index=replacement_index,
                    zero_variance=is_zero_variance,
                )
            except Exception as error:
                # A failed rollout must not leave an unready slot that can block an
                # in-order sampler. commit() rolls back any DataPlane rows it wrote.
                # Cleanup failure must not mask the error that caused it.
                cleanup_failed = False
                try:
                    await self._tq_buffer.remove_group(tq_group_id)
                except Exception as cleanup_exc:
                    cleanup_failed = True
                    print(
                        f"  warn: remove_group({tq_group_id}) cleanup failed: {cleanup_exc!r}",
                        flush=True,
                    )
                if cleanup_failed:
                    # Fail fast for every caller, not only lineage-tracked ones:
                    # the failed remove leaves an unready slot the retry cannot
                    # reclaim (capacity accounting drifts), and a post-write
                    # failure may have left TQ rows that no owner records -- the
                    # next data-plane checkpoint's inventory check would reject
                    # those later with a less useful error. A lineage-tracked
                    # retry additionally must not reuse its stable ID while the
                    # previous slot may still exist. Re-raise the rollout error.
                    raise
                # The rollout itself succeeded. Re-running generation cannot repair
                # a required downstream stage (for example MOPD teacher inference),
                # and would spend the rollout retry budget on the wrong subsystem.
                if _contains_post_write_enrichment_error(error):
                    raise
                if isinstance(error, UnsupportedOutputCap):
                    raise
                reason = type(error).__name__

                if classify_rollout_failure(error) is FailureClass.INFRA:
                    infra_attempts += 1
                    last_infra_error = error
                    if infra_attempts >= policy.max_infra_attempts:
                        break
                    self._stats.record_redispatch(reason)
                    # The backpressure permit is held across this sleep, so the wait is
                    # capped by max_backoff_s rather than growing without bound.
                    await asyncio.sleep(policy.backoff_for(infra_attempts))
                    group_attempt += 1
                    continue

                data_attempts += 1
                if (
                    is_terminal_gym_episode_failure(error)
                    or data_attempts >= policy.max_data_attempts
                ):
                    self._skip_exhausted_prompt(error, input_sample, data_attempts)
                    return RolloutOutcome.SKIPPED
                print(
                    f"retrying prompt idx={input_sample['idx']} after deterministic "
                    f"failure {data_attempts}/{policy.max_data_attempts} "
                    f"({reason}: {error})",
                    flush=True,
                )
                # A data retry, NOT a re-dispatch: the fleet is fine, this prompt is
                # suspect. Recording it as a re-dispatch made rollout/redispatch_total --
                # documented above as the sign the fleet is degrading -- climb for bad
                # data, which is the one distinction the two budgets exist to draw.
                self._stats.record_data_retry(reason)
                group_attempt += 1
                continue
            except BaseException:
                # Cancellation and other non-Exception exits: clean up, never retry.
                try:
                    await self._tq_buffer.remove_group(tq_group_id)
                except Exception as cleanup_exc:
                    print(
                        f"  warn: remove_group({tq_group_id}) cleanup failed: {cleanup_exc!r}",
                        flush=True,
                    )
                raise

            self._stats.committed += 1
            rollout_metrics = record.rollout_metrics
            mean_output_tokens = rollout_metrics.get("mean_gen_tokens_per_sample", 0)
            output_tokens = 0
            if isinstance(mean_output_tokens, (int, float)):
                total_output_tokens = float(mean_output_tokens) * len(
                    record.completions
                )
                if math.isfinite(total_output_tokens):
                    output_tokens = max(0, round(total_output_tokens))
            self.record_canonical_publication(output_tokens)
            # A commit proves the fleet is answering, which is exactly the claim the
            # consecutive budget is testing, so it clears the run of drops. Placed on
            # the success path rather than in the infra handler so that a prompt which
            # succeeded on a retry also counts -- the fleet recovered either way.
            self._consecutive_infra_drops = 0
            if lineage_group_id is not None:
                async with self._tq_buffer.data_plane_checkpoint_barrier.mutation(
                    "group_removals"
                ) as cut:
                    self._recovery_ledger.discard_group(cut, lineage_group_id)
            return RolloutOutcome.COMMITTED

        # The infrastructure budget ran out. The same failure followed the prompt across
        # repeated shard selections, which says the fleet is broken rather than the
        # prompt.
        #
        # The budget is >= 1 (enforced in RolloutRetryPolicy), so the loop ran at least
        # once and can only have exited through the infra branch's break.
        assert last_infra_error is not None
        reason = type(last_infra_error).__name__
        self._consecutive_infra_drops += 1
        if self._consecutive_infra_drops > policy.max_consecutive_dropped_prompts:
            raise RolloutRedispatchExhausted(
                f"prompt idx={input_sample['idx']} exhausted its infrastructure retry "
                f"budget after {infra_attempts} attempt(s) "
                f"(max_infra_attempts_per_prompt="
                f"{policy.max_infra_attempts}), and this was drop "
                f"{self._consecutive_infra_drops} with no rollout committed in between, "
                f"exceeding max_consecutive_dropped_prompts="
                f"{policy.max_consecutive_dropped_prompts}; the generation fleet is not "
                f"recovering. Last failure was {reason}: {last_infra_error}"
            ) from last_infra_error

        # Under the budget: give up on this prompt and let the run continue. The caller
        # owns the backpressure permit for a SKIPPED outcome, and -- because the prompt
        # may have been stamped for a specific training step that will now never fill --
        # owns atomically replacing its retained ledger entry or crediting the shortfall
        # so the train pump can close that step short.
        self._stats.record_infra_drop(reason, self._consecutive_infra_drops)
        print(
            f"dropping prompt idx={input_sample['idx']} after {infra_attempts} "
            f"infrastructure failure(s) ({reason}: {last_infra_error}) "
            f"[consecutive drop {self._consecutive_infra_drops}/"
            f"{policy.max_consecutive_dropped_prompts}]",
            flush=True,
        )
        self._stats.skipped += 1
        return RolloutOutcome.SKIPPED

    def _skip_exhausted_prompt(
        self, error: Exception, input_sample: DatumSpec, data_attempts: int
    ) -> None:
        """Count a prompt whose data budget ran out against ``max_skipped_prompts``.

        Raises:
            Exception: ``error`` itself when ``max_skipped_prompts`` is 0.
            RolloutDataFailure: ``max_skipped_prompts`` prompts were already skipped.
        """
        policy = self._retry_policy
        reason = type(error).__name__
        self._stats.record_data_failure(reason)
        if self._skipped_prompts >= policy.max_skipped_prompts:
            # At the default of 0 this fires on the first exhaustion and the
            # original failure propagates unchanged -- one knob, and its
            # zero value is the old "fail_fast" without a second key to
            # contradict it.
            if policy.max_skipped_prompts == 0:
                raise error
            raise RolloutDataFailure(
                f"skipped {self._skipped_prompts} prompts and this one also "
                f"exhausted its data budget, exceeding max_skipped_prompts="
                f"{policy.max_skipped_prompts}; the dataset or "
                "sequence-length configuration is likely wrong"
            ) from error
        self._skipped_prompts += 1
        print(
            f"skipping prompt idx={input_sample['idx']} after "
            f"{data_attempts} deterministic failure(s) ({reason}: {error})",
            flush=True,
        )
        self._stats.skipped += 1

    async def generate_for_finalization(
        self,
        input_sample: DatumSpec,
        *,
        target_step: Optional[int] = None,
        inflight_registry: Optional[dict[str, tuple[asyncio.Task[None], int]]] = None,
        lineage_group_id: Optional[str] = None,
    ) -> Optional[tuple["ReassemblyRequest", dict[str, Any]]]:
        """Capture siblings with stable lineage and configured retry granularity.

        Returns:
            The metadata-only request and the group's rollout metrics. The metrics
            are empty unless the successful attempt dispatched every sibling. The
            method returns ``None`` instead when it gives up on the prompt within a
            budget: its infrastructure budget within
            ``max_consecutive_dropped_prompts``, or its data budget within
            ``max_skipped_prompts``. Before it returns ``None``, it discards a group
            it reserved itself. The caller owns the backpressure permit, the
            target-step shortfall and, if it passed ``lineage_group_id``, the
            discard of that group.

        Raises:
            RolloutRedispatchExhausted: The infrastructure budget ran out, and more
                than ``max_consecutive_dropped_prompts`` prompts in a row were
                dropped.
            RolloutDataFailure: The data budget ran out beyond ``max_skipped_prompts``.
            Exception: The prompt's own error, when its data budget ran out and
                ``max_skipped_prompts`` is 0.
        """
        assert self._tq_buffer is not None, (
            "generate_for_finalization requires tq_buffer to be set at __init__"
        )
        if (
            self._forest_training
            and "loss_multiplier" in input_sample
            and input_sample["loss_multiplier"] != 1.0
        ):
            raise ValueError("Forest currently requires unit dataset loss_multiplier")
        owns_recovery_group = lineage_group_id is None
        recovery_group_id = lineage_group_id
        if recovery_group_id is None:
            async with self._recovery_mutation("prompt_reservations") as cut:
                recovery_group_id = self.reserve_prompt_group(
                    cut,
                    input_sample,
                    target_step=target_step,
                    admitted=True,
                )
        recovery_group = self._recovery_ledger.get_group(recovery_group_id)
        if recovery_group.phase is not PromptGroupPhase.ADMITTED:
            raise RuntimeError(
                f"lineage group {recovery_group_id!r} must be admitted before dispatch"
            )
        if recovery_group.expected_generations != self._num_generations_per_prompt:
            raise ValueError(
                f"lineage group {recovery_group_id!r} expects "
                f"{recovery_group.expected_generations} generation(s), but the "
                f"resumed configuration requests {self._num_generations_per_prompt}"
            )
        policy = self._retry_policy
        infra_attempts = 0
        data_attempts = 0
        last_infra_error: Optional[Exception] = None
        while infra_attempts < policy.max_infra_attempts:
            try:
                captured = await self._generate_for_finalization_attempt(
                    input_sample,
                    recovery_group_id=recovery_group_id,
                    inflight_registry=inflight_registry,
                )
            except Exception as error:
                if isinstance(
                    error,
                    (
                        UnresolvedCaptureAcknowledgement,
                        RestoredHarnessChanged,
                        UnsupportedOutputCap,
                    ),
                ):
                    raise
                reason = type(error).__name__
                if classify_rollout_failure(error) is FailureClass.INFRA:
                    infra_attempts += 1
                    last_infra_error = error
                    if infra_attempts >= policy.max_infra_attempts:
                        break
                    self._stats.record_redispatch(reason)
                    await asyncio.sleep(policy.backoff_for(infra_attempts))
                    continue

                data_attempts += 1
                if (
                    is_terminal_gym_episode_failure(error)
                    or data_attempts >= policy.max_data_attempts
                ):
                    self._skip_exhausted_prompt(error, input_sample, data_attempts)
                    if owns_recovery_group:
                        # Nobody above this method knows the group it reserved.
                        async with self._recovery_mutation() as cut:
                            await self.discard_recovery_group(cut, recovery_group_id)
                    return None
                print(
                    f"retrying prompt idx={input_sample['idx']} after deterministic "
                    f"failure {data_attempts}/{policy.max_data_attempts} "
                    f"({reason}: {error})",
                    flush=True,
                )
                self._stats.record_data_retry(reason)
                continue

            self._consecutive_infra_drops = 0
            return captured

        assert last_infra_error is not None
        reason = type(last_infra_error).__name__
        self._consecutive_infra_drops += 1
        if owns_recovery_group:
            # Without controller-owned recovery lineage, nobody above this method
            # knows the temporary group ID. Clean its known staging ownership before
            # dropping the only record that names those rows.
            async with self._recovery_mutation() as cut:
                await self.discard_recovery_group(cut, recovery_group_id)
        if self._consecutive_infra_drops > policy.max_consecutive_dropped_prompts:
            raise RolloutRedispatchExhausted(
                f"prompt idx={input_sample['idx']} exhausted its infrastructure "
                f"retry budget after {infra_attempts} capture attempt(s) and this "
                f"was drop {self._consecutive_infra_drops}, exceeding "
                f"max_consecutive_dropped_prompts="
                f"{policy.max_consecutive_dropped_prompts}; last failure was "
                f"{reason}: {last_infra_error}"
            ) from last_infra_error
        self._stats.record_infra_drop(reason, self._consecutive_infra_drops)
        print(
            f"dropping capture prompt idx={input_sample['idx']} after "
            f"{infra_attempts} infrastructure failure(s) ({reason}: "
            f"{last_infra_error}) [consecutive drop "
            f"{self._consecutive_infra_drops}/"
            f"{policy.max_consecutive_dropped_prompts}]",
            flush=True,
        )
        self._stats.skipped += 1
        return None

    def multi_harness_routes_state(self) -> dict[str, Any] | None:
        """Return the multi-harness routes this run resolved, as a checkpoint saves them."""
        if not isinstance(self._impl, AsyncNemoGymRolloutImpl):
            return None
        routes = self._impl.multi_harness_routes()
        return routes.to_state() if routes is not None else None

    def require_unchanged_multi_harness(self, saved: dict[str, Any] | None) -> None:
        """Refuse to restore rollouts saved under different multi-harness routes.

        A restored group continues on the server its current routes pick, so
        under changed routes a generation restored mid-episode would continue
        its saved episode on a server that never ran it. Restore calls this
        before it restores any group, whether its generations finished or not.
        """
        current = self.multi_harness_routes_state()
        if saved != current:
            raise RestoredHarnessChanged(
                "env.nemo_gym.multi_harness differs from when the checkpoint was "
                f"saved (saved routes {saved!r}, current routes {current!r}). To "
                "resume, use the env.nemo_gym.multi_harness block and Gym agent "
                "configs from when the checkpoint was saved."
            )

    def _require_unchanged_harness(
        self, input_sample: DatumSpec, recovery_group: PromptGroupRecoveryRecord
    ) -> None:
        """Refuse to finish a restored group on a different agent.

        A group's harness is recomputed from its ID, so it changes only when
        ``env.nemo_gym.multi_harness`` or the Gym servers it lists changed
        across a resume, which restore already refuses through the routes the
        checkpoint saved. This second check compares the agent each sealed row
        recorded in its reward log context: finishing the group on a different
        one would train one GRPO group on two harnesses.
        """
        row = input_sample.get("extra_env_info")
        if not isinstance(self._impl, AsyncNemoGymRolloutImpl) or not (
            isinstance(row, Mapping) and is_nemo_gym_task(row)
        ):
            return
        sealed = [
            sibling.current_attempt
            for sibling in recovery_group.siblings
            if sibling.current_attempt.status == RolloutAttemptStatus.SEALED
        ]
        if not sealed:
            return
        expected = self._impl.metric_namespace_for_group(row, recovery_group.group_id)
        for attempt in sealed:
            context = attempt.reward_log_context
            if context is None and expected == _nemo_gym_metric_namespace(row):
                # A ledger without contexts; nothing to compare off multi-harness.
                continue
            recorded = context.agent_name if context is not None else None
            if recorded != expected:
                raise RestoredHarnessChanged(
                    f"Restored prompt group {recovery_group.group_id!r} finished "
                    f"generations on {recorded!r}, but the current configuration "
                    f"runs the rest on {expected!r}. To resume, use the "
                    "env.nemo_gym.multi_harness block and Gym agent configs from "
                    "when the checkpoint was saved."
                )

    async def _generate_for_finalization_attempt(
        self,
        input_sample: DatumSpec,
        *,
        recovery_group_id: str,
        inflight_registry: Optional[dict[str, tuple[asyncio.Task[None], int]]],
    ) -> tuple["ReassemblyRequest", dict[str, Any]]:
        """Dispatch the current sibling cohort and leave one slot unready."""
        from nemo_rl.experience.rollout_reassembler_actor import ReassemblyRequest

        assert self._tq_buffer is not None
        self._require_unchanged_harness(
            input_sample, self._recovery_ledger.get_group(recovery_group_id)
        )
        async with self._recovery_mutation() as cut:
            recovery_group = self._recovery_ledger.get_group(recovery_group_id)
            if recovery_group.status == PromptGroupStatus.GENERATING:
                recovery_group = self._recovery_ledger.prepare_incomplete_retry(
                    cut, recovery_group_id
                )
        pending_indices = [
            sibling.generation_index
            for sibling in recovery_group.siblings
            if sibling.current_attempt.status != RolloutAttemptStatus.SEALED
        ]
        pending_owners: set[str] = set()
        for generation_index in pending_indices:
            owner = recovery_group.siblings[
                generation_index
            ].current_attempt.environment_instance_id
            if owner is not None:
                pending_owners.add(owner)
        if len(pending_owners) > 1:
            raise RuntimeError(
                f"recovery group {recovery_group.group_id!r} spans multiple environment "
                f"checkpoint instances: {sorted(pending_owners)!r}"
            )
        group_id = recovery_group.group_id
        start_version = recovery_group.start_weight_version
        rollout_ids = tuple(recovery_group.gate_rollout_ids)
        attempt_input_sample = copy.deepcopy(input_sample)
        attempt_extra_env_info = attempt_input_sample.get("extra_env_info")
        if isinstance(attempt_extra_env_info, dict):
            attempt_extra_env_info[NEMO_GYM_GROUP_ID_KEY] = group_id
            attempt_extra_env_info[NEMO_GYM_GROUP_ATTEMPT_KEY] = (
                max(len(sibling.attempts) for sibling in recovery_group.siblings) - 1
            )
        environment_instance_id: Optional[str] = None
        if pending_owners:
            environment_instance_id = next(iter(pending_owners))
        elif (
            pending_indices
            and recovery_group.restore_level.requires_environment_checkpoint
        ):
            if not isinstance(self._impl, AsyncNemoGymRolloutImpl):
                raise RuntimeError(
                    "turn/prefix recovery requires the NeMo-Gym rollout path"
                )
            environment_instance_id = self._impl.select_checkpoint_instance(
                attempt_input_sample
            )
        self._tq_buffer.reserve(
            weight_version=start_version,
            target_step=recovery_group.target_step,
            group_id=group_id,
            rollout_ids=list(rollout_ids),
        )
        pending_group_results: dict[int, SiblingSealResult] = {}
        rollout_metrics: dict[str, Any] = {}

        async def _record_streamed_completion(
            generation_index: int, completion: Completion
        ) -> None:
            env_extras = completion.env_extras
            if env_extras is None:
                raise ValueError(
                    "token-capture completion must contain environment extras"
                )
            agent_ref = env_extras.get("agent_ref")
            resolved_agent_name = (
                agent_ref.get("name") if isinstance(agent_ref, dict) else None
            )
            attribution_key = get_nemo_gym_attribution_key(env_extras)
            if attribution_key is None:
                raise ValueError("token-capture completion requires an attribution key")
            if "ng_receipt" not in env_extras:
                raise ValueError("token-capture completion must contain ng_receipt")
            receipt = env_extras["ng_receipt"]
            selection = None
            if self._forest_training:
                selection = env_extras.get("ng_logical_selection")
                if not selection:
                    raise ValueError(
                        "Forest completion must contain selected responses"
                    )
            gate_rollout_id = env_extras.get("ng_rollout_id")
            if receipt is not None and not isinstance(receipt, dict):
                raise ValueError(
                    "token-capture completion ng_receipt must be a mapping or None"
                )
            if not isinstance(gate_rollout_id, str):
                raise ValueError(
                    "token-capture completion must contain its Gate rollout ID"
                )
            if not 0 <= generation_index < len(rollout_ids):
                raise ValueError(
                    f"streamed generation index {generation_index} is outside "
                    f"prompt group {group_id!r}"
                )
            # Read from the ledger: a row re-sent after a broken stream runs
            # under a fresh attempt, not the ID this dispatch started with.
            expected_gate_rollout_id = self._recovery_ledger.current_gate_rollout_id(
                group_id, generation_index
            )
            if gate_rollout_id != expected_gate_rollout_id:
                raise ValueError(
                    "streamed rollout identity mismatch: "
                    f"result={gate_rollout_id!r}, "
                    f"expected={expected_gate_rollout_id!r}"
                )
            if receipt is not None and receipt.get("capture_key") != gate_rollout_id:
                raise ValueError(
                    "receipt rollout identity mismatch: "
                    f"receipt={receipt.get('capture_key')!r}, "
                    f"expected={gate_rollout_id!r}"
                )
            mask_sample = mask_sample_flagged(completion.env_extras)
            failure_kind = (completion.env_extras or {}).get(FAILURE_KIND)
            if not isinstance(failure_kind, str):
                failure_kind = None

            if recovery_group.recovery_granularity is RecoveryGranularity.PROMPT_GROUP:
                result = SiblingSealResult(
                    gate_rollout_id=gate_rollout_id,
                    receipt=receipt,
                    reward=completion.reward,
                    mask_sample=mask_sample,
                    resolved_agent_name=resolved_agent_name,
                    attribution_key=attribution_key,
                    reward_checks=env_extras.get("ng_reward_checks"),
                    reward_log_context=env_extras.get("ng_reward_log_context"),
                    failure_kind=failure_kind,
                    logical_selection=selection,
                    reward_components=(
                        None if self._forest_training else completion.reward_components
                    ),
                )
                previous = pending_group_results.get(generation_index)
                if previous is not None:
                    if previous != result:
                        raise ValueError(
                            "conflicting duplicate prompt-group completion for "
                            f"generation_index={generation_index}"
                        )
                    return
                pending_group_results[generation_index] = result
                if len(pending_group_results) < recovery_group.expected_generations:
                    return
                async with self._recovery_mutation("sibling_seals") as cut:
                    self._recovery_ledger.mark_group_sealed(
                        cut,
                        group_id,
                        pending_group_results,
                    )
                return

            async with self._recovery_mutation("sibling_seals") as cut:
                self._recovery_ledger.mark_sibling_sealed(
                    cut,
                    group_id,
                    generation_index=generation_index,
                    gate_rollout_id=gate_rollout_id,
                    receipt=receipt,
                    reward=completion.reward,
                    mask_sample=mask_sample,
                    resolved_agent_name=resolved_agent_name,
                    attribution_key=attribution_key,
                    reward_checks=env_extras.get("ng_reward_checks"),
                    reward_log_context=env_extras.get("ng_reward_log_context"),
                    failure_kind=failure_kind,
                    logical_selection=selection,
                    reward_components=(
                        None if self._forest_training else completion.reward_components
                    ),
                )

        try:
            if inflight_registry is not None:
                current_task = asyncio.current_task()
                assert current_task is not None
                inflight_registry[group_id] = (current_task, start_version)
            try:
                if pending_indices:
                    dispatch_recorder: Optional[RolloutDispatchRecorder] = None
                    task_indices: Optional[dict[int, int]] = None
                    if isinstance(self._impl, AsyncNemoGymRolloutImpl):
                        task_indices = _nemo_gym_task_indices(
                            recovery_group, pending_indices, self._impl
                        )
                        # The Gym impl marks each submission once Ray accepts it.
                        dispatch_recorder = _LedgerDispatchRecorder(
                            manager=self,
                            group_id=group_id,
                            environment_instance_id=environment_instance_id,
                            environment_task_indices=task_indices,
                        )
                    else:
                        async with self._recovery_mutation() as cut:
                            self._recovery_ledger.mark_group_dispatched(
                                cut,
                                group_id,
                                generation_indices=pending_indices,
                                environment_instance_id=environment_instance_id,
                            )
                    record = await self.run_rollout(
                        attempt_input_sample,
                        rollout_ids=list(rollout_ids),
                        generation_indices=pending_indices,
                        on_completion=_record_streamed_completion,
                        recovery_granularity=recovery_group.recovery_granularity,
                        environment_instance_id=environment_instance_id,
                        dispatch_recorder=dispatch_recorder,
                        task_indices=task_indices,
                    )
                    # A retry of only the unsealed siblings would under-report
                    # the group, so keep metrics only when every sibling ran.
                    if len(pending_indices) == recovery_group.expected_generations:
                        rollout_metrics = dict(record.rollout_metrics)
            finally:
                if inflight_registry is not None:
                    inflight_registry.pop(group_id, None)
            (
                physical_rollout_ids,
                canonical_sample_ids,
                receipts,
                rewards,
                mask_sample,
                reward_checks,
                reward_log_contexts,
                failure_kinds,
            ) = self._recovery_ledger.finalization_inputs(group_id)
            infra_failure = (
                tuple(
                    infra_failure_flags(
                        (
                            {MASK_SAMPLE: masked, FAILURE_KIND: kind}
                            for masked, kind in zip(mask_sample, failure_kinds)
                        ),
                        self._policy_failure_kinds,
                    ).tolist()
                )
                if self._policy_failure_kinds is not None
                else None
            )
            resolved_agent_name, attribution_key = (
                self._recovery_ledger.finalization_routing(group_id)
            )
            request = ReassemblyRequest(
                group_id=group_id,
                rollout_ids=tuple(physical_rollout_ids),
                canonical_sample_ids=tuple(canonical_sample_ids),
                receipts=tuple(receipts),
                reward_checks=tuple(reward_checks),
                reward_log_contexts=tuple(reward_log_contexts),
                rewards=tuple(rewards),
                fallback_weight_version=start_version,
                prompt_idx=int(recovery_group.prompt_id),
                mask_sample=tuple(mask_sample),
                infra_failure=infra_failure,
                loss_multiplier=float(input_sample.get("loss_multiplier", 1.0)),
                rollout_category=resolve_rollout_category(
                    extra_env_info=input_sample.get("extra_env_info"),
                    task_name=input_sample.get("task_name"),
                ),
                logical_selections=(
                    tuple(
                        sibling.current_attempt.logical_selection
                        for sibling in self._recovery_ledger.get_group(
                            group_id
                        ).siblings
                    )
                    if self._forest_training
                    else None
                ),
                reward_components=(
                    None
                    if self._forest_training
                    else self._recovery_ledger.finalization_reward_components(group_id)
                ),
                resolved_agent_name=resolved_agent_name,
                attribution_key=attribution_key,
            )
            assert_metadata_only(request)
            return request, rollout_metrics
        except UnresolvedCaptureAcknowledgement:
            # Neither retry nor abandon an attempt whose capture writes may still
            # be in flight. Surface the failure with its ledger ownership intact.
            raise
        except BaseException as error:
            # Abandoned dispatch: no receipt will name these rollouts' staged
            # rows, so they leak until the staging partition is torn down at
            # run end (there is no prefix-clear primitive in the data plane
            # yet). Their ledger files are inert — failure rows or missing
            # terminal rows keep any later read fail-closed.
            self._tq_buffer.abort(group_id)
            async with self._recovery_mutation() as cut:
                # Intentional staleness aborts discard the ledger owner before
                # cancelling this task. Preserve the original cancellation rather
                # than replacing it with "unknown group" during cleanup.
                if group_id in self._recovery_ledger:
                    self._recovery_ledger.abandon_unsealed(
                        cut,
                        group_id,
                        # Cancelled, e.g. by the run ending, rather than failed.
                        reason=(
                            "cancelled"
                            if isinstance(error, asyncio.CancelledError)
                            else "failed"
                        ),
                    )
            # The capture ledger has no per-rollout fail endpoint. Rows from
            # abandoned attempts are unreferenced and are swept with the
            # staging partition at run teardown.
            raise

    async def discard_recovery_group(
        self,
        cut: DataPlaneMutationCut,
        group_id: str,
    ) -> None:
        """Clean known staged rows before intentionally dropping lineage."""
        cut.require_live()
        assert self._tq_buffer is not None
        group = self._recovery_ledger.get_group(group_id)
        staging_keys = [
            key
            for sibling in group.siblings
            for key in sibling.current_attempt.staging_keys
        ]
        await self._tq_buffer.clear_staging_keys(cut, staging_keys)
        self._recovery_ledger.discard_group(cut, group_id)
