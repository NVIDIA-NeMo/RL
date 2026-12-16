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

import math
import sys
import warnings
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Annotated, Any, Literal, Optional, cast

from hydra.utils import get_method
from pydantic import (
    BaseModel,
    Field,
    NonNegativeInt,
    PositiveFloat,
    PositiveInt,
    field_validator,
    model_validator,
)

from nemo_rl.algorithms import opd as opd_module
from nemo_rl.algorithms.advantage_estimator import create_advantage_estimator
from nemo_rl.algorithms.async_utils.staleness_sampler import (
    InOrderSamplerConfig,
    QueueRecycleSamplerConfig,
    ReadyFirstSamplerConfig,
    SamplerConfig,
    require_drop_accounting_members,
    required_buffer_capacity_for_config,
    sampler_requires_single_weight_batch,
    sampler_uses_pooled_replacements,
    sampler_uses_queue_recycling,
)
from nemo_rl.algorithms.grpo import (
    _REWARD_PENALTY_FLAGS,
    GRPOConfig,
    RewardPenaltyConfig,
    _validate_fused_linear_logprobs_config,
    _validate_seq_logprob_error_in_loss,
    uses_fused_linear_logprobs,
    validate_gym_val_sampling,
)
from nemo_rl.algorithms.logits_sampling_utils import (
    TrainingSamplingParams,
    need_top_k_or_top_p_filtering,
)
from nemo_rl.algorithms.loss import ClippedPGLossConfig
from nemo_rl.algorithms.loss.interfaces import make_objective_reduction
from nemo_rl.algorithms.loss.loss_functions import MseValueLossConfig
from nemo_rl.algorithms.loss.utils import skips_policy_logprob_pass
from nemo_rl.algorithms.metric_utils import (
    VALIDATION_ACCURACY_KEY,
    VALIDATION_AVG_LENGTH_KEY,
    VALIDATION_NUM_SAMPLES_KEY,
    VALIDATION_PASS_K_KEY,
)
from nemo_rl.algorithms.opd import OnPolicyDistillationConfig
from nemo_rl.algorithms.ppo import PPOConfig
from nemo_rl.algorithms.ppo_utils.privileged_value import privilege_budget_tokens
from nemo_rl.algorithms.single_controller_utils.debug_writer import DebugWriterConfig
from nemo_rl.algorithms.single_controller_utils.watchdog import WatchdogConfig
from nemo_rl.data import DataConfig
from nemo_rl.data_plane.interfaces import DataPlaneConfig
from nemo_rl.data_plane.schema import (
    INVALID_TOOL_CALL_MASK,
    MALFORMED_THINKING_MASK,
)
from nemo_rl.distributed.virtual_cluster import (
    DEFAULT_GENERATION_ROUTER_PORT_RANGE_HIGH,
    DEFAULT_GENERATION_ROUTER_PORT_RANGE_LOW,
    ClusterConfig,
)
from nemo_rl.environments.call_selection import resolve_selection_policy
from nemo_rl.environments.nemo_gym import (
    reject_turn_priority_without_nemo_gym,
    should_use_nemo_gym,
    validate_rewritten_history_compaction,
)
from nemo_rl.environments.nemo_gym_task import (
    get_nemo_gym_attribution_key,
    is_nemo_gym_task,
)
from nemo_rl.experience.reward_penalties import effort_shaping_enabled
from nemo_rl.experience.rollout_recovery import (
    RecoveryGranularity,
    RecoveryTargetLevel,
)
from nemo_rl.experience.rollouts import get_effort_config
from nemo_rl.modelopt.utils import validate_real_quant_policy_config
from nemo_rl.models.generation.interfaces import sampler_replay_enabled
from nemo_rl.models.generation.vllm.config import (
    VllmConfig,
    resolve_vllm_logprobs_mode,
)
from nemo_rl.models.policy import AutomodelConfig, MegatronConfig, PolicyConfig
from nemo_rl.models.value import ValueConfig
from nemo_rl.models.value.config import PrivilegedValueConfig
from nemo_rl.telemetry.config import TelemetryConfig
from nemo_rl.utils.checkpoint import CheckpointingConfig
from nemo_rl.utils.logger import LoggerConfig
from nemo_rl.weight_sync.factory import validate_refit_actor_transport

# ── User-facing SingleController configs ────────────────────────────────────


class NativeRolloutFTConfig(BaseModel, extra="allow"):
    """Fault-tolerance knobs read only by ``AsyncRolloutImpl`` (the native GRPO path).

    Setting these on a NeMo-Gym run does nothing; ``validate_single_controller_config``
    rejects that rather than letting it pass silently.
    """

    # Deadline for a single generate_async turn. None disables.
    generation_timeout_s: Optional[PositiveFloat] = None
    # Deadline for one environment step. None disables.
    env_timeout_s: Optional[PositiveFloat] = None


class NemoGymRolloutFTConfig(BaseModel, extra="allow"):
    """Fault-tolerance knobs read only by ``AsyncNemoGymRolloutImpl``.

    Setting these on a native run does nothing; ``validate_single_controller_config``
    rejects that rather than letting it pass silently.
    """

    # Deadline for one whole prompt-group rollout, re-dispatches included. It spans the
    # entire stream rather than each await: Gym yields rows as they finish, so a
    # per-await budget would reset every time a fast row landed and never fire for the
    # slow row actually holding the group up. None disables.
    rollout_timeout_s: Optional[PositiveFloat] = None
    # Attempts to re-dispatch just the rows that never arrived, before falling back to
    # retrying the whole prompt group. Gym's stream dies on its first failing row, so one
    # bad row takes every later row with it; recovering those individually is much
    # cheaper than redoing all num_generations_per_prompt of them.
    max_row_attempts: PositiveInt = 3


class RolloutFailureConfig(BaseModel, extra="allow"):
    """Fault tolerance for a rollout that fails.

    The budgets at the top level are consumed by ``generate_and_push``, which sits above
    the native/NeMo-Gym split, so they govern **both** paths. Everything path-specific
    lives in the ``native`` and ``nemo_gym`` sub-blocks, so the structure itself says
    which knob applies where -- these used to dangle on ``async_rl`` among unrelated
    pump and buffer settings, where a native-path operator could set the most
    generic-sounding one (``rollout_timeout_s``) and silently get no deadline at all.

    Infrastructure failures re-dispatch the prompt onto a different generation shard;
    data failures are deterministic, so their budget is small and exhausting it is
    reported rather than absorbed. Nothing here ever discards a prompt silently.

    Each class also has a budget for how many prompts may be given up on entirely, and
    the two differ because the question they answer differs. Data exhaustion is a
    property of the dataset, so ``max_skipped_prompts`` counts them for the run's
    lifetime. Infra exhaustion is a property of the fleet at a moment in time, so
    ``max_consecutive_dropped_prompts`` resets on every success: an outage that ends is
    absorbed, one that does not stops the run.

    Once a prompt has been given up on, ``on_dropped_prompt`` decides what happens to
    the training step it is charged to (the step it was stamped for, or the step being
    assembled when the sampler stamps none): train the step on fewer groups, or
    substitute a fresh prompt so the step keeps its configured batch size.
    """

    # ── shared: consumed by generate_and_push, above the impl split ──
    # Attempts for infrastructure failures (timeout, dead shard, transport). Each retry
    # re-enters shard selection, so it lands elsewhere. Exhausting this means the fleet
    # is broken rather than the prompt; whether that ends the run is then decided by
    # max_consecutive_dropped_prompts below.
    #
    # Named for the failure class it bounds, not "per prompt": this budget and the data
    # budget below are INDEPENDENT counters, not a total and a sub-total. Worst case for
    # one prompt is their sum minus one -- 6 attempts under the defaults below.
    max_infra_attempts_per_prompt: PositiveInt = 5
    # Attempts for deterministic, prompt-specific failures. One retry separates a
    # transient empty response from a genuinely bad prompt; a second identical failure
    # confirms the prompt is at fault.
    max_data_attempts_per_prompt: PositiveInt = 2
    # First infra-retry delay, doubled per attempt.
    backoff_base_s: PositiveFloat = 1.0
    # Ceiling on the exponential backoff, so a long outage retries at a steady rate.
    max_backoff_s: PositiveFloat = 30.0
    # Distinct prompts that may exhaust their data budget and be dropped before the run
    # fails anyway. 0 (the default) fails on the first one, propagating the original
    # error. One knob rather than two: an enum plus a count could express "skip, but
    # never actually skip anything", which meant a validator existed purely to reject
    # that one combination. At 0 the name reads as its own documentation.
    max_skipped_prompts: NonNegativeInt = 0
    # Consecutive prompts that may exhaust their infra budget and be dropped before the
    # run fails. Any committed rollout resets the count, so this bounds an outage rather
    # than the run's lifetime: a fleet losing the occasional shard keeps going, a fleet
    # that has stopped answering stops the run instead of retrying into a stall.
    #
    # 0 (the default) fails on the first exhaustion, which is both the behaviour before
    # this knob existed and the default the v1 stack ships for the same idea
    # (``async_grpo.max_generation_failures``).
    #
    # Counted separately from max_skipped_prompts rather than sharing one budget: a
    # shared counter would let a bad dataset consume the allowance that exists to ride
    # out a shard outage, which is the one distinction the failure taxonomy draws.
    max_consecutive_dropped_prompts: NonNegativeInt = 0
    # Smallest batch a training step may close on, as a fraction of
    # num_prompts_per_step. Below it the run fails instead of training the step.
    #
    # Neither drop budget bounds this on its own. Both are properties of the run:
    # max_skipped_prompts is a lifetime total, and the consecutive counter is cleared by
    # any commit at all, including commits belonging to other steps. So drops
    # concentrated on one step, interleaved with unrelated successes, keep resetting the
    # counter while that one step shrinks without limit -- and a step is what the
    # gradient is actually computed from.
    #
    # A fraction rather than a count so it holds across batch sizes, and so small
    # batches are protected more strictly: losing 1 group of 4 is a 25% batch reduction
    # and should not be treated like losing 1 of 128. The floor is ceil(fraction * N),
    # so at the default a batch of 8 or fewer tolerates no drops at all.
    min_step_batch_fraction: Annotated[float, Field(gt=0.0, le=1.0)] = 0.9
    # What becomes of the training step a given-up prompt is charged to: the step it was
    # stamped for under in_order, the step being assembled under ready_first, and none
    # under windowed (its rollout keeps producing, so later groups make up for it).
    # weight_fifo cannot honour a drop at all, so a nonzero budget is rejected for it.
    #
    # "shrink" (the default, and the behaviour before this knob existed) closes the step
    # on fewer groups, bounded by min_step_batch_fraction above.
    #
    # "replace" dispatches a fresh prompt so the step trains on the batch size that was
    # configured. This is what both the v1 stack and verl do -- v1 discards the whole
    # batch and regenerates it, verl's async path evicts the failed group and refills.
    # It is bounded by max_replacement_attempts and by the spare pool below, and falls
    # back to shrinking when either runs out; without that fallback a step whose
    # replacements keep failing would never close at all.
    #
    # Where the fresh prompt is *sent* is an optimization, not a knob. If a later step
    # already has a finished group, that group is re-stamped into the step that was
    # dropped from -- which therefore closes immediately rather than waiting out a
    # rollout while the trainer idles -- and the fresh prompt repays the lender, which
    # is not due for another training step and has the slack to receive it. When no such
    # group exists the fresh prompt fills the dropped step directly. Both paths hold the
    # batch size; asking for the slower one is not a choice worth exposing, so the
    # counters (promoted_prompt_groups, replaced_prompt_groups) report which one ran
    # instead of a mode selecting it.
    on_dropped_prompt: Literal["shrink", "replace"] = "shrink"
    # Fresh prompts to substitute for one lost group before giving up and shrinking the
    # step. Read only when on_dropped_prompt="replace".
    max_replacement_attempts: NonNegativeInt = 1
    # Low-water mark for the pool of spare prompts that replacements are drawn from. A
    # threshold rather than a size because the pool is refilled by diverting one whole
    # dataloader batch, so a single refill yields a batch worth of spares.
    #
    # The pool exists because the refill has to happen on the pump loop: it is the sole
    # consumer of the StatefulDataLoader, and pulling from that iterator inside a
    # dispatch task -- which is where a drop is discovered, arbitrarily later -- would
    # race the iteration order that checkpoint/resume accounting depends on. Diverting
    # happens before admit(), so a diverted batch never burns a target step.
    #
    # Read when on_dropped_prompt="replace"; dynamic sampling uses its own pool.
    # Fault-tolerance borrowing uses this pool to repay the later step.
    replacement_reserve_prompts: NonNegativeInt = 1
    # ── path-specific ──
    native: NativeRolloutFTConfig = Field(default_factory=NativeRolloutFTConfig)
    nemo_gym: NemoGymRolloutFTConfig = Field(default_factory=NemoGymRolloutFTConfig)

    @model_validator(mode="after")
    def _check_consistent(self) -> "RolloutFailureConfig":
        if self.max_backoff_s < self.backoff_base_s:
            raise ValueError(
                f"async_rl.rollout_failure.max_backoff_s ({self.max_backoff_s}) must be "
                f">= backoff_base_s ({self.backoff_base_s})"
            )
        # Both of these would leave on_dropped_prompt="replace" configured but unable to
        # ever produce a replacement, so it would quietly behave as "shrink". Rejected
        # rather than tolerated: the whole point of asking for "replace" is the batch
        # size guarantee, and losing it silently is the failure mode worth preventing.
        if self.on_dropped_prompt == "replace":
            if self.max_replacement_attempts < 1:
                raise ValueError(
                    "async_rl.rollout_failure.on_dropped_prompt='replace' requires "
                    "max_replacement_attempts >= 1, got "
                    f"{self.max_replacement_attempts}; at 0 no replacement is ever "
                    "dispatched, which is on_dropped_prompt='shrink'"
                )
            if self.replacement_reserve_prompts < 1:
                raise ValueError(
                    "async_rl.rollout_failure.on_dropped_prompt='replace' requires "
                    "replacement_reserve_prompts >= 1, got "
                    f"{self.replacement_reserve_prompts}; at 0 the spare pool is never "
                    "refilled, so every replacement falls back to shrinking"
                )
        return self

    @model_validator(mode="after")
    def _reject_renamed_keys(self) -> "RolloutFailureConfig":
        """Fail loudly on the previous key names rather than ignoring them.

        ``extra="allow"`` means an old key parses fine and then does nothing. For
        ``on_data_exhausted: skip`` that is a behaviour change -- prompts that used to be
        skipped now fail the run -- arriving with no diagnostic at all.
        """
        renamed = {
            "max_attempts_per_prompt": "max_infra_attempts_per_prompt",
            "on_data_exhausted": "max_skipped_prompts (0 = the old 'fail_fast')",
            "max_gym_row_attempts": "nemo_gym.max_row_attempts",
        }
        stale = [
            f"  async_rl.rollout_failure.{old} -> async_rl.rollout_failure.{new}"
            for old, new in renamed.items()
            if getattr(self, old, None) is not None
        ]
        if stale:
            raise ValueError(
                "async_rl.rollout_failure keys have been renamed:\n" + "\n".join(stale)
            )
        return self


class FleetHealthConfig(BaseModel, extra="allow"):
    """Liveness tracking for the vLLM generation fleet.

    Only the knobs P1 actually consumes are declared. Recovery modes beyond
    ``fail_fast`` need the communicator rebuild that lands later, so the Literal
    rejects them rather than accepting a value that would silently do nothing.
    """

    # Master switch. When false, generation-shard selection keeps its historical
    # health-blind round-robin.
    enabled: bool = False
    # Seconds between liveness probes of each shard.
    probe_interval_s: PositiveFloat = 5.0
    # Per-probe deadline. Must stay well under probe_interval_s so probes cannot pile up.
    probe_timeout_s: PositiveFloat = 2.0
    # Consecutive probe failures before a shard is quarantined. With the defaults a
    # dead shard is detected in roughly 15s.
    unhealthy_threshold: PositiveInt = 3
    # Consecutive successes before a suspect shard is trusted again. Stops a flapping
    # shard from re-entering rotation on one lucky probe.
    healthy_threshold: PositiveInt = 2
    # How a shard is chosen. least_outstanding steers away from a slow or wedged shard
    # without needing that diagnosed first. A Literal of one: nothing dispatches on this
    # value, so accepting "round_robin" would silently give the caller least_outstanding
    # anyway.
    selection: Literal["least_outstanding"] = "least_outstanding"
    # Attempts to bring a shard back before retiring it permanently, counted across the
    # whole run rather than per incident.
    max_restart_attempts_per_shard: PositiveInt = 5
    # Serving shards below which the run cannot usefully continue.
    min_healthy_shards: PositiveInt = 1
    # Deadline for one refit collective, after which each participating worker aborts its
    # own communicator.
    #
    # With enabled=True the controller then rebuilds over the survivors and retries once.
    # With enabled=False there is nothing to rebuild against, so the abort ends the run
    # with RefitAborted -- still far better than hanging forever inside NCCL, but choose
    # the deadline knowing there is no second chance.
    #
    # None disables the collective watchdog and controller's transfer deadline.
    # Generation pause/resume still have a 360s timeout. Set this well above a healthy
    # refit, because the cost of firing early is
    # aborting a run that was merely slow, while the cost of firing late is only that a
    # wedge lasts longer before it is broken.
    #
    # DEFAULTED, not None, because the deadline is what makes reactive recovery possible
    # at all rather than a nicety on top of it. A sync method on an async Ray actor holds
    # its event loop until it returns, regardless of max_concurrency, and this group is a
    # raw StatelessProcessGroup with no torch process-group watchdog behind it, so a shard
    # dying mid-collective leaves every trainer blocked inside NCCL. The driver sees
    # RayActorError and calls _recover_from_failed_refit, whose init_collective then queues behind the still-blocked
    # task and never runs: the recovery itself wedges and the run ends on stall_timeout_s.
    # Only the abort releases those ranks. With None as the default, a config that turned
    # fleet health on got detection and quarantine but no refit recovery, silently.
    #
    # 300s is ~150x a healthy refit for a 1.5B model on GB200 (~1.9s measured), so it
    # cannot fire on a merely-slow one at that scale. It is bandwidth-bound and roughly
    # linear in parameter count, though: ~90s at 70B and ~500s at 405B on the same
    # measurement, so a frontier-scale model needs this raised or it will abort a healthy
    # refit. Set it explicitly there; set it to None to disarm the watchdog entirely.
    refit_timeout_s: Optional[PositiveFloat] = 300.0
    # Restart dead shards and re-admit them at the next refit. Off by default: without
    # it the fleet only ever shrinks, which is safe but means a long run ends smaller
    # than it started. Recreating a vLLM worker mid-run is the most invasive thing this
    # feature does, so it is opt-in rather than implied by fleet_health.enabled.
    restart_dead_shards: bool = False
    # Budget for one restart attempt. Deliberately not refit_timeout_s: a refit is a
    # bandwidth-bound transfer between processes that are already up, while this recreates
    # a Ray actor and loads a model from disk. 300s would abort healthy restarts.
    #
    # Needed because nothing under restart_shard has a bound of its own -- it ends in
    # ray.get calls with no timeout, and create_worker returns before the actor is
    # scheduled, so a placement-group bundle that can never be filled (a lost node) blocks
    # in post_init rather than raising. Unbounded, that shard stays RESTARTING for the rest
    # of the run: never retried, because it is no longer DEAD, and never retired, because
    # retirement is driven by restart attempts. The timeout is what turns a silent park
    # into a failed attempt that eventually retires the shard.
    #
    # 1800s is generous on purpose. Firing early costs a restart that was merely slow;
    # firing late costs only that a lost shard is written off later than it could have been.
    restart_timeout_s: PositiveFloat = 1800.0
    # Wait after a failed restart before the shard is eligible again.
    #
    # Without it the attempts are not spaced at all: a failed restart returns the shard to
    # DEAD and the next probe tick picks it straight back up, so at the default 5s probe
    # interval the whole max_restart_attempts_per_shard budget can be spent inside 25s, on
    # one cause, with none of the attempts having waited for it to clear. The motivating
    # failure has exactly that shape -- an orphaned EngineCore held its GPU for 370s, so
    # every attempt inside that window failed on placement for the same reason.
    restart_backoff_s: PositiveFloat = 60.0

    @model_validator(mode="after")
    def _check_consistent(self) -> "FleetHealthConfig":
        if self.probe_timeout_s >= self.probe_interval_s:
            raise ValueError(
                f"async_rl.generation_fleet_health.probe_timeout_s ({self.probe_timeout_s}) must "
                f"be < probe_interval_s ({self.probe_interval_s}); otherwise probes "
                "overlap and a slow fleet is reported as a dead one."
            )
        return self


# HTTP statuses NeMo-Gym retries internally (nemo_gym/openai_utils.py). For the
# rate-limit subset it raises its own retry ceiling on each attempt, so answering with
# one of these is an unbounded loop rather than a bounded one.
_GYM_RETRY_STATUSES: frozenset[int] = frozenset({429, 500, 502, 503, 504, 520})
_QUEUE_RECYCLE_EXCESS_WARN_FRACTION = 0.25
_QUEUE_RECYCLE_EXCESS_ERROR_FRACTION = 0.50


class GenerationRouterConfig(BaseModel, extra="allow"):
    """NeMo-RL-owned HTTP router placed in front of the vLLM fleet for NeMo-Gym.

    Gym selects a policy endpoint by static round-robin over a list fixed at process
    start and never fails over. Handing it a single NeMo-RL-owned URL moves that decision
    to where fleet health already lives, without changing Gym.
    """

    # When true, NeMo-Gym receives the router's URL instead of the raw backend URLs.
    enabled: bool = False
    # Range the router reserves its fixed port from. It sits between Ray's client
    # port (1201) and management ports (1301+) so it cannot collide with Gym,
    # sandbox, or generation services. The port is fixed for the life of the run
    # so the URL Gym holds never changes.
    port_range_low: PositiveInt = DEFAULT_GENERATION_ROUTER_PORT_RANGE_LOW
    port_range_high: PositiveInt = DEFAULT_GENERATION_ROUTER_PORT_RANGE_HIGH
    # Router -> backend deadline, covering the whole generation. This is the timeout
    # Gym's own client never sets.
    backend_timeout_s: PositiveFloat = 600.0
    # TCP handshake deadline, separate from the generation deadline above. A connect to
    # a local vLLM either completes in milliseconds or never will, so giving it the full
    # backend budget only means a black-holed SYN parks the rollout for that long.
    connect_timeout_s: PositiveFloat = 5.0
    # Status returned when no shard is eligible.
    no_healthy_backend_status: PositiveInt = 409

    @model_validator(mode="after")
    def _check_port_range(self) -> "GenerationRouterConfig":
        if self.port_range_low >= self.port_range_high:
            raise ValueError(
                f"async_rl.generation_router.port_range_low ({self.port_range_low}) must be "
                f"< port_range_high ({self.port_range_high}). Transposed, this surfaces "
                "at setup as 'ValueError: empty range for randrange()' from deep inside "
                "port allocation, far from the typo."
            )
        return self

    @model_validator(mode="after")
    def _check_connect_timeout_fits(self) -> "GenerationRouterConfig":
        if self.connect_timeout_s > self.backend_timeout_s:
            raise ValueError(
                f"async_rl.generation_router.connect_timeout_s ({self.connect_timeout_s}) "
                f"exceeds backend_timeout_s ({self.backend_timeout_s}), so the total "
                "deadline would expire before the handshake one could ever fire."
            )
        return self

    @model_validator(mode="after")
    def _check_status_is_not_retried_by_gym(self) -> "GenerationRouterConfig":
        if self.no_healthy_backend_status in _GYM_RETRY_STATUSES:
            raise ValueError(
                "async_rl.generation_router.no_healthy_backend_status="
                f"{self.no_healthy_backend_status} is a status NeMo-Gym retries "
                f"internally ({sorted(_GYM_RETRY_STATUSES)}). For the rate-limit codes "
                "Gym raises its own retry ceiling on each attempt, so returning one "
                "would make it retry forever -- exactly the hang the router exists to "
                "prevent. Use a 4xx outside that set, e.g. 409."
            )
        return self


class RefitActorConfig(BaseModel, extra="allow"):
    """Run the weight synchronizer in a separate CPU Ray actor (weight_sync/refit_actor.py)."""

    # Run the weight synchronizer in a separate RefitActor. Off by default.
    enabled: bool = False


class TrainerWarmupConfig(BaseModel, extra="allow"):
    """Synthetic first training pass, run while the trainer waits for generation."""

    # Run one synthetic logprob pass and forward/backward on a Megatron trainer while
    # it waits for generation or the first rollouts, so the first step's compiles and
    # autotuning happen there. Needs non-colocated generation; setups it does not
    # cover, such as PPO, router replay or CUDA graphs, skip it and log why.
    enabled: bool = False
    # Lengths of the synthetic sequences, each in [2, policy.max_total_sequence_length].
    # None fills two microbatches near the microbatch token budget.
    seqlens: Optional[list[int]] = None


class AsyncRLConfig(BaseModel, extra="allow"):
    # Stream every consumed sample's untruncated token tensors to JSONL. Files
    # are published only after the optimizer step completes; disabled by default.
    log_full_train_data: bool = False
    # Where the dump above is written: the JSONL writer by default, or an external
    # DebugWriter selected by target.
    debug_writer: DebugWriterConfig = Field(default_factory=DebugWriterConfig)
    # Finalize async policy checkpoints (policy.megatron_cfg.checkpoint.async_save)
    # at a later step boundary, once every rank's background write is done, instead
    # of from a background thread whose blocking finalize holds the policy workers
    # until the write lands. tmp_step_N is renamed to step_N after that finalize; the
    # next save and training exit still finalize blocking. Shortens steps only with
    # non-colocated generation: colocated refits finish the write before offloading.
    # Cost: until the finalize, only tmp_step_N exists and resume ignores it, so a
    # crash in that window (typically one step) resumes from the previous checkpoint.
    # Teardown after a controller-side failure still publishes it. Cannot be combined
    # with rollout snapshots (rollout_checkpointing.snapshot_attempt_interval_s).
    defer_async_checkpoint_finalize: bool = False
    # Emit per-lag bucket counts globally and per category, in addition to summaries.
    log_staleness_buckets: bool = False
    # Staleness policy shared by the rollout and train pumps.
    sampler: SamplerConfig = Field(
        default_factory=InOrderSamplerConfig,
    )
    # Fault tolerance for failed rollouts: shared budgets plus per-path deadlines.
    rollout_failure: RolloutFailureConfig = Field(
        default_factory=RolloutFailureConfig,
    )
    # Stall detection.
    stall_watchdog: WatchdogConfig = Field(default_factory=WatchdogConfig)
    # Generation-fleet liveness tracking and shard eligibility.
    generation_fleet_health: FleetHealthConfig = Field(
        default_factory=FleetHealthConfig
    )
    # NeMo-Gym-facing router in front of the generation fleet.
    generation_router: GenerationRouterConfig = Field(
        default_factory=GenerationRouterConfig
    )
    # Where the weight synchronizer runs (see RefitActorConfig).
    refit_actor: RefitActorConfig = Field(default_factory=RefitActorConfig)
    # Recompute generation KV caches after each weight update.
    recompute_kv_cache_after_weight_updates: bool = True
    # Min ready groups the streaming trainer waits for before dispatching a batch.
    min_groups_for_streaming_train: int = 32
    # Max groups the streaming trainer dispatches in one chunk. ``None`` leaves
    # chunks unbounded, so a buffer that is already warm hands the whole step
    # over at once and the trainers and advantage stage materialize a step's
    # worth of rows together. A cap bounds that peak: the chunk is what gets
    # sharded to the DP ranks and what the advantage stage fetches, so it is
    # what decides host-memory high-water mark on a generation-bound run.
    max_groups_for_streaming_train: Optional[int] = None
    # Cap on in-flight generate_and_push calls in the rollout pump.
    max_inflight_prompts: PositiveInt = 32
    # Cap on unconsumed rollout groups buffered in the DataPlane (backpressure).
    max_buffered_rollouts: int = 64
    # Enable per-rollout diagnostic prints (prompt content / completion previews).
    diagnostics: bool = False
    # CPU actors that run the advantage stage. 0 keeps it in the controller
    # process, which is the historical behaviour and is correct, but it both
    # holds a whole cohort's advantage inputs in the controller's heap and
    # blocks the controller's event loop for the duration of the computation --
    # long enough at Ultra scale to miss Ray's actor liveness ping. A positive
    # value moves both costs onto dedicated CPU actors. requires_global_batch
    # keeps the batch on one actor; otherwise whole prompt groups may be sharded.
    # Under data_plane.backend=mooncake_cpu each worker is its own TQ client and
    # mounts a full global_segment_size + local_buffer_size, like each
    # token-capture finalizer; budget it on top of
    # gpus_per_node x (segment + buffer). With storage units on
    # (storage_unit_segment_size > 0) the segment is 0; only the buffer remains.
    num_advantage_workers: NonNegativeInt = 0
    # Build the trainer while setup reserves the vLLM workers instead of after them,
    # on NeMo-Gym runs with non-colocated vLLM, cluster.segment_size and no resume.
    # Off by default: creating the trainer and vLLM actors at once adds load on the
    # Ray GCS.
    early_trainer_build: bool = False
    # Synthetic first training pass that overlaps the trainer's first compiles with
    # generation start-up.
    trainer_warmup: TrainerWarmupConfig = Field(default_factory=TrainerWarmupConfig)

    @model_validator(mode="after")
    def _reject_renamed_blocks(self) -> "AsyncRLConfig":
        """Fail loudly on the previous block names rather than ignoring them.

        ``extra="allow"`` means an old key parses fine and then does nothing at all --
        so a config carrying ``watchdog:`` would silently lose its stall detection and
        run with the defaults, which is precisely the class of silent misconfiguration
        this work exists to remove. ``watchdog`` in particular shipped, so this is a
        migration path rather than a courtesy.
        """
        renamed = {
            "watchdog": "stall_watchdog",
            "fleet_health": "generation_fleet_health",
            "policy_router": "generation_router",
        }
        stale = [
            f"  async_rl.{old} -> async_rl.{new}"
            for old, new in renamed.items()
            if getattr(self, old, None) is not None
        ]
        if stale:
            raise ValueError(
                "async_rl blocks have been renamed to say what they watch or route:\n"
                + "\n".join(stale)
            )
        return self

    @model_validator(mode="after")
    def _check_streaming_chunk_bounds(self) -> "AsyncRLConfig":
        """The chunk cap must leave room for the floor it is capping.

        ``_train_pump`` clamps the floor down to the cap so a short tail chunk can
        still close the step. Set the cap below the floor and that clamp fires on
        *every* chunk, so the configured floor never applies and the run streams at
        the cap instead -- the floor becomes dead config rather than a bound.
        """
        max_groups = self.max_groups_for_streaming_train
        if max_groups is None:
            return self
        if max_groups < 1:
            raise ValueError(
                f"async_rl.max_groups_for_streaming_train ({max_groups}) must be >= 1"
            )
        if max_groups < self.min_groups_for_streaming_train:
            raise ValueError(
                "async_rl.max_groups_for_streaming_train "
                f"({max_groups}) must be >= "
                "async_rl.min_groups_for_streaming_train "
                f"({self.min_groups_for_streaming_train}): the cap would clamp the "
                "floor on every chunk, leaving the floor with no effect."
            )
        return self

    @model_validator(mode="after")
    def _check_router_deadline_fits_inside_the_rollout(self) -> "AsyncRLConfig":
        """The router's per-request deadline must not outlast the whole rollout's.

        ``backend_timeout_s`` bounds ONE HTTP call; ``rollout_timeout_s`` bounds the whole
        prompt-group stream, which is many of them. Set the inner one larger and it can
        never fire: the rollout deadline always expires first, so the timeout the router
        exists to add is dead config -- the silent no-op shape this series exists to
        remove. It is also the wrong failure to surface, because the rollout layer reports
        the group while the router could have named the backend.
        """
        rollout_timeout_s = self.rollout_failure.nemo_gym.rollout_timeout_s
        if (
            self.generation_router.enabled
            and rollout_timeout_s is not None
            and self.generation_router.backend_timeout_s > rollout_timeout_s
        ):
            raise ValueError(
                "async_rl.generation_router.backend_timeout_s "
                f"({self.generation_router.backend_timeout_s}) exceeds "
                "async_rl.rollout_failure.nemo_gym.rollout_timeout_s "
                f"({rollout_timeout_s}), which bounds the whole prompt-group stream that "
                "request belongs to. The rollout deadline would always fire first and the "
                "router's would never fire at all."
            )
        return self

    @model_validator(mode="after")
    def _check_stall_watchdog_outlasts_rollouts(self) -> "AsyncRLConfig":
        # A rollout that is merely slow already has its own deadline; the watchdog must
        # give it a chance to fire first, or every long rollout reads as a stall.
        #
        # Checks EVERY deadline, not just the NeMo-Gym one. This previously compared
        # against rollout_timeout_s alone, so the invariant it advertises went unchecked
        # on the native path -- where generation_timeout_s and env_timeout_s are the
        # deadlines, and where a stall_timeout_s below either produces exactly the false
        # stall reports this guard exists to prevent.
        deadlines = (
            (
                "rollout_failure.nemo_gym.rollout_timeout_s",
                self.rollout_failure.nemo_gym.rollout_timeout_s,
            ),
            (
                "rollout_failure.native.generation_timeout_s",
                self.rollout_failure.native.generation_timeout_s,
            ),
            (
                "rollout_failure.native.env_timeout_s",
                self.rollout_failure.native.env_timeout_s,
            ),
        )
        for name, deadline in deadlines:
            if deadline is not None and self.stall_watchdog.stall_timeout_s <= deadline:
                raise ValueError(
                    f"async_rl.stall_watchdog.stall_timeout_s "
                    f"({self.stall_watchdog.stall_timeout_s}) must be > async_rl.{name} "
                    f"({deadline}); otherwise the watchdog reports a stall for rollouts "
                    "that are merely slow and would have timed out on their own."
                )
        return self

    @model_validator(mode="after")
    def _reject_relocated_keys(self) -> "AsyncRLConfig":
        """Fail loudly on keys that moved, instead of ignoring them.

        These models are ``extra="allow"``, so a config written against the previous
        layout keeps parsing and its fault-tolerance settings simply stop taking effect.
        A silently ignored ``rollout_timeout_s: 900`` is precisely the failure mode the
        restructure was meant to remove, so the move must not create one on its way out.
        """
        moved = {
            "rollout_timeout_s": "rollout_failure.nemo_gym.rollout_timeout_s",
            "generation_timeout_s": "rollout_failure.native.generation_timeout_s",
            "env_timeout_s": "rollout_failure.native.env_timeout_s",
        }
        stale = [
            f"  async_rl.{old} -> async_rl.{new}"
            for old, new in moved.items()
            if getattr(self, old, None) is not None
        ]
        if stale:
            raise ValueError(
                "async_rl fault-tolerance keys have moved into rollout_failure:\n"
                + "\n".join(stale)
            )
        return self


class ForestConfigDisabled(BaseModel):
    enabled: Literal[False] = False


class ForestConfig(BaseModel, extra="allow"):
    """Reconstruct selected capture paths as rows of one logical rollout.

    Recovery persists selections across retries and trainer/rollout checkpoints.
    Requires unit dataset loss weights.
    """

    enabled: Literal[True]
    # returned_history preserves the harness-selected trajectory (default).
    # all_captured includes every captured call, including abandoned attempts.
    # Custom policies use an importable package.module:function path.
    selection_policy: str = "returned_history"
    # Cap physical rows, retaining a scored-call row in plan order; None keeps all.
    max_rows_per_rollout: Optional[PositiveInt] = None
    # Which segments the token-level reward penalties (unwanted tokens,
    # malformed think tags) check.
    # scored_segment: the scored segment up to the scored call, inclusive (default).
    # all_segments: also every other segment in full, including rows
    # max_rows_per_rollout drops; any hit zeroes the owner's reward.
    # Text penalties run once per rollout, on the scored response.
    penalty_scope: Literal["scored_segment", "all_segments"] = "scored_segment"
    # What a failed segment invalidates.
    # owner: every row of its logical rollout (default).
    # row: only that row, unless it holds the scored call. Sequence-logprob-error
    # and overlong filtering then mask each failing row alone, the scored row
    # included.
    owner_failure_scope: Literal["owner", "row"] = "owner"
    # Mask a root segment that was never continued when another root started
    # from the same prompt tokens and was continued (a retried first request).
    mask_uncontinued_roots: bool = False
    # vLLM generation only. Mask the whole rollout when a later call carries
    # assistant history that matches no captured call (rewritten history),
    # instead of rooting it as a new segment, so earlier generations never
    # train as prompt. A subagent's first call carries no assistant history.
    invalidate_rewritten_history: bool = False

    @field_validator("selection_policy")
    @classmethod
    def validate_selection_policy(cls, value: str) -> str:
        resolve_selection_policy(value)
        return value


class TokenCaptureConfig(BaseModel, extra="allow"):
    """Ledger-authoritative token capture (token-in/token-out via NeMo-Gym).

    Dormant by default: with ``enabled=False`` every legacy codepath behaves
    exactly as before — no staging partition is registered, no ledger is
    installed, and rollouts ride the token-echo path.
    """

    enabled: bool = False
    # TQ partition holding per-call staged token deltas (cleared by the
    # finalizer; distinct from the canonical rollout partition).
    staging_partition: str = "rollout_staging"
    # Drop the whole group when fewer than this fraction of its rollouts
    # produced valid rows (None keeps every group).
    min_valid_fraction_per_group: Optional[float] = None
    # Bearer token for Gym's token-capture control routes. None =
    # minted per run at setup; set explicitly only for multi-controller
    # setups that must share one ledger.
    control_auth_token: Optional[str] = None
    # Hard deadline per control-plane call (S5 finding: control-plane death must
    # surface as a failed dispatch, not a silent retry stall).
    control_timeout_s: float = 60.0
    # Root for Gym's per-rollout capture ledgers and base capture layer.
    # None = derived at setup as a fresh directory under /tmp/nemo_rl-<user>/token_capture on each Gym node's local disk.
    # Ledger traffic is many small-file metadata operations, which must stay off shared filesystems.
    # Each Gym actor runs all of its servers on its own node,
    # and a checkpoint copies the ledger rows it needs into the checkpoint directory,
    # so nothing reads the ledgers from another node or after the run.
    capture_dir: Optional[str] = None
    # Delete this run's ledgers when each Gym actor shuts down.
    # Set False to keep them for debugging,
    # or to skip the delete when the Slurm or Kubernetes epilogue already wipes node-local disk,
    # which saves shutdown time on long runs.
    capture_dir_cleanup: bool = True
    # How NeMo-Gym reaches the capture host; derived during setup, users should not
    # set it. "dynamo" = vLLM served through the Dynamo frontend
    # (policy.generation.dynamo): same workers and capture code, but Gym's
    # dynamo_worker handler sends capture fields in nvext, because the frontend
    # carries only OpenAI fields plus nvext.
    generation_backend: Optional[Literal["vllm", "megatron", "dynamo"]] = None
    # Keep routed_experts out of canonical rows and assemble them on policy
    # workers from strict staged-fragment plans.
    defer_routed_experts_to_policy: bool = False
    # Fixed CPU finalizer pool size; actors are never automatically replaced.
    num_reassembler_workers: PositiveInt = 2
    # Forest training; its keys are inactive while it is disabled.
    forest: ForestConfig | ForestConfigDisabled = Field(
        default_factory=ForestConfigDisabled
    )


@dataclass(frozen=True)
class TaskSourceRecoveryGranularity:
    """Resolved retry and restore policy for a prompt-group reservation.

    ``task_source`` is the materialized taskset or the flat Gym row's task source.
    Materialized rows select a taskset override or the global default; flat rows
    select an agent override, a task-source override, or the global default.
    ``restore_level`` records that target; ``granularity`` derives its retry unit.
    """

    task_source: Optional[str]
    restore_level: RecoveryTargetLevel

    @property
    def granularity(self) -> RecoveryGranularity:
        return self.restore_level.granularity


class RolloutRecoveryConfig(BaseModel, extra="allow"):
    """Retry and restore policy for unfinished token-capture prompt groups.

    ``prefix`` restores Gym participant state and decoded tokens from an active
    model call, ``turn`` requests Gym participant recovery and restarts an active
    call from its preceding durable turn, ``sibling`` preserves completed
    generations and restarts unfinished siblings, and ``prompt_group`` restarts
    every sibling in an unfinished group. Overrides may only make a particular
    taskset, task source, or agent coarser than the global target.
    """

    target_level: RecoveryTargetLevel = RecoveryTargetLevel.SIBLING
    # Keyed by ``extra_env_info.task_id.taskset`` for materialized tasks or
    # ``extra_env_info.task_source`` for flat rows, before Gym resolves an agent.
    task_source_target_level_overrides: dict[str, RecoveryTargetLevel] = Field(
        default_factory=dict
    )
    # Keyed by ``extra_env_info.agent_ref.name`` when the input row already has
    # a concrete Gym route. For flat rows, this wins over task_source.
    agent_target_level_overrides: dict[str, RecoveryTargetLevel] = Field(
        default_factory=dict
    )
    # Seconds Gym gets to park its in-flight steps; see the exemplar YAML.
    gym_prepare_timeout_s: Annotated[float, Field(gt=0)] = 300.0
    # With target_level='turn' or 'prefix', a Gym server whose checkpoint mode
    # is restart_only (the default for agents, resources servers and environment
    # servers) starts every in-flight rollout over after a crash. False fails
    # setup and names such servers; true accepts them with a warning.
    allow_restart_only_gym_servers: bool = False
    # Per-generation-owner TQ I/O limits for saved partial responses
    # (target_level: prefix). Rows per TQ write at a checkpoint cut.
    prefix_write_max_rows: Annotated[int, Field(gt=0)] = 256
    # Tokens per TQ write at a checkpoint cut; a larger row is written alone.
    prefix_write_max_tokens: Annotated[int, Field(gt=0)] = 4_194_304
    # Writer actors per engine, or per HTTP frontend on native vLLM, that build
    # and write a cut's rows in parallel, each needing one free CPU on its
    # generation node. Only with target_level: prefix on a TransferQueue data
    # plane, where the rows are built in writer actors rather than in the
    # generation worker.
    prefix_writers: Annotated[int, Field(gt=0)] = 1
    # Rows per TQ read at restore. 1 = each restore reads on its own.
    prefix_read_max_rows: Annotated[int, Field(gt=0)] = 256

    @model_validator(mode="after")
    def _validate_restart_only_opt_in(self) -> "RolloutRecoveryConfig":
        """Reject the restart-only opt-in where Gym does not checkpoint rollouts."""
        if (
            self.allow_restart_only_gym_servers
            and not self.target_level.requires_environment_checkpoint
        ):
            raise ValueError(
                "rollout_recovery.allow_restart_only_gym_servers applies only to "
                "target_level='turn' or 'prefix'; with "
                f"target_level={self.target_level.value!r} every unfinished "
                "rollout already starts over"
            )
        return self

    @model_validator(mode="after")
    def _validate_target_overrides(self) -> "RolloutRecoveryConfig":
        """Reject overrides finer than the global target."""
        for mapping_name, overrides in (
            (
                "task_source_target_level_overrides",
                self.task_source_target_level_overrides,
            ),
            ("agent_target_level_overrides", self.agent_target_level_overrides),
        ):
            finer = sorted(
                name
                for name, level in overrides.items()
                if level.rank < self.target_level.rank
            )
            if finer:
                raise ValueError(
                    f"{mapping_name} may only force a coarser recovery level than "
                    f"target_level={self.target_level.value!r}; invalid={finer!r}"
                )
            if self.target_level.requires_environment_checkpoint and overrides:
                # A checkpointing Gym deployment exports every live episode, so
                # a coarser route on it would fall outside the commit scope.
                raise ValueError(
                    f"{mapping_name} is not supported with "
                    f"target_level={self.target_level.value!r} yet; "
                    f"got {sorted(overrides)!r}"
                )
        return self

    @property
    def turn_checkpointing_enabled(self) -> bool:
        """Whether Gym participant state is required for the requested target."""
        return self.target_level.requires_environment_checkpoint

    @property
    def generation_prefix_cuts_enabled(self) -> bool:
        """Whether active model calls participate in Gym's checkpoint cut."""
        return self.target_level.preserves_generation_prefix

    def resolve_for_prompt(
        self, prompt: Mapping[str, Any]
    ) -> TaskSourceRecoveryGranularity:
        """Resolve by taskset for materialized tasks, or agent then source for flat rows."""
        extra_env_info = prompt.get("extra_env_info")
        task_source: Optional[str] = None
        agent_name: Optional[str] = None
        if isinstance(extra_env_info, Mapping):
            if is_nemo_gym_task(extra_env_info):
                task_source = get_nemo_gym_attribution_key(extra_env_info)
                if task_source is None:
                    raise ValueError(
                        "materialized Gym prompt must have a non-empty task_id.taskset"
                    )
                return TaskSourceRecoveryGranularity(
                    task_source=task_source,
                    restore_level=self.task_source_target_level_overrides.get(
                        task_source, self.target_level
                    ),
                )
            raw_task_source = extra_env_info.get("task_source")
            if raw_task_source is not None and not isinstance(raw_task_source, str):
                raise TypeError("prompt task_source must be a string or None")
            task_source = raw_task_source
            agent_ref = extra_env_info.get("agent_ref")
            if agent_ref is not None and not isinstance(agent_ref, Mapping):
                raise TypeError("prompt agent_ref must be a mapping or None")
            if isinstance(agent_ref, Mapping):
                raw_agent_name = agent_ref.get("name")
                if raw_agent_name is not None and not isinstance(raw_agent_name, str):
                    raise TypeError("prompt agent_ref.name must be a string or None")
                agent_name = raw_agent_name
        target_level = self.target_level
        if agent_name is not None:
            if task_source is None:
                warnings.warn(
                    "rollout recovery is using legacy agent_ref because "
                    "task_source is missing; re-collate the dataset with "
                    "the current NeMo Gym",
                    FutureWarning,
                    stacklevel=2,
                )
            override = self.agent_target_level_overrides.get(agent_name)
            if override is not None:
                target_level = override
            elif task_source is not None:
                target_level = self.task_source_target_level_overrides.get(
                    task_source, target_level
                )
        elif task_source is not None:
            target_level = self.task_source_target_level_overrides.get(
                task_source, target_level
            )
        return TaskSourceRecoveryGranularity(
            task_source=task_source,
            restore_level=target_level,
        )


class RolloutCheckpointConfig(BaseModel, extra="forbid"):
    """Frequent rollout-state snapshots anchored to durable trainer state.

    Rollout snapshots are on when ``snapshot_attempt_interval_s`` is set or with
    turn-level recovery; see docs/guides/single-controller.md for when they are
    saved.

    A snapshot taken before the first trainer checkpoint is anchored
    to the initial model and a rollout-semantic configuration fingerprint. Later
    snapshots require the durable trainer checkpoint for the controller's
    current completed step; attempts are skipped until that exact anchor exists.

    ``restore_mode="latest"`` selects the newest compatible periodic snapshot.
    ``trainer_checkpoint`` ignores newer periodic snapshots and restores the
    rollout state bundled with the durable trainer checkpoint. Restore
    selection never deletes checkpoint state. If no trainer checkpoint exists,
    ``trainer_checkpoint`` rejects an occupied bootstrap namespace; use
    ``latest`` or a new checkpoint directory instead.

    Bootstrap compatibility is fail-closed: every configuration value affects
    the fingerprint unless it is on the built-in operational denylist.
    ``extra_fingerprint_excluded_paths`` lets integrations exclude additional
    runtime-only dotpaths. ``*`` matches one mapping or list level and ``**``
    matches any number of levels.

    Unknown keys are forbidden because a misspelled interval, retention, or
    restore option can silently disable the durability behavior the operator
    intended.

    ``telemetry_interval_s=None`` disables the independent wall-clock sampler
    for rollout/checkpoint benchmark metrics. It does not enable checkpointing
    and may be configured without ``snapshot_attempt_interval_s``.

    ``max_consecutive_failures`` controls how many consecutive retryable
    periodic-checkpoint failures are tolerated before the controller aborts the
    run. A successful or skipped attempt resets the counter; checkpoint
    invariant failures still fail immediately.

    ``trace=True`` appends one JSON line per rollout event to
    ``rollout_trace.jsonl`` in the log directory, to check what a stop and
    restore cost. Per-rollout events need ``rollout_recovery`` dispatch. It does
    not enable checkpointing. The events are listed in
    ``nemo_rl/algorithms/rollout_checkpointing/trace.py``.
    """

    snapshot_attempt_interval_s: Annotated[Optional[float], Field(gt=0)] = None
    snapshot_on_trainer_checkpoint: bool = True
    telemetry_interval_s: Annotated[Optional[float], Field(gt=0)] = None
    max_consecutive_failures: Annotated[int, Field(ge=1)] = 3
    keep_latest_k: Annotated[int, Field(ge=1)] = 2
    restore_mode: Literal["latest", "trainer_checkpoint"] = "latest"
    extra_fingerprint_excluded_paths: list[str] = Field(default_factory=list)
    trace: bool = False

    @model_validator(mode="after")
    def validate_extra_fingerprint_excluded_paths(self) -> "RolloutCheckpointConfig":
        """Reject ambiguous paths that could silently fail to exclude a value."""
        invalid = [
            path
            for path in self.extra_fingerprint_excluded_paths
            if not path
            or path != path.strip()
            or any(not segment for segment in path.split("."))
            or path in {"*", "**"}
        ]
        if invalid:
            raise ValueError(
                "extra_fingerprint_excluded_paths must contain non-empty dotpaths "
                f"and cannot exclude the whole config, got {invalid!r}"
            )
        return self


class MasterConfig(BaseModel, extra="allow"):
    # algo configs
    grpo: Optional[GRPOConfig] = None
    ppo: Optional[PPOConfig] = None
    policy: PolicyConfig
    value: Optional[ValueConfig] = None  # PPO extras
    loss_fn: ClippedPGLossConfig
    value_loss_fn: Optional[MseValueLossConfig] = None  # PPO extras
    # common configs
    env: dict[str, Any]
    data: DataConfig
    logger: LoggerConfig
    cluster: ClusterConfig
    checkpointing: CheckpointingConfig
    reward_penalties: RewardPenaltyConfig = Field(default_factory=RewardPenaltyConfig)
    data_plane: DataPlaneConfig
    async_rl: AsyncRLConfig
    rollout_recovery: RolloutRecoveryConfig = Field(
        default_factory=RolloutRecoveryConfig
    )
    rollout_checkpointing: RolloutCheckpointConfig = Field(
        default_factory=RolloutCheckpointConfig
    )
    on_policy_distillation: Optional[OnPolicyDistillationConfig] = None
    telemetry: Optional[TelemetryConfig] = None
    token_capture: TokenCaptureConfig = Field(default_factory=TokenCaptureConfig)

    @model_validator(mode="after")
    def validate_algorithm_block(self) -> "MasterConfig":
        # Both are Optional so a PPO run can omit `grpo`; without this the
        # entrypoint dereferences the absent block before validation runs.
        if self.grpo is not None and self.ppo is not None:
            raise ValueError(
                "Only one algorithm block can be set, either `grpo` or `ppo`."
            )
        if self.grpo is None and self.ppo is None:
            raise ValueError(
                "At least one algorithm block must be set, either `grpo` or `ppo`."
            )
        return self


def validate_forest_objective(
    algo_cfg: GRPOConfig | PPOConfig, loss: ClippedPGLossConfig
) -> None:
    """Keep the initial Forest objective identical at startup and before fanout.

    GRPO uses one advantage per logical rollout; PPO runs GAE per physical row.
    """
    is_ppo = isinstance(algo_cfg, PPOConfig)
    section = "ppo" if is_ppo else "grpo"
    unsupported = {
        f"{section}.adv_estimator.name": algo_cfg.adv_estimator.name
        != ("gae" if is_ppo else "grpo"),
        "loss_fn.normalization": loss.resolved_normalization != "global_token_mean",
        "loss_fn.sequence_level_importance_ratios": loss.sequence_level_importance_ratios,
        "loss_fn.truncated_importance_sampling_type": loss.truncated_importance_sampling_type
        == "seq-mask-tis",
        "loss_fn.use_kl_in_reward": loss.use_kl_in_reward,
        "loss_fn.positive_example_nll_weight": loss.positive_example_nll_weight != 0,
        # The loss filters physical rows; forest training masks whole owners.
        "loss_fn.seq_logprob_error_in_loss": loss.seq_logprob_error_in_loss,
        f"{section}.use_dynamic_sampling": algo_cfg.use_dynamic_sampling,
        f"{section}.reward_shaping.enabled": algo_cfg.reward_shaping.enabled,
        f"{section}.invalid_tool_call_advantage": algo_cfg.invalid_tool_call_advantage
        is not None,
        f"{section}.malformed_thinking_advantage": algo_cfg.malformed_thinking_advantage
        is not None,
    }
    if not is_ppo:
        # PPOConfig has no GPU advantage option.
        unsupported["grpo.calculate_advantages_on_gpu"] = bool(
            algo_cfg.calculate_advantages_on_gpu
        )
    bad = [name for name, enabled in unsupported.items() if enabled]
    if bad:
        raise ValueError(
            "Forest training (token_capture.forest.enabled) requires token-level "
            f"GRPO or PPO with GAE; unsupported settings: {', '.join(bad)}"
        )


def grpo_policy_minibatches(master_config: MasterConfig) -> int:
    """Number of policy optimizer minibatches per RL step for GRPO (>= 1)."""
    if is_ppo_run(master_config):
        return 1
    algo_cfg = algo_config(master_config)
    rl_step_samples = (
        algo_cfg.num_prompts_per_step * algo_cfg.num_generations_per_prompt
    )
    train_global_batch_size = master_config.policy["train_global_batch_size"]
    if (
        train_global_batch_size > 0
        and rl_step_samples > train_global_batch_size
        and rl_step_samples % train_global_batch_size == 0
    ):
        return rl_step_samples // train_global_batch_size
    return 1


def logprob_passes_required(
    master_config: MasterConfig, algo_cfg: GRPOConfig | PPOConfig
) -> tuple[bool, bool]:
    """Return policy/reference forward requirements for both setup and execution."""
    return (
        not skips_policy_logprob_pass(
            master_config.loss_fn, algo_cfg.seq_logprob_error_threshold
        ),
        bool(
            master_config.loss_fn.reference_policy_kl_penalty > 0
            and not algo_cfg.skip_reference_policy_logprobs_calculation
        ),
    )


def _forest_consumer_row_multiple(
    config: PolicyConfig | ValueConfig, *, dp_size: int, logprobs_required: bool
) -> int:
    """Row divisibility for one fixed or packed Megatron consumer.

    Packed consumers form their own bins and only need complete DP shards.
    Non-interleaved PP admits any positive microbatch count; interleaved PP
    and dynamic batching require separate qualification.
    """
    if (
        not config["megatron_cfg"]["enabled"]
        or config["dynamic_batching"]["enabled"]
        or config["megatron_cfg"].get("virtual_pipeline_model_parallel_size")
        is not None
    ):
        raise ValueError(
            "Forest execution padding requires fixed or packed, non-interleaved Megatron"
        )
    if config["sequence_packing"]["enabled"]:
        if type(dp_size) is not int or dp_size < 1:
            raise ValueError("Forest consumer DP size must be a positive integer")
        return dp_size
    sizes = [config["train_micro_batch_size"]]
    if logprobs_required:
        sizes.append(config["logprob_batch_size"])
    if any(type(size) is not int or size < 1 for size in [dp_size, *sizes]):
        raise ValueError(
            "Forest consumer DP and microbatch sizes must be positive integers"
        )
    return dp_size * math.lcm(*sizes)


def forest_execution_row_multiple(
    master_config: MasterConfig,
    algo_cfg: GRPOConfig | PPOConfig,
    *,
    policy_dp: int,
    value_dp: Optional[int] = None,
) -> int:
    """Forest batch rows must split evenly for the policy and any PPO critic.

    Policy and reference forwards share the policy mesh and logprob MBS. A PPO
    critic is a second consumer on its own mesh; its value forward uses
    ``logprob_batch_size`` when set.

    Args:
        master_config: Run config holding the policy and, on PPO, the critic.
        algo_cfg: Active GRPO or PPO block, which decides the logprob passes.
        policy_dp: Data-parallel size of the policy.
        value_dp: Data-parallel size of the critic; required on a PPO run.

    Returns:
        The least common multiple of the policy's and the critic's row multiples.
    """
    multiple = _forest_consumer_row_multiple(
        master_config.policy,
        dp_size=policy_dp,
        logprobs_required=any(logprob_passes_required(master_config, algo_cfg)),
    )
    if not is_ppo_run(master_config):
        return multiple
    if value_dp is None:
        raise ValueError("a PPO run needs the critic DP size for Forest row sizing")
    value_config = cast(ValueConfig, master_config.value)
    return math.lcm(
        multiple,
        _forest_consumer_row_multiple(
            value_config,
            dp_size=value_dp,
            logprobs_required="logprob_batch_size" in value_config,
        ),
    )


def is_ppo_run(master_config: MasterConfig) -> bool:
    """Whether this SingleController run trains a PPO critic alongside the policy.

    Single source of truth for the flag: setup reads it to decide whether to
    build the value model, and the controller reads it to decide whether the
    train pump runs the critic stages. ``model_construct`` skips defaults, so
    the attribute can genuinely be missing on a hand-built config.
    """
    return getattr(master_config, "ppo", None) is not None


def rollout_snapshots_enabled(master_config: MasterConfig) -> bool:
    """Whether the run saves and restores rollout snapshots.

    Periodic snapshots turn them on, and so does turn-level recovery, whose
    environment state only a rollout snapshot holds.
    """
    return (
        master_config.rollout_checkpointing.snapshot_attempt_interval_s is not None
        or master_config.rollout_recovery.turn_checkpointing_enabled
    )


def dedicated_value_enabled(master_config: MasterConfig) -> bool:
    value_config = getattr(master_config, "value", None)
    return bool(value_config and value_config.get("dedicated"))


def algo_config(master_config: MasterConfig) -> GRPOConfig | PPOConfig:
    """The active algorithm block: ``ppo`` on a PPO run, else ``grpo``.

    Exactly one of the two is set; MasterConfig.validate_algorithm_block checks
    that at construction.
    """
    if is_ppo_run(master_config):
        return master_config.ppo  # type: ignore
    return master_config.grpo  # type: ignore


def validate_sampler_buffer_capacity(
    async_config: AsyncRLConfig,
    *,
    required_capacity: Optional[int],
    sampler_name: str,
) -> None:
    """Validate that backpressure cannot deadlock the selected sampler."""
    if (
        required_capacity is not None
        and async_config.max_buffered_rollouts < required_capacity
    ):
        raise ValueError(
            f"max_buffered_rollouts ({async_config.max_buffered_rollouts}) is below "
            f"the {sampler_name} sampler's required capacity "
            f"({required_capacity}); the rollout pump would deadlock waiting for "
            f"buffer slots."
        )


def validate_queue_recycle_concurrency(
    *, max_inflight_prompts: int, num_prompts_per_step: int, max_staleness_versions: int
) -> None:
    """Check the in-flight prompt limit against one staleness window of training."""
    window_groups = num_prompts_per_step * max_staleness_versions
    excess_fraction = (max_inflight_prompts - window_groups) / max_inflight_prompts
    if excess_fraction <= _QUEUE_RECYCLE_EXCESS_WARN_FRACTION:
        return

    message = (
        f"queue_recycle: {excess_fraction:.1%} of max_inflight_prompts={max_inflight_prompts} "
        f"falls outside the {window_groups}-group training window "
        f"({num_prompts_per_step} prompts per step × {max_staleness_versions} versions). "
        "Lower max_inflight_prompts or raise max_staleness_versions."
    )
    if excess_fraction > _QUEUE_RECYCLE_EXCESS_ERROR_FRACTION:
        raise ValueError(message)
    warnings.warn(message, stacklevel=2)


def _validate_opd_full_config(
    master_config: MasterConfig, opd_config: OnPolicyDistillationConfig
) -> None:
    """Validate the full-vocabulary MOPD block against the rest of the run.

    Args:
        master_config: Full SingleController config, already known to have OPD on.
        opd_config: The resolved ``on_policy_distillation`` block.

    Raises:
        ValueError: If ``opd_full`` is enabled with an unsupported backend, an
            incompatible logprob path, a fused packing path that never reaches
            the opd_full branch, or a sampling temperature the hidden-state
            payload cannot honor.
    """
    full_cfg = opd_module.get_opd_full_config(master_config)
    if full_cfg is None:
        return

    policy_config = master_config.policy
    if not policy_config.get("megatron_cfg", {}).get("enabled", False):
        raise ValueError(
            "on_policy_distillation.full requires the Megatron backend: the "
            "teacher payload and the distributed reverse-KL kernels both run on "
            "the vocabulary-parallel logit path."
        )
    # Narrowed by the check above: megatron_cfg.enabled true means this is a
    # MegatronConfig, so its parallelism fields can be read directly.
    megatron_cfg = cast(MegatronConfig, policy_config["megatron_cfg"])
    if megatron_cfg.get("use_fused_linear_logprobs", False):
        raise ValueError(
            "on_policy_distillation.full is incompatible with "
            "megatron_cfg.use_fused_linear_logprobs: the fused forward bypasses "
            "output_layer, so the teacher hidden-state hook never fires and the "
            "student never exposes full-vocabulary logits."
        )

    sequence_packing_config = policy_config.get("sequence_packing", {})
    if sequence_packing_config.get("enabled", False) and sequence_packing_config.get(
        "fuse_loss", False
    ):
        raise ValueError(
            "on_policy_distillation.full is incompatible with "
            "policy.sequence_packing.fuse_loss: the fused packing path routes "
            "through prepare_packed_loss_input, which only supports "
            "LossInputType.LOGPROB and never reaches the opd_full branch. "
            "Without this check the run fails inside the first training forward, "
            "after the whole cluster and every teacher have already come up. "
            "Set sequence_packing.fuse_loss=false."
        )

    generation_config = policy_config.get("generation")
    temperature = 1.0 if generation_config is None else generation_config["temperature"]
    if full_cfg.teacher_payload == "hidden_states" and temperature != 1.0:
        raise ValueError(
            "on_policy_distillation.full.teacher_payload='hidden_states' does not "
            f"support policy.generation.temperature != 1.0 (got {temperature}). "
            "Temperature scaling divides the training logits in place, but the "
            "capture hook reads output_layer's input, which is upstream of that "
            "division -- so the student would be scaled while the teacher logits "
            "reconstructed from its hidden states would not, silently optimizing a "
            "mismatched objective. Use teacher_payload='logits', where both sides "
            "come from the same scaled tensor."
        )

    if generation_config is not None and need_top_k_or_top_p_filtering(
        TrainingSamplingParams(
            top_k=generation_config["top_k"], top_p=generation_config["top_p"]
        )
    ):
        warnings.warn(
            "on_policy_distillation.full does not apply top-k/top-p filtering "
            "to policy logprobs or the full-vocabulary KL. "
            "policy.generation.top_k/top_p are still applied during rollout.",
            stacklevel=2,
        )

    if full_cfg.teacher_payload == "logits":
        # The logits payload is vocab_size wide, so a production-scale run would
        # move tens of GB per teacher batch. Advisory, not an error: a small
        # vocabulary or a short-sequence cross-check is a legitimate use.
        print(
            "  ! on_policy_distillation.full.teacher_payload='logits' transports "
            "the full vocabulary per token. This is a numerical-reference path; "
            "prefer 'hidden_states' for production runs.",
            flush=True,
        )


def _validate_failure_settings(
    async_config: AsyncRLConfig,
    num_prompts_per_step: int,
) -> None:
    """Check rollout_failure settings that cannot do what they were set for.

    ``RolloutFailureConfig._check_consistent`` rejects the two combinations that make
    ``on_dropped_prompt="replace"`` unable to ever produce a replacement. These are the
    combinations it cannot see, because each depends on a field outside that block.

    Most checks warn rather than raise: strict full batches, per-experiment sampler
    overrides, and deep spare pools can be intentional. A nonzero drop budget
    requires a boolean class declaration of the sampler's single-weight requirement
    and rejects policies that need a complete single-weight batch.
    """
    failure_config = async_config.rollout_failure
    drop_budget = (
        failure_config.max_skipped_prompts
        + failure_config.max_consecutive_dropped_prompts
    )
    floor = math.ceil(num_prompts_per_step * failure_config.min_step_batch_fraction)
    # Only samplers that charge a drop to a step get the floor warning below.
    sampler_name = async_config.sampler.name
    sampler_charges_drops_to_steps = sampler_name in (
        "in_order",
        "ready_first",
        "weight_fifo",
    )

    # Replacements may use newer weights, leaving the original weight bucket short.
    if drop_budget and sampler_requires_single_weight_batch(async_config.sampler):
        raise ValueError(
            f"async_rl.sampler.name={sampler_name!r} cannot honour the drop budget "
            f"(max_skipped_prompts={failure_config.max_skipped_prompts}, "
            f"max_consecutive_dropped_prompts="
            f"{failure_config.max_consecutive_dropped_prompts}): it builds each step "
            "only from groups generated under one weight version, so a lost group can "
            "be neither reliably replaced (its replacement is dispatched later, and "
            "lands in a newer weight's bucket unless the trainer has not moved since) "
            "nor charged to a step, and the step waits on a group no one is "
            "generating. Set async_rl.sampler.name to 'in_order' or "
            "'ready_first', or set both budgets to 0 to end the run on the first "
            "dropped prompt instead."
        )

    if (
        sampler_charges_drops_to_steps
        and drop_budget
        and floor >= num_prompts_per_step
        and failure_config.on_dropped_prompt == "shrink"
    ):
        warnings.warn(
            f"async_rl.rollout_failure.min_step_batch_fraction="
            f"{failure_config.min_step_batch_fraction} gives a floor of {floor} of "
            f"num_prompts_per_step={num_prompts_per_step}, so no prompt may be "
            f"dropped -- but max_skipped_prompts="
            f"{failure_config.max_skipped_prompts} / max_consecutive_dropped_prompts="
            f"{failure_config.max_consecutive_dropped_prompts} permit drops, and the "
            "first one will fail the run mid-training rather than shrinking the step. "
            "Lower min_step_batch_fraction to buy the tolerance the budgets promise, "
            "or set on_dropped_prompt='replace' to hold the batch size instead.",
            stacklevel=2,
        )

    if (
        failure_config.on_dropped_prompt == "replace"
        and not sampler_uses_pooled_replacements(async_config.sampler)
    ):
        warnings.warn(
            "async_rl.rollout_failure.on_dropped_prompt='replace' does nothing "
            "with this sampler: it does not use a spare pool. "
            "replaced_prompt_groups will stay at 0 whether or not anything failed.",
            stacklevel=2,
        )

    if (
        failure_config.on_dropped_prompt == "replace"
        and failure_config.replacement_reserve_prompts > num_prompts_per_step
    ):
        warnings.warn(
            f"async_rl.rollout_failure.replacement_reserve_prompts="
            f"{failure_config.replacement_reserve_prompts} exceeds "
            f"num_prompts_per_step={num_prompts_per_step}. The pool is refilled "
            "by diverting one whole dataloader batch, so a mark above one batch "
            "diverts several in a row before any is admitted -- and diverting happens "
            "before admit(), outside the sampler gate and the buffer-capacity valve, "
            "so nothing is dispatched while the pool fills.",
            stacklevel=2,
        )


def _validate_privileged_value(master_config: MasterConfig) -> None:
    """Check the critic can hold the privileged sequences."""
    value_cfg = master_config.value
    if value_cfg is None:
        return
    privilege_cfg = value_cfg.get("privileged_value")
    if not isinstance(privilege_cfg, PrivilegedValueConfig):
        return
    ppo_config = master_config.ppo
    assert ppo_config is not None  # a value block implies the PPO path
    if ppo_config.value_training_mode != "whole_batch":
        raise ValueError(
            "value.privileged_value requires ppo.value_training_mode="
            "whole_batch: the split value-training path does not splice the "
            "reference block, so the critic would train blind."
        )
    builder = get_method(privilege_cfg.prefix_builder_fqn)
    validate_kwargs = getattr(
        sys.modules[builder.__module__], "validate_prefix_builder_kwargs", None
    )
    if validate_kwargs is not None:
        validate_kwargs(privilege_cfg.prefix_builder_kwargs)
    needed = master_config.policy["max_total_sequence_length"] + (
        privilege_budget_tokens(privilege_cfg)
    )
    budgets = {
        "value.max_total_sequence_length": value_cfg["max_total_sequence_length"]
    }
    for batching in ("sequence_packing", "dynamic_batching"):
        batching_cfg = cast(Optional[Mapping[str, Any]], value_cfg.get(batching))
        if batching_cfg is not None and batching_cfg["enabled"]:
            for key in ("train_mb_tokens", "logprob_mb_tokens"):
                budgets[f"value.{batching}.{key}"] = batching_cfg[key]
    too_small = {name: size for name, size in budgets.items() if size < needed}
    if too_small:
        raise ValueError(
            "value.privileged_value prefixes every critic row with up to "
            f"{privilege_budget_tokens(privilege_cfg)} tokens, so the critic needs "
            f"policy.max_total_sequence_length + that = {needed} tokens, but "
            f"{too_small} is smaller."
        )


def _vlm_architecture_signature(
    model_name: str, hf_config_overrides: Mapping[str, Any] | None
) -> tuple[Any, ...]:
    """Return the VLM structure that determines packed-media compatibility."""
    from transformers import AutoConfig

    config = AutoConfig.from_pretrained(
        model_name,
        trust_remote_code=True,
        **dict(hf_config_overrides or {}),
    )
    get_text_config = getattr(config, "get_text_config", None)
    text_config = get_text_config() if callable(get_text_config) else None
    vision_config = getattr(config, "vision_config", None)
    media_token_fields = (
        "image_token_id",
        "video_token_id",
        "vision_start_token_id",
        "vision_end_token_id",
    )
    return (
        getattr(config, "model_type", None),
        tuple(getattr(config, "architectures", None) or ()),
        getattr(text_config, "model_type", None),
        getattr(vision_config, "model_type", None),
        tuple((name, getattr(config, name, None)) for name in media_token_fields),
    )


def _vlm_tokenizer_signature(
    tokenizer_config: Mapping[str, Any], fallback_name: str
) -> tuple[Any, ...]:
    """Fingerprint the token-to-id contract consumed by the critic."""
    import hashlib

    from transformers import AutoTokenizer

    tokenizer_name = tokenizer_config.get("name") or fallback_name
    tokenizer = AutoTokenizer.from_pretrained(
        tokenizer_name,
        trust_remote_code=True,
        **dict(tokenizer_config.get("tokenizer_kwargs") or {}),
    )
    vocab = tokenizer.get_vocab()
    digest = hashlib.sha256()
    for token, token_id in sorted(vocab.items()):
        token_bytes = token.encode("utf-8", errors="surrogatepass")
        digest.update(len(token_bytes).to_bytes(8, "big"))
        digest.update(token_bytes)
        digest.update(int(token_id).to_bytes(8, "big", signed=True))
    special_token_ids = tuple(
        getattr(tokenizer, f"{name}_token_id", None)
        for name in ("bos", "eos", "pad", "unk", "sep", "cls", "mask")
    )
    return len(vocab), digest.hexdigest(), special_token_ids


def _validate_vlm_critic_compatibility(
    policy_config: Mapping[str, Any], value_config: Mapping[str, Any]
) -> None:
    """Allow distinct checkpoints only when their media and token contracts match."""
    policy_model_name = policy_config.get("model_name")
    value_model_name = value_config.get("model_name")
    if not policy_model_name or not value_model_name:
        raise ValueError(
            "Multimodal PPO requires model_name for both the policy and critic."
        )

    policy_hf_overrides = policy_config.get("hf_config_overrides") or {}
    value_hf_overrides = value_config.get("hf_config_overrides") or {}
    if (
        policy_model_name != value_model_name
        or policy_hf_overrides != value_hf_overrides
    ) and _vlm_architecture_signature(
        policy_model_name, policy_hf_overrides
    ) != _vlm_architecture_signature(value_model_name, value_hf_overrides):
        raise ValueError(
            "Multimodal PPO requires compatible policy and critic VLM "
            f"architectures; got {policy_model_name!r} and {value_model_name!r}."
        )

    policy_tokenizer_config = policy_config.get("tokenizer") or {}
    value_tokenizer_config = value_config.get("tokenizer") or {}
    policy_tokenizer_name = policy_tokenizer_config.get("name") or policy_model_name
    value_tokenizer_name = value_tokenizer_config.get("name") or value_model_name
    if (
        policy_tokenizer_name != value_tokenizer_name
        or (policy_tokenizer_config.get("tokenizer_kwargs") or {})
        != (value_tokenizer_config.get("tokenizer_kwargs") or {})
    ) and _vlm_tokenizer_signature(
        policy_tokenizer_config, policy_model_name
    ) != _vlm_tokenizer_signature(value_tokenizer_config, value_model_name):
        raise ValueError(
            "Multimodal PPO requires compatible policy and critic tokenizers; "
            f"got {policy_tokenizer_name!r} and {value_tokenizer_name!r}."
        )


def _validate_algo_settings(master_config: MasterConfig) -> None:
    """Reject algorithm blocks the SingleController path cannot honour.

    Both directions on the critic: one the PPO path needs and does not have, and
    one a GRPO run carries and would never build, plus sampling and length-penalty
    settings the SC path does not implement.
    """
    algo_cfg = algo_config(master_config)

    # None means no epoch bound. SC has no -1 convention though: the rollout pump
    # gates on _current_epoch < max_num_epochs, so <= 0 trains nothing and exits 0.
    if algo_cfg.max_num_epochs is not None and algo_cfg.max_num_epochs <= 0:
        raise ValueError(
            f"max_num_epochs={algo_cfg.max_num_epochs} trains zero steps on the "
            "SingleController path, which does not use the -1 convention that v1 "
            "async PPO requires. Set a positive max_num_epochs and bound the run "
            "with max_num_steps."
        )

    # The SC dataloader batches num_prompts_per_step directly, so nothing over-generates.
    if algo_cfg.batch_multiplier != 1.0:
        raise ValueError(
            f"batch_multiplier={algo_cfg.batch_multiplier} has no effect on the "
            "SingleController path: the dataloader batches num_prompts_per_step "
            "directly, so nothing over-generates. Set it to 1."
        )

    if (
        master_config.grpo is not None
        and master_config.grpo.length_penalty is not None
        and not should_use_nemo_gym(master_config)
    ):
        raise ValueError(
            "grpo.length_penalty requires env.should_use_nemo_gym=true on SingleController"
        )

    reject_turn_priority_without_nemo_gym(master_config)

    if (
        master_config.grpo is not None
        and master_config.grpo.agent_overrides is not None
        and not master_config.token_capture.enabled
    ):
        raise ValueError(
            "grpo.agent_overrides requires token_capture.enabled=true on "
            "SingleController: only the token-capture finalizer tags rows with "
            "their attribution key, so without it every row keeps the run-wide "
            "settings"
        )

    # An enabled one here describes shaping this run does not do. length_penalty is
    # implemented for GRPO, so it only appears here for PPO; overlong_filtering is
    # applied in the advantage stage from the raw completion flags in the TransferQueue.
    unsupported = [
        name
        for name, enabled in (
            (
                "ppo.length_penalty",
                master_config.ppo is not None
                and getattr(algo_cfg, "length_penalty", None) is not None,
            ),
        )
        if enabled
    ]
    if unsupported:
        names = ", ".join(unsupported)
        raise NotImplementedError(
            f"{names} not supported for PPO on the SingleController path -- the "
            "run would silently skip the shaping. Disable them. GRPO supports "
            "grpo.length_penalty."
        )

    if algo_cfg.adv_estimator.name == "gdpo" and master_config.token_capture.enabled:
        raise NotImplementedError(
            "GDPO requires per-component rewards, which token capture does not "
            "preserve. Set token_capture.enabled=false to use GDPO."
        )

    if (
        algo_cfg.adv_estimator.name == "gdpo"
        and master_config.loss_fn.use_kl_in_reward
        and master_config.loss_fn.reference_policy_kl_penalty > 0
    ):
        raise NotImplementedError(
            "GDPO does not apply KL to reward. Set loss_fn.use_kl_in_reward=false "
            "to apply the reference-policy KL penalty in the loss."
        )

    if algo_cfg.adv_estimator.name == "gdpo" and algo_cfg.reward_shaping.enabled:
        raise NotImplementedError(
            "grpo.reward_shaping adjusts only the scalar reward, which GDPO does "
            "not read -- the run would silently skip the shaping. Set "
            "grpo.reward_shaping.enabled=false to use GDPO."
        )

    if (
        algo_cfg.adv_estimator.name == "gdpo"
        and getattr(algo_cfg, "length_penalty", None) is not None
    ):
        raise NotImplementedError(
            "grpo.length_penalty adjusts only the scalar reward, which GDPO does "
            "not read -- the run would silently skip the penalty. Remove "
            "grpo.length_penalty to use GDPO."
        )

    if algo_cfg.adv_estimator.name == "gdpo" and any(
        getattr(master_config.reward_penalties, flag) for flag in _REWARD_PENALTY_FLAGS
    ):
        raise NotImplementedError(
            "reward_penalties zero only the scalar reward, which GDPO does not "
            "read -- the run would silently skip the penalties. Disable every "
            "reward_penalties.penalize_* flag to use GDPO."
        )

    if algo_cfg.adv_estimator.name == "gdpo" and effort_shaping_enabled(
        get_effort_config(master_config.env)
    ):
        raise NotImplementedError(
            "env.nemo_gym.effort_levels adjusts only the scalar reward, which "
            "GDPO does not read -- the run would silently skip the shaping. "
            "Remove env.nemo_gym.effort_levels to use GDPO."
        )

    async_config = master_config.async_rl
    generation_config = master_config.policy["generation"]
    if generation_config["colocated"]["enabled"]:
        if generation_config["backend"] != "megatron":
            raise ValueError(
                "The SingleController path requires policy.generation.colocated.enabled=false "
                f"for the {generation_config['backend']!r} backend: SC drives rollout via "
                "RolloutManager.generate_and_push, which is only supported on the disaggregated "
                "async engine. Colocated generation is supported only with backend='megatron'."
            )
        if async_config.min_groups_for_streaming_train != algo_cfg.num_prompts_per_step:
            raise ValueError(
                "colocated megatron generation requires async_rl.min_groups_for_streaming_train "
                f"({async_config.min_groups_for_streaming_train}) == "
                f"num_prompts_per_step ({algo_cfg.num_prompts_per_step})."
            )

    # Capacity is sized from the peak window whatever the algorithm, so an inert
    # setting still costs buffer and fails setup naming the wrong cause.
    if (
        getattr(async_config.sampler, "warmup_lookahead_versions", None) is not None
        and getattr(algo_cfg, "policy_training_start_step", 0) == 0
    ):
        if is_ppo_run(master_config):
            raise ValueError(
                "async_rl.sampler.warmup_lookahead_versions requires "
                "ppo.policy_training_start_step > 0; without critic warmup there is "
                "no frozen-policy window to widen."
            )
        raise ValueError(
            "async_rl.sampler.warmup_lookahead_versions is a PPO critic-warmup knob "
            "and this run has no `ppo` block, so nothing ever widens the window -- "
            "but max_buffered_rollouts is still validated against the wider one. "
            "Remove it, or add a `ppo` block with policy_training_start_step > 0."
        )

    # Dynamic sampling uses a replacement budget separate from rollout failures.
    if algo_cfg.use_dynamic_sampling:
        # Zero within-group reward variance does not imply zero PPO advantage.
        if is_ppo_run(master_config):
            raise ValueError(
                "ppo.use_dynamic_sampling must be false: zero within-group reward "
                "variance does not imply zero PPO advantage. This filtering rule "
                "is GRPO-only."
            )
        # Reached only for GRPO (PPO is rejected above); name the key accordingly.
        algo_prefix = "grpo"
        if sampler_requires_single_weight_batch(async_config.sampler):
            raise ValueError(
                "grpo.use_dynamic_sampling cannot be combined with "
                f"async_rl.sampler.name={async_config.sampler.name!r}: the resolved sampler "
                "requires a complete batch from one weight version. Replacements can carry a newer "
                "weight version and leave the oldest bucket permanently short. "
                "Use 'in_order', 'ready_first', or 'windowed'."
            )
        grpo_cfg = cast(GRPOConfig, algo_cfg)
        if grpo_cfg.adv_estimator.name != "grpo":
            raise ValueError(
                "grpo.use_dynamic_sampling requires grpo.adv_estimator.name='grpo': "
                "constant rewards do not imply zero advantage for other estimators."
            )
        for key in ("invalid_tool_call_advantage", "malformed_thinking_advantage"):
            if getattr(grpo_cfg, key) not in (None, 0):
                raise ValueError(
                    f"grpo.use_dynamic_sampling requires grpo.{key} to be 0 or null: "
                    "nonzero message-level overrides can train constant-reward groups."
                )
        if grpo_cfg.dynamic_sampling_max_gen_batches < 1:
            raise ValueError(
                f"{algo_prefix}.dynamic_sampling_max_gen_batches must be >= 1 when "
                f"{algo_prefix}.use_dynamic_sampling is set (got "
                f"{grpo_cfg.dynamic_sampling_max_gen_batches}): a step needs at least "
                "the batch it was admitted with."
            )
        if algo_cfg.num_generations_per_prompt < 2:
            raise ValueError(
                f"{algo_prefix}.use_dynamic_sampling requires "
                "num_generations_per_prompt >= 2: a single generation has no "
                "within-group spread, so every group would be filtered "
                f"(got {algo_cfg.num_generations_per_prompt})."
            )

    estimator = create_advantage_estimator(
        algo_cfg.adv_estimator, master_config.loss_fn
    )
    if (
        estimator.requires_global_batch
        and async_config.min_groups_for_streaming_train < algo_cfg.num_prompts_per_step
    ):
        algo_prefix = "ppo" if is_ppo_run(master_config) else "grpo"
        raise ValueError(
            f"{algo_prefix}.adv_estimator.name={algo_cfg.adv_estimator.name!r} "
            "requires the whole step's batch with its current settings "
            "(gdpo and reinforce_plus_plus always; gae and raw_reward with "
            "normalize_advantages=true; opd with subtract_global_baseline=true). "
            "Set async_rl.min_groups_for_streaming_train "
            f"({async_config.min_groups_for_streaming_train}) == "
            f"{algo_prefix}.num_prompts_per_step ({algo_cfg.num_prompts_per_step}). "
            "To stream with gae/raw_reward, set normalize_advantages=false; "
            "for PPO, also set ppo.masked_reward_policy=exclude; "
            "with opd, set subtract_global_baseline=false."
        )

    if not is_ppo_run(master_config):
        # A value block without `ppo` is inert -- nothing builds the critic --
        # and a config carrying one is asking for PPO by every reading except
        # the one the code uses. Say so rather than training GRPO silently.
        for name in ("value", "value_loss_fn"):
            if getattr(master_config, name, None) is not None:
                raise ValueError(
                    f"{name} is set but the `ppo` block is absent, so this run "
                    "trains GRPO and the value model would never be built. Add a "
                    f"`ppo` block, or remove `{name}`."
                )
        return

    algo_cfg = cast(PPOConfig, algo_cfg)
    for name in ("value", "value_loss_fn"):
        if getattr(master_config, name, None) is None:
            raise ValueError(
                f"the `ppo` block selects the PPO path, which needs `{name}`. "
                "See examples/configs/ppo_math_1B_megatron_single_controller.yaml."
            )

    value_config = master_config.value
    assert value_config is not None
    if master_config.policy.get("is_vlm", False):
        _validate_vlm_critic_compatibility(master_config.policy, value_config)

    # Only megatron_value_worker mixes in TQWorkerMixin; TQValue fans out
    # setup_data_plane unconditionally, so an Automodel critic dies in Ray with the
    # model already on GPU. ppo_math_1B.yaml ships automodel_cfg.enabled=true.
    value_megatron_cfg = value_config.get("megatron_cfg", {})
    if not value_megatron_cfg.get("enabled"):
        raise ValueError(
            "PPO on the SingleController path requires a Megatron critic "
            "(value.megatron_cfg.enabled=true). The Automodel value worker does not "
            "carry TQWorkerMixin, so it has no data-plane setup to call (#2625)."
        )

    policy_megatron_cfg = master_config.policy.get("megatron_cfg")
    if async_config.min_groups_for_streaming_train < algo_cfg.num_prompts_per_step:
        # Policy chunks accumulate into one optimizer update; critic epochs
        # still consume the complete batch after the final policy chunk.
        if algo_cfg.ppo_epochs != 1:
            raise ValueError(
                "Streaming PPO requires ppo.ppo_epochs=1 when "
                "async_rl.min_groups_for_streaming_train < ppo.num_prompts_per_step. "
                f"Got ppo.ppo_epochs={algo_cfg.ppo_epochs}. Use a full-batch chunk "
                "to run multiple policy epochs."
            )
        if not policy_megatron_cfg or not policy_megatron_cfg.get("enabled"):
            raise ValueError(
                "Streaming PPO requires a Megatron policy "
                "(policy.megatron_cfg.enabled=true) to preserve accumulated "
                "gradients across policy/value model switches."
            )
        policy_megatron_cfg = cast(MegatronConfig, policy_megatron_cfg)
        ddp_config = policy_megatron_cfg.get("distributed_data_parallel_config")
        if ddp_config is not None and (
            ddp_config.get("use_custom_fsdp") or ddp_config.get("use_megatron_fsdp")
        ):
            raise ValueError(
                "Streaming PPO requires classic Megatron DDP; policy gradient "
                "offload during an open step does not support Megatron FSDP."
            )
        fp8_config = policy_megatron_cfg.get("fp8_cfg")
        if (
            fp8_config is not None
            and fp8_config.get("enabled")
            and fp8_config.get("fp8_param")
            and fp8_config.get("fp8_recipe") == "mxfp8"
            and policy_megatron_cfg["optimizer"]["use_distributed_optimizer"]
        ):
            raise ValueError(
                "Streaming PPO does not support MXFP8 parameters with "
                "the distributed optimizer: parameters and accumulated gradients "
                "share storage even when overlap_param_gather=false. Disable "
                "policy.megatron_cfg.fp8_cfg.fp8_param or use full-batch PPO."
            )

    # A forced ratio equals the true one only on the first optimizer step taken
    # on a batch; later epochs would train without any trust region.
    if master_config.loss_fn.force_on_policy_ratio and algo_cfg.ppo_epochs != 1:
        raise ValueError(
            "loss_fn.force_on_policy_ratio=true requires ppo.ppo_epochs=1, got "
            f"ppo.ppo_epochs={algo_cfg.ppo_epochs}. Set "
            "loss_fn.force_on_policy_ratio=false to run multiple policy epochs."
        )

    failure_config = async_config.rollout_failure
    drop_budget = (
        failure_config.max_skipped_prompts
        + failure_config.max_consecutive_dropped_prompts
    )
    # Forest critics train on the step's actual rows (gbs = its row count), so a
    # short step is fine there.
    if drop_budget > 0 and not master_config.token_capture.forest.enabled:
        raise ValueError(
            "PPO on the SingleController path without Forest training requires "
            "async_rl.rollout_failure.max_skipped_prompts=0 and "
            "max_consecutive_dropped_prompts=0, but they sum to "
            f"{drop_budget}. A drop shortens the step, but the critic split API "
            "requires each epoch to contain exactly value.train_global_batch_size "
            "samples, whether replayed as chunks or one full batch. "
            "Shortened PPO steps are not supported yet."
        )

    value_resources = master_config.value.get("resources")  # type: ignore
    if dedicated_value_enabled(master_config):
        if not policy_megatron_cfg or not policy_megatron_cfg.get("enabled"):
            raise ValueError(
                "value.dedicated=true requires policy.megatron_cfg.enabled=true"
            )
        generation_config = master_config.policy["generation"]
        if generation_config["colocated"]["enabled"]:
            raise ValueError("value.dedicated=true requires non-colocated generation")
        value_nodes = value_resources.num_nodes if value_resources is not None else None
        if value_nodes is None or value_nodes < 1:
            raise ValueError(
                "value.dedicated=true requires value.resources.num_nodes >= 1"
            )
        cluster_gpus = master_config.cluster.gpus_per_node
        inference_resources = generation_config["colocated"]["resources"]
        if inference_resources["gpus_per_node"] != cluster_gpus:
            raise ValueError(
                "value.dedicated=true requires generation to use full nodes"
            )
        inference_nodes = inference_resources["num_nodes"] or 1
        if master_config.cluster.num_nodes - value_nodes - inference_nodes < 1:
            raise ValueError(
                "cluster.num_nodes must leave at least one full policy node after "
                "reserving generation and dedicated value nodes"
            )
    if (
        getattr(algo_cfg, "policy_training_start_step", 0) > 0
        and master_config.checkpointing.enabled
        and master_config.checkpointing.save_optimizer
        and policy_megatron_cfg is not None
        and policy_megatron_cfg.get("enabled")
        and cast(MegatronConfig, policy_megatron_cfg)
        .get("checkpoint", {})
        .get("ckpt_assume_constant_structure")
    ):
        raise ValueError(
            "policy.megatron_cfg.checkpoint.ckpt_assume_constant_structure=true "
            "is incompatible with PPO critic warmup when optimizer checkpointing "
            "is enabled. Set ckpt_assume_constant_structure=false, "
            "ppo.policy_training_start_step=0, or checkpointing.save_optimizer=false."
        )

    _validate_privileged_value(master_config)

    sampler_name = async_config.sampler.name
    if sampler_name not in ("in_order", "ready_first"):
        raise ValueError(
            "PPO on the SingleController path only supports "
            f"async_rl.sampler.name in ('in_order', 'ready_first'), but got '{sampler_name}'. "
            "Other samplers are not supported yet (in particular during critic "
            "warmup) (#2625)."
        )

    rl_step_samples = (
        algo_cfg.num_prompts_per_step * algo_cfg.num_generations_per_prompt
    )
    value_global_batch_size = master_config.value["train_global_batch_size"]  # type: ignore
    if rl_step_samples != value_global_batch_size:
        raise ValueError(
            "num_prompts_per_step * num_generations_per_prompt "
            f"({rl_step_samples}) must equal value.train_global_batch_size "
            f"({value_global_batch_size}) so that each critic epoch consumes one "
            "complete RL batch."
        )


def sample_multiple(
    config: PolicyConfig | ValueConfig, dp_size: int, *, logprob_required: bool = True
) -> int:
    """Samples a dispatch must be a multiple of to split cleanly on this consumer.

    A dispatch is split twice: once across the DP ranks, and then on the static
    batching path again inside each rank by the train and logprob microbatch
    sizes. Packed and dynamically batched consumers form their own microbatches,
    so for them only the DP split applies.

    Args:
        config: Policy or value configuration of the consuming trainer.
        dp_size: Data-parallel size of that trainer.
        logprob_required: Whether a logprob pass splits the dispatch. When False,
            the logprob microbatch size does not constrain it. FP8 KV-scale
            calibration still reuses ``logprob_batch_size`` on the whole step.

    Returns:
        The sample count both splits divide.
    """
    if config["dynamic_batching"]["enabled"] or (
        config.get("sequence_packing") and config["sequence_packing"]["enabled"]
    ):
        return dp_size
    train_micro_batch_size = config["train_micro_batch_size"]
    if not logprob_required:
        return dp_size * train_micro_batch_size
    logprob_batch_size = config.get("logprob_batch_size") or train_micro_batch_size
    return dp_size * math.lcm(train_micro_batch_size, logprob_batch_size)


def resolve_ppo_chunk_alignment(
    master_config: MasterConfig, policy_dp: int, value_dp: int
) -> tuple[int, int]:
    """Validate PPO batch alignment and return sampler group and tail multiples."""
    if not is_ppo_run(master_config):
        return 1, 0
    value_config = master_config.value
    if value_config is None:
        raise ValueError("PPO requires a value model configuration")
    ppo_config = master_config.ppo
    assert ppo_config is not None
    min_groups = master_config.async_rl.min_groups_for_streaming_train
    min_remaining_groups = (
        (min_groups + 1) // 2 if min_groups < ppo_config.num_prompts_per_step else 0
    )
    if master_config.token_capture.forest.enabled:
        # Forest groups vary in row count, and execution padding already aligns
        # every chunk to both models, so any group count works.
        return 1, min_remaining_groups

    sample_alignment = math.lcm(
        sample_multiple(master_config.policy, policy_dp),
        sample_multiple(value_config, value_dp),
    )
    group_multiple = sample_alignment // math.gcd(
        sample_alignment, ppo_config.num_generations_per_prompt
    )
    if ppo_config.num_prompts_per_step % group_multiple:
        raise ValueError(
            "PPO num_prompts_per_step must be divisible by the policy/value "
            f"group multiple ({group_multiple}) to avoid an incomplete final chunk"
        )
    if min_groups < group_multiple:
        raise ValueError(
            "PPO min_groups_for_streaming_train must be at least the "
            f"policy/value group multiple ({group_multiple}) so each chunk "
            "contains complete microbatches on every DP rank"
        )
    # Tail-aware selection refuses an unaligned max, and only a binding cap can
    # produce one: the uncapped max is the already-aligned step remainder.
    chunk_cap = master_config.async_rl.max_groups_for_streaming_train
    if (
        chunk_cap is not None
        and chunk_cap < ppo_config.num_prompts_per_step
        and chunk_cap % group_multiple != 0
    ):
        raise ValueError(
            "PPO max_groups_for_streaming_train must be divisible by the "
            f"policy/value group multiple ({group_multiple}) so each capped "
            "chunk contains complete microbatches on every DP rank"
        )
    return group_multiple, min_remaining_groups


def resolve_grpo_group_multiple(master_config: MasterConfig, policy_dp: int) -> int:
    """Return the prompt groups a GRPO chunk must be a multiple of to shard evenly.

    The training dispatch shards a chunk without ``allow_uneven_shards``, so its
    samples must be a multiple of the policy's ``sample_multiple``, which counts
    the logprob microbatch size only when a logprob pass runs. Forest is exempt:
    the controller pads each training batch to the execution row multiple, so the
    logical group count is not the physical row count.

    Args:
        master_config: The run configuration.
        policy_dp: Data-parallel size of the policy trainer.

    Returns:
        The group multiple to pass to the sampler; 1 imposes no alignment.
    """
    if master_config.token_capture.forest.enabled:
        # The controller pads every Forest training batch to a multiple of
        # forest_execution_row_multiple (pad_forest_step_rows), so any number of
        # whole groups already shards evenly.
        return 1
    algo_cfg = algo_config(master_config)
    chunk_multiple = sample_multiple(
        master_config.policy,
        policy_dp,
        logprob_required=any(logprob_passes_required(master_config, algo_cfg)),
    )
    return chunk_multiple // math.gcd(
        chunk_multiple, algo_cfg.num_generations_per_prompt
    )


def resolve_grpo_chunk_alignment(master_config: MasterConfig, policy_dp: int) -> int:
    """Validate GRPO step and chunk-cap alignment and return the group multiple.

    The sampler claims whole multiples of :func:`resolve_grpo_group_multiple`
    groups. A step size that is not a multiple would leave a last chunk that no
    selection can fill, and a cap that is not a multiple would not align. A cap of
    3 at 2 generations per prompt is 6 samples, which fails on a DP of 4.

    The step size is always checked. The cap is checked only when it is below
    ``num_prompts_per_step``, because a higher cap never binds. Forest is exempt:
    the controller pads each training batch to the execution row multiple, so the
    logical group count is not the physical row count.

    Args:
        master_config: The run configuration.
        policy_dp: Data-parallel size of the policy trainer.

    Returns:
        The group multiple to pass to the sampler; 1 imposes no alignment.

    Raises:
        ValueError: ``num_prompts_per_step`` or the chunk cap is not a multiple
            of the group multiple, or a streaming run with a multiple above 1
            uses a sampler that selects from one weight version only.
    """
    if is_ppo_run(master_config) or master_config.token_capture.forest.enabled:
        return 1
    algo_cfg = algo_config(master_config)
    group_multiple = resolve_grpo_group_multiple(master_config, policy_dp)
    if algo_cfg.num_prompts_per_step % group_multiple:
        raise ValueError(
            f"GRPO num_prompts_per_step ({algo_cfg.num_prompts_per_step}) must be "
            f"divisible by {group_multiple} -- the prompt groups whose samples "
            f"split evenly across the policy data-parallel ranks ({policy_dp}), "
            "and into complete microbatches when sequence packing and dynamic "
            "batching are both off -- so the last chunk of a step shards evenly"
        )
    failure_config = master_config.async_rl.rollout_failure
    drop_budget = (
        failure_config.max_skipped_prompts
        + failure_config.max_consecutive_dropped_prompts
    )
    if group_multiple > 1 and drop_budget:
        warnings.warn(
            f"GRPO chunks are selected in multiples of {group_multiple} prompt groups, "
            "and async_rl.rollout_failure permits dropped prompts. A step shrunk by a "
            f"drop closes on the largest multiple of {group_multiple} groups left, "
            "which can fall below min_step_batch_fraction and stop the run.",
            stacklevel=2,
        )
    chunk_cap = master_config.async_rl.max_groups_for_streaming_train
    if (
        chunk_cap is not None
        and chunk_cap < algo_cfg.num_prompts_per_step
        and chunk_cap % group_multiple
    ):
        raise ValueError(
            "GRPO async_rl.max_groups_for_streaming_train "
            f"({chunk_cap}) must be divisible by {group_multiple} -- the prompt "
            "groups whose samples split evenly across the policy data-parallel "
            f"ranks ({policy_dp}), and into complete microbatches when sequence "
            "packing and dynamic batching are both off -- so each capped chunk "
            "shards evenly"
        )
    async_cfg = master_config.async_rl
    if (
        group_multiple > 1
        and async_cfg.min_groups_for_streaming_train < algo_cfg.num_prompts_per_step
        and sampler_requires_single_weight_batch(async_cfg.sampler)
    ):
        # The sampler reads only the oldest weight version, so a group left there
        # below the multiple can never be selected and the step never closes.
        raise ValueError(
            f"GRPO streaming with async_rl.sampler.name={async_cfg.sampler.name!r} "
            f"cannot align chunks to {group_multiple} prompt groups: it takes groups "
            "from the oldest weight version only, so a leftover group there never "
            "pairs and the step stalls. Use 'in_order', 'ready_first' or 'windowed', "
            "or set min_groups_for_streaming_train to num_prompts_per_step."
        )
    return group_multiple


def validate_automodel_grpo_chunk_alignment(
    master_config: MasterConfig, policy_dp: int
) -> None:
    """Reject a static AutoModel streaming floor that aligns to the whole step."""
    policy = master_config.policy
    automodel = policy.get("automodel_cfg")
    grpo = master_config.grpo
    min_groups = master_config.async_rl.min_groups_for_streaming_train
    if (
        not automodel
        or not automodel["enabled"]
        or min_groups >= grpo.num_prompts_per_step
    ):
        return

    group_multiple = resolve_grpo_group_multiple(master_config, policy_dp)
    aligned_floor = math.ceil(min_groups / group_multiple) * group_multiple
    if aligned_floor >= grpo.num_prompts_per_step:
        raise ValueError(
            f"AutoModel streaming minimum ({min_groups} prompt groups) aligns to "
            f"{aligned_floor} groups, which fills the entire step "
            f"({grpo.num_prompts_per_step} groups). Reduce the minimum or "
            "increase num_prompts_per_step."
        )


def _validate_automodel_single_controller_config(master_config: MasterConfig) -> None:
    """Fail before allocating workers for unsupported AutoModel SC combinations."""
    policy = master_config.policy
    automodel = policy.get("automodel_cfg")
    if automodel is None or not automodel["enabled"]:
        return
    automodel = cast(AutomodelConfig, automodel)
    algo_cfg = algo_config(master_config)
    async_cfg = master_config.async_rl
    sampler = async_cfg.sampler
    streaming = async_cfg.min_groups_for_streaming_train < algo_cfg.num_prompts_per_step
    generation = policy["generation"]
    lora = automodel.get("lora_cfg")
    draft = policy.get("draft")
    router_replay = policy.get("router_replay")
    # The optimizer needs a complete batch across the step.
    unsupported = {
        "ppo": is_ppo_run(master_config),
        "loss_fn.positive_example_nll_weight": (
            streaming and master_config.loss_fn.positive_example_nll_weight != 0
        ),
        "on_policy_distillation.enabled": opd_module.is_opd_enabled(master_config),
        "grpo.use_dynamic_sampling": algo_cfg.use_dynamic_sampling,
        "token_capture.enabled": master_config.token_capture.enabled,
        "async_rl.sampler.name": not isinstance(sampler, InOrderSamplerConfig),
        "async_rl.min_groups_for_streaming_train": (
            not 1
            <= async_cfg.min_groups_for_streaming_train
            <= algo_cfg.num_prompts_per_step
        ),
        "async_rl.rollout_failure.max_skipped_prompts": bool(
            async_cfg.rollout_failure.max_skipped_prompts
        ),
        "async_rl.rollout_failure.max_consecutive_dropped_prompts": bool(
            async_cfg.rollout_failure.max_consecutive_dropped_prompts
        ),
        "policy.generation.backend": generation["backend"] != "vllm",
        "policy.generation.colocated.enabled": generation["colocated"]["enabled"],
        "policy.generation.vllm_cfg.async_engine": (
            generation["backend"] == "vllm"
            and not cast(VllmConfig, generation)["vllm_cfg"]["async_engine"]
        ),
        "policy.sequence_packing.enabled": policy["sequence_packing"]["enabled"],
        "policy.dynamic_batching.enabled": policy["dynamic_batching"]["enabled"],
        "policy.automodel_cfg.tensor_parallel_size": (
            automodel["tensor_parallel_size"] != 1
        ),
        "policy.router_replay.enabled with context_parallel_size > 1": (
            router_replay is not None
            and router_replay["enabled"]
            and automodel["context_parallel_size"] > 1
        ),
        "policy.automodel_cfg.dp_replicate_size": (
            automodel.get("dp_replicate_size") not in (None, 1)
        ),
        "policy.automodel_cfg.cpu_offload": automodel["cpu_offload"],
        "policy.automodel_cfg.custom_parallel_plan": (
            automodel.get("custom_parallel_plan") is not None
        ),
        "policy.automodel_cfg.sequence_parallel": automodel["sequence_parallel"],
        "policy.automodel_cfg.lora_cfg.enabled": lora is not None and lora["enabled"],
        "policy.is_vlm": bool(policy.get("is_vlm")),
        "policy.tokenizer.use_processor": bool(
            policy["tokenizer"].get("use_processor")
        ),
        "policy.draft.enabled": draft is not None and draft.enabled,
        "policy.quant_cfg": policy.get("quant_cfg") is not None,
        "policy.precision": policy["precision"] not in ("bfloat16", "float32"),
    }
    rejected = [key for key, is_unsupported in unsupported.items() if is_unsupported]
    if rejected:
        raise ValueError(
            "AutoModel SC supports text GRPO on in_order sampling, full-batch or "
            "streaming, no prompt drops, disaggregated async vLLM, fixed "
            "microbatches, FSDP2 with TP=1, "
            "and unquantized bf16/fp32 full-parameter training. "
            f"Unsupported: {', '.join(rejected)}"
        )


def _validate_rewritten_history_compaction(master_config: MasterConfig) -> None:
    """Reject explicit Gym compaction settings incompatible with the rewrite guard."""
    gym = master_config.env.get("nemo_gym")
    if gym is None or gym.get("shards"):
        return
    validate_rewritten_history_compaction(gym)


def validate_single_controller_config(master_config: MasterConfig) -> None:
    """Validate cross-section SingleController constraints before setup."""
    generation_config = master_config.policy.get("generation")
    if (
        generation_config is not None
        and generation_config["backend"] == "vllm"
        and generation_config.get("real_quant")
    ):
        validate_real_quant_policy_config(master_config.policy)
    if (
        generation_config is not None
        and generation_config["backend"] == "vllm"
        and cast(VllmConfig, generation_config)["vllm_cfg"].get(
            "discard_weights_on_sleep"
        )
        is True
    ):
        raise NotImplementedError(
            "generation.vllm_cfg.discard_weights_on_sleep is not supported by "
            "SingleController. See #4659."
        )
    forest = master_config.token_capture.forest
    if forest.enabled and forest.invalidate_rewritten_history:
        _validate_rewritten_history_compaction(master_config)
    if (
        forest.enabled
        and forest.invalidate_rewritten_history
        and master_config.policy["generation"]["backend"] != "vllm"
    ):
        raise ValueError(
            "token_capture.forest.invalidate_rewritten_history requires the vllm "
            "generation backend"
        )
    if master_config.loss_fn.seq_logprob_error_in_loss:
        _validate_seq_logprob_error_in_loss(master_config)
    megatron_cfg = master_config.policy.get("megatron_cfg")
    loss_config = master_config.loss_fn
    reduction = make_objective_reduction(loss_config.resolved_normalization)
    reduction.validate_setup(
        trainer="single_controller",
        algorithm="ppo" if is_ppo_run(master_config) else "grpo",
        megatron_enabled=megatron_cfg is not None and megatron_cfg["enabled"],
        on_policy_distillation=opd_module.is_opd_enabled(master_config),
    )
    # Also checked in ClippedPGLossFn.__init__; here it fails before the cluster starts.
    reduction.validate_loss_options(
        sequence_level_importance_ratios=loss_config.sequence_level_importance_ratios,
        opd_full=opd_module.get_opd_full_config(master_config) is not None,
        positive_example_nll_weight=loss_config.positive_example_nll_weight,
        seq_logprob_error_in_loss=loss_config.seq_logprob_error_in_loss,
    )
    async_config = master_config.async_rl
    algo_cfg = algo_config(master_config)

    uses_queue_recycling = sampler_uses_queue_recycling(async_config.sampler)
    if uses_queue_recycling:
        if algo_cfg.val_period > 0 or algo_cfg.val_at_end:
            # The validation drain cannot free slots in the completed queue.
            raise ValueError(
                "queue_recycle does not support periodic or final validation"
            )
        if is_ppo_run(master_config) or master_config.token_capture.enabled:
            raise ValueError(
                "queue_recycle currently requires GRPO without token_capture"
            )
        if algo_cfg.use_dynamic_sampling:
            raise ValueError(
                "queue_recycle requires grpo.use_dynamic_sampling=false: a recycled "
                "prompt must produce a completed group, but dynamic sampling can filter it."
            )
        if master_config.policy["generation"]["colocated"]["enabled"]:
            raise ValueError("queue_recycle prefetch requires non-colocated generation")
        if algo_cfg.max_num_epochs is not None:
            raise ValueError(
                "queue_recycle uses a cycling dataset; set max_num_epochs=null and max_num_steps"
            )
        if algo_cfg.max_num_steps <= 0:
            raise ValueError("queue_recycle requires a positive grpo.max_num_steps")
        if async_config.min_groups_for_streaming_train != algo_cfg.num_prompts_per_step:
            raise ValueError(
                "queue_recycle requires complete prompt batches before training"
            )
        failure = async_config.rollout_failure
        if failure.max_skipped_prompts or failure.max_consecutive_dropped_prompts:
            raise ValueError(
                "queue_recycle requires fail-fast rollout failure budgets (both drop limits=0)"
            )
        # Custom samplers supply their effective bound when constructed.
        if isinstance(async_config.sampler, QueueRecycleSamplerConfig):
            validate_queue_recycle_concurrency(
                max_inflight_prompts=async_config.max_inflight_prompts,
                num_prompts_per_step=algo_cfg.num_prompts_per_step,
                max_staleness_versions=async_config.sampler.max_staleness_versions,
            )

    _validate_algo_settings(master_config)
    _validate_automodel_single_controller_config(master_config)
    _validate_fused_linear_logprobs_config(master_config.policy)

    # The sampler's drop-accounting members are read on the async SC path regardless
    # of dynamic sampling, so a custom sampler missing one must fail validation here.
    require_drop_accounting_members(async_config.sampler)

    if async_config.refit_actor.enabled:
        generation_config = master_config.policy["generation"]
        validate_refit_actor_transport(
            generation_backend=generation_config["backend"],
            colocated=generation_config["colocated"]["enabled"],
            refit_transport=cast(VllmConfig, generation_config).get("refit_transport"),
        )

    if async_config.defer_async_checkpoint_finalize:
        megatron_cfg = master_config.policy.get("megatron_cfg")
        megatron_checkpoint_cfg = (
            megatron_cfg.get("checkpoint")
            if megatron_cfg is not None and megatron_cfg["enabled"]
            else None
        )
        if megatron_checkpoint_cfg is None or not megatron_checkpoint_cfg.get(
            "async_save"
        ):
            raise ValueError(
                "async_rl.defer_async_checkpoint_finalize requires the Megatron "
                "policy backend with policy.megatron_cfg.checkpoint.async_save=true."
            )
        # A rollout snapshot needs step_N published while training is still on
        # step N; a deferred finalize publishes it at a later step boundary.
        # The deadline snapshot is exempt: the run publishes it first, then stops.
        rollout_checkpoint_cfg = master_config.rollout_checkpointing
        if rollout_checkpoint_cfg.snapshot_attempt_interval_s is not None or (
            master_config.rollout_recovery.turn_checkpointing_enabled
            and rollout_checkpoint_cfg.snapshot_on_trainer_checkpoint
        ):
            raise ValueError(
                "async_rl.defer_async_checkpoint_finalize cannot be combined with "
                "rollout_checkpointing.snapshot_attempt_interval_s or, with "
                "rollout_recovery.target_level='turn', "
                "rollout_checkpointing.snapshot_on_trainer_checkpoint: rollout "
                "snapshots need each step's policy checkpoint published before the "
                "next optimizer step, and a deferred finalize publishes it later."
            )

    reward_penalties_enabled = any(
        getattr(master_config.reward_penalties, flag) for flag in _REWARD_PENALTY_FLAGS
    )
    if reward_penalties_enabled and not master_config.env.get("should_use_nemo_gym"):
        raise ValueError(
            "reward_penalties require the NeMo-Gym rollout path "
            "(env.should_use_nemo_gym=true) on SingleController"
        )

    generation_cfg = master_config.policy["generation"]
    if (
        generation_cfg["backend"] == "vllm"
        and cast(VllmConfig, generation_cfg)["vllm_cfg"].get("http_api_server_count", 1)
        > 1
        and async_config.generation_fleet_health.enabled
    ):
        raise ValueError(
            "Multiple HTTP API servers do not support fault tolerance with "
            "async_rl.generation_fleet_health.enabled=true. "
            "See https://github.com/NVIDIA-NeMo/RL/pull/5075."
        )
    top_logprobs = generation_cfg.get("top_logprobs", 0)
    if (
        isinstance(top_logprobs, bool)
        or not isinstance(top_logprobs, int)
        or top_logprobs < 0
    ):
        raise ValueError("policy.generation.top_logprobs must be a nonnegative integer")
    score_centering = master_config.loss_fn.score_centering
    epro = master_config.loss_fn.epro
    replay = sampler_replay_enabled(generation_cfg)
    if epro and score_centering:
        raise ValueError(
            "loss_fn.epro and loss_fn.score_centering are mutually exclusive; "
            "loss_fn.epro already includes Transported Score Centering"
        )
    if top_logprobs > 0 and not (score_centering or epro or replay):
        raise ValueError(
            "policy.generation.top_logprobs > 0 is only read by "
            "loss_fn.score_centering, loss_fn.epro, and "
            "policy.generation.sampler_replay.enabled; set it to 0 or enable one"
        )
    if top_logprobs > 0:
        if master_config.policy["generation"]["backend"] != "vllm":
            raise ValueError(
                "policy.generation.top_logprobs requires the vllm generation backend"
            )
        if not master_config.token_capture.enabled:
            raise ValueError(
                "policy.generation.top_logprobs requires token_capture.enabled=true"
            )
    if epro:
        if master_config.loss_fn.force_on_policy_ratio:
            raise ValueError(
                "loss_fn.epro requires loss_fn.force_on_policy_ratio=false so "
                "rollout-checkpoint trainer head logprobs are collected"
            )
        if master_config.loss_fn.use_importance_sampling_correction:
            raise ValueError(
                "loss_fn.epro includes built-in transported importance sampling; "
                "disable loss_fn.use_importance_sampling_correction"
            )
        if master_config.loss_fn.sequence_level_importance_ratios:
            raise ValueError(
                "loss_fn.epro is a token-level objective; disable "
                "loss_fn.sequence_level_importance_ratios"
            )
        if master_config.loss_fn.use_cispo:
            raise ValueError("loss_fn.epro is incompatible with loss_fn.use_cispo=true")
        if master_config.loss_fn.disable_ppo_ratio:
            raise ValueError(
                "loss_fn.epro is incompatible with loss_fn.disable_ppo_ratio=true"
            )
        if (
            master_config.loss_fn.epro_tis_cap is not None
            and master_config.loss_fn.epro_tis_cap <= 0
        ):
            raise ValueError("loss_fn.epro_tis_cap must be positive or None")
        if master_config.loss_fn.epro_ssc_tau < 0:
            raise ValueError("loss_fn.epro_ssc_tau must be >= 0")
        if master_config.loss_fn.epro_ssc_sigma <= 0:
            raise ValueError("loss_fn.epro_ssc_sigma must be > 0")
    if score_centering or epro:
        method_name = "loss_fn.epro" if epro else "loss_fn.score_centering"
        if top_logprobs == 0:
            raise ValueError(
                f"{method_name} requires policy.generation.top_logprobs > 0"
            )
        temperature = generation_cfg["temperature"]
        logprobs_mode = resolve_vllm_logprobs_mode(cast(VllmConfig, generation_cfg))
        if temperature <= 0 or not math.isfinite(temperature):
            raise ValueError(
                f"{method_name} requires a finite positive sampling temperature"
            )
        if logprobs_mode not in (None, "raw_logprobs", "processed_logprobs"):
            raise ValueError(
                f"{method_name} requires log probabilities, not raw/processed logits"
            )
        if logprobs_mode != "processed_logprobs" and temperature != 1.0:
            raise ValueError(
                f"{method_name} requires policy.generation.vllm_cfg.logprobs_mode="
                "processed_logprobs when policy.generation.temperature != 1.0"
            )
        if (
            need_top_k_or_top_p_filtering(
                TrainingSamplingParams(
                    top_k=generation_cfg["top_k"], top_p=generation_cfg["top_p"]
                )
            )
            and not replay
        ):
            raise ValueError(
                f"{method_name} with top-k/top-p sampling requires "
                "policy.generation.sampler_replay.enabled=true: the estimator is "
                "exact only over the support the sampler drew from"
            )
    if score_centering or epro or replay:
        # All three score the trainer's logits at the captured sampler head ids.
        top_k = generation_cfg["top_k"]
        if top_k is not None and top_logprobs < top_k:
            raise ValueError(
                "loss_fn.score_centering, loss_fn.epro, and "
                "policy.generation.sampler_replay.enabled "
                "with top-k sampling require policy.generation.top_logprobs >= "
                "policy.generation.top_k, so the captured head holds the kept set. "
                "See docs/guides/sampler-replay.md#head-size-and-top-p"
            )

        if uses_fused_linear_logprobs(master_config.policy):
            raise ValueError(
                "loss_fn.score_centering, loss_fn.epro, and "
                "policy.generation.sampler_replay.enabled "
                "need vocabulary logits; disable "
                "policy.megatron_cfg.use_fused_linear_logprobs"
            )
        megatron_cfg = master_config.policy.get("megatron_cfg") or {}
        if megatron_cfg.get("enabled") and megatron_cfg.get("reuse_logits_storage"):
            raise ValueError(
                "loss_fn.score_centering and loss_fn.epro read the packed logits "
                "again; disable policy.megatron_cfg.reuse_logits_storage"
            )

    if algo_cfg.num_prompts_per_step < async_config.min_groups_for_streaming_train:
        raise ValueError(
            f"num_prompts_per_step ({algo_cfg.num_prompts_per_step}) "
            f"must be >= async_rl.min_groups_for_streaming_train "
            f"({async_config.min_groups_for_streaming_train})"
        )

    rl_step_samples = (
        algo_cfg.num_prompts_per_step * algo_cfg.num_generations_per_prompt
    )
    train_global_batch_size = master_config.policy["train_global_batch_size"]
    if rl_step_samples != train_global_batch_size:
        multi_minibatch_grpo_ok = (
            not is_ppo_run(master_config)
            and not master_config.token_capture.forest.enabled
            and async_config.min_groups_for_streaming_train
            == algo_cfg.num_prompts_per_step
            and train_global_batch_size > 0
            and rl_step_samples > train_global_batch_size
            and rl_step_samples % train_global_batch_size == 0
            and train_global_batch_size % algo_cfg.num_generations_per_prompt == 0
            and not master_config.loss_fn.force_on_policy_ratio
            and not master_config.loss_fn.seq_logprob_error_in_loss
        )
        if not multi_minibatch_grpo_ok:
            raise ValueError(
                "num_prompts_per_step * num_generations_per_prompt "
                f"({rl_step_samples}) must equal policy.train_global_batch_size "
                f"({train_global_batch_size}) for streaming, PPO, forest, or "
                "force_on_policy_ratio runs. Full-batch GRPO supports multiple "
                "minibatches per RL step only when min_groups_for_streaming_train == "
                "num_prompts_per_step, force_on_policy_ratio=false, "
                "seq_logprob_error_in_loss=false, train_global_batch_size divides "
                "rl_step_samples, and num_generations_per_prompt divides "
                "train_global_batch_size."
            )

    required_capacity = required_buffer_capacity_for_config(
        async_config.sampler,
        algo_cfg.num_prompts_per_step,
        min_groups_for_streaming_train=async_config.min_groups_for_streaming_train,
    )
    validate_sampler_buffer_capacity(
        async_config,
        required_capacity=required_capacity,
        sampler_name=async_config.sampler.name,
    )

    if isinstance(async_config.sampler, ReadyFirstSamplerConfig):
        if not (
            master_config.loss_fn.use_importance_sampling_correction
            or master_config.loss_fn.epro
        ):
            raise ValueError(
                "the ready_first sampler requires "
                "loss_fn.use_importance_sampling_correction=true"
            )
        # TIS corrects generation staleness; a forced ratio stays exact with one
        # optimizer step per batch (enforced for PPO in _validate_algo_settings).

    validation_enabled = (
        algo_cfg.val_period > 0 or algo_cfg.val_at_start or algo_cfg.val_at_end
    )
    rank_metric = (
        master_config.checkpointing.metric_name
        if master_config.checkpointing.enabled
        else None
    )
    if rank_metric is not None and not (
        rank_metric.startswith(("train:", "val:")) and rank_metric.split(":", 1)[1]
    ):
        raise ValueError(
            "checkpointing.metric_name requires train:<name> or val:<name>"
        )
    val_rank_metric = (
        rank_metric.removeprefix("val:")
        if rank_metric and rank_metric.startswith("val:")
        else None
    )
    stop_metric = None
    if isinstance(algo_cfg, GRPOConfig):
        stop_metric = algo_cfg.stop_at_validation_metric
        if (stop_metric is None) != (algo_cfg.stop_at_validation_threshold is None):
            raise ValueError(
                "Set both stop_at_validation_metric and stop_at_validation_threshold"
            )
    if not validation_enabled and (
        val_rank_metric is not None or stop_metric is not None
    ):
        raise ValueError(
            "Validation checkpoint ranking and early stopping require validation to be enabled"
        )
    if validation_enabled:
        # PPO, Megatron generation, and SGLang still need validation integration.
        if (
            not isinstance(algo_cfg, GRPOConfig)
            or generation_cfg["backend"] != "vllm"
            # Colocated vLLM is unsupported by SC training setup.
            or generation_cfg["colocated"]["enabled"]
            # Dynamo lacks native sampling overrides. Gym validation is unverified.
            or generation_cfg.get("dynamo")
        ):
            raise NotImplementedError(
                "SingleController validation requires GRPO with direct, "
                "non-colocated vLLM generation"
            )
        if val_rank_metric is not None and not (
            algo_cfg.val_period > 0 or algo_cfg.val_at_end
        ):
            raise ValueError(
                "Validation checkpoint ranking requires periodic or final validation"
            )
        if (
            algo_cfg.val_batch_size is None
            or algo_cfg.val_batch_size < 1
            or algo_cfg.val_num_generations_per_prompt < 1
        ):
            raise ValueError(
                "Validation batch size and generations per prompt must be positive"
            )
        if algo_cfg.max_val_samples is not None and algo_cfg.max_val_samples < 1:
            raise ValueError("max_val_samples must be positive or null")
        allowed_metrics = {
            VALIDATION_ACCURACY_KEY,
            VALIDATION_NUM_SAMPLES_KEY,
        }
        if should_use_nemo_gym(master_config):
            validate_gym_val_sampling(generation_cfg)
        else:
            allowed_metrics.add(VALIDATION_AVG_LENGTH_KEY)
        if algo_cfg.val_num_generations_per_prompt > 1:
            allowed_metrics.add(VALIDATION_PASS_K_KEY)
        for metric in (val_rank_metric, stop_metric):
            if metric is not None and metric not in allowed_metrics:
                raise ValueError(
                    f"Validation metric {metric!r} requires one of {sorted(allowed_metrics)}"
                )

    token_capture_config = master_config.token_capture
    recovery_config = master_config.rollout_recovery
    if (
        not token_capture_config.enabled
        and not recovery_config.turn_checkpointing_enabled
        and (
            recovery_config.target_level is not RecoveryTargetLevel.SIBLING
            or recovery_config.task_source_target_level_overrides
            or recovery_config.agent_target_level_overrides
        )
    ):
        raise ValueError(
            "non-default rollout_recovery policies require "
            "token_capture.enabled=true; without token capture, unfinished Gym "
            "siblings have no durable receipts to recover"
        )
    if token_capture_config.forest.enabled:
        forest_algo_cfg = algo_config(master_config)
        if not token_capture_config.enabled:
            raise ValueError(
                "token_capture.forest.enabled requires token_capture.enabled=true"
            )
        if (
            forest_algo_cfg.invalid_tool_call_advantage is not None
            or forest_algo_cfg.malformed_thinking_advantage is not None
        ):
            raise ValueError(
                "forest training does not support message-level advantage overrides"
            )
        # _validate_algo_settings already rejects ppo.length_penalty on every SingleController PPO run.
        if (
            master_config.grpo is not None
            and master_config.grpo.length_penalty is not None
        ):
            raise ValueError("Forest training does not support grpo.length_penalty")
        if token_capture_config.defer_routed_experts_to_policy:
            raise ValueError("forest training requires direct routed-expert assembly")
        validate_forest_objective(forest_algo_cfg, master_config.loss_fn)
        if opd_module.is_opd_enabled(master_config):
            raise ValueError("Forest does not support on-policy distillation")
        # Validate the fixed-batch policy and critic shapes before
        # workers/generation start. Setup recomputes Q from the actual DP meshes.
        forest_execution_row_multiple(
            master_config, forest_algo_cfg, policy_dp=1, value_dp=1
        )
        if is_ppo_run(master_config):
            if forest_algo_cfg.value_training_mode != "whole_batch":  # type: ignore
                # Not yet validated with Forest: padding aligns every chunk to both
                # models, but no test or run covers the per-chunk critic update.
                raise ValueError(
                    "forest training requires ppo.value_training_mode=whole_batch"
                )
    if recovery_config.turn_checkpointing_enabled:
        # A turn snapshot holds rollout dispatch through Gym's prepare, commit and
        # drain, and the stall watchdog keeps counting meanwhile.
        gym_park_s = (
            recovery_config.gym_prepare_timeout_s
            + 2 * token_capture_config.control_timeout_s
        )
        stall_s = async_config.stall_watchdog.stall_timeout_s
        if stall_s <= gym_park_s:
            raise ValueError(
                f"async_rl.stall_watchdog.stall_timeout_s ({stall_s}) must be > "
                "rollout_recovery.gym_prepare_timeout_s + 2 * "
                f"token_capture.control_timeout_s ({gym_park_s}); a turn snapshot "
                "can hold rollout dispatch that long."
            )
    if token_capture_config.defer_routed_experts_to_policy and not (
        token_capture_config.enabled
    ):
        raise ValueError(
            "token_capture.defer_routed_experts_to_policy requires "
            "token_capture.enabled=true"
        )
    policy_config = master_config.policy
    if token_capture_config.defer_routed_experts_to_policy and not (
        "megatron_cfg" in policy_config and policy_config["megatron_cfg"]["enabled"]
    ):
        raise NotImplementedError(
            "token_capture.defer_routed_experts_to_policy is only wired for the Megatron "
            "policy; the Automodel worker does not assemble deferred routes."
        )
    if (
        token_capture_config.enabled
        and token_capture_config.num_reassembler_workers
        > async_config.max_buffered_rollouts
    ):
        warnings.warn(
            "token_capture.num_reassembler_workers exceeds "
            "async_rl.max_buffered_rollouts; excess finalizer actors cannot be busy",
            stacklevel=2,
        )
    if (
        token_capture_config.enabled
        and async_config.rollout_failure.max_skipped_prompts
    ):
        warnings.warn(
            "async_rl.rollout_failure.max_skipped_prompts does nothing with "
            "token_capture.enabled=true: the capture dispatch path re-raises a "
            "deterministic failure instead of skipping the prompt, so the run "
            "ends on the first prompt that exhausts max_data_attempts.",
            stacklevel=2,
        )

    # A non-zero reference-policy KL penalty makes the loss read
    # ``reference_policy_logprobs``, but the SC train pump only computes them
    # when ``skip_reference_policy_logprobs_calculation`` is false (see
    # SingleControllerActor._reference_logprobs_required). Catch the
    # inconsistent pair at setup instead of a mid-training KeyError.
    reference_policy_kl_penalty = getattr(
        master_config.loss_fn, "reference_policy_kl_penalty", 0
    )

    if reference_policy_kl_penalty < 0:
        raise ValueError(
            "loss_fn.reference_policy_kl_penalty="
            f"{reference_policy_kl_penalty} must not be negative; "
            "use 0 to disable the KL penalty."
        )

    if (
        reference_policy_kl_penalty
        and algo_cfg.skip_reference_policy_logprobs_calculation
    ):
        raise ValueError(
            "loss_fn.reference_policy_kl_penalty="
            f"{reference_policy_kl_penalty} requires reference_policy_logprobs, "
            "but skip_reference_policy_logprobs_calculation=true skips "
            "computing them on the SingleController path. Set "
            "skip_reference_policy_logprobs_calculation=false, or set "
            "loss_fn.reference_policy_kl_penalty=0."
        )

    if (
        master_config.loss_fn.use_kl_in_reward
        and reference_policy_kl_penalty > 0
        and master_config.loss_fn.force_on_policy_ratio
        and algo_cfg.seq_logprob_error_threshold is None
    ):
        raise ValueError(
            "loss_fn.use_kl_in_reward=true with a nonzero "
            "loss_fn.reference_policy_kl_penalty requires policy logprobs, but "
            "loss_fn.force_on_policy_ratio=true without "
            "seq_logprob_error_threshold skips them. Set "
            "loss_fn.force_on_policy_ratio=false or configure "
            "seq_logprob_error_threshold."
        )

    # ``env`` is required in production configs, but model_construct-based unit
    # configs can omit it. Only apply rollout-path validation when it is present.
    env_config = getattr(master_config, "env", None)

    penalties_enabled = (
        algo_cfg.invalid_tool_call_advantage is not None
        or algo_cfg.malformed_thinking_advantage is not None
    )
    if penalties_enabled and token_capture_config.enabled:
        # TODO(token-capture): thread the per-message violation flags through
        # capture receipts/staging so RolloutReassembler can emit
        # invalid_tool_call_mask/malformed_thinking_mask; then drop this guard.
        # Checked before the gym-path validation: the conflict exists
        # regardless of how the rollout path is configured.
        raise NotImplementedError(
            "invalid_tool_call_advantage/malformed_thinking_advantage require "
            "the invalid_tool_call_mask/malformed_thinking_mask train-batch "
            "columns, which the token-capture finalizer does not emit — the "
            "first streamed group would crash the train pump with a KeyError "
            "at the advantage stage. Set grpo.invalid_tool_call_advantage=null "
            "and grpo.malformed_thinking_advantage=null to run with token "
            "capture; mask support on the capture path is a follow-up."
        )
    if penalties_enabled and not should_use_nemo_gym(master_config):
        raise ValueError(
            "invalid_tool_call_advantage and malformed_thinking_advantage on the "
            "active algorithm block require the NeMo-Gym rollout path "
            "(env.should_use_nemo_gym=true) on SingleController."
        )

    opd_enabled = opd_module.is_opd_enabled(master_config)
    if opd_enabled and is_ppo_run(master_config):
        raise ValueError(
            "on_policy_distillation is only supported with the `grpo` algorithm block."
        )
    if algo_cfg.adv_estimator.name == "opd" and not opd_enabled:
        raise ValueError(
            "grpo.adv_estimator.name='opd' requires "
            "on_policy_distillation.enabled=true."
        )
    if opd_enabled:
        algo_cfg = cast(GRPOConfig, algo_cfg)
        opd_config = master_config.on_policy_distillation
        assert opd_config is not None
        if algo_cfg.adv_estimator.name != "opd":
            raise ValueError(
                "on_policy_distillation.enabled=true requires "
                "grpo.adv_estimator.name='opd'."
            )
        if not opd_module.is_non_colocated_teachers_enabled(master_config):
            raise ValueError(
                "SingleController MOPD currently requires "
                "on_policy_distillation.non_colocated_teachers.enabled=true."
            )
        if env_config is not None and not bool(env_config.get("should_use_nemo_gym")):
            raise ValueError(
                "on_policy_distillation requires env.should_use_nemo_gym=true: "
                "teacher routing keys off the gym rollout path's per-agent "
                "agent_ref."
            )
        if not opd_config.teacher_model_by_agent_name:
            raise ValueError(
                "on_policy_distillation.teacher_model_by_agent_name must contain "
                "at least one teacher mapping."
            )
        opd_module.assert_prev_logprobs_available(master_config)
        opd_module.assert_trust_region_supported(master_config)
        _validate_opd_full_config(master_config, opd_config)

    if (
        reference_policy_kl_penalty == 0
        and not algo_cfg.skip_reference_policy_logprobs_calculation
    ):
        print(
            "Reference policy logprob calculation will be skipped since "
            "`loss_fn.reference_policy_kl_penalty` is 0, so no reference "
            "model was initialized."
        )

    _validate_failure_settings(async_config, algo_cfg.num_prompts_per_step)

    # Nesting says which knob applies to which path, but nothing stops an operator
    # filling in the block for the path this run is not taking -- and a populated
    # wrong-path block is still a silent no-op, which is the failure this whole
    # restructure exists to remove. Only a check at setup actually closes it.
    #
    if env_config is not None:
        use_nemo_gym = bool(env_config.get("should_use_nemo_gym"))
        unused_name = "native" if use_nemo_gym else "nemo_gym"
        unused_block = getattr(async_config.rollout_failure, unused_name)
        unused_defaults = type(unused_block)()
        populated = [
            f"  async_rl.rollout_failure.{unused_name}.{field}="
            f"{getattr(unused_block, field)!r}"
            for field in type(unused_block).model_fields
            if getattr(unused_block, field) != getattr(unused_defaults, field)
        ]
        if populated:
            active = "nemo_gym" if use_nemo_gym else "native"
            raise ValueError(
                f"this run uses the {active} rollout path, so these "
                f"{unused_name}-only settings would be silently ignored:\n"
                + "\n".join(populated)
                + f"\nMove them under async_rl.rollout_failure.{active}, or remove them."
            )


# ── Internal SingleController configs ────────────────────────────────────


@dataclass
class AdvantageConfig:
    """Internal DataPlane field mapping for advantage calculation."""

    output_field: str = "advantages"
    reward_field: str = "total_reward"
    token_mask_field: str = "token_mask"
    sample_mask_field: str = "sample_mask"
    invalid_tool_call_mask_field: str = INVALID_TOOL_CALL_MASK
    malformed_thinking_mask_field: str = MALFORMED_THINKING_MASK
    mask_sample_field: str = "mask_sample"
    truncated_field: str = "truncated"
    repeated_batch_fields: list[str] = field(default_factory=list)
    policy_logprobs_field: str = "prev_logprobs"
    generation_logprobs_field: str = "generation_logprobs"
    reference_logprobs_field: str = "reference_policy_logprobs"
    teacher_logprobs_field: str = "teacher_reference_logprobs"
    # PPO only: the critic's pre-update prediction (input) and GAE's
    # regression target for it (output).
    values_field: str = "values"
    returns_field: str = "returns"
    # Dump-only. The estimators key their baseline on the group-id tag now, so
    # nothing else fetches the raw prompt tokens; the training dump still
    # records them per row.
    prompt_ids_field: str = "prompt_ids_for_adv"
