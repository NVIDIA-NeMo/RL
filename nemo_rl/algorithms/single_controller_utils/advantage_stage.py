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
"""The advantage stage, separated from the controller that used to run it.

This is the compute half of ``SingleControllerActor._advantage_stage``. It was
lifted out for two reasons, both of which showed up at Ultra scale:

* It is the controller's largest transient allocation. It fetches every
  advantage input column for a whole cohort, and the controller's RSS burst
  tracked it exactly.
* It is ~200 lines of synchronous torch between two awaits, so while it ran
  nothing else on the controller's event loop could make progress -- including
  the Ray liveness ping, which is why the controller looked hung.

Neither is fixed by making the code faster; both are fixed by running it
somewhere else. Keeping the body here, rather than in the actor, lets the
controller drive it in-process when no actor pool is configured, so the two
paths cannot drift.
"""

from __future__ import annotations

import asyncio
import time
from contextlib import suppress
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any, Literal, Optional, cast

import torch

from nemo_rl.algorithms.advantage_estimator import (
    GeneralizedAdvantageEstimator,
    GRPOAdvantageEstimator,
    ReinforcePlusPlusAdvantageEstimator,
    create_advantage_estimator,
)
from nemo_rl.algorithms.forest_utils.logical_advantage import (
    build_logical_owner_batch,
)
from nemo_rl.algorithms.grpo import (
    GRPOConfig,
    _apply_async_sample_masks,
    _binary_participation,
    _clip_grpo_advantages,
    _votes_by_dataset_weight,
    compute_and_apply_seq_logprob_error_masking,
    scale_rewards,
)
from nemo_rl.algorithms.logits_sampling_utils import (
    TrainingSamplingParams,
    need_top_k_or_top_p_filtering,
)
from nemo_rl.algorithms.loss.interfaces import (
    ObjectiveReduction,
    RowOutputKind,
    make_objective_reduction,
)
from nemo_rl.algorithms.reward_functions import apply_reward_shaping
from nemo_rl.algorithms.single_controller_utils.config import AdvantageConfig
from nemo_rl.algorithms.single_controller_utils.debug_writer import (
    ChunkReceipt,
    DebugWriterConfig,
    TrainChunk,
    make_debug_writer,
)
from nemo_rl.algorithms.single_controller_utils.masking_stats import (
    accumulate_masking_stats,
    new_masking_stats_accumulator,
)
from nemo_rl.algorithms.single_controller_utils.rollout_stats import (
    accumulate_rollout_stats,
    new_rollout_stats_accumulator,
    stats_accumulator_to_rpc,
)
from nemo_rl.algorithms.single_controller_utils.utils import (
    AdvantagePartial,
    RewardPartial,
    apply_message_level_advantage_penalties,
    fields_for_put,
    squeeze_trailing_unit_dim,
    tensor_field,
)
from nemo_rl.algorithms.utils import get_gdpo_reward_component_keys
from nemo_rl.config.utils import (
    get_algo_config,
    is_ppo_run,
    skip_policy_logprob,
    skip_reference_logprob,
)
from nemo_rl.data_plane import KVBatchMeta
from nemo_rl.data_plane.async_utils import call_data_plane
from nemo_rl.data_plane.grouping import group_index_column, row_group_ids
from nemo_rl.data_plane.schema import (
    AGENT_NAME_TAG,
    DP_TRAIN_FIELDS,
    INPUT_IDS,
    INPUT_LENGTHS,
    PROMPT_IDX_TAG,
    SAMPLER_TOPK_FIELDS,
    has_logical_owners,
)
from nemo_rl.distributed.batched_data_dict import BatchedDataDict
from nemo_rl.models.generation.interfaces import sampler_replay_enabled

if TYPE_CHECKING:
    # Annotation-only: importing ppo at runtime here would close a cycle
    # back through the controller.
    from nemo_rl.algorithms.ppo import PPOConfig


def validate_forest_estimator(estimator: Any, *, is_ppo: bool) -> None:
    """Forest owners support GRPO, Reinforce++ with baseline, and PPO's GAE."""
    if is_ppo:
        supported = isinstance(estimator, GeneralizedAdvantageEstimator)
    elif isinstance(estimator, ReinforcePlusPlusAdvantageEstimator):
        supported = bool(estimator.minus_baseline and not estimator.use_kl_in_reward)
    else:
        supported = isinstance(estimator, GRPOAdvantageEstimator)
    if not supported:
        raise ValueError(
            "Forest logical owners require GRPO, Reinforce++ with "
            "minus_baseline=True and use_kl_in_reward=False, or PPO's GAE"
        )


def _train_fields_for_step(
    *,
    policy_logprobs_required: bool,
    reference_logprobs_required: bool,
    sampler_head_required: bool,
) -> tuple[str, ...]:
    """Return only the data-plane columns produced for this train step."""
    fields = tuple(
        field
        for field in DP_TRAIN_FIELDS
        if (policy_logprobs_required or field != "prev_logprobs")
        and (reference_logprobs_required or field != "reference_policy_logprobs")
    )
    if sampler_head_required:
        fields += SAMPLER_TOPK_FIELDS
    return fields


def agent_override_rows(
    algo: Any, tags: Optional[list[dict[str, Any]]], num_rows: int
) -> tuple[Optional[torch.Tensor], Optional[torch.Tensor], list[Optional[str]]]:
    """Per-row overlong-filtering and reward-normalization switches.

    Returns (overlong_rows, normalize_rows, row_agents). Both tensors are None
    when ``grpo.agent_overrides`` is unset, so the run-wide flags apply
    unchanged; otherwise each row takes its agent's override or the run-wide
    value. ``normalize_rows`` stays None when no override sets
    ``normalize_rewards``.
    """
    overrides = getattr(algo, "agent_overrides", None)
    if not overrides:
        return None, None, [None] * num_rows
    row_agents: list[Optional[str]] = (
        [tag.get(AGENT_NAME_TAG) for tag in tags]
        if tags is not None
        else [None] * num_rows
    )
    if len(row_agents) != num_rows:
        raise ValueError(f"row tags cover {len(row_agents)} rows; expected {num_rows}")
    overlong_rows = torch.tensor(
        [
            algo.agent_override_value(
                agent, "overlong_filtering", algo.overlong_filtering
            )
            for agent in row_agents
        ],
        dtype=torch.bool,
    )
    normalize_rows = None
    if any(o.normalize_rewards is not None for o in overrides.values()):
        default = algo.adv_estimator.normalize_rewards
        normalize_rows = torch.tensor(
            [
                algo.agent_override_value(agent, "normalize_rewards", default)
                for agent in row_agents
            ],
            dtype=torch.bool,
        )
    return overlong_rows, normalize_rows, row_agents


@dataclass(frozen=True)
class AdvantageStageConfig:
    """Everything the stage reads off the controller, fixed at setup time."""

    advantage: AdvantageConfig
    algo: GRPOConfig | PPOConfig
    is_ppo: bool
    policy_logprobs_required: bool
    reference_logprobs_required: bool
    teacher_logprobs_required: bool
    opd_full_enabled: bool
    message_level_advantage_penalties_enabled: bool
    shardable: bool
    objective_reduction: ObjectiveReduction
    # Where the per-step training dump writes, or None when it is disabled.
    # The stage owns the dump because it is the only place that still holds
    # the untruncated tensors: the controller stopped fetching them when the
    # computation moved here.
    train_data_dump_dir: Optional[str]
    filtering_on: bool = False
    # Print one GROUP_REWARDS line per prompt group (training reward history).
    log_group_rewards: bool = False
    # Which writer the dump uses; ignored while train_data_dump_dir is None.
    debug_writer: DebugWriterConfig = field(default_factory=DebugWriterConfig)
    # token_capture.forest.owner_failure_scope; only Forest batches read it.
    owner_failure_scope: Literal["owner", "row"] = "owner"
    # Whether the finalizer may mask single rows of a valid owner (row scope or
    # token_capture.forest.mask_uncontinued_roots); otherwise any masked row voids
    # its owner.
    finalizer_masks_rows: bool = False

    @classmethod
    def from_master_config(cls, master_config: Any) -> AdvantageStageConfig:
        """Derive the stage's settings once, for the controller and the pool.

        The pool is built driver-side in ``setup_single_controller`` while the
        controller builds its in-process fallback in ``__init__``. Deriving the
        gates here is what keeps a remote call and a local call from disagreeing
        about which columns to fetch or which masks to apply.
        """
        # Deferred: this module is imported from the controller, and opd pulls
        # ray in transitively.
        from nemo_rl.algorithms import opd as opd_module

        is_ppo = is_ppo_run(master_config)
        algo_cfg = get_algo_config(master_config)
        loss_cfg = master_config.loss_fn
        forest = master_config.token_capture.forest
        owner_failure_scope = forest.owner_failure_scope if forest.enabled else "owner"
        return cls(
            filtering_on=need_top_k_or_top_p_filtering(
                TrainingSamplingParams(
                    top_k=master_config.policy["generation"]["top_k"],
                    top_p=master_config.policy["generation"]["top_p"],
                )
            ),
            advantage=AdvantageConfig(),
            algo=algo_cfg,
            is_ppo=is_ppo,
            policy_logprobs_required=not skip_policy_logprob(loss_cfg, algo_cfg),
            reference_logprobs_required=not skip_reference_logprob(loss_cfg, algo_cfg),
            teacher_logprobs_required=opd_module.is_opd_enabled(master_config),
            opd_full_enabled=opd_module.get_opd_full_config(master_config) is not None,
            message_level_advantage_penalties_enabled=(
                algo_cfg.invalid_tool_call_advantage is not None
                or algo_cfg.malformed_thinking_advantage is not None
            ),
            shardable=not create_advantage_estimator(
                algo_cfg.adv_estimator, loss_cfg
            ).requires_global_batch,
            objective_reduction=make_objective_reduction(
                loss_cfg.resolved_normalization
            ),
            # Use the resolved logger config shared by controller and pool.
            train_data_dump_dir=(
                master_config.logger.log_dir
                if master_config.async_rl.log_full_train_data
                else None
            ),
            debug_writer=master_config.async_rl.debug_writer,
            log_group_rewards=master_config.async_rl.log_group_rewards,
            owner_failure_scope=owner_failure_scope,
            finalizer_masks_rows=forest.enabled
            and (owner_failure_scope == "row" or forest.mask_uncontinued_roots),
        )

    def input_fields(self) -> list[str]:
        """Return the advantage input columns to fetch, in a stable order."""
        adv_cfg = self.advantage
        fields = [
            adv_cfg.reward_field,
            adv_cfg.token_mask_field,
            adv_cfg.sample_mask_field,
            *adv_cfg.repeated_batch_fields,
            adv_cfg.mask_sample_field,
            adv_cfg.truncated_field,
            # Sequence lengths for the per-step rollout_stats (context use).
            INPUT_LENGTHS,
        ]
        if self.message_level_advantage_penalties_enabled:
            fields.extend(
                [
                    adv_cfg.invalid_tool_call_mask_field,
                    adv_cfg.malformed_thinking_mask_field,
                ]
            )
        if self.policy_logprobs_required:
            fields.append(adv_cfg.policy_logprobs_field)
            fields.append(adv_cfg.generation_logprobs_field)
        if self.reference_logprobs_required:
            fields.append(adv_cfg.reference_logprobs_field)
        if self.teacher_logprobs_required:
            fields.append(adv_cfg.teacher_logprobs_field)
        if self.is_ppo:
            fields.append(adv_cfg.values_field)
        if self.train_data_dump_dir is not None:
            # The dump is the only remaining reader of the raw prompt tokens:
            # the baseline keys on the group-id tag now, so prompt_ids is not
            # otherwise fetched.
            fields.extend(
                [
                    INPUT_IDS,
                    INPUT_LENGTHS,
                    adv_cfg.prompt_ids_field,
                    adv_cfg.generation_logprobs_field,
                ]
            )
        return list(dict.fromkeys(fields))

    def train_fields(self, master_config: Any) -> tuple[str, ...]:
        """Return the data-plane columns a train step reads."""
        return _train_fields_for_step(
            policy_logprobs_required=self.policy_logprobs_required,
            reference_logprobs_required=self.reference_logprobs_required,
            # Score centering and sampler replay both read the captured head.
            sampler_head_required=master_config.loss_fn.score_centering
            or sampler_replay_enabled(master_config.policy["generation"]),
        )


@dataclass(frozen=True)
class AdvantageRequest:
    """One advantage-stage call, described without any payload.

    ``meta`` already names the rows; the tensors are fetched from DataPlane by
    whichever process runs the stage.
    """

    meta: KVBatchMeta
    # Optimizer step these rows belong to, carried because the training dump
    # names its file after it and the pool has no view of the controller's
    # counter. Unset when the dump is off, which is the default.
    train_step: Optional[int] = None
    # Overrides the config's policy_logprobs_required for this call, e.g. a PPO
    # critic-warmup step that ran the policy-logprob pass under in-loss filtering.
    policy_logprobs_required: Optional[bool] = None
    # Trainer weight version, used only to label GROUP_REWARDS log lines.
    trainer_version: Optional[int] = None


def _log_group_rewards(
    meta: KVBatchMeta, rewards: torch.Tensor, trainer_version: Optional[int]
) -> None:
    """Print each prompt group's rollout rewards; never raises."""
    try:
        group_rewards: dict[tuple[Any, Any], dict[str, float]] = {}
        group_ids = row_group_ids(meta)
        for row, tag in enumerate(meta.tags or []):
            if not isinstance(tag, dict) or tag.get("is_execution_padding"):
                continue
            rollout = tag.get("logical_rollout_id") or meta.sample_ids[row]
            key = (tag.get(PROMPT_IDX_TAG), group_ids[row])
            group_rewards.setdefault(key, {})[rollout] = round(float(rewards[row]), 4)
        for (prompt_idx, group_id), by_rollout in group_rewards.items():
            print(
                f"GROUP_REWARDS trainer_version={trainer_version} "
                f"prompt_idx={prompt_idx} group={group_id} n={len(by_rollout)} "
                f"rewards={sorted(by_rollout.values())}",
                flush=True,
            )
    except Exception as exc:
        # A closed or broken stream cannot report its own write failure.
        with suppress(OSError, ValueError):
            print(f"GROUP_REWARDS logging failed: {exc!r}", flush=True)


def split_meta_by_prompt_group(
    meta: KVBatchMeta, num_shards: int
) -> Optional[list[KVBatchMeta]]:
    """Split ``meta`` into at most ``num_shards`` metas of whole prompt groups.

    The group-relative estimators are only valid on complete prompt groups, so
    a split that cut one would corrupt the baseline silently instead of
    raising. This returns ``None`` -- meaning "do not shard" -- whenever the
    group layout cannot be established, and the caller falls back to one
    whole-batch call.

    Boundaries come from where ``GROUP_ID_TAG`` changes, so groups of unequal
    size are cut correctly. Deriving them from ``num_generations_per_prompt``
    instead assumed every group had exactly that many rows, which silently
    mis-cut any feature that produces variable-size groups. An even earlier
    version read ``DATASET_SOURCE_TAG``, which ``TQReplayBuffer.commit`` only
    stamps when the dataset row carries a ``dataset`` key; on a dataset without
    one the tag was absent, every split declined, and the fallback was silent
    enough that a whole 256-node run measured nothing.

    Chunks are contiguous, so concatenating the shards reproduces the original
    row order and the caller never has to rebuild a permutation. A layout that
    interleaves groups has no contiguous whole-group cut, so it declines rather
    than reordering rows behind the caller's back.
    """
    if num_shards <= 1:
        return None
    group_ids = row_group_ids(meta)
    starts = [0] + [
        i for i in range(1, len(group_ids)) if group_ids[i] != group_ids[i - 1]
    ]
    num_groups = len(starts)
    if num_groups < 2:
        return None
    if num_groups != len(set(group_ids)):
        return None
    # Balanced by group count rather than by row count: groups are equal-sized
    # in every current producer, and balancing by rows would buy a second-order
    # gain on the variable-size case only.
    groups_per_shard = -(-num_groups // num_shards)
    bounds = starts + [len(group_ids)]
    shards = [
        meta.slice(bounds[begin], bounds[min(begin + groups_per_shard, num_groups)])
        for begin in range(0, num_groups, groups_per_shard)
    ]
    return shards if len(shards) > 1 else None


@dataclass(frozen=True)
class AdvantageOutcome:
    """One call's results, every one of them already reduced to metadata.

    The stage used to hand the controller whole tensors to accumulate. It now
    hands back only what the step-close reduction actually reads, which is what
    keeps this small enough to cross a Ray RPC boundary.
    """

    meta: KVBatchMeta
    has_valid_training_tokens: bool
    num_mask_sample_filtered: int
    reward_partial: RewardPartial
    advantage_partial: AdvantagePartial
    seq_logprob_error_metrics: Optional[dict[str, float]] = None
    # Per-reason masked-row counts for this call's rows; the step-close
    # reduction sums each key across calls.
    sample_mask_metrics: Optional[dict[str, int]] = None
    # OPD's running moments, as this call's contribution rather than a total.
    opd_stat_sum: float = 0.0
    opd_stat_sumsq: float = 0.0
    opd_stat_count: int = 0
    opd_gap_sum: float = 0.0
    # Seconds spent preparing and submitting this chunk, including backpressure.
    train_data_dump_s: float = 0.0
    # What this call stored in the dump, so the controller's publish can tell a
    # missing chunk from an empty one.
    train_data_dump_receipt: Optional[ChunkReceipt] = None
    # Per-row masking and rollout statistics for this call, as plain lists (one
    # scalar per row, no token dimension; see masking_stats.py /
    # rollout_stats.py). Percentiles and per-group stats need the rows, so they
    # cannot be pre-reduced like reward_partial. The controller merges them
    # across calls and reduces them once per step.
    masking_stats: Optional[dict[str, list[list[Any]]]] = None
    rollout_stats: Optional[dict[str, list[list[Any]]]] = None


class AdvantageComputer:
    """Fetch advantage inputs, compute advantages, and write them back.

    The selected ``KVBatchMeta`` still contains complete prompt groups before
    trainer DP sharding, which is what makes the group-relative estimators
    valid here. Tensor payloads only ever move through DataPlane: this fetches
    the configured advantage input columns and writes the computed
    ``advantages`` column back under the same ``sample_ids``.
    """

    def __init__(
        self,
        dp_client: Any,
        *,
        config: AdvantageStageConfig,
        advantage_estimator: Any,
        shard_id: str = "0",
    ) -> None:
        self._dp_client = dp_client
        self._config = config
        self._advantage_estimator = advantage_estimator
        # One writer per shard, so concurrent shards never share a file; the
        # controller merges them after flush_train_data_dump.
        self._train_data_dump = (
            make_debug_writer(
                config.debug_writer,
                config.train_data_dump_dir,
                shard_id=shard_id,
                background=True,
            )
            if config.train_data_dump_dir is not None
            else None
        )
        # Rows this process dumped for _dumped_step, in add order, so the
        # loss's per-row outputs can follow them once the step has trained.
        self._dumped_step: Optional[int] = None
        self._dumped_rows: list[tuple[KVBatchMeta, torch.Tensor]] = []

    def flush_train_data_dump(self) -> None:
        """Wait until this process's dump chunks are written (before the merge)."""
        if self._train_data_dump is not None:
            self._train_data_dump.flush()

    async def dump_row_outputs(
        self,
        step: int,
        kinds: dict[str, RowOutputKind],
        untrained_sample_ids: set[str],
    ) -> list[ChunkReceipt]:
        """Add the loss's per-row outputs the policy workers wrote back to the rows dumped for ``step``.

        Call after the step's optimizer update and before its rows are cleared.
        Rows of a chunk consumed without a training forward get empty per-token
        columns and NaN per-sample columns.

        Args:
            step: Optimizer step whose dumped rows trained.
            kinds: The loss's declared outputs to add, by column name.
            untrained_sample_ids: Rows of the chunks consumed without training.

        Returns:
            Receipts for the late chunks, to be passed on to finish_step.
        """
        assert self._train_data_dump is not None
        dumped = self._dumped_rows if self._dumped_step == step else []
        self._dumped_rows = []
        receipts = []
        for meta, input_lengths in dumped:
            if untrained_sample_ids.isdisjoint(meta.sample_ids):
                data = await call_data_plane(
                    self._dp_client,
                    "get_samples",
                    sample_ids=meta.sample_ids,
                    partition_id=meta.partition_id,
                    select_fields=list(kinds),
                )
                columns = {name: tensor_field(data, name) for name in kinds}
            else:
                # A chunk trains whole or not at all.
                assert untrained_sample_ids.issuperset(meta.sample_ids)
                columns = {
                    name: torch.zeros(len(meta.sample_ids), 0)
                    if kind == "token"
                    else torch.full((len(meta.sample_ids),), torch.nan)
                    for name, kind in kinds.items()
                }
                input_lengths = torch.zeros_like(input_lengths)
            receipts.append(
                await asyncio.to_thread(
                    self._train_data_dump.add_late_chunk,
                    TrainChunk(
                        step=step,
                        sample_ids=list(meta.sample_ids),
                        tags=None,
                        input_lengths=input_lengths,
                        sequences={
                            k: v for k, v in columns.items() if kinds[k] == "token"
                        },
                        scalars={
                            k: v for k, v in columns.items() if kinds[k] == "sample"
                        },
                    ),
                )
            )
        return receipts

    async def run(self, request: AdvantageRequest) -> AdvantageOutcome:
        """Run one call's advantage stage and return its reduced results."""
        meta = request.meta
        cfg = self._config
        if request.policy_logprobs_required is not None:
            cfg = replace(
                cfg, policy_logprobs_required=request.policy_logprobs_required
            )
        adv_cfg = cfg.advantage
        logical = has_logical_owners(meta)
        if logical:
            validate_forest_estimator(self._advantage_estimator, is_ppo=cfg.is_ppo)
        input_fields = cfg.input_fields()
        if meta.fields is not None and "is_placeholder" in meta.fields:
            input_fields.append("is_placeholder")
        repeated_batch_fields = list(adv_cfg.repeated_batch_fields)
        if not cfg.is_ppo and cfg.algo.adv_estimator.name == "gdpo":
            component_fields = get_gdpo_reward_component_keys(
                dict.fromkeys(meta.fields or [])
            )
            if len(component_fields) < 2:
                raise ValueError(
                    "GDPO requires multiple reward/<name> columns in the rollout payload"
                )
            repeated_batch_fields = list(
                dict.fromkeys([*repeated_batch_fields, *component_fields])
            )
            input_fields = list(dict.fromkeys([*input_fields, *component_fields]))
        if logical and adv_cfg.prompt_ids_field not in input_fields:
            input_fields.append(adv_cfg.prompt_ids_field)

        data = await call_data_plane(
            self._dp_client,
            "get_samples",
            sample_ids=meta.sample_ids,
            partition_id=meta.partition_id,
            select_fields=input_fields,
        )

        # Group by the group a row was generated in, not by its prompt tokens.
        # Two groups can carry identical prompt text -- DAPO-Math-17k stores
        # each prompt 100 times -- and the token key gave them one shared
        # baseline whenever they landed in the same call, so the result moved
        # with chunk boundaries and with how the shards fell.
        group_ids = row_group_ids(meta)
        if logical:
            assert meta.tags is not None
            if any(
                group_id != tag.get("dispatch_group_id")
                for group_id, tag in zip(group_ids, meta.tags, strict=True)
            ):
                raise ValueError(
                    "Forest dispatch identity disagrees with the prompt-group tag"
                )
        prompt_ids = group_index_column(group_ids)
        rewards = squeeze_trailing_unit_dim(
            tensor_field(data, adv_cfg.reward_field)
        ).float()
        if cfg.log_group_rewards:
            _log_group_rewards(meta, rewards, request.trainer_version)
        # Scale before baselines/metrics; keep DataPlane rewards raw for replay.
        repeated_batch = BatchedDataDict({"total_reward": rewards})
        for field_name in repeated_batch_fields:
            repeated_batch[field_name] = squeeze_trailing_unit_dim(
                tensor_field(data, field_name)
            )
        repeated_batch = scale_rewards(repeated_batch, cfg.algo.reward_scaling)
        rewards = repeated_batch["total_reward"]
        token_mask = tensor_field(data, adv_cfg.token_mask_field).float()
        sample_mask = squeeze_trailing_unit_dim(
            tensor_field(data, adv_cfg.sample_mask_field)
        ).float()
        mask_sample = squeeze_trailing_unit_dim(
            tensor_field(data, adv_cfg.mask_sample_field)
        ).bool()
        truncated = squeeze_trailing_unit_dim(
            tensor_field(data, adv_cfg.truncated_field)
        ).bool()

        # Shape after scaling; token_mask counts generated tokens on both producers.
        rewards = apply_reward_shaping(
            BatchedDataDict(
                {
                    "total_reward": rewards,
                    "response_token_lengths": token_mask.sum(dim=-1).long(),
                    "truncated": truncated,
                }
            ),
            cfg.algo.reward_shaping,
        )["total_reward"]

        has_response_tokens = token_mask[:, 1:].bool().any(dim=-1)
        # A context-only segment has no physical loss row, but its empty mask
        # must not invalidate an owner whose other segments have training tokens.
        owner_sample_mask = sample_mask
        if logical:
            assert meta.tags is not None
            owner_rows = sample_mask.new_tensor(
                [not tag.get("is_execution_padding", True) for tag in meta.tags],
                dtype=torch.bool,
            )
            owner_sample_mask = torch.where(
                owner_rows & ~has_response_tokens, 1.0, sample_mask
            )
        # Rejection placeholders have zero sample weight, so
        # num_masked_seqs_by_loss_multiplier includes them.
        mask_batch = BatchedDataDict(
            {
                "loss_multiplier": owner_sample_mask,
                "truncated": truncated,
                "mask_sample": mask_sample,
            }
        )
        overlong_rows, normalize_rows, row_agents = agent_override_rows(
            cfg.algo, meta.tags, len(meta.sample_ids)
        )
        overlong_filtering = (
            overlong_rows if overlong_rows is not None else cfg.algo.overlong_filtering
        )
        sample_mask_metrics, num_mask_sample_filtered = _apply_async_sample_masks(
            mask_batch, overlong_filtering=overlong_filtering
        )
        if overlong_rows is not None:
            # One key per configured agent in every record: the step reduction
            # sums records key by key.
            filtered = truncated & overlong_rows & (owner_sample_mask != 0)
            for agent in cfg.algo.agent_overrides:
                sample_mask_metrics[
                    f"num_masked_seqs_by_overlong_filtering/{agent}"
                ] = int(
                    sum(
                        1
                        for row_agent, row_filtered in zip(
                            row_agents, filtered.tolist(), strict=True
                        )
                        if row_agent == agent and row_filtered
                    )
                )
            sample_mask_metrics["num_rows_without_agent_tag"] = sum(
                1 for agent in row_agents if agent is None
            )
        final_sample_mask = mask_batch["loss_multiplier"]

        owner_batch = None
        if logical:
            original_prompts = tensor_field(data, adv_cfg.prompt_ids_field)
            # Preserve equality when padding would alias [x] and [x, 0].
            prompt_lengths = original_prompts.new_tensor(
                [row.numel() for row in data[adv_cfg.prompt_ids_field].unbind()]
            )
            original_prompts = torch.cat(
                (prompt_lengths.unsqueeze(-1), original_prompts), dim=1
            )
            owner_batch = build_logical_owner_batch(
                meta,
                prompt_ids=original_prompts,
                rewards=rewards,
                sample_mask=final_sample_mask,
                expected_group_size=cfg.algo.num_generations_per_prompt,
                live_mask=sample_mask if cfg.finalizer_masks_rows else None,
                failure_scope=cfg.owner_failure_scope,
            )
            # Any flagged segment filters its owner; padding has no owner.
            num_mask_sample_filtered = (
                owner_batch.row_owner[mask_sample & (owner_batch.row_owner >= 0)]
                .unique()
                .numel()
            )
            # Owner scope: environment and overlong filtering mask every row of
            # the owner. Row scope: rows fail alone. Rows the finalizer masked
            # inside a valid owner stay masked.
            row_mask = final_sample_mask
            final_sample_mask = owner_batch.fanout(owner_batch.valid_mask)
            if cfg.owner_failure_scope == "row":
                final_sample_mask = final_sample_mask * row_mask
            elif cfg.finalizer_masks_rows:
                final_sample_mask = final_sample_mask * sample_mask

        final_sample_mask = final_sample_mask * has_response_tokens
        pre_seq_error_sample_mask = final_sample_mask.clone()

        seq_error_metrics: Optional[dict[str, float]] = None
        # Match the legacy path: whenever real policy logprobs are available,
        # report sequence-level generation/training mismatch. A threshold adds
        # masking; leaving it unset keeps this metrics-only.
        if cfg.policy_logprobs_required:
            # Full KL compares unfiltered policy with possibly filtered rollout
            # logprobs. Their normalization gap remains diagnostic.
            seq_logprob_error_threshold = (
                None if cfg.opd_full_enabled else cfg.algo.seq_logprob_error_threshold
            )
            masking_data = BatchedDataDict(
                {
                    "token_mask": token_mask,
                    "sample_mask": final_sample_mask,
                    "prev_logprobs": tensor_field(
                        data,
                        adv_cfg.policy_logprobs_field,
                    ),
                    "generation_logprobs": tensor_field(
                        data,
                        adv_cfg.generation_logprobs_field,
                    ),
                }
            )
            num_valid_seqs_before = float(
                ((token_mask[:, 1:] * final_sample_mask.unsqueeze(-1)).sum(dim=-1) > 0)
                .sum()
                .item()
            )
            seq_error_metrics = compute_and_apply_seq_logprob_error_masking(
                train_data=masking_data,
                rewards=rewards,
                seq_logprob_error_threshold=seq_logprob_error_threshold,
                filtering_on=cfg.filtering_on,
                # Row scope tests each segment alone instead of pooling its owner.
                row_owner=(
                    owner_batch.row_owner
                    if owner_batch is not None and cfg.owner_failure_scope == "owner"
                    else None
                ),
            )
            final_sample_mask = masking_data["sample_mask"]
            num_valid_seqs_after = float(
                ((token_mask[:, 1:] * final_sample_mask.unsqueeze(-1)).sum(dim=-1) > 0)
                .sum()
                .item()
            )
            seq_error_metrics["num_masked_seqs_by_logprob_error"] = (
                seq_error_metrics.pop("num_masked_seqs")
            )
            seq_error_metrics["_num_valid_seqs_before"] = num_valid_seqs_before
            seq_error_metrics["_num_valid_seqs_after"] = num_valid_seqs_after
            # This pass never runs with seq_logprob_error_in_loss, so this count is
            # always pre-training and disjoint from the reasons attributed above.
            sample_mask_metrics["num_masked_seqs_total"] += int(
                seq_error_metrics["num_masked_seqs_by_logprob_error"]
            )

        if owner_batch is not None:
            owned_rows = owner_batch.row_owner >= 0
            owner_batch = replace(
                owner_batch,
                valid_mask=torch.zeros_like(owner_batch.valid_mask).scatter_reduce_(
                    0,
                    owner_batch.row_owner[owned_rows],
                    final_sample_mask[owned_rows],
                    reduce="amax",
                ),
            )
        mask = token_mask * final_sample_mask.unsqueeze(-1)
        # Binary participation (grpo._binary_participation): include and
        # exclude_infra vote by dataset weight, as the other trainers do
        # (grpo._include_valid_mask); exclude by the final loss weight. See
        # "Masked rewards in advantage statistics" in docs/guides/grpo.md.
        # PPO's GAE ignores valid_mask.
        participation = final_sample_mask
        if not cfg.is_ppo and _votes_by_dataset_weight(cast(GRPOConfig, cfg.algo)):
            participation = sample_mask
        advantage_valid_mask = _binary_participation(participation)

        repeated_batch["total_reward"] = rewards

        kwargs: dict[str, torch.Tensor] = {}
        if cfg.policy_logprobs_required:
            policy_logprobs = tensor_field(data, adv_cfg.policy_logprobs_field)
            if cfg.teacher_logprobs_required:
                kwargs["prev_logprobs"] = policy_logprobs
            else:
                kwargs["logprobs_policy"] = policy_logprobs
        if cfg.reference_logprobs_required:
            kwargs["logprobs_reference"] = tensor_field(
                data,
                adv_cfg.reference_logprobs_field,
            )
        if cfg.teacher_logprobs_required:
            kwargs["teacher_logprobs"] = tensor_field(
                data,
                adv_cfg.teacher_logprobs_field,
            )
        if cfg.is_ppo:
            kwargs["values"] = tensor_field(data, adv_cfg.values_field)

        gae_mask = mask
        if cfg.is_ppo and cfg.algo.masked_reward_policy == "include":
            real_rows = (
                (owner_batch.row_owner >= 0).to(token_mask.dtype)
                if owner_batch is not None
                else torch.ones_like(final_sample_mask)
            )
            gae_mask = token_mask * real_rows.unsqueeze(-1)

        # Training predicts token t from position t - 1, so token_mask[:, 1:]
        # is the exact mask used when global_valid_toks and the loss are built.
        has_valid_training_tokens = bool(mask[:, 1:].bool().any().item())
        # Value-model estimators (GAE) hand back the regression target alongside
        # the advantages; the group-relative ones return a bare tensor.
        returns: Optional[torch.Tensor] = None
        # PPO runs GAE per physical row with its own values (below); the
        # group-relative estimators compute one advantage per logical owner.
        if has_valid_training_tokens and owner_batch is not None and not cfg.is_ppo:
            rows = owner_batch.representative_rows
            owner_participation = torch.zeros_like(
                owner_batch.valid_mask
            ).scatter_reduce_(
                0,
                owner_batch.row_owner[owned_rows],
                advantage_valid_mask[owned_rows],
                reduce="amax",
            )
            owner_kwargs: dict[str, torch.Tensor] = {}
            if normalize_rows is not None:
                owner_kwargs["normalize_rows"] = normalize_rows[rows]
            if isinstance(
                self._advantage_estimator, ReinforcePlusPlusAdvantageEstimator
            ):
                # A loss-masked owner can still vote in its group's baseline,
                # but only surviving next-token targets weight global whitening.
                owner_kwargs["normalization_mask"] = owner_batch.action_token_counts(
                    mask[:, 1:]
                ).unsqueeze(-1)
            owner_advantages = self._advantage_estimator.compute_advantage(
                prompt_ids=owner_batch.group_ids,
                rewards=rewards[rows],
                mask=owner_batch.valid_mask.unsqueeze(-1),
                valid_mask=owner_participation,
                **owner_kwargs,
            )
            if (
                owner_advantages.shape != (len(rows), 1)
                or not torch.isfinite(owner_advantages).all()
            ):
                raise ValueError(
                    "The estimator must return one finite advantage per Forest owner"
                )
            # Clip one value per rollout before fanout, preserving zero values
            # for filtered owners and ownerless execution padding.
            assert isinstance(cfg.algo, GRPOConfig)
            owner_advantages = _clip_grpo_advantages(owner_advantages, cfg.algo)
            owner_advantages = owner_advantages * owner_batch.valid_mask.unsqueeze(-1)
            advantages = owner_batch.fanout(owner_advantages[:, 0]).unsqueeze(
                -1
            ).expand_as(mask) * final_sample_mask.unsqueeze(-1)
        elif has_valid_training_tokens:
            if normalize_rows is not None:
                kwargs["normalize_rows"] = normalize_rows
            result = self._advantage_estimator.compute_advantage(
                prompt_ids=prompt_ids,
                rewards=rewards,
                mask=gae_mask,
                repeated_batch=repeated_batch,
                valid_mask=advantage_valid_mask,
                normalization_mask=token_mask * advantage_valid_mask.unsqueeze(-1),
                **kwargs,
            )
            if cfg.is_ppo:
                advantages, returns = result
                advantages = torch.where(mask.bool(), advantages, 0.0)
            else:
                advantages = result
        else:
            advantages = torch.zeros_like(mask)
            if cfg.is_ppo:
                returns = torch.zeros_like(mask)

        if cfg.message_level_advantage_penalties_enabled:
            # Sequence-error filtering and the pre-existing sample mask remain
            # authoritative: a message penalty must not make a filtered token
            # trainable again.
            valid_tokens = mask.bool()
            advantages = apply_message_level_advantage_penalties(
                advantages,
                invalid_tool_call_mask=(
                    tensor_field(data, adv_cfg.invalid_tool_call_mask_field).bool()
                    & valid_tokens
                ),
                malformed_thinking_mask=(
                    tensor_field(data, adv_cfg.malformed_thinking_mask_field).bool()
                    & valid_tokens
                ),
                invalid_tool_call_advantage=cfg.algo.invalid_tool_call_advantage,
                malformed_thinking_advantage=cfg.algo.malformed_thinking_advantage,
            )

        masking_stats = rollout_stats = None
        if not logical:
            masking_stats = new_masking_stats_accumulator()
            accumulate_masking_stats(
                masking_stats,
                prompt_ids=prompt_ids,
                rewards=rewards,
                sample_mask=sample_mask,
                is_placeholder=(
                    tensor_field(data, "is_placeholder")
                    if "is_placeholder" in data.keys()
                    else torch.zeros_like(sample_mask, dtype=torch.bool)
                ),
                mask_sample=mask_sample,
                truncated=truncated,
                overlong_filtering=overlong_filtering,
                pre_seq_error_sample_mask=pre_seq_error_sample_mask,
                final_sample_mask=final_sample_mask,
                baseline_mask=advantage_valid_mask,
            )
            rollout_stats = new_rollout_stats_accumulator()
            accumulate_rollout_stats(
                rollout_stats,
                prompt_ids=prompt_ids,
                rewards=rewards,
                sample_mask=final_sample_mask,
                token_mask=token_mask,
                truncated=truncated,
                # Optional: the seq_len metrics are skipped for a step whose rows
                # carry no lengths.
                seq_lens=(
                    tensor_field(data, INPUT_LENGTHS)
                    if INPUT_LENGTHS in data.keys()
                    else None
                ),
                baseline_mask=advantage_valid_mask,
            )
        metric_rows = (
            owner_batch.representative_rows if owner_batch is not None else slice(None)
        )
        reward_partial = RewardPartial.from_rows(
            rewards[metric_rows],
            owner_batch.valid_mask if owner_batch is not None else final_sample_mask,
        )
        opd_stat_sum = 0.0
        opd_stat_sumsq = 0.0
        opd_stat_count = 0
        opd_gap_sum = 0.0
        if cfg.teacher_logprobs_required:
            valid = torch.masked_select(advantages, mask.bool()).detach().double()
            opd_stat_sum = float(valid.sum())
            opd_stat_sumsq = float((valid * valid).sum())
            opd_stat_count = int(valid.numel())
            # Pooled over the same tokens as the advantage; the gap metric must
            # not change when TROPD or the global baseline reshapes the advantage.
            raw_gap = torch.masked_select(
                kwargs["teacher_logprobs"] - kwargs["prev_logprobs"], mask.bool()
            )
            opd_gap_sum = float(raw_gap.detach().double().sum())

        # OPD accumulates its statistics from the estimator output above. The
        # ordinary advantage metrics and policy training use the clipped values,
        # matching the legacy paths.
        if not cfg.is_ppo and owner_batch is None:
            assert isinstance(cfg.algo, GRPOConfig)
            advantages = _clip_grpo_advantages(advantages, cfg.algo)
        response_advantages = torch.masked_select(advantages, mask.bool())
        advantage_partial = AdvantagePartial.from_values(response_advantages)

        train_data_dump_s = 0.0
        train_data_dump_receipt = None
        if self._train_data_dump is not None:
            assert request.train_step is not None
            dump_started = time.perf_counter()
            # Jagged on purpose: the writer trims each row to input_lengths itself.
            sequences = {
                "token_ids": data[INPUT_IDS],
                "token_loss_mask": token_mask,
                "advantages": advantages,
                "generation_logprobs": data[adv_cfg.generation_logprobs_field],
            }
            if cfg.policy_logprobs_required:
                sequences["prev_logprobs"] = data[adv_cfg.policy_logprobs_field]
            if cfg.teacher_logprobs_required:
                sequences["teacher_logprobs"] = kwargs["teacher_logprobs"]
            if cfg.reference_logprobs_required:
                sequences["reference_logprobs"] = kwargs["logprobs_reference"]
            if cfg.is_ppo:
                sequences["values"] = kwargs["values"]
            if returns is not None:
                sequences["returns"] = returns
            train_data_dump_receipt = await asyncio.to_thread(
                self._train_data_dump.add_chunk,
                TrainChunk(
                    step=request.train_step,
                    sample_ids=list(meta.sample_ids),
                    tags=meta.tags,
                    input_lengths=tensor_field(data, INPUT_LENGTHS),
                    sequences=sequences,
                    scalars={
                        "sample_loss_mask": final_sample_mask,
                        "pre_seq_error_sample_loss_mask": pre_seq_error_sample_mask,
                        "rewards": rewards,
                        # Raw column: jagged when the chunk mixes prompt
                        # lengths, so rows carry no zero padding. Not the
                        # group-index key the estimator reduces over.
                        "prompt_ids": data[adv_cfg.prompt_ids_field],
                    },
                ),
            )
            if self._dumped_step != request.train_step:
                self._dumped_step = request.train_step
                self._dumped_rows = []
            self._dumped_rows.append((meta, tensor_field(data, INPUT_LENGTHS)))
            train_data_dump_s = time.perf_counter() - dump_started

        fields_to_put = {adv_cfg.output_field: advantages}
        if not torch.equal(final_sample_mask, sample_mask):
            fields_to_put[adv_cfg.sample_mask_field] = final_sample_mask
        new_fields = [adv_cfg.output_field]
        extra_fields = cfg.objective_reduction.prepare_batch(
            sample_ids=meta.sample_ids,
            token_mask=token_mask,
            sample_mask=final_sample_mask,
            # PPO's num_generations_per_prompt is a sampling knob, not a group
            # guarantee, and no reduction groups responses under PPO. Forest
            # owners span several rows; build_logical_owner_batch already
            # checked their group sizes.
            expected_group_size=(
                None
                if cfg.is_ppo or owner_batch is not None
                else cfg.algo.num_generations_per_prompt
            ),
            # Forest groups every segment of every owner in a dispatch group,
            # like the baseline; padding rows fan out to group 0 with no mass.
            group_indices=(
                owner_batch.fanout(owner_batch.group_ids.squeeze(-1))
                if owner_batch is not None
                else prompt_ids.squeeze(-1)
            ),
        )
        fields_to_put.update(extra_fields)
        new_fields.extend(extra_fields)
        if returns is not None:
            fields_to_put[adv_cfg.returns_field] = returns
            new_fields.append(adv_cfg.returns_field)

        await call_data_plane(
            self._dp_client,
            "put_samples",
            offload_sync=True,
            sample_ids=meta.sample_ids,
            partition_id=meta.partition_id,
            fields=fields_for_put(meta, fields_to_put),
        )
        return AdvantageOutcome(
            meta=meta.with_fields(new_fields),
            has_valid_training_tokens=has_valid_training_tokens,
            num_mask_sample_filtered=num_mask_sample_filtered,
            reward_partial=reward_partial,
            advantage_partial=advantage_partial,
            seq_logprob_error_metrics=seq_error_metrics,
            # The reason counts are per physical row, but a Forest batch masks
            # owners whole and its execution padding arrives masked, so they
            # would misreport it.
            sample_mask_metrics=None if logical else sample_mask_metrics,
            opd_stat_sum=opd_stat_sum,
            opd_stat_sumsq=opd_stat_sumsq,
            opd_stat_count=opd_stat_count,
            opd_gap_sum=opd_gap_sum,
            train_data_dump_s=train_data_dump_s,
            train_data_dump_receipt=train_data_dump_receipt,
            masking_stats=stats_accumulator_to_rpc(masking_stats)
            if masking_stats is not None
            else None,
            rollout_stats=stats_accumulator_to_rpc(rollout_stats)
            if rollout_stats is not None
            else None,
        )
