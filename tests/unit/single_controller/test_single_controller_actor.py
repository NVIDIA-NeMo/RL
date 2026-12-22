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

"""Tests for SingleController initialization and pump lifecycle."""

import asyncio
import json
import math
import threading
from collections import deque
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest
import torch
from ray.exceptions import ActorDiedError
from tensordict import TensorDict

import nemo_rl.algorithms.single_controller as single_controller
from nemo_rl.algorithms.advantage_estimator import (
    AdvEstimatorConfig,
    GAEConfig,
    GeneralizedAdvantageEstimator,
    OPDAdvantageEstimator,
)
from nemo_rl.algorithms.async_utils.replay_buffer import (
    DATA_PLANE_CHECKPOINT_DIR,
    REPLAY_BUFFER_METADATA_FILENAME,
    REPLAY_BUFFER_METADATA_SCHEMA_VERSION,
    DataPlaneCheckpointBarrier,
    TQReplayBuffer,
)
from nemo_rl.algorithms.async_utils.staleness_sampler import (
    BaseSampler,
    CustomSamplerConfig,
    InOrderSampler,
    QueueRecycleSampler,
    ReadyFirstSampler,
    ReadyFirstSamplerConfig,
    WeightFifoSamplerConfig,
    WindowedSampler,
)
from nemo_rl.algorithms.grpo import (
    GRPOConfig,
    RewardScalingConfig,
    _create_advantage_estimator,
    _initial_grpo_save_state,
    exclude_infra_policy_kinds,
)
from nemo_rl.algorithms.loss import ClippedPGLossConfig, ClippedPGLossFn
from nemo_rl.algorithms.loss.interfaces import make_objective_reduction
from nemo_rl.algorithms.metric_utils import SetupTimingMetrics
from nemo_rl.algorithms.ppo import PPOConfig
from nemo_rl.algorithms.single_controller import (
    RolloutRuntimeState,
    SingleControllerActor,
    _pooled_opd_metrics,
)
from nemo_rl.algorithms.single_controller_utils.advantage_stage import (
    AdvantageComputer,
    AdvantageStageConfig,
    _train_fields_for_step,
)
from nemo_rl.algorithms.single_controller_utils.config import (
    AdvantageConfig,
    AsyncRLConfig,
    ForestConfig,
    ForestConfigDisabled,
    MasterConfig,
    TokenCaptureConfig,
    logprob_passes_required,
    resolve_grpo_chunk_alignment,
    resolve_grpo_group_multiple,
    resolve_ppo_chunk_alignment,
    validate_single_controller_config,
)
from nemo_rl.algorithms.single_controller_utils.debug_writer import (
    ChunkReceipt,
    DebugWriterConfig,
    JsonDebugWriter,
    TrainChunk,
)
from nemo_rl.algorithms.single_controller_utils.masking_stats import (
    new_masking_stats_accumulator,
)
from nemo_rl.algorithms.single_controller_utils.rollout_stats import (
    new_rollout_stats_accumulator,
)
from nemo_rl.algorithms.single_controller_utils.step_assembly import ShortfallCredit
from nemo_rl.algorithms.single_controller_utils.utils import tensor_field
from nemo_rl.data.multimodal_utils import WIRE_MULTIMODAL_FIELDS
from nemo_rl.data_plane import DATA_PLANE_CHECKPOINT_SCHEMA_VERSION, KVBatchMeta
from nemo_rl.data_plane.schema import (
    DP_TRAIN_FIELDS,
    DP_VALUE_TRAIN_FIELDS,
    GROUP_ID_TAG,
    GROUP_TOKEN_MEAN_WEIGHT,
    ROLLOUT_METRICS,
    ROUTER_EXCLUDED_ROWS,
    SAMPLER_TOPK_FIELDS,
)
from nemo_rl.data_plane.tq_token_sink import MEDIA_STAGING_FIELDS, STAGING_FIELDS
from nemo_rl.data_plane.worker_mixin import TQWorkerMixin
from nemo_rl.distributed.batched_data_dict import BatchedDataDict
from nemo_rl.experience.failures import RolloutStall
from nemo_rl.experience.rollout_reassembler_actor import RolloutReassemblerActor
from nemo_rl.experience.rollout_recovery import RolloutRecoveryLedger
from nemo_rl.experience.rollouts import infra_failure_flags
from nemo_rl.models.generation.sglang.sglang_generation import SGLangGeneration
from nemo_rl.models.generation.vllm.vllm_worker_async import (
    VllmAsyncGenerationWorkerImpl,
)
from nemo_rl.utils.checkpoint import CheckpointingConfig
from nemo_rl.utils.logger import LoggerConfig
from nemo_rl.utils.timer import TimeoutChecker, Timer
from nemo_rl.weight_sync.sglang_weight_synchronizer import (
    SGLangColocatedWeightSynchronizer,
    SGLangDisaggregatedWeightSynchronizer,
)
from tests.unit.single_controller._dp_fakes import _ReadyGroupBuffer
from tests.unit.single_controller._rollout_checkpoints import (
    attach_rollout_checkpointing,
)


def test_train_fields_add_the_sampler_topk_for_score_centering():
    without = _train_fields_for_step(
        policy_logprobs_required=True,
        reference_logprobs_required=False,
        sampler_head_required=False,
    )
    with_topk = _train_fields_for_step(
        policy_logprobs_required=True,
        reference_logprobs_required=False,
        sampler_head_required=True,
    )
    assert "reference_policy_logprobs" not in without
    assert with_topk == without + SAMPLER_TOPK_FIELDS


class FakeWeightSynchronizer:
    pass


def _data_plane_config(backend: str = "simple") -> dict[str, Any]:
    config: dict[str, Any] = {
        "enabled": True,
        "impl": "transfer_queue",
        "backend": backend,
    }
    return config


class _InitBuffer:
    """Minimal non-optional TQ buffer contract for actor-init tests."""

    def __init__(self) -> None:
        self.checkpoint_barrier: DataPlaneCheckpointBarrier | None = None
        self.trainer_version_fn: Callable[[], int] | None = None

    def set_trainer_version_provider(self, provider: Callable[[], int]) -> None:
        self.trainer_version_fn = provider

    def set_data_plane_checkpoint_barrier(
        self, barrier: DataPlaneCheckpointBarrier
    ) -> None:
        self.checkpoint_barrier = barrier


class _InitRolloutManager:
    """Minimal rollout-manager contract for actor-init tests."""

    def __init__(self, tq_buffer: _InitBuffer) -> None:
        self._tq_buffer = tq_buffer
        self.next_nemo_gym_task_index = 0
        self.recovery_ledger = RolloutRecoveryLedger()
        self.checkpoint_barrier: DataPlaneCheckpointBarrier | None = None

    def set_next_nemo_gym_task_index(self, value: int) -> None:
        self.next_nemo_gym_task_index = value

    def set_data_plane_checkpoint_barrier(
        self, barrier: DataPlaneCheckpointBarrier
    ) -> None:
        self.checkpoint_barrier = barrier


def _checkpointing_config(tmp_path) -> CheckpointingConfig:
    """Minimal checkpointing block for actors built through __init__."""
    return CheckpointingConfig.model_construct(
        enabled=False,
        checkpoint_dir=str(tmp_path / "checkpoints"),
        metric_name=None,
        higher_is_better=True,
        keep_top_k=None,
        save_period=10,
        save_optimizer=True,
        checkpoint_must_save_by=None,
    )


def _grpo_master_config(tmp_path) -> MasterConfig:
    """A minimal GRPO MasterConfig the real __init__ accepts."""
    return MasterConfig.model_construct(
        data={"max_input_seq_length": None, "shuffle": False, "train": []},
        data_plane=_data_plane_config(),
        policy={
            "train_global_batch_size": 8,
            "generation": {
                "top_k": None,
                "top_p": 1.0,
                "top_logprobs": 0,
                "colocated": {"enabled": False},
            },
        },
        grpo=GRPOConfig.model_construct(
            num_prompts_per_step=2,
            num_generations_per_prompt=4,
        ),
        loss_fn=ClippedPGLossConfig(force_on_policy_ratio=False),
        async_rl=AsyncRLConfig(
            min_groups_for_streaming_train=1,
            max_buffered_rollouts=4,
        ),
        logger=LoggerConfig.model_construct(),
        env={},
        checkpointing=_checkpointing_config(tmp_path),
    )


def _actor_args_for_init(**overrides) -> SimpleNamespace:
    """Minimal actor args for a controller built through the real __init__."""
    tq_buffer = _InitBuffer()
    args = dict(
        partition_id="rollout_data",
        dp_client=None,
        gen_handle=SimpleNamespace(
            worker_group=SimpleNamespace(workers=[], dp_leader_worker_indices=[])
        ),
        trainer_handle=SimpleNamespace(
            worker_group=SimpleNamespace(workers=[]),
            add_data_plane_snapshot_source=lambda actor: None,
            add_data_plane_snapshot_fn=lambda fn: None,
        ),
        value_handle=None,
        teacher_worker_groups=None,
        dataloader=None,
        weight_synchronizer=FakeWeightSynchronizer(),
        advantage_estimator=None,
        loss_fn=None,
        tq_buffer=tq_buffer,
        rollout_manager=_InitRolloutManager(tq_buffer),
        env_handles={},
        val_dataloader=None,
        val_env_handles=None,
        fleet_monitor=None,
        generation_router=None,
        train_cluster=None,
        inference_cluster=None,
        save_state=_initial_grpo_save_state(),
        last_checkpoint_path=None,
        finalizer_actors=[],
        storage_units=(),
        advantage_actors=[],
        data_plane_checkpoint_metadata=None,
        partition_includes_multimodal_fields=False,
        bootstrap_identity=None,
        rollout_checkpoint_load_metrics=None,
        restored_from_rollout_snapshot=False,
        ppo_group_multiple=1,
        ppo_min_remaining_groups=0,
        forest_step_row_multiple=1,
        trainer_warmup_kwargs=None,
        grpo_group_multiple=1,
    )
    args.update(overrides)
    return SimpleNamespace(**args)


def _init_controller(master_config, actor_args):
    controller_cls = SingleControllerActor.__ray_metadata__.modified_class
    return controller_cls(
        master_config=master_config,
        actor_args=actor_args,
        setup_timing_metrics=SetupTimingMetrics(),
    )


class _TwoVersionQueueSampler(QueueRecycleSampler):
    def __init__(self, buffer: TQReplayBuffer) -> None:
        super().__init__(buffer, max_staleness_versions=2)


@pytest.mark.parametrize(
    "sampler",
    [
        CustomSamplerConfig(
            target="nemo_rl.algorithms.async_utils.staleness_sampler:QueueRecycleSampler",
            max_staleness_versions=2,
        ),
        CustomSamplerConfig(target=f"{__name__}:_TwoVersionQueueSampler"),
    ],
    ids=["explicit-bound", "constructor-bound"],
)
def test_custom_queue_concurrency_uses_effective_bound(
    sampler: CustomSamplerConfig, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(single_controller, "Logger", lambda _: MagicMock())
    config = _grpo_master_config(tmp_path)
    config.grpo.max_num_epochs = None
    config.async_rl.sampler = sampler
    config.async_rl.min_groups_for_streaming_train = config.grpo.num_prompts_per_step
    args = _actor_args_for_init(tq_buffer=MagicMock(spec=TQReplayBuffer))
    config.async_rl.max_inflight_prompts = 6
    with pytest.warns(UserWarning, match="max_inflight_prompts"):
        _init_controller(config, args)

    config.async_rl.max_inflight_prompts = 9
    with pytest.raises(ValueError, match="max_inflight_prompts"):
        _init_controller(config, args)


def test_ready_version_provider_uses_live_restored_trainer_clock(
    monkeypatch, tmp_path
) -> None:
    monkeypatch.setattr(single_controller, "Logger", lambda _: MagicMock())
    args = _actor_args_for_init()
    args.save_state.trainer_version = 7
    args.save_state.current_step = 5
    ctrl = _init_controller(_grpo_master_config(tmp_path), args)
    provider = args.tq_buffer.trainer_version_fn
    assert provider is not None
    assert provider() == 7
    ctrl._trainer_version = 8
    assert provider() == 8


@pytest.mark.parametrize(
    ("packed", "dynamic", "expected_groups"),
    [(False, False, 2), (True, False, 1), (False, True, 1)],
)
def test_ppo_group_multiple_requires_complete_microbatches(
    packed: bool, dynamic: bool, expected_groups: int
) -> None:
    config = MasterConfig.model_construct(
        ppo=PPOConfig(num_prompts_per_step=32, num_generations_per_prompt=16),
        policy={
            "train_micro_batch_size": 4,
            "logprob_batch_size": 4,
            "dynamic_batching": {"enabled": dynamic},
            "sequence_packing": {"enabled": packed},
        },
        value={
            "train_micro_batch_size": 1,
            "dynamic_batching": {"enabled": True},
        },
        async_rl=AsyncRLConfig(min_groups_for_streaming_train=expected_groups),
    )
    assert resolve_ppo_chunk_alignment(config, 8, 8)[0] == expected_groups


@pytest.mark.parametrize(
    ("num_prompts_per_step", "min_groups", "chunk_cap", "error"),
    [
        (32, 1, None, "min_groups_for_streaming_train"),
        (3, 2, None, "num_prompts_per_step"),
        # The cap becomes the sampler's max_prompt_groups, and tail-aware
        # selection refuses an unaligned max. The uncapped max is
        # target - dispatched, which stays aligned because the target is and
        # every chunk is, so only a cap can break the invariant -- and it would
        # break it on the first select, with the allocation already up.
        (32, 2, 3, "max_groups_for_streaming_train"),
    ],
)
def test_ppo_chunk_validation_rejects_incomplete_chunks(
    num_prompts_per_step: int, min_groups: int, chunk_cap: int | None, error: str
) -> None:
    config = MasterConfig.model_construct(
        ppo=PPOConfig(
            num_prompts_per_step=num_prompts_per_step,
            num_generations_per_prompt=16,
        ),
        policy={
            "train_micro_batch_size": 4,
            "dynamic_batching": {"enabled": False},
        },
        value={
            "train_micro_batch_size": 1,
            "dynamic_batching": {"enabled": True},
        },
        async_rl=AsyncRLConfig(
            min_groups_for_streaming_train=min_groups,
            max_groups_for_streaming_train=chunk_cap,
        ),
    )
    with pytest.raises(ValueError, match=error):
        resolve_ppo_chunk_alignment(config, 8, 8)


def test_ppo_accepts_a_chunk_cap_aligned_to_the_dp_layout() -> None:
    config = MasterConfig.model_construct(
        ppo=PPOConfig(num_prompts_per_step=32, num_generations_per_prompt=16),
        policy={
            "train_micro_batch_size": 4,
            "dynamic_batching": {"enabled": False},
        },
        value={
            "train_micro_batch_size": 1,
            "dynamic_batching": {"enabled": True},
        },
        async_rl=AsyncRLConfig(
            min_groups_for_streaming_train=2,
            max_groups_for_streaming_train=4,
        ),
    )

    # An aligned cap is accepted and leaves the alignment it would have had
    # uncapped: group multiple 2, tail floor (2 + 1) // 2.
    assert resolve_ppo_chunk_alignment(config, 8, 8) == (2, 1)


def test_ppo_chunk_validation_accepts_complete_chunks() -> None:
    config = MasterConfig.model_construct(
        ppo=PPOConfig(num_prompts_per_step=32, num_generations_per_prompt=16),
        policy={
            "train_micro_batch_size": 4,
            "dynamic_batching": {"enabled": False},
        },
        value={
            "train_micro_batch_size": 1,
            "dynamic_batching": {"enabled": True},
        },
        async_rl=AsyncRLConfig(min_groups_for_streaming_train=2),
    )
    assert resolve_ppo_chunk_alignment(config, 8, 8) == (2, 1)


@pytest.mark.parametrize("forest", [False, True])
def test_ppo_chunk_alignment_skips_group_counts_under_forest(forest: bool) -> None:
    """Forest chunks are aligned by execution padding, not by group count."""
    packed = {
        "dynamic_batching": {"enabled": False},
        "sequence_packing": {"enabled": True},
    }
    config = MasterConfig.model_construct(
        # Six one-row groups do not split into DP=4 shards by group count.
        ppo=PPOConfig(num_prompts_per_step=6, num_generations_per_prompt=1),
        policy=packed,
        value=packed,
        async_rl=AsyncRLConfig(min_groups_for_streaming_train=4),
        token_capture=TokenCaptureConfig.model_construct(
            forest=ForestConfig(enabled=True) if forest else ForestConfigDisabled()
        ),
    )
    if forest:
        assert resolve_ppo_chunk_alignment(config, 4, 4) == (1, 2)
    else:
        with pytest.raises(ValueError, match="num_prompts_per_step"):
            resolve_ppo_chunk_alignment(config, 4, 4)


@pytest.mark.parametrize(("min_groups", "expected"), [(32, (2, 0)), (2, (2, 1))])
def test_ppo_accepts_a_chunk_cap_that_cannot_bind(
    min_groups: int, expected: tuple[int, int]
) -> None:
    """A cap at or above num_prompts_per_step never reaches the sampler.

    The pump's maximum is ``target - dispatched`` and the target is
    ``num_prompts_per_step`` less any dropped groups, so ``min(target, 33)`` is
    always the target. Requiring alignment of a cap that cannot limit a
    selection rejects a config that would have run.
    """
    config = MasterConfig.model_construct(
        ppo=PPOConfig(num_prompts_per_step=32, num_generations_per_prompt=16),
        policy={
            "train_micro_batch_size": 4,
            "dynamic_batching": {"enabled": False},
        },
        value={
            "train_micro_batch_size": 1,
            "dynamic_batching": {"enabled": True},
        },
        async_rl=AsyncRLConfig(
            min_groups_for_streaming_train=min_groups,
            max_groups_for_streaming_train=33,
        ),
    )

    assert resolve_ppo_chunk_alignment(config, 8, 8) == expected


def _grpo_chunk_cap_config(
    chunk_cap: int | None,
    *,
    num_generations_per_prompt: int = 2,
    forest_training: bool = False,
    train_micro_batch_size: int = 1,
    dynamic_batching: bool = True,
    sequence_packing: bool = False,
) -> MasterConfig:
    return MasterConfig.model_construct(
        loss_fn=ClippedPGLossConfig(),
        grpo=GRPOConfig.model_construct(
            num_prompts_per_step=8,
            num_generations_per_prompt=num_generations_per_prompt,
        ),
        policy={
            "train_micro_batch_size": train_micro_batch_size,
            "dynamic_batching": {"enabled": dynamic_batching},
            "sequence_packing": {"enabled": sequence_packing},
        },
        token_capture=TokenCaptureConfig.model_construct(
            forest=ForestConfig(enabled=True)
            if forest_training
            else ForestConfigDisabled()
        ),
        async_rl=AsyncRLConfig(
            min_groups_for_streaming_train=2,
            max_groups_for_streaming_train=chunk_cap,
        ),
    )


@pytest.mark.parametrize(
    ("policy_dp", "generations", "dynamic_batching", "forest", "expected_groups"),
    [
        # Static batching also needs whole microbatches of 4 on each rank.
        (2, 4, False, False, 2),
        # Forest pads each group, so its group count needs no alignment.
        (32, 16, True, True, 1),
    ],
)
def test_grpo_group_multiple_aligns_chunks_to_policy_shards(
    policy_dp: int,
    generations: int,
    dynamic_batching: bool,
    forest: bool,
    expected_groups: int,
) -> None:
    config = _grpo_chunk_cap_config(
        None,
        num_generations_per_prompt=generations,
        forest_training=forest,
        train_micro_batch_size=4,
        dynamic_batching=dynamic_batching,
    )
    assert resolve_grpo_group_multiple(config, policy_dp) == expected_groups


def test_grpo_rejects_a_step_size_that_cannot_shard_across_policy_dp() -> None:
    """A step size that is not a group multiple strands the last chunk.

    Eight groups at two generations each is sixteen samples. DP 6 needs a
    multiple of three groups, so no selection can fill the last chunk.
    """
    with pytest.raises(ValueError, match="num_prompts_per_step"):
        resolve_grpo_chunk_alignment(_grpo_chunk_cap_config(None), 6)


def test_grpo_warns_when_a_drop_budget_can_break_chunk_alignment() -> None:
    config = _grpo_chunk_cap_config(None)
    config.async_rl.rollout_failure.max_skipped_prompts = 1
    with pytest.warns(UserWarning, match="permits dropped prompts"):
        resolve_grpo_chunk_alignment(config, 4)


def test_grpo_group_multiple_ignores_logprob_batch_size_without_a_logprob_pass() -> (
    None
):
    """On-policy ratio and no KL skip every logprob forward.

    The dispatch then splits only on the train microbatch size, so a logprob
    batch size of 6 must not widen the multiple to lcm(4, 6) = 12.
    """
    config = _grpo_chunk_cap_config(
        None,
        num_generations_per_prompt=16,
        train_micro_batch_size=4,
        dynamic_batching=False,
    )
    config.policy["logprob_batch_size"] = 6
    config.loss_fn = ClippedPGLossConfig(
        force_on_policy_ratio=True, reference_policy_kl_penalty=0
    )
    assert not any(logprob_passes_required(config, config.grpo))
    # 32 x 4 = 128 samples is 8 groups of 16; lcm(4, 6) would give 384 -> 24.
    assert resolve_grpo_group_multiple(config, 32) == 8


def test_grpo_rejects_a_chunk_cap_that_cannot_shard_across_policy_dp() -> None:
    """A cap that is not a group multiple would be shortened, so it is rejected.

    Three groups at two generations each is six samples, and the training
    dispatch shards without allow_uneven_shards, so six cannot split four ways.
    """
    with pytest.raises(ValueError, match="max_groups_for_streaming_train"):
        resolve_grpo_chunk_alignment(_grpo_chunk_cap_config(3), 4)


def test_grpo_rejects_a_cap_that_leaves_each_rank_a_partial_microbatch() -> None:
    """Static batching splits a chunk twice, so the DP split alone is not enough.

    Three groups at four generations is twelve samples, six per rank on DP 2,
    and the Megatron worker then splits those six by a microbatch size of four.
    Checking only the DP size accepts this config and it fails mid-step.
    """
    config = _grpo_chunk_cap_config(
        3,
        num_generations_per_prompt=4,
        train_micro_batch_size=4,
        dynamic_batching=False,
    )

    with pytest.raises(ValueError, match="max_groups_for_streaming_train"):
        resolve_grpo_chunk_alignment(config, 2)


@pytest.mark.parametrize("chunk_cap", [None, 2, 4, 8, 9])
def test_grpo_accepts_shardable_and_nonbinding_chunk_caps(
    chunk_cap: int | None,
) -> None:
    # 2 and 4 shard evenly across DP 4; 8 and 9 are at or above
    # num_prompts_per_step and so never bind; None is the unbounded default.
    assert resolve_grpo_chunk_alignment(_grpo_chunk_cap_config(chunk_cap), 4) == 2


@pytest.mark.parametrize(
    ("min_groups", "rejected"),
    [
        (2, True),
        # A full batch takes the whole aligned step, so no group is left behind.
        (8, False),
    ],
)
def test_grpo_streaming_rejects_a_single_weight_sampler(
    min_groups: int, rejected: bool
) -> None:
    config = _grpo_chunk_cap_config(None)
    config.async_rl.sampler = WeightFifoSamplerConfig()
    config.async_rl.min_groups_for_streaming_train = min_groups
    if rejected:
        with pytest.raises(ValueError, match="oldest weight version"):
            resolve_grpo_chunk_alignment(config, 4)
    else:
        assert resolve_grpo_chunk_alignment(config, 4) == 2


@pytest.mark.parametrize(
    ("dynamic_batching", "sequence_packing"), [(True, False), (False, True)]
)
def test_grpo_ignores_microbatch_sizes_when_the_consumer_bins_its_own(
    dynamic_batching: bool, sequence_packing: bool
) -> None:
    """Packed and dynamically batched consumers only need complete DP shards.

    The same twelve samples over DP 2 that the static-batching case rejects are
    accepted here, so the microbatch term cannot reject a config that ran before.
    """
    config = _grpo_chunk_cap_config(
        3,
        num_generations_per_prompt=4,
        train_micro_batch_size=4,
        dynamic_batching=dynamic_batching,
        sequence_packing=sequence_packing,
    )

    resolve_grpo_chunk_alignment(config, 2)


def test_forest_is_exempt_because_its_batches_are_padded_to_execution_rows() -> None:
    """Forest pads each training batch to the policy execution row multiple.

    Its logical group count is therefore not its physical row count, so the
    sample arithmetic this guard does would be measuring the wrong thing.
    """
    resolve_grpo_chunk_alignment(_grpo_chunk_cap_config(3, forest_training=True), 4)


def test_the_grpo_chunk_cap_guard_leaves_ppo_to_its_own_alignment() -> None:
    # 3 groups x 2 generations is 6 samples, which DP 4 cannot shard, so the
    # GRPO guard would reject this config if it did not skip PPO runs.
    config = MasterConfig.model_construct(
        ppo=PPOConfig(num_prompts_per_step=32, num_generations_per_prompt=2),
        policy={
            "train_micro_batch_size": 1,
            "dynamic_batching": {"enabled": True},
        },
        async_rl=AsyncRLConfig(
            min_groups_for_streaming_train=2,
            max_groups_for_streaming_train=3,
        ),
    )

    resolve_grpo_chunk_alignment(config, 4)


def _one_group_tags(count: int, *, weight_version: int = 0) -> list[dict[str, object]]:
    """Tags for one prompt group of ``count`` generations.

    The stage keys its baseline on GROUP_ID_TAG, so a meta without it raises
    rather than quietly grouping by prompt tokens -- which is what let two
    distinct groups sharing prompt text share one baseline.
    """
    return [
        {"weight_version": weight_version, GROUP_ID_TAG: "group-0"}
        for _ in range(count)
    ]


def _stamp_advantage_stage_config(
    ctrl, *, shardable: bool = True, opd_full_enabled: bool = False
) -> None:
    """Mirror the advantage-stage half of ``__init__`` onto a hand-built stub.

    The stubs below construct the controller with ``object.__new__`` and assign
    the individual gates directly, but the stage reads them off
    ``_advantage_stage_config`` and runs through ``_advantage_computer``, both
    of which only ``__init__`` assigns. Deriving them here from the attributes
    the caller just set keeps the two descriptions from disagreeing, so adding
    a field to the stage config does not need an edit at every stub.

    ``_advantage_actors`` is empty because these tests exercise the in-process
    path. That also makes the shard split decline, leaving one whole-batch call.
    """
    penalties_enabled = ctrl._message_level_advantage_penalties_enabled
    ctrl._advantage_actors = []
    # Mirror the controller: a caller that installed a dump is asking for one,
    # and the stage writes it, so the stage needs the same directory.
    dump = getattr(ctrl, "_train_data_dump", None)
    ctrl._advantage_stage_config = AdvantageStageConfig(
        advantage=ctrl._advantage_cfg,
        algo=ctrl._algo_cfg,
        is_ppo=ctrl._is_ppo,
        policy_logprobs_required=ctrl._policy_logprobs_required,
        reference_logprobs_required=ctrl._reference_logprobs_required,
        teacher_logprobs_required=ctrl._teacher_logprobs_required,
        opd_full_enabled=opd_full_enabled,
        message_level_advantage_penalties_enabled=penalties_enabled,
        shardable=shardable,
        objective_reduction=make_objective_reduction("global_token_mean"),
        train_data_dump_dir=str(dump.log_dir) if dump is not None else None,
        # The dumps installed here are JsonDebugWriters, so the stage writes JSONL.
        debug_writer=DebugWriterConfig(target="json"),
    )
    ctrl._advantage_computer = AdvantageComputer(
        ctrl._dp_client,
        config=ctrl._advantage_stage_config,
        advantage_estimator=ctrl._advantage_estimator,
    )
    ctrl._train_data_dump = dump
    ctrl._train_data_dump_receipts = []
    # _absorb_advantage_outcome accumulates into these unconditionally, so they
    # have to exist even for the non-OPD tests. Tests that assert on them set
    # their own values after this call.
    ctrl._opd_stat_sum = 0.0
    ctrl._opd_stat_sumsq = 0.0
    ctrl._opd_stat_count = 0
    ctrl._opd_gap_sum = 0.0
    ctrl._masking_stats_acc = new_masking_stats_accumulator()
    ctrl._rollout_stats_acc = new_rollout_stats_accumulator()


def test_resumed_mooncake_init_restores_then_registers_partition(
    monkeypatch, tmp_path
) -> None:
    monkeypatch.setattr(single_controller, "Logger", lambda _: MagicMock())
    monkeypatch.setattr(single_controller, "configure_checkpoint_workers", MagicMock())
    checkpoint_path = tmp_path / "step_0"
    data_plane_path = checkpoint_path / DATA_PLANE_CHECKPOINT_DIR
    data_plane_path.mkdir(parents=True)
    (checkpoint_path / REPLAY_BUFFER_METADATA_FILENAME).touch()
    metadata = {
        "data_plane_checkpoint_schema_version": DATA_PLANE_CHECKPOINT_SCHEMA_VERSION,
        "single_controller_train_steps": 0,
        "single_controller_trainer_version": 0,
        "single_controller_epoch": 0,
        "partition_id": "rollout_data",
        "sampler_name": "in_order",
        "mode": "authoritative",
        "replay_metadata_schema_version": REPLAY_BUFFER_METADATA_SCHEMA_VERSION,
        "replay_manifest_digest": "digest-0",
        "replay_group_count": 0,
    }
    clock = MagicMock(return_value=10.0)
    monkeypatch.setattr(single_controller.time, "monotonic", clock)

    def load_checkpoint(_checkpoint_path: object) -> dict[str, Any]:
        clock.return_value = 15.0
        return metadata

    calls: list[str] = []
    dp_client = MagicMock(name="dp_client")

    def load_and_record(path: object) -> dict[str, Any]:
        calls.append("load_checkpoint")
        return load_checkpoint(path)

    dp_client.load_checkpoint.side_effect = load_and_record
    dp_client.register_partition.side_effect = lambda **_: calls.append(
        "register_partition"
    )
    master_config = _grpo_master_config(tmp_path)
    master_config.data_plane = _data_plane_config("mooncake_cpu")
    actor_args = _actor_args_for_init(
        dp_client=dp_client,
        last_checkpoint_path=str(checkpoint_path),
        rollout_checkpoint_load_metrics={"snapshot_resolution_seconds": 1.0},
        loss_fn=SimpleNamespace(
            row_output_kinds={"curr_logprobs": "token", "seq_logprob_error": "sample"}
        ),
    )

    controller = _init_controller(master_config, actor_args)

    dp_client.load_checkpoint.assert_called_once_with(data_plane_path)
    single_controller.configure_checkpoint_workers.assert_called_once_with([])
    assert calls == ["load_checkpoint", "register_partition"]
    fields = dp_client.register_partition.call_args.kwargs["fields"]
    assert {"curr_logprobs", "seq_logprob_error"} <= set(fields)
    assert controller._rollout_restorer._resume.data_plane_metadata == metadata
    assert controller._rollout_restorer._resume.rollout_checkpoint_load_metrics == {
        "snapshot_resolution_seconds": 1.0,
        "tq_load_seconds": 5.0,
    }


@pytest.mark.parametrize(
    ("checkpoint_enabled", "save_data_plane"),
    [(False, False), (False, True), (True, True)],
)
def test_fresh_mooncake_init_registers_partition(
    monkeypatch, tmp_path, checkpoint_enabled, save_data_plane
) -> None:
    monkeypatch.setattr(single_controller, "Logger", lambda _: MagicMock())
    configure = MagicMock()
    monkeypatch.setattr(single_controller, "configure_checkpoint_workers", configure)
    dp_client = MagicMock(name="dp_client")
    master_config = _grpo_master_config(tmp_path)
    master_config.data_plane = _data_plane_config("mooncake_cpu")
    master_config.checkpointing.enabled = checkpoint_enabled
    master_config.checkpointing.save_data_plane = save_data_plane
    actor_args = _actor_args_for_init(dp_client=dp_client)
    if not checkpoint_enabled:
        actor_args.trainer_handle = None

    controller = _init_controller(master_config, actor_args)

    if checkpoint_enabled:
        configure.assert_called_once_with([])
    else:
        configure.assert_not_called()
    dp_client.load_checkpoint.assert_not_called()
    dp_client.register_partition.assert_called_once()
    assert controller._rollout_restorer._resume.data_plane_metadata is None


@pytest.mark.parametrize("multimodal", [False, True])
def test_fresh_mooncake_init_preserves_token_capture_and_multimodal_partitions(
    monkeypatch, tmp_path, multimodal
) -> None:
    monkeypatch.setattr(single_controller, "Logger", lambda _: MagicMock())
    monkeypatch.setattr(single_controller, "configure_checkpoint_workers", MagicMock())
    dp_client = MagicMock(name="dp_client")
    master_config = _grpo_master_config(tmp_path)
    master_config.data_plane = _data_plane_config("mooncake_cpu")
    master_config.token_capture.enabled = True
    actor_args = _actor_args_for_init(
        dp_client=dp_client,
        partition_includes_multimodal_fields=multimodal,
    )

    _init_controller(master_config, actor_args)

    assert dp_client.register_partition.call_count == 2
    canonical_call, staging_call = dp_client.register_partition.call_args_list
    assert canonical_call.kwargs["partition_id"] == "rollout_data"
    assert set(DP_TRAIN_FIELDS).issubset(canonical_call.kwargs["fields"])
    assert (
        set(WIRE_MULTIMODAL_FIELDS).issubset(canonical_call.kwargs["fields"])
        is multimodal
    )
    assert staging_call.kwargs["partition_id"] == (
        master_config.token_capture.staging_partition
    )
    # The actor-side warm-up must register the same media columns the
    # driver-side path does, or a Mooncake run would stage into missing fields.
    # Media columns are derived from the multimodal bit, not passed separately.
    expected_media = list(MEDIA_STAGING_FIELDS) if multimodal else []
    assert staging_call.kwargs["fields"] == list(STAGING_FIELDS) + expected_media


@pytest.mark.parametrize("token_capture", [False, True])
@pytest.mark.parametrize(
    "row_output_fields",
    [{}, {"curr_logprobs": "token", "seq_logprob_error": "sample"}],
)
def test_rollout_partition_preregisters_row_output_fields_for_the_dump(
    tmp_path, token_capture, row_output_fields
) -> None:
    """Workers write the loss's declared outputs back; TQ must know them up front."""
    dp_client = MagicMock(name="dp_client")
    master_config = _grpo_master_config(tmp_path)
    master_config.token_capture.enabled = token_capture

    single_controller._register_single_controller_partitions(
        dp_client,
        master_config=master_config,
        partition_id="rollout_data",
        include_multimodal_fields=False,
        row_output_fields=row_output_fields,
    )

    fields = dp_client.register_partition.call_args_list[0].kwargs["fields"]
    assert ({"curr_logprobs", "seq_logprob_error"} & set(fields)) == set(
        row_output_fields
    )
    assert len(fields) == len(set(fields))


@pytest.mark.parametrize("token_capture", [False, True])
def test_mooncake_checkpoint_workers_configured_before_restore(
    monkeypatch, tmp_path, token_capture
) -> None:
    configure = MagicMock()
    monkeypatch.setattr(single_controller, "configure_checkpoint_workers", configure)
    master_config = _grpo_master_config(tmp_path)
    master_config.data_plane = _data_plane_config("mooncake_cpu")
    master_config.token_capture.enabled = token_capture
    master_config.checkpointing.enabled = True
    master_config.checkpointing.save_data_plane = True
    workers = [object() for _ in range(10)]

    def group(members: list[object], leaders: tuple[int, ...] = ()) -> SimpleNamespace:
        return SimpleNamespace(
            worker_group=SimpleNamespace(
                workers=members, dp_leader_worker_indices=list(leaders)
            )
        )

    actor_args = _actor_args_for_init(
        dp_client=MagicMock(),
        trainer_handle=group(workers[:2]),
        value_handle=group(workers[2:3]),
        teacher_worker_groups={"teacher": group(workers[3:4])},
        gen_handle=group(workers[4:8], leaders=(0, 2)),
        finalizer_actors=workers[8:9],
        # With storage units on they are the only memory owners, so a save
        # that dropped them would write no data-plane payload.
        storage_units=(workers[9],),
    )

    def stop_after_restore(**kwargs):
        expected = workers[:4] + (workers[4:8:2] if token_capture else []) + workers[8:]
        configure.assert_called_once_with(expected)
        raise RuntimeError("stop after checkpoint worker configuration")

    monkeypatch.setattr(
        single_controller,
        "_maybe_restore_native_data_plane_checkpoint",
        stop_after_restore,
    )
    with pytest.raises(
        RuntimeError, match="stop after checkpoint worker configuration"
    ):
        _init_controller(master_config, actor_args)


@pytest.mark.parametrize(
    "worker_class,module",
    [
        (TQWorkerMixin, "nemo_rl.data_plane.worker_mixin"),
        (
            RolloutReassemblerActor.__ray_metadata__.modified_class,
            "nemo_rl.experience.rollout_reassembler_actor",
        ),
    ],
)
@pytest.mark.parametrize("result", [None, {"shard": "owner-0.bin", "object_count": 2}])
def test_checkpoint_worker_hooks_delegate_to_local_manager(
    monkeypatch, worker_class, module, result
) -> None:
    command = {"operation": "SAVE_SHARD", "checkpoint_root": "/checkpoint"}
    run_command = MagicMock(return_value=result)
    monkeypatch.setattr(f"{module}.run_checkpoint_command", run_command)
    worker = object.__new__(worker_class)

    assert worker.mooncake_checkpoint(command) is result
    run_command.assert_called_once_with(command)


def test_generation_checkpoint_command_runs_off_actor_event_loop(monkeypatch) -> None:
    event_loop_thread = threading.get_ident()
    command = {"operation": "SAVE_SHARD", "checkpoint_root": "/checkpoint"}
    result = {"shard": "owner-0.bin", "object_count": 2}

    def run_command(body):
        assert threading.get_ident() != event_loop_thread
        assert body is command
        return result

    monkeypatch.setattr(
        "nemo_rl.models.generation.vllm.vllm_worker_async.run_checkpoint_command",
        run_command,
    )
    worker = object.__new__(VllmAsyncGenerationWorkerImpl)
    assert asyncio.run(worker.mooncake_checkpoint(command)) is result


def test_tracer_is_declared_on_the_class() -> None:
    """Every pump opens spans with ``self._tracer``, including on instances that
    never ran ``__init__``. ``None`` makes ``managed_span`` fall back to the
    process-global handle, so those paths emit nothing instead of raising
    ``AttributeError`` out of the training loop.
    """
    assert single_controller.SingleControllerActor._tracer is None


def test_logs_hyperparameters_and_concrete_weight_synchronizer(
    monkeypatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path,
) -> None:
    logger = MagicMock()
    monkeypatch.setattr(single_controller, "Logger", lambda _: logger)
    master_config = MasterConfig.model_construct(
        data_plane=_data_plane_config(),
        policy={
            "train_global_batch_size": 8,
            "generation": {
                "top_k": None,
                "top_p": 1.0,
                "colocated": {"enabled": False},
            },
        },
        grpo=GRPOConfig.model_construct(
            num_prompts_per_step=2,
            num_generations_per_prompt=4,
        ),
        loss_fn=ClippedPGLossConfig(force_on_policy_ratio=False),
        async_rl=AsyncRLConfig(
            min_groups_for_streaming_train=1,
            max_buffered_rollouts=4,
        ),
        logger=LoggerConfig.model_construct(),
        env={},
        # __init__ builds a CheckpointManager + TimeoutChecker from this block.
        checkpointing=_checkpointing_config(tmp_path),
    )
    actor_args = _actor_args_for_init()
    controller_cls = SingleControllerActor.__ray_metadata__.modified_class

    controller_cls(
        master_config=master_config,
        actor_args=actor_args,
        setup_timing_metrics=SetupTimingMetrics(),
    )

    expected_hparams = master_config.model_dump()
    expected_hparams["token_capture"]["control_auth_token"] = "<redacted>"
    logger.log_hyperparams.assert_called_once_with(expected_hparams)
    output = capsys.readouterr().out
    assert "weight_sync=FakeWeightSynchronizer" in output
    assert "transport=stub" not in output


@pytest.mark.parametrize(
    (
        "reference_policy_kl_penalty",
        "skip_reference_logprobs",
        "force_on_policy_ratio",
        "expected_policy_required",
        "expected_reference_required",
    ),
    [
        (0.0, False, False, True, False),
        (0.0, True, False, True, False),
        (0.01, False, False, True, True),
        (0.01, False, True, False, True),
    ],
)
def test_reference_logprobs_required_only_when_kl_enabled(
    monkeypatch,
    tmp_path,
    reference_policy_kl_penalty: float,
    skip_reference_logprobs: bool,
    force_on_policy_ratio: bool,
    expected_policy_required: bool,
    expected_reference_required: bool,
) -> None:
    """KL-disabled SingleController runs do not request reference logprobs."""
    monkeypatch.setattr(single_controller, "Logger", lambda _: MagicMock())
    master_config = MasterConfig.model_construct(
        data_plane=_data_plane_config(),
        policy={
            "train_global_batch_size": 8,
            "generation": {
                "top_k": None,
                "top_p": 1.0,
                "colocated": {"enabled": False},
            },
        },
        grpo=GRPOConfig.model_construct(
            num_prompts_per_step=2,
            num_generations_per_prompt=4,
            skip_reference_policy_logprobs_calculation=skip_reference_logprobs,
        ),
        loss_fn=ClippedPGLossConfig(
            force_on_policy_ratio=force_on_policy_ratio,
            reference_policy_kl_penalty=reference_policy_kl_penalty,
        ),
        async_rl=AsyncRLConfig(
            min_groups_for_streaming_train=1,
            max_buffered_rollouts=4,
        ),
        logger=LoggerConfig.model_construct(),
        env={},
        checkpointing=_checkpointing_config(tmp_path),
    )

    controller = _init_controller(master_config, _actor_args_for_init())

    assert controller._policy_logprobs_required is expected_policy_required
    assert controller._reference_logprobs_required is expected_reference_required
    assert ("prev_logprobs" in controller._train_fields) is expected_policy_required
    assert (
        "reference_policy_logprobs" in controller._train_fields
    ) is expected_reference_required


@pytest.mark.parametrize("normalization", ["global_token_mean", "group_token_mean"])
def test_train_fields_carry_the_reducer_columns(
    monkeypatch, tmp_path, normalization
) -> None:
    monkeypatch.setattr(single_controller, "Logger", lambda _: MagicMock())
    master_config = MasterConfig.model_construct(
        data_plane=_data_plane_config(),
        policy={
            "train_global_batch_size": 8,
            "generation": {
                "top_k": None,
                "top_p": 1.0,
                "colocated": {"enabled": False},
            },
        },
        grpo=GRPOConfig.model_construct(
            num_prompts_per_step=2,
            num_generations_per_prompt=4,
            skip_reference_policy_logprobs_calculation=False,
        ),
        loss_fn=ClippedPGLossConfig(normalization=normalization),
        async_rl=AsyncRLConfig(
            min_groups_for_streaming_train=1,
            max_buffered_rollouts=4,
        ),
        logger=LoggerConfig.model_construct(),
        env={},
        checkpointing=_checkpointing_config(tmp_path),
    )
    controller = _init_controller(master_config, _actor_args_for_init())
    assert (GROUP_TOKEN_MEAN_WEIGHT in controller._train_fields) is (
        normalization == "group_token_mean"
    )


@pytest.mark.parametrize("forest", [False, True])
def test_forest_policy_fetches_router_excluded_rows(monkeypatch, tmp_path, forest):
    monkeypatch.setattr(single_controller, "Logger", lambda _: MagicMock())
    master_config = MasterConfig.model_construct(
        data_plane=_data_plane_config(),
        policy={
            "train_global_batch_size": 8,
            "generation": {
                "top_k": None,
                "top_p": 1.0,
                "colocated": {"enabled": False},
            },
        },
        grpo=GRPOConfig.model_construct(
            num_prompts_per_step=2,
            num_generations_per_prompt=4,
            skip_reference_policy_logprobs_calculation=False,
        ),
        loss_fn=ClippedPGLossConfig(),
        async_rl=AsyncRLConfig(
            min_groups_for_streaming_train=1,
            max_buffered_rollouts=4,
        ),
        logger=LoggerConfig.model_construct(),
        env={},
        checkpointing=_checkpointing_config(tmp_path),
        token_capture=TokenCaptureConfig.model_construct(
            forest=ForestConfig(enabled=True) if forest else ForestConfigDisabled()
        ),
    )
    controller = _init_controller(master_config, _actor_args_for_init())
    assert (ROUTER_EXCLUDED_ROWS in controller._train_fields) is forest


@pytest.mark.parametrize("with_critic", [True, False], ids=["ppo", "grpo"])
def test_init_picks_up_the_critic_handles(monkeypatch, tmp_path, with_critic) -> None:
    """The PPO path hands the critic and its loss in through actor_args.

    A GRPO run leaves both unset -- actor_args defaults them to None, and older
    args may omit them entirely.
    """
    monkeypatch.setattr(single_controller, "Logger", lambda _: MagicMock())
    handles = (
        {
            "value_handle": MagicMock(name="value"),
            "value_loss_fn": MagicMock(name="value_loss_fn"),
        }
        if with_critic
        else {}
    )

    ctrl = _init_controller(
        _grpo_master_config(tmp_path), _actor_args_for_init(**handles)
    )

    assert ctrl._value is handles.get("value_handle")
    assert ctrl._value_loss_fn is handles.get("value_loss_fn")


def test_logs_setup_timing_metrics(monkeypatch, tmp_path) -> None:
    """setup_timing_metrics is forwarded to Logger.log_metrics under timing/setup."""
    logger = MagicMock()
    monkeypatch.setattr(single_controller, "Logger", lambda _: logger)
    master_config = MasterConfig.model_construct(
        data_plane=_data_plane_config(),
        policy={
            "train_global_batch_size": 8,
            "generation": {
                "top_k": None,
                "top_p": 1.0,
                "colocated": {"enabled": False},
            },
        },
        grpo=GRPOConfig.model_construct(
            num_prompts_per_step=2,
            num_generations_per_prompt=4,
        ),
        loss_fn=ClippedPGLossConfig(force_on_policy_ratio=False),
        async_rl=AsyncRLConfig(
            min_groups_for_streaming_train=1,
            max_buffered_rollouts=4,
        ),
        logger=LoggerConfig.model_construct(),
        env={},
        # __init__ builds a CheckpointManager + TimeoutChecker from this block.
        checkpointing=_checkpointing_config(tmp_path),
    )
    setup_metrics = SetupTimingMetrics(
        generation_init_time_s=1.5, policy_init_time_s=2.5
    )
    actor_args = _actor_args_for_init()
    controller_cls = SingleControllerActor.__ray_metadata__.modified_class

    controller_cls(
        master_config=master_config,
        actor_args=actor_args,
        setup_timing_metrics=setup_metrics,
    )

    logger.log_metrics.assert_called_once_with(
        setup_metrics.to_metrics_dict(), step=0, prefix="timing/setup"
    )


def _lookahead_controller(
    *,
    trainer_version: int,
    policy_training_start_step: int,
    max_lookahead_versions: int = 1,
    warmup_lookahead_versions: int | None = None,
    is_ppo: bool = True,
):
    """Bare actor carrying only what the lookahead schedule reads."""
    controller_cls = SingleControllerActor.__ray_metadata__.modified_class
    ctrl = object.__new__(controller_cls)
    ctrl._is_ppo = is_ppo
    ctrl._trainer_version = trainer_version
    ctrl._algo_cfg = SimpleNamespace(
        policy_training_start_step=policy_training_start_step
    )
    ctrl._async_cfg = SimpleNamespace(
        sampler=SimpleNamespace(
            max_lookahead_versions=max_lookahead_versions,
            warmup_lookahead_versions=warmup_lookahead_versions,
        )
    )
    ctrl._sampler = MagicMock()
    return ctrl


class TestLookaheadSchedule:
    """Port of ppo.py's _async_ppo_generation_lead_steps.

    Generation may run further ahead while the policy is frozen, then the window
    has to converge back before warmup-era rollouts stop being trainable.
    """

    @pytest.mark.parametrize(
        ("trainer_version", "expected"),
        [
            # start=4, steady=1, warmup=5 -> frontier is 4+1=5.
            (0, 5),  # min(5, 5-0) = 5
            (1, 4),  # min(5, 5-1) = 4, already shrinking
            (3, 2),
            (4, 1),  # warmup over: back to steady
            (9, 1),
        ],
    )
    def test_window_widens_then_converges(self, trainer_version, expected):
        ctrl = _lookahead_controller(
            trainer_version=trainer_version,
            policy_training_start_step=4,
            max_lookahead_versions=1,
            warmup_lookahead_versions=5,
        )

        ctrl._retune_lookahead_versions()

        ctrl._sampler.set_gate_window.assert_called_once_with(expected)

    def test_steady_value_is_a_defensive_floor(self):
        """Kept because ppo.py has it, but unreachable through a valid config.

        The floor only binds when warmup < steady, which
        InOrderSamplerConfig.validate_warmup_lookahead already rejects -- inside
        the warmup branch the frontier term is always greater than steady. This
        builds the config by hand to reach it at all.
        """
        ctrl = _lookahead_controller(
            trainer_version=2,
            policy_training_start_step=100,
            max_lookahead_versions=3,
            warmup_lookahead_versions=2,
        )

        ctrl._retune_lookahead_versions()

        ctrl._sampler.set_gate_window.assert_called_once_with(3)

    def test_unset_warmup_window_pins_the_steady_value(self):
        ctrl = _lookahead_controller(
            trainer_version=0,
            policy_training_start_step=4,
            max_lookahead_versions=2,
            warmup_lookahead_versions=None,
        )

        ctrl._retune_lookahead_versions()

        ctrl._sampler.set_gate_window.assert_called_once_with(2)

    @pytest.mark.parametrize("trainer_version", [0, 2, 4])
    def test_ready_first_keeps_fixed_admission_window(
        self, trainer_version: int
    ) -> None:
        ctrl = _lookahead_controller(
            trainer_version=trainer_version, policy_training_start_step=2
        )
        ctrl._async_cfg.sampler = ReadyFirstSamplerConfig(max_staleness_versions=1)

        ctrl._retune_lookahead_versions()

        ctrl._sampler.set_gate_window.assert_not_called()

    def test_retune_is_a_noop_off_the_ppo_path(self):
        ctrl = _lookahead_controller(
            trainer_version=0,
            policy_training_start_step=0,
            is_ppo=False,
        )

        ctrl._retune_lookahead_versions()

        ctrl._sampler.set_gate_window.assert_not_called()


@pytest.mark.parametrize(
    (
        "generation_pause_supported",
        "recompute_kv_cache",
        "expected_invalidation_calls",
    ),
    [
        (True, False, 0),
        (True, True, 0),
        (False, False, 0),
        (False, True, 1),
    ],
)
@pytest.mark.parametrize("use_nemo_gym", [False, True])
@pytest.mark.asyncio
async def test_sync_weights_honors_recompute_kv_cache_config(
    generation_pause_supported: bool,
    recompute_kv_cache: bool,
    expected_invalidation_calls: int,
    use_nemo_gym: bool,
) -> None:
    events: list[str] = []
    controller_cls = SingleControllerActor.__ray_metadata__.modified_class
    ctrl = object.__new__(controller_cls)
    ctrl._async_cfg = AsyncRLConfig(
        recompute_kv_cache_after_weight_updates=recompute_kv_cache
    )
    ctrl._rollout_permitted = asyncio.Event()
    ctrl._rollout_permitted.set()
    # No fleet health: _sync_weights reconciles refit membership first, and with no
    # monitor there is nothing to reconcile.
    ctrl._gen_fleet = None
    ctrl._weight_synchronizer = SimpleNamespace(
        sync_weights=MagicMock(side_effect=lambda **_: events.append("sync"))
    )
    ctrl._trainer = SimpleNamespace(
        sync_params_before_refit=MagicMock(side_effect=lambda: events.append("params"))
    )
    ctrl._timer = Timer()
    ctrl._rollout_manager = SimpleNamespace(resume_request_deadlines=MagicMock())
    ctrl._gen = SimpleNamespace(
        invalidate_kv_cache=MagicMock(
            side_effect=lambda: events.append("invalidate") or True
        ),
        pause_generation_for_refit=MagicMock(
            side_effect=lambda **_: events.append("pause") or generation_pause_supported
        ),
        requires_kv_scale_sync=False,
        resume_generation_after_refit=MagicMock(
            side_effect=lambda **_: (
                events.append("resume") or generation_pause_supported
            )
        ),
    )
    ctrl._rollout_recovery_enabled = False
    ctrl._master_config = SimpleNamespace(
        env={"should_use_nemo_gym": use_nemo_gym},
        policy={
            "generation": {
                "backend": "vllm",
                "vllm_cfg": {
                    "async_engine": True,
                    "expose_http_server": True,
                },
            }
        },
        token_capture=SimpleNamespace(enabled=False),
    )

    stale_task = asyncio.create_task(asyncio.Event().wait())
    ctrl._inflight_by_group_id = {"stale-group": (stale_task, 0)}
    ctrl._trainer_version = 1
    ctrl._sampler = SimpleNamespace(should_abort_inflight=MagicMock(return_value=True))
    try:
        aborted = await ctrl._sync_weights()
        assert aborted == (0 if use_nemo_gym else 1)
        assert stale_task.cancelled() is (not use_nemo_gym)
        if use_nemo_gym:
            ctrl._sampler.should_abort_inflight.assert_not_called()
        else:
            ctrl._sampler.should_abort_inflight.assert_called_once_with(
                start_weight_version=0, current_train_weight=1
            )
    finally:
        stale_task.cancel()
        await asyncio.gather(stale_task, return_exceptions=True)

    ctrl._weight_synchronizer.sync_weights.assert_called_once_with(kv_scales=None)
    ctrl._trainer.sync_params_before_refit.assert_called_once_with()
    ctrl._gen.pause_generation_for_refit.assert_called_once_with(
        clear_cache=recompute_kv_cache, timeout_s=ctrl._refit_await_budget_s()
    )
    ctrl._gen.resume_generation_after_refit.assert_called_once_with(
        timeout_s=ctrl._refit_await_budget_s()
    )
    assert ctrl._gen.invalidate_kv_cache.call_count == expected_invalidation_calls
    assert events == [
        "params",
        "pause",
        "sync",
        "resume",
        *(["invalidate"] if expected_invalidation_calls else []),
    ]
    assert ctrl._rollout_permitted.is_set()


@pytest.mark.parametrize(
    "synchronizer_cls",
    [SGLangColocatedWeightSynchronizer, SGLangDisaggregatedWeightSynchronizer],
)
@pytest.mark.parametrize("recompute_kv_cache", [False, True])
def test_sync_weights_sglang_flushes_only_while_paused(
    monkeypatch: pytest.MonkeyPatch,
    synchronizer_cls: type[
        SGLangColocatedWeightSynchronizer | SGLangDisaggregatedWeightSynchronizer
    ],
    recompute_kv_cache: bool,
) -> None:
    """Use the real hooks and synchronizer; a flush after resume must fail."""
    events: list[str] = []
    paused = False

    def pause(*, mode: str) -> None:
        nonlocal paused
        assert mode == "retract"
        paused = True
        events.append("pause")

    def flush() -> None:
        events.append("flush")
        if not paused:
            raise RuntimeError("SGLang refuses flush_cache with running requests")

    def resume() -> None:
        nonlocal paused
        paused = False
        events.append("resume")

    def transfer(**_: Any) -> list:
        assert paused
        assert events[-1] == "begin"
        events.append("transfer")
        return []

    engine = MagicMock()
    engine.pause_generation.remote.side_effect = pause
    engine.invalidate_kv_cache.remote.side_effect = flush
    engine.continue_generation.remote.side_effect = resume
    engine.begin_weight_update.remote.side_effect = lambda: events.append("begin")
    engine.end_weight_update.remote.side_effect = lambda: events.append("end")
    monkeypatch.setattr("ray.get", lambda refs: refs)

    gen = object.__new__(SGLangGeneration)
    # No server/router was started; avoid resource cleanup in __del__.
    gen.shutdown = MagicMock()
    gen.all_engines = [engine]
    gen.num_new_engines = 0
    gen.num_gpus_per_engine = 1
    gen.num_gpus_per_node = 1
    gen.gpu_offset = 0
    gen.pause_generation_mode = "retract"
    gen.needs_offload = False
    gen._health_monitor = None
    gen.rollout_engine_lock = None
    gen.sglang_cfg = {
        "sglang_cfg": {
            "quantization": {"scheme": "bf16"},
            "sglang_fault_tolerance_config": {"use_fault_tolerance": False},
        }
    }
    trainer = MagicMock()
    trainer.update_weights_to_sglang_colocated.side_effect = transfer
    trainer.update_weights_to_sglang_distributed.side_effect = transfer

    controller_cls = SingleControllerActor.__ray_metadata__.modified_class
    ctrl = object.__new__(controller_cls)
    ctrl._async_cfg = AsyncRLConfig(
        recompute_kv_cache_after_weight_updates=recompute_kv_cache
    )
    ctrl._rollout_permitted = asyncio.Event()
    ctrl._rollout_permitted.set()
    ctrl._gen_fleet = None
    ctrl._gen = gen
    ctrl._trainer = trainer
    ctrl._weight_synchronizer = synchronizer_cls(trainer, gen, refit_buffer_size_gb=1)
    ctrl._timer = Timer()
    ctrl._rollout_manager = SimpleNamespace(resume_request_deadlines=MagicMock())
    ctrl._inflight_by_group_id = {}
    ctrl._rollout_recovery_enabled = False
    ctrl._trainer_version = 1
    ctrl._master_config = SimpleNamespace(
        env={}, token_capture=SimpleNamespace(enabled=False)
    )

    assert asyncio.run(ctrl._sync_weights()) == 0

    assert events == ["pause", "flush", "begin", "transfer", "end", "resume"]
    engine.invalidate_kv_cache.remote.assert_called_once_with()
    assert ctrl._rollout_permitted.is_set()
    assert not paused


def test_sync_weights_rejects_unconfirmed_inflight_kv_recomputation() -> None:
    controller_cls = SingleControllerActor.__ray_metadata__.modified_class
    ctrl = object.__new__(controller_cls)
    ctrl._async_cfg = AsyncRLConfig(recompute_kv_cache_after_weight_updates=True)
    ctrl._rollout_permitted = asyncio.Event()
    ctrl._rollout_permitted.set()
    ctrl._gen_fleet = None
    ctrl._weight_synchronizer = SimpleNamespace(sync_weights=MagicMock())
    ctrl._trainer = SimpleNamespace(sync_params_before_refit=MagicMock())
    ctrl._timer = Timer()
    ctrl._gen = SimpleNamespace(
        invalidate_kv_cache=MagicMock(return_value=False),
        pause_generation_for_refit=MagicMock(return_value=False),
        requires_kv_scale_sync=False,
        resume_generation_after_refit=MagicMock(return_value=False),
    )
    ctrl._inflight_by_group_id = {}
    ctrl._rollout_recovery_enabled = False
    ctrl._master_config = SimpleNamespace(env={})

    with pytest.raises(NotImplementedError, match="active-request KV state"):
        asyncio.run(ctrl._sync_weights())

    ctrl._gen.invalidate_kv_cache.assert_called_once_with()
    assert not ctrl._rollout_permitted.is_set()


def test_sync_weights_calibrates_and_forwards_fp8_kv_scales() -> None:
    controller_cls = SingleControllerActor.__ray_metadata__.modified_class
    ctrl = object.__new__(controller_cls)
    ctrl._async_cfg = AsyncRLConfig()
    ctrl._rollout_permitted = asyncio.Event()
    ctrl._rollout_permitted.set()
    # No fleet health: _sync_weights reconciles refit membership first, and with no
    # monitor there is nothing to reconcile.
    ctrl._gen_fleet = None
    ctrl._weight_synchronizer = SimpleNamespace(sync_weights=MagicMock())
    ctrl._rollout_manager = SimpleNamespace(resume_request_deadlines=MagicMock())
    ctrl._gen = SimpleNamespace(
        invalidate_kv_cache=MagicMock(),
        pause_generation_for_refit=MagicMock(return_value=True),
        requires_kv_scale_sync=True,
        resume_generation_after_refit=MagicMock(return_value=True),
    )
    ctrl._trainer = SimpleNamespace(
        calibrate_qkv_fp8_scales=MagicMock(return_value={"layers": {"layer.0": 0.5}}),
        sync_params_before_refit=MagicMock(),
    )
    ctrl._timer = Timer()
    ctrl._inflight_by_group_id = {}
    ctrl._rollout_recovery_enabled = False
    ctrl._trainer_version = 1
    # env={} -> should_use_nemo_gym is False, so _sync_weights takes the native
    # abort path (empty registry -> no-op) instead of the gym gate.
    ctrl._master_config = SimpleNamespace(
        env={}, token_capture=SimpleNamespace(enabled=False)
    )
    calibration_data = BatchedDataDict(
        {
            "input_ids": torch.tensor([[1, 2]]),
            "input_lengths": torch.tensor([2]),
        }
    )

    asyncio.run(ctrl._sync_weights(calibration_data=calibration_data))

    ctrl._trainer.calibrate_qkv_fp8_scales.assert_called_once_with(
        calibration_data,
        include_q=True,
    )
    ctrl._weight_synchronizer.sync_weights.assert_called_once_with(
        kv_scales={"layer.0": 0.5}
    )
    ctrl._trainer.sync_params_before_refit.assert_called_once_with()


def test_sync_weights_keeps_dispatch_paused_when_generation_resume_fails() -> None:
    controller_cls = SingleControllerActor.__ray_metadata__.modified_class
    ctrl = object.__new__(controller_cls)
    ctrl._async_cfg = AsyncRLConfig()
    ctrl._rollout_permitted = asyncio.Event()
    ctrl._rollout_permitted.set()
    ctrl._gen_fleet = None
    ctrl._weight_synchronizer = SimpleNamespace(sync_weights=MagicMock())
    ctrl._trainer = SimpleNamespace(sync_params_before_refit=MagicMock())
    ctrl._timer = Timer()
    ctrl._gen = SimpleNamespace(
        pause_generation_for_refit=MagicMock(return_value=True),
        requires_kv_scale_sync=False,
        resume_generation_after_refit=MagicMock(return_value=False),
    )
    ctrl._inflight_by_group_id = {}
    ctrl._rollout_recovery_enabled = False
    ctrl._master_config = SimpleNamespace(
        env={}, token_capture=SimpleNamespace(enabled=False)
    )

    with pytest.raises(RuntimeError, match="successful refit pause"):
        asyncio.run(ctrl._sync_weights())

    ctrl._weight_synchronizer.sync_weights.assert_called_once_with(kv_scales=None)
    assert not ctrl._rollout_permitted.is_set()


def test_sync_weights_keeps_dispatch_paused_when_generation_pause_fails() -> None:
    controller_cls = SingleControllerActor.__ray_metadata__.modified_class
    ctrl = object.__new__(controller_cls)
    ctrl._async_cfg = AsyncRLConfig()
    ctrl._rollout_permitted = asyncio.Event()
    ctrl._rollout_permitted.set()
    ctrl._gen_fleet = None
    ctrl._weight_synchronizer = SimpleNamespace(sync_weights=MagicMock())
    ctrl._trainer = SimpleNamespace(sync_params_before_refit=MagicMock())
    ctrl._timer = Timer()
    ctrl._gen = SimpleNamespace(
        pause_generation_for_refit=MagicMock(
            side_effect=RuntimeError("Failed to pause every async vLLM engine")
        ),
        requires_kv_scale_sync=False,
        resume_generation_after_refit=MagicMock(return_value=True),
    )
    ctrl._inflight_by_group_id = {}
    ctrl._rollout_recovery_enabled = False
    ctrl._master_config = SimpleNamespace(env={})

    with pytest.raises(RuntimeError, match="pause every async vLLM engine"):
        asyncio.run(ctrl._sync_weights())

    ctrl._weight_synchronizer.sync_weights.assert_not_called()
    ctrl._gen.resume_generation_after_refit.assert_not_called()
    assert not ctrl._rollout_permitted.is_set()


def test_sync_weights_does_not_resume_generation_after_failed_refit() -> None:
    controller_cls = SingleControllerActor.__ray_metadata__.modified_class
    ctrl = object.__new__(controller_cls)
    ctrl._async_cfg = AsyncRLConfig()
    ctrl._rollout_permitted = asyncio.Event()
    ctrl._rollout_permitted.set()
    ctrl._gen_fleet = None
    ctrl._weight_synchronizer = SimpleNamespace(
        sync_weights=MagicMock(side_effect=RuntimeError("refit failed"))
    )
    ctrl._trainer = SimpleNamespace(sync_params_before_refit=MagicMock())
    ctrl._timer = Timer()
    ctrl._gen = SimpleNamespace(
        pause_generation_for_refit=MagicMock(return_value=True),
        requires_kv_scale_sync=False,
        resume_generation_after_refit=MagicMock(return_value=True),
    )
    ctrl._inflight_by_group_id = {}
    ctrl._rollout_recovery_enabled = False
    ctrl._master_config = SimpleNamespace(
        env={}, token_capture=SimpleNamespace(enabled=False)
    )

    with pytest.raises(RuntimeError, match="refit failed"):
        asyncio.run(ctrl._sync_weights())

    ctrl._gen.resume_generation_after_refit.assert_not_called()
    assert not ctrl._rollout_permitted.is_set()


class _AdvantageDataPlane:
    def __init__(self, data: TensorDict) -> None:
        self._data = data
        self.selected_fields: list[str] | None = None
        self.written_fields: TensorDict | None = None

    def get_samples(self, *, select_fields, **kwargs):
        del kwargs
        self.selected_fields = list(select_fields)
        return self._data

    def put_samples(self, *, fields, **kwargs) -> None:
        del kwargs
        self.written_fields = fields


class _MaskRecordingAdvantageEstimator:
    def __init__(self) -> None:
        self.mask: torch.Tensor | None = None
        self.valid_mask: torch.Tensor | None = None
        self.normalization_mask: torch.Tensor | None = None

    def compute_advantage(
        self, *, rewards, mask, valid_mask, normalization_mask, **kwargs
    ) -> torch.Tensor:
        del kwargs
        self.mask = mask.clone()
        self.valid_mask = valid_mask.clone()
        self.normalization_mask = normalization_mask.clone()
        return rewards.unsqueeze(-1).expand_as(mask).clone()


@pytest.mark.parametrize("policy", ["exclude", "include", "exclude_infra"])
def test_advantage_stage_composes_all_filters_before_computing_advantages(
    capsys: pytest.CaptureFixture[str],
    policy: str,
) -> None:
    batch_size, sequence_length = 4, 5
    generation_logprobs = torch.zeros(batch_size, sequence_length)
    # Rows 1, 2, and 3 are removed by the environment, sequence-error,
    # and overlong masks respectively. Row 0 remains trainable.
    generation_logprobs[2, 1:] = 1.0
    data = TensorDict(
        {
            "prompt_ids_for_adv": torch.zeros(
                batch_size, sequence_length, dtype=torch.long
            ),
            "total_reward": torch.tensor([0.0, 0.0, 1.0, 0.0]),
            "token_mask": torch.ones(batch_size, sequence_length),
            "sample_mask": torch.ones(batch_size),
            "mask_sample": torch.tensor([False, True, False, False]),
            "truncated": torch.tensor([False, False, False, True]),
            "input_lengths": torch.ones(4, dtype=torch.long),
            "prev_logprobs": torch.zeros(batch_size, sequence_length),
            "generation_logprobs": generation_logprobs,
            # The sequence-error- and overlong-filtered rows are also flagged.
            # Their penalties must not leak back into streaming training.
            "invalid_tool_call_mask": torch.tensor(
                [[False] * sequence_length] * 2 + [[True] * sequence_length] * 2
            ),
            "malformed_thinking_mask": torch.zeros(batch_size, sequence_length),
        },
        batch_size=[batch_size],
    )
    data_plane = _AdvantageDataPlane(data)
    estimator = _MaskRecordingAdvantageEstimator()

    controller_cls = SingleControllerActor.__ray_metadata__.modified_class
    ctrl = object.__new__(controller_cls)
    ctrl._dp_client = data_plane
    ctrl._advantage_cfg = AdvantageConfig()
    ctrl._advantage_estimator = estimator
    ctrl._data_plane_checkpoint_barrier = DataPlaneCheckpointBarrier()
    ctrl._policy_logprobs_required = True
    ctrl._reference_logprobs_required = False
    ctrl._teacher_logprobs_required = False
    ctrl._train_data_dump = None
    ctrl._is_ppo = False
    ctrl._master_config = SimpleNamespace(
        grpo=GRPOConfig(
            seq_logprob_error_threshold=2.0,
            masked_reward_policy=policy,
            overlong_filtering=True,
            invalid_tool_call_advantage=-5.0,
            malformed_thinking_advantage=None,
        )
    )
    ctrl._algo_cfg = ctrl._master_config.grpo
    ctrl._message_level_advantage_penalties_enabled = True
    _stamp_advantage_stage_config(ctrl)
    ctrl._step_log_dict = {
        "reward_partials": [],
        "advantage_partials": [],
        "sequence_lengths": [],
        "num_mask_sample_filtered": [],
        "seq_logprob_error_metrics": [],
    }
    meta = KVBatchMeta(
        partition_id="rollout_data",
        task_name="train",
        sample_ids=[f"sample-{i}" for i in range(batch_size)],
        fields=list(data.keys()),
        tags=_one_group_tags(batch_size),
    )

    result_meta, has_valid_training_tokens = asyncio.run(ctrl._advantage_stage(meta))
    capsys.readouterr()

    assert has_valid_training_tokens
    assert data_plane.selected_fields is not None
    assert "prev_logprobs" in data_plane.selected_fields
    assert "invalid_tool_call_mask" in data_plane.selected_fields
    assert "generation_logprobs" in data_plane.selected_fields
    assert data_plane.written_fields is not None
    # The estimator's values remain, but the penalty did not overwrite them with
    # -5; sample_mask below is what excludes these rows from streaming training.
    torch.testing.assert_close(
        data_plane.written_fields["advantages"][2], torch.ones(5)
    )
    torch.testing.assert_close(
        data_plane.written_fields["advantages"][3], torch.zeros(5)
    )
    assert torch.equal(
        data_plane.written_fields["sample_mask"],
        torch.tensor([1.0, 0.0, 0.0, 0.0]),
    )
    assert estimator.mask is not None
    assert estimator.mask[0].all()
    assert estimator.mask[1:].count_nonzero() == 0
    # This env-masked row kept its weight (a policy-caused mask), so
    # exclude_infra votes like include.
    expected_valid_mask = (
        torch.tensor([1.0, 0.0, 0.0, 0.0])
        if policy == "exclude"
        else torch.ones(batch_size)
    )
    assert torch.equal(estimator.valid_mask, expected_valid_mask)
    torch.testing.assert_close(
        estimator.normalization_mask,
        data["token_mask"] * expected_valid_mask.unsqueeze(-1),
    )
    assert ctrl._step_log_dict["num_mask_sample_filtered"] == [1]
    metrics = ctrl._step_log_dict["seq_logprob_error_metrics"]
    assert len(metrics) == 1
    assert metrics[0]["num_masked_seqs_by_logprob_error"] == 1
    assert ctrl._step_log_dict["sample_mask_metrics"] == [
        {
            "num_masked_seqs_by_loss_multiplier": 0,
            "num_masked_seqs_by_overlong_filtering": 1,
            "num_masked_seqs_by_rollout": 1,
            "num_masked_seqs_total": 3,
        }
    ]
    assert metrics[0]["max_seq_mult_prob_error"] == pytest.approx(math.e)
    assert metrics[0]["max_seq_mult_prob_error_after_mask"] == pytest.approx(1.0)
    assert "advantages" in (result_meta.fields or [])
    assert ctrl._data_plane_checkpoint_barrier.mutation_version == 1


@pytest.mark.parametrize(
    "overlong_filtering, mask_sample, truncated, expected_sample_mask",
    [
        (False, [True, False], [True, True], [0.0, 1.0]),
        (True, [False, False], [False, True], [1.0, 0.0]),
    ],
    ids=["env_mask_only", "overlong_only"],
)
def test_advantage_stage_writes_each_sample_filter_without_seq_threshold(
    overlong_filtering: bool,
    mask_sample: list[bool],
    truncated: list[bool],
    expected_sample_mask: list[float],
) -> None:
    batch_size, sequence_length = 2, 5
    data = TensorDict(
        {
            "prompt_ids_for_adv": torch.zeros(
                batch_size, sequence_length, dtype=torch.long
            ),
            "total_reward": torch.tensor([1.0, 0.0]),
            "token_mask": torch.ones(batch_size, sequence_length),
            "sample_mask": torch.ones(batch_size),
            "mask_sample": torch.tensor(mask_sample),
            "truncated": torch.tensor(truncated),
            "input_lengths": torch.ones(len(truncated), dtype=torch.long),
        },
        batch_size=[batch_size],
    )
    data_plane = _AdvantageDataPlane(data)
    estimator = _MaskRecordingAdvantageEstimator()

    controller_cls = SingleControllerActor.__ray_metadata__.modified_class
    ctrl = object.__new__(controller_cls)
    ctrl._dp_client = data_plane
    ctrl._advantage_cfg = AdvantageConfig()
    ctrl._advantage_estimator = estimator
    ctrl._data_plane_checkpoint_barrier = DataPlaneCheckpointBarrier()
    ctrl._policy_logprobs_required = False
    ctrl._reference_logprobs_required = False
    ctrl._teacher_logprobs_required = False
    ctrl._train_data_dump = None
    ctrl._is_ppo = False
    ctrl._message_level_advantage_penalties_enabled = False
    ctrl._algo_cfg = GRPOConfig(
        seq_logprob_error_threshold=None,
        overlong_filtering=overlong_filtering,
    )
    _stamp_advantage_stage_config(ctrl)
    ctrl._step_log_dict = {
        "reward_partials": [],
        "advantage_partials": [],
        "num_mask_sample_filtered": [],
        "sequence_lengths": [],
        "seq_logprob_error_metrics": [],
    }
    meta = KVBatchMeta(
        partition_id="rollout_data",
        task_name="train",
        sample_ids=[f"sample-{i}" for i in range(batch_size)],
        fields=list(data.keys()),
        tags=_one_group_tags(batch_size),
    )

    _, has_valid_training_tokens = asyncio.run(ctrl._advantage_stage(meta))

    expected = torch.tensor(expected_sample_mask)
    assert has_valid_training_tokens
    assert data_plane.written_fields is not None
    assert torch.equal(data_plane.written_fields["sample_mask"], expected)
    assert estimator.mask is not None
    assert torch.equal(
        estimator.mask,
        data["token_mask"] * expected.unsqueeze(-1),
    )


@pytest.mark.parametrize("support_mismatch", ["none", "token", "sample"])
def test_advantage_stage_reports_seq_logprob_metrics_without_masking(
    support_mismatch,
) -> None:
    batch_size, sequence_length = 2, 5
    generation_logprobs = torch.zeros(batch_size, sequence_length)
    generation_logprobs[1, 1:] = 1.0
    data = TensorDict(
        {
            "prompt_ids_for_adv": torch.zeros(
                batch_size, sequence_length, dtype=torch.long
            ),
            "total_reward": torch.tensor([0.0, 1.0]),
            "token_mask": torch.ones(batch_size, sequence_length),
            "sample_mask": torch.ones(batch_size),
            "prev_logprobs": torch.zeros(batch_size, sequence_length),
            "generation_logprobs": generation_logprobs,
            "mask_sample": torch.zeros(batch_size, dtype=torch.bool),
            "truncated": torch.tensor([False, True]),
            "input_lengths": torch.ones(2, dtype=torch.long),
        },
        batch_size=[batch_size],
    )
    data_plane = _AdvantageDataPlane(data)
    if support_mismatch == "token":
        data["token_mask"][0, 1] = 0
    elif support_mismatch == "sample":
        data["token_mask"][0, 1:] = 0
    estimator = _MaskRecordingAdvantageEstimator()

    controller_cls = SingleControllerActor.__ray_metadata__.modified_class
    ctrl = object.__new__(controller_cls)
    ctrl._dp_client = data_plane
    ctrl._advantage_cfg = AdvantageConfig()
    ctrl._advantage_estimator = estimator
    ctrl._data_plane_checkpoint_barrier = DataPlaneCheckpointBarrier()
    ctrl._policy_logprobs_required = True
    ctrl._reference_logprobs_required = False
    ctrl._teacher_logprobs_required = False
    ctrl._train_data_dump = None
    ctrl._is_ppo = False
    ctrl._master_config = SimpleNamespace(
        grpo=GRPOConfig(seq_logprob_error_threshold=None)
    )
    ctrl._algo_cfg = ctrl._master_config.grpo
    ctrl._message_level_advantage_penalties_enabled = False
    _stamp_advantage_stage_config(ctrl)
    ctrl._step_log_dict = {
        "reward_partials": [],
        "advantage_partials": [],
        "num_mask_sample_filtered": [],
        "sequence_lengths": [],
        "seq_logprob_error_metrics": [],
    }
    meta = KVBatchMeta(
        partition_id="rollout_data",
        task_name="train",
        sample_ids=[f"sample-{i}" for i in range(batch_size)],
        fields=list(data.keys()),
        tags=_one_group_tags(batch_size),
    )

    _, has_valid_training_tokens = asyncio.run(ctrl._advantage_stage(meta))

    assert has_valid_training_tokens
    assert data_plane.selected_fields is not None
    assert "prev_logprobs" in data_plane.selected_fields
    assert "generation_logprobs" in data_plane.selected_fields
    assert data_plane.written_fields is not None
    assert estimator.mask is not None
    if support_mismatch != "none":
        expected_mask = torch.ones(batch_size, sequence_length)
        if support_mismatch == "sample":
            expected_mask[0, 1:] = 0
        else:
            expected_mask[0, 1] = 0
        assert "token_mask" not in data_plane.written_fields
        if support_mismatch == "sample":
            torch.testing.assert_close(
                data_plane.written_fields["sample_mask"], torch.tensor([0.0, 1.0])
            )
            expected_mask[0] = 0
        torch.testing.assert_close(estimator.mask, expected_mask)
    else:
        assert estimator.mask.all()
        assert "token_mask" not in data_plane.written_fields
    if support_mismatch != "sample":
        assert "sample_mask" not in data_plane.written_fields
    metrics = ctrl._step_log_dict["seq_logprob_error_metrics"]
    assert len(metrics) == 1
    assert metrics[0]["num_masked_seqs_by_logprob_error"] == 0
    assert ctrl._step_log_dict["num_mask_sample_filtered"] == [0]
    assert metrics[0]["max_seq_mult_prob_error"] == pytest.approx(math.e)
    assert metrics[0]["max_seq_mult_prob_error_after_mask"] == pytest.approx(math.e)
    valid_seqs = 1 if support_mismatch == "sample" else 2
    assert metrics[0]["_num_valid_seqs_before"] == valid_seqs
    assert metrics[0]["_num_valid_seqs_after"] == valid_seqs
    if support_mismatch == "sample":
        # A second chunk has two valid rows with probability error 1.
        data["prev_logprobs"].zero_()
        data["generation_logprobs"].zero_()
        data["token_mask"].fill_(1)
        data["sample_mask"].fill_(1)
        asyncio.run(ctrl._advantage_stage(meta))
        reduced = single_controller.reduce_advantage_pump_metrics(**ctrl._step_log_dict)
        expected_mean = (math.e + 2) / 3
        assert reduced["mean_seq_mult_prob_error"] == pytest.approx(expected_mean)
        assert reduced["mean_seq_mult_prob_error_after_mask"] == pytest.approx(
            expected_mean
        )


def test_advantage_stage_clips_training_values_and_metrics() -> None:
    batch_size, sequence_length = 2, 4
    data = TensorDict(
        {
            "prompt_ids_for_adv": torch.zeros(
                batch_size, sequence_length, dtype=torch.long
            ),
            "total_reward": torch.tensor([-4.0, 6.0]),
            "token_mask": torch.ones(batch_size, sequence_length),
            "sample_mask": torch.ones(batch_size),
            "mask_sample": torch.zeros(batch_size, dtype=torch.bool),
            "truncated": torch.zeros(batch_size, dtype=torch.bool),
            "input_lengths": torch.ones(batch_size, dtype=torch.long),
        },
        batch_size=[batch_size],
    )
    data_plane = _AdvantageDataPlane(data)
    estimator = _MaskRecordingAdvantageEstimator()

    controller_cls = SingleControllerActor.__ray_metadata__.modified_class
    ctrl = object.__new__(controller_cls)
    ctrl._dp_client = data_plane
    ctrl._advantage_cfg = AdvantageConfig()
    ctrl._advantage_estimator = estimator
    ctrl._data_plane_checkpoint_barrier = DataPlaneCheckpointBarrier()
    ctrl._policy_logprobs_required = False
    ctrl._reference_logprobs_required = False
    ctrl._teacher_logprobs_required = False
    ctrl._train_data_dump = None
    ctrl._is_ppo = False
    ctrl._master_config = SimpleNamespace(
        grpo=GRPOConfig(
            seq_logprob_error_threshold=None,
            advantage_clip_low=-1.0,
            advantage_clip_high=2.0,
        )
    )
    ctrl._algo_cfg = ctrl._master_config.grpo
    ctrl._message_level_advantage_penalties_enabled = False
    _stamp_advantage_stage_config(ctrl)
    ctrl._step_log_dict = {
        "reward_partials": [],
        "advantage_partials": [],
        "num_mask_sample_filtered": [],
        "sequence_lengths": [],
        "seq_logprob_error_metrics": [],
    }
    meta = KVBatchMeta(
        partition_id="rollout_data",
        task_name="train",
        sample_ids=[f"sample-{i}" for i in range(batch_size)],
        fields=list(data.keys()),
        tags=_one_group_tags(batch_size),
    )

    asyncio.run(ctrl._advantage_stage(meta))

    assert data_plane.written_fields is not None
    torch.testing.assert_close(
        data_plane.written_fields["advantages"],
        torch.tensor([[-1.0] * sequence_length, [2.0] * sequence_length]),
    )
    (logged,) = ctrl._step_log_dict["advantage_partials"]
    assert logged.minimum == pytest.approx(-1.0)
    assert logged.maximum == pytest.approx(2.0)


@pytest.mark.parametrize("policy", ["exclude", "include"])
def test_advantage_stage_skips_estimator_when_seq_mask_removes_whole_chunk(
    capsys: pytest.CaptureFixture[str],
    policy: str,
) -> None:
    batch_size, sequence_length = 2, 5
    data = TensorDict(
        {
            "prompt_ids_for_adv": torch.zeros(
                batch_size, sequence_length, dtype=torch.long
            ),
            "total_reward": torch.tensor([1.0, 0.0]),
            "token_mask": torch.ones(batch_size, sequence_length),
            "sample_mask": torch.ones(batch_size),
            "prev_logprobs": torch.zeros(batch_size, sequence_length),
            "generation_logprobs": torch.ones(batch_size, sequence_length),
            "mask_sample": torch.zeros(batch_size, dtype=torch.bool),
            "truncated": torch.zeros(batch_size, dtype=torch.bool),
            "input_lengths": torch.ones(batch_size, dtype=torch.long),
        },
        batch_size=[batch_size],
    )
    data_plane = _AdvantageDataPlane(data)
    estimator = MagicMock()

    controller_cls = SingleControllerActor.__ray_metadata__.modified_class
    ctrl = object.__new__(controller_cls)
    ctrl._dp_client = data_plane
    ctrl._advantage_cfg = AdvantageConfig()
    ctrl._advantage_estimator = estimator
    ctrl._data_plane_checkpoint_barrier = DataPlaneCheckpointBarrier()
    ctrl._policy_logprobs_required = True
    ctrl._reference_logprobs_required = False
    ctrl._teacher_logprobs_required = False
    ctrl._train_data_dump = None
    ctrl._is_ppo = False
    ctrl._master_config = SimpleNamespace(
        grpo=GRPOConfig(seq_logprob_error_threshold=2.0, masked_reward_policy=policy)
    )
    ctrl._algo_cfg = ctrl._master_config.grpo
    ctrl._message_level_advantage_penalties_enabled = False
    _stamp_advantage_stage_config(ctrl)
    ctrl._step_log_dict = {
        "reward_partials": [],
        "advantage_partials": [],
        "num_mask_sample_filtered": [],
        "sequence_lengths": [],
        "seq_logprob_error_metrics": [],
    }
    meta = KVBatchMeta(
        partition_id="rollout_data",
        task_name="train",
        sample_ids=[f"sample-{i}" for i in range(batch_size)],
        fields=list(data.keys()),
        tags=_one_group_tags(batch_size),
    )

    result_meta, has_valid_training_tokens = asyncio.run(ctrl._advantage_stage(meta))
    capsys.readouterr()

    assert not has_valid_training_tokens
    estimator.compute_advantage.assert_not_called()
    assert data_plane.written_fields is not None
    assert not data_plane.written_fields["sample_mask"].bool().any()
    assert torch.equal(
        data_plane.written_fields["advantages"],
        torch.zeros(batch_size, sequence_length),
    )
    assert "advantages" in (result_meta.fields or [])


def test_advantage_stage_skips_preexisting_empty_mask_without_seq_threshold() -> None:
    batch_size, sequence_length = 2, 5
    data = TensorDict(
        {
            "prompt_ids_for_adv": torch.zeros(
                batch_size, sequence_length, dtype=torch.long
            ),
            "total_reward": torch.tensor([1.0, 0.0]),
            "token_mask": torch.ones(batch_size, sequence_length),
            "sample_mask": torch.zeros(batch_size),
            "mask_sample": torch.zeros(batch_size, dtype=torch.bool),
            "truncated": torch.zeros(batch_size, dtype=torch.bool),
            "input_lengths": torch.ones(batch_size, dtype=torch.long),
        },
        batch_size=[batch_size],
    )
    data_plane = _AdvantageDataPlane(data)
    estimator = MagicMock()

    controller_cls = SingleControllerActor.__ray_metadata__.modified_class
    ctrl = object.__new__(controller_cls)
    ctrl._dp_client = data_plane
    ctrl._advantage_cfg = AdvantageConfig()
    ctrl._advantage_estimator = estimator
    ctrl._data_plane_checkpoint_barrier = DataPlaneCheckpointBarrier()
    ctrl._policy_logprobs_required = False
    ctrl._reference_logprobs_required = False
    ctrl._teacher_logprobs_required = False
    ctrl._train_data_dump = None
    ctrl._is_ppo = False
    ctrl._master_config = SimpleNamespace(
        grpo=GRPOConfig(seq_logprob_error_threshold=None)
    )
    ctrl._algo_cfg = ctrl._master_config.grpo
    ctrl._message_level_advantage_penalties_enabled = False
    _stamp_advantage_stage_config(ctrl)
    ctrl._step_log_dict = {
        "reward_partials": [],
        "advantage_partials": [],
        "num_mask_sample_filtered": [],
        "sequence_lengths": [],
        "seq_logprob_error_metrics": [],
    }
    meta = KVBatchMeta(
        partition_id="rollout_data",
        task_name="train",
        sample_ids=[f"sample-{i}" for i in range(batch_size)],
        fields=list(data.keys()),
        tags=_one_group_tags(batch_size),
    )

    result_meta, has_valid_training_tokens = asyncio.run(ctrl._advantage_stage(meta))

    assert not has_valid_training_tokens
    estimator.compute_advantage.assert_not_called()
    assert data_plane.selected_fields is not None
    assert "prev_logprobs" not in data_plane.selected_fields
    assert "generation_logprobs" not in data_plane.selected_fields
    assert data_plane.written_fields is not None
    assert "sample_mask" not in data_plane.written_fields
    assert torch.equal(
        data_plane.written_fields["advantages"],
        torch.zeros(batch_size, sequence_length),
    )
    assert "advantages" in (result_meta.fields or [])


@pytest.mark.parametrize(
    ("tokenless_sample", "empty_response_mask", "full_vocab"),
    [
        (False, False, False),
        (True, False, False),
        (False, True, False),
        (False, False, True),
        (True, False, True),
    ],
)
def test_opd_advantage_stage_reads_teacher_and_student_logprobs(
    tmp_path, tokenless_sample, empty_response_mask, full_vocab
) -> None:
    """SC passes the TQ teacher column under OPD's estimator contract."""
    controller_cls = SingleControllerActor.__ray_metadata__.modified_class
    ctrl = object.__new__(controller_cls)
    captured_kwargs = {}

    class FakeEstimator:
        def compute_advantage(self, **kwargs):
            captured_kwargs.update(kwargs)
            return kwargs["teacher_logprobs"] - kwargs["prev_logprobs"]

    class FakeDataPlane:
        def __init__(self):
            self.put_fields = None

        def get_samples(self, sample_ids, partition_id, select_fields):
            del sample_ids, partition_id
            assert "teacher_reference_logprobs" in select_fields
            assert "generation_logprobs" in select_fields
            data = TensorDict(
                {
                    "input_ids": torch.tensor([[10, 11, 12], [20, 21, 22]]),
                    "input_lengths": torch.tensor([3, 3]),
                    # Prompts of different lengths come back from TQ jagged.
                    "prompt_ids_for_adv": torch.nested.as_nested_tensor(
                        [torch.tensor([10, 11]), torch.tensor([20])],
                        layout=torch.jagged,
                    ),
                    "total_reward": torch.zeros(2),
                    "token_mask": torch.tensor(
                        [[0.0, 1.0, 1.0], [1.0, 0.0, 0.0]]
                        if tokenless_sample
                        else [[0.0, 1.0, 1.0], [0.0, 1.0, 1.0]]
                    ),
                    "sample_mask": torch.ones(2),
                    "mask_sample": torch.zeros(2, dtype=torch.bool),
                    "truncated": torch.zeros(2, dtype=torch.bool),
                    "generation_logprobs": torch.full((2, 3), 0.5),
                    "prev_logprobs": torch.full((2, 3), 0.5),
                    "teacher_reference_logprobs": torch.full((2, 3), 0.75),
                },
                batch_size=(2,),
            )
            if empty_response_mask:
                data["token_mask"].zero_()
            elif full_vocab:
                data["generation_logprobs"] += math.log(2.5)
            return data

        def put_samples(self, sample_ids, partition_id, fields):
            del sample_ids, partition_id
            self.put_fields = fields

    ctrl._advantage_cfg = AdvantageConfig()
    ctrl._advantage_estimator = FakeEstimator()
    ctrl._data_plane_checkpoint_barrier = DataPlaneCheckpointBarrier()
    ctrl._policy_logprobs_required = True
    ctrl._reference_logprobs_required = False
    ctrl._teacher_logprobs_required = True
    ctrl._train_data_dump = JsonDebugWriter(str(tmp_path))
    ctrl._timer = Timer()
    ctrl._train_steps = 0
    ctrl._is_ppo = False
    ctrl._dp_client = FakeDataPlane()
    ctrl._master_config = SimpleNamespace(
        grpo=GRPOConfig(
            seq_logprob_error_threshold=2.0 if full_vocab else None,
            advantage_clip_high=0.1,
        ),
        on_policy_distillation={"enabled": True, "full": {"enabled": full_vocab}},
    )
    ctrl._algo_cfg = ctrl._master_config.grpo
    ctrl._message_level_advantage_penalties_enabled = False
    _stamp_advantage_stage_config(ctrl, opd_full_enabled=full_vocab)
    ctrl._step_log_dict = {
        "reward_partials": [],
        "advantage_partials": [],
        "sequence_lengths": [],
        "seq_logprob_error_metrics": [],
        "num_mask_sample_filtered": [],
    }
    ctrl._opd_gap_sum = 0.0
    ctrl._opd_stat_sum = 0.0
    ctrl._opd_stat_sumsq = 0.0
    ctrl._opd_stat_count = 0
    meta = KVBatchMeta(
        partition_id="rollout_data",
        task_name="train",
        sample_ids=["a", "b"],
        fields=[],
        sequence_lengths=[3, 3],
        tags=_one_group_tags(2),
    )

    enriched, has_valid_training_tokens = asyncio.run(ctrl._advantage_stage(meta))

    assert has_valid_training_tokens == (not empty_response_mask)
    assert ctrl._dp_client.put_fields is not None
    if full_vocab:
        metrics = ctrl._step_log_dict["seq_logprob_error_metrics"][0]
        assert metrics["max_seq_mult_prob_error"] == pytest.approx(2.5)
        assert metrics["num_masked_seqs_by_logprob_error"] == 0
    if empty_response_mask:
        assert not captured_kwargs
        fields = ctrl._dp_client.put_fields
        torch.testing.assert_close(
            tensor_field(fields, "advantages"), torch.zeros(2, 3)
        )
        expected_sample_mask = torch.zeros(2)
        assert "token_mask" not in fields
        torch.testing.assert_close(fields["sample_mask"], expected_sample_mask)
        assert ctrl._opd_stat_count == 0
        return
    assert set(captured_kwargs) >= {
        "teacher_logprobs",
        "prev_logprobs",
        "prompt_ids",
        "rewards",
        "mask",
        "repeated_batch",
    }
    assert "logprobs_policy" not in captured_kwargs
    # The estimator groups on the prompt-group key, not the prompt tokens:
    # both rows here were generated in one group, so they share one baseline
    # even though their prompts differ.
    assert captured_kwargs["prompt_ids"].tolist() == [[0], [0]]
    valid_mask = captured_kwargs["mask"].bool()
    num_valid_tokens = 2 if tokenless_sample else 4
    torch.testing.assert_close(
        (captured_kwargs["teacher_logprobs"] - captured_kwargs["prev_logprobs"])[
            valid_mask
        ],
        torch.full((num_valid_tokens,), 0.25),
    )
    assert "advantages" in (enriched.fields or [])
    assert ctrl._opd_gap_sum == pytest.approx(0.25 * num_valid_tokens)
    assert ctrl._opd_stat_sum == pytest.approx(0.25 * num_valid_tokens)
    assert ctrl._opd_stat_sumsq == pytest.approx(0.25**2 * num_valid_tokens)
    assert ctrl._opd_stat_count == num_valid_tokens
    assert ctrl._dp_client.put_fields is not None
    written_advantages = tensor_field(ctrl._dp_client.put_fields, "advantages")
    torch.testing.assert_close(
        written_advantages[valid_mask],
        torch.full((num_valid_tokens,), 0.1),
    )
    (logged,) = ctrl._step_log_dict["advantage_partials"]
    assert logged.count == num_valid_tokens
    assert logged.minimum == pytest.approx(0.1)
    assert logged.maximum == pytest.approx(0.1)

    dump_timings = ctrl._timer.get_elapsed("train_data_dump")
    assert len(dump_timings) == 1
    assert math.isfinite(dump_timings[0]) and dump_timings[0] > 0

    # The stage writes in the background; the controller flushes before merging.
    ctrl._advantage_computer.flush_train_data_dump()
    ctrl._train_data_dump.finish_step(0, ctrl._train_data_dump_receipts)
    dumped = [
        json.loads(line)
        for line in (tmp_path / "train_data_step1.jsonl").read_text().splitlines()
    ]
    assert dumped[0]["token_ids"] == [[10, 11, 12]]
    for row, written_row in zip(dumped, written_advantages.unbind()):
        torch.testing.assert_close(torch.tensor(row["advantages"][0]), written_row)
    assert dumped[0]["teacher_logprobs"] == [[0.75, 0.75, 0.75]]
    assert dumped[0]["prev_logprobs"] == [[0.5, 0.5, 0.5]]
    # The dump writes each row's real prompt, without the estimator's padding.
    assert [row["prompt_ids"] for row in dumped] == [[[10, 11]], [[20]]]
    if tokenless_sample:
        torch.testing.assert_close(
            ctrl._dp_client.put_fields["sample_mask"], torch.tensor([1.0, 0.0])
        )


def test_opd_advantage_stage_pools_raw_gap_separately_under_tropd() -> None:
    """TROPD and the global baseline reshape the advantage, not the gap metric."""
    controller_cls = SingleControllerActor.__ray_metadata__.modified_class
    ctrl = object.__new__(controller_cls)
    token_mask = torch.tensor([[1.0, 1.0, 1.0], [0.0, 1.0, 0.0]])
    prev_logprobs = torch.tensor([[-1.0, -2.0, -0.5], [-1.5, -1.5, -3.0]])
    teacher_logprobs = torch.tensor([[-0.5, -0.5, -2.0], [-1.0, -1.0, -1.0]])

    class FakeDataPlane:
        def __init__(self):
            self.put_fields = None

        def get_samples(self, sample_ids, partition_id, select_fields):
            del sample_ids, partition_id, select_fields
            return TensorDict(
                {
                    "prompt_ids_for_adv": torch.zeros(2, 3, dtype=torch.long),
                    "total_reward": torch.zeros(2),
                    "token_mask": token_mask,
                    "sample_mask": torch.ones(2),
                    "mask_sample": torch.zeros(2, dtype=torch.bool),
                    "truncated": torch.zeros(2, dtype=torch.bool),
                    "input_lengths": torch.ones(2, dtype=torch.long),
                    "generation_logprobs": prev_logprobs,
                    "prev_logprobs": prev_logprobs,
                    "teacher_reference_logprobs": teacher_logprobs,
                },
                batch_size=(2,),
            )

        def put_samples(self, sample_ids, partition_id, fields):
            del sample_ids, partition_id
            self.put_fields = fields

    ctrl._advantage_cfg = AdvantageConfig()
    ctrl._advantage_estimator = OPDAdvantageEstimator(
        AdvEstimatorConfig(
            name="opd", proximal_teacher_alpha=0.2, subtract_global_baseline=True
        ),
        ClippedPGLossConfig(),
    )
    ctrl._data_plane_checkpoint_barrier = DataPlaneCheckpointBarrier()
    ctrl._policy_logprobs_required = True
    ctrl._reference_logprobs_required = False
    ctrl._teacher_logprobs_required = True
    ctrl._train_data_dump = None
    ctrl._is_ppo = False
    ctrl._dp_client = FakeDataPlane()
    ctrl._master_config = SimpleNamespace(
        grpo=GRPOConfig(seq_logprob_error_threshold=None)
    )
    ctrl._algo_cfg = ctrl._master_config.grpo
    ctrl._message_level_advantage_penalties_enabled = False
    _stamp_advantage_stage_config(ctrl)
    ctrl._step_log_dict = {
        "reward_partials": [],
        "advantage_partials": [],
        "sequence_lengths": [],
        "seq_logprob_error_metrics": [],
        "num_mask_sample_filtered": [],
    }
    ctrl._opd_gap_sum = 0.0
    ctrl._opd_stat_sum = 0.0
    ctrl._opd_stat_sumsq = 0.0
    ctrl._opd_stat_count = 0
    meta = KVBatchMeta(
        partition_id="rollout_data",
        task_name="train",
        sample_ids=["a", "b"],
        fields=[],
        sequence_lengths=[3, 3],
        tags=_one_group_tags(2),
    )

    asyncio.run(ctrl._advantage_stage(meta))

    metrics = _pooled_opd_metrics(
        ctrl._opd_stat_sum,
        ctrl._opd_stat_sumsq,
        ctrl._opd_stat_count,
        gap_sum=ctrl._opd_gap_sum,
    )
    # Raw valid-token gaps are [0.5, 1.5, -1.5, 0.5].
    assert metrics[
        "on_policy_distillation/teacher_student_logprob_gap_mean"
    ] == pytest.approx(0.25)
    assert metrics["on_policy_distillation/adv_mean"] == pytest.approx(0.0, abs=1e-6)
    assert "advantages" in ctrl._dp_client.put_fields
    # The stage reduces the trained advantages to moments rather than keeping
    # the tensor, so read the spread off the column it wrote. That column is
    # post-clip, which is what masked_advantages used to hold, and it crosses
    # the data plane jagged, so compare against a flattened mask.
    written = ctrl._dp_client.put_fields["advantages"]
    trained = torch.masked_select(
        written.values() if written.is_nested else written.reshape(-1),
        token_mask.bool().reshape(-1),
    )
    assert trained.numel() == 4
    assert ctrl._step_log_dict["advantage_partials"][0].count == 4
    assert trained.mean().item() == pytest.approx(0.0, abs=1e-6)
    # Centered, not merely shrunk: the proximal advantages keep their spread.
    assert trained.std().item() > 0.1


def test_pooled_opd_metrics_weight_unequal_chunks_by_valid_token_count() -> None:
    """A small streaming chunk cannot receive the same weight as a large one."""
    # Chunk 1 has values [0, 2]; chunk 2 has [4]. Averaging chunk means
    # would incorrectly produce 2.5. Exact pooling produces mean=2, std=2.
    # The raw gap is pooled over the same tokens but reported on its own.
    metrics = _pooled_opd_metrics(
        stat_sum=6.0,
        stat_sumsq=20.0,
        count=3,
        gap_sum=9.0,
    )

    assert metrics == pytest.approx(
        {
            "on_policy_distillation/teacher_student_logprob_gap_mean": 3.0,
            "on_policy_distillation/adv_mean": 2.0,
            "on_policy_distillation/adv_std": 2.0,
        }
    )


class _EmptySampler:
    # Matches BaseSampler's gated defaults: the controller reads these directly off
    # the sampler, so every pump-driving stub must declare them. Specialized stubs
    # override individual flags to stand in for a different policy.
    uses_pooled_replacements = True
    closes_short_at_exhaustion = False
    requires_shortfall_reconciliation = True

    async def evict(self, *, current_train_weight: int) -> int:
        del current_train_weight
        return 0

    def set_gate_window(self, gate_window: int) -> None:
        self.gate_window = gate_window

    async def select(self, **kwargs):
        del kwargs
        return None, 0


class _OneThenEmptySampler(_EmptySampler):
    def __init__(self, meta: KVBatchMeta) -> None:
        self._meta: KVBatchMeta | None = meta

    async def select(self, **kwargs):
        del kwargs
        if self._meta is None:
            return None, 0
        meta = self._meta
        self._meta = None
        return meta, 1


class _EvictingSampler(_OneThenEmptySampler):
    async def evict(self, *, current_train_weight: int) -> int:
        del current_train_weight
        return 2

    async def select(self, **kwargs):
        meta, num_groups = await super().select(**kwargs)
        return meta, 2 if num_groups else 0


class _FullStepSampler(_OneThenEmptySampler):
    async def select(self, **kwargs):
        meta, num_groups = await super().select(**kwargs)
        return meta, 2 if num_groups else 0


class _ChunkedSampler(_EmptySampler):
    """Assembles one step out of ``chunks`` selects, then goes empty.

    Single-group chunks are the shape the streaming path actually produces and
    the reason ``keep_train_buffers`` exists: every chunk after the first runs
    against an already-open train step. ``groups_per_chunk`` covers the blocking
    (colocated) shape, where the whole step arrives as one multi-group chunk.
    ``select_bounds`` records the (min, max) the pump asked for on each select.
    """

    def __init__(
        self, meta: KVBatchMeta, chunks: int, groups_per_chunk: int = 1
    ) -> None:
        self._meta = meta
        self._remaining = chunks
        self._groups_per_chunk = groups_per_chunk
        self.select_bounds: list[tuple[int, int]] = []

    async def select(self, **kwargs):
        self.select_bounds.append(
            (kwargs["min_prompt_groups"], kwargs["max_prompt_groups"])
        )
        if self._remaining == 0:
            return None, 0
        self._remaining -= 1
        return self._meta, self._groups_per_chunk


class _SequenceSampler(_EmptySampler):
    def __init__(self, metas: list[KVBatchMeta]) -> None:
        self._metas = list(metas)

    async def select(self, **kwargs):
        del kwargs
        if not self._metas:
            return None, 0
        return self._metas.pop(0), 1


class _EmptyBuffer:
    queue_recycle_enabled = False

    def __len__(self) -> int:
        return 0

    @property
    def group_ids(self) -> tuple[str, ...]:
        return ()

    def training_owned_group_ids(self) -> set[str]:
        return set()

    def release_training_claims(
        self, group_ids: list[str], *, completed_version: int
    ) -> None:
        assert not group_ids


class _NoOpTrainer:
    def abort_train_step(self) -> None:
        pass

    def prepare_for_lp_inference(self, keep_train_buffers: bool = False) -> None:
        del keep_train_buffers

    def finish_inference(self) -> None:
        pass

    def prepare_for_training(self) -> None:
        pass

    def begin_train_step(self, loss_fn) -> None:
        del loss_fn

    def train_microbatches_from_meta(
        self, meta: KVBatchMeta, *, train_fields: tuple[str, ...]
    ) -> None:
        del meta, train_fields

    def finish_train_step(self) -> dict:
        return {}

    def offload_to_cpu(self) -> None:
        pass

    def pause_train_step_with_offloading(self) -> None:
        pass

    def sync_params_before_refit(self) -> None:
        pass


class _LpRecordingTrainer(_NoOpTrainer):
    """Records ``keep_train_buffers`` flags and the per-chunk call order.

    ``calls`` may be shared with other doubles so a test can assert the
    interleaving (e.g. the engine stand-down against trainer GPU work).
    """

    def __init__(self, calls: list[object] | None = None) -> None:
        self.keep_train_buffers_calls: list[bool] = []
        self.calls: list[object] = [] if calls is None else calls

    def prepare_for_lp_inference(self, keep_train_buffers: bool = False) -> None:
        self.keep_train_buffers_calls.append(keep_train_buffers)
        self.calls.append("lp_inference_prep")

    def prepare_for_training(self) -> None:
        self.calls.append("prepare_for_training")

    def train_microbatches_from_meta(
        self, meta: KVBatchMeta, *, train_fields: tuple[str, ...]
    ) -> None:
        del meta, train_fields
        self.calls.append("train")

    def get_logprobs_from_meta(self, meta: KVBatchMeta) -> None:
        del meta


class _LogprobRecordingTrainer(_NoOpTrainer):
    def __init__(self) -> None:
        self.policy_logprob_calls = 0
        self.reference_logprob_calls = 0
        self.train_fields_calls: list[tuple[str, ...]] = []

    def get_logprobs_from_meta(self, meta: KVBatchMeta) -> None:
        del meta
        self.policy_logprob_calls += 1

    def get_reference_policy_logprobs_from_meta(self, meta: KVBatchMeta) -> None:
        del meta
        self.reference_logprob_calls += 1

    def train_microbatches_from_meta(
        self, meta: KVBatchMeta, *, train_fields: tuple[str, ...]
    ) -> None:
        del meta
        self.train_fields_calls.append(train_fields)


class _OrderRecordingTrainer(_NoOpTrainer):
    """Records the policy lifecycle into a log shared with the critic double."""

    def __init__(self, calls: list[str]) -> None:
        self.calls = calls

    def prepare_for_lp_inference(self, keep_train_buffers: bool = False) -> None:
        del keep_train_buffers
        self.calls.append("policy.prepare_for_lp_inference")

    def get_logprobs_from_meta(self, meta: KVBatchMeta) -> None:
        del meta
        self.calls.append("policy.get_logprobs_from_meta")

    def finish_inference(self) -> None:
        self.calls.append("policy.finish_inference")

    def prepare_for_training(self) -> None:
        self.calls.append("policy.prepare_for_training")

    def offload_to_cpu(self) -> None:
        self.calls.append("policy.offload_to_cpu")

    def sync_params_before_refit(self) -> None:
        self.calls.append("policy.sync_params_before_refit")


class _EpochRecordingTrainer(_OrderRecordingTrainer):
    """Also records the optimizer-step lifecycle, which the epoch loop repeats."""

    def begin_train_step(self, loss_fn) -> None:
        del loss_fn
        self.calls.append("policy.begin_train_step")

    def train_microbatches_from_meta(
        self, meta: KVBatchMeta, *, train_fields: tuple[str, ...]
    ) -> None:
        del meta, train_fields
        self.calls.append("policy.train_microbatches_from_meta")

    def finish_train_step(self) -> dict:
        self.calls.append("policy.finish_train_step")
        return {}


class _StepMetricRecordingTrainer(_NoOpTrainer):
    def __init__(self, events: list[str]) -> None:
        self._events = events

    def begin_train_step(self, loss_fn) -> None:
        del loss_fn
        self._events.append("begin_train_step")

    def train_microbatches_from_meta(
        self, meta: KVBatchMeta, *, train_fields: tuple[str, ...]
    ) -> None:
        del meta, train_fields
        self._events.append("train_microbatches")

    def finish_train_step(self) -> dict:
        self._events.append("finish_train_step")
        return {}


class _StepMetricRecordingGeneration:
    requires_kv_scale_sync = False

    def __init__(self, events: list[str], dies_in: str | None = None) -> None:
        self._events = events
        self._dies_in = dies_in

    def _record(self, method: str) -> None:
        self._events.append(method)
        if method == self._dies_in:
            raise ActorDiedError()

    def blocks_training(self) -> bool:
        return False

    def snapshot_step_metrics(self) -> None:
        self._record("snapshot_step_metrics")

    def get_step_metrics(self, *, keep_snapshot: bool = False) -> dict[str, float]:
        assert keep_snapshot
        self._record("get_step_metrics")
        return {"vllm/spec_acceptance_rate": 0.8}


class _NoOpDataPlane:
    def clear_samples(self, **kwargs) -> None:
        del kwargs


def _train_pump_controller(*, sampler) -> object:
    controller_cls = SingleControllerActor.__ray_metadata__.modified_class
    ctrl = object.__new__(controller_cls)
    ctrl._rollout_runtime = RolloutRuntimeState()
    ctrl._master_config = SimpleNamespace(
        token_capture=TokenCaptureConfig(),
        grpo=GRPOConfig.model_construct(
            num_prompts_per_step=2,
            max_num_steps=1,
        ),
        # The pump's step epilogue reads the save triggers even when saving
        # is disabled.
        checkpointing=CheckpointingConfig.model_construct(
            enabled=False, save_period=10
        ),
        rollout_recovery=SimpleNamespace(generation_prefix_cuts_enabled=False),
    )
    ctrl._algo_cfg = ctrl._master_config.grpo
    # Only __init__ sets this; 1 means no step padding.
    ctrl._forest_step_row_multiple = 1
    ctrl._message_level_advantage_penalties_enabled = False
    ctrl._async_cfg = SimpleNamespace(
        min_groups_for_streaming_train=1,
        max_groups_for_streaming_train=None,
        log_staleness_buckets=False,
        rollout_failure=SimpleNamespace(min_step_batch_fraction=0.9),
        sampler=SimpleNamespace(
            max_lookahead_versions=1,
            warmup_lookahead_versions=None,
        ),
    )
    ctrl._consumed_samples = 0
    ctrl._total_valid_tokens = 0
    ctrl._timeout = TimeoutChecker(timeout=None, fit_last_save_time=True)
    ctrl._timeout.start_iterations()
    ctrl._advantage_cfg = AdvantageConfig()
    ctrl._policy_logprobs_required = False
    ctrl._warmup_policy_logprobs_required = False
    ctrl._reference_logprobs_required = False
    ctrl._teacher_logprobs_required = False
    ctrl._train_data_dump = None
    ctrl._train_fields = _train_fields_for_step(
        policy_logprobs_required=False,
        reference_logprobs_required=False,
        sampler_head_required=False,
    )
    ctrl._forest_train_fields = ()
    ctrl._advantage_estimator = None
    ctrl._partition_id = "rollout_data"
    ctrl._sampler = sampler
    ctrl._buffer = _EmptyBuffer()
    ctrl._buffer_capacity = asyncio.Semaphore(2)
    ctrl._rollout_exhausted = asyncio.Event()
    attach_rollout_checkpointing(ctrl)
    ctrl._rollout_exhausted.set()
    ctrl._trainer = _NoOpTrainer()
    ctrl._trainer_warmup_task = None
    ctrl._is_ppo = False
    ctrl._streaming_ppo = False
    ctrl._value_dedicated = False
    ctrl._grpo_group_multiple = 1
    ctrl._ppo_epochs = 1
    ctrl._critic_ppo_epochs = 1
    ctrl._value = None
    ctrl._value_loss_fn = None
    # Continuous-serving default; the pump asks before every step's trainer work.
    ctrl._gen = SimpleNamespace(
        requires_kv_scale_sync=False,
        blocks_training=lambda: False,
        snapshot_step_metrics=lambda: None,
        get_step_metrics=lambda *, keep_snapshot=False: {},
    )
    ctrl._rollout_manager = SimpleNamespace(
        set_weight_version=MagicMock(),
        suspend_request_deadlines=MagicMock(),
        resume_request_deadlines=MagicMock(),
        drain_step_reward_metrics=MagicMock(return_value={}),
        filter_zero_variance_groups=False,
        pop_mask_rule_metrics=lambda: {},
    )
    ctrl._loss_fn = None
    ctrl._train_data_dump_late_receipts = []
    ctrl._dp_client = _NoOpDataPlane()
    ctrl._timer = Timer()
    ctrl._trainer_version = 0
    # _step_assembler is a cached_property: left unbuilt here so it seeds from the
    # trainer version and prompts-per-step each test sets before first using it.
    ctrl._train_steps = 0
    attach_rollout_checkpointing(ctrl)
    ctrl._data_plane_checkpoint_barrier = DataPlaneCheckpointBarrier()
    ctrl._batch_replacements = {}
    ctrl._batch_promotions = {}
    ctrl._dynamic_sampling_enabled = False
    # A loose generation-batch budget so dynamic-sampling pump tests do not trip it by
    # default; tests that exercise the budget set these two fields explicitly.
    ctrl._filtered_prompt_budget = 10 * ctrl._algo_cfg.num_prompts_per_step
    ctrl._filtered_prompts_by_step = {}
    ctrl._rollout_runtime.steps_allowed_short = set()
    ctrl._rollout_runtime.finalizer_metrics_by_group = {}
    ctrl._rollout_runtime.finalizer_rewards_by_group = {}
    ctrl._log_full_result_tables = False
    ctrl._step_log_dict = {
        "reward_partials": [],
        "advantage_partials": [],
        "sequence_lengths": [],
        "num_mask_sample_filtered": [],
        "seq_logprob_error_metrics": [],
    }
    ctrl._opd_gap_sum = 0.0
    ctrl._masking_stats_acc = new_masking_stats_accumulator()
    ctrl._rollout_stats_acc = new_rollout_stats_accumulator()
    ctrl._max_total_sequence_length = 32
    ctrl._opd_stat_sum = 0.0
    ctrl._opd_stat_sumsq = 0.0
    ctrl._opd_stat_count = 0
    ctrl._teacher_coordinator = None
    return ctrl


def test_train_pump_stops_after_rollout_exhaustion_and_buffer_drain() -> None:
    ctrl = _train_pump_controller(sampler=_EmptySampler())

    asyncio.run(asyncio.wait_for(ctrl._train_pump(), timeout=1.0))

    assert ctrl._train_steps == 0


def test_train_pump_fails_if_rollout_exhausts_during_partial_step() -> None:
    meta = KVBatchMeta(
        partition_id="rollout_data",
        task_name="train",
        sample_ids=["sample-0"],
        fields=[],
        sequence_lengths=[1],
        tags=_one_group_tags(1),
    )
    ctrl = _train_pump_controller(sampler=_OneThenEmptySampler(meta))

    with pytest.raises(
        RuntimeError,
        match=(
            r"rollout exhausted before a complete training step was assembled: "
            r"dispatched 1/2 prompt groups"
        ),
    ):
        asyncio.run(asyncio.wait_for(ctrl._train_pump(), timeout=1.0))


class _DroppingSampler(_OneThenEmptySampler):
    """Yields one group, then reports the second as never coming.

    Stands in for a prompt that was stamped for this step and then given up on: the
    credit lands while the pump is already waiting for the group, which is the only
    way it happens in a real run and the case that waits forever without the fix.

    ``select`` validates its bounds through the real sampler's own check, so a pump
    that asks for a non-positive batch fails here exactly as it would in production
    rather than being quietly tolerated by a permissive fake.
    """

    def __init__(self, meta: KVBatchMeta, *, credit_in_evict: bool) -> None:
        super().__init__(meta)
        self._credit_in_evict = credit_in_evict
        self.ctrl = None

    def _credit(self) -> None:
        self.ctrl._rollout_runtime.batch_shortfall[self.ctrl._trainer_version] = 1

    async def evict(self, *, current_train_weight: int) -> int:
        del current_train_weight
        # The window between the pump's two reads of the step target. A credit landing
        # here shrinks the target after the loop condition has already passed.
        if self._credit_in_evict and self._meta is None:
            self._credit()
        return 0

    async def select(self, **kwargs):
        BaseSampler._validate_group_bounds(
            kwargs["min_prompt_groups"], kwargs["max_prompt_groups"]
        )
        meta, num_groups = await super().select(**kwargs)
        if meta is None and not self._credit_in_evict:
            self._credit()
        return meta, num_groups


def _dropping_controller(*, credit_in_evict: bool):
    meta = KVBatchMeta(
        partition_id="rollout_data",
        task_name="train",
        sample_ids=["sample-0"],
        fields=[],
        sequence_lengths=[1],
        tags=_one_group_tags(1),
    )
    sampler = _DroppingSampler(meta, credit_in_evict=credit_in_evict)
    ctrl = _train_pump_controller(sampler=sampler)
    sampler.ctrl = ctrl
    # ceil(0.9 * 2) is 2, so the harness's default floor forbids any short step at
    # all; at 0.5 the floor is 1 and closing on the one group it got is legal.
    ctrl._async_cfg.rollout_failure.min_step_batch_fraction = 0.5
    # Rollouts are still running, so the "rollout exhausted" escape is unavailable:
    # a pump that does not act on the credit waits on a group nobody is generating.
    ctrl._rollout_exhausted.clear()
    ctrl._sync_weights = AsyncMock(return_value=0)
    ctrl._logger = MagicMock()
    return ctrl


class _ClosesShortSampler(_OneThenEmptySampler):
    """Yields one group, then nothing: a windowed-style sampler at the end of the data."""

    uses_pooled_replacements = False
    closes_short_at_exhaustion = True

    def __init__(self, meta: KVBatchMeta) -> None:
        super().__init__(meta)
        self.min_prompt_groups_asked: list[int] = []

    def charge_step_for_lost_group(
        self, *, target_step: int | None, assembling_version: int
    ) -> int | None:
        del target_step, assembling_version
        return None

    async def select(self, **kwargs):
        self.min_prompt_groups_asked.append(kwargs["min_prompt_groups"])
        return await super().select(**kwargs)


def _closes_short_controller(*, min_step_batch_fraction: float):
    meta = KVBatchMeta(
        partition_id="rollout_data",
        task_name="train",
        sample_ids=["sample-0"],
        fields=[],
        sequence_lengths=[1],
        tags=_one_group_tags(1),
    )
    sampler = _ClosesShortSampler(meta)
    ctrl = _train_pump_controller(sampler=sampler)
    ctrl._async_cfg.rollout_failure.min_step_batch_fraction = min_step_batch_fraction
    # A full chunk is the whole step, so the first request would ask for 2 groups.
    ctrl._async_cfg.min_groups_for_streaming_train = 2
    ctrl._sync_weights = AsyncMock(return_value=0)
    ctrl._logger = MagicMock()
    return ctrl, sampler


def test_train_pump_closes_the_last_step_short_when_a_windowed_sampler_runs_out(
    monkeypatch,
) -> None:
    """Nothing is charged to a step mid-run, so only the tail can leave one short."""
    # ceil(0.5 * 2) is 1, so closing on the one group it got is legal.
    ctrl, sampler = _closes_short_controller(min_step_batch_fraction=0.5)
    monkeypatch.setattr(single_controller.ray, "cluster_resources", lambda: {})

    asyncio.run(asyncio.wait_for(ctrl._train_pump(), timeout=1.0))

    assert ctrl._train_steps == 1
    assert ctrl._consumed_samples == 1, "the step is what shrank, not the run"
    assert ctrl._rollout_runtime.batch_shortfall == {}, "pruned once the step closed"
    assert ctrl._step_assembler._assembling_version == 1, (
        "a later loss counts toward the next step"
    )
    assert set(sampler.min_prompt_groups_asked) == {1}, (
        "with no more data coming, it takes whatever is left instead of waiting for "
        "a full chunk"
    )


def test_train_pump_still_fails_a_windowed_tail_below_the_floor() -> None:
    """The shortfall at the end of the data is held to min_step_batch_fraction too."""
    # ceil(0.9 * 2) is 2, so a step with only one group is below the floor.
    ctrl, _ = _closes_short_controller(min_step_batch_fraction=0.9)

    with pytest.raises(RuntimeError, match="below the floor"):
        asyncio.run(asyncio.wait_for(ctrl._train_pump(), timeout=1.0))


@pytest.mark.parametrize(
    "min_step_batch_fraction, skipped",
    [(0.5, False), (1.0, True)],
    ids=["trainable_tail", "below_floor_tail"],
)
def test_windowed_tail_under_dynamic_sampling_trains_or_skips_by_the_floor(
    monkeypatch, min_step_batch_fraction: float, skipped: bool
) -> None:
    """A windowed EOF tail is allowed to close short, so the floor decides, not a raise.

    With dynamic sampling on, the exhausted windowed step is marked allowed-short, so
    the final floor check trains it or skips it instead of failing. One group of two:
    a 50% floor (ceil is 1) trains it; a 100% floor (ceil is 2) skips it without an
    optimizer update. The dynamic-sampling-off counterparts above instead raise, since
    a short step is an error when nothing is being filtered.
    """
    ctrl, _ = _closes_short_controller(min_step_batch_fraction=min_step_batch_fraction)
    ctrl._dynamic_sampling_enabled = True
    ctrl._trainer.abort_train_step = MagicMock()
    ctrl._trainer.finish_train_step = MagicMock(return_value={})
    monkeypatch.setattr(single_controller.ray, "cluster_resources", lambda: {})

    asyncio.run(asyncio.wait_for(ctrl._train_pump(), timeout=1.0))

    assert 0 in ctrl._rollout_runtime.steps_allowed_short, (
        "the exhausted windowed step must reach the train-or-skip check, not raise"
    )
    assert ctrl._trainer.abort_train_step.call_count == int(skipped)
    assert ctrl._trainer.finish_train_step.call_count == int(not skipped)
    assert ctrl._consumed_samples == int(not skipped)
    metrics = ctrl._logger.log_metrics.call_args_list[0].args[0]
    assert metrics["skipped_step"] == int(skipped)


@pytest.mark.parametrize(
    ("step_size", "trained", "skipped"),
    [
        (4, 2, False),
        # Nothing is left after rounding, so the step is skipped.
        (2, 0, True),
    ],
)
def test_allowed_short_step_closes_on_whole_group_multiples(
    monkeypatch, step_size: int, trained: int, skipped: bool
) -> None:
    """A step short by one group trains whole multiples of 2 and leaves 1 buffered."""
    buffer = _ReadyGroupBuffer(generations=2)
    buffer.add_groups(step_size - 1)
    ctrl = _train_pump_controller(
        sampler=InOrderSampler(buffer, max_lookahead_versions=1)
    )
    ctrl._grpo_group_multiple = 2
    ctrl._master_config.grpo.num_prompts_per_step = step_size
    ctrl._async_cfg.min_groups_for_streaming_train = 1
    ctrl._async_cfg.rollout_failure.min_step_batch_fraction = 0.5
    ctrl._rollout_runtime.batch_shortfall[0] = 1
    # Dynamic sampling found no spare for a filtered prompt.
    ctrl._rollout_runtime.steps_allowed_short.add(0)
    ctrl._sync_weights = AsyncMock(return_value=0)
    ctrl._logger = MagicMock()
    monkeypatch.setattr(single_controller.ray, "cluster_resources", lambda: {})
    asyncio.run(asyncio.wait_for(ctrl._train_pump(), timeout=2.0))
    assert ctrl._train_steps == 1
    assert ctrl._consumed_samples == trained
    assert len(buffer.meta_list) == 1
    metrics = ctrl._logger.log_metrics.call_args_list[0].args[0]
    assert metrics["skipped_step"] == int(skipped)


@pytest.mark.parametrize(
    ("pooled", "selected", "drawn", "raises"),
    [
        (True, 0, 100, False),
        (False, 2, 8, False),
        (False, 2, 9, True),
        (False, 1, 9, False),
        (False, 1, 10, True),
        (False, 0, 10, False),
        (False, 0, 11, True),
    ],
)
def test_windowed_filtered_budget_counts_selected_plus_drawn(
    pooled: bool, selected: int, drawn: int, raises: bool
) -> None:
    """The after-selection budget is selected-plus-drawn against the whole allowance.

    Budget 10, PPS 2. A pooled sampler is exempt (it charges as it draws). A full step
    (selected == PPS) matches the old budget-minus-PPS behaviour; an EOF tail that
    selected fewer than PPS keeps the larger budget-minus-selected allowance instead of
    being overcounted against a full PPS; a step that selected nothing still accumulates
    draws, so an all-filtered wrapping loader eventually trips the budget.
    """
    ctrl = _train_pump_controller(
        sampler=SimpleNamespace(uses_pooled_replacements=pooled)
    )
    ctrl._filtered_prompt_budget = 10
    ctrl._algo_cfg.dynamic_sampling_max_gen_batches = 5
    ctrl._filtered_prompts_by_step = {3: drawn} if drawn else {}

    if raises:
        with pytest.raises(
            RuntimeError, match="generation batches that step is allowed"
        ):
            ctrl._enforce_windowed_filtered_budget(3, selected)
    else:
        ctrl._enforce_windowed_filtered_budget(3, selected)


def test_the_closes_short_stub_declares_what_the_windowed_sampler_does() -> None:
    """The stub drives the pump tests above, so it must not drift from the real one."""
    windowed = WindowedSampler(MagicMock(), max_staleness_versions=1)
    stub = _ClosesShortSampler(MagicMock())

    assert stub.uses_pooled_replacements == windowed.uses_pooled_replacements
    assert stub.closes_short_at_exhaustion == windowed.closes_short_at_exhaustion
    assert (
        stub.requires_shortfall_reconciliation
        == windowed.requires_shortfall_reconciliation
    )
    for target_step in (None, 3):
        assert stub.charge_step_for_lost_group(
            target_step=target_step, assembling_version=7
        ) == windowed.charge_step_for_lost_group(
            target_step=target_step, assembling_version=7
        )


class _ReadyFirstFilteringSampler(_OneThenEmptySampler):
    """One group, then a filtered group reported through the real ready_first policy.

    Stands in for a dynamic-sampling drop under ready_first: the group is filtered
    after it finishes generating, so it carries no target_step and the pump is already
    waiting on it. The credit goes through StepAssembler.credit_shortfall rather than
    writing the dict, so the real ReadyFirstSampler.charge_step_for_lost_group decides the step.
    """

    def __init__(self, meta: KVBatchMeta) -> None:
        super().__init__(meta)
        self._real = ReadyFirstSampler(MagicMock(), max_staleness_versions=1)
        self.ctrl = None

    uses_pooled_replacements = True
    closes_short_at_exhaustion = False

    def charge_step_for_lost_group(self, *, target_step, assembling_version):
        return self._real.charge_step_for_lost_group(
            target_step=target_step, assembling_version=assembling_version
        )

    async def select(self, **kwargs):
        BaseSampler._validate_group_bounds(
            kwargs["min_prompt_groups"], kwargs["max_prompt_groups"]
        )
        meta, num_groups = await super().select(**kwargs)
        if meta is None:
            # The pool is empty, so the filtered group is lost for good.
            self.ctrl._step_assembler.credit_shortfall(None)
        return meta, num_groups


def test_train_pump_closes_a_ready_first_step_short_on_a_filtered_group(
    monkeypatch,
) -> None:
    """End to end: an unstamped loss shrinks the step being assembled, not a later one."""
    meta = KVBatchMeta(
        partition_id="rollout_data",
        task_name="train",
        sample_ids=["sample-0"],
        fields=[],
        sequence_lengths=[1],
        tags=_one_group_tags(1),
    )
    sampler = _ReadyFirstFilteringSampler(meta)
    ctrl = _train_pump_controller(sampler=sampler)
    sampler.ctrl = ctrl
    # ceil(0.5 * 2) is 1, so closing on the one group it got is legal.
    ctrl._async_cfg.rollout_failure.min_step_batch_fraction = 0.5
    # Rollouts are still running, so the pump cannot fall back to the exhausted path:
    # it has to act on the credit or wait on a group nobody is generating.
    ctrl._rollout_exhausted.clear()
    ctrl._sync_weights = AsyncMock(return_value=0)
    ctrl._logger = MagicMock()
    monkeypatch.setattr(single_controller.ray, "cluster_resources", lambda: {})

    asyncio.run(asyncio.wait_for(ctrl._train_pump(), timeout=1.0))

    assert ctrl._train_steps == 1
    assert ctrl._consumed_samples == 1, "the step is what shrank, not the run"
    train_metrics = ctrl._logger.log_metrics.call_args_list[0].args[0]
    assert train_metrics["dropped_prompt_groups"] == 1
    assert ctrl._rollout_runtime.batch_shortfall == {}, (
        "pruned once the step it was charged to closed"
    )


def test_ready_first_replaces_a_filtered_group_then_shrinks_the_assembling_step() -> (
    None
):
    """Dynamic sampling under ready_first: spare first, then the step being assembled."""
    ctrl = _train_pump_controller(
        sampler=ReadyFirstSampler(MagicMock(), max_staleness_versions=1)
    )
    ctrl._async_cfg.rollout_failure = SimpleNamespace(
        min_step_batch_fraction=0.5,
        on_dropped_prompt="replace",
        max_replacement_attempts=1,
    )
    ctrl._rollout_runtime.replacement_reserve = deque(["spare0"])
    ctrl._rollout_runtime.batch_shortfall = {}
    ctrl._step_assembler._assembling_version = 4

    assert ctrl._take_replacement(0) == "spare0"
    assert ctrl._take_replacement(0) is None, "the pool is now empty"
    ctrl._step_assembler.credit_shortfall(None)

    assert ctrl._rollout_runtime.batch_shortfall == {4: 1}
    assert ctrl._target_groups_for_step(4) == 1, "2 prompts per step, one lost"
    assert ctrl._target_groups_for_step(5) == 2, "the next step is untouched"


class _GatedUnstampedSampler(_FullStepSampler):
    """A whole step in one chunk, from a gated sampler that stamps no step."""

    uses_pooled_replacements = True
    closes_short_at_exhaustion = False

    def charge_step_for_lost_group(
        self, *, target_step: int | None, assembling_version: int
    ) -> int | None:
        return assembling_version if target_step is None else target_step


class _LosingTrainer(_NoOpTrainer):
    """Loses a group of some later step while the chunk trains."""

    def __init__(self) -> None:
        self.ctrl = None

    def train_microbatches_from_meta(
        self, meta: KVBatchMeta, *, train_fields: tuple[str, ...]
    ) -> None:
        del meta, train_fields
        self.ctrl._step_assembler.credit_shortfall(None)


@pytest.mark.parametrize("when", ["training", "selection"])
@pytest.mark.parametrize(
    ("drops", "exhausted"),
    [(1, False), (2, False), (3, False), (1, True), (2, True), (5, True)],
)
def test_unstamped_losses_preserve_selected_groups(
    monkeypatch, when: str, drops: int, exhausted: bool
) -> None:
    """Concurrent losses fill unselected slots, including across an awaited claim."""

    async def exercise() -> None:
        loop = asyncio.get_running_loop()
        first_optimizer_shortfalls = []
        provisional_shortfalls = []

        def lose() -> None:
            for _ in range(drops):
                ctrl._step_assembler.credit_shortfall(None, allow_short=exhausted)
            provisional_shortfalls.append(dict(ctrl._rollout_runtime.batch_shortfall))

        class Sampler(_EmptySampler):
            uses_pooled_replacements = True
            closes_short_at_exhaustion = False

            def __init__(self) -> None:
                self.policy = ReadyFirstSampler(MagicMock(), max_staleness_versions=1)
                self.sizes = [3] + ([5 - drops] if drops < 5 else [])
                self.index = 0

            def charge_step_for_lost_group(self, *, target_step, assembling_version):
                return self.policy.charge_step_for_lost_group(
                    target_step=target_step, assembling_version=assembling_version
                )

            async def select(self, *, min_prompt_groups, max_prompt_groups, **kwargs):
                if self.index == len(self.sizes):
                    return None, 0
                index = self.index
                size = self.sizes[index]
                assert min_prompt_groups <= size <= max_prompt_groups
                self.index += 1
                if index == 0 and when == "selection":
                    await asyncio.sleep(0)
                    lose()
                    await asyncio.sleep(0)
                return KVBatchMeta(
                    partition_id="rollout_data",
                    task_name="train",
                    sample_ids=[f"{index}-{i}" for i in range(size)],
                    fields=[],
                    sequence_lengths=[1] * size,
                    tags=[
                        {GROUP_ID_TAG: f"{index}-{i}", "weight_version": 0}
                        for i in range(size)
                    ],
                ), size

        class Trainer(_NoOpTrainer):
            def __init__(self) -> None:
                self.chunks = 0

            def train_microbatches_from_meta(self, meta, *, train_fields) -> None:
                self.chunks += 1
                if self.chunks == 1 and when == "training":
                    credited = threading.Event()

                    def apply() -> None:
                        lose()
                        credited.set()

                    loop.call_soon_threadsafe(apply)
                    assert credited.wait(timeout=3)

            def finish_train_step(self) -> dict:
                first_optimizer_shortfalls.append(
                    dict(ctrl._rollout_runtime.batch_shortfall)
                )
                return {}

        ctrl = _train_pump_controller(sampler=Sampler())
        ctrl._trainer = Trainer()
        ctrl._algo_cfg.num_prompts_per_step = 4
        ctrl._algo_cfg.max_num_steps = 2
        ctrl._async_cfg.min_groups_for_streaming_train = 3
        ctrl._async_cfg.rollout_failure.min_step_batch_fraction = 0.5
        ctrl._sync_weights = AsyncMock(return_value=0)
        ctrl._logger = MagicMock()

        await asyncio.wait_for(ctrl._train_pump(), timeout=3)

        expected = {0: 1}
        if drops > 1:
            expected[1] = drops - 1
        assert first_optimizer_shortfalls[0] == expected
        assert sum(provisional_shortfalls[0].values()) == drops
        assert ctrl._train_steps == 2
        assert ctrl._consumed_samples == 8 - drops
        assert len(first_optimizer_shortfalls) == (1 if drops == 5 else 2)
        assert ctrl._rollout_runtime.batch_shortfall == {}
        assert not ctrl._rollout_runtime.shortfall_reconciliation_pending
        if exhausted and drops > 1:
            assert {0, 1} <= ctrl._rollout_runtime.steps_allowed_short

    monkeypatch.setattr(single_controller.ray, "cluster_resources", lambda: {})
    asyncio.run(exercise())


@pytest.mark.parametrize("policy", ["stamped", "windowed", "custom"])
def test_selection_reconciliation_preserves_sampler_charge_policy(
    monkeypatch, policy: str
) -> None:
    """Only the sampler's accounting cursor changes; explicit destinations remain."""
    meta = KVBatchMeta(
        partition_id="rollout_data",
        task_name="train",
        sample_ids=["sample-0"],
        fields=[],
        sequence_lengths=[1],
        tags=_one_group_tags(1),
    )

    class Sampler(_ChunkedSampler):
        uses_pooled_replacements = True
        closes_short_at_exhaustion = False

        def charge_step_for_lost_group(self, *, target_step, assembling_version):
            if policy == "windowed":
                return None
            if policy == "stamped":
                return target_step
            return 7

        async def select(self, **kwargs):
            if self._remaining == 2:
                await asyncio.sleep(0)
                for _ in range(2):
                    ctrl._step_assembler.credit_shortfall(
                        7 if policy == "stamped" else None
                    )
            return await super().select(**kwargs)

    ctrl = _train_pump_controller(sampler=Sampler(meta, chunks=2))
    ctrl._sync_weights = AsyncMock(return_value=0)
    ctrl._logger = MagicMock()
    monkeypatch.setattr(single_controller.ray, "cluster_resources", lambda: {})

    asyncio.run(asyncio.wait_for(ctrl._train_pump(), timeout=3))

    assert ctrl._train_steps == 1
    assert ctrl._consumed_samples == 2
    assert ctrl._rollout_runtime.batch_shortfall == (
        {} if policy == "windowed" else {7: 2}
    )


@pytest.mark.parametrize("reconciles", [True, False])
@pytest.mark.parametrize("allow_short", [True, False])
def test_a_loss_racing_selection_defers_only_under_reconciliation(
    reconciles: bool, allow_short: bool
) -> None:
    """A loss that races an awaited selection charges its step immediately; only a
    reconciling sampler also collects the credit and defers the snapshot."""

    class Sampler(_EmptySampler):
        uses_pooled_replacements = True
        closes_short_at_exhaustion = False
        requires_shortfall_reconciliation = reconciles

        def charge_step_for_lost_group(self, *, target_step, assembling_version):
            return assembling_version if target_step is None else target_step

    ctrl = _train_pump_controller(sampler=Sampler())
    asm = ctrl._step_assembler
    asm.begin_step(0)
    # The controller arms a credit sink before awaiting select(), so a racing
    # loss is collected rather than lost (single_controller.py).
    asm.step_assembly.selection_credits = []

    asm.credit_shortfall(None, allow_short=allow_short)

    # Immediate in both cases: the step is charged, and permitted short when exhausted.
    assert ctrl._rollout_runtime.batch_shortfall == {0: 1}
    assert (0 in ctrl._rollout_runtime.steps_allowed_short) == allow_short

    # Credit collection, pending state and snapshot deferral only for a reconciler.
    if reconciles:
        assert asm.step_assembly.selection_credits == [
            ShortfallCredit(None, 0, allow_short)
        ]
        assert ctrl._rollout_runtime.shortfall_reconciliation_pending
    else:
        assert asm.step_assembly.selection_credits == []
        assert not ctrl._rollout_runtime.shortfall_reconciliation_pending


def test_a_group_lost_while_the_last_chunk_trains_counts_toward_the_next_step(
    monkeypatch,
) -> None:
    """Charged to this step it would be pruned with it, and the next would stall."""
    meta = KVBatchMeta(
        partition_id="rollout_data",
        task_name="train",
        sample_ids=["sample-0", "sample-1"],
        fields=[],
        sequence_lengths=[1, 1],
        tags=_one_group_tags(2),
    )
    ctrl = _train_pump_controller(sampler=_GatedUnstampedSampler(meta))
    trainer = _LosingTrainer()
    trainer.ctrl = ctrl
    ctrl._trainer = trainer
    ctrl._sync_weights = AsyncMock(return_value=1)
    ctrl._logger = MagicMock()
    monkeypatch.setattr(single_controller.ray, "cluster_resources", lambda: {})

    asyncio.run(asyncio.wait_for(ctrl._train_pump(), timeout=1.0))

    assert ctrl._train_steps == 1
    assert ctrl._rollout_runtime.batch_shortfall == {1: 1}, (
        "step 1 is the one now short a group"
    )


@pytest.mark.parametrize("credit_in_evict", [False, True])
def test_train_pump_closes_a_step_short_when_a_stamped_prompt_is_dropped(
    monkeypatch, credit_in_evict
) -> None:
    """Both windows a shortfall can be credited in have to close the step.

    Credited before the loop condition is re-read, the target simply falls to what is
    already dispatched. Credited after it, between the two reads, the batch the pump
    would ask for is empty -- which the sampler rejects, so the pump has to notice
    instead of asking. Either way the step trains on what it got.
    """
    ctrl = _dropping_controller(credit_in_evict=credit_in_evict)
    ctrl._batch_replacements = {0: 1}
    ctrl._batch_promotions = {0: 2, 3: 1}
    monkeypatch.setattr(single_controller.ray, "cluster_resources", lambda: {})

    asyncio.run(asyncio.wait_for(ctrl._train_pump(), timeout=1.0))

    assert ctrl._train_steps == 1
    # One group, not the configured two: the step is what shrank, not the run.
    assert ctrl._consumed_samples == 1
    train_metrics = ctrl._logger.log_metrics.call_args_list[0].args[0]
    assert train_metrics["dropped_prompt_groups"] == 1
    assert train_metrics["replaced_prompt_groups"] == 1
    assert train_metrics["promoted_prompt_groups"] == 2
    # Read against version_during_step, not the already-incremented _trainer_version,
    # which would report 0 for every step forever.
    assert ctrl._trainer_version == 1
    # This step's counts are pruned; a later step's survive to be reported by it.
    assert ctrl._rollout_runtime.batch_shortfall == {}
    assert ctrl._batch_replacements == {}
    assert ctrl._batch_promotions == {3: 1}


@pytest.mark.parametrize("credit_in_evict", [False, True])
@pytest.mark.parametrize("fraction, skipped", [(0.5, False), (0.51, True)])
def test_data_exhausted_step_respects_batch_floor(
    monkeypatch, credit_in_evict: bool, fraction: float, skipped: bool
) -> None:
    ctrl = _dropping_controller(credit_in_evict=credit_in_evict)
    ctrl._rollout_runtime.steps_allowed_short.add(0)
    ctrl._async_cfg.rollout_failure.min_step_batch_fraction = fraction
    ctrl._trainer.abort_train_step = MagicMock()
    ctrl._trainer.finish_train_step = MagicMock(return_value={})
    monkeypatch.setattr(single_controller.ray, "cluster_resources", lambda: {})

    asyncio.run(asyncio.wait_for(ctrl._train_pump(), timeout=1.0))

    assert ctrl._trainer.abort_train_step.call_count == int(skipped)
    assert ctrl._trainer.finish_train_step.call_count == int(not skipped)
    assert ctrl._consumed_samples == int(not skipped)
    assert ctrl._train_steps == ctrl._trainer_version == 1
    metrics = ctrl._logger.log_metrics.call_args_list[0].args[0]
    assert metrics["skipped_step"] == int(skipped)
    assert ctrl._buffer_capacity._value == 3
    assert ctrl._sync_weights.await_count == int(not skipped)


def test_skipped_exhausted_step_allows_later_admitted_step_to_train(
    monkeypatch,
) -> None:
    metas = [
        KVBatchMeta(
            partition_id="rollout_data",
            task_name="train",
            sample_ids=[f"sample-{index}"],
            fields=[],
            sequence_lengths=[1],
            tags=_one_group_tags(1),
        )
        for index in range(3)
    ]
    ctrl = _train_pump_controller(sampler=_SequenceSampler(metas))
    ctrl._algo_cfg.max_num_steps = 2
    ctrl._rollout_runtime.steps_allowed_short.add(0)
    ctrl._rollout_runtime.batch_shortfall[0] = 1
    ctrl._trainer.abort_train_step = MagicMock()
    ctrl._trainer.finish_train_step = MagicMock(return_value={})
    ctrl._sync_weights = AsyncMock(return_value=0)
    ctrl._logger = MagicMock()
    monkeypatch.setattr(single_controller.ray, "cluster_resources", lambda: {})

    asyncio.run(asyncio.wait_for(ctrl._train_pump(), timeout=1.0))

    ctrl._trainer.abort_train_step.assert_called_once()
    ctrl._trainer.finish_train_step.assert_called_once()
    assert ctrl._consumed_samples == 2
    assert ctrl._train_steps == ctrl._trainer_version == 2
    metrics = [
        call.args[0]
        for call in ctrl._logger.log_metrics.call_args_list
        if call.kwargs.get("prefix") == "train"
    ]
    assert [item["skipped_step"] for item in metrics] == [1, 0]
    assert ctrl._buffer_capacity._value == 5


def test_data_exhausted_step_with_no_groups_skips_without_opening_optimizer(
    monkeypatch,
) -> None:
    ctrl = _train_pump_controller(sampler=_EmptySampler())
    ctrl._rollout_runtime.steps_allowed_short.add(0)
    ctrl._rollout_runtime.batch_shortfall[0] = 2
    ctrl._trainer.begin_train_step = MagicMock()
    ctrl._trainer.abort_train_step = MagicMock()
    ctrl._trainer.finish_train_step = MagicMock()
    ctrl._logger = MagicMock()
    ctrl._sync_weights = AsyncMock(return_value=0)
    monkeypatch.setattr(single_controller.ray, "cluster_resources", lambda: {})

    asyncio.run(asyncio.wait_for(ctrl._train_pump(), timeout=1.0))

    ctrl._trainer.begin_train_step.assert_not_called()
    ctrl._trainer.abort_train_step.assert_not_called()
    ctrl._trainer.finish_train_step.assert_not_called()
    assert ctrl._consumed_samples == 0
    assert ctrl._train_steps == ctrl._trainer_version == 1
    assert ctrl._logger.log_metrics.call_args_list[0].args[0]["skipped_step"] == 1


def test_train_pump_prunes_stamps_older_than_the_step_that_just_closed(
    monkeypatch,
) -> None:
    """A straggler credited for a step that already closed must not outlive it.

    Popping only the current step's entry would leak those, and they are unreachable
    afterwards: the target is only ever read for the step being assembled.
    """
    meta = KVBatchMeta(
        partition_id="rollout_data",
        task_name="train",
        sample_ids=["sample-0"],
        fields=[],
        sequence_lengths=[1],
        tags=_one_group_tags(1, weight_version=3),
    )
    ctrl = _train_pump_controller(sampler=_OneThenEmptySampler(meta))
    ctrl._async_cfg.rollout_failure.min_step_batch_fraction = 0.5
    ctrl._trainer_version = 3
    ctrl._sync_weights = AsyncMock(return_value=0)
    ctrl._logger = MagicMock()
    ctrl._rollout_runtime.batch_shortfall = {2: 1, 3: 1, 5: 1}
    monkeypatch.setattr(single_controller.ray, "cluster_resources", lambda: {})

    asyncio.run(asyncio.wait_for(ctrl._train_pump(), timeout=1.0))

    assert ctrl._rollout_runtime.batch_shortfall == {5: 1}


@pytest.mark.parametrize(
    (
        "policy_logprobs_required",
        "reference_logprobs_required",
        "expected_policy_calls",
        "expected_reference_calls",
        "single_forward_cispo",
    ),
    [
        (False, False, 0, 0, False),
        (True, False, 1, 0, False),
        (False, True, 0, 1, False),
        (True, True, 1, 1, False),
        pytest.param(False, False, 0, 0, True, id="single-forward-cispo-ready-first"),
    ],
)
def test_train_pump_requests_and_fetches_only_required_logprobs(
    monkeypatch,
    tmp_path,
    policy_logprobs_required: bool,
    reference_logprobs_required: bool,
    expected_policy_calls: int,
    expected_reference_calls: int,
    single_forward_cispo: bool,
) -> None:
    meta = KVBatchMeta(
        partition_id="rollout_data",
        task_name="train",
        sample_ids=["sample-0", "sample-1"],
        fields=[],
        sequence_lengths=[1, 1],
        tags=_one_group_tags(2),
    )
    ctrl = _train_pump_controller(sampler=_FullStepSampler(meta))
    if single_forward_cispo:
        cfg = _grpo_master_config(tmp_path)
        cfg.policy["generation"]["backend"] = "vllm"
        cfg.policy["generation"]["vllm_cfg"] = {"http_api_server_count": 1}
        cfg.async_rl.sampler = ReadyFirstSamplerConfig()
        cfg.loss_fn = ClippedPGLossConfig(
            use_cispo=True,
            force_on_policy_ratio=True,
            use_importance_sampling_correction=True,
            truncated_importance_sampling_type="tis",
            truncated_importance_sampling_ratio=5.0,
            ratio_clip_min=1.0,
            ratio_clip_max=4.0,
            reference_policy_kl_penalty=0.0,
        )
        validate_single_controller_config(cfg)
        ctrl._loss_fn = ClippedPGLossFn(cfg.loss_fn)
        stage_cfg = AdvantageStageConfig.from_master_config(cfg)
        policy_logprobs_required = stage_cfg.policy_logprobs_required
        reference_logprobs_required = stage_cfg.reference_logprobs_required
    ctrl._policy_logprobs_required = policy_logprobs_required
    ctrl._reference_logprobs_required = reference_logprobs_required
    ctrl._train_fields = _train_fields_for_step(
        policy_logprobs_required=policy_logprobs_required,
        reference_logprobs_required=reference_logprobs_required,
        sampler_head_required=False,
    )
    trainer = _LogprobRecordingTrainer()
    ctrl._trainer = trainer
    ctrl._sync_weights = AsyncMock(return_value=1)
    ctrl._logger = MagicMock()
    monkeypatch.setattr(single_controller.ray, "cluster_resources", lambda: {})

    asyncio.run(asyncio.wait_for(ctrl._train_pump(), timeout=1.0))

    assert trainer.policy_logprob_calls == expected_policy_calls
    assert trainer.reference_logprob_calls == expected_reference_calls
    assert trainer.train_fields_calls == [ctrl._train_fields]
    assert ("prev_logprobs" in ctrl._train_fields) is policy_logprobs_required
    assert (
        "reference_policy_logprobs" in ctrl._train_fields
    ) is reference_logprobs_required


def test_train_pump_rejects_step_with_no_valid_training_chunks() -> None:
    meta = KVBatchMeta(
        partition_id="rollout_data",
        task_name="train",
        sample_ids=["sample-0"],
        fields=[],
        sequence_lengths=[1],
        tags=_one_group_tags(1),
    )
    ctrl = _train_pump_controller(sampler=_OneThenEmptySampler(meta))
    ctrl._master_config.grpo.num_prompts_per_step = 1
    ctrl._advantage_stage = AsyncMock(return_value=(meta, False))
    trainer = MagicMock(spec=_NoOpTrainer)
    ctrl._trainer = trainer

    with pytest.raises(
        RuntimeError,
        match="no valid response tokens after filtering",
    ):
        asyncio.run(asyncio.wait_for(ctrl._train_pump(), timeout=1.0))

    trainer.prepare_for_training.assert_called_once_with()
    trainer.begin_train_step.assert_not_called()
    trainer.train_microbatches_from_meta.assert_not_called()
    trainer.finish_train_step.assert_not_called()


def test_train_pump_skips_empty_chunk_and_trains_later_valid_chunk(
    monkeypatch,
) -> None:
    empty_meta = KVBatchMeta(
        partition_id="rollout_data",
        task_name="train",
        sample_ids=["empty-sample"],
        fields=[],
        sequence_lengths=[1],
        tags=_one_group_tags(1),
    )
    valid_meta = KVBatchMeta(
        partition_id="rollout_data",
        task_name="train",
        sample_ids=["valid-sample"],
        fields=[],
        sequence_lengths=[1],
        tags=_one_group_tags(1),
    )
    ctrl = _train_pump_controller(sampler=_SequenceSampler([empty_meta, valid_meta]))
    ctrl._advantage_stage = AsyncMock(
        side_effect=[
            (empty_meta, False),
            (valid_meta, True),
        ]
    )
    trainer = MagicMock(spec=_NoOpTrainer)
    trainer.finish_train_step.return_value = {}
    ctrl._trainer = trainer
    ctrl._sync_weights = AsyncMock(return_value=0)
    ctrl._logger = MagicMock()
    monkeypatch.setattr(single_controller.ray, "cluster_resources", lambda: {})

    asyncio.run(asyncio.wait_for(ctrl._train_pump(), timeout=1.0))

    assert trainer.prepare_for_training.call_count == 2
    trainer.begin_train_step.assert_called_once_with(None)
    trainer.train_microbatches_from_meta.assert_called_once_with(
        valid_meta, train_fields=ctrl._train_fields
    )
    trainer.finish_train_step.assert_called_once_with()
    assert ctrl._train_steps == 1


def test_train_pump_logs_nonzero_stale_group_metrics(monkeypatch) -> None:
    meta = KVBatchMeta(
        partition_id="rollout_data",
        task_name="train",
        sample_ids=["sample-0", "sample-1"],
        fields=[],
        sequence_lengths=[1, 1],
        tags=_one_group_tags(2),
    )
    ctrl = _train_pump_controller(sampler=_EvictingSampler(meta))
    ctrl._sync_weights = AsyncMock(return_value=1)
    ctrl._logger = MagicMock()
    monkeypatch.setattr(single_controller.ray, "cluster_resources", lambda: {})

    asyncio.run(asyncio.wait_for(ctrl._train_pump(), timeout=1.0))

    ctrl._sync_weights.assert_awaited_once_with(
        calibration_data=None, reopen_rollouts=True
    )
    train_metrics = ctrl._logger.log_metrics.call_args_list[0].args[0]
    assert train_metrics["evicted_stale_prompt_groups"] == 2
    assert train_metrics["aborted_stale_inflight_groups"] == 1


@pytest.mark.parametrize("valid_ready_version", [True, False])
def test_train_pump_logs_group_staleness_before_the_weight_update(
    monkeypatch, caplog, valid_ready_version: bool
) -> None:
    metas = [
        KVBatchMeta(
            partition_id="rollout_data",
            task_name="train",
            sample_ids=["fresh_g0", "fresh_g1", "fresh_g2"],
            fields=[],
            sequence_lengths=[1, 1, 1],
            tags=[
                {
                    "weight_version": 5,
                    GROUP_ID_TAG: "fresh",
                    "rollout_category": "ifbench",
                    "ready_weight_version": 5,
                }
            ]
            * 3,
        ),
        KVBatchMeta(
            partition_id="rollout_data",
            task_name="train",
            sample_ids=["old_g0"],
            fields=[],
            sequence_lengths=[1],
            tags=[
                {
                    "weight_version": 3,
                    GROUP_ID_TAG: "old",
                    "rollout_category": "code",
                    "ready_weight_version": 4 if valid_ready_version else 7,
                }
            ],
        ),
    ]
    ctrl = _train_pump_controller(sampler=_SequenceSampler(metas))
    ctrl._async_cfg.log_staleness_buckets = True
    ctrl._trainer_version = 5
    ctrl._sync_weights = AsyncMock(return_value=0)
    ctrl._logger = MagicMock()
    monkeypatch.setattr(single_controller.ray, "cluster_resources", lambda: {})

    asyncio.run(asyncio.wait_for(ctrl._train_pump(), timeout=1.0))

    calls = ctrl._logger.log_metrics.call_args_list
    staleness_calls = [
        (index, call)
        for index, call in enumerate(calls)
        if "staleness/skipped" in call.args[0]
    ]
    assert ctrl._trainer_version == 6
    assert len(staleness_calls) == 1
    index, call = staleness_calls[0]
    metrics = call.args[0]
    assert call.kwargs == {"step": 1}
    if not valid_ready_version:
        assert "Skipping staleness metrics" in caplog.text
        assert metrics == {"staleness/skipped": 1.0}
        ctrl._sync_weights.assert_awaited_once()
        return
    assert metrics["staleness/skipped"] == 0.0
    assert metrics["staleness/total/mean"] == 1
    assert metrics["staleness/total/variance"] == 1
    assert metrics["staleness/total/num_groups"] == 2
    assert metrics["staleness/total/count_0"] == 1
    assert metrics["staleness/total/count_2"] == 1
    assert metrics["staleness/category/ifbench/total/count_0"] == 1
    assert metrics["staleness/category/ifbench/total/num_groups"] == 1
    assert metrics["staleness/category/code/total/num_groups"] == 1
    assert metrics["staleness/pre_queue/count_0"] == 1
    assert metrics["staleness/pre_queue/count_1"] == 1
    assert metrics["staleness/in_queue/count_0"] == 1
    assert metrics["staleness/in_queue/count_1"] == 1
    assert metrics["staleness/category/code/total/count_2"] == 1
    assert metrics["staleness/category/code/pre_queue/count_1"] == 1
    assert metrics["staleness/category/code/in_queue/count_1"] == 1
    assert metrics["staleness/decomposition/frac_known"] == 1
    assert not any(key.endswith("/distribution") for key in metrics)
    assert index < next(
        i for i, log_call in enumerate(calls) if log_call.kwargs.get("step_finished")
    )


def test_train_pump_aggregates_selected_rollout_metrics_across_chunks(
    monkeypatch,
    capsys,
) -> None:
    metas = [
        KVBatchMeta(
            partition_id="rollout_data",
            task_name="train",
            sample_ids=[f"sample-{index}"],
            fields=[],
            sequence_lengths=[1],
            extra_info={ROLLOUT_METRICS: [metrics]},
            tags=_one_group_tags(1),
        )
        for index, metrics in enumerate(
            [
                {
                    "gen_tokens/min": 7,
                    "gen_tokens/max": 10,
                    "total_turns": 2,
                    "accuracy": 0.25,
                    "trajectory_duration_s": 1.0,
                    "histogram/gen_tokens_length": [7, 10],
                },
                {
                    "gen_tokens/min": 3,
                    "gen_tokens/max": 20,
                    "total_turns": 5,
                    "accuracy": 0.75,
                    "trajectory_duration_s": 3.0,
                    "histogram/gen_tokens_length": [3, 20],
                },
            ]
        )
    ]
    ctrl = _train_pump_controller(sampler=_SequenceSampler(metas))
    ctrl._sync_weights = AsyncMock(return_value=0)
    ctrl._logger = MagicMock()
    monkeypatch.setattr(single_controller.ray, "cluster_resources", lambda: {})

    asyncio.run(asyncio.wait_for(ctrl._train_pump(), timeout=1.0))

    train_call = ctrl._logger.log_metrics.call_args_list[0]
    train_metrics = train_call.args[0]
    assert train_metrics["gen_tokens/min"] == 3
    assert train_metrics["gen_tokens/max"] == 20
    assert train_metrics["total_turns"] == 7
    assert train_metrics["accuracy"] == pytest.approx(0.5)
    assert train_metrics["trajectory_duration_s"] == pytest.approx(2.0)
    assert train_metrics["trajectory_duration_s/max"] == 3.0
    assert train_metrics["trajectory_duration_s/p95"] == 3.0
    assert train_metrics["histogram/gen_tokens_length"] == [7, 10, 3, 20]
    assert train_call.kwargs == {"step": 1, "prefix": "train"}
    assert all(ROLLOUT_METRICS not in meta.extra_info for meta in metas)
    assert "histogram/gen_tokens_length" not in capsys.readouterr().out


@pytest.mark.parametrize("snapshot_fails", [False, True])
def test_run_pumps_snapshots_generation_before_dispatch(
    monkeypatch, snapshot_fails: bool
) -> None:
    controller_cls = SingleControllerActor.__ray_metadata__.modified_class
    ctrl = controller_cls.__new__(controller_cls)
    ctrl._environment_checkpoint = SimpleNamespace(check_startup=AsyncMock())
    ctrl._sampler = _EmptySampler()
    ctrl._weight_synchronizer = SimpleNamespace(is_stale=False)
    ctrl._rollout_manager = SimpleNamespace(
        set_weight_version=MagicMock(), set_tally_step_provider=MagicMock()
    )
    ctrl._trainer_version = 0
    ctrl._rollout_restorer = SimpleNamespace(restore=AsyncMock(return_value=False))
    ctrl._trainer_warmup_kwargs = None
    ctrl._algo_cfg = GRPOConfig(val_period=0)
    ctrl._train_steps = 0
    ctrl._trainer_warmup_task = None
    ctrl._engine_supervisor = None
    ctrl._finalizer_actors = []
    ctrl._storage_units = ()
    ctrl._rollout_trace = MagicMock()
    ctrl._train_data_dump = None
    ctrl._finish_pending_save = AsyncMock()
    ctrl._logger = MagicMock()
    ctrl._checkpointer = MagicMock()
    events = []

    def snapshot() -> None:
        events.append("snapshot")
        if snapshot_fails:
            raise ActorDiedError()

    def stop_before_dispatch(coroutine: Any) -> None:
        coroutine.close()
        events.append("dispatch")
        raise RuntimeError("stop before dispatch")

    ctrl._gen = SimpleNamespace(snapshot_step_metrics=snapshot)
    monkeypatch.setattr(asyncio, "create_task", stop_before_dispatch)

    with pytest.raises(RuntimeError, match="stop before dispatch"):
        asyncio.run(ctrl._run_pumps())

    assert events == ["snapshot", "dispatch"]


@pytest.mark.parametrize(
    ("failure", "resume_step", "stop_at_start"),
    [
        ("none", 0, False),
        ("none", 0, True),
        ("none", 1, False),
        ("train", 0, False),
        ("watchdog_grpo", 0, False),
        ("watchdog_ppo", 0, False),
        ("watchdog_value", 0, False),
        ("watchdog_inference", 0, False),
        ("watchdog_cleanup", 0, False),
    ],
)
def test_run_pumps_releases_environment_state_after_checkpoint_shutdown(
    monkeypatch, failure: str, resume_step: int, stop_at_start: bool
) -> None:
    """The last release must keep only the checkpoints left once pruning has finished."""
    controller_cls = SingleControllerActor.__ray_metadata__.modified_class
    ctrl = controller_cls.__new__(controller_cls)
    events: list[str] = []
    worker_started = threading.Event()
    release_worker = threading.Event()

    def blocked_worker() -> None:
        worker_started.set()
        release_worker.wait()

    async def train_pump() -> None:
        if failure in {"train", "watchdog_cleanup"}:
            raise RuntimeError("train pump failed")
        if failure == "watchdog_value":
            await ctrl._drain_ppo_task(
                asyncio.create_task(ctrl._ppo_worker_call(blocked_worker))
            )
        elif failure == "watchdog_inference":

            async def value_inference(*args, **kwargs):
                await ctrl._ppo_worker_call(blocked_worker)

            ctrl._run_value_inference = value_inference
            ctrl._run_policy_logprobs = AsyncMock()
            await ctrl._run_parallel_ppo_inference(
                object(),
                already_prepared=False,
                preserve_train_step=False,
                step_open=False,
                policy_logprobs_required=True,
            )
        elif failure.startswith("watchdog_"):
            await ctrl._ppo_worker_call(blocked_worker)

    async def watchdog() -> None:
        assert await asyncio.to_thread(worker_started.wait, 1.0)
        raise RolloutStall("blocked worker")

    async def forever() -> None:
        await asyncio.Event().wait()

    async def release_environment_state() -> None:
        events.append("release")

    ctrl._environment_checkpoint = SimpleNamespace(check_startup=AsyncMock())
    ctrl._sampler = _EmptySampler()
    ctrl._weight_synchronizer = SimpleNamespace(is_stale=False, shutdown=MagicMock())
    ctrl._rollout_manager = SimpleNamespace(
        set_weight_version=MagicMock(), set_tally_step_provider=MagicMock()
    )
    ctrl._trainer_version = 0
    ctrl._train_steps = resume_step
    ctrl._algo_cfg = SimpleNamespace(val_at_start=stop_at_start or bool(resume_step))
    ctrl._run_validation = AsyncMock(return_value={"accuracy": 1.0})
    ctrl._should_early_stop = MagicMock(return_value=stop_at_start)
    ctrl._rollout_restorer = SimpleNamespace(restore=AsyncMock(return_value=False))
    ctrl._trainer_warmup_kwargs = None
    ctrl._trainer_warmup_task = None
    ctrl._gen = SimpleNamespace(snapshot_step_metrics=MagicMock())
    ctrl._master_config = SimpleNamespace(
        rollout_checkpointing=SimpleNamespace(telemetry_interval_s=None)
    )
    ctrl._gen_fleet = None
    ctrl._engine_supervisor = None
    ctrl._finalizer_actors = []
    ctrl._storage_units = []
    ctrl._rollout_trace = SimpleNamespace(close=MagicMock())
    ctrl._train_data_dump = None
    ctrl._logger = SimpleNamespace(finish=MagicMock())
    ctrl._finish_pending_save = AsyncMock()
    ctrl._checkpointer = SimpleNamespace(
        shutdown=lambda: events.append("checkpointer shutdown")
    )
    ctrl._rollout_snapshots = SimpleNamespace(
        release_environment_state=release_environment_state
    )
    ctrl._is_ppo = failure != "watchdog_grpo"
    ctrl._stream_value_training = failure.startswith("watchdog_") and ctrl._is_ppo
    ctrl._ppo_worker_drain_failed = False
    ctrl._value = SimpleNamespace(
        abort_train_step=MagicMock(), finish_training=MagicMock()
    )
    ctrl._trainer = SimpleNamespace(abort_train_step=MagicMock())
    if failure == "watchdog_cleanup":
        ctrl._value.abort_train_step.side_effect = blocked_worker
    ctrl._train_pump_impl = train_pump
    ctrl._rollout_pump = forever
    ctrl._stall_watchdog_pump = (
        watchdog
        if failure.startswith("watchdog_") and failure != "watchdog_cleanup"
        else forever
    )
    monkeypatch.setattr(single_controller, "_PPO_DRAIN_TIMEOUT_S", 0.05)
    monkeypatch.setattr(single_controller, "rollout_snapshots_enabled", lambda _: False)
    monkeypatch.setattr(single_controller, "stop_storage_units", AsyncMock())

    async def run() -> None:
        task = asyncio.create_task(ctrl._run_pumps())
        try:
            done, _ = await asyncio.wait((task,), timeout=2.0)
            assert done, "watchdog teardown did not respect its independent deadline"
            if failure.startswith("watchdog_") and failure != "watchdog_cleanup":
                with pytest.raises(RolloutStall, match="blocked worker"):
                    task.result()
                ctrl._value.finish_training.assert_not_called()
                ctrl._trainer.abort_train_step.assert_not_called()
                assert ctrl._value.abort_train_step.call_count == int(
                    failure == "watchdog_cleanup"
                )
            elif failure in {"train", "watchdog_cleanup"}:
                with pytest.raises(RuntimeError, match="train pump failed"):
                    task.result()
                if failure == "watchdog_cleanup":
                    assert ctrl._ppo_worker_drain_failed
                    ctrl._value.abort_train_step.assert_called_once()
                    ctrl._value.finish_training.assert_not_called()
                    ctrl._trainer.abort_train_step.assert_not_called()
            else:
                task.result()
        finally:
            release_worker.set()
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)

    asyncio.run(run())

    assert ctrl._run_validation.await_count == int(stop_at_start)
    if stop_at_start:
        ctrl._should_early_stop.assert_called_once_with({"accuracy": 1.0}, initial=True)
    assert events == ["checkpointer shutdown", "release"]


class _RowDataPlane(_NoOpDataPlane):
    """Rows keyed by sample id, so each chunk's advantage stage reads its own."""

    def __init__(self, rows: dict[str, dict[str, torch.Tensor]]) -> None:
        self.rows = rows

    def get_samples(self, *, sample_ids, select_fields, **kwargs) -> TensorDict:
        del kwargs
        return TensorDict(
            {
                name: torch.stack([self.rows[sid][name] for sid in sample_ids])
                for name in select_fields
            },
            batch_size=[len(sample_ids)],
        )

    def put_samples(self, *, sample_ids, fields, **kwargs) -> None:
        del kwargs
        for row, sid in enumerate(sample_ids):
            for name in fields.keys():
                self.rows[sid][name] = fields[name][row].clone()


def test_train_pump_logs_row_stats_once_per_step_and_resets_them(
    monkeypatch,
) -> None:
    """Two steps of two one-group chunks: each step logs only its own rows."""
    # (reward, mask_sample flag, sequence length) per row, one list per group.
    groups = [
        [(1.0, False, 30), (0.0, True, 8)],  # step 1: mixed only via the masked row
        [(1.0, False, 20), (1.0, False, 8)],  # step 1: all pass
        [(0.0, False, 8), (0.0, False, 8)],  # step 2: all fail
        [(1.0, False, 8), (0.0, False, 8)],  # step 2: mixed
    ]
    rows: dict[str, dict[str, torch.Tensor]] = {}
    metas = []
    for group, members in enumerate(groups):
        sample_ids = [f"g{group}-{member}" for member in range(len(members))]
        for sid, (reward, flagged, length) in zip(sample_ids, members):
            rows[sid] = {
                "total_reward": torch.tensor(reward),
                "token_mask": torch.tensor([0.0, 1.0, 1.0]),
                "sample_mask": torch.tensor(1.0),
                "mask_sample": torch.tensor(flagged),
                "truncated": torch.tensor(False),
                "input_lengths": torch.tensor(length),
            }
        metas.append(
            KVBatchMeta(
                partition_id="rollout_data",
                task_name="train",
                sample_ids=sample_ids,
                fields=[],
                sequence_lengths=[3] * len(members),
                extra_info={
                    ROLLOUT_METRICS: [{"mask_rules/eval_incomplete_rate": 0.5}]
                },
                tags=[
                    {"weight_version": 0, GROUP_ID_TAG: f"group-{group}"}
                    for _ in members
                ],
            )
        )

    ctrl = _train_pump_controller(sampler=_SequenceSampler(metas))
    algo = GRPOConfig(
        num_prompts_per_step=2,
        num_generations_per_prompt=2,
        max_num_steps=2,
        seq_logprob_error_threshold=None,
    )
    ctrl._master_config.grpo = ctrl._algo_cfg = algo
    ctrl._advantage_estimator = _MaskRecordingAdvantageEstimator()
    ctrl._dp_client = _RowDataPlane(rows)
    _stamp_advantage_stage_config(ctrl)
    ctrl._max_total_sequence_length = 32
    ctrl._rollout_manager.pop_mask_rule_metrics = MagicMock(
        side_effect=[
            {
                "mask_rules/rollouts_seen": 4.0,
                "mask_rules/eval_incomplete_reward_mean": 0.0,
            },
            {},
        ]
    )
    ctrl._sync_weights = AsyncMock(return_value=0)
    ctrl._logger = MagicMock()
    monkeypatch.setattr(single_controller.ray, "cluster_resources", lambda: {})

    asyncio.run(asyncio.wait_for(ctrl._train_pump(), timeout=5.0))

    assert ctrl._train_steps == 2
    step_1, step_2 = (
        call.args[0]
        for call in ctrl._logger.log_metrics.call_args_list
        if call.kwargs.get("prefix") == "train"
    )
    # Step 1: the flagged row does not train but still votes (include).
    assert step_1["masking/rows"] == 4.0
    assert step_1["masking/env_flag_rows"] == 1.0
    assert step_1["masking/trained_rows"] == 3.0
    assert step_1["masking/reinstated_rows"] == 1.0
    assert step_1["masking/groups"] == 2.0
    assert step_1["groups/count"] == 2.0
    assert step_1["groups/mixed_count"] == 1.0
    # Two of the three trained rows sit in the all-pass group.
    assert step_1["groups/zero_advantage_sample_frac"] == pytest.approx(2 / 3)
    assert step_1["gen_tokens/mean"] == 2.0
    # Only the 30-token row is above 90 % of max_total_sequence_length (32).
    assert step_1["seq_len/frac_above_90pct_ctx"] == pytest.approx(1 / 3)
    # Both rule-metric families reach the step: per-group rates and step totals.
    assert step_1["mask_rules/eval_incomplete_rate"] == 0.5
    assert step_1["mask_rules/rollouts_seen"] == 4.0
    assert step_1["mask_rules/eval_incomplete_reward_mean"] == 0.0
    # Step 2 starts from empty accumulators: nothing is carried over from step 1.
    assert step_2["masking/rows"] == 4.0
    assert step_2["masking/env_flag_rows"] == 0.0
    assert step_2["masking/trained_rows"] == 4.0
    assert step_2["masking/groups"] == 2.0
    assert step_2["groups/count"] == 2.0
    assert step_2["groups/mixed_count"] == 1.0
    assert step_2["seq_len/frac_above_90pct_ctx"] == 0.0
    assert "mask_rules/rollouts_seen" not in step_2
    assert ctrl._rollout_manager.pop_mask_rule_metrics.call_count == 2


@pytest.mark.parametrize("dies_in", [None, "get_step_metrics"])
def test_train_pump_collects_generation_metrics_at_step_boundaries(
    monkeypatch, dies_in
) -> None:
    """A shard killed mid-step (grpo_dp_single_controller_chaos) must not end the pump
    from the metrics fan-out; the typed failure belongs to the probe/refit paths."""
    meta = KVBatchMeta(
        partition_id="rollout_data",
        task_name="train",
        sample_ids=["sample-0"],
        fields=[],
        sequence_lengths=[1],
        tags=_one_group_tags(1),
    )
    events: list[str] = []
    ctrl = _train_pump_controller(sampler=_ChunkedSampler(meta, chunks=2))
    ctrl._trainer = _StepMetricRecordingTrainer(events)
    ctrl._gen = _StepMetricRecordingGeneration(events, dies_in=dies_in)
    ctrl._sync_weights = AsyncMock(return_value=0)
    ctrl._logger = MagicMock()
    monkeypatch.setattr(single_controller.ray, "cluster_resources", lambda: {})

    asyncio.run(asyncio.wait_for(ctrl._train_pump(), timeout=1.0))

    assert events == [
        "begin_train_step",
        "train_microbatches",
        "train_microbatches",
        "finish_train_step",
        "get_step_metrics",
    ]
    train_metrics = ctrl._logger.log_metrics.call_args_list[0].args[0]
    if dies_in == "get_step_metrics":
        assert "vllm/spec_acceptance_rate" not in train_metrics
    else:
        assert train_metrics["vllm/spec_acceptance_rate"] == pytest.approx(0.8)


def test_train_pump_logs_generation_prefix_restores_with_prefix_cuts(
    monkeypatch,
) -> None:
    meta = KVBatchMeta(
        partition_id="rollout_data",
        task_name="train",
        sample_ids=["sample-0"],
        fields=[],
        sequence_lengths=[1],
        tags=_one_group_tags(1),
    )
    events: list[str] = []
    ctrl = _train_pump_controller(sampler=_ChunkedSampler(meta, chunks=2))
    ctrl._trainer = _StepMetricRecordingTrainer(events)
    ctrl._gen = _StepMetricRecordingGeneration(events, dies_in=None)
    ctrl._gen.get_generation_prefix_counts = lambda: {
        "restored_calls": 3,
        "restored_prefix_tokens": 120,
        "progress_read_hold_us": 2,
    }
    ctrl._master_config.rollout_recovery.generation_prefix_cuts_enabled = True
    ctrl._sync_weights = AsyncMock(return_value=0)
    ctrl._logger = MagicMock()
    monkeypatch.setattr(single_controller.ray, "cluster_resources", lambda: {})

    asyncio.run(asyncio.wait_for(ctrl._train_pump(), timeout=1.0))

    train_metrics = ctrl._logger.log_metrics.call_args_list[0].args[0]
    assert train_metrics["generation_prefix/restored_calls"] == 3.0
    assert train_metrics["generation_prefix/restored_prefix_tokens"] == 120.0
    assert train_metrics["generation_prefix/progress_read_hold_us"] == 2.0


@pytest.mark.parametrize(
    "engine_blocks_training", [False, True], ids=["streaming", "blocking"]
)
def test_train_pump_chunked_step_by_engine_regime(
    monkeypatch, engine_blocks_training
) -> None:
    """One step, observed under both engine regimes.

    Streaming: the step arrives as two single-group chunks. The engine is
    never stood down, the rollout gate stays open, and the configured
    streaming minimum reaches the sampler. The logprob detour between chunks
    must not offload the trainer's grad buffers — mcore's offload frees the
    gradients earlier chunks accumulated rather than copying them out. First
    chunk: no step open, the offload is worth taking; later chunks: buffers
    stay resident.

    Blocking (colocated Megatron): setup pins min_groups_for_streaming_train
    == num_prompts_per_step, so the pump demands the whole step from the
    sampler (min == max) and it arrives as one chunk; the gate is closed and
    the engine slept exactly once, before any trainer GPU work.
    """
    meta = KVBatchMeta(
        partition_id="rollout_data",
        task_name="train",
        sample_ids=["sample-0"],
        fields=[],
        sequence_lengths=[1],
        tags=_one_group_tags(1),
    )
    # num_prompts_per_step is 2 in the harness: two single-group chunks close
    # the streaming step, one two-group chunk the blocking one.
    sampler = (
        _ChunkedSampler(meta, chunks=1, groups_per_chunk=2)
        if engine_blocks_training
        else _ChunkedSampler(meta, chunks=2)
    )
    ctrl = _train_pump_controller(sampler=sampler)
    if engine_blocks_training:
        # Mirror the colocated setup invariant the config validator enforces.
        ctrl._async_cfg.min_groups_for_streaming_train = 2
    ctrl._policy_logprobs_required = True
    calls: list[object] = []

    def _finish_generation() -> None:
        calls.append(("finish_generation", ctrl._rollout_permitted.is_set()))

    trainer = _LpRecordingTrainer(calls)
    ctrl._trainer = trainer
    ctrl._gen = SimpleNamespace(
        requires_kv_scale_sync=False,
        blocks_training=lambda: engine_blocks_training,
        finish_generation=_finish_generation,
        snapshot_step_metrics=lambda: None,
        get_step_metrics=lambda *, keep_snapshot=False: {},
    )
    ctrl._rollout_permitted = asyncio.Event()
    ctrl._rollout_permitted.set()
    ctrl._sync_weights = AsyncMock(return_value=0)
    ctrl._logger = MagicMock()
    monkeypatch.setattr(single_controller.ray, "cluster_resources", lambda: {})

    asyncio.run(asyncio.wait_for(ctrl._train_pump(), timeout=1.0))

    assert ctrl._train_steps == 1
    chunk = ["lp_inference_prep", "prepare_for_training", "train"]
    if engine_blocks_training:
        # Stood down exactly once, with the gate already closed, before the
        # trainer touched the GPUs; the whole step then ran as one chunk. The
        # (mocked) post-step _sync_weights reopens the gate.
        assert calls == [("finish_generation", False)] + chunk
        assert trainer.keep_train_buffers_calls == [False]
        assert not ctrl._rollout_permitted.is_set()
        assert sampler.select_bounds == [(2, 2)]
        # Frozen requests' deadline clocks pause with the engine.
        ctrl._rollout_manager.suspend_request_deadlines.assert_called_once()
    else:
        assert calls == chunk * 2
        assert trainer.keep_train_buffers_calls == [False, True]
        assert ctrl._rollout_permitted.is_set()
        assert sampler.select_bounds[0] == (1, 2)
        ctrl._rollout_manager.suspend_request_deadlines.assert_not_called()
    ctrl._sync_weights.assert_awaited_once_with(
        calibration_data=None, reopen_rollouts=True
    )


def test_train_pump_does_not_offload_the_policy_on_a_grpo_run(monkeypatch) -> None:
    """The pre-critic offload is PPO-only: GRPO has no critic to make room for."""
    meta = KVBatchMeta(
        partition_id="rollout_data",
        task_name="train",
        sample_ids=["sample-0"],
        fields=[],
        sequence_lengths=[1],
        tags=_one_group_tags(1),
    )
    calls: list[str] = []
    ctrl = _train_pump_controller(sampler=_ChunkedSampler(meta, chunks=2))
    ctrl._policy_logprobs_required = False
    ctrl._reference_logprobs_required = False
    ctrl._trainer = _OrderRecordingTrainer(calls)
    ctrl._sync_weights = AsyncMock(return_value=1)
    ctrl._logger = MagicMock()
    monkeypatch.setattr(single_controller.ray, "cluster_resources", lambda: {})

    asyncio.run(asyncio.wait_for(ctrl._train_pump(), timeout=1.0))

    assert ctrl._train_steps == 1
    assert "policy.offload_to_cpu" not in calls


class _OverfilledSampler(_EmptySampler):
    """A buffer generation has already raced far ahead of the trainer.

    Grants whatever the pump asks for, up to what is ready. That is the part of
    the sampler contract the cap depends on: the only thing standing between a
    full buffer and a single step-sized dispatch is the bound the pump passes
    in, so a fake that returns a fixed size cannot show the cap working.
    """

    def __init__(self, meta: KVBatchMeta, ready: int) -> None:
        self._meta = meta
        self.ready = ready
        self.select_bounds: list[tuple[int, int]] = []
        self.chunks: list[int] = []

    async def select(self, **kwargs):
        min_prompt_groups = kwargs["min_prompt_groups"]
        max_prompt_groups = kwargs["max_prompt_groups"]
        self.select_bounds.append((min_prompt_groups, max_prompt_groups))
        if self.ready < min_prompt_groups:
            return None, 0
        granted = min(self.ready, max_prompt_groups)
        self.ready -= granted
        self.chunks.append(granted)
        return self._meta, granted


def _chunk_cap_controller(
    monkeypatch, *, cap: int | None, num_prompts: int, floor: int, ready: int = 8
):
    """A pump over a buffer holding ``ready`` groups the trainer has not taken."""
    meta = KVBatchMeta(
        partition_id="rollout_data",
        task_name="train",
        sample_ids=["sample-0"],
        fields=[],
        sequence_lengths=[1],
        tags=_one_group_tags(1),
    )
    sampler = _OverfilledSampler(meta, ready=ready)
    ctrl = _train_pump_controller(sampler=sampler)
    ctrl._algo_cfg.num_prompts_per_step = num_prompts
    ctrl._async_cfg.min_groups_for_streaming_train = floor
    ctrl._async_cfg.max_groups_for_streaming_train = cap
    ctrl._policy_logprobs_required = False
    ctrl._reference_logprobs_required = False
    ctrl._trainer = _OrderRecordingTrainer([])
    ctrl._sync_weights = AsyncMock(return_value=1)
    ctrl._logger = MagicMock()
    monkeypatch.setattr(single_controller.ray, "cluster_resources", lambda: {})
    return ctrl, sampler


def test_an_uncapped_pump_swallows_a_generation_lead_in_one_chunk(
    monkeypatch,
) -> None:
    """The behaviour the cap exists to bound, stated as the baseline.

    Training is slow, so generation has run 64 groups ahead of an 8-group step.
    Uncapped, the first select asks for the whole outstanding step and the
    buffer can satisfy it, so the step is one chunk and the trainers and
    advantage stage materialize all 8 groups' rows together.
    """
    ctrl, sampler = _chunk_cap_controller(
        monkeypatch, cap=None, num_prompts=8, floor=2, ready=64
    )

    asyncio.run(asyncio.wait_for(ctrl._train_pump(), timeout=1.0))

    assert sampler.chunks == [8]
    assert ctrl._train_steps == 1


def test_a_capped_pump_takes_only_the_cap_from_an_overfilled_buffer(
    monkeypatch,
) -> None:
    """Same lead, capped: the chunk size is the cap, not what is available.

    The buffer can hand over the whole step on the first select and is asked for
    the cap instead, so no single dispatch carries more than the cap's rows. The
    lead itself is untouched -- the step still consumes exactly
    ``num_prompts_per_step`` groups, so capping changes how much is materialized
    at once, not how much the step trains on.
    """
    ctrl, sampler = _chunk_cap_controller(
        monkeypatch, cap=2, num_prompts=8, floor=2, ready=64
    )

    asyncio.run(asyncio.wait_for(ctrl._train_pump(), timeout=1.0))

    assert sampler.chunks == [2, 2, 2, 2]
    assert max(upper for _, upper in sampler.select_bounds) == 2
    assert sampler.ready == 64 - 8
    assert ctrl._train_steps == 1


def test_a_capped_chunk_keeps_its_floor_and_still_closes_an_uneven_step(
    monkeypatch,
) -> None:
    """A cap bounds the chunk without costing the floor or stranding the tail.

    The floor rides along on every full chunk, so a capped run still waits for a
    worthwhile batch rather than streaming single groups. The last chunk of an
    uneven step is smaller than the floor, and only there does the clamp fire,
    so the step still closes instead of waiting for groups that will not come.
    """
    ctrl, sampler = _chunk_cap_controller(
        monkeypatch, cap=2, num_prompts=3, floor=2, ready=64
    )

    asyncio.run(asyncio.wait_for(ctrl._train_pump(), timeout=1.0))

    # Full chunk carries the configured floor; the 1-group tail clamps it down.
    assert sampler.select_bounds == [(2, 2), (1, 1)]
    assert sampler.chunks == [2, 1]
    assert ctrl._train_steps == 1


# ── PPO ────────────────────────────────────────────────────────────────────


class _NoOpValue:
    """Records the critic lifecycle the pump drives around each stage.

    Pass a shared list and a prefix to interleave this log with the policy's.
    """

    def __init__(self, calls: list[str] | None = None, prefix: str = "") -> None:
        self.calls: list[str] = [] if calls is None else calls
        self._prefix = prefix
        self.inference_calls: list[tuple[str, bool]] = []
        self.trained_sample_ids: list[list[str]] = []

    def _record(self, name: str) -> None:
        self.calls.append(f"{self._prefix}{name}")

    def prepare_for_inference(self, *, preserve_train_step: bool = False) -> None:
        self.inference_calls.append(("prepare_for_inference", preserve_train_step))
        self._record("prepare_for_inference")

    def get_values_from_meta(self, meta: KVBatchMeta, **kwargs) -> None:
        del meta
        self._record("get_values_from_meta")

    def finish_inference(self, *, preserve_train_step: bool = False) -> None:
        self.inference_calls.append(("finish_inference", preserve_train_step))
        self._record("finish_inference")

    def prepare_for_training(self) -> None:
        self._record("prepare_for_training")

    def begin_train_step(self, loss_fn, **kwargs) -> None:
        self._record("begin_train_step")

    def train_microbatches_from_meta(self, meta: KVBatchMeta) -> None:
        self._record("train_microbatches_from_meta")

    def train_from_meta(self, meta: KVBatchMeta, loss_fn, **kwargs) -> dict:
        self.trained_sample_ids.append(meta.sample_ids)
        self._record("train_from_meta")
        return {
            "loss": torch.tensor([0.25]),
            "grad_norm": torch.tensor([1.5]),
            "all_mb_metrics": {"vf_clipfrac": [0.0], "values_min": [-1.0]},
        }

    def abort_train_step(self) -> None:
        self._record("abort_train_step")

    def finish_train_step(self) -> dict:
        self._record("finish_train_step")
        return {
            "loss": torch.tensor([0.25]),
            "grad_norm": torch.tensor([1.5]),
            "all_mb_metrics": {"vf_clipfrac": [0.0], "values_min": [-1.0]},
        }

    def finish_training(self) -> None:
        self._record("finish_training")


def _ppo_train_pump_controller(
    *,
    sampler,
    policy_training_start_step: int = 0,
    value: _NoOpValue | None = None,
    ppo_epochs: int = 1,
    critic_ppo_epochs: int | None = None,
    value_training_mode: str = "whole_batch",
) -> tuple[object, _NoOpValue]:
    ctrl = _train_pump_controller(sampler=sampler)
    value = _NoOpValue() if value is None else value
    ctrl._is_ppo = True
    ctrl._ppo_epochs = ppo_epochs
    ctrl._critic_ppo_epochs = (
        ppo_epochs if critic_ppo_epochs is None else critic_ppo_epochs
    )
    ctrl._value = value
    ctrl._value_loss_fn = MagicMock(name="value_loss_fn")
    ctrl._master_config.grpo = None
    ctrl._master_config.ppo = PPOConfig.model_construct(
        val_period=0,
        num_prompts_per_step=1,
        max_num_steps=1,
        policy_training_start_step=policy_training_start_step,
        seq_logprob_error_threshold=None,
        value_training_mode=value_training_mode,
    )
    ctrl._algo_cfg = ctrl._master_config.ppo
    ctrl._stream_value_training = value_training_mode == "streamed"
    ctrl._message_level_advantage_penalties_enabled = False
    ctrl._sync_weights = AsyncMock(return_value=0)
    ctrl._logger = MagicMock()
    return ctrl, value


def test_whole_batch_value_mode_replays_all_chunks_per_critic_epoch() -> None:
    first_meta = _single_group_meta()
    second_meta = _single_group_meta()
    second_meta.sample_ids = ["sample-1"]
    controller, value = _ppo_train_pump_controller(
        sampler=_OneThenEmptySampler(first_meta),
        value_training_mode="whole_batch",
    )

    asyncio.run(controller._value_train_epochs([first_meta, second_meta], num_epochs=2))

    assert value.calls == [
        "prepare_for_training",
        "train_from_meta",
        "train_from_meta",
        "finish_training",
    ]
    assert value.trained_sample_ids == [
        ["sample-0", "sample-1"],
        ["sample-0", "sample-1"],
    ]


class _PrivilegedValue(_NoOpValue):
    """Records the privilege kwargs each critic call receives."""

    def __init__(self) -> None:
        super().__init__()
        self.privilege_kwargs: list[tuple[str, dict]] = []

    def get_values_from_meta(self, meta: KVBatchMeta, **kwargs) -> None:
        self.privilege_kwargs.append(("forward", kwargs))
        super().get_values_from_meta(meta)

    def train_from_meta(self, meta: KVBatchMeta, loss_fn, **kwargs) -> dict:
        self.privilege_kwargs.append(("train", kwargs))
        return super().train_from_meta(meta, loss_fn)


def test_privileged_value_calls_carry_the_batch_prefixes() -> None:
    # Without these kwargs the critic would train and predict blind, silently.
    first_meta = _single_group_meta()
    second_meta = _single_group_meta()
    second_meta.sample_ids = ["sample-1"]
    controller, value = _ppo_train_pump_controller(
        sampler=_OneThenEmptySampler(first_meta),
        value=_PrivilegedValue(),
        value_training_mode="whole_batch",
    )
    controller._privilege_store = MagicMock()
    controller._privilege_store.prefixes_for.side_effect = lambda meta: {
        "instance": tuple(meta.sample_ids)
    }

    asyncio.run(controller._value_stage(first_meta))
    asyncio.run(controller._value_train_epochs([first_meta, second_meta], num_epochs=1))

    assert value.privilege_kwargs == [
        ("forward", {"privilege_prefixes": {"instance": ("sample-0",)}}),
        (
            "train",
            {
                "gbs": None,
                "train_fields": DP_VALUE_TRAIN_FIELDS,
                "privilege_prefixes": {"instance": ("sample-0", "sample-1")},
            },
        ),
    ]


def test_value_training_rejects_missing_loss_before_preparation() -> None:
    meta = _single_group_meta()
    controller, value = _ppo_train_pump_controller(
        sampler=_OneThenEmptySampler(meta),
    )
    controller._value_loss_fn = None

    with pytest.raises(RuntimeError, match="requires a value loss function"):
        asyncio.run(controller._value_train_epochs([meta], num_epochs=1))

    assert value.calls == []


def test_ppo_value_training_mode_defaults_to_whole_batch_and_rejects_unknown() -> None:
    assert PPOConfig().value_training_mode == "whole_batch"
    with pytest.raises(ValueError, match="value_training_mode"):
        PPOConfig(value_training_mode="unknown")


def _single_group_meta() -> KVBatchMeta:
    return KVBatchMeta(
        partition_id="rollout_data",
        task_name="train",
        sample_ids=["sample-0"],
        fields=[],
        sequence_lengths=[1],
        tags=_one_group_tags(1),
    )


def test_train_pump_parks_the_policy_on_cpu_across_the_critic_stages(
    monkeypatch,
) -> None:
    """The critic shares the training GPUs, so the two models never overlap.

    The critic forward runs first, and the policy stays resident from log-prob
    inference through policy training and early refit.
    """
    meta = _single_group_meta()
    calls: list[str] = []
    ctrl, _ = _ppo_train_pump_controller(
        sampler=_OneThenEmptySampler(meta),
        value=_NoOpValue(calls=calls, prefix="critic."),
        value_training_mode="split",
    )
    ctrl._policy_logprobs_required = True
    ctrl._trainer = _OrderRecordingTrainer(calls)
    ctrl._advantage_stage = AsyncMock(return_value=(meta, True))
    monkeypatch.setattr(single_controller.ray, "cluster_resources", lambda: {})

    asyncio.run(asyncio.wait_for(ctrl._train_pump(), timeout=1.0))

    assert calls == [
        "policy.offload_to_cpu",
        "critic.prepare_for_inference",
        "critic.get_values_from_meta",
        "critic.finish_inference",
        "policy.prepare_for_lp_inference",
        "policy.get_logprobs_from_meta",
        "policy.prepare_for_training",
        "policy.offload_to_cpu",
        "critic.prepare_for_training",
        "critic.begin_train_step",
        "critic.train_microbatches_from_meta",
        "critic.finish_train_step",
        "critic.finish_training",
    ]


@pytest.mark.parametrize("policy_logprobs_required", [False, True])
def test_dedicated_value_keeps_both_models_resident_during_ppo_step(
    monkeypatch, policy_logprobs_required
) -> None:
    meta = _single_group_meta()
    calls: list[str] = []
    value = _NoOpValue(calls=calls, prefix="critic.")
    ctrl, _ = _ppo_train_pump_controller(
        sampler=_OneThenEmptySampler(meta), value=value
    )
    ctrl._value_dedicated = True
    ctrl._policy_logprobs_required = policy_logprobs_required
    trainer = _OrderRecordingTrainer(calls)
    trainer.prepare_for_lp_inference = MagicMock(wraps=trainer.prepare_for_lp_inference)
    trainer.offload_to_cpu = MagicMock(wraps=trainer.offload_to_cpu)
    trainer.finish_inference = MagicMock(wraps=trainer.finish_inference)
    ctrl._trainer = trainer
    ctrl._advantage_stage = AsyncMock(return_value=(meta, True))
    monkeypatch.setattr(single_controller.ray, "cluster_resources", lambda: {})

    asyncio.run(asyncio.wait_for(ctrl._train_pump(), timeout=1.0))

    trainer.offload_to_cpu.assert_not_called()
    trainer.finish_inference.assert_not_called()
    if policy_logprobs_required:
        trainer.prepare_for_lp_inference.assert_called_once_with(
            keep_train_buffers=True
        )
    else:
        trainer.prepare_for_lp_inference.assert_not_called()
    assert value.inference_calls == [
        ("prepare_for_inference", False),
        ("finish_inference", False),
    ]
    assert calls.count("critic.prepare_for_training") == 1
    assert calls.count("critic.finish_training") == 1


def test_parallel_ppo_inference_overlaps_and_joins_value_metadata() -> None:
    async def run() -> None:
        original_meta = object()
        value_meta = object()
        value_started = asyncio.Event()
        logprobs_started = asyncio.Event()

        async def value_stage(meta: object, **kwargs: object) -> object:
            assert meta is original_meta
            assert kwargs == {
                "already_prepared": True,
                "preserve_train_step": True,
                "overlaps_policy": True,
            }
            value_started.set()
            await asyncio.wait_for(logprobs_started.wait(), timeout=1.0)
            return value_meta

        async def logprobs(meta: object, **kwargs: object) -> None:
            assert meta is original_meta
            assert kwargs == {
                "step_open": True,
                "policy_logprobs_required": True,
            }
            logprobs_started.set()
            await asyncio.wait_for(value_started.wait(), timeout=1.0)

        controller_cls = SingleControllerActor.__ray_metadata__.modified_class
        controller = object.__new__(controller_cls)
        controller._run_value_inference = value_stage
        controller._run_policy_logprobs = logprobs
        result = await asyncio.wait_for(
            controller._run_parallel_ppo_inference(
                original_meta,
                already_prepared=True,
                preserve_train_step=True,
                step_open=True,
                policy_logprobs_required=True,
            ),
            timeout=1.0,
        )
        assert result is value_meta

    asyncio.run(run())


def test_dedicated_train_pump_overlaps_value_and_policy_inference(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    meta = _single_group_meta()
    calls: list[str] = []
    value = _NoOpValue(calls=calls, prefix="critic.")
    controller, _ = _ppo_train_pump_controller(
        sampler=_OneThenEmptySampler(meta), value=value
    )
    controller._value_dedicated = True
    controller._policy_logprobs_required = True
    trainer = _OrderRecordingTrainer(calls)
    controller._trainer = trainer
    value_started = threading.Event()
    logprobs_started = threading.Event()
    value_forward = value.get_values_from_meta
    logprobs_forward = trainer.get_logprobs_from_meta

    def concurrent_value_forward(batch_meta: KVBatchMeta, **kwargs: Any) -> None:
        value_started.set()
        assert logprobs_started.wait(timeout=1.0)
        value_forward(batch_meta, **kwargs)

    def concurrent_logprobs_forward(batch_meta: KVBatchMeta) -> None:
        logprobs_started.set()
        assert value_started.wait(timeout=1.0)
        logprobs_forward(batch_meta)

    value.get_values_from_meta = concurrent_value_forward
    trainer.get_logprobs_from_meta = concurrent_logprobs_forward

    async def advantage_stage(
        batch_meta: KVBatchMeta, *, policy_logprobs_required: bool | None = None
    ) -> tuple[KVBatchMeta, bool]:
        assert policy_logprobs_required is True
        assert "values" in batch_meta.fields
        assert value_started.is_set() and logprobs_started.is_set()
        return batch_meta, True

    controller._advantage_stage = AsyncMock(side_effect=advantage_stage)
    monkeypatch.setattr(single_controller.ray, "cluster_resources", lambda: {})

    asyncio.run(asyncio.wait_for(controller._train_pump(), timeout=3.0))

    assert calls.count("critic.get_values_from_meta") == 1
    assert calls.count("policy.get_logprobs_from_meta") == 1


def test_parallel_ppo_inference_drains_peer_after_failure() -> None:
    async def run() -> None:
        logprobs_started = asyncio.Event()
        release_logprobs = asyncio.Event()
        logprobs_finished = asyncio.Event()

        async def value_stage(meta: object, **kwargs: object) -> object:
            await asyncio.wait_for(logprobs_started.wait(), timeout=1.0)
            raise RuntimeError("value inference failed")

        async def logprobs(meta: object, **kwargs: object) -> None:
            logprobs_started.set()
            await release_logprobs.wait()
            logprobs_finished.set()

        controller_cls = SingleControllerActor.__ray_metadata__.modified_class
        controller = object.__new__(controller_cls)
        controller._run_value_inference = value_stage
        controller._run_policy_logprobs = logprobs
        task = asyncio.create_task(
            controller._run_parallel_ppo_inference(
                object(),
                already_prepared=False,
                preserve_train_step=False,
                step_open=False,
                policy_logprobs_required=True,
            )
        )
        await asyncio.wait_for(logprobs_started.wait(), timeout=1.0)
        await asyncio.sleep(0)
        assert not task.done()
        release_logprobs.set()
        with pytest.raises(RuntimeError, match="value inference failed"):
            await asyncio.wait_for(task, timeout=1.0)
        assert logprobs_finished.is_set()

    asyncio.run(run())


def test_parallel_ppo_inference_drains_both_tasks_on_cancellation() -> None:
    async def run() -> None:
        value_started = asyncio.Event()
        logprobs_started = asyncio.Event()
        release = asyncio.Event()
        finished: list[str] = []

        async def value_stage(meta: object, **kwargs: object) -> object:
            value_started.set()
            await release.wait()
            finished.append("value")
            return meta

        async def logprobs(meta: object, **kwargs: object) -> None:
            logprobs_started.set()
            await release.wait()
            finished.append("logprobs")

        controller_cls = SingleControllerActor.__ray_metadata__.modified_class
        controller = object.__new__(controller_cls)
        controller._run_value_inference = value_stage
        controller._run_policy_logprobs = logprobs
        task = asyncio.create_task(
            controller._run_parallel_ppo_inference(
                object(),
                already_prepared=False,
                preserve_train_step=False,
                step_open=False,
                policy_logprobs_required=True,
            )
        )
        await asyncio.wait_for(value_started.wait(), timeout=1.0)
        await asyncio.wait_for(logprobs_started.wait(), timeout=1.0)
        task.cancel()
        await asyncio.sleep(0)
        assert not task.done()
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, timeout=1.0)
        assert set(finished) == {"value", "logprobs"}

    asyncio.run(run())


def test_train_pump_parks_the_policy_when_neither_logprob_is_needed(
    monkeypatch,
) -> None:
    """No logprob means no prepare_for_lp_inference, so nothing else would park
    the policy optimizer before the critic runs."""
    meta = _single_group_meta()
    calls: list[str] = []
    ctrl, _ = _ppo_train_pump_controller(
        sampler=_OneThenEmptySampler(meta),
        value=_NoOpValue(calls=calls, prefix="critic."),
    )
    ctrl._policy_logprobs_required = False
    ctrl._reference_logprobs_required = False
    ctrl._trainer = _OrderRecordingTrainer(calls)
    ctrl._advantage_stage = AsyncMock(return_value=(meta, True))
    monkeypatch.setattr(single_controller.ray, "cluster_resources", lambda: {})

    asyncio.run(asyncio.wait_for(ctrl._train_pump(), timeout=1.0))

    assert "policy.prepare_for_lp_inference" not in calls
    assert calls.index("policy.offload_to_cpu") < calls.index(
        "critic.prepare_for_inference"
    )


def test_train_pump_offloads_only_for_the_two_critic_residencies(monkeypatch) -> None:
    """Policy inference and training share a residency between critic stages."""
    meta = _single_group_meta()
    calls: list[str] = []
    ctrl, _ = _ppo_train_pump_controller(
        sampler=_OneThenEmptySampler(meta),
        value=_NoOpValue(calls=calls, prefix="critic."),
    )
    ctrl._policy_logprobs_required = True
    ctrl._trainer = _OrderRecordingTrainer(calls)
    ctrl._advantage_stage = AsyncMock(return_value=(meta, True))
    monkeypatch.setattr(single_controller.ray, "cluster_resources", lambda: {})

    asyncio.run(asyncio.wait_for(ctrl._train_pump(), timeout=1.0))

    assert calls.count("policy.offload_to_cpu") == 2
    assert "policy.finish_inference" not in calls
    assert "policy.sync_params_before_refit" not in calls
    policy_forward = calls.index("policy.get_logprobs_from_meta")
    policy_training = calls.index("policy.prepare_for_training")
    assert "policy.offload_to_cpu" not in calls[policy_forward:policy_training]


def test_train_pump_logs_critic_metrics(monkeypatch) -> None:
    meta = _single_group_meta()
    ctrl, _ = _ppo_train_pump_controller(sampler=_OneThenEmptySampler(meta))
    ctrl._advantage_stage = AsyncMock(return_value=(meta, True))
    monkeypatch.setattr(single_controller.ray, "cluster_resources", lambda: {})

    asyncio.run(asyncio.wait_for(ctrl._train_pump(), timeout=1.0))

    train_metrics = ctrl._logger.log_metrics.call_args_list[0].args[0]
    assert train_metrics["critic/loss"].item() == pytest.approx(0.25)
    assert train_metrics["critic/grad_norm"].item() == pytest.approx(1.5)
    assert "critic/explained_var" in train_metrics


def test_train_pump_skips_the_critic_on_an_empty_chunk(monkeypatch) -> None:
    """No training tokens means no GAE returns to regress against."""
    meta = _single_group_meta()
    ctrl, value = _ppo_train_pump_controller(sampler=_OneThenEmptySampler(meta))
    ctrl._advantage_stage = AsyncMock(return_value=(meta, False))
    monkeypatch.setattr(single_controller.ray, "cluster_resources", lambda: {})

    with pytest.raises(RuntimeError, match="no valid response tokens after filtering"):
        asyncio.run(asyncio.wait_for(ctrl._train_pump(), timeout=1.0))

    assert "begin_train_step" not in value.calls
    # The forward still ran -- it is what the advantage stage consumes.
    assert "get_values_from_meta" in value.calls


@pytest.mark.parametrize("ppo_epochs", [1, 2])
@pytest.mark.parametrize(
    "engine_blocks_training", [False, True], ids=["streaming", "blocking"]
)
def test_train_pump_freezes_the_policy_during_critic_warmup(
    monkeypatch, capsys, ppo_epochs, engine_blocks_training
) -> None:
    """Below policy_training_start_step the critic trains alone: no optimizer
    step, and no weight transfer to generation either. The frozen policy does
    not shorten the critic's own epoch loop. A blocking (colocated) engine is
    the one exception on the sync: it was stood down at step start and its
    wake rides the sync, so the sync runs for the wake alone -- a reshard of
    the frozen weights."""
    critic_ppo_epochs = 3
    meta = _single_group_meta()
    ctrl, value = _ppo_train_pump_controller(
        sampler=_OneThenEmptySampler(meta),
        policy_training_start_step=1,
        ppo_epochs=ppo_epochs,
        critic_ppo_epochs=critic_ppo_epochs,
        value_training_mode="split",
    )
    stand_downs: list[bool] = []
    if engine_blocks_training:
        ctrl._gen = SimpleNamespace(
            requires_kv_scale_sync=False,
            blocks_training=lambda: True,
            wake_carries_weight_updates=lambda: True,
            finish_generation=lambda: stand_downs.append(
                ctrl._rollout_permitted.is_set()
            ),
            snapshot_step_metrics=lambda: None,
            get_step_metrics=lambda *, keep_snapshot=False: {},
        )
        ctrl._rollout_permitted = asyncio.Event()
        ctrl._rollout_permitted.set()
    trainer = MagicMock(spec=_NoOpTrainer)
    ctrl._trainer = trainer
    ctrl._advantage_stage = AsyncMock(return_value=(meta, True))
    monkeypatch.setattr(single_controller.ray, "cluster_resources", lambda: {})

    asyncio.run(asyncio.wait_for(ctrl._train_pump(), timeout=1.0))

    assert value.calls.count("finish_train_step") == critic_ppo_epochs
    trainer.prepare_for_training.assert_not_called()
    trainer.begin_train_step.assert_not_called()
    trainer.finish_train_step.assert_not_called()
    trainer.sync_params_before_refit.assert_not_called()
    if engine_blocks_training:
        # Stood down once per step (not per epoch), with the gate already
        # closed; the sync (mocked -- the real one reopens the gate) is the wake.
        assert stand_downs == [False]
        ctrl._rollout_manager.suspend_request_deadlines.assert_called_once()
        ctrl._sync_weights.assert_awaited_once_with(
            calibration_data=None, reopen_rollouts=True
        )
    else:
        ctrl._sync_weights.assert_not_awaited()
        ctrl._rollout_manager.suspend_request_deadlines.assert_not_called()
    # The step still closed and published the new version, so staleness
    # accounting keeps working through the warmup.
    assert ctrl._train_steps == 1
    assert ctrl._trainer_version == 1
    ctrl._rollout_manager.set_weight_version.assert_called_once_with(1)
    assert "Critic warmup complete" not in capsys.readouterr().out


def test_train_pump_trains_the_policy_once_warmup_is_over(monkeypatch, capsys) -> None:
    meta = _single_group_meta()
    ctrl, _ = _ppo_train_pump_controller(
        sampler=_OneThenEmptySampler(meta),
        policy_training_start_step=1,
    )
    ctrl._train_steps = 1
    ctrl._trainer_version = 1
    ctrl._algo_cfg.max_num_steps = 2
    trainer = MagicMock(spec=_NoOpTrainer)
    trainer.finish_train_step.return_value = {}
    ctrl._trainer = trainer
    ctrl._advantage_stage = AsyncMock(return_value=(meta, True))
    monkeypatch.setattr(single_controller.ray, "cluster_resources", lambda: {})

    asyncio.run(asyncio.wait_for(ctrl._train_pump(), timeout=1.0))

    trainer.begin_train_step.assert_called_once()
    trainer.finish_train_step.assert_called_once_with()
    ctrl._sync_weights.assert_awaited_once_with(calibration_data=None)
    # Announced exactly once, on the step that crosses the boundary.
    assert capsys.readouterr().out.count("Critic warmup complete") == 1


@pytest.mark.parametrize("warmup", [True, False])
@pytest.mark.parametrize("dedicated", [True, False])
def test_in_loss_ppo_runs_the_policy_logprob_pass_only_during_critic_warmup(
    monkeypatch, warmup, dedicated
) -> None:
    """With in-loss filtering the policy loss decides rejections, but it does not
    run during critic warmup, so those steps take the separate pass instead."""
    meta = _single_group_meta()
    ctrl, _ = _ppo_train_pump_controller(
        sampler=_OneThenEmptySampler(meta),
        policy_training_start_step=1,
    )
    ctrl._warmup_policy_logprobs_required = True
    ctrl._value_dedicated = dedicated
    if not warmup:
        ctrl._train_steps = 1
        ctrl._trainer_version = 1
        ctrl._algo_cfg.max_num_steps = 2
    trainer = MagicMock(spec=_NoOpTrainer)
    trainer.get_logprobs_from_meta = MagicMock()
    trainer.finish_train_step.return_value = {}
    ctrl._trainer = trainer
    ctrl._advantage_stage = AsyncMock(return_value=(meta, True))
    monkeypatch.setattr(single_controller.ray, "cluster_resources", lambda: {})

    asyncio.run(asyncio.wait_for(ctrl._train_pump(), timeout=1.0))

    assert trainer.get_logprobs_from_meta.call_count == (1 if warmup else 0)
    # The advantage stage then applies the threshold exactly as with the flag off.
    assert ctrl._advantage_stage.await_args.kwargs == {
        "policy_logprobs_required": warmup
    }


def test_train_pump_groups_ppo_epochs_by_model(monkeypatch) -> None:
    """Each model stays resident for all of its PPO epochs.

    Every actor epoch finishes before the single early refit and critic epochs."""
    meta = _single_group_meta()
    calls: list[str] = []
    ctrl, _ = _ppo_train_pump_controller(
        sampler=_OneThenEmptySampler(meta),
        value=_NoOpValue(calls=calls, prefix="critic."),
        ppo_epochs=2,
    )
    ctrl._trainer = _EpochRecordingTrainer(calls)
    ctrl._advantage_stage = AsyncMock(return_value=(meta, True))
    monkeypatch.setattr(single_controller.ray, "cluster_resources", lambda: {})

    asyncio.run(asyncio.wait_for(ctrl._train_pump(), timeout=1.0))

    assert calls == [
        # Neither logprob is required here, so the policy is parked up front.
        "policy.offload_to_cpu",
        "critic.prepare_for_inference",
        "critic.get_values_from_meta",
        "critic.finish_inference",
        "policy.prepare_for_training",
        "policy.begin_train_step",
        "policy.train_microbatches_from_meta",
        "policy.finish_train_step",
        "policy.begin_train_step",
        "policy.train_microbatches_from_meta",
        "policy.finish_train_step",
        "policy.offload_to_cpu",
        "critic.prepare_for_training",
        "critic.train_from_meta",
        "critic.train_from_meta",
        "critic.finish_training",
    ]
    # Still one RL step, so one refit and one version bump.
    ctrl._sync_weights.assert_awaited_once_with(calibration_data=None)
    assert ctrl._trainer_version == 1


def test_train_pump_runs_all_critic_epochs_after_actor_epochs(monkeypatch) -> None:
    """Independent critic epochs share one residency and do not update policy."""
    meta = _single_group_meta()
    calls: list[str] = []
    ctrl, _ = _ppo_train_pump_controller(
        sampler=_OneThenEmptySampler(meta),
        value=_NoOpValue(calls=calls, prefix="critic."),
        ppo_epochs=1,
        critic_ppo_epochs=3,
        value_training_mode="split",
    )
    ctrl._trainer = _EpochRecordingTrainer(calls)
    ctrl._advantage_stage = AsyncMock(return_value=(meta, True))
    monkeypatch.setattr(single_controller.ray, "cluster_resources", lambda: {})

    asyncio.run(asyncio.wait_for(ctrl._train_pump(), timeout=1.0))

    assert calls == [
        # Neither logprob is required here, so the policy is parked up front.
        "policy.offload_to_cpu",
        "critic.prepare_for_inference",
        "critic.get_values_from_meta",
        "critic.finish_inference",
        "policy.prepare_for_training",
        "policy.begin_train_step",
        "policy.train_microbatches_from_meta",
        "policy.finish_train_step",
        "policy.offload_to_cpu",
        "critic.prepare_for_training",
        "critic.begin_train_step",
        "critic.train_microbatches_from_meta",
        "critic.finish_train_step",
        "critic.begin_train_step",
        "critic.train_microbatches_from_meta",
        "critic.finish_train_step",
        "critic.begin_train_step",
        "critic.train_microbatches_from_meta",
        "critic.finish_train_step",
        "critic.finish_training",
    ]
    ctrl._sync_weights.assert_awaited_once_with(calibration_data=None)


class _StreamingPPOTrainer(_EpochRecordingTrainer):
    """Reject destructive offload while an optimizer step owns accumulated grads."""

    def __init__(self, calls: list[str]) -> None:
        super().__init__(calls)
        self.step_open = False
        self.gradients_offloaded = False
        self.gradient_sum = 0
        self.optimizer_gradient_sums: list[int] = []
        self.trained_metas: list[KVBatchMeta] = []
        self.sharding_annotations = SimpleNamespace(get_axis_size=lambda axis: 1)

    def begin_train_step(self, loss_fn) -> None:
        assert not self.step_open
        self.step_open = True
        self.gradient_sum = 0
        super().begin_train_step(loss_fn)

    def train_microbatches_from_meta(
        self, meta: KVBatchMeta, *, train_fields: tuple[str, ...]
    ) -> None:
        assert self.step_open
        assert not self.gradients_offloaded
        self.gradient_sum += sum(meta.sequence_lengths)
        self.trained_metas.append(meta)
        super().train_microbatches_from_meta(meta, train_fields=train_fields)

    def finish_train_step(self) -> dict:
        assert self.step_open
        assert not self.gradients_offloaded
        self.optimizer_gradient_sums.append(self.gradient_sum)
        self.step_open = False
        return super().finish_train_step()

    def abort_train_step(self) -> None:
        self.step_open = False
        self.calls.append("policy.abort_train_step")

    def pause_train_step_with_offloading(self) -> None:
        assert self.step_open
        assert not self.gradients_offloaded, "pending step was offloaded twice"
        self.gradients_offloaded = True
        self.calls.append("policy.pause_train_step_with_offloading")

    def prepare_for_training(self) -> None:
        self.gradients_offloaded = False
        super().prepare_for_training()

    def offload_to_cpu(self) -> None:
        assert not self.step_open, "pending policy gradients would be lost"
        super().offload_to_cpu()

    def finish_inference(self) -> None:
        assert not self.step_open, "pending policy gradients would be lost"
        super().finish_inference()


class _StreamingPPOValue(_NoOpValue):
    def __init__(self, calls: list[str]) -> None:
        super().__init__(calls=calls, prefix="critic.")
        self.inference_prepared = False
        self.trained_metas: list[KVBatchMeta] = []
        self.step_open = False
        self.optimizer_updates = 0
        self.sharding_annotations = SimpleNamespace(get_axis_size=lambda axis: 1)

    def prepare_for_inference(self, *, preserve_train_step: bool = False) -> None:
        assert not self.inference_prepared, "critic was already prepared"
        assert preserve_train_step == self.step_open
        self.inference_prepared = True
        super().prepare_for_inference(preserve_train_step=preserve_train_step)

    def get_values_from_meta(self, meta: KVBatchMeta, **kwargs) -> None:
        assert self.inference_prepared
        super().get_values_from_meta(meta)

    def finish_inference(self, *, preserve_train_step: bool = False) -> None:
        assert self.inference_prepared
        assert preserve_train_step == self.step_open
        self.inference_prepared = False
        super().finish_inference(preserve_train_step=preserve_train_step)

    def prepare_for_training(self) -> None:
        assert not self.inference_prepared
        super().prepare_for_training()

    def train_microbatches_from_meta(self, meta: KVBatchMeta) -> None:
        assert self.step_open
        self.trained_metas.append(meta)
        super().train_microbatches_from_meta(meta)

    def begin_train_step(self, loss_fn, gbs: int | None = None) -> None:
        assert gbs is None
        assert not self.step_open
        self.step_open = True
        super().begin_train_step(loss_fn)

    def finish_train_step(self) -> dict:
        assert self.step_open
        self.step_open = False
        self.optimizer_updates += 1
        return super().finish_train_step()

    def abort_train_step(self) -> None:
        self.step_open = False
        super().abort_train_step()

    def train_from_meta(self, meta: KVBatchMeta, loss_fn, **kwargs) -> dict:
        self.trained_metas.append(meta)
        return super().train_from_meta(meta, loss_fn, **kwargs)


class _StreamingPPODataPlane(_NoOpDataPlane):
    def __init__(self, calls: list[str]) -> None:
        self.calls = calls
        self.cleared_ids: list[str] = []

    def clear_samples(self, *, sample_ids: list[str], partition_id: str) -> None:
        del partition_id
        self.cleared_ids.extend(sample_ids)
        self.calls.append("clear_samples")


def _streaming_ppo_controller(
    monkeypatch: pytest.MonkeyPatch,
    *,
    valid_chunks: tuple[bool, ...] = (True, True, True),
    critic_epochs: int = 2,
    warmup: bool = False,
    value_training_mode: str = "whole_batch",
) -> tuple[object, list[KVBatchMeta], list[str]]:
    calls: list[str] = []
    metas = [
        KVBatchMeta(
            partition_id="rollout_data",
            task_name="train",
            sample_ids=[f"group-{index}_g0"],
            fields=["input_ids", "token_mask"],
            sequence_lengths=[index + 1],
            tags=[{"weight_version": 0, GROUP_ID_TAG: f"group-{index}"}],
        )
        for index in range(len(valid_chunks))
    ]
    ctrl, _ = _ppo_train_pump_controller(
        sampler=_SequenceSampler(metas),
        value=_StreamingPPOValue(calls),
        critic_ppo_epochs=critic_epochs,
        policy_training_start_step=int(warmup),
        value_training_mode=value_training_mode,
    )
    ctrl._value_dedicated = value_training_mode == "streamed"
    ctrl._streaming_ppo = True
    ctrl._ppo_group_multiple = 1
    ctrl._ppo_min_remaining_groups = 1
    ctrl._algo_cfg.num_prompts_per_step = len(metas)
    ctrl._master_config.policy = {"dynamic_batching": {"enabled": True}}
    ctrl._master_config.value = {"dynamic_batching": {"enabled": True}}
    ctrl._trainer = _StreamingPPOTrainer(calls)
    ctrl._dp_client = _StreamingPPODataPlane(calls)
    ctrl._policy_logprobs_required = True
    validity = iter(valid_chunks)

    async def advantage_stage(
        meta: KVBatchMeta, *, policy_logprobs_required: bool | None = None
    ) -> tuple[KVBatchMeta, bool]:
        assert "values" in meta.fields
        assert policy_logprobs_required is True
        calls.append("gae")
        return meta.with_fields(["advantages", "returns"]), next(validity)

    async def sync_weights(*, calibration_data) -> int:
        assert calibration_data is None
        assert ctrl._trainer_version == 1
        assert ctrl._rollout_snapshots._optimizer_commit_in_progress
        calls.append("refit")
        return 0

    ctrl._advantage_stage = AsyncMock(side_effect=advantage_stage)
    ctrl._sync_weights = AsyncMock(side_effect=sync_weights)
    monkeypatch.setattr(single_controller.ray, "cluster_resources", lambda: {})
    return ctrl, metas, calls


def test_dedicated_streaming_ppo_keeps_models_resident_and_replays_split_critic(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ctrl, metas, calls = _streaming_ppo_controller(monkeypatch, critic_epochs=2)
    ctrl._value_dedicated = True
    ctrl._algo_cfg.value_training_mode = "split"

    asyncio.run(asyncio.wait_for(ctrl._train_pump(), timeout=1.0))

    assert "policy.offload_to_cpu" not in calls
    assert "policy.pause_train_step_with_offloading" not in calls
    assert calls.count("policy.finish_train_step") == 1
    assert calls.index("policy.finish_train_step") < calls.index("refit")
    assert calls.index("refit") < calls.index("critic.begin_train_step")
    assert calls.count("critic.begin_train_step") == 2
    assert calls.count("critic.finish_train_step") == 2
    assert [meta.sample_ids for meta in ctrl._value.trained_metas] == [
        meta.sample_ids for meta in metas
    ] * 2
    assert ctrl._value.inference_calls == [
        ("prepare_for_inference", False),
        ("finish_inference", False),
    ] * len(metas)
    assert ctrl._dp_client.cleared_ids == [
        sample_id for meta in metas for sample_id in meta.sample_ids
    ]


@pytest.mark.parametrize("critic_epochs", [1, 2])
def test_streamed_critic_epochs_replay_the_same_step_data(
    monkeypatch: pytest.MonkeyPatch,
    critic_epochs: int,
) -> None:
    ctrl, metas, calls = _streaming_ppo_controller(
        monkeypatch, critic_epochs=critic_epochs, value_training_mode="streamed"
    )

    asyncio.run(asyncio.wait_for(ctrl._train_pump(), timeout=1.0))

    assert calls.count("critic.begin_train_step") == critic_epochs
    assert calls.count("critic.finish_train_step") == critic_epochs
    assert calls.index("critic.begin_train_step") < calls.index("refit")
    assert [meta.sample_ids for meta in ctrl._value.trained_metas] == [
        meta.sample_ids for meta in metas
    ] * critic_epochs
    assert ctrl._value.optimizer_updates == critic_epochs
    metrics = ctrl._logger.log_metrics.call_args_list[0].args[0]
    assert metrics["critic/loss"] == pytest.approx(0.25)
    assert metrics["critic/grad_norm"] == pytest.approx(1.5)
    assert not ctrl._value.step_open
    assert ctrl._dp_client.cleared_ids == [
        sample_id for meta in metas for sample_id in meta.sample_ids
    ]


def test_dedicated_second_critic_epoch_completes_while_policy_commit_waits(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ctrl, metas, calls = _streaming_ppo_controller(
        monkeypatch, critic_epochs=2, value_training_mode="streamed"
    )
    managed_span = MagicMock(wraps=single_controller.managed_span)
    umbrella_span = MagicMock(wraps=single_controller.umbrella_span)
    monkeypatch.setattr(single_controller, "managed_span", managed_span)
    monkeypatch.setattr(single_controller, "umbrella_span", umbrella_span)
    policy_commit_started = threading.Event()
    release_policy_commit = threading.Event()
    second_critic_commit = threading.Event()
    finish_policy = ctrl._trainer.finish_train_step
    finish_critic = ctrl._value.finish_train_step

    def blocked_policy_commit() -> dict:
        policy_commit_started.set()
        assert release_policy_commit.wait(timeout=3.0)
        return finish_policy()

    def record_critic_commit() -> dict:
        result = finish_critic()
        if ctrl._value.optimizer_updates == 2:
            second_critic_commit.set()
        return result

    ctrl._trainer.finish_train_step = blocked_policy_commit
    ctrl._value.finish_train_step = record_critic_commit

    async def run() -> None:
        task = asyncio.create_task(ctrl._train_pump())
        try:
            assert await asyncio.to_thread(policy_commit_started.wait, 3.0)
            assert await asyncio.to_thread(second_critic_commit.wait, 3.0)
            assert "refit" not in calls
        finally:
            release_policy_commit.set()
        await asyncio.wait_for(task, timeout=3.0)

    asyncio.run(run())

    critic_spans = {
        "rl.sc.value_inference",
        "rl.sc.value_training",
        "rl.sc.value_training_streamed",
    }
    assert critic_spans <= {call.args[1] for call in umbrella_span.call_args_list}
    assert critic_spans.isdisjoint(call.args[1] for call in managed_span.call_args_list)
    assert ctrl._value.optimizer_updates == 2
    assert [meta.sample_ids for meta in ctrl._value.trained_metas] == [
        meta.sample_ids for meta in metas
    ] * 2
    assert calls.index("critic.finish_training") < calls.index("clear_samples")


def test_streamed_critic_failure_aborts_both_open_steps(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ctrl, _, calls = _streaming_ppo_controller(
        monkeypatch, critic_epochs=2, value_training_mode="streamed"
    )
    ctrl._value.train_microbatches_from_meta = MagicMock(
        side_effect=RuntimeError("critic backward failed")
    )

    with pytest.raises(RuntimeError, match="critic backward failed"):
        asyncio.run(asyncio.wait_for(ctrl._train_pump(), timeout=1.0))

    assert "policy.finish_train_step" not in calls
    assert "critic.finish_train_step" not in calls
    assert "critic.abort_train_step" in calls
    assert "policy.abort_train_step" in calls
    assert not ctrl._value.step_open


def test_policy_backward_failure_drains_the_streamed_critic_chunk(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ctrl, _, calls = _streaming_ppo_controller(
        monkeypatch, value_training_mode="streamed"
    )
    critic_started = threading.Event()
    release_critic = threading.Event()
    policy_failed = threading.Event()
    train_critic = ctrl._value.train_microbatches_from_meta

    def blocked_critic_backward(meta: KVBatchMeta) -> None:
        critic_started.set()
        assert release_critic.wait(timeout=3.0)
        train_critic(meta)

    def fail_policy_backward(meta: KVBatchMeta, **kwargs: Any) -> None:
        assert critic_started.wait(timeout=3.0)
        policy_failed.set()
        raise RuntimeError("policy backward failed")

    ctrl._value.train_microbatches_from_meta = blocked_critic_backward
    ctrl._trainer.train_microbatches_from_meta = fail_policy_backward

    async def run() -> None:
        task = asyncio.create_task(ctrl._train_pump())
        try:
            assert await asyncio.to_thread(policy_failed.wait, 3.0)
            assert "critic.abort_train_step" not in calls
        finally:
            release_critic.set()
        with pytest.raises(RuntimeError, match="policy backward failed"):
            await asyncio.wait_for(task, timeout=3.0)

    asyncio.run(run())

    assert calls.index("critic.train_microbatches_from_meta") < calls.index(
        "critic.abort_train_step"
    )
    assert "policy.abort_train_step" in calls
    assert "critic.finish_train_step" not in calls
    assert not ctrl._value.step_open


@pytest.mark.parametrize("cancel_refit", [False, True])
def test_refit_exit_drains_streamed_critic_finalization(
    monkeypatch: pytest.MonkeyPatch, cancel_refit: bool
) -> None:
    ctrl, _, calls = _streaming_ppo_controller(
        monkeypatch, value_training_mode="streamed"
    )
    critic_commit_started = threading.Event()
    release_critic = threading.Event()
    finish_critic = ctrl._value.finish_train_step

    def blocked_critic_commit() -> dict:
        critic_commit_started.set()
        assert release_critic.wait(timeout=3.0)
        return finish_critic()

    ctrl._value.finish_train_step = blocked_critic_commit

    async def run() -> None:
        refit_waiting = asyncio.Event()
        exit_refit = asyncio.Event()
        refit_exited = asyncio.Event()

        async def sync_weights(**kwargs: Any) -> int:
            assert await asyncio.to_thread(critic_commit_started.wait, 3.0)
            refit_waiting.set()
            try:
                await exit_refit.wait()
                raise RuntimeError("refit failed")
            finally:
                refit_exited.set()

        ctrl._sync_weights = sync_weights
        task = asyncio.create_task(ctrl._train_pump())
        try:
            await asyncio.wait_for(refit_waiting.wait(), timeout=3.0)
            if cancel_refit:
                task.cancel()
            else:
                exit_refit.set()
            await asyncio.wait_for(refit_exited.wait(), timeout=3.0)
            assert not task.done()
            assert "critic.abort_train_step" not in calls
        finally:
            release_critic.set()

        if cancel_refit:
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(task, timeout=3.0)
        else:
            with pytest.raises(RuntimeError, match="refit failed"):
                await asyncio.wait_for(task, timeout=3.0)

    asyncio.run(run())

    assert ctrl._value.optimizer_updates == 2
    assert calls.count("critic.finish_train_step") == 2
    assert calls.index("critic.finish_training") < calls.index(
        "critic.abort_train_step"
    )
    assert "clear_samples" not in calls
    assert not ctrl._value.step_open


def test_streamed_critic_warmup_trains_each_chunk_without_policy_update(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ctrl, metas, calls = _streaming_ppo_controller(
        monkeypatch, warmup=True, value_training_mode="streamed"
    )
    managed_span = MagicMock(wraps=single_controller.managed_span)
    umbrella_span = MagicMock(wraps=single_controller.umbrella_span)
    monkeypatch.setattr(single_controller, "managed_span", managed_span)
    monkeypatch.setattr(single_controller, "umbrella_span", umbrella_span)

    asyncio.run(asyncio.wait_for(ctrl._train_pump(), timeout=3.0))

    chunk_spans = [
        call
        for call in managed_span.call_args_list
        if call.args[1] == "rl.sc.value_training_streamed"
    ]
    assert len(chunk_spans) == len(metas)
    assert all(
        call.args[0] == single_controller.RLSpanGroup.POLICY_UPDATE
        for call in chunk_spans
    )
    assert "rl.sc.value_training_streamed" not in {
        call.args[1] for call in umbrella_span.call_args_list
    }
    assert "policy.train_microbatches_from_meta" not in calls
    assert "policy.finish_train_step" not in calls
    assert "refit" not in calls
    assert ctrl._trainer.optimizer_gradient_sums == []
    assert ctrl._train_steps == 1
    assert [meta.sample_ids for meta in ctrl._value.trained_metas] == [
        meta.sample_ids for meta in metas
    ] * 2
    assert ctrl._value.optimizer_updates == 2
    assert ctrl._value.inference_calls == [
        ("prepare_for_inference", False),
        ("finish_inference", False),
    ] + [
        ("prepare_for_inference", True),
        ("finish_inference", True),
    ] * (len(metas) - 1)
    forwards = [
        index
        for index, name in enumerate(calls)
        if name == "critic.get_values_from_meta"
    ]
    assert (
        forwards[0] < calls.index("critic.train_microbatches_from_meta") < forwards[1]
    )


def test_streamed_critic_aborts_when_short_step_is_skipped(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ctrl, metas, calls = _streaming_ppo_controller(
        monkeypatch, valid_chunks=(True, True), value_training_mode="streamed"
    )
    sampler = _DroppingSampler(metas[0], credit_in_evict=False)
    sampler.ctrl = ctrl
    ctrl._sampler = sampler
    ctrl._rollout_runtime.steps_allowed_short.add(0)
    ctrl._async_cfg.rollout_failure.min_step_batch_fraction = 0.75
    ctrl._rollout_exhausted.clear()

    asyncio.run(asyncio.wait_for(ctrl._train_pump(), timeout=1.0))

    assert "critic.abort_train_step" in calls
    assert "critic.finish_train_step" not in calls
    assert "policy.abort_train_step" in calls
    assert not ctrl._value.step_open


def test_streamed_and_replayed_critic_cover_same_fixed_groups(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    results = []
    for mode in ("split", "streamed"):
        ctrl, metas, calls = _streaming_ppo_controller(
            monkeypatch, critic_epochs=2, value_training_mode=mode
        )
        ctrl._value_dedicated = True

        asyncio.run(asyncio.wait_for(ctrl._train_pump(), timeout=1.0))

        critic_groups = [meta.sample_ids for meta in ctrl._value.trained_metas]
        policy_groups = [meta.sample_ids for meta in ctrl._trainer.trained_metas]
        assert critic_groups == [meta.sample_ids for meta in metas] * 2
        assert policy_groups == [meta.sample_ids for meta in metas]
        assert ctrl._value.optimizer_updates == 2
        assert calls.count("critic.finish_train_step") == 2
        results.append((critic_groups, policy_groups))

    assert results[0] == results[1]


def test_dedicated_streaming_and_full_batch_cover_same_fixed_groups(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    results = []
    for streaming in (True, False):
        ctrl, metas, calls = _streaming_ppo_controller(monkeypatch, critic_epochs=2)
        ctrl._value_dedicated = True
        ctrl._algo_cfg.value_training_mode = "split"
        if not streaming:
            ctrl._streaming_ppo = False
            ctrl._async_cfg.min_groups_for_streaming_train = len(metas)
            full_meta = metas[0].concat(*metas[1:])
            ctrl._sampler.select = AsyncMock(return_value=(full_meta, len(metas)))

        asyncio.run(asyncio.wait_for(ctrl._train_pump(), timeout=1.0))

        expected_ids = [sample_id for meta in metas for sample_id in meta.sample_ids]
        policy_ids = [
            sample_id
            for meta in ctrl._trainer.trained_metas
            for sample_id in meta.sample_ids
        ]
        critic_ids = [
            sample_id
            for meta in ctrl._value.trained_metas
            for sample_id in meta.sample_ids
        ]
        assert policy_ids == expected_ids
        assert critic_ids == expected_ids * 2
        assert ctrl._dp_client.cleared_ids == expected_ids
        assert ctrl._trainer.optimizer_gradient_sums == [
            sum(meta.sequence_lengths[0] for meta in metas)
        ]
        assert calls.count("policy.finish_train_step") == 1
        assert calls.count("critic.finish_train_step") == 2
        assert calls.index("refit") < calls.index("critic.begin_train_step")
        results.append((policy_ids, critic_ids, ctrl._trainer.optimizer_gradient_sums))

    assert results[0] == results[1]


def _full_batch_ppo_controller(
    monkeypatch: pytest.MonkeyPatch, *, policy_epochs: int = 1, warmup: bool = False
) -> tuple[object, list[KVBatchMeta], list[str]]:
    ctrl, metas, calls = _streaming_ppo_controller(monkeypatch, warmup=warmup)
    ctrl._streaming_ppo = False
    ctrl._ppo_epochs = policy_epochs
    ctrl._async_cfg.min_groups_for_streaming_train = len(metas)
    full_meta = metas[0].concat(*metas[1:])
    ctrl._sampler.select = AsyncMock(return_value=(full_meta, len(metas)))
    return ctrl, metas, calls


def test_streaming_ppo_split_value_replays_each_chunk_per_epoch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    controller, metas, calls = _streaming_ppo_controller(monkeypatch, critic_epochs=2)
    controller._algo_cfg.value_training_mode = "split"

    asyncio.run(asyncio.wait_for(controller._train_pump(), timeout=1.0))

    assert calls.count("policy.train_microbatches_from_meta") == len(metas)
    assert calls.count("policy.finish_train_step") == 1
    assert calls.count("critic.begin_train_step") == 2
    assert calls.count("critic.train_microbatches_from_meta") == 2 * len(metas)
    assert calls.count("critic.finish_train_step") == 2
    assert "critic.abort_train_step" not in calls
    assert "critic.train_from_meta" not in calls
    assert calls.index("refit") < calls.index("critic.begin_train_step")
    assert controller._trainer_version == controller._train_steps == 1


def test_streaming_ppo_dedicated_value_keeps_policy_resident(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    controller, metas, calls = _streaming_ppo_controller(monkeypatch)
    controller._value_dedicated = True

    asyncio.run(asyncio.wait_for(controller._train_pump(), timeout=1.0))

    assert calls.count("critic.get_values_from_meta") == len(metas)
    assert calls.count("policy.train_microbatches_from_meta") == len(metas)
    assert "policy.pause_train_step_with_offloading" not in calls
    assert "policy.offload_to_cpu" not in calls
    assert controller._value.inference_calls == [
        ("prepare_for_inference", False),
        ("finish_inference", False),
    ] * len(metas)
    assert calls.count("critic.prepare_for_training") == 1
    assert calls.count("critic.finish_training") == 1


@pytest.mark.parametrize("warmup", [False, True])
@pytest.mark.parametrize(
    "valid_chunks",
    [(True, True, True), (False, True, True), (True, False, True), (True, True, False)],
)
def test_streaming_ppo_prepares_critic_before_waiting_for_next_chunk(
    monkeypatch: pytest.MonkeyPatch,
    warmup: bool,
    valid_chunks: tuple[bool, ...],
) -> None:
    ctrl, metas, calls = _streaming_ppo_controller(
        monkeypatch, warmup=warmup, valid_chunks=valid_chunks
    )
    ctrl._rollout_exhausted.clear()
    selections = iter([metas[0], None, None, metas[1], metas[2]])
    attempts = 0

    async def select_with_wait(**kwargs: int) -> tuple[KVBatchMeta | None, int]:
        nonlocal attempts
        del kwargs
        attempts += 1
        if attempts > 1:
            # This must already be true on entry to the sampler, including each
            # retry while it is empty. Preparing after select would fail here.
            assert ctrl._value.inference_prepared
            assert ctrl._trainer.gradients_offloaded == ctrl._trainer.step_open
            assert ctrl._train_steps == ctrl._trainer_version == 0
            assert not ctrl._rollout_snapshots._optimizer_commit_in_progress
            assert "clear_samples" not in calls
            if attempts <= 4:
                assert calls.count("critic.prepare_for_inference") == 2
        calls.append("select")
        meta = next(selections)
        return meta, int(meta is not None)

    ctrl._sampler.select = AsyncMock(side_effect=select_with_wait)

    asyncio.run(asyncio.wait_for(ctrl._train_pump(), timeout=1.0))

    assert attempts == 5
    assert calls.count("critic.prepare_for_inference") == len(metas)
    assert calls.count("critic.finish_inference") == len(metas)
    assert not ctrl._value.inference_prepared
    assert calls.count("critic.get_values_from_meta") == len(metas)
    assert calls.count("gae") == len(metas)
    if warmup:
        assert "policy.begin_train_step" not in calls
        assert "policy.train_microbatches_from_meta" not in calls
        assert "policy.finish_train_step" not in calls
        assert "policy.pause_train_step_with_offloading" not in calls
        assert ctrl._trainer.optimizer_gradient_sums == []
        ctrl._sync_weights.assert_not_awaited()
    else:
        assert calls.count("policy.begin_train_step") == 1
        assert calls.count("policy.finish_train_step") == 1
        assert [meta.sample_ids for meta in ctrl._trainer.trained_metas] == [
            meta.sample_ids for meta, valid in zip(metas, valid_chunks) if valid
        ]
        assert calls.count("policy.pause_train_step_with_offloading") == sum(
            any(valid_chunks[: index + 1]) for index in range(len(metas) - 1)
        )
        assert ctrl._trainer.optimizer_gradient_sums == [
            sum(index + 1 for index, valid in enumerate(valid_chunks) if valid)
        ]
        last_forward = max(
            index
            for index, call in enumerate(calls)
            if call == "critic.get_values_from_meta"
        )
        assert "critic.prepare_for_inference" not in calls[last_forward:]
        assert calls.index("policy.finish_train_step") < calls.index("refit")
        assert calls.index("refit") < calls.index("critic.prepare_for_training")
        ctrl._sync_weights.assert_awaited_once()
    assert calls.count("critic.train_from_meta") == 2
    assert all(meta.size == len(metas) for meta in ctrl._value.trained_metas)
    assert calls.index("critic.finish_training") < calls.index("clear_samples")
    ctrl._rollout_manager.set_weight_version.assert_called_once_with(1)
    assert ctrl._train_steps == ctrl._trainer_version == 1


@pytest.mark.parametrize("ppo", [False, True])
def test_tail_aware_argument_not_passed_to_legacy_sampler(
    monkeypatch: pytest.MonkeyPatch, ppo: bool
) -> None:
    if ppo:
        ctrl, _, _ = _full_batch_ppo_controller(monkeypatch)
    else:
        ctrl = _train_pump_controller(sampler=_EmptySampler())
    original_select = ctrl._sampler.select
    calls = []

    # Legacy samplers need not accept new optional arguments when neither
    # streaming PPO nor its tail policy is active.
    async def legacy_select(
        *, current_train_weight: int, min_prompt_groups: int, max_prompt_groups: int
    ) -> tuple[KVBatchMeta | None, int]:
        calls.append((current_train_weight, min_prompt_groups, max_prompt_groups))
        return await original_select(
            current_train_weight=current_train_weight,
            min_prompt_groups=min_prompt_groups,
            max_prompt_groups=max_prompt_groups,
        )

    ctrl._sampler.select = legacy_select
    asyncio.run(asyncio.wait_for(ctrl._train_pump(), timeout=1.0))
    assert len(calls) == 1
    assert ctrl._train_steps == int(ppo)


@pytest.mark.parametrize("minimum", [32, 33])
def test_streaming_ppo_tail_aware_wait_preserves_prep_and_full_batch_update(
    monkeypatch: pytest.MonkeyPatch, minimum: int
) -> None:
    ctrl, _, calls = _streaming_ppo_controller(monkeypatch, valid_chunks=(True, True))
    ctrl._algo_cfg.num_prompts_per_step = 128
    ctrl._async_cfg.min_groups_for_streaming_train = minimum
    ctrl._ppo_min_remaining_groups = (minimum + 1) // 2
    ctrl._rollout_exhausted.clear()
    metas = [
        KVBatchMeta(
            partition_id="rollout_data",
            task_name="train",
            sample_ids=[f"group-{index}_g0"],
            fields=["input_ids", "token_mask"],
            sequence_lengths=[index + 1],
            tags=[{"weight_version": 0, "group_id": f"group-{index}"}],
        )
        for index in range(128)
    ]

    class ClaimBuffer:
        queue_recycle_enabled = False

        def __init__(self) -> None:
            self.meta_list: list[KVBatchMeta] = []
            self.target_step_list: list[int] = []
            self.ready_list: list[bool] = []
            self.owned: set[str] = set()
            self.claim_sizes: list[int] = []

        def add(self, start: int, stop: int) -> None:
            self.meta_list.extend(metas[start:stop])
            self.target_step_list.extend([0] * (stop - start))
            self.ready_list.extend([True] * (stop - start))

        async def claim_for_training(self, indices: list[int]) -> int:
            self.claim_sizes.append(len(indices))
            for index in sorted(indices, reverse=True):
                meta = self.meta_list.pop(index)
                self.owned.add(meta.tags[0]["group_id"])
                self.target_step_list.pop(index)
                self.ready_list.pop(index)
            return len(indices)

        def training_owned_group_ids(self) -> set[str]:
            return set(self.owned)

        def release_training_claims(
            self, group_ids: list[str], *, completed_version: int
        ) -> None:
            assert set(group_ids) == self.owned
            assert "critic.finish_training" in calls
            self.owned.clear()

    buffer = ClaimBuffer()
    sampler = InOrderSampler(buffer, max_lookahead_versions=1)
    ctrl._buffer = buffer
    ctrl._sampler = sampler
    select = sampler.select
    attempts = 0

    async def arrive_then_select(**kwargs: int) -> tuple[KVBatchMeta | None, int]:
        nonlocal attempts
        attempts += 1
        assert kwargs["min_remaining_groups"] == (minimum + 1) // 2
        if attempts == 1:
            buffer.add(0, 88)
        else:
            assert ctrl._value.inference_prepared
            assert ctrl._trainer.gradients_offloaded
            assert calls.count("critic.prepare_for_inference") == 2
            assert calls.count("policy.pause_train_step_with_offloading") == 1
            assert buffer.claim_sizes == [88]
            assert len(buffer.owned) == 88
            assert ctrl._trainer_version == ctrl._train_steps == 0
            assert "clear_samples" not in calls
            if attempts == 2:
                buffer.add(88, 88 + minimum)
            elif attempts == 4:
                buffer.add(88 + minimum, 128)
        result = await select(**kwargs)
        if attempts in (2, 3):
            assert result == (None, 0)
            assert buffer.claim_sizes == [88]
            assert len(buffer.meta_list) == minimum
        return result

    sampler.select = AsyncMock(side_effect=arrive_then_select)
    asyncio.run(asyncio.wait_for(ctrl._train_pump(), timeout=2.0))

    assert attempts == 4
    assert buffer.claim_sizes == [88, 40]
    assert not buffer.owned
    assert not buffer.meta_list
    assert calls.count("critic.prepare_for_inference") == 2
    assert calls.count("policy.pause_train_step_with_offloading") == 1
    assert calls.count("policy.begin_train_step") == 1
    assert calls.count("policy.finish_train_step") == 1
    assert ctrl._trainer.optimizer_gradient_sums == [sum(range(1, 129))]
    assert [meta.size for meta in ctrl._trainer.trained_metas] == [88, 40]
    assert [meta.size for meta in ctrl._value.trained_metas] == [128, 128]
    assert calls.index("refit") < calls.index("critic.prepare_for_training")
    assert ctrl._train_steps == ctrl._trainer_version == 1
    assert ctrl._dp_client.cleared_ids == [f"group-{index}_g0" for index in range(128)]
    ctrl._sync_weights.assert_awaited_once_with(calibration_data=None)


@pytest.mark.parametrize("warmup", [False, True])
@pytest.mark.parametrize("credit_in_evict", [False, True])
def test_streaming_ppo_restores_policy_if_prepared_chunk_is_dropped(
    monkeypatch: pytest.MonkeyPatch, warmup: bool, credit_in_evict: bool
) -> None:
    ctrl, metas, calls = _streaming_ppo_controller(
        monkeypatch, warmup=warmup, valid_chunks=(True, True)
    )
    sampler = _DroppingSampler(metas[0], credit_in_evict=credit_in_evict)
    sampler.ctrl = ctrl
    ctrl._sampler = sampler
    ctrl._async_cfg.rollout_failure.min_step_batch_fraction = 0.5
    ctrl._rollout_exhausted.clear()
    original_credit = sampler._credit

    def credit_while_prepared() -> None:
        assert ctrl._value.inference_prepared
        assert ctrl._trainer.gradients_offloaded == (not warmup)
        original_credit()

    monkeypatch.setattr(sampler, "_credit", credit_while_prepared)

    asyncio.run(asyncio.wait_for(ctrl._train_pump(), timeout=1.0))

    assert calls.count("critic.prepare_for_inference") == 2
    assert calls.count("critic.get_values_from_meta") == 1
    assert calls.count("critic.finish_inference") == 2
    assert not ctrl._value.inference_prepared
    assert not ctrl._trainer.gradients_offloaded
    assert all(
        meta.sample_ids == metas[0].sample_ids for meta in ctrl._value.trained_metas
    )
    if not warmup:
        assert ctrl._trainer.optimizer_gradient_sums == [1]
        release = max(
            index
            for index, call in enumerate(calls)
            if call == "critic.finish_inference"
        )
        restore = max(
            index
            for index, call in enumerate(calls)
            if call == "policy.prepare_for_training"
        )
        assert release < restore < calls.index("policy.finish_train_step")
        assert calls.index("policy.finish_train_step") < calls.index("refit")
    else:
        assert ctrl._trainer.optimizer_gradient_sums == []
        ctrl._sync_weights.assert_not_awaited()
    assert ctrl._trainer_version == ctrl._train_steps == 1


def test_streaming_ppo_selection_failure_does_not_commit_pending_step(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ctrl, metas, calls = _streaming_ppo_controller(monkeypatch)
    attempts = 0

    async def fail_after_first_chunk(**kwargs: int) -> tuple[KVBatchMeta, int]:
        nonlocal attempts
        del kwargs
        attempts += 1
        if attempts == 1:
            return metas[0], 1
        assert ctrl._value.inference_prepared
        assert ctrl._trainer.gradients_offloaded
        raise RuntimeError("selection failed")

    ctrl._sampler.select = AsyncMock(side_effect=fail_after_first_chunk)

    with pytest.raises(RuntimeError, match="selection failed"):
        asyncio.run(asyncio.wait_for(ctrl._train_pump(), timeout=1.0))

    assert ctrl._trainer.optimizer_gradient_sums == []
    assert ctrl._trainer_version == ctrl._train_steps == 0
    assert "critic.train_from_meta" not in calls
    assert "refit" not in calls
    assert "clear_samples" not in calls
    assert not ctrl._rollout_snapshots._optimizer_commit_in_progress


@pytest.mark.parametrize("streaming", [False, True])
@pytest.mark.parametrize("warmup", [False, True])
def test_ppo_blocks_rollout_snapshots_until_full_batch_critic_finishes(
    monkeypatch: pytest.MonkeyPatch, streaming: bool, warmup: bool
) -> None:
    factory = _streaming_ppo_controller if streaming else _full_batch_ppo_controller
    ctrl, _, calls = factory(monkeypatch, warmup=warmup)
    train_epochs = ctrl._value_train_epochs

    async def check_snapshot_then_train(meta: KVBatchMeta, *, num_epochs: int) -> dict:
        assert ctrl._rollout_snapshots._optimizer_commit_in_progress
        snapshot = await ctrl._rollout_snapshots.save_snapshot(force=True)
        assert not snapshot.saved
        assert snapshot.reason == "optimizer_commit_in_progress"
        assert ctrl._trainer_version == (0 if warmup else 1)
        return await train_epochs(meta, num_epochs=num_epochs)

    ctrl._value_train_epochs = check_snapshot_then_train

    asyncio.run(asyncio.wait_for(ctrl._train_pump(), timeout=1.0))

    assert not ctrl._rollout_snapshots._optimizer_commit_in_progress
    assert ctrl._trainer_version == ctrl._train_steps == 1
    assert calls.count("refit") == (0 if warmup else 1)


def test_full_batch_ppo_keeps_shared_generation_asleep_until_critic_finishes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ctrl, _, calls = _full_batch_ppo_controller(monkeypatch)
    ctrl._gen.blocks_training = lambda: True
    ctrl._gen.finish_generation = lambda: calls.append("generation_sleep")
    ctrl._rollout_permitted = asyncio.Event()
    ctrl._rollout_permitted.set()

    async def wake_generation(*, calibration_data, reopen_rollouts) -> int:
        assert calibration_data is None
        assert "critic.finish_training" in calls
        calls.append("generation_wake")
        return 0

    ctrl._sync_weights = AsyncMock(side_effect=wake_generation)

    asyncio.run(asyncio.wait_for(ctrl._train_pump(), timeout=1.0))

    assert calls[0] == "generation_sleep"
    assert calls[-1] == "generation_wake"
    # Colocated generation can retain policy parameters after offload_to_cpu.
    # Release them before both critic residencies while generation is asleep.
    assert calls.count("policy.finish_inference") == 2
    assert calls.count("policy.sync_params_before_refit") == 1
    gather_index = calls.index("policy.sync_params_before_refit")
    assert calls.index("policy.finish_train_step") < gather_index
    assert calls[gather_index : gather_index + 4] == [
        "policy.sync_params_before_refit",
        "policy.offload_to_cpu",
        "policy.finish_inference",
        "critic.prepare_for_training",
    ]
    for prepare in ("critic.prepare_for_inference", "critic.prepare_for_training"):
        index = calls.index(prepare)
        assert calls[index - 2 : index] == [
            "policy.offload_to_cpu",
            "policy.finish_inference",
        ]
    ctrl._sync_weights.assert_awaited_once()


@pytest.mark.parametrize("streaming", [False, True])
def test_ppo_checkpoint_saves_both_updates_without_repeating_early_refit(
    monkeypatch: pytest.MonkeyPatch, streaming: bool
) -> None:
    if streaming:
        ctrl, metas, calls = _streaming_ppo_controller(monkeypatch)
    else:
        ctrl, metas, calls = _full_batch_ppo_controller(monkeypatch, policy_epochs=3)
    ctrl._master_config.checkpointing.enabled = True

    async def save_checkpoint(metrics: dict, **kwargs: bool) -> None:
        assert kwargs == {
            "is_policy_training_step": True,
            "is_final_checkpoint": True,
            "publish_now": False,
            "val_metrics": None,
        }
        assert "critic.finish_training" in calls
        assert len(ctrl._dp_client.cleared_ids) == len(metas)
        assert ctrl._trainer_version == ctrl._train_steps == 1
        assert not ctrl._rollout_snapshots._optimizer_commit_in_progress
        assert "critic/loss" in metrics
        calls.append("checkpoint")

    ctrl._save_checkpoint = AsyncMock(side_effect=save_checkpoint)

    asyncio.run(asyncio.wait_for(ctrl._train_pump(), timeout=1.0))

    assert calls.count("policy.finish_train_step") == (1 if streaming else 3)
    assert calls.count("refit") == 1
    last_policy_update = max(
        index for index, call in enumerate(calls) if call == "policy.finish_train_step"
    )
    assert last_policy_update < calls.index("refit")
    assert calls.index("refit") < calls.index("critic.prepare_for_training")
    assert calls[-1] == "checkpoint"
    ctrl._save_checkpoint.assert_awaited_once()


@pytest.mark.parametrize("critic_epochs", [1, 2])
def test_streaming_ppo_accumulates_policy_then_trains_full_batch_critic(
    monkeypatch: pytest.MonkeyPatch, critic_epochs: int
) -> None:
    ctrl, metas, calls = _streaming_ppo_controller(
        monkeypatch, critic_epochs=critic_epochs
    )

    asyncio.run(asyncio.wait_for(ctrl._train_pump(), timeout=1.0))

    chunk_phases = {
        "critic.get_values_from_meta",
        "policy.get_logprobs_from_meta",
        "gae",
        "policy.train_microbatches_from_meta",
    }
    assert [call for call in calls if call in chunk_phases] == [
        "critic.get_values_from_meta",
        "policy.get_logprobs_from_meta",
        "gae",
        "policy.train_microbatches_from_meta",
    ] * len(metas)
    assert calls.count("policy.begin_train_step") == 1
    assert calls.count("policy.finish_train_step") == 1
    # Every handoff to another critic forward must save the partial policy step.
    assert calls.count("policy.pause_train_step_with_offloading") == len(metas) - 1
    assert calls.index("policy.finish_train_step") < calls.index("refit")
    assert calls.index("refit") < calls.index("critic.prepare_for_training")
    assert calls.count("critic.prepare_for_training") == 1
    assert calls.count("critic.train_from_meta") == critic_epochs
    assert calls.count("critic.finish_training") == 1
    # Neither canonical rows nor their retained GAE results may disappear early.
    assert calls.index("critic.finish_training") < calls.index("clear_samples")
    all_ids = [sample_id for meta in metas for sample_id in meta.sample_ids]
    for critic_meta in ctrl._value.trained_metas:
        assert critic_meta.sample_ids == all_ids
        assert critic_meta.sequence_lengths == [1, 2, 3]
        assert {"values", "advantages", "returns"} <= set(critic_meta.fields)
    assert ctrl._dp_client.cleared_ids == all_ids
    assert [meta.sample_ids for meta in ctrl._trainer.trained_metas] == [
        meta.sample_ids for meta in metas
    ]
    ctrl._sync_weights.assert_awaited_once_with(calibration_data=None)
    ctrl._rollout_manager.set_weight_version.assert_called_once_with(1)
    assert ctrl._train_steps == ctrl._trainer_version == 1
    assert not ctrl._rollout_snapshots._optimizer_commit_in_progress


@pytest.mark.parametrize(
    (
        "policy_dp",
        "value_dp",
        "generations",
        "policy_batching",
        "value_batching",
        "value_inference_mbs",
        "expected_multiple",
    ),
    [
        (8, 4, 1, "dynamic_batching", "dynamic_batching", None, 8),
        (8, 4, 2, "dynamic_batching", "dynamic_batching", None, 4),
        (8, 4, 3, "dynamic_batching", "dynamic_batching", None, 8),
        (6, 4, 8, "dynamic_batching", "dynamic_batching", None, 3),
        (8, 4, 2, "sequence_packing", "sequence_packing", None, 4),
        # Static policy microbatches require 4*2 and 4*3 samples; value
        # inference falls back to its 2*5 train microbatch size: LCM=120.
        (4, 2, 1, "static", "static", None, 120),
        (4, 2, 5, "static", "static", None, 24),
        # Value training mbs=5 still requires complete critic microbatches.
        (4, 2, 1, "static", "static", 2, 120),
        # Packing only one model leaves the other model's static constraint.
        (4, 2, 1, "dynamic_batching", "static", None, 20),
        (4, 2, 1, "static", "sequence_packing", None, 24),
    ],
)
def test_streaming_ppo_aligns_complete_groups_to_both_model_dp_sizes(
    monkeypatch: pytest.MonkeyPatch,
    policy_dp: int,
    value_dp: int,
    generations: int,
    policy_batching: str,
    value_batching: str,
    value_inference_mbs: int | None,
    expected_multiple: int,
) -> None:
    ctrl, _, _ = _streaming_ppo_controller(monkeypatch, valid_chunks=(True, True))
    ctrl._trainer.sharding_annotations.get_axis_size = MagicMock(return_value=policy_dp)
    ctrl._value.sharding_annotations.get_axis_size = MagicMock(return_value=value_dp)
    ctrl._algo_cfg.num_generations_per_prompt = generations
    ctrl._algo_cfg.num_prompts_per_step = 2 * expected_multiple
    ctrl._master_config.policy = {
        "train_micro_batch_size": 2,
        "logprob_batch_size": 3,
        "dynamic_batching": {"enabled": policy_batching == "dynamic_batching"},
        "sequence_packing": {"enabled": policy_batching == "sequence_packing"},
    }
    ctrl._master_config.value = {
        "train_micro_batch_size": 5,
        "dynamic_batching": {"enabled": value_batching == "dynamic_batching"},
        "sequence_packing": {"enabled": value_batching == "sequence_packing"},
    }
    if value_inference_mbs is not None:
        ctrl._master_config.value["logprob_batch_size"] = value_inference_mbs
    ctrl._async_cfg.min_groups_for_streaming_train = expected_multiple
    ctrl._ppo_group_multiple, ctrl._ppo_min_remaining_groups = (
        resolve_ppo_chunk_alignment(
            SimpleNamespace(
                ppo=ctrl._algo_cfg,
                policy=ctrl._master_config.policy,
                value=ctrl._master_config.value,
                async_rl=ctrl._async_cfg,
                token_capture=SimpleNamespace(forest=SimpleNamespace(enabled=False)),
            ),
            policy_dp,
            value_dp,
        )
    )
    sample_count = expected_multiple * generations
    metas = [
        KVBatchMeta(
            partition_id="rollout_data",
            task_name="train",
            sample_ids=[
                f"chunk-{chunk}-group-{group}_g{generation}"
                for group in range(expected_multiple)
                for generation in range(generations)
            ],
            fields=["input_ids", "token_mask"],
            sequence_lengths=[2] * sample_count,
            tags=[
                {"weight_version": 0, GROUP_ID_TAG: f"chunk-{chunk}-group-{group}"}
                for group in range(expected_multiple)
                for _ in range(generations)
            ],
        )
        for chunk in range(2)
    ]
    ctrl._sampler.select = AsyncMock(
        side_effect=[(meta, expected_multiple) for meta in metas]
    )

    asyncio.run(asyncio.wait_for(ctrl._train_pump(), timeout=1.0))

    assert ctrl._sampler.select.await_count == 2
    for selection in ctrl._sampler.select.await_args_list:
        assert selection.kwargs["group_multiple"] == expected_multiple
    for meta in ctrl._trainer.trained_metas:
        assert meta.size % policy_dp == meta.size % value_dp == 0
    assert all(meta.size == 2 * sample_count for meta in ctrl._value.trained_metas)


def test_streaming_ppo_rejects_unshardable_full_batch_during_setup(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ctrl, _, calls = _streaming_ppo_controller(monkeypatch)
    ctrl._trainer.sharding_annotations.get_axis_size = MagicMock(return_value=8)
    ctrl._value.sharding_annotations.get_axis_size = MagicMock(return_value=4)
    ctrl._algo_cfg.num_generations_per_prompt = 1
    ctrl._algo_cfg.num_prompts_per_step = 10
    with pytest.raises(ValueError, match="multiple"):
        resolve_ppo_chunk_alignment(
            SimpleNamespace(
                ppo=ctrl._algo_cfg,
                policy=ctrl._master_config.policy,
                value=ctrl._master_config.value,
                async_rl=ctrl._async_cfg,
                token_capture=SimpleNamespace(forest=SimpleNamespace(enabled=False)),
            ),
            8,
            4,
        )

    assert calls == []


@pytest.mark.parametrize("streaming", [False, True])
def test_ppo_waits_for_inflight_snapshot_before_optimizer_and_early_refit(
    monkeypatch: pytest.MonkeyPatch,
    streaming: bool,
) -> None:
    factory = _streaming_ppo_controller if streaming else _full_batch_ppo_controller
    ctrl, metas, calls = factory(monkeypatch)

    async def run_with_inflight_snapshot() -> None:
        waiting_for_snapshot = asyncio.Event()
        acquire = ctrl._rollout_snapshots._save_lock.acquire

        async def observe_acquire() -> bool:
            waiting_for_snapshot.set()
            return await acquire()

        # A snapshot has captured the old train step and is still writing it.
        # Signal the exact lock acquisition instead of relying on a timed sleep.
        async with ctrl._rollout_snapshots._save_lock:
            monkeypatch.setattr(
                ctrl._rollout_snapshots._save_lock,
                "acquire",
                observe_acquire,
            )
            pump = asyncio.create_task(ctrl._train_pump())
            await asyncio.wait_for(waiting_for_snapshot.wait(), timeout=1.0)
            assert len(ctrl._trainer.trained_metas) == (len(metas) if streaming else 1)
            assert "policy.finish_train_step" not in calls
            assert "critic.train_from_meta" not in calls
            assert "refit" not in calls
            assert ctrl._train_steps == ctrl._trainer_version == 0
            assert not ctrl._rollout_snapshots._optimizer_commit_in_progress

        await asyncio.wait_for(pump, timeout=1.0)

    asyncio.run(run_with_inflight_snapshot())

    assert calls.count("policy.finish_train_step") == 1
    assert calls.index("policy.finish_train_step") < calls.index("refit")
    assert calls.index("refit") < calls.index("critic.prepare_for_training")
    ctrl._sync_weights.assert_awaited_once_with(calibration_data=None)
    ctrl._rollout_manager.set_weight_version.assert_called_once_with(1)
    assert ctrl._train_steps == ctrl._trainer_version == 1
    assert not ctrl._rollout_snapshots._optimizer_commit_in_progress


@pytest.mark.parametrize("warmup", [False, True])
def test_streaming_ppo_all_invalid_batch_fails_before_either_optimizer(
    monkeypatch: pytest.MonkeyPatch, warmup: bool
) -> None:
    ctrl, metas, calls = _streaming_ppo_controller(
        monkeypatch, valid_chunks=(False, False, False), warmup=warmup
    )

    with pytest.raises(RuntimeError, match="no valid response tokens after filtering"):
        asyncio.run(asyncio.wait_for(ctrl._train_pump(), timeout=1.0))

    assert calls.count("gae") == len(metas)
    assert "policy.begin_train_step" not in calls
    assert "policy.finish_train_step" not in calls
    assert "critic.train_from_meta" not in calls
    assert "clear_samples" not in calls
    ctrl._sync_weights.assert_not_awaited()
    assert ctrl._train_steps == ctrl._trainer_version == 0


@pytest.mark.parametrize("normalize_advantages", [True, False])
def test_streaming_ppo_advantage_stage_normalizes_each_chunk_independently(
    normalize_advantages: bool,
) -> None:
    ctrl, _ = _ppo_train_pump_controller(sampler=_EmptySampler())
    ctrl._streaming_ppo = True
    ctrl._advantage_estimator = GeneralizedAdvantageEstimator(
        GAEConfig(
            gae_lambda=1.0,
            gae_gamma=1.0,
            normalize_advantages=normalize_advantages,
        ),
        ClippedPGLossConfig(reference_policy_kl_penalty=0.0),
    )
    chunk_advantages: list[torch.Tensor] = []
    for chunk, rewards in enumerate(
        (torch.tensor([1.0, 3.0]), torch.tensor([101.0, 107.0]))
    ):
        data = TensorDict(
            {
                "prompt_ids_for_adv": torch.zeros(2, 2, dtype=torch.long),
                "total_reward": rewards,
                "token_mask": torch.tensor([[0.0, 1.0], [0.0, 1.0]]),
                "sample_mask": torch.ones(2),
                "values": torch.zeros(2, 2),
                "input_lengths": torch.full((2,), 2),
                "mask_sample": torch.zeros(2, dtype=torch.bool),
                "truncated": torch.zeros(2, dtype=torch.bool),
            },
            batch_size=[2],
        )
        data_plane = _AdvantageDataPlane(data)
        ctrl._dp_client = data_plane
        _stamp_advantage_stage_config(ctrl, shardable=False)
        meta = KVBatchMeta(
            partition_id="rollout_data",
            task_name="train",
            sample_ids=[f"chunk-{chunk}_g{sample}" for sample in range(2)],
            fields=list(data.keys()),
            tags=_one_group_tags(2),
        )

        _, has_valid_tokens = asyncio.run(ctrl._advantage_stage(meta))

        assert has_valid_tokens
        written = data_plane.written_fields
        assert written is not None
        advantages = written["advantages"]
        torch.testing.assert_close(advantages[:, 0], torch.zeros(2))
        expected = (
            torch.tensor([-1.0, 1.0]) / math.sqrt(2)
            if normalize_advantages
            else rewards
        )
        torch.testing.assert_close(advantages[:, 1], expected)
        # With zero values and one response token, the critic target is the
        # terminal reward regardless of whether policy advantages are whitened.
        torch.testing.assert_close(written["returns"], rewards[:, None].expand(2, 2))
        chunk_advantages.append(advantages[:, 1])

    if normalize_advantages:
        full_rewards = torch.tensor([1.0, 3.0, 101.0, 107.0])
        batch_normalized = (full_rewards - full_rewards.mean()) / full_rewards.std()
        assert not torch.allclose(torch.cat(chunk_advantages), batch_normalized)


def test_streaming_ppo_filtered_single_token_has_finite_loss_and_gradients() -> None:
    ctrl, _ = _ppo_train_pump_controller(sampler=_EmptySampler())
    ctrl._streaming_ppo = True
    loss_config = ClippedPGLossConfig(reference_policy_kl_penalty=0.0)
    ctrl._advantage_estimator = GeneralizedAdvantageEstimator(
        GAEConfig(normalize_advantages=True), loss_config
    )
    data = TensorDict(
        {
            "total_reward": torch.tensor([2.0, 7.0]),
            "token_mask": torch.tensor([[0.0, 1.0, 0.0, 0.0], [0.0, 1.0, 1.0, 1.0]]),
            "input_lengths": torch.tensor([2, 4]),
            "sample_mask": torch.ones(2),
            "values": torch.zeros(2, 4),
            "mask_sample": torch.tensor([False, True]),
            "truncated": torch.zeros(2, dtype=torch.bool),
            "prev_logprobs": torch.full((2, 4), -math.log(4)),
            "generation_logprobs": torch.full((2, 4), -math.log(4)),
        },
        batch_size=[2],
    )
    data_plane = _AdvantageDataPlane(data)
    ctrl._dp_client = data_plane
    _stamp_advantage_stage_config(ctrl, shardable=False)
    meta = KVBatchMeta(
        partition_id="rollout_data",
        task_name="train",
        sample_ids=["chunk_g0", "chunk_g1"],
        fields=list(data.keys()),
        tags=_one_group_tags(2),
    )

    _, has_valid_tokens = asyncio.run(ctrl._advantage_stage(meta))

    assert has_valid_tokens
    written = data_plane.written_fields
    assert written is not None
    # Filtering removes the multi-token response, leaving one trainable token.
    token_mask = data["token_mask"][:, 1:] * written["sample_mask"].unsqueeze(-1)
    assert token_mask.sum() == 1
    policy_logits = torch.zeros(2, 3, 4, requires_grad=True)
    loss, _ = ClippedPGLossFn(loss_config)(
        next_token_logprobs=policy_logits.log_softmax(dim=-1)[:, :, 0],
        data=BatchedDataDict({**dict(data.items()), **dict(written.items())}),
        global_valid_seqs=written["sample_mask"].sum(),
        global_valid_toks=token_mask.sum(),
    )

    assert torch.isfinite(loss)
    loss.backward()
    assert policy_logits.grad is not None
    assert torch.isfinite(policy_logits.grad).all()
    torch.testing.assert_close(written["advantages"], torch.zeros(2, 4))
    assert written["returns"][0, 1] == 2.0


def test_advantage_stage_writes_gae_returns_alongside_advantages() -> None:
    """The critic's regression target has to reach TQ, or the value train step
    fetches a column nobody wrote."""
    batch_size, sequence_length = 2, 4
    data = TensorDict(
        {
            "prompt_ids_for_adv": torch.zeros(
                batch_size, sequence_length, dtype=torch.long
            ),
            "total_reward": torch.tensor([1.0, 0.0]),
            "token_mask": torch.ones(batch_size, sequence_length),
            "sample_mask": torch.ones(batch_size),
            "values": torch.zeros(batch_size, sequence_length),
            "mask_sample": torch.zeros(batch_size, dtype=torch.bool),
            "truncated": torch.zeros(batch_size, dtype=torch.bool),
            "input_lengths": torch.ones(batch_size, dtype=torch.long),
        },
        batch_size=[batch_size],
    )
    data_plane = _AdvantageDataPlane(data)

    class _GaeLikeEstimator:
        def __init__(self) -> None:
            self.kwargs: dict | None = None

        def compute_advantage(self, *, rewards, mask, **kwargs):
            self.kwargs = kwargs
            adv = rewards.unsqueeze(-1).expand_as(mask).clone()
            return adv, adv + 1.0

    estimator = _GaeLikeEstimator()
    controller_cls = SingleControllerActor.__ray_metadata__.modified_class
    ctrl = object.__new__(controller_cls)
    ctrl._dp_client = data_plane
    ctrl._advantage_cfg = AdvantageConfig()
    ctrl._advantage_estimator = estimator
    ctrl._data_plane_checkpoint_barrier = DataPlaneCheckpointBarrier()
    ctrl._policy_logprobs_required = False
    ctrl._reference_logprobs_required = False
    ctrl._teacher_logprobs_required = False
    ctrl._train_data_dump = None
    ctrl._is_ppo = True
    # Populate stage-read defaults without validating this partial PPO stub.
    ctrl._master_config = SimpleNamespace(ppo=PPOConfig.model_construct())
    ctrl._algo_cfg = ctrl._master_config.ppo
    ctrl._message_level_advantage_penalties_enabled = False
    # gae normalizes over the whole batch, so it is not shard-invariant.
    _stamp_advantage_stage_config(ctrl, shardable=False)
    ctrl._step_log_dict = {
        "reward_partials": [],
        "advantage_partials": [],
        "sequence_lengths": [],
        "num_mask_sample_filtered": [],
        "seq_logprob_error_metrics": [],
    }
    meta = KVBatchMeta(
        partition_id="rollout_data",
        task_name="train",
        sample_ids=[f"sample-{i}" for i in range(batch_size)],
        fields=list(data.keys()),
        tags=_one_group_tags(batch_size),
    )

    result_meta, has_valid_training_tokens = asyncio.run(ctrl._advantage_stage(meta))

    assert has_valid_training_tokens
    assert "values" in (data_plane.selected_fields or [])
    assert estimator.kwargs is not None
    assert torch.equal(estimator.kwargs["values"], torch.zeros(2, 4))
    assert data_plane.written_fields is not None
    assert torch.equal(
        data_plane.written_fields["returns"],
        torch.tensor([[2.0] * 4, [1.0] * 4]),
    )
    assert "returns" in (result_meta.fields or [])
    assert "advantages" in (result_meta.fields or [])


def test_advantage_stage_scales_rewards_off_the_ppo_block_before_gae() -> None:
    """Scaled PPO rewards must reach the real GAE critic targets."""
    batch_size, sequence_length = 2, 4
    data = TensorDict(
        {
            "prompt_ids_for_adv": torch.zeros(
                batch_size, sequence_length, dtype=torch.long
            ),
            "total_reward": torch.tensor([1.0, 0.0]),
            "token_mask": torch.ones(batch_size, sequence_length),
            "sample_mask": torch.ones(batch_size),
            "values": torch.zeros(batch_size, sequence_length),
            "mask_sample": torch.zeros(batch_size, dtype=torch.bool),
            "truncated": torch.zeros(batch_size, dtype=torch.bool),
        },
        batch_size=[batch_size],
    )
    data_plane = _AdvantageDataPlane(data)
    ppo = PPOConfig.model_construct(
        reward_scaling=RewardScalingConfig(
            enabled=True,
            source_min=0.0,
            source_max=1.0,
            target_min=-1.0,
            target_max=1.0,
        ),
        adv_estimator=GAEConfig(normalize_advantages=False, gae_gamma=1.0),
    )
    controller_cls = SingleControllerActor.__ray_metadata__.modified_class
    ctrl = object.__new__(controller_cls)
    ctrl._dp_client = data_plane
    ctrl._advantage_cfg = AdvantageConfig()
    ctrl._advantage_estimator = GeneralizedAdvantageEstimator(
        ppo.adv_estimator, ClippedPGLossConfig()
    )
    ctrl._data_plane_checkpoint_barrier = DataPlaneCheckpointBarrier()
    ctrl._policy_logprobs_required = False
    ctrl._reference_logprobs_required = False
    ctrl._teacher_logprobs_required = False
    ctrl._train_data_dump = None
    ctrl._is_ppo = True
    ctrl._master_config = SimpleNamespace(ppo=ppo)
    ctrl._algo_cfg = ppo
    ctrl._message_level_advantage_penalties_enabled = False
    _stamp_advantage_stage_config(ctrl, shardable=False)
    ctrl._step_log_dict = {
        "reward_partials": [],
        "advantage_partials": [],
        "sequence_lengths": [],
        "num_mask_sample_filtered": [],
        "seq_logprob_error_metrics": [],
    }
    meta = KVBatchMeta(
        partition_id="rollout_data",
        task_name="train",
        sample_ids=[f"sample-{i}" for i in range(batch_size)],
        fields=list(data.keys()),
        tags=_one_group_tags(batch_size),
    )

    asyncio.run(ctrl._advantage_stage(meta))

    returns = data_plane.written_fields["returns"]
    torch.testing.assert_close(returns[:, -1], torch.tensor([1.0, -1.0]))
    partial = ctrl._step_log_dict["reward_partials"][0]
    assert partial.weighted_total / partial.weight == pytest.approx(0.0)
    torch.testing.assert_close(data["total_reward"], torch.tensor([1.0, 0.0]))


@pytest.mark.parametrize("dump_enabled", [False, True])
def test_train_pump_logs_dump_timing_after_optimizer_step(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, dump_enabled: bool
) -> None:
    meta = KVBatchMeta(
        partition_id="rollout_data",
        task_name="train",
        sample_ids=["sample-0", "sample-1"],
        fields=[],
        sequence_lengths=[1, 1],
        # The advantage stage reads the prompt-group key off every row and
        # raises when it is absent, so the pump cannot run without it.
        tags=_one_group_tags(2),
    )
    ctrl = _train_pump_controller(sampler=_FullStepSampler(meta))
    ctrl._logger = MagicMock()
    ctrl._sync_weights = AsyncMock(return_value=1)
    monkeypatch.setattr(single_controller.ray, "cluster_resources", lambda: {})
    final = tmp_path / "train_data_step1.jsonl"
    if dump_enabled:
        ctrl._loss_fn = SimpleNamespace(row_output_kinds={})
        ctrl._train_data_dump = JsonDebugWriter(str(tmp_path))
        receipt = ctrl._train_data_dump.add_chunk(
            TrainChunk(
                step=0,
                sample_ids=meta.sample_ids,
                tags=meta.tags,
                input_lengths=torch.tensor([1, 1]),
                sequences={"token_ids": torch.tensor([[10], [20]])},
                scalars={},
            )
        )
        # Seed chunk-write time to verify publication adds to the per-step sum.
        ctrl._timer.record("train_data_dump", 2.0)
        # The chunk above stands in for the stage's write, so stand in for the
        # receipt it would have reported alongside it too.
        ctrl._train_data_dump_receipts = [receipt]
        # ...and for the in-process stage the commit flushes before merging.
        ctrl._advantage_actors = []
        ctrl._advantage_computer = SimpleNamespace(flush_train_data_dump=lambda: None)

    def finish_training() -> dict:
        assert not final.exists()
        return {}

    ctrl._trainer.finish_train_step = MagicMock(side_effect=finish_training)
    asyncio.run(asyncio.wait_for(ctrl._train_pump(), timeout=5.0))
    ctrl._trainer.finish_train_step.assert_called_once()
    logged_timings = [
        call.args[0]
        for call in ctrl._logger.log_metrics.call_args_list
        if call.kwargs.get("prefix") == "timing/train"
    ]
    assert len(logged_timings) == 1
    assert ("train_data_dump" in logged_timings[0]) is dump_enabled
    assert final.exists() is dump_enabled
    if dump_enabled:
        assert math.isfinite(logged_timings[0]["train_data_dump"])
        assert logged_timings[0]["train_data_dump"] > 2.0
        assert not final.with_suffix(".jsonl.partial").exists()
    assert "train_data_dump" not in ctrl._timer.get_timing_metrics()


@pytest.mark.parametrize("pooled", [False, True])
@pytest.mark.parametrize("flush_fails", [False, True])
def test_train_pump_flushes_every_writer_before_publishing(
    monkeypatch: pytest.MonkeyPatch, pooled: bool, flush_fails: bool
) -> None:
    meta = KVBatchMeta(
        partition_id="rollout_data",
        task_name="train",
        sample_ids=["sample-0", "sample-1"],
        fields=[],
        sequence_lengths=[1, 1],
        tags=_one_group_tags(2),
    )
    ctrl = _train_pump_controller(sampler=_FullStepSampler(meta))
    ctrl._logger = MagicMock()
    ctrl._sync_weights = AsyncMock(return_value=1)
    monkeypatch.setattr(single_controller.ray, "cluster_resources", lambda: {})
    events: list[str] = []

    async def flush(name: str) -> None:
        # Yield first, so a publish that did not wait would run before this ends.
        await asyncio.sleep(0.01)
        if flush_fails and name == "flush-last":
            raise RuntimeError("flush failed")
        events.append(name)

    ctrl._loss_fn = SimpleNamespace(row_output_kinds={})
    ctrl._train_data_dump = MagicMock()
    ctrl._train_data_dump_receipts = []
    ctrl._train_data_dump.finish_step.side_effect = lambda *_: events.append("publish")
    if pooled:
        ctrl._advantage_actors = [
            SimpleNamespace(
                flush_train_data_dump=SimpleNamespace(
                    remote=lambda name=name: flush(name)
                )
            )
            for name in ("flush-first", "flush-last")
        ]
    else:

        def flush_inline() -> None:
            if flush_fails:
                raise RuntimeError("flush failed")
            events.append("flush-last")

        ctrl._advantage_actors = []
        ctrl._advantage_computer = SimpleNamespace(flush_train_data_dump=flush_inline)
    ctrl._trainer.finish_train_step = MagicMock(return_value={})

    if flush_fails:
        with pytest.raises(RuntimeError, match="flush failed"):
            asyncio.run(asyncio.wait_for(ctrl._train_pump(), timeout=5.0))
        ctrl._train_data_dump.finish_step.assert_not_called()
        assert "publish" not in events
    else:
        asyncio.run(asyncio.wait_for(ctrl._train_pump(), timeout=5.0))
        assert events[-1] == "publish"
        assert events.count("publish") == 1
        assert {"flush-last"} <= set(events)
        if pooled:
            assert {"flush-first", "flush-last"} <= set(events[:-1])


@pytest.mark.parametrize("pooled", [False, True])
def test_train_pump_adds_curr_logprobs_before_clearing_the_trained_rows(
    monkeypatch: pytest.MonkeyPatch, pooled: bool
) -> None:
    meta = KVBatchMeta(
        partition_id="rollout_data",
        task_name="train",
        sample_ids=["sample-0", "sample-1"],
        fields=[],
        sequence_lengths=[1, 1],
        tags=_one_group_tags(2),
    )
    ctrl = _train_pump_controller(sampler=_FullStepSampler(meta))
    ctrl._logger = MagicMock()
    ctrl._sync_weights = AsyncMock(return_value=1)
    monkeypatch.setattr(single_controller.ray, "cluster_resources", lambda: {})
    events: list[str] = []
    late = [ChunkReceipt(shard_id="0", rows=2, ref="late-0")]

    async def dump_row_outputs(
        step: int, kinds: dict[str, str], untrained_sample_ids: set[str]
    ) -> list[ChunkReceipt]:
        assert step == 0 and untrained_sample_ids == set()
        assert kinds == {"curr_logprobs": "token"}
        events.append("curr_logprobs")
        return late

    cleanup = ctrl._cleanup_consumed_metas_unlocked

    async def record_cleanup(*args, **kwargs):
        events.append("cleanup")
        return await cleanup(*args, **kwargs)

    ctrl._cleanup_consumed_metas_unlocked = record_cleanup
    ctrl._loss_fn = SimpleNamespace(row_output_kinds={"curr_logprobs": "token"})
    ctrl._train_data_dump = MagicMock()
    ctrl._train_data_dump_receipts = []
    if pooled:
        ctrl._advantage_actors = [
            SimpleNamespace(
                flush_train_data_dump=SimpleNamespace(remote=AsyncMock()),
                dump_row_outputs=SimpleNamespace(remote=dump_row_outputs),
            )
        ]
    else:
        ctrl._advantage_actors = []
        ctrl._advantage_computer = SimpleNamespace(
            flush_train_data_dump=lambda: None,
            dump_row_outputs=dump_row_outputs,
        )
    ctrl._trainer.finish_train_step = MagicMock(return_value={})

    asyncio.run(asyncio.wait_for(ctrl._train_pump(), timeout=5.0))
    assert events[:2] == ["curr_logprobs", "cleanup"]
    ctrl._train_data_dump.finish_step.assert_called_once_with(0, [], late)
    assert ctrl._train_data_dump_late_receipts == []


@pytest.mark.parametrize("log_full_result_tables", [False, True])
def test_train_pump_consumes_recovered_penalty_and_effort_statistics_once(
    monkeypatch, log_full_result_tables
):
    from nemo_rl.experience.reward_penalties import FinalizedReward, RewardLogContext
    from nemo_rl.experience.rollout_recovery import (
        RolloutRecoveryLedger,
        build_rollout_recovery_state,
        parse_rollout_recovery_state,
    )

    metas = [
        KVBatchMeta(
            partition_id="rollout_data",
            task_name="train",
            sample_ids=[f"group-{i}_g0"],
            fields=[],
            sequence_lengths=[1],
            tags=[{"weight_version": 0, GROUP_ID_TAG: f"group-{i}"}],
        )
        for i in range(2)
    ]
    ctrl = _train_pump_controller(sampler=_SequenceSampler(metas))
    ctrl._log_full_result_tables = log_full_result_tables
    ctrl._sync_weights = AsyncMock(return_value=0)
    ctrl._logger = MagicMock()
    monkeypatch.setattr(single_controller.ray, "cluster_resources", lambda: {})
    pending = {
        "group-0": {
            "finalize/penalty_count/empty_final_answer": 1.0,
            "finalize/truncated_count": 1.0,
            "finalize/truncated_count/agent": 1.0,
            "finalize/effort/low/100": 1.0,
            "finalize/effort/length_reward_sum": 0.9,
            "finalize/effort/reward_sum": 1.9,
        },
        "group-1": {
            "finalize/penalty_count/empty_final_answer": 0.0,
            "finalize/truncated_count": 0.0,
            "finalize/truncated_count/agent": 0.0,
            "finalize/effort/low/900": 1.0,
            "finalize/effort/low/1000": 1.0,
            "finalize/effort/low/1200": 1.0,
            "finalize/effort/length_reward_sum": -0.1,
            "finalize/effort/reward_sum": 2.9,
        },
    }
    state = build_rollout_recovery_state(
        RolloutRecoveryLedger(),
        batch_shortfall={},
        steps_allowed_short=set(),
        sampler_stamps_target_steps=True,
        finalizer_metrics_by_group=pending,
        finalizer_rewards_by_group={
            "group-0": [
                FinalizedReward(
                    "group-0_g0",
                    "attempt-0",
                    0.0,
                    RewardLogContext("agent", '{"answer":"empty","reward":99}'),
                )
            ],
            "group-1": [
                FinalizedReward(
                    f"group-1_g{i}",
                    f"attempt-1-{i}",
                    2.0,
                    RewardLogContext("agent", None),
                )
                for i in range(3)
            ],
        },
    )
    ctrl._rollout_runtime.finalizer_metrics_by_group = parse_rollout_recovery_state(
        state
    ).finalizer_metrics_by_group
    ctrl._rollout_runtime.finalizer_rewards_by_group = parse_rollout_recovery_state(
        state
    ).finalizer_rewards_by_group
    asyncio.run(asyncio.wait_for(ctrl._train_pump(), timeout=1.0))
    metrics = ctrl._logger.log_metrics.call_args_list[0].args[0]
    assert metrics["empty_final_answer_rate"] == 0.25
    assert metrics["finalize/reward_count"] == 4.0
    assert metrics["finalize/penalty_count/empty_final_answer"] == 1.0
    assert metrics["total_reward/mean"] == 1.5
    assert metrics["total_reward/median"] == 2.0
    assert metrics["total_reward/histogram"] == [0.0, 2.0, 2.0, 2.0]
    assert metrics["agent/reward/histogram"] == [0.0, 2.0, 2.0, 2.0]
    # Termination rates pool truncated valid rows, not per-group rates.
    assert metrics["truncation_rate"] == 0.25
    assert metrics["natural_termination_rate"] == 0.75
    assert metrics["agent/truncation_rate"] == 0.25
    assert not any(name.startswith("finalize/truncated_count") for name in metrics)
    assert ("agent/full_result" in metrics) is log_full_result_tables
    if log_full_result_tables:
        assert '"reward":0.0' in metrics["agent/full_result"].data[0][0]
    assert metrics["mean_reward_low"] == pytest.approx(1.2)
    assert metrics["mean_length_low"] == 800
    assert metrics["median_length_low"] == 950
    assert metrics["mean_length_reward_low"] == pytest.approx(0.2)
    assert not any(name.startswith("finalize/effort/") for name in metrics)
    assert ctrl._rollout_runtime.finalizer_metrics_by_group == {}
    assert ctrl._rollout_runtime.finalizer_rewards_by_group == {}


@pytest.mark.parametrize("policy", ["exclude", "include"])
def test_advantage_stage_statistics_participation_is_binary(policy: str) -> None:
    """A fractional data-plane sample weight votes fully; a placeholder never votes."""
    batch_size, sequence_length = 3, 4
    data = TensorDict(
        {
            "prompt_ids_for_adv": torch.zeros(batch_size, 1, dtype=torch.long),
            "total_reward": torch.tensor([1.0, 0.0, 5.0]),
            "token_mask": torch.ones(batch_size, sequence_length),
            "input_lengths": torch.full((batch_size,), sequence_length),
            # Row 0 trains at half weight; row 2 is a token-capture placeholder.
            "sample_mask": torch.tensor([0.5, 1.0, 0.0]),
            "mask_sample": torch.zeros(batch_size, dtype=torch.bool),
            "truncated": torch.zeros(batch_size, dtype=torch.bool),
        },
        batch_size=[batch_size],
    )
    data_plane = _AdvantageDataPlane(data)
    estimator = _MaskRecordingAdvantageEstimator()
    ctrl = object.__new__(SingleControllerActor.__ray_metadata__.modified_class)
    ctrl._dp_client = data_plane
    ctrl._advantage_cfg = AdvantageConfig()
    ctrl._advantage_estimator = estimator
    ctrl._data_plane_checkpoint_barrier = DataPlaneCheckpointBarrier()
    ctrl._policy_logprobs_required = False
    ctrl._reference_logprobs_required = False
    ctrl._teacher_logprobs_required = False
    ctrl._train_data_dump = None
    ctrl._is_ppo = False
    ctrl._master_config = SimpleNamespace(
        grpo=GRPOConfig(seq_logprob_error_threshold=None, masked_reward_policy=policy)
    )
    ctrl._algo_cfg = ctrl._master_config.grpo
    ctrl._message_level_advantage_penalties_enabled = False
    _stamp_advantage_stage_config(ctrl)
    ctrl._step_log_dict = {
        key: []
        for key in (
            "reward_partials",
            "advantage_partials",
            "sequence_lengths",
            "num_mask_sample_filtered",
            "seq_logprob_error_metrics",
        )
    }
    meta = KVBatchMeta(
        partition_id="rollout_data",
        task_name="train",
        sample_ids=[f"sample-{i}" for i in range(batch_size)],
        fields=list(data.keys()),
        tags=_one_group_tags(batch_size),
    )

    _, has_valid_training_tokens = asyncio.run(ctrl._advantage_stage(meta))

    assert has_valid_training_tokens
    # Statistics: binary, the same under both policies for this batch.
    assert torch.equal(estimator.valid_mask, torch.tensor([1.0, 1.0, 0.0]))
    torch.testing.assert_close(
        estimator.normalization_mask,
        data["token_mask"] * torch.tensor([1.0, 1.0, 0.0]).unsqueeze(-1),
    )
    # Loss: the fractional weight is preserved (no filter changed the mask, so
    # the stage does not rewrite the sample_mask column).
    torch.testing.assert_close(
        estimator.mask, data["token_mask"] * torch.tensor([0.5, 1.0, 0.0]).unsqueeze(-1)
    )
    assert data_plane.written_fields is not None
    assert "sample_mask" not in data_plane.written_fields.keys()


@pytest.mark.parametrize(
    "policy, expected_participation",
    [("exclude", [1.0, 0.0, 0.0, 1.0]), ("include", [1.0, 1.0, 0.0, 1.0])],
)
def test_advantage_stage_in_loss_seq_filter_keeps_legacy_participation(
    policy: str, expected_participation: list[float]
) -> None:
    """In-loss filtering adds no pre-training mask and skips the logprob columns.

    Row 1 carries mask_sample and row 2 is a token-capture placeholder; both
    trainers keep the placeholder out of the baseline under either policy.
    """
    batch_size, sequence_length = 4, 4
    data = TensorDict(
        {
            "prompt_ids_for_adv": torch.zeros(batch_size, 1, dtype=torch.long),
            "total_reward": torch.tensor([1.0, 3.0, 5.0, 0.0]),
            "token_mask": torch.ones(batch_size, sequence_length),
            "sample_mask": torch.tensor([1.0, 1.0, 0.0, 1.0]),
            "mask_sample": torch.tensor([False, True, False, False]),
            "truncated": torch.zeros(batch_size, dtype=torch.bool),
        },
        batch_size=[batch_size],
    )
    data_plane = _AdvantageDataPlane(data)
    estimator = _MaskRecordingAdvantageEstimator()
    ctrl = object.__new__(SingleControllerActor.__ray_metadata__.modified_class)
    ctrl._dp_client = data_plane
    ctrl._advantage_cfg = AdvantageConfig()
    ctrl._advantage_estimator = estimator
    ctrl._data_plane_checkpoint_barrier = DataPlaneCheckpointBarrier()
    ctrl._master_config = SimpleNamespace(
        grpo=GRPOConfig(seq_logprob_error_threshold=2.0, masked_reward_policy=policy),
        loss_fn=ClippedPGLossConfig(
            seq_logprob_error_in_loss=True,
            force_on_policy_ratio=True,
            reference_policy_kl_penalty=0,
        ),
    )
    ctrl._algo_cfg = ctrl._master_config.grpo
    ctrl._policy_logprobs_required, ctrl._reference_logprobs_required = (
        logprob_passes_required(ctrl._master_config, ctrl._algo_cfg)
    )
    ctrl._teacher_logprobs_required = False
    ctrl._train_data_dump = None
    ctrl._is_ppo = False
    ctrl._message_level_advantage_penalties_enabled = False
    _stamp_advantage_stage_config(ctrl)
    ctrl._step_log_dict = {
        key: []
        for key in (
            "reward_partials",
            "advantage_partials",
            "sequence_lengths",
            "num_mask_sample_filtered",
            "seq_logprob_error_metrics",
        )
    }
    meta = KVBatchMeta(
        partition_id="rollout_data",
        task_name="train",
        sample_ids=[f"sample-{i}" for i in range(batch_size)],
        fields=list(data.keys()),
        tags=_one_group_tags(batch_size),
    )

    _, has_valid_training_tokens = asyncio.run(ctrl._advantage_stage(meta))

    assert not ctrl._policy_logprobs_required
    assert has_valid_training_tokens
    assert torch.equal(estimator.valid_mask, torch.tensor(expected_participation))
    torch.testing.assert_close(
        estimator.mask,
        data["token_mask"] * torch.tensor([1.0, 0.0, 0.0, 1.0]).unsqueeze(-1),
    )
    # The loss reports logprob-error counts; no controller record is made.
    assert ctrl._step_log_dict["seq_logprob_error_metrics"] == []


@pytest.mark.parametrize("policy", ["exclude", "include"])
def test_advantage_stage_over_length_prompts_never_vote(policy: str) -> None:
    """The same example as ``test_grpo.test_trainers_never_let_over_length_prompts_vote``.

    An over-length prompt reaches the data plane with ``sample_mask`` 0 (the
    dataset's ``loss_multiplier``). It never votes under either policy, so
    Reinforce++ normalizes over the trainable rows only and gives them
    ``[1, -1]``, as the legacy trainers do.
    """
    cfg = GRPOConfig(
        masked_reward_policy=policy,
        seq_logprob_error_threshold=None,
        adv_estimator=AdvEstimatorConfig(
            name="reinforce_plus_plus", minus_baseline=True
        ),
    )
    master = SimpleNamespace(
        grpo=cfg, loss_fn=ClippedPGLossConfig(use_kl_in_reward=False)
    )
    # One prompt token; rows 0-1 answer in two tokens, rows 2-3 in eight.
    token_mask = torch.zeros(4, 9)
    token_mask[:2, 1:3] = 1.0
    token_mask[2:, 1:] = 1.0
    data = TensorDict(
        {
            "prompt_ids_for_adv": torch.tensor([[0], [0], [1], [1]]),
            "total_reward": torch.tensor([1.0, 0.0, 0.0, 0.0]),
            "token_mask": token_mask,
            "input_lengths": torch.full((4,), token_mask.shape[1]),
            "sample_mask": torch.tensor([1.0, 1.0, 0.0, 0.0]),
            "mask_sample": torch.zeros(4, dtype=torch.bool),
            "truncated": torch.zeros(4, dtype=torch.bool),
        },
        batch_size=[4],
    )

    class _Recording:
        def __init__(self, inner) -> None:
            self.inner = inner
            self.kwargs: dict[str, Any] | None = None

        def compute_advantage(self, **kwargs):
            self.kwargs = kwargs
            return self.inner.compute_advantage(**kwargs)

    plane = _AdvantageDataPlane(data)
    estimator = _Recording(_create_advantage_estimator(master))
    ctrl = object.__new__(SingleControllerActor.__ray_metadata__.modified_class)
    ctrl._dp_client = plane
    ctrl._advantage_cfg = AdvantageConfig()
    ctrl._advantage_estimator = estimator
    ctrl._data_plane_checkpoint_barrier = DataPlaneCheckpointBarrier()
    ctrl._policy_logprobs_required = False
    ctrl._reference_logprobs_required = False
    ctrl._teacher_logprobs_required = False
    ctrl._is_ppo = False
    ctrl._master_config = master
    ctrl._algo_cfg = cfg
    ctrl._message_level_advantage_penalties_enabled = False
    ctrl._step_log_dict = {
        key: []
        for key in (
            "reward_partials",
            "advantage_partials",
            "sequence_lengths",
            "num_mask_sample_filtered",
            "seq_logprob_error_metrics",
        )
    }
    _stamp_advantage_stage_config(ctrl, shardable=False)
    meta = KVBatchMeta(
        partition_id="rollout_data",
        task_name="train",
        sample_ids=[f"sample-{i}" for i in range(4)],
        fields=list(data.keys()),
        sequence_lengths=[3, 3, 9, 9],
        tags=[
            {GROUP_ID_TAG: "trainable" if i < 2 else "over-length"} for i in range(4)
        ],
    )

    _, trainable = asyncio.run(ctrl._advantage_stage(meta))

    assert trainable
    assert estimator.kwargs is not None
    participation = torch.tensor([1.0, 1.0, 0.0, 0.0])
    torch.testing.assert_close(estimator.kwargs["valid_mask"], participation)
    torch.testing.assert_close(
        estimator.kwargs["normalization_mask"], token_mask * participation[:, None]
    )
    assert plane.written_fields is not None
    advantages = plane.written_fields["advantages"]
    assert torch.isfinite(advantages).all()
    # Rows are written back trimmed to their sequence_lengths.
    for row, expected in enumerate((1.0, -1.0)):
        written = advantages[row]
        response = token_mask[row, : written.shape[0]].bool()
        torch.testing.assert_close(written[response], torch.full((2,), expected))


@pytest.mark.parametrize("policy", ["exclude", "include"])
@pytest.mark.parametrize("estimator_name", ["grpo", "gdpo", "reinforce_plus_plus"])
def test_advantage_stage_placeholders_never_vote(
    policy: str, estimator_name: str
) -> None:
    """Adding invalid sibling and all-placeholder groups cannot change real advantages."""
    cfg = GRPOConfig(
        masked_reward_policy=policy,
        seq_logprob_error_threshold=None,
        adv_estimator=AdvEstimatorConfig(
            name=estimator_name,
            use_leave_one_out_baseline=False,
            normalize_rewards=False,
            minus_baseline=True,
        ),
    )
    master = SimpleNamespace(
        grpo=cfg, loss_fn=ClippedPGLossConfig(use_kl_in_reward=False)
    )

    def compute(*, placeholders: bool) -> torch.Tensor:
        # Three real rows, one environment-masked. Invalid siblings share prompt 1;
        # the two wholly invalid groups share the pad prompt 0, as in reassembly.
        n = 8 if placeholders else 3
        tokens = torch.tensor([[0.0, 1.0, 1.0]] * 3 + [[0.0, 0.0, 0.0]] * (n - 3))
        rewards = torch.tensor([1.0, 3.0, 9.0] + [0.0] * (n - 3))
        data = TensorDict(
            {
                "prompt_ids_for_adv": torch.tensor(
                    [[1]] * min(4, n) + [[0]] * max(0, n - 4)
                ),
                "total_reward": rewards,
                "reward/a": rewards.clone(),
                "reward/b": 2 * rewards,
                "token_mask": tokens,
                "input_lengths": torch.full((n,), tokens.shape[1]),
                "sample_mask": torch.tensor([1.0] * 3 + [0.0] * (n - 3)),
                "mask_sample": torch.tensor([False, False, True] + [False] * (n - 3)),
                "truncated": torch.zeros(n, dtype=torch.bool),
            },
            batch_size=[n],
        )
        plane = _AdvantageDataPlane(data)
        ctrl = object.__new__(SingleControllerActor.__ray_metadata__.modified_class)
        ctrl._dp_client = plane
        ctrl._advantage_cfg = AdvantageConfig()
        ctrl._advantage_estimator = _create_advantage_estimator(master)
        ctrl._data_plane_checkpoint_barrier = DataPlaneCheckpointBarrier()
        ctrl._policy_logprobs_required = False
        ctrl._reference_logprobs_required = False
        ctrl._teacher_logprobs_required = False
        ctrl._is_ppo = False
        ctrl._master_config = master
        ctrl._algo_cfg = cfg
        ctrl._message_level_advantage_penalties_enabled = False
        ctrl._step_log_dict = {
            key: []
            for key in (
                "reward_partials",
                "advantage_partials",
                "sequence_lengths",
                "num_mask_sample_filtered",
                "seq_logprob_error_metrics",
            )
        }
        _stamp_advantage_stage_config(ctrl, shardable=False)
        meta = KVBatchMeta(
            partition_id="rollout_data",
            task_name="train",
            sample_ids=[f"sample-{i}" for i in range(n)],
            fields=list(data.keys()),
            sequence_lengths=[3] * n,
            tags=[
                {GROUP_ID_TAG: "real" if i < 4 else f"invalid-{(i - 4) // 2}"}
                for i in range(n)
            ],
        )
        _, trainable = asyncio.run(ctrl._advantage_stage(meta))
        assert trainable
        assert plane.written_fields is not None
        torch.testing.assert_close(
            plane.written_fields["sample_mask"],
            torch.tensor([1.0, 1.0] + [0.0] * (n - 2)),
        )
        assert torch.isfinite(plane.written_fields["advantages"]).all()
        written = plane.written_fields["advantages"]
        return torch.stack(written.unbind()[:2])

    torch.testing.assert_close(compute(placeholders=True), compute(placeholders=False))


@pytest.mark.parametrize("policy", ["exclude_infra", "exclude", "include"])
@pytest.mark.parametrize("estimator_name", ["grpo", "gdpo", "reinforce_plus_plus"])
def test_advantage_stage_infra_masked_reward_never_moves_valid_siblings(
    policy: str, estimator_name: str
) -> None:
    """#4160 follow-up regression on SingleController (see the trainer test in
    ``test_grpo.py``): an OSWorld evaluator error, masked with no
    ``failure_kind``, cannot move its valid siblings under ``exclude_infra`` or
    ``exclude``; ``include`` keeps letting it vote."""
    cfg = GRPOConfig(
        masked_reward_policy=policy,
        seq_logprob_error_threshold=None,
        adv_estimator=AdvEstimatorConfig(name=estimator_name, minus_baseline=True),
    )
    master = SimpleNamespace(
        grpo=cfg, loss_fn=ClippedPGLossConfig(use_kl_in_reward=False)
    )
    env_extras = [{}, {}, {"mask_sample": True}]
    # sample_mask as the payload builders publish it (0 for infra failures).
    sample_mask = torch.ones(3)
    policy_failure_kinds = exclude_infra_policy_kinds(cfg)
    if policy_failure_kinds is not None:
        sample_mask[infra_failure_flags(env_extras, policy_failure_kinds)] = 0.0

    def compute(evaluator_reward: float) -> tuple[torch.Tensor, torch.Tensor]:
        rewards = torch.tensor([1.0, 0.0, evaluator_reward])
        data = TensorDict(
            {
                "prompt_ids_for_adv": torch.tensor([[1]] * 3),
                "total_reward": rewards,
                "reward/a": rewards.clone(),
                "reward/b": 2 * rewards,
                "token_mask": torch.tensor([[0.0, 1.0, 1.0]] * 3),
                "sample_mask": sample_mask.clone(),
                "mask_sample": torch.tensor([False, False, True]),
                "truncated": torch.zeros(3, dtype=torch.bool),
            },
            batch_size=[3],
        )
        plane = _AdvantageDataPlane(data)
        estimator = MagicMock(wraps=_create_advantage_estimator(master))
        ctrl = object.__new__(SingleControllerActor.__ray_metadata__.modified_class)
        ctrl._dp_client = plane
        ctrl._advantage_cfg = AdvantageConfig()
        ctrl._advantage_estimator = estimator
        ctrl._data_plane_checkpoint_barrier = DataPlaneCheckpointBarrier()
        ctrl._policy_logprobs_required = False
        ctrl._reference_logprobs_required = False
        ctrl._teacher_logprobs_required = False
        ctrl._is_ppo = False
        ctrl._master_config = master
        ctrl._algo_cfg = cfg
        ctrl._message_level_advantage_penalties_enabled = False
        ctrl._step_log_dict = {
            key: []
            for key in (
                "reward_partials",
                "advantage_partials",
                "sequence_lengths",
                "num_mask_sample_filtered",
                "seq_logprob_error_metrics",
            )
        }
        _stamp_advantage_stage_config(ctrl, shardable=False)
        meta = KVBatchMeta(
            partition_id="rollout_data",
            task_name="train",
            sample_ids=[f"sample-{i}" for i in range(3)],
            fields=list(data.keys()),
            sequence_lengths=[3] * 3,
            tags=[{GROUP_ID_TAG: "group"} for _ in range(3)],
        )
        _, trainable = asyncio.run(ctrl._advantage_stage(meta))
        assert trainable
        assert plane.written_fields is not None
        advantages = plane.written_fields["advantages"]
        valid_mask = estimator.compute_advantage.call_args.kwargs["valid_mask"]
        return valid_mask, torch.stack(advantages.unbind()[:2])

    mask_at_0, advantages_at_0 = compute(0.0)
    mask_at_1, advantages_at_1 = compute(1.0)

    votes = [1.0, 1.0, 1.0] if policy == "include" else [1.0, 1.0, 0.0]
    for valid_mask in (mask_at_0, mask_at_1):
        torch.testing.assert_close(valid_mask, torch.tensor(votes))
    assert torch.allclose(advantages_at_0, advantages_at_1) is (policy != "include")


def test_worker_group_snapshots_fan_out_and_drop_silent_ranks(monkeypatch) -> None:
    """The critic and teacher groups join the cluster view through one fan-out each."""
    calls: list[str] = []
    group = SimpleNamespace(
        run_all_workers_single_data=lambda name: calls.append(name) or ["r0", "r1"]
    )
    answers = {"r0": {"total_wall_ms": 1.0}, "r1": None}
    monkeypatch.setattr(
        single_controller.ray, "get", lambda refs: [answers[r] for r in refs]
    )

    snapshots = single_controller._worker_group_snapshots(group)()

    assert calls == ["get_data_plane_snapshot"]
    assert snapshots == [{"total_wall_ms": 1.0}]
