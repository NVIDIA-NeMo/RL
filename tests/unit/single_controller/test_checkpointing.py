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

"""Unit tests for SC checkpointing.

Covers:
  - counter restore from save_state (train_steps / trainer_version / sampler
    dispatch cursor, current_epoch);
  - save trigger + write path through _train_pump with fakes (period
    boundary, last step, timeout, disabled);
  - async-save finalization (rename deferred until finalize_async_save,
    background failure re-raised at the next save and, for the last save,
    at shutdown);
  - metric_name behavior (non-"train:" rejected at config validation,
    train:* value recorded);
  - dataloader state: train_dataloader.pt written at save, position
    round-trip through a real StatefulDataLoader, dataset-swap guard,
    setup restore wiring + missing-file corruption check;
  - native replay persistence requires both sampler support and TQ checkpointing;
  - setup_single_controller resume-path wiring (get_resume_paths forwarded
    to the trainer factory, save_state loaded from training_info.json).
"""

from __future__ import annotations

import asyncio
import contextlib
import dataclasses
import hashlib
import json
import os
import threading
import time
import warnings
from collections.abc import Callable, Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Optional, Union
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
import torch
import yaml
from pydantic import ValidationError
from ray import cloudpickle
from torchdata.stateful_dataloader import StatefulDataLoader

from nemo_rl.algorithms.async_utils.replay_buffer import (
    DATA_PLANE_CHECKPOINT_DIR,
    QUEUE_DEQUEUE_VERSION,
    QUEUE_PROMPT_REF,
    QUEUE_TRAIN_VERSION,
    REPLAY_BUFFER_METADATA_FILENAME,
    REPLAY_BUFFER_METADATA_SCHEMA_VERSION,
    REPLAY_BUFFER_METADATA_STORAGE,
    DataPlaneCheckpointBarrier,
    DataPlaneCheckpointMetadata,
    DataPlaneMutationCut,
    TQReplayBuffer,
    validate_forest_checkpoint_metadata,
)
from nemo_rl.algorithms.async_utils.staleness_sampler import (
    InOrderSampler,
    InOrderSamplerConfig,
    QueueRecycleSampler,
    ReadyFirstSampler,
    ReadyFirstSamplerConfig,
    WindowedSampler,
    WindowedSamplerConfig,
    sampler_supports_buffer_checkpoint,
)
from nemo_rl.algorithms.grpo import (
    GRPOConfig,
    GRPOSaveState,
    _get_grpo_save_state,
    _initial_grpo_save_state,
)
from nemo_rl.algorithms.loss import ClippedPGLossConfig, ClippedPGLossFn
from nemo_rl.algorithms.metric_utils import SetupTimingMetrics
from nemo_rl.algorithms.rollout_checkpointing import snapshots as snapshots_module
from nemo_rl.algorithms.rollout_checkpointing.inventory import (
    capture_reward_settings,
    list_staging_keys,
    validate_replay_inventory,
    validate_rollout_recovery_inventory,
)
from nemo_rl.algorithms.rollout_checkpointing.manifest import (
    BOOTSTRAP_DIRNAME,
    ROLLOUT_SNAPSHOT_MANIFEST_FILENAME,
    ROLLOUT_SNAPSHOT_SCHEMA_VERSION,
    BootstrapCompatibilityIdentity,
    RolloutSnapshotManifest,
    bootstrap_compatibility_identity,
    commit_snapshot,
    ensure_bootstrap_anchor,
    prepare_snapshot_paths,
)
from nemo_rl.algorithms.rollout_checkpointing.state import (
    ResumeSource,
    RolloutCheckpointSaveResult,
)
from nemo_rl.algorithms.single_controller import (
    RolloutRuntimeState,
    SingleControllerActor,
)
from nemo_rl.algorithms.single_controller_utils import (
    AsyncRLConfig,
    MasterConfig,
    RolloutCheckpointConfig,
    setup_single_controller,
)
from nemo_rl.algorithms.single_controller_utils.config import (
    ForestConfig,
    ForestConfigDisabled,
    TokenCaptureConfig,
)
from nemo_rl.algorithms.single_controller_utils.setup import (
    SingleControllerActorArgs,
    _build_training_dataloader,
)
from nemo_rl.algorithms.single_controller_utils.step_assembly import (
    StepAssembly as _StepAssembly,
)
from nemo_rl.config import EntryPoint
from nemo_rl.config.validation.incompatible_checks.other import check_other
from nemo_rl.data import ResponseDatasetConfig
from nemo_rl.data.dataloader import MultipleDataloaderWrapper
from nemo_rl.data.interfaces import DatumSpec
from nemo_rl.data.utils import load_dataloader_state
from nemo_rl.data_plane import DATA_PLANE_CHECKPOINT_SCHEMA_VERSION, KVBatchMeta
from nemo_rl.data_plane.checkpoint import CheckpointCapture, CheckpointReleaseError
from nemo_rl.data_plane.schema import (
    GROUP_ID_TAG,
    ROUTE_PLAN_TAG,
    forest_step_padding_id,
)
from nemo_rl.distributed.batched_data_dict import BatchedDataDict
from nemo_rl.distributed.virtual_cluster import ClusterConfig
from nemo_rl.environments.checkpointing.interfaces import NoEnvironmentCheckpoint
from nemo_rl.environments.gym_checkpoint_coordinator import (
    GymCheckpointNotReady,
    GymCheckpointOperationError,
)
from nemo_rl.experience.rollout_manager import RolloutManager, ValidationRollout
from nemo_rl.experience.rollout_recovery import (
    ROLLOUT_RECOVERY_SCHEMA_VERSION,
    ROLLOUT_RECOVERY_STATE_FILENAME,
    RecoveryTargetLevel,
    RolloutRecoveryLedger,
    build_rollout_recovery_state,
)
from nemo_rl.experience.route_plan import (
    ROUTE_PLAN_SCHEMA_VERSION,
    RouteAssemblyPlan,
    encode_route_plan,
)
from nemo_rl.telemetry.vocabulary import TELEMETRY_WALL_TIME_METRIC
from nemo_rl.utils.checkpoint import (
    CheckpointingConfig,
    CheckpointManager,
    PretrainedCheckpointConfig,
)
from nemo_rl.utils.logger import LoggerConfig
from nemo_rl.utils.timer import TimeoutChecker

# Reuse the factory patches from the setup tests (same cross-module fixture
# import pattern as test_rollout_pump.py).
from tests.unit.environments.gym_checkpoint_fakes import (
    FakeGymActor,
    gym_coordinator,
    gym_environment_checkpoint,
)
from tests.unit.experience.test_rollout_recovery import _forest_sealed_ledger
from tests.unit.single_controller._dp_fakes import _ReadyGroupBuffer
from tests.unit.single_controller._rollout_checkpoints import (
    attach_rollout_checkpointing,
)
from tests.unit.single_controller.test_setup import (
    _native_tq_metadata,
    patched_factories,  # noqa: F401
)
from tests.unit.single_controller.test_tq_replay_buffer import (
    _make_forest_group_entry,
    _make_metadata_envelope,
)

# Instantiate the underlying class in-process (same pattern as
# tests/unit/algorithms/test_async_utils.py for AsyncTrajectoryCollector).
_ACTOR_CLS = SingleControllerActor.__ray_metadata__.modified_class


class _FakeEnvironmentSnapshot:
    """An environment's part of a snapshot that records its check and its pause."""

    restarted_rollouts = 0

    def __init__(self) -> None:
        self.checked_cuts: list[Any] = []
        self.checked_staging_keys: list[frozenset[str]] = []

    async def check_against_cut(
        self, cut: Any, tq_staging_keys: frozenset[str]
    ) -> frozenset[str]:
        self.checked_cuts.append(cut)
        self.checked_staging_keys.append(tq_staging_keys)
        return frozenset()

    def metrics(self, paused_seconds: float) -> dict[str, float]:
        return {"environment_paused_seconds": paused_seconds}


class _FakeEnvironmentCheckpoint(NoEnvironmentCheckpoint):
    """An environment that keeps rollout state; ``snapshot`` comes from a factory."""

    def __init__(
        self,
        snapshot: Optional[
            Callable[[Path], contextlib.AbstractAsyncContextManager[Any]]
        ] = None,
    ) -> None:
        self._snapshot_factory = snapshot

    @property
    def holds_rollout_state(self) -> bool:
        return True

    def snapshot(self, checkpoint_path: Path):  # type: ignore[override]
        assert self._snapshot_factory is not None
        return self._snapshot_factory(checkpoint_path)


_PARTITION_ID = "rollout_data"
_STAGING_PARTITION_ID = "rollout_staging"


def _consumed_meta(*sample_ids: str) -> KVBatchMeta:
    """A train-consumed canonical meta as the train pump hands to cleanup."""
    return KVBatchMeta(
        partition_id=_PARTITION_ID,
        task_name="train",
        sample_ids=list(sample_ids),
        fields=["input_ids"],
        tags=[{"weight_version": 0} for _ in sample_ids],
    )


class _SteppingClock:
    def __init__(self, *, start: float = 0.0, step: float = 1.0) -> None:
        self._next = start
        self._step = step

    def __call__(self) -> float:
        value = self._next
        self._next += self._step
        return value


# ── fakes ────────────────────────────────────────────────────────────────────


class _FakeTrainer:
    """TQPolicy stand-in: train methods are no-ops, save_checkpoint records calls."""

    def __init__(self, step_metrics: Optional[dict[str, Any]] = None) -> None:
        self._step_metrics = dict(step_metrics or {})
        self.save_calls: list[dict[str, Any]] = []
        self.finalize_calls: int = 0
        self.abort_calls: int = 0
        self.finish_calls: int = 0

    def prepare_for_lp_inference(self, keep_train_buffers: bool = False) -> None:
        del keep_train_buffers

    def add_data_plane_snapshot_source(self, actor: Any) -> None:
        pass

    def add_data_plane_snapshot_fn(self, fn: Any) -> None:
        pass

    def get_data_plane_step_metrics(
        self, step_time_s: float, driver_client: Any = None
    ) -> None:
        return None

    def get_logprobs_from_meta(self, meta: KVBatchMeta) -> None:
        pass

    def get_reference_policy_logprobs_from_meta(self, meta: KVBatchMeta) -> None:
        pass

    def prepare_for_training(self) -> None:
        pass

    def sync_params_before_refit(self) -> None:
        pass

    def begin_train_step(self, loss_fn: Any) -> None:
        pass

    def train_microbatches_from_meta(
        self, meta: KVBatchMeta, *, train_fields: tuple[str, ...]
    ) -> None:
        pass

    def finish_train_step(self) -> dict[str, Any]:
        self.finish_calls += 1
        return dict(self._step_metrics)

    def abort_train_step(self) -> None:
        self.abort_calls += 1

    def save_checkpoint(
        self,
        *,
        weights_path: str,
        optimizer_path: Optional[str],
        tokenizer_path: str,
        is_final_checkpoint: bool,
    ) -> None:
        self.save_calls.append(
            {
                "weights_path": weights_path,
                "optimizer_path": optimizer_path,
                "tokenizer_path": tokenizer_path,
                "is_final_checkpoint": is_final_checkpoint,
            }
        )
        # Mimic the real Policy: materialize the checkpoint subdirs.
        os.makedirs(weights_path, exist_ok=True)
        if optimizer_path is not None:
            os.makedirs(optimizer_path, exist_ok=True)
        os.makedirs(tokenizer_path, exist_ok=True)

    def finalize_async_save(self) -> None:
        self.finalize_calls += 1


class _GatedFinalizeTrainer(_FakeTrainer):
    """Async-save stand-in: finalize_async_save blocks until released."""

    def __init__(self) -> None:
        super().__init__()
        self.release = threading.Event()

    def finalize_async_save(self) -> None:
        assert self.release.wait(timeout=30.0), "test never released the writer"
        super().finalize_async_save()


class _PollingTrainer(_FakeTrainer):
    """Async-save stand-in for deferred finalize: poll_async_save answers in order."""

    def __init__(self, poll_answers: list[bool], checkpoint_dir: Path) -> None:
        super().__init__()
        self._poll_answers = list(poll_answers)
        self._checkpoint_dir = checkpoint_dir
        self.poll_calls = 0
        self._train_step_open = False
        self.polled_inside_a_train_step = False
        # Published step_N dirs at each save_checkpoint call, in call order. The
        # tmp_step_N of the save in progress already exists then, so it's excluded.
        self.published_at_save: list[set[str]] = []

    def begin_train_step(self, loss_fn: Any) -> None:
        self._train_step_open = True

    def finish_train_step(self) -> dict[str, Any]:
        self._train_step_open = False
        return super().finish_train_step()

    def abort_train_step(self) -> None:
        self._train_step_open = False
        super().abort_train_step()

    def poll_async_save(self) -> bool:
        # The finalize runs collectives on the training communicator, so the poll
        # has to land between steps, never inside an open one.
        self.polled_inside_a_train_step |= self._train_step_open
        self.poll_calls += 1
        return self._poll_answers.pop(0) if self._poll_answers else False

    def save_checkpoint(self, **kwargs: Any) -> None:
        self.published_at_save.append(
            {
                name
                for name in _step_dir_names(self._checkpoint_dir)
                if name.startswith("step_")
            }
        )
        super().save_checkpoint(**kwargs)


class _FailingFinalizeTrainer(_FakeTrainer):
    def finalize_async_save(self) -> None:
        raise RuntimeError("injected async-writer failure")


class _ShardCheckedTrainer(_FakeTrainer):
    """Shards every training chunk across the policy DP ranks, as the dispatch does."""

    def __init__(self, policy_dp: int) -> None:
        super().__init__()
        self._policy_dp = policy_dp
        self.chunk_sizes: list[int] = []

    def train_microbatches_from_meta(
        self, meta: KVBatchMeta, *, train_fields: tuple[str, ...]
    ) -> None:
        self.chunk_sizes.append(len(meta.sample_ids))
        BatchedDataDict({"x": torch.zeros(len(meta.sample_ids))}).shard_by_batch_size(
            self._policy_dp
        )


class _FakeSampler:
    """PromptGroupSampler stand-in: always returns a full, fresh batch."""

    # BaseSampler's gated defaults; the controller reads these directly off the sampler.
    uses_pooled_replacements = True
    closes_short_at_exhaustion = False
    requires_shortfall_reconciliation = True

    def __init__(self, supports_buffer_checkpoint: bool = True) -> None:
        self._supports_buffer_checkpoint = supports_buffer_checkpoint
        self._step = 0
        self._dispatch_index = -1

    async def admit(self, *, trainer_version_fn) -> Optional[int]:
        return None

    async def evict(self, *, current_train_weight: int) -> int:
        return 0

    async def select(
        self,
        *,
        current_train_weight: int,
        min_prompt_groups: int,
        max_prompt_groups: int,
    ) -> tuple[KVBatchMeta, int]:
        n = max_prompt_groups
        sample_ids = [f"s{self._step}-{i}" for i in range(n)]
        self._step += 1
        meta = KVBatchMeta(
            partition_id=_PARTITION_ID,
            task_name=None,
            sample_ids=sample_ids,
            sequence_lengths=[16] * n,
            # One group per row, since the selection is sized in prompt groups.
            # The train pump reads this tag off every row and raises when it is
            # absent, so a shared dict here would also collapse the group count.
            tags=[
                {"weight_version": current_train_weight, GROUP_ID_TAG: sample_id}
                for sample_id in sample_ids
            ],
        )
        return meta, n

    @property
    def is_on_policy(self) -> bool:
        return False

    @property
    def supports_buffer_checkpoint(self) -> bool:
        return self._supports_buffer_checkpoint

    def required_buffer_capacity(self, groups_per_step: int) -> Optional[int]:
        return None

    def set_gate_window(self, gate_window: int) -> None:
        self.gate_window = gate_window

    @property
    def dispatch_index(self) -> int:
        return self._dispatch_index

    def set_dispatch_index(self, resume_from_trainer_version: int) -> None:
        self._dispatch_index = resume_from_trainer_version - 1

    def restore_dispatch_index(self, dispatch_index: int) -> None:
        self._dispatch_index = dispatch_index


class _ExhaustingSampler(_FakeSampler):
    """Serves exactly ``steps`` full batches, then reports no data forever."""

    def __init__(self, steps: int) -> None:
        super().__init__()
        self._remaining = steps

    async def select(self, **kwargs) -> tuple[Optional[KVBatchMeta], int]:
        if self._remaining == 0:
            return None, 0
        self._remaining -= 1
        return await super().select(**kwargs)


class _WavesSampler(_FakeSampler):
    """Real in-order selection over groups that finish rolling out in waves."""

    def __init__(self, generations: int, waves: list[int]) -> None:
        super().__init__()
        self._buffer = _ReadyGroupBuffer(generations)
        self._waves = list(waves)
        self._sampler = InOrderSampler(self._buffer, max_lookahead_versions=1)

    async def select(self, **kwargs) -> tuple[Optional[KVBatchMeta], int]:
        if self._waves:
            self._buffer.add_groups(self._waves.pop(0))
        return await self._sampler.select(**kwargs)


class _EvictOnceSampler(_FakeSampler):
    """Reports one stale group evicted on the first train step."""

    def __init__(self) -> None:
        super().__init__()
        self.evict_calls = 0

    async def evict(self, *, current_train_weight: int) -> int:
        self.evict_calls += 1
        return 1 if self.evict_calls == 1 else 0


class _RestoredGroupsSampler(_FakeSampler):
    """Drain the exact groups represented by a restored replay metadata file."""

    def __init__(self, groups: list[dict[str, Any]], buffer: "_FakeTQBuffer") -> None:
        super().__init__()
        self._groups = list(groups)
        self._buffer = buffer

    async def select(
        self,
        *,
        current_train_weight: int,
        min_prompt_groups: int,
        max_prompt_groups: int,
    ) -> tuple[Optional[KVBatchMeta], int]:
        del current_train_weight
        selected = self._groups[:max_prompt_groups]
        if len(selected) < min_prompt_groups:
            return None, 0
        del self._groups[: len(selected)]
        # Legacy local-removal contract: a sampler without training claims drops
        # the rows from the replay index at selection, so a checkpoint taken
        # after the step cannot list groups whose canonical rows are gone.
        self._buffer.drop_groups([group["group_id"] for group in selected])

        metas = [group["meta"] for group in selected]
        return (
            KVBatchMeta(
                partition_id=_PARTITION_ID,
                task_name=None,
                sample_ids=[sid for meta in metas for sid in meta.sample_ids],
                sequence_lengths=[
                    length for meta in metas for length in (meta.sequence_lengths or [])
                ],
                tags=[tag for meta in metas for tag in (meta.tags or [])],
            ),
            len(selected),
        )


class _FakeDPClient:
    def capture_checkpoint(self, checkpoint_dir, *, metadata=None):
        return None

    def __init__(
        self,
        *,
        save_error: Optional[Exception] = None,
        sample_ids: Optional[list[str]] = None,
    ) -> None:
        self.clear_calls: list[tuple[list[str], str]] = []
        self.clear_thread_ids: list[int] = []
        self.save_calls: list[dict[str, Any]] = []
        self.save_error = save_error
        self.sample_ids = list(sample_ids or [])

    def put_samples(self, *, sample_ids, **kwargs) -> None:
        self.sample_ids.extend(sample_ids)

    def list_sample_ids(self, partition_id: str) -> list[str]:
        if partition_id == _PARTITION_ID:
            return sorted(self.sample_ids)
        if partition_id == _STAGING_PARTITION_ID:
            return []
        raise AssertionError(f"unexpected partition_id={partition_id!r}")

    def clear_samples(self, sample_ids: list[str], partition_id: str) -> None:
        self.clear_thread_ids.append(threading.get_ident())
        self.clear_calls.append((list(sample_ids), partition_id))
        cleared = set(sample_ids)
        self.sample_ids = [sid for sid in self.sample_ids if sid not in cleared]

    def save_checkpoint(
        self,
        checkpoint_dir: str,
        *,
        metadata: Optional[dict[str, Any]] = None,
    ) -> None:
        self.save_calls.append(
            {
                "checkpoint_dir": checkpoint_dir,
                "metadata": dict(metadata or {}),
            }
        )
        if self.save_error is not None:
            raise self.save_error
        os.makedirs(checkpoint_dir, exist_ok=True)
        with open(os.path.join(checkpoint_dir, "metadata.json"), "w") as f:
            json.dump({"user_metadata": metadata or {}}, f)


@pytest.mark.parametrize("step_padding", ["reject", "allow", "clear"])
def test_replay_inventory_step_padding(step_padding):
    """Forest step-padding copies are tolerated or cleared, nothing else."""
    # Built with the controller's helper, so the parser must recognise its IDs.
    copies = [forest_step_padding_id("g0-0", index) for index in range(2)]
    dp_client = _FakeDPClient(sample_ids=["g0-0", "g0-1", *copies, "other_pad0"])
    replay_metadata = {
        "groups": [
            {
                "meta": KVBatchMeta(
                    partition_id=_PARTITION_ID,
                    task_name="train",
                    sample_ids=["g0-0", "g0-1"],
                    sequence_lengths=[16, 16],
                )
            }
        ]
    }

    # other_pad0 copies no replayed row, so it stays unexpected in every mode.
    with pytest.raises(RuntimeError, match="unexpected=") as error:
        asyncio.run(
            validate_replay_inventory(
                replay_metadata,
                dp_client=dp_client,
                partition_id=_PARTITION_ID,
                step_padding=step_padding,
            )
        )
    unexpected = [*copies, "other_pad0"] if step_padding == "reject" else ["other_pad0"]
    assert f"unexpected={unexpected!r}" in str(error.value)
    assert dp_client.clear_calls == (
        [(copies, _PARTITION_ID)] if step_padding == "clear" else []
    )


@pytest.mark.parametrize("step_padding", ["allow", "clear"])
def test_replay_inventory_accepts_only_step_padding_extras(step_padding):
    dp_client = _FakeDPClient(sample_ids=["g0-0", "g0-1", "g0-1_pad0"])
    replay_metadata = {
        "groups": [
            {
                "meta": KVBatchMeta(
                    partition_id=_PARTITION_ID,
                    task_name="train",
                    sample_ids=["g0-0", "g0-1"],
                    sequence_lengths=[16, 16],
                )
            }
        ]
    }

    asyncio.run(
        validate_replay_inventory(
            replay_metadata,
            dp_client=dp_client,
            partition_id=_PARTITION_ID,
            step_padding=step_padding,
        )
    )

    assert dp_client.sample_ids == (
        ["g0-0", "g0-1"] if step_padding == "clear" else ["g0-0", "g0-1", "g0-1_pad0"]
    )


class _StagingInventoryDPClient:
    """Partition-scoped fake for rollout-recovery inventory validation."""

    def __init__(self, sample_ids: list[str], *, partition_id: str) -> None:
        self.sample_ids = list(sample_ids)
        self.partition_id = partition_id
        self.clear_calls: list[tuple[list[str], str]] = []

    def list_sample_ids(self, partition_id: str) -> list[str]:
        assert partition_id == self.partition_id
        return sorted(self.sample_ids)

    def clear_samples(self, sample_ids: list[str], partition_id: str) -> None:
        assert partition_id == self.partition_id
        self.clear_calls.append((list(sample_ids), partition_id))
        cleared = set(sample_ids)
        self.sample_ids = [key for key in self.sample_ids if key not in cleared]


_STAGING = "rollout_staging"


def _validate_staging(dp_client: Any, **kwargs: Any) -> int:
    """Run the staging-inventory check over a ledger that owns ``sealed-key``."""
    ledger = _sealed_recovery_ledger("sealed-key")

    async def validate() -> int:
        async with DataPlaneCheckpointBarrier().mutation() as cut:
            return await validate_rollout_recovery_inventory(
                cut,
                dp_client=dp_client,
                recovery_ledger=ledger,
                staging_partition=_STAGING,
                actual_staging_keys=await list_staging_keys(dp_client, _STAGING),
                **kwargs,
            )

    return asyncio.run(validate())


class _BlockingDPClient(_FakeDPClient):
    def __init__(self) -> None:
        super().__init__()
        self.save_started = threading.Event()
        self.release_save = threading.Event()

    def save_checkpoint(
        self,
        checkpoint_dir: str,
        *,
        metadata: Optional[dict[str, Any]] = None,
    ) -> None:
        self.save_started.set()
        assert self.release_save.wait(timeout=30.0), "test never released TQ save"
        super().save_checkpoint(checkpoint_dir, metadata=metadata)


class _FakeGeneration:
    """Generation stand-in. Continuous-serving by default; given an ``events``
    list it plays the colocated engine: blocks training, records the
    stand-down/wake choreography, and its wake carries the weight update."""

    requires_kv_scale_sync = False

    def __init__(self, events: Optional[list[str]] = None) -> None:
        self._events = events

    def blocks_training(self) -> bool:
        return self._events is not None

    def snapshot_step_metrics(self) -> None:
        pass

    def get_step_metrics(self, *, keep_snapshot: bool = False) -> dict[str, float]:
        return {}

    def pause_generation_for_refit(
        self, *, clear_cache: bool, timeout_s: float | None = None
    ) -> bool:
        # Model native pause/clear support; unsupported backends are covered in
        # test_single_controller_actor.py rather than these checkpoint tests.
        del clear_cache, timeout_s
        return True

    def resume_generation_after_refit(self, *, timeout_s: float | None = None) -> bool:
        return True

    def invalidate_kv_cache(self) -> bool:
        return False

    def wake_carries_weight_updates(self) -> bool:
        return True

    def finish_generation(self, *args: Any, **kwargs: Any) -> bool:
        self._events.append("finish_generation")  # type: ignore[union-attr]
        return True

    def prepare_for_generation(self, *args: Any, **kwargs: Any) -> bool:
        self._events.append("wake")  # type: ignore[union-attr]
        return True


class _FakeWeightSynchronizer:
    def __init__(self, events: Optional[list[str]] = None) -> None:
        self.sync_count = 0
        self.shutdown_count = 0
        self._events = events

    @property
    def is_stale(self) -> bool:
        # WeightSynchronizer contract: stale until the first successful sync.
        return self.sync_count == 0

    def sync_weights(self, *, kv_scales: Any = None) -> None:
        if self._events is not None:
            self._events.append("sync")
        self.sync_count += 1

    def shutdown(self) -> None:
        self.shutdown_count += 1


class _RefitRecordingTrainer(_FakeTrainer):
    """Records the offload calls the deferred-wake save path makes."""

    def __init__(self, events: list[str]) -> None:
        super().__init__()
        self._events = events
        self.gate_open_during_save: list[bool] = []
        self._gate_probe: Optional[Callable[[], bool]] = None

    def set_gate_probe(self, probe: Callable[[], bool]) -> None:
        self._gate_probe = probe

    def offload_before_refit(self) -> None:
        self._events.append("offload_before_refit")

    def offload_after_refit(self) -> None:
        self._events.append("offload_after_refit")

    def save_checkpoint(self, **kwargs: Any) -> None:
        self._events.append("save")
        if self._gate_probe is not None:
            self.gate_open_during_save.append(self._gate_probe())
        super().save_checkpoint(**kwargs)


class _FakeRolloutManager:
    def __init__(self, events: Optional[list[str]] = None) -> None:
        self.weight_versions: list[int] = []
        self.next_nemo_gym_task_index = 0
        self._tq_buffer = None
        self.recovery_ledger = RolloutRecoveryLedger()
        self._events = events
        self.reserved_prompts: list[dict[str, Any]] = []
        self.telemetry = {
            "committed_groups": 0,
            "committed_output_tokens": 0,
            "recovery_siblings_reused": 0,
            "recovery_siblings_rerun": 0,
        }

    def set_data_plane_checkpoint_barrier(self, barrier: Any) -> None:
        self.data_plane_checkpoint_barrier = barrier

    def set_weight_version(self, version: int) -> None:
        self.weight_versions.append(version)

    # Snapshot and restore ask the manager for its multi-harness routes; this
    # one has none, and refuses a checkpoint saved with some as the real one does.
    def multi_harness_routes_state(self) -> None:
        return None

    require_unchanged_multi_harness = RolloutManager.require_unchanged_multi_harness

    def set_tally_step_provider(self, provider: Any) -> None:
        self.tally_step_provider = provider

    filter_zero_variance_groups = False

    def drain_step_reward_metrics(self, step: int) -> dict[str, float]:
        del step
        return {}

    def reserve_prompt_group(
        self,
        cut: Any,
        input_sample: dict[str, Any],
        *,
        target_step: Optional[int],
        admitted: bool = True,
        admission_id: Optional[str] = None,
    ) -> str:
        del cut, admission_id
        self.reserved_prompts.append(
            {
                "prompt": input_sample,
                "target_step": target_step,
                "admitted": admitted,
            }
        )
        return f"regenerated-{len(self.reserved_prompts)}"

    def get_next_nemo_gym_task_index(self) -> int:
        return self.next_nemo_gym_task_index

    def set_next_nemo_gym_task_index(self, value: int) -> None:
        self.next_nemo_gym_task_index = value

    def suspend_request_deadlines(self, holder: str = "generation_stand_down") -> None:
        if self._events is not None:
            self._events.append("suspend_deadlines")

    def resume_request_deadlines(self, holder: str = "generation_stand_down") -> None:
        if self._events is not None:
            self._events.append("resume_deadlines")

    def pop_mask_rule_metrics(self) -> dict[str, float]:
        return {}

    def telemetry_snapshot(self) -> dict[str, int]:
        return dict(self.telemetry)

    def record_canonical_publication(self, output_tokens: int) -> None:
        self.telemetry["committed_groups"] += 1
        self.telemetry["committed_output_tokens"] += output_tokens

    def record_recovery_siblings(self, *, reused: int, redispatched: int) -> None:
        self.telemetry["recovery_siblings_reused"] += reused
        self.telemetry["recovery_siblings_rerun"] += redispatched


class _FakeTQBuffer:
    """TQReplayBuffer stand-in for the SC save/restore integration tests."""

    queue_recycle_enabled = False

    def __init__(
        self,
        metadata_state: Optional[dict[str, Any]] = None,
        load_return: int = 0,
    ) -> None:
        # Empty like a drained buffer; the pump's exhaustion checks len() it.
        self._num_groups = 0
        self._metadata_state = metadata_state or {
            "schema_version": REPLAY_BUFFER_METADATA_SCHEMA_VERSION,
            "storage": REPLAY_BUFFER_METADATA_STORAGE,
            "partition_id": _PARTITION_ID,
            "saved_capacity": 4,
            "manifest_digest": "fake-manifest-digest",
            "groups": [],
        }
        self.target_step_list = [
            group["target_step"] for group in self._metadata_state["groups"]
        ]
        self.ready_list: list[bool] = []
        self.load_return = load_return
        self.metadata_state_dict_calls: list[int] = []
        self.load_calls: list[dict[str, Any]] = []
        self.remove_calls: list[dict[str, Any]] = []
        self.checkpoint_barrier: Optional[DataPlaneCheckpointBarrier] = None
        self.training_claims: list[dict[str, Any]] = []

    def set_trainer_version_provider(self, provider: Callable[[], int]) -> None:
        self.trainer_version_provider = provider

    @property
    def group_ids(self) -> tuple[str, ...]:
        return ()

    def __len__(self) -> int:
        """Match the production TQReplayBuffer occupancy contract."""
        return self._num_groups

    def set_data_plane_checkpoint_barrier(
        self, barrier: DataPlaneCheckpointBarrier
    ) -> None:
        self.checkpoint_barrier = barrier

    def metadata_state_dict(
        self,
        *,
        saved_capacity: int,
        already_claimed_groups: Optional[list[dict[str, Any]]] = None,
    ) -> dict[str, Any]:
        self.metadata_state_dict_calls.append(saved_capacity)
        state = dict(self._metadata_state)
        state["groups"] = [
            *(already_claimed_groups or []),
            *self._metadata_state["groups"],
        ]
        return state

    def drop_groups(self, group_ids: list[str]) -> None:
        """Remove groups from the replay index, as a selection or eviction does."""
        dropped = set(group_ids)
        remaining = [
            group
            for group in self._metadata_state["groups"]
            if group["group_id"] not in dropped
        ]
        unknown = dropped - {
            group["group_id"] for group in self._metadata_state["groups"]
        }
        assert not unknown, f"unknown group_ids={sorted(unknown)!r}"
        self._metadata_state = {**self._metadata_state, "groups": remaining}
        self.target_step_list = [group["target_step"] for group in remaining]

    def training_owned_replay_groups(self) -> list[dict[str, Any]]:
        return list(self.training_claims)

    def training_owned_group_ids(self) -> set[str]:
        return {group["group_id"] for group in self.training_claims}

    def release_training_claims(
        self, group_ids: list[str], *, completed_version: int
    ) -> None:
        claimed = {group["group_id"] for group in self.training_claims}
        assert len(group_ids) == len(set(group_ids))
        assert set(group_ids) == claimed
        self.training_claims = []

    def count_for_target_step(self, target_step: int) -> int:
        """Return the number of ready fake groups owned by one gated step."""
        return sum(
            group["target_step"] == target_step
            for group in self._metadata_state["groups"]
        )

    async def load_state_dict(
        self,
        state: dict[str, Any],
        *,
        max_groups: int,
        expected_partition_id: str,
        expected_group_size: int,
        expected_manifest_digest: str,
    ) -> int:
        self.load_calls.append(
            {
                "state": state,
                "max_groups": max_groups,
                "expected_partition_id": expected_partition_id,
                "expected_group_size": expected_group_size,
                "expected_manifest_digest": expected_manifest_digest,
            }
        )
        # A load repopulates rows; the envelope fields are the live buffer's own,
        # so a later save still emits a complete state dict.
        self._metadata_state = {**self._metadata_state, "groups": state["groups"]}
        self.target_step_list = [
            group["target_step"] for group in self._metadata_state["groups"]
        ]
        return self.load_return

    async def remove(self, idxs: list[int], remove_in_dp: bool) -> int:
        self.remove_calls.append({"idxs": list(idxs), "remove_in_dp": remove_in_dp})
        return len(idxs)


# Default position sentinel the fake dataloader reports via state_dict().
_SENTINEL_DL_STATE = {"fake_position": 42}


class _FakeDataloader(list):
    """List-backed dataloader with the StatefulDataLoader state_dict surface.

    The save block snapshots ``self._dataloader.state_dict()``; return a
    sentinel dict so tests can assert the exact object written to
    train_dataloader.pt.
    """

    def __init__(
        self,
        batches: Any = (),
        state: Optional[dict[str, Any]] = None,
        dataset: Optional[Any] = None,
    ) -> None:
        super().__init__(batches)
        self._state = dict(state) if state is not None else dict(_SENTINEL_DL_STATE)
        self.dataset = dataset
        self.collate_fn = None

    def state_dict(self) -> dict[str, Any]:
        return dict(self._state)


# ── builders ─────────────────────────────────────────────────────────────────


def _actor_master_config(
    tmp_path: Path,
    *,
    max_num_steps: int = 4,
    save_period: int = 2,
    enabled: bool = True,
    metric_name: Optional[str] = None,
    save_optimizer: bool = True,
    checkpoint_must_save_by: Optional[str] = None,
    ft_save_period: Optional[int] = None,
    num_prompts_per_step: int = 2,
    max_num_epochs: int | None = 1,
    buffer_checkpoint: bool = False,
    data_plane_checkpoint: bool = True,
    rollout_checkpoint_attempt_interval_s: Optional[float] = None,
    token_capture_enabled: bool = False,
    load_replay_buffer: bool = True,
    defer_finalize: bool = False,
) -> MasterConfig:
    """MasterConfig for in-process SingleControllerActor tests.

    All fields are populated (init_tmp_checkpoint dumps the whole config to
    config.yaml).
    """
    sampler_cfg = (
        WindowedSamplerConfig(max_staleness_versions=1)
        if buffer_checkpoint
        else InOrderSamplerConfig(max_lookahead_versions=1)
    )
    return MasterConfig.model_construct(
        policy={
            # One optimizer.step per RL step: prompts * generations == gbs.
            "train_global_batch_size": num_prompts_per_step * 2,
            "generation": {
                "backend": "vllm",
                "vllm_cfg": {"http_api_server_count": 1},
                "top_k": None,
                "top_p": 1.0,
                "colocated": {"enabled": False},
            },
        },
        loss_fn=ClippedPGLossConfig(),
        env={},
        data={"shuffle": False, "num_workers": 0},
        grpo=GRPOConfig.model_construct(
            max_num_steps=max_num_steps,
            max_num_epochs=max_num_epochs,
            num_prompts_per_step=num_prompts_per_step,
            num_generations_per_prompt=2,
            val_period=0,
            seed=42,
        ),
        logger=LoggerConfig(log_dir=str(tmp_path / "logs"), monitor_gpus=False),
        cluster=ClusterConfig(num_nodes=1, gpus_per_node=1),
        checkpointing=CheckpointingConfig(
            enabled=enabled,
            checkpoint_dir=str(tmp_path / "checkpoints"),
            metric_name=metric_name,
            higher_is_better=True,
            keep_top_k=None,
            save_period=save_period,
            save_optimizer=save_optimizer,
            save_data_plane=data_plane_checkpoint,
            load_replay_buffer=load_replay_buffer,
            checkpoint_must_save_by=checkpoint_must_save_by,
            ft_save_period=ft_save_period,
        ),
        data_plane={
            "enabled": True,
            "impl": "transfer_queue",
            "backend": "simple",
        },
        async_rl=AsyncRLConfig(
            sampler=sampler_cfg,
            min_groups_for_streaming_train=1,
            max_inflight_prompts=4,
            max_buffered_rollouts=4,
            defer_async_checkpoint_finalize=defer_finalize,
        ),
        rollout_checkpointing=RolloutCheckpointConfig(
            snapshot_attempt_interval_s=rollout_checkpoint_attempt_interval_s
        ),
        token_capture=TokenCaptureConfig(enabled=token_capture_enabled),
    )


def _make_actor_args(
    *,
    trainer: Optional[_FakeTrainer] = None,
    gen: Optional[Any] = None,
    weight_synchronizer: Optional[_FakeWeightSynchronizer] = None,
    rollout_manager: Optional[Any] = None,
    save_state: Optional[GRPOSaveState] = None,
    dataloader: _FakeDataloader | MultipleDataloaderWrapper | None = None,
    tq_buffer: Optional[_FakeTQBuffer] = None,
    dp_client: Optional[_FakeDPClient] = None,
    last_checkpoint_path: Optional[str] = None,
    data_plane_checkpoint_metadata: Optional[DataPlaneCheckpointMetadata] = None,
    bootstrap_identity: Optional[BootstrapCompatibilityIdentity] = None,
    rollout_checkpoint_load_metrics: Optional[dict[str, float]] = None,
    loss_fn: Optional[Any] = None,
    grpo_group_multiple: int = 1,
) -> SingleControllerActorArgs:
    return SingleControllerActorArgs(
        gen_handle=gen if gen is not None else _FakeGeneration(),
        trainer_handle=trainer if trainer is not None else _FakeTrainer(),
        env_handles={},
        train_cluster=None,  # type: ignore[arg-type]
        inference_cluster=None,  # type: ignore[arg-type]
        dp_client=dp_client if dp_client is not None else _FakeDPClient(),
        dataloader=dataloader if dataloader is not None else _FakeDataloader(),
        weight_synchronizer=(  # type: ignore[arg-type]
            weight_synchronizer
            if weight_synchronizer is not None
            else _FakeWeightSynchronizer()
        ),
        advantage_estimator=None,
        loss_fn=loss_fn if loss_fn is not None else object(),  # type: ignore[arg-type]
        rollout_manager=(  # type: ignore[arg-type]
            rollout_manager if rollout_manager is not None else _FakeRolloutManager()
        ),
        tq_buffer=tq_buffer if tq_buffer is not None else _FakeTQBuffer(),  # type: ignore[arg-type]
        partition_id=_PARTITION_ID,
        save_state=(
            save_state if save_state is not None else _initial_grpo_save_state()
        ),
        last_checkpoint_path=last_checkpoint_path,
        finalizer_actors=[],
        advantage_actors=[],
        data_plane_checkpoint_metadata=data_plane_checkpoint_metadata,
        bootstrap_identity=bootstrap_identity,
        rollout_checkpoint_load_metrics=rollout_checkpoint_load_metrics,
        grpo_group_multiple=grpo_group_multiple,
    )


def _data_plane_checkpoint_metadata(
    *,
    step: int = 0,
    trainer_version: Optional[int] = None,
    epoch: int = 0,
    sampler_name: str = "in_order",
    manifest_digest: str = "digest-1",
    group_count: int = 0,
) -> DataPlaneCheckpointMetadata:
    """Build the authoritative SC envelope used by actor-level restore tests."""
    return {
        "data_plane_checkpoint_schema_version": (DATA_PLANE_CHECKPOINT_SCHEMA_VERSION),
        "single_controller_train_steps": step,
        "single_controller_trainer_version": (
            step if trainer_version is None else trainer_version
        ),
        "single_controller_epoch": epoch,
        "partition_id": _PARTITION_ID,
        "sampler_name": sampler_name,
        "mode": "authoritative",
        "replay_metadata_schema_version": REPLAY_BUFFER_METADATA_SCHEMA_VERSION,
        "replay_manifest_digest": manifest_digest,
        "replay_group_count": group_count,
    }


@pytest.mark.parametrize("capture_enabled", [False, True])
@pytest.mark.parametrize(
    ("saved_mode", "current_mode", "saved_multiple", "error"),
    [
        (True, False, 8, "forest_training mismatch: saved=True, current=False"),
        (False, True, None, "forest_training mismatch: saved=False, current=True"),
        (True, True, 8, "per-group Forest padding \\(row multiple 8\\)"),
    ],
)
def test_replay_compatibility_is_checked_without_unfinished_groups(
    tmp_path: Path,
    capture_enabled: bool,
    saved_mode: bool,
    current_mode: bool,
    saved_multiple: int | None,
    error: str,
) -> None:
    """Finished replay groups must not bypass validation through an empty ledger."""
    config = _actor_master_config(tmp_path, token_capture_enabled=capture_enabled)
    config.token_capture.forest = (
        ForestConfig(enabled=True) if current_mode else ForestConfigDisabled()
    )
    metadata = _data_plane_checkpoint_metadata(group_count=1)
    metadata.update(
        rollout_recovery_schema_version=ROLLOUT_RECOVERY_SCHEMA_VERSION,
        forest_training=saved_mode,
        forest_execution_row_multiple=saved_multiple,
    )
    torch.save({"groups": []}, tmp_path / REPLAY_BUFFER_METADATA_FILENAME)
    actor = _ACTOR_CLS(
        config,
        _make_actor_args(
            last_checkpoint_path=str(tmp_path), data_plane_checkpoint_metadata=metadata
        ),
        SetupTimingMetrics(),
    )
    actor._buffer.load_state_dict = AsyncMock()
    try:
        assert actor._rollout_recovery_ledger.groups() == []
        with pytest.raises(ValueError, match=error):
            asyncio.run(actor._rollout_restorer._restore_replay_buffer())
        actor._buffer.load_state_dict.assert_not_awaited()
        assert actor._dp_client.clear_calls == []
    finally:
        actor._checkpointer.shutdown()


@pytest.mark.parametrize(
    ("metadata", "mode", "error"),
    [
        ({"rollout_recovery_schema_version": 3}, False, None),
        ({"rollout_recovery_schema_version": 3}, True, "checkpoint has schema 3"),
        ({"rollout_recovery_schema_version": 2}, False, None),
        ({"rollout_recovery_schema_version": 2}, True, "checkpoint has schema 2"),
        ({"rollout_recovery_schema_version": 4}, False, None),
        ({"rollout_recovery_schema_version": 4}, True, "checkpoint has schema 4"),
        (
            {"rollout_recovery_schema_version": 5},
            False,
            "missing forest_training",
        ),
        ({"rollout_recovery_schema_version": 5}, True, "missing forest_training"),
        (
            {"forest_training": False, "forest_execution_row_multiple": None},
            False,
            None,
        ),
        ({"forest_training": True, "forest_execution_row_multiple": 1}, True, None),
        (
            {"forest_training": True, "forest_execution_row_multiple": 4},
            True,
            "per-group Forest padding",
        ),
        (
            {"forest_training": 1, "forest_execution_row_multiple": 4},
            True,
            "forest_training mismatch",
        ),
        ({"forest_training": True}, True, "padding mismatch"),
        (
            {"forest_training": True, "forest_execution_row_multiple": True},
            True,
            "padding mismatch",
        ),
        (
            {"forest_training": True, "forest_execution_row_multiple": 0},
            True,
            "padding mismatch",
        ),
        (
            {"forest_training": False, "forest_execution_row_multiple": 4},
            False,
            "padding mismatch",
        ),
    ],
)
def test_forest_checkpoint_metadata_compatibility(
    metadata: DataPlaneCheckpointMetadata,
    mode: bool,
    error: str | None,
) -> None:
    if error is None:
        validate_forest_checkpoint_metadata(metadata, forest_training=mode)
    else:
        with pytest.raises(ValueError, match=error):
            validate_forest_checkpoint_metadata(metadata, forest_training=mode)


@pytest.mark.parametrize("saved_multiple", [1, 12])
def test_forest_checkpoint_rejects_per_group_padding(
    tmp_path: Path, saved_multiple: int
) -> None:
    """Forest saves row multiple 1; resume rejects groups saved with their own padding."""
    mc = _actor_master_config(tmp_path, max_num_steps=1, data_plane_checkpoint=True)
    mc.token_capture.forest = ForestConfig(enabled=True)
    dp_client = _FakeDPClient()

    async def _save() -> None:
        actor = _ACTOR_CLS(
            mc, _make_actor_args(dp_client=dp_client), SetupTimingMetrics()
        )
        try:
            await actor._rollout_snapshots._save_data_plane_checkpoint(
                str(tmp_path / "tmp_step_1"),
                actor._rollout_snapshots._data_plane_checkpoint_metadata(
                    train_steps=1,
                    trainer_version=1,
                    current_epoch=0,
                ),
            )
        finally:
            actor._checkpointer.shutdown()

    asyncio.run(_save())
    metadata = dp_client.save_calls[0]["metadata"]
    assert metadata["forest_training"] is True
    assert metadata["forest_execution_row_multiple"] == 1

    metadata["forest_execution_row_multiple"] = saved_multiple
    actor = _ACTOR_CLS(
        mc,
        _make_actor_args(
            last_checkpoint_path=str(tmp_path), data_plane_checkpoint_metadata=metadata
        ),
        SetupTimingMetrics(),
    )
    try:
        if saved_multiple == 1:
            actor._rollout_restorer._validate_forest_checkpoint_metadata()
        else:
            with pytest.raises(
                ValueError,
                match="per-group Forest padding \\(row multiple 12\\)",
            ):
                actor._rollout_restorer._validate_forest_checkpoint_metadata()
    finally:
        actor._checkpointer.shutdown()


def _sealed_recovery_ledger(staging_key: str) -> RolloutRecoveryLedger:
    """Build one ledger whose only sibling owns a sealed staging row."""
    ledger = RolloutRecoveryLedger()

    async def seed() -> None:
        async with DataPlaneCheckpointBarrier().mutation() as cut:
            group = ledger.reserve_group(
                cut,
                group_id="recovery-group",
                admission_id="recovery-batch",
                prompt_id="7",
                prompt_payload={"idx": 7, "message_log": []},
                expected_generations=1,
                target_step=7,
                start_weight_version=6,
                admitted=True,
            )
            ledger.mark_group_dispatched(cut, group.group_id)
            gate_id = group.gate_rollout_id(0)
            ledger.mark_sibling_sealed(
                cut,
                group.group_id,
                generation_index=0,
                gate_rollout_id=gate_id,
                receipt={
                    "capture_key": gate_id,
                    "manifest": [{"staging_key": staging_key}],
                },
                reward=1.0,
                mask_sample=False,
            )

    asyncio.run(seed())
    return ledger


def _run_train_pump(
    mc: MasterConfig,
    actor_args: SingleControllerActorArgs,
    *,
    flush: bool = True,
    seed: Optional[Callable[[Any], None]] = None,
    timeout: Optional[float] = None,
):
    """Construct the actor in-process and drive _train_pump to completion.

    flush=True joins the (possibly async) checkpoint finalization afterwards,
    like run()'s exit path does, so step_N dirs are visible to assertions.

    seed runs against the constructed actor before the pump does, for state the
    pump is expected to persist but that no actor_args field carries.
    """

    async def _main():
        actor = _ACTOR_CLS(mc, actor_args, SetupTimingMetrics())
        actor._sampler = _FakeSampler(
            supports_buffer_checkpoint=sampler_supports_buffer_checkpoint(
                mc.async_rl.sampler
            )
        )
        if seed is not None:
            seed(actor)
        # In-process runs have no Ray runtime; the pump only reads the GPU
        # count for a throughput metric.
        with patch("ray.cluster_resources", return_value={"GPU": 0}):
            coro = actor._train_pump()
            if timeout is not None:
                await asyncio.wait_for(coro, timeout=timeout)
            else:
                await coro
        if flush:
            actor._checkpointer.shutdown()
        return actor

    return asyncio.run(_main())


def _run_actor_run(mc: MasterConfig, actor_args: SingleControllerActorArgs):
    """Construct the actor in-process and drive run() to completion.

    max_num_steps=0 makes _train_pump exit immediately, so run() executes
    only the restore block + pump startup/teardown. The wait_for bounds the
    would-be-deadlock cases (an over-capacity permit acquisition would hang
    run() forever).
    """

    async def _main():
        actor = _ACTOR_CLS(mc, actor_args, SetupTimingMetrics())
        result = await asyncio.wait_for(actor.run(), timeout=60.0)
        return actor, result

    return asyncio.run(_main())


def _run_reserve_restore(mc: MasterConfig, actor_args: SingleControllerActorArgs):
    """Construct the actor and await only the spare-pool restore.

    run() cannot stand in here: it starts the rollout pump, which drains any whole
    step's worth of spares straight into training, so the pool is empty again by the
    time the assertion runs.
    """

    async def _main():
        actor = _ACTOR_CLS(mc, actor_args, SetupTimingMetrics())
        attach_rollout_checkpointing(actor)
        await actor._rollout_restorer._restore_spare_prompts()
        return actor

    return asyncio.run(_main())


def _run_restore_then_train_pump(
    mc: MasterConfig,
    actor_args: SingleControllerActorArgs,
    *,
    restored_groups: list[dict[str, Any]],
):
    """Restore the replay buffer, then drive a live _train_pump.

    Composes what _run_actor_run (max_num_steps=0) and _run_train_pump (no
    restore) each cover in isolation: the permits taken by the restore must be
    released by a running pump. The wait_for bounds a stalled pump.
    """

    async def _main():
        actor = _ACTOR_CLS(mc, actor_args, SetupTimingMetrics())
        attach_rollout_checkpointing(actor)
        await actor._rollout_restorer._restore_replay_buffer()
        actor._sampler = _RestoredGroupsSampler(restored_groups, actor._buffer)
        with patch("ray.cluster_resources", return_value={"GPU": 0}):
            await asyncio.wait_for(actor._train_pump(), timeout=60.0)
        actor._checkpointer.shutdown()
        return actor

    return asyncio.run(_main())


def _step_dir_names(ckpt_dir: Path) -> set[str]:
    if not ckpt_dir.exists():
        return set()
    return {
        p.name for p in ckpt_dir.iterdir() if p.name != "latest_checkpoint_status.json"
    }


def _training_info(ckpt_dir: Path, step: int) -> dict[str, Any]:
    with open(ckpt_dir / f"step_{step}" / "training_info.json") as f:
        return json.load(f)


# ── counter restore ──────────────────────────────────────────────────────────


class TestCounterRestore:
    @pytest.mark.parametrize(
        ("buffer_target_steps", "recovery_target_steps"),
        [([8], []), ([], [8])],
    )
    def test_rejects_sampler_cursor_older_than_restored_work(
        self,
        buffer_target_steps: list[int],
        recovery_target_steps: list[int],
    ) -> None:
        actor = object.__new__(_ACTOR_CLS)
        actor._buffer = SimpleNamespace(target_step_list=buffer_target_steps)
        actor._rollout_manager = SimpleNamespace(
            recovery_ledger=SimpleNamespace(
                groups=lambda: [
                    SimpleNamespace(target_step=target_step)
                    for target_step in recovery_target_steps
                ]
            )
        )
        actor._sampler = SimpleNamespace(dispatch_index=7)

        with pytest.raises(
            RuntimeError,
            match=r"dispatch_index=7, max_target_step=8",
        ):
            attach_rollout_checkpointing(actor)
            actor._rollout_restorer._validate_sampler_cursor()

    def test_accepts_sampler_cursor_covering_restored_work(self) -> None:
        actor = object.__new__(_ACTOR_CLS)
        actor._buffer = SimpleNamespace(target_step_list=[None, 7])
        actor._rollout_manager = SimpleNamespace(
            recovery_ledger=SimpleNamespace(
                groups=lambda: [SimpleNamespace(target_step=8)]
            )
        )
        actor._sampler = SimpleNamespace(dispatch_index=8)

        attach_rollout_checkpointing(actor)
        actor._rollout_restorer._validate_sampler_cursor()

    def test_restore_from_step_n(self, tmp_path):
        save_state = _initial_grpo_save_state()
        save_state.current_step = 7
        save_state.current_epoch = 2
        save_state.consumed_samples = 42
        save_state.total_valid_tokens = 1234
        save_state.next_nemo_gym_task_index = 321

        actor = _ACTOR_CLS(
            _actor_master_config(tmp_path),
            _make_actor_args(save_state=save_state),
            SetupTimingMetrics(),
        )

        assert actor._train_steps == 7
        assert actor._trainer_version == 7
        # The sampler dispatch cursor is seeded to preserve the fresh-start
        # invariant _dispatch_index == trainer_version - 1.
        assert actor._sampler.dispatch_index == 6
        assert actor._consumed_samples == 42
        assert actor._current_epoch == 2
        assert actor._total_valid_tokens == 1234
        assert actor._rollout_manager.get_next_nemo_gym_task_index() == 321

    def test_restores_trainer_version_independently_from_train_step(self, tmp_path):
        save_state = _initial_grpo_save_state()
        save_state.current_step = 7
        save_state.trainer_version = 11

        actor = _ACTOR_CLS(
            _actor_master_config(tmp_path),
            _make_actor_args(save_state=save_state),
            SetupTimingMetrics(),
        )

        assert actor._train_steps == 7
        assert actor._trainer_version == 11
        # A group with no step of its own is charged to the step being assembled, so a
        # resume that left this at 0 would charge the first loss to a long-closed step.
        assert actor._step_assembler._assembling_version == 11
        assert actor._sampler.dispatch_index == 10

    def test_restores_exact_sampler_dispatch_index(self, tmp_path):
        save_state = _initial_grpo_save_state()
        save_state.current_step = 7
        save_state.trainer_version = 11
        save_state.sampler_dispatch_index = 13

        actor = _ACTOR_CLS(
            _actor_master_config(tmp_path),
            _make_actor_args(save_state=save_state),
            SetupTimingMetrics(),
        )

        assert actor._trainer_version == 11
        assert actor._sampler.dispatch_index == 13

    def test_fresh_start_defaults(self, tmp_path):
        actor = _ACTOR_CLS(
            _actor_master_config(tmp_path), _make_actor_args(), SetupTimingMetrics()
        )

        assert actor._train_steps == 0
        assert actor._trainer_version == 0
        assert actor._step_assembler._assembling_version == 0
        assert actor._sampler.dispatch_index == -1
        assert actor._consumed_samples == 0
        assert actor._current_epoch == 0
        assert actor._total_valid_tokens == 0

    def test_old_checkpoint_without_total_valid_tokens(self, tmp_path):
        # Older checkpoints may predate the total_valid_tokens key;
        # _get_grpo_save_state backfills it with the default.
        save_state = _get_grpo_save_state(
            {
                "consumed_samples": 10,
                "current_step": 5,
                "current_epoch": 0,
                "total_steps": 5,
            }
        )

        actor = _ACTOR_CLS(
            _actor_master_config(tmp_path),
            _make_actor_args(save_state=save_state),
            SetupTimingMetrics(),
        )

        assert actor._train_steps == 5
        assert actor._sampler.dispatch_index == 4
        assert actor._total_valid_tokens == 0

    def test_resumed_pump_continues_to_max_steps(self, tmp_path):
        # Composes counter restore with a live pump: resuming at step 2 and
        # running to max_num_steps=4 must yield 4 total steps (not 2, not 6),
        # with only the post-resume boundary checkpointed.
        mc = _actor_master_config(tmp_path, max_num_steps=4, save_period=2)
        save_state = _initial_grpo_save_state()
        save_state.current_step = 2
        save_state.consumed_samples = 4

        actor = _run_train_pump(mc, _make_actor_args(save_state=save_state))

        assert actor._train_steps == 4
        assert actor._trainer_version == 4
        # Steps 3 and 4 ran: one save at the step-4 boundary, none re-written
        # for the pre-resume step 2.
        assert _step_dir_names(tmp_path / "checkpoints") == {"step_4"}
        info = _training_info(tmp_path / "checkpoints", 4)
        assert info["current_step"] == 4
        assert info["consumed_samples"] == 4 + 2 * 2


def test_grpo_pump_trains_only_chunks_that_shard_across_policy_dp(tmp_path) -> None:
    """21 ready groups of 16 samples on policy DP 32 must not reach training as 336."""
    mc = _actor_master_config(tmp_path, max_num_steps=1, num_prompts_per_step=32)
    mc.grpo.num_generations_per_prompt = 16
    mc.async_rl.min_groups_for_streaming_train = 1
    trainer = _ShardCheckedTrainer(policy_dp=32)

    def ready_groups_arrive_in_waves(actor: Any) -> None:
        actor._sampler = _WavesSampler(generations=16, waves=[21, 11])

    _run_train_pump(
        mc,
        _make_actor_args(trainer=trainer, grpo_group_multiple=2),
        seed=ready_groups_arrive_in_waves,
    )

    assert trainer.chunk_sizes == [20 * 16, 12 * 16]


@pytest.mark.parametrize("use_dynamic_sampling", [False, True])
def test_windowed_eof_tail_below_group_multiple(
    tmp_path: Path, use_dynamic_sampling: bool
) -> None:
    """An exhausted windowed tail below the group multiple drains cleanly."""
    mc = _actor_master_config(tmp_path, max_num_steps=3, num_prompts_per_step=32)
    mc.grpo.num_generations_per_prompt = 16
    mc.grpo.use_dynamic_sampling = use_dynamic_sampling
    mc.async_rl.min_groups_for_streaming_train = 1
    trainer = _ShardCheckedTrainer(policy_dp=32)
    buffer = _ReadyGroupBuffer(generations=16)
    buffer.add_groups(31)

    def seed_exhausted_tail(actor: Any) -> None:
        actor._buffer = buffer
        actor._sampler = WindowedSampler(buffer, max_staleness_versions=1)
        actor._rollout_exhausted.set()

    actor = _run_train_pump(
        mc,
        _make_actor_args(trainer=trainer, grpo_group_multiple=2),
        seed=seed_exhausted_tail,
    )

    assert trainer.chunk_sizes == [30 * 16]
    assert actor._train_steps == 1
    assert len(buffer) == 1
    # The step before the stranded tail is the last, so it saves the final checkpoint.
    assert trainer.save_calls[-1]["is_final_checkpoint"] is True
    assert _step_dir_names(tmp_path / "checkpoints") == {"step_1"}


# ── save trigger + write path ────────────────────────────────────────────────


class TestSaveTrigger:
    def test_saves_live_gym_counter_and_restores_it(self, tmp_path: Path) -> None:
        mc = _actor_master_config(tmp_path, max_num_steps=1, save_period=1)

        def advance_counter(actor: Any) -> None:
            actor._rollout_manager.set_next_nemo_gym_task_index(123)

        _run_train_pump(mc, _make_actor_args(), seed=advance_counter)
        info = _training_info(tmp_path / "checkpoints", 1)
        assert info["next_nemo_gym_task_index"] == 123

        restored = _ACTOR_CLS(
            mc,
            _make_actor_args(save_state=_get_grpo_save_state(info)),
            SetupTimingMetrics(),
        )
        assert restored._rollout_manager.get_next_nemo_gym_task_index() == 123

    def test_saves_on_period_boundary_and_last_step(self, tmp_path):
        mc = _actor_master_config(tmp_path, max_num_steps=4, save_period=2)
        trainer = _FakeTrainer()

        actor = _run_train_pump(mc, _make_actor_args(trainer=trainer))

        assert actor._train_steps == 4
        ckpt_dir = tmp_path / "checkpoints"
        # Finalized exactly at steps 2 and 4; no tmp_step_* leftovers.
        assert _step_dir_names(ckpt_dir) == {"step_2", "step_4"}

        info_2 = _training_info(ckpt_dir, 2)
        assert info_2["current_step"] == 2
        assert info_2["trainer_version"] == 2
        assert info_2["sampler_dispatch_index"] == -1
        assert info_2["next_nemo_gym_task_index"] == 0
        assert info_2["total_steps"] == 2
        assert info_2["consumed_samples"] == 4  # 2 prompts/step * 2 steps
        # No validation ran, so the default val_reward is dropped.
        assert "val_reward" not in info_2
        # No adaptive loss, so its controller state is None.
        assert info_2["cur_adaptive_ppo_clip_k"] is None

        info_4 = _training_info(ckpt_dir, 4)
        assert info_4["current_step"] == 4
        assert info_4["consumed_samples"] == 8

        # config.yaml is dumped next to training_info.json.
        assert (ckpt_dir / "step_2" / "config.yaml").exists()

        # save_checkpoint was called into the tmp dir with all three paths.
        assert len(trainer.save_calls) == 2
        first = trainer.save_calls[0]
        assert first["weights_path"] == str(
            ckpt_dir / "tmp_step_2" / "policy" / "weights"
        )
        assert first["optimizer_path"] == str(
            ckpt_dir / "tmp_step_2" / "policy" / "optimizer"
        )
        assert first["tokenizer_path"] == str(
            ckpt_dir / "tmp_step_2" / "policy" / "tokenizer"
        )
        assert trainer.save_calls[1]["weights_path"] == str(
            ckpt_dir / "tmp_step_4" / "policy" / "weights"
        )

        # The async writers were waited on before each rename.
        assert trainer.finalize_calls == 2

        # The tmp dirs were finalized: policy/* survive under step_*.
        assert (ckpt_dir / "step_2" / "policy" / "weights").is_dir()
        assert (ckpt_dir / "step_2" / "policy" / "optimizer").is_dir()
        assert (ckpt_dir / "step_4" / "policy" / "tokenizer").is_dir()

    @pytest.mark.parametrize(
        ("mc_kwargs", "expected_steps", "expected_dirs", "expected_events"),
        [
            pytest.param(
                dict(max_num_steps=4, save_period=2),
                4,
                {"step_2", "step_4"},
                [
                    # step 1: freeze the request clocks, then stand down; the
                    # plain wake inside _sync_weights resumes the clocks at its
                    # tail.
                    "suspend_deadlines",
                    "finish_generation",
                    "sync",
                    "resume_deadlines",
                    # step 2: save-bound — no sync; the wake is deferred past the save.
                    "suspend_deadlines",
                    "finish_generation",
                    "offload_before_refit",
                    "save",
                    "offload_after_refit",
                    "wake",
                    "resume_deadlines",
                    # step 3: back to the plain shape.
                    "suspend_deadlines",
                    "finish_generation",
                    "sync",
                    "resume_deadlines",
                    # step 4: save on the last step — no wake; the clocks stay
                    # suspended into teardown.
                    "suspend_deadlines",
                    "finish_generation",
                    "offload_before_refit",
                    "save",
                ],
                id="periodic_saves",
            ),
            pytest.param(
                dict(
                    max_num_steps=4,
                    save_period=100,
                    checkpoint_must_save_by="00:00:00:00",
                ),
                1,
                {"step_1"},
                # The timeout latch fires on step 1: stood-down save, no wake.
                [
                    "suspend_deadlines",
                    "finish_generation",
                    "offload_before_refit",
                    "save",
                ],
                id="timeout_save_exits",
            ),
        ],
    )
    def test_blocking_engine_stays_down_through_saves(
        self, tmp_path, mc_kwargs, expected_steps, expected_dirs, expected_events
    ):
        """Save-bound steps defer the blocking engine's wake past the save.

        periodic_saves: four steps, save_period=2. Non-save steps wake through
        the synchronizer as usual; the step-2 save runs against a stood-down
        engine and a closed gate (offload_before_refit replaces the sync, and
        offload_after_refit + wake follow the save); the step-4 save is on the
        last step, so the wake is skipped and the gate stays closed for
        teardown.

        timeout_save_exits: checkpoint_must_save_by fires the one-shot timeout
        latch on step 1. The save runs stood-down like any deferred save, the
        wake is skipped because the loop is about to exit, and the loop really
        does exit -- pinning that loop_will_exit's timeout arm agrees with the
        loop's actual break.
        """
        mc = _actor_master_config(tmp_path, **mc_kwargs)
        events: list[str] = []
        trainer = _RefitRecordingTrainer(events)
        gen = _FakeGeneration(events)
        synchronizer = _FakeWeightSynchronizer(events)

        actor = _run_train_pump(
            mc,
            _make_actor_args(
                trainer=trainer,
                gen=gen,
                weight_synchronizer=synchronizer,
                rollout_manager=_FakeRolloutManager(events),
            ),
            seed=lambda actor: trainer.set_gate_probe(actor._rollout_permitted.is_set),
        )

        assert actor._train_steps == expected_steps
        assert _step_dir_names(tmp_path / "checkpoints") == expected_dirs
        assert events == expected_events
        # The gate was closed during every save and never reopened after the
        # final one (run()'s teardown cancels the pumps, so nothing hangs).
        assert trainer.gate_open_during_save == [False] * len(expected_dirs)
        assert not actor._rollout_permitted.is_set()

    def test_last_step_saves_off_period_boundary(self, tmp_path):
        mc = _actor_master_config(tmp_path, max_num_steps=3, save_period=2)

        _run_train_pump(mc, _make_actor_args())

        # step 2 (boundary) + step 3 (last step), no step_1.
        assert _step_dir_names(tmp_path / "checkpoints") == {"step_2", "step_3"}

    def test_save_optimizer_false_gates_optimizer_path(self, tmp_path):
        mc = _actor_master_config(
            tmp_path, max_num_steps=2, save_period=2, save_optimizer=False
        )
        trainer = _FakeTrainer()

        _run_train_pump(mc, _make_actor_args(trainer=trainer))

        assert len(trainer.save_calls) == 1
        assert trainer.save_calls[0]["optimizer_path"] is None
        ckpt_dir = tmp_path / "checkpoints"
        assert (ckpt_dir / "step_2" / "policy" / "weights").is_dir()
        assert not (ckpt_dir / "step_2" / "policy" / "optimizer").exists()

    def test_no_save_when_disabled(self, tmp_path):
        mc = _actor_master_config(
            tmp_path, max_num_steps=2, save_period=1, enabled=False
        )
        trainer = _FakeTrainer()

        actor = _run_train_pump(mc, _make_actor_args(trainer=trainer))

        assert actor._train_steps == 2
        assert trainer.save_calls == []
        assert _step_dir_names(tmp_path / "checkpoints") == set()

    @pytest.mark.parametrize("defer_finalize", [False, True])
    def test_timeout_saves_and_stops_training_early(self, tmp_path, defer_finalize):
        # 0-second budget: the first check_save() fires; the pump must save at
        # step 1 (off the period boundary), snapshot rollouts, then stop.
        mc = _actor_master_config(
            tmp_path,
            max_num_steps=4,
            save_period=100,
            checkpoint_must_save_by="00:00:00:00",
            defer_finalize=defer_finalize,
        )
        trainer = _FakeTrainer()
        published_at_snapshot: list[set[str]] = []

        def _seed(actor) -> None:
            async def _save_at_deadline() -> None:
                await asyncio.to_thread(actor._checkpointer.finalize_pending)
                published_at_snapshot.append(_step_dir_names(tmp_path / "checkpoints"))

            actor._rollout_snapshots.save_at_deadline = _save_at_deadline

        actor = _run_train_pump(mc, _make_actor_args(trainer=trainer), seed=_seed)

        assert actor._train_steps == 1
        assert len(trainer.save_calls) == 1
        assert trainer.save_calls[0]["is_final_checkpoint"] is False
        # The deadline snapshot runs once, after step_1 is published.
        assert published_at_snapshot == [{"step_1"}]
        assert _step_dir_names(tmp_path / "checkpoints") == {"step_1"}

    def test_rollout_exhaustion_saves_final_checkpoint(self, tmp_path):
        # A resumed run can exhaust its data before max_num_steps:
        # _clamp_max_num_steps budgets against the full per-epoch batch count,
        # but the restored loader holds only the remaining batches. Once
        # rollout is exhausted and the buffer is drained, every completed step
        # is potentially the last one, so it must save — previously the pump
        # exited right after it with nothing written and exit code 0.
        mc = _actor_master_config(tmp_path, max_num_steps=4, save_period=100)
        trainer = _FakeTrainer()

        async def _main():
            actor = _ACTOR_CLS(
                mc, _make_actor_args(trainer=trainer), SetupTimingMetrics()
            )
            actor._sampler = _ExhaustingSampler(steps=2)
            actor._rollout_exhausted.set()
            with patch("ray.cluster_resources", return_value={"GPU": 0}):
                await actor._train_pump()
            actor._checkpointer.shutdown()
            return actor

        actor = asyncio.run(_main())

        # Stopped short of max_num_steps=4, but the completed steps saved.
        assert actor._train_steps == 2
        assert trainer.save_calls[-1]["is_final_checkpoint"] is True
        assert _step_dir_names(tmp_path / "checkpoints") == {"step_1", "step_2"}

    def test_ft_save_period_triggers_saves(self, tmp_path):
        # checkpointing.ft_save_period ORs into the save trigger like on
        # every other algorithm; silently ignoring it would break crash
        # recovery for users who configured it.
        mc = _actor_master_config(
            tmp_path, max_num_steps=3, save_period=100, ft_save_period=2
        )

        _run_train_pump(mc, _make_actor_args())

        # step_2 from ft_save_period, step_3 from last-step.
        assert _step_dir_names(tmp_path / "checkpoints") == {"step_2", "step_3"}

    def test_deferred_finalize_publishes_after_a_successful_poll(self, tmp_path):
        mc = _actor_master_config(
            tmp_path, max_num_steps=4, save_period=2, defer_finalize=True
        )
        ckpt_dir = tmp_path / "checkpoints"
        # Step 3's poll finds the step-2 writes unfinished; step 4's finds them done.
        trainer = _PollingTrainer([False, True], ckpt_dir)

        _run_train_pump(mc, _make_actor_args(trainer=trainer))

        assert trainer.poll_calls == 2
        assert not trainer.polled_inside_a_train_step
        # step_2 was published by the poll, before the step-4 save started.
        assert trainer.published_at_save == [set(), {"step_2"}]
        # Only the save left pending at exit was finalized blocking.
        assert trainer.finalize_calls == 1
        assert _step_dir_names(ckpt_dir) == {"step_2", "step_4"}
        with open(ckpt_dir / "latest_checkpoint_status.json") as status_file:
            assert json.load(status_file)["last_checkpoint_step"] == 4

    def test_deferred_finalize_blocks_at_the_next_save_if_writes_are_unfinished(
        self, tmp_path
    ):
        mc = _actor_master_config(
            tmp_path, max_num_steps=4, save_period=2, defer_finalize=True
        )
        ckpt_dir = tmp_path / "checkpoints"
        trainer = _PollingTrainer([False, False], ckpt_dir)

        _run_train_pump(mc, _make_actor_args(trainer=trainer))

        assert trainer.poll_calls == 2
        assert not trainer.polled_inside_a_train_step
        # The step-4 save first finalized and published step_2 itself.
        assert trainer.published_at_save == [set(), {"step_2"}]
        assert trainer.finalize_calls == 2
        assert _step_dir_names(ckpt_dir) == {"step_2", "step_4"}

    @staticmethod
    def _run_with_pending_save_and_failing_pump(mc, trainer) -> None:
        async def _main():
            actor = _ACTOR_CLS(
                mc, _make_actor_args(trainer=trainer), SetupTimingMetrics()
            )
            # A step-1 save is still pending when the train pump fails.
            path = actor._checkpointer.init_tmp_checkpoint(1, {}, mc)
            actor._pending_checkpoint = (path, 1)

            async def _failing_train_pump():
                raise RuntimeError("injected train failure")

            actor._train_pump = _failing_train_pump
            await asyncio.wait_for(actor.run(), timeout=60.0)

        with pytest.raises(RuntimeError, match="injected train failure"):
            asyncio.run(_main())

    def test_deferred_finalize_publishes_the_pending_save_when_the_run_fails(
        self, tmp_path
    ):
        mc = _actor_master_config(tmp_path, max_num_steps=0, defer_finalize=True)
        trainer = _FakeTrainer()

        self._run_with_pending_save_and_failing_pump(mc, trainer)

        assert trainer.finalize_calls == 1
        assert _step_dir_names(tmp_path / "checkpoints") == {"step_1"}

    def test_failed_teardown_publish_does_not_mask_the_run_failure(self, tmp_path):
        mc = _actor_master_config(tmp_path, max_num_steps=0, defer_finalize=True)

        # Raises the train failure, not the finalize one.
        self._run_with_pending_save_and_failing_pump(mc, _FailingFinalizeTrainer())

        assert _step_dir_names(tmp_path / "checkpoints") == {"tmp_step_1"}

    def test_pending_save_survives_a_cancel_while_waiting_for_the_lock(self, tmp_path):
        mc = _actor_master_config(tmp_path, max_num_steps=0, defer_finalize=True)
        trainer = _FakeTrainer()

        async def _main():
            actor = _ACTOR_CLS(
                mc, _make_actor_args(trainer=trainer), SetupTimingMetrics()
            )
            path = actor._checkpointer.init_tmp_checkpoint(1, {}, mc)
            actor._pending_checkpoint = (path, 1)
            # Another publication (e.g. a rollout snapshot) holds the lock.
            await actor._rollout_snapshots._save_lock.acquire()
            finish = asyncio.create_task(actor._finish_pending_save(blocking=True))
            while trainer.finalize_calls == 0:
                await asyncio.sleep(0)
            await asyncio.sleep(0.05)  # now parked on the lock
            finish.cancel()
            with pytest.raises(asyncio.CancelledError):
                await finish
            actor._rollout_snapshots._save_lock.release()
            # Still pending, so the teardown publish finds it.
            assert actor._pending_checkpoint == (path, 1)
            await actor._finish_pending_save(blocking=True)
            assert actor._pending_checkpoint is None
            actor._checkpointer.shutdown()

        asyncio.run(_main())

        assert _step_dir_names(tmp_path / "checkpoints") == {"step_1"}

    @pytest.mark.parametrize("defer_finalize", [False, True])
    def test_nothing_is_written_into_the_checkpoint_after_publish_starts(
        self, tmp_path, defer_finalize
    ):
        mc = _actor_master_config(
            tmp_path, max_num_steps=2, save_period=2, defer_finalize=defer_finalize
        )
        at_publish: list[set[str]] = []

        def _files(path) -> set[str]:
            return {
                str(p.relative_to(path)) for p in Path(path).rglob("*") if p.is_file()
            }

        def _seed(actor):
            publish = actor._publish_when_policy_write_done

            async def _record(checkpoint_path, **kwargs):
                at_publish.append(_files(checkpoint_path))
                await publish(checkpoint_path, **kwargs)

            actor._publish_when_policy_write_done = _record

        _run_train_pump(mc, _make_actor_args(trainer=_FakeTrainer()), seed=_seed)

        # The rename waits only for the policy's async write, so every other part
        # must already be on disk when publishing starts.
        assert at_publish == [_files(tmp_path / "checkpoints" / "step_2")]
        assert at_publish[0]
        # A write that lost the race to the rename recreates tmp_step_2/.
        assert _step_dir_names(tmp_path / "checkpoints") == {"step_2"}

    @pytest.mark.parametrize(
        "megatron_cfg",
        [
            None,
            {"enabled": False, "checkpoint": {"async_save": True}},
            {"enabled": True, "checkpoint": {"async_save": False}},
            {"enabled": True},
        ],
        ids=["no-megatron", "megatron-disabled", "sync-save", "no-checkpoint-block"],
    )
    def test_deferred_finalize_requires_megatron_async_save(
        self, tmp_path, megatron_cfg
    ):
        mc = _actor_master_config(tmp_path, defer_finalize=True)
        if megatron_cfg is not None:
            mc.policy["megatron_cfg"] = megatron_cfg

        with pytest.raises(ValueError, match="checkpoint.async_save=true"):
            check_other(mc, entrypoint=EntryPoint.SINGLE_CONTROLLER)

    def test_deferred_finalize_accepts_megatron_async_save(self, tmp_path):
        mc = _actor_master_config(tmp_path, defer_finalize=True)
        mc.policy["megatron_cfg"] = {
            "enabled": True,
            "checkpoint": {"async_save": True},
        }

        check_other(mc, entrypoint=EntryPoint.SINGLE_CONTROLLER)

    def test_deferred_finalize_rejects_rollout_snapshots(self, tmp_path):
        mc = _actor_master_config(
            tmp_path, defer_finalize=True, rollout_checkpoint_attempt_interval_s=30.0
        )
        mc.policy["megatron_cfg"] = {
            "enabled": True,
            "checkpoint": {"async_save": True},
        }

        with pytest.raises(ValueError, match="rollout_checkpointing"):
            check_other(mc, entrypoint=EntryPoint.SINGLE_CONTROLLER)

    @pytest.mark.parametrize("on_trainer_checkpoint", [True, False])
    def test_deferred_finalize_allows_only_deadline_turn_snapshots(
        self, tmp_path, on_trainer_checkpoint
    ):
        """Only a snapshot after each trainer checkpoint needs step_N published early."""
        mc = _actor_master_config(
            tmp_path,
            defer_finalize=True,
            token_capture_enabled=True,
            checkpoint_must_save_by="01:00:00:00",
        )
        mc.env["should_use_nemo_gym"] = True
        mc.policy["megatron_cfg"] = {
            "enabled": True,
            "checkpoint": {"async_save": True},
        }
        mc.rollout_recovery.target_level = RecoveryTargetLevel.TURN
        mc.rollout_checkpointing.snapshot_on_trainer_checkpoint = on_trainer_checkpoint

        if on_trainer_checkpoint:
            with pytest.raises(ValueError, match="snapshot_on_trainer_checkpoint"):
                check_other(mc, entrypoint=EntryPoint.SINGLE_CONTROLLER)
        else:
            check_other(mc, entrypoint=EntryPoint.SINGLE_CONTROLLER)


class TestFinalizerStateRelease:
    def test_evicted_group_releases_pending_finalizer_state(self, tmp_path: Path):
        """Staleness eviction returns only a count; the pump prunes both maps."""
        from nemo_rl.experience.reward_penalties import FinalizedReward

        mc = _actor_master_config(tmp_path, max_num_steps=2, save_period=100)

        def seed(actor) -> None:
            actor._sampler = _EvictOnceSampler()
            # A committed, never-consumed group that the sampler evicts as stale.
            actor._rollout_runtime.finalizer_metrics_by_group["evicted-group"] = {
                "finalize/invalid_row_rate": 0.0
            }
            actor._rollout_runtime.finalizer_rewards_by_group["evicted-group"] = [
                FinalizedReward("evicted-group_g0", "attempt", 1.0, None)
            ]

        actor = _run_train_pump(mc, _make_actor_args(), seed=seed)

        assert actor._train_steps == 2
        assert actor._sampler.evict_calls >= 1
        assert "evicted-group" not in actor._rollout_runtime.finalizer_metrics_by_group
        assert "evicted-group" not in actor._rollout_runtime.finalizer_rewards_by_group


class TestPeriodicRolloutCheckpoint:
    @pytest.mark.parametrize(
        ("train", "dequeue"),
        [(2, 1), (1, 0), (3, 2), (2, 2)],
        ids=["prefetched", "past", "future", "bootstrap"],
    )
    def test_full_checkpoint_only_persists_next_prefetch(
        self, tmp_path, train, dequeue
    ):
        actor = self._actor(tmp_path)
        actor._sampler = QueueRecycleSampler(actor._buffer, max_staleness_versions=8)
        actor._buffer.queue_recycle_enabled = True
        actor._buffer.recycled_prompt_group_ids = set()
        actor._trainer_version = 2
        actor._train_steps = 2
        meta = KVBatchMeta(
            partition_id=_PARTITION_ID,
            task_name=None,
            sample_ids=["owned_g0"],
            sequence_lengths=[1],
            tags=[{"weight_version": 1, GROUP_ID_TAG: "owned"}],
            extra_info={QUEUE_TRAIN_VERSION: train, QUEUE_DEQUEUE_VERSION: dequeue},
        )
        actor._buffer.training_claims = [
            {
                "group_id": "owned",
                "meta": meta,
                "start_weight": 1,
                "end_weight": 1,
                "target_step": None,
            }
        ]
        actor._dp_client.sample_ids = list(meta.sample_ids)
        attach_rollout_checkpointing(actor)
        try:
            save = actor._save_checkpoint(
                {}, is_policy_training_step=True, is_final_checkpoint=False
            )
            if (train, dequeue) == (2, 1):
                asyncio.run(save)
                state = torch.load(
                    tmp_path
                    / "checkpoints"
                    / "step_2"
                    / REPLAY_BUFFER_METADATA_FILENAME,
                    weights_only=False,
                )
                assert [g["group_id"] for g in state["groups"]] == ["owned"]
            else:
                with pytest.raises(RuntimeError, match="owns streamed training rows"):
                    asyncio.run(save)
        finally:
            actor._checkpointer.shutdown()

    def test_release_timeout_retains_unpublished_files_and_stops_checkpointing(
        self, tmp_path: Path
    ) -> None:
        actor = self._actor(tmp_path)
        events = []

        @contextlib.asynccontextmanager
        async def snapshot(_path):
            yield _FakeEnvironmentSnapshot()

        class Capture(CheckpointCapture):
            def persist(self, *, extra_metadata=None) -> None:
                events.append("persist")
                raise TimeoutError("persistence is still running")

            def release(self) -> None:
                events.append("release")
                raise TimeoutError("persistence is still running")

        def capture_checkpoint(checkpoint_dir, *, metadata):
            checkpoint_dir = Path(checkpoint_dir)
            checkpoint_dir.mkdir(parents=True)
            (checkpoint_dir / "pending-write").write_bytes(b"in progress")
            return Capture()

        actor._environment_checkpoint = _FakeEnvironmentCheckpoint(snapshot)
        actor._dp_client.capture_checkpoint = capture_checkpoint
        attach_rollout_checkpointing(actor)
        try:
            with pytest.raises(RuntimeError, match="stopping checkpointing") as error:
                asyncio.run(actor._rollout_snapshots.save_snapshot(force=True))
        finally:
            actor._checkpointer.shutdown()
        assert isinstance(error.value.__cause__, TimeoutError)
        assert events == ["persist", "release"]
        snapshots = tmp_path / "checkpoints" / BOOTSTRAP_DIRNAME / "rollout_snapshots"
        assert len(list(snapshots.glob("tmp_snapshot_*"))) == 1
        assert len(list(snapshots.rglob("pending-write"))) == 1
        assert not list(snapshots.glob("snapshot_*"))

    @pytest.mark.parametrize("multiple_sources", [False, True])
    @pytest.mark.parametrize("failure", [None, "persist", "resume", "publish"])
    def test_deferred_tq_persists_after_resume_and_releases_on_failure(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        failure: str | None,
        multiple_sources: bool,
    ) -> None:
        actor = self._actor(tmp_path)
        events = []
        initial_offsets = {"short": 1, "long": 10} if multiple_sources else {"": 1}
        live_cursors = {
            task: {"cursor": {"offset": offset}}
            for task, offset in initial_offsets.items()
        }
        if multiple_sources:
            actor._dataloader = MultipleDataloaderWrapper(
                expected_num_prompts=2,
                data_config={
                    "custom_dataloader": (
                        "examples.custom_dataloader.custom_dataloader.example_custom_dataloader"
                    )
                },
                dataloaders={
                    task: _FakeDataloader(state=cursor)
                    for task, cursor in live_cursors.items()
                },
                defer_iterator_creation=True,
            )
        else:
            actor._dataloader.state_dict = lambda: live_cursors[""]
        environment_snapshot = _FakeEnvironmentSnapshot()
        cuts = []

        @contextlib.asynccontextmanager
        async def snapshot(_path):
            events.append("pause")
            yield environment_snapshot
            events.append("resume")
            for cursor in live_cursors.values():
                cursor["cursor"]["offset"] += 1
            if failure == "resume":
                raise OSError("resume failed")

        class Capture(CheckpointCapture):
            def persist(self, *, extra_metadata=None) -> None:
                assert events == ["pause", "capture", "resume"]
                with pytest.raises(RuntimeError):
                    cuts[0].require_live()
                events.append("persist")
                if failure == "persist":
                    raise OSError("persist failed")

            def release(self) -> None:
                events.append("release")

        def capture_checkpoint(checkpoint_dir, *, metadata):
            assert events == ["pause"]
            cuts[0].require_live()
            events.append("capture")
            return Capture()

        actor._environment_checkpoint = _FakeEnvironmentCheckpoint(snapshot)
        actor._dp_client.capture_checkpoint = capture_checkpoint
        attach_rollout_checkpointing(actor)
        capture = actor._rollout_snapshots.capture

        async def recording_capture(cut, *args, **kwargs):
            cuts.append(cut)
            return await capture(cut, *args, **kwargs)

        actor._rollout_snapshots.capture = recording_capture
        if failure == "publish":

            async def fail_publish(*args, **kwargs):
                raise OSError("publish failed")

            monkeypatch.setattr(actor._rollout_snapshots, "_publish", fail_publish)
        try:
            if failure is None:
                assert asyncio.run(
                    actor._rollout_snapshots.save_snapshot(force=True)
                ).saved
            else:
                with pytest.raises(OSError, match=f"{failure} failed"):
                    asyncio.run(actor._rollout_snapshots.save_snapshot(force=True))
        finally:
            actor._checkpointer.shutdown()
        assert events.count("release") == 1
        assert events[-1] == "release"
        assert not actor._dp_client.save_calls
        snapshots = tmp_path / "checkpoints" / BOOTSTRAP_DIRNAME / "rollout_snapshots"
        assert not list(snapshots.glob("tmp_snapshot_*"))
        published = list(snapshots.glob("snapshot_*"))
        assert len(published) == int(failure is None)
        if published:
            suffixes = {
                f"_{task}" if multiple_sources else "": offset
                for task, offset in initial_offsets.items()
            }
            assert {
                path.name for path in published[0].glob("train_dataloader*.pt")
            } == {f"train_dataloader{suffix}.pt" for suffix in suffixes}
            for suffix, offset in suffixes.items():
                saved_cursor = torch.load(
                    published[0] / f"train_dataloader{suffix}.pt", weights_only=True
                )
                assert saved_cursor["cursor"]["offset"] == offset

    def test_deferred_snapshot_serializes_recovery_state_after_resume(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        actor = self._actor(tmp_path)
        actor._rollout_runtime.batch_shortfall = {3: 1}
        events = []
        persisted_metadata = []

        @contextlib.asynccontextmanager
        async def snapshot(_path):
            events.append("pause")
            yield _FakeEnvironmentSnapshot()
            events.append("resume")
            actor._rollout_runtime.batch_shortfall[3] = 2

        serialize = snapshots_module._serialize_recovery_state

        def recording_serialize(state):
            events.append("serialize")
            return serialize(state)

        monkeypatch.setattr(
            snapshots_module, "_serialize_recovery_state", recording_serialize
        )

        class Capture(CheckpointCapture):
            def persist(self, *, extra_metadata=None) -> None:
                events.append("persist")
                persisted_metadata.append(extra_metadata)

            def release(self) -> None:
                events.append("release")

        def capture_checkpoint(checkpoint_dir, *, metadata):
            events.append("capture")
            assert "rollout_recovery_payload_sha256" not in metadata
            return Capture()

        actor._environment_checkpoint = _FakeEnvironmentCheckpoint(snapshot)
        actor._dp_client.capture_checkpoint = capture_checkpoint
        attach_rollout_checkpointing(actor)
        try:
            assert asyncio.run(actor._rollout_snapshots.save_snapshot(force=True)).saved
        finally:
            actor._checkpointer.shutdown()

        assert events == [
            "pause",
            "capture",
            "resume",
            "serialize",
            "persist",
            "release",
        ]
        snapshots = tmp_path / "checkpoints" / BOOTSTRAP_DIRNAME / "rollout_snapshots"
        (published,) = snapshots.glob("snapshot_*")
        recovery_path = published / ROLLOUT_RECOVERY_STATE_FILENAME
        state = torch.load(recovery_path, weights_only=True)
        assert state["batch_shortfall"] == {3: 1}
        assert persisted_metadata == [
            {
                "rollout_recovery_schema_version": ROLLOUT_RECOVERY_SCHEMA_VERSION,
                "rollout_recovery_payload_sha256": hashlib.sha256(
                    recovery_path.read_bytes()
                ).hexdigest(),
                "rollout_recovery_group_count": len(state["groups"]),
            }
        ]
        output = capsys.readouterr().out
        assert "data-plane checkpoint captured:" in output
        assert "data-plane checkpoint save started:" not in output

    def test_snapshot_lists_staging_once_and_checks_the_environment_beside_capture(
        self, tmp_path: Path
    ) -> None:
        actor = self._actor(tmp_path)
        listings = []
        list_sample_ids = actor._dp_client.list_sample_ids

        def listing(partition_id: str) -> list[str]:
            listings.append(partition_id)
            if partition_id == _STAGING_PARTITION_ID:
                return ["environment-key"]
            return list_sample_ids(partition_id)

        capture_started = threading.Event()
        environment_checked = threading.Event()
        checked_staging_keys = []

        class EnvironmentSnapshot(_FakeEnvironmentSnapshot):
            async def check_against_cut(self, cut, tq_staging_keys):
                checked_staging_keys.append(tq_staging_keys)
                # Run one after another, the capture would never start.
                assert await asyncio.to_thread(capture_started.wait, 10)
                environment_checked.set()
                return frozenset({"environment-key"})

        @contextlib.asynccontextmanager
        async def snapshot(_path):
            yield EnvironmentSnapshot()

        class Capture(CheckpointCapture):
            token = "capture-1"

            def persist(self, *, extra_metadata=None) -> None:
                pass

            def release(self) -> None:
                pass

        def capture_checkpoint(checkpoint_dir, *, metadata):
            capture_started.set()
            assert environment_checked.wait(timeout=10)
            return Capture()

        actor._dp_client.list_sample_ids = listing
        actor._dp_client.capture_checkpoint = capture_checkpoint
        actor._environment_checkpoint = _FakeEnvironmentCheckpoint(snapshot)
        attach_rollout_checkpointing(actor)
        try:
            assert asyncio.run(actor._rollout_snapshots.save_snapshot(force=True)).saved
        finally:
            actor._checkpointer.shutdown()

        assert listings.count(_STAGING_PARTITION_ID) == 1
        assert checked_staging_keys == [frozenset({"environment-key"})]

    def test_capture_phases_overlap_under_the_barrier(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        actor = self._actor(tmp_path)
        build_started = threading.Event()
        capture_started = threading.Event()
        build_rollout_recovery_state = snapshots_module.build_rollout_recovery_state

        def build(*args, **kwargs):
            build_started.set()
            # Phases run one after another would never reach the capture.
            assert capture_started.wait(timeout=10)
            return build_rollout_recovery_state(*args, **kwargs)

        class Capture(CheckpointCapture):
            token = "capture-1"

            def persist(self, *, extra_metadata=None) -> None:
                pass

            def release(self) -> None:
                pass

        def capture_checkpoint(checkpoint_dir, *, metadata):
            capture_started.set()
            assert build_started.wait(timeout=10)
            return Capture()

        monkeypatch.setattr(snapshots_module, "build_rollout_recovery_state", build)
        actor._dp_client.capture_checkpoint = capture_checkpoint
        try:
            assert asyncio.run(actor._rollout_snapshots.save_snapshot(force=True)).saved
        finally:
            actor._checkpointer.shutdown()

    @pytest.mark.parametrize(
        "phase",
        [
            "validate_replay_inventory",
            "validate_rollout_recovery_inventory",
            "build_rollout_recovery_state",
        ],
    )
    def test_failed_capture_phase_releases_the_captured_view(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, phase: str
    ) -> None:
        actor = self._actor(tmp_path)
        events = []
        captured = threading.Event()

        class Capture(CheckpointCapture):
            token = "capture-1"

            def persist(self, *, extra_metadata=None) -> None:
                events.append("persist")

            def release(self) -> None:
                events.append("release")

        def capture_checkpoint(checkpoint_dir, *, metadata):
            events.append("capture")
            captured.set()
            return Capture()

        def fail_after_capture(*args, **kwargs):
            assert captured.wait(timeout=10)
            raise OSError(f"{phase} failed")

        async def fail_after_capture_async(*args, **kwargs):
            await asyncio.to_thread(fail_after_capture)

        monkeypatch.setattr(
            snapshots_module,
            phase,
            fail_after_capture
            if phase == "build_rollout_recovery_state"
            else fail_after_capture_async,
        )
        actor._dp_client.capture_checkpoint = capture_checkpoint
        try:
            with pytest.raises(OSError, match=f"{phase} failed"):
                asyncio.run(actor._rollout_snapshots.save_snapshot(force=True))
        finally:
            actor._checkpointer.shutdown()

        assert events == ["capture", "release"]
        snapshots = tmp_path / "checkpoints" / BOOTSTRAP_DIRNAME / "rollout_snapshots"
        assert not list(snapshots.glob("tmp_snapshot_*"))
        assert not list(snapshots.glob("snapshot_*"))

    def test_cancelled_capture_with_unconfirmed_release_raises_release_error(
        self, tmp_path: Path
    ) -> None:
        actor = self._actor(tmp_path)
        entered, proceed = threading.Event(), threading.Event()

        class Capture(CheckpointCapture):
            token = "capture-1"

            def persist(self, *, extra_metadata=None) -> None:
                pass

            def release(self) -> None:
                raise OSError("release timed out")

        def capture_checkpoint(checkpoint_dir, *, metadata):
            entered.set()
            assert proceed.wait(timeout=10)
            return Capture()

        actor._dp_client.capture_checkpoint = capture_checkpoint

        async def exercise() -> None:
            task = asyncio.create_task(
                actor._rollout_snapshots.save_snapshot(force=True)
            )
            assert await asyncio.to_thread(entered.wait, 10)
            task.cancel()
            proceed.set()
            with pytest.raises(CheckpointReleaseError, match="capture-1"):
                await task

        try:
            asyncio.run(exercise())
        finally:
            proceed.set()
            actor._checkpointer.shutdown()

    def test_failed_phase_does_not_hide_a_capture_release_error(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        actor = self._actor(tmp_path)
        failed = threading.Event()

        async def fail_inventory(*args, **kwargs):
            failed.set()
            raise OSError("inventory failed")

        def capture_checkpoint(checkpoint_dir, *, metadata):
            assert failed.wait(timeout=10)
            raise CheckpointReleaseError("capture-1 still retained")

        monkeypatch.setattr(
            snapshots_module, "validate_replay_inventory", fail_inventory
        )
        actor._dp_client.capture_checkpoint = capture_checkpoint
        try:
            with pytest.raises(CheckpointReleaseError, match="capture-1"):
                asyncio.run(actor._rollout_snapshots.save_snapshot(force=True))
        finally:
            actor._checkpointer.shutdown()

    def test_cancelled_capture_phases_release_the_captured_view(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        actor = self._actor(tmp_path)
        events = []
        captured = threading.Event()
        proceed = threading.Event()
        build_rollout_recovery_state = snapshots_module.build_rollout_recovery_state

        def build(*args, **kwargs):
            assert proceed.wait(timeout=10)
            return build_rollout_recovery_state(*args, **kwargs)

        class Capture(CheckpointCapture):
            token = "capture-1"

            def persist(self, *, extra_metadata=None) -> None:
                events.append("persist")

            def release(self) -> None:
                events.append("release")

        def capture_checkpoint(checkpoint_dir, *, metadata):
            events.append("capture")
            captured.set()
            return Capture()

        monkeypatch.setattr(snapshots_module, "build_rollout_recovery_state", build)
        actor._dp_client.capture_checkpoint = capture_checkpoint

        async def exercise() -> None:
            task = asyncio.create_task(
                actor._rollout_snapshots.save_snapshot(force=True)
            )
            try:
                assert await asyncio.to_thread(captured.wait, 10)
                # Let the capture phase hand its view back to the loop.
                await asyncio.sleep(0.1)
                task.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await task
            finally:
                proceed.set()
                await asyncio.gather(task, return_exceptions=True)

        try:
            asyncio.run(exercise())
        finally:
            actor._checkpointer.shutdown()

        assert events == ["capture", "release"]

    @pytest.mark.parametrize("anchor_step", [0, 1])
    @pytest.mark.parametrize("claimed", [False, True])
    @pytest.mark.parametrize("step_padding_copy", [False, True])
    def test_forest_snapshot_preserves_buffered_and_training_owned_rows(
        self, tmp_path: Path, anchor_step: int, claimed: bool, step_padding_copy: bool
    ) -> None:
        actor = self._actor(tmp_path)
        actor._master_config.token_capture.forest = ForestConfig(enabled=True)
        actor._master_config.async_rl.sampler = InOrderSamplerConfig(
            max_lookahead_versions=0
        )
        actor._buffer = TQReplayBuffer(
            actor._dp_client,
            _PARTITION_ID,
            pad_value_dict={},
            include_message_violation_fields=False,
        )
        actor._buffer.set_data_plane_checkpoint_barrier(
            actor._data_plane_checkpoint_barrier
        )
        attach_rollout_checkpointing(actor)
        group = _make_forest_group_entry("claimed-group", [2, 1])
        group.update(
            start_weight=anchor_step, end_weight=anchor_step, target_step=anchor_step
        )
        group["meta"].partition_id = _PARTITION_ID
        state = _make_metadata_envelope(
            [group], partition_id=_PARTITION_ID, saved_capacity=4
        )

        async def exercise() -> None:
            if anchor_step:
                actor._train_steps = actor._trainer_version = anchor_step
                await actor._save_checkpoint(
                    {}, is_policy_training_step=True, is_final_checkpoint=False
                )
            await actor._buffer.load_state_dict(
                state,
                max_groups=4,
                expected_partition_id=_PARTITION_ID,
                expected_group_size=2,
                expected_manifest_digest=state["manifest_digest"],
            )
            actor._dp_client.sample_ids = list(group["meta"].sample_ids)
            if step_padding_copy:
                # A streamed step's padding copy; only a snapshot may hold it.
                actor._dp_client.sample_ids.append(
                    f"{group['meta'].sample_ids[0]}_pad0"
                )
            if claimed:
                assert await actor._buffer.claim_for_training([0]) == 1
            assert await actor._rollout_snapshots.save_snapshot(force=True)

        try:
            asyncio.run(exercise())
        finally:
            actor._checkpointer.shutdown()
        anchor = BOOTSTRAP_DIRNAME if anchor_step == 0 else f"step_{anchor_step}"
        snapshot = (
            tmp_path / "checkpoints" / anchor / "rollout_snapshots" / "snapshot_000001"
        )
        manifest = json.loads(
            (snapshot / ROLLOUT_SNAPSHOT_MANIFEST_FILENAME).read_text()
        )
        assert manifest["rolled_back_train_group_count"] == int(claimed)
        # Two pools since dynamic sampling got its own; both empty here.
        assert torch.load(snapshot / "replacement_reserve.pt", weights_only=True) == {
            "replacement": [],
            "filtered": [],
        }
        restored_state = torch.load(
            snapshot / REPLAY_BUFFER_METADATA_FILENAME, weights_only=False
        )
        metadata = json.loads((snapshot / "data_plane" / "metadata.json").read_text())[
            "user_metadata"
        ]
        assert metadata["forest_training"] is True
        assert metadata["forest_execution_row_multiple"] == 1
        restored = TQReplayBuffer(
            actor._dp_client,
            _PARTITION_ID,
            pad_value_dict={},
            include_message_violation_fields=False,
        )
        assert (
            asyncio.run(
                restored.load_state_dict(
                    restored_state,
                    max_groups=4,
                    expected_partition_id=_PARTITION_ID,
                    expected_group_size=2,
                    expected_manifest_digest=metadata["replay_manifest_digest"],
                )
            )
            == 1
        )
        assert restored.meta_list == [group["meta"]]
        assert restored.target_step_list == [anchor_step]
        assert restored.start_weight_list == restored.end_weight_list == [anchor_step]
        assert actor._buffer.training_owned_group_ids() == (
            {"claimed-group"} if claimed else set()
        )

    @pytest.mark.parametrize(
        "config",
        [
            {"snapshot_attempt_interval_s": 0},
            {"interval_s": 1},
            {"keep_latest_k": 0},
            {"max_consecutive_failures": 0},
            {"unknown_option": True},
        ],
    )
    def test_rejects_invalid_periodic_checkpoint_config(self, config):
        with pytest.raises(ValidationError):
            RolloutCheckpointConfig.model_validate(config)

    def _actor(self, tmp_path: Path):
        config = _actor_master_config(
            tmp_path,
            buffer_checkpoint=True,
            rollout_checkpoint_attempt_interval_s=120.0,
            token_capture_enabled=True,
        )
        return _ACTOR_CLS(
            config,
            _make_actor_args(
                bootstrap_identity=bootstrap_compatibility_identity(config)
            ),
            SetupTimingMetrics(),
        )

    def _interval_free_actor(self, tmp_path: Path, timeout=None):
        """An actor snapshotting only on wakeups or the deadline; records ``force``."""
        actor = self._actor(tmp_path)
        actor._master_config.rollout_checkpointing.snapshot_attempt_interval_s = None
        actor._environment_checkpoint = _FakeEnvironmentCheckpoint()
        if timeout is not None:
            actor._timeout = timeout
        attach_rollout_checkpointing(actor)
        forced: list[bool] = []
        attempted = asyncio.Event()

        async def _save(
            *, force: bool = False, staged: bool = False
        ) -> RolloutCheckpointSaveResult:
            forced.append(force)
            attempted.set()
            return RolloutCheckpointSaveResult(saved=True, reason="completed")

        actor._rollout_snapshots.save_snapshot = _save
        return actor, forced, attempted

    @pytest.mark.parametrize(
        "changed_setting", [None, "penalty", "effort", "extras", "inactive"]
    )
    def test_pre_step_snapshot_contains_only_rollout_state(
        self, tmp_path: Path, changed_setting
    ):
        actor = self._actor(tmp_path)
        try:
            actor._sampler.restore_dispatch_index(5)
            actor._rollout_manager.set_next_nemo_gym_task_index(123)
            result = asyncio.run(actor._rollout_snapshots.save_snapshot(force=True))
            assert result.saved
            assert result.reason == "completed"
        finally:
            actor._checkpointer.shutdown()

        snapshot = (
            tmp_path
            / "checkpoints"
            / BOOTSTRAP_DIRNAME
            / "rollout_snapshots"
            / "snapshot_000001"
        )
        assert (snapshot / ROLLOUT_SNAPSHOT_MANIFEST_FILENAME).is_file()
        manifest = json.loads(
            (snapshot / ROLLOUT_SNAPSHOT_MANIFEST_FILENAME).read_text()
        )
        assert manifest["sampler_dispatch_index"] == 5
        assert manifest["next_nemo_gym_task_index"] == 123
        assert (snapshot / "data_plane" / "metadata.json").is_file()
        assert (snapshot / "train_dataloader.pt").is_file()
        assert (snapshot / REPLAY_BUFFER_METADATA_FILENAME).is_file()
        assert (snapshot / ROLLOUT_RECOVERY_STATE_FILENAME).is_file()
        assert not (snapshot / "policy").exists()
        state = torch.load(
            snapshot / ROLLOUT_RECOVERY_STATE_FILENAME, weights_only=True
        )
        assert (
            state["reward_settings"]
            == capture_reward_settings(actor._master_config).to_state()
        )
        actor._resume = ResumeSource(
            path=str(snapshot),
            data_plane_metadata=actor._dp_client.save_calls[-1]["metadata"],
        )
        if changed_setting == "penalty":
            actor._master_config.reward_penalties.penalize_empty_final_answer = True
        elif changed_setting == "effort":
            actor._master_config.env["nemo_gym"] = {
                "effort_levels": {"low_weight": 1, "low_string": "budget"}
            }
        elif changed_setting == "extras":
            actor._master_config.reward_penalties = (
                actor._master_config.reward_penalties.model_validate(
                    {
                        "experiment_note": "resume",
                        "token_ids": {"unwanted": [42], "note": "unused"},
                    }
                )
            )
            actor._master_config.env["nemo_gym"] = {"effort_levels": {"note": "unused"}}
        elif changed_setting == "inactive":
            actor._master_config.env["nemo_gym"] = {
                "effort_levels": {
                    "low_weight": 0,
                    "low_ub": 10,
                    "low_string": "different",
                }
            }
        if changed_setting in ("penalty", "effort"):
            with pytest.raises(ValueError, match="reward settings differ"):
                attach_rollout_checkpointing(actor)
                asyncio.run(
                    actor._rollout_restorer._restore_recovery_ledger(
                        restored_replay_groups=0
                    )
                )
        else:
            asyncio.run(
                actor._rollout_restorer._restore_recovery_ledger(
                    restored_replay_groups=0
                )
            )

    def test_deferred_snapshot_logs_persist_and_release_phases(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        clock_now = [0.0]

        def clock() -> float:
            clock_now[0] += 1e-6
            return clock_now[0]

        actor = self._actor(tmp_path)
        actor._logger = MagicMock()
        events = []

        @contextlib.asynccontextmanager
        async def snapshot(_path):
            yield _FakeEnvironmentSnapshot()

        serialize = snapshots_module._serialize_recovery_state

        def timed_serialize(state):
            payload, _, binding = serialize(state)
            clock_now[0] += 5.0
            return payload, 5.0, binding

        monkeypatch.setattr(
            snapshots_module, "_serialize_recovery_state", timed_serialize
        )

        class Capture(CheckpointCapture):
            def persist(self, *, extra_metadata=None) -> None:
                events.append("persist")
                clock_now[0] += 10.0

            def release(self) -> None:
                events.append("release")
                clock_now[0] += 3.0

        actor._environment_checkpoint = _FakeEnvironmentCheckpoint(snapshot)
        actor._dp_client.capture_checkpoint = lambda checkpoint_dir, *, metadata: (
            Capture()
        )
        attach_rollout_checkpointing(actor)
        try:
            with patch(
                "nemo_rl.algorithms.rollout_checkpointing.snapshots.time.monotonic",
                new=clock,
            ):
                assert asyncio.run(
                    actor._rollout_snapshots.save_snapshot(force=True)
                ).saved
        finally:
            actor._checkpointer.shutdown()

        assert events == ["persist", "release"]
        logged = actor._logger.log_metrics.call_args.args[0]
        assert logged["recovery_state_serialize_seconds"] == 5.0
        # persist excludes the serialization that runs just before the write
        assert logged["tq_persist_seconds"] == pytest.approx(10.0, abs=1e-3)
        assert logged["tq_release_seconds"] == pytest.approx(3.0, abs=1e-3)
        assert logged["tq_save_seconds"] == pytest.approx(
            logged["tq_capture_seconds"] + logged["tq_persist_seconds"]
        )
        # the deferred write happens after the barrier, so it is not part of the hold
        assert logged["exclusive_hold_seconds"] < 1.0

    def test_logs_snapshot_phase_durations(self, tmp_path: Path) -> None:
        actor = self._actor(tmp_path)
        actor._logger = MagicMock()
        wall_time_ns = 1_750_000_000_000_000_000
        try:
            with (
                patch(
                    "nemo_rl.algorithms.single_controller.time.monotonic",
                    new=_SteppingClock(),
                ),
                patch(
                    "nemo_rl.algorithms.single_controller.time.time_ns",
                    return_value=wall_time_ns,
                ),
            ):
                result = asyncio.run(actor._rollout_snapshots.save_snapshot(force=True))
                assert result.saved
        finally:
            actor._checkpointer.shutdown()

        logged = actor._logger.log_metrics.call_args.args[0]
        assert logged["snapshot_sequence"] == 1.0
        assert logged["total_save_seconds"] > 0
        assert 0 <= logged["barrier_wait_seconds"] <= logged["total_save_seconds"]
        assert 0 <= logged["tq_save_seconds"] <= logged["exclusive_hold_seconds"]
        # This backend saves inside the barrier, so serialization is held too.
        held_phases = (
            "replay_inventory_seconds",
            "recovery_state_build_seconds",
            "recovery_state_serialize_seconds",
            "staging_inventory_seconds",
            "tq_capture_seconds",
        )
        assert all(
            0 < logged[phase] <= logged["exclusive_hold_seconds"]
            for phase in held_phases
        )
        assert 0 <= logged["sidecar_save_seconds"] <= logged["total_save_seconds"]
        assert 0 <= logged["snapshot_commit_seconds"] <= logged["total_save_seconds"]
        assert logged["controller_sidecar_bytes"] > 0
        assert logged["snapshot_rows"] == (
            logged["replay_rows"] + logged["staging_rows"]
        )
        assert logged[TELEMETRY_WALL_TIME_METRIC] == 1_750_000_000.0
        assert "sample_index" not in logged
        # The environment keeps no rollout state, so nothing was paused.
        assert "gym_parked_seconds" not in logged
        assert "environment_paused_seconds" not in logged
        assert actor._logger.log_metrics.call_args.kwargs == {
            "step": wall_time_ns,
            "prefix": "timing/rollout_checkpoint",
            "step_metric": TELEMETRY_WALL_TIME_METRIC,
        }

    @pytest.mark.parametrize("interval_s, warns", [(120.0, False), (0.5, True)])
    def test_logs_how_long_the_environment_held_rollout_dispatch(
        self, tmp_path: Path, interval_s: float, warns: bool
    ) -> None:
        """The environment window spans the barrier hold and is flagged past the interval."""
        actor = self._actor(tmp_path)
        actor._logger = MagicMock()
        actor._master_config.rollout_checkpointing.snapshot_attempt_interval_s = (
            interval_s
        )
        environment_snapshot = _FakeEnvironmentSnapshot()

        @contextlib.asynccontextmanager
        async def snapshot(_path):
            yield environment_snapshot

        actor._environment_checkpoint = _FakeEnvironmentCheckpoint(snapshot)
        attach_rollout_checkpointing(actor)
        try:
            with (
                patch(
                    "nemo_rl.algorithms.single_controller.time.monotonic",
                    new=_SteppingClock(),
                ),
                warnings.catch_warnings(record=True) as caught,
            ):
                warnings.simplefilter("always")
                result = asyncio.run(actor._rollout_snapshots.save_snapshot(force=True))
                assert result.saved
        finally:
            actor._checkpointer.shutdown()

        assert len(environment_snapshot.checked_cuts) == 1
        logged = actor._logger.log_metrics.call_args.args[0]
        assert (
            logged["exclusive_hold_seconds"]
            < logged["environment_paused_seconds"]
            < logged["total_save_seconds"]
        )
        parked_warnings = [
            str(warning.message)
            for warning in caught
            if "held new rollout dispatch" in str(warning.message)
        ]
        assert bool(parked_warnings) is warns
        if warns:
            assert "snapshot_attempt_interval_s=0.5s" in parked_warnings[0]

    def test_a_resume_lost_after_gym_committed_keeps_the_snapshot(
        self, tmp_path: Path
    ) -> None:
        """Gym resumes before the snapshot is published; a failed resume does not
        discard a snapshot whose Gym commit and TQ capture both succeeded."""
        actor = self._actor(tmp_path)
        actor._logger = MagicMock()
        gym = FakeGymActor(resume_errors=(ConnectionError("reply lost"),) * 2)
        coordinator = gym_coordinator(gym)

        @contextlib.asynccontextmanager
        async def snapshot(_path):
            async with coordinator.prepared("rollout-1"):
                yield _FakeEnvironmentSnapshot()

        actor._environment_checkpoint = _FakeEnvironmentCheckpoint(snapshot)
        attach_rollout_checkpointing(actor)
        try:
            with pytest.warns(UserWarning, match="resume failed"):
                result = asyncio.run(actor._rollout_snapshots.save_snapshot(force=True))
        finally:
            actor._checkpointer.shutdown()

        assert result == RolloutCheckpointSaveResult(saved=True, reason="completed")
        snapshots = tmp_path / "checkpoints" / BOOTSTRAP_DIRNAME / "rollout_snapshots"
        assert [path.name for path in snapshots.iterdir()] == ["snapshot_000001"]
        assert gym.operations() == ["prepare", "renew", "resume", "resume"]

    @pytest.mark.parametrize("stale_commit_event", [False, True])
    def test_a_train_step_committing_stops_the_gym_phase(
        self, tmp_path: Path, stale_commit_event: bool
    ) -> None:
        """The snapshot would be discarded, so Gym is not kept parked for it.

        Only a step that starts committing during the attempt stops it.
        """
        actor = self._actor(tmp_path)
        actor._logger = MagicMock()
        gym_phase_events: list[str] = []
        gym_parked = asyncio.Event()

        @contextlib.asynccontextmanager
        async def snapshot(_path):
            gym_phase_events.append("park")
            try:
                gym_parked.set()
                await asyncio.Event().wait()  # prepare/commit/drain never finish
                yield _FakeEnvironmentSnapshot()
            finally:
                gym_phase_events.append("resume")

        actor._environment_checkpoint = _FakeEnvironmentCheckpoint(snapshot)
        attach_rollout_checkpointing(actor)

        async def exercise() -> RolloutCheckpointSaveResult:
            if stale_commit_event:
                # A step that committed before this attempt does not stop it.
                actor._rollout_snapshots._optimizer_commit_started.set()
            save = asyncio.create_task(
                actor._rollout_snapshots.save_snapshot(force=True)
            )
            await asyncio.wait_for(gym_parked.wait(), timeout=5.0)
            # Gym stays parked until a step commits during this attempt.
            await asyncio.sleep(0.05)
            assert not save.done()
            assert gym_phase_events == ["park"]
            actor._rollout_snapshots._begin_optimizer_commit()
            return await asyncio.wait_for(save, timeout=5.0)

        try:
            result = asyncio.run(exercise())
        finally:
            actor._checkpointer.shutdown()

        assert result == RolloutCheckpointSaveResult(
            saved=False, reason="trainer_state_changed"
        )
        assert gym_phase_events == ["park", "resume"]
        snapshots = tmp_path / "checkpoints" / BOOTSTRAP_DIRNAME / "rollout_snapshots"
        assert not snapshots.exists() or not any(snapshots.iterdir())

    @pytest.mark.parametrize("gym_coordinated", [True, False])
    def test_pump_warns_once_per_streak_of_discarded_gym_snapshots(
        self, tmp_path: Path, gym_coordinated: bool
    ) -> None:
        actor = self._actor(tmp_path)
        actor._logger = MagicMock()
        actor._master_config.rollout_checkpointing.snapshot_attempt_interval_s = 0.001
        actor._master_config.rollout_checkpointing.max_consecutive_failures = 2
        actor._environment_checkpoint = (
            _FakeEnvironmentCheckpoint()
            if gym_coordinated
            else NoEnvironmentCheckpoint()
        )
        attach_rollout_checkpointing(actor)
        actor._train_steps = 1
        # Two streaks of discards (2, then 3) split by a saved snapshot.
        reasons = [
            "trainer_state_changed",
            "trainer_state_changed",
            "completed",
            "trainer_state_changed",
            "trainer_state_changed",
            "trainer_state_changed",
        ]

        async def _main() -> None:
            done = asyncio.Event()
            calls = 0

            async def _save(
                *, force: bool = False, staged: bool = False
            ) -> RolloutCheckpointSaveResult:
                nonlocal calls
                del force
                reason = reasons[min(calls, len(reasons) - 1)]
                calls += 1
                if calls == len(reasons):
                    done.set()
                return RolloutCheckpointSaveResult(
                    saved=reason == "completed", reason=reason
                )

            actor._rollout_snapshots.save_snapshot = _save
            pump = asyncio.create_task(actor._rollout_snapshots.run())
            await asyncio.wait_for(done.wait(), timeout=5.0)
            pump.cancel()
            await asyncio.gather(pump, return_exceptions=True)

        try:
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                asyncio.run(_main())
        finally:
            actor._checkpointer.shutdown()

        discard_warnings = [
            str(warning.message)
            for warning in caught
            if "turn snapshots in a row were thrown away" in str(warning.message)
        ]
        assert len(discard_warnings) == (2 if gym_coordinated else 0)

    def test_logs_checkpoint_outcome_reason_and_effective_cadence(
        self, tmp_path: Path
    ) -> None:
        actor = self._actor(tmp_path)
        actor._logger = MagicMock()
        try:
            with patch(
                "nemo_rl.algorithms.single_controller.time.monotonic",
                new=_SteppingClock(start=10.0),
            ):
                actor._rollout_snapshots._log_outcome(
                    outcome="completed",
                    reason="completed",
                    attempt_duration_seconds=2.0,
                )
                actor._rollout_snapshots._log_outcome(
                    outcome="skipped",
                    reason="no_data_plane_mutations",
                    attempt_duration_seconds=0.1,
                )
                actor._rollout_snapshots._log_outcome(
                    outcome="completed",
                    reason="completed",
                    attempt_duration_seconds=1.0,
                )
        finally:
            actor._checkpointer.shutdown()

        first, second, third = actor._logger.log_metrics.call_args_list
        outcome_keys = {"completed", "failed", "skipped"}
        reason_keys = {
            "reason_completed",
            "reason_gym_unavailable",
            "reason_invariant_error",
            "reason_io_error",
            "reason_missing_trainer_anchor",
            "reason_no_data_plane_mutations",
            "reason_optimizer_commit_in_progress",
            "reason_shortfall_reconciliation_pending",
            "reason_timeout",
            "reason_trainer_state_changed",
        }
        assert {
            key for key in first.args[0] if key.startswith("reason_")
        } == reason_keys
        assert {
            key for key in second.args[0] if key.startswith("reason_")
        } == reason_keys
        assert {
            key for key in third.args[0] if key.startswith("reason_")
        } == reason_keys
        assert sum(first.args[0][key] for key in reason_keys) == 1.0
        assert sum(second.args[0][key] for key in reason_keys) == 1.0
        assert sum(third.args[0][key] for key in reason_keys) == 1.0
        assert sum(first.args[0][key] for key in outcome_keys) == 1.0
        assert sum(second.args[0][key] for key in outcome_keys) == 1.0
        assert sum(third.args[0][key] for key in outcome_keys) == 1.0
        assert first.args[0]["reason_completed"] == 1.0
        assert first.args[0]["reason_no_data_plane_mutations"] == 0.0
        assert "seconds_since_last_success" not in first.args[0]
        assert second.args[0]["reason_completed"] == 0.0
        assert second.args[0]["reason_no_data_plane_mutations"] == 1.0
        assert second.args[0]["seconds_since_last_success"] == pytest.approx(1.0)
        assert third.args[0]["seconds_since_previous_success"] == pytest.approx(2.0)
        assert "seconds_since_last_success" not in third.args[0]

    def test_logs_restore_phase_total_and_reused_groups(self, tmp_path: Path) -> None:
        actor = self._actor(tmp_path)
        actor._logger = MagicMock()
        actor._resume = ResumeSource(
            rollout_checkpoint_load_metrics={
                "snapshot_resolution_seconds": 0.5,
                "dataloader_load_seconds": 1.0,
                "tq_load_seconds": 2.0,
                "future_restore_phase_seconds": 5.0,
            }
        )
        try:
            attach_rollout_checkpointing(actor)
            actor._rollout_restorer._log_restore_metrics(
                replay_metadata_load_seconds=3.0,
                recovery_prepare_seconds=4.0,
                restored_replay_groups=5,
            )
        finally:
            actor._checkpointer.shutdown()

        logged = actor._logger.log_metrics.call_args.args[0]
        assert logged["total_load_seconds"] == 15.5
        assert logged["groups_complete_restored"] == 5.0
        assert actor._logger.log_metrics.call_args.kwargs["prefix"] == (
            "timing/rollout_recovery"
        )

    def test_logs_raw_and_canonical_rollout_throughput(
        self,
        tmp_path: Path,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        actor = self._actor(tmp_path)
        actor._logger = MagicMock()
        capsys.readouterr()
        snapshots = iter(
            [
                {
                    "committed_groups": 0,
                    "committed_output_tokens": 0,
                    "recovery_siblings_reused": 0,
                    "recovery_siblings_rerun": 0,
                },
                {
                    "committed_groups": 2,
                    "committed_output_tokens": 40,
                    "recovery_siblings_reused": 1,
                    "recovery_siblings_rerun": 3,
                },
            ]
        )
        actor._rollout_manager.telemetry_snapshot = lambda: next(snapshots)
        generation_snapshots = iter(
            [
                {"generation_tokens": {0: [60], 1: [40]}},
                {
                    "generation_tokens": {0: [180], 1: [120]},
                    "inflight_batch_sizes": {0: [2], 1: [1]},
                    "num_pending_samples": {0: [1], 1: [3]},
                    "kv_cache_usage_perc": {0: [0.5], 1: [0.7]},
                    "dynamo_frontend_queued_requests": {0: [5.0], 1: [2.0]},
                    "dynamo_frontend_inflight_requests": {0: [9.0], 1: [1.0]},
                },
            ]
        )
        actor._gen = SimpleNamespace(
            drain_latest_logger_metrics=lambda: next(generation_snapshots)
        )

        async def sample_twice() -> None:
            await actor._log_rollout_throughput_metrics(emit=False)
            actor._admission_gate_wait_seconds = 7.0
            actor._admission_gate_wait_started = 15.0
            actor._buffer.ready_list = [True, False, True]
            actor._rollout_completion_durations_s.extend([2.0, 4.0])
            actor._rollout_queue_wait_durations_s.extend([1.0, 3.0])
            await actor._log_rollout_throughput_metrics()

        try:
            # Keep asyncio and background threads on the real clock.
            with patch(
                "nemo_rl.algorithms.single_controller.time",
                wraps=time,
                monotonic=_SteppingClock(start=10.0, step=10.0),
            ):
                asyncio.run(sample_twice())
        finally:
            actor._checkpointer.shutdown()

        logged = actor._logger.log_metrics.call_args.args[0]
        assert logged["generation_output_tokens_per_second"] == pytest.approx(20.0)
        assert logged["committed_output_tokens_per_second"] == pytest.approx(4.0)
        assert logged["committed_groups_per_second"] == pytest.approx(0.2)
        assert logged["vllm_requests_running"] == 3
        assert logged["vllm_requests_waiting"] == 4
        assert logged["vllm_kv_cache_usage_mean"] == pytest.approx(0.6)
        assert logged["dynamo_frontend_requests_queued"] == 7
        assert logged["dynamo_frontend_requests_inflight"] == 10
        # Each frontend's own counts show which one the calls pile up in.
        assert logged["dynamo_frontend_0_requests_queued"] == 5
        assert logged["dynamo_frontend_1_requests_inflight"] == 1
        assert logged["group_completion_seconds_p50"] == pytest.approx(2.0)
        assert logged["group_completion_seconds_p95"] == pytest.approx(4.0)
        assert logged["group_queue_wait_seconds_p95"] == pytest.approx(3.0)
        assert logged["admission_gate_wait_seconds_total"] == pytest.approx(12.0)
        assert logged["buffer_ready_groups"] == 2
        assert "rollout_throughput_metrics=" not in capsys.readouterr().out

    @pytest.mark.parametrize(
        "second_generation_tokens",
        [
            {0: [90], 1: [150]},
            {0: [150], 2: [50]},
        ],
        ids=["counter-decreased", "worker-set-changed"],
    )
    def test_generation_counter_discontinuity_suppresses_invalid_rate(
        self,
        tmp_path: Path,
        second_generation_tokens: dict[int, list[int]],
    ) -> None:
        actor = self._actor(tmp_path)
        actor._logger = MagicMock()
        actor._rollout_manager.telemetry_snapshot = lambda: {
            "committed_groups": 0,
            "committed_output_tokens": 0,
            "recovery_siblings_reused": 0,
            "recovery_siblings_rerun": 0,
        }
        generation_snapshots = iter(
            [
                {"generation_tokens": {0: [100], 1: [100]}},
                {"generation_tokens": second_generation_tokens},
            ]
        )
        actor._gen = SimpleNamespace(
            drain_latest_logger_metrics=lambda: next(generation_snapshots)
        )

        async def sample_twice() -> None:
            await actor._log_rollout_throughput_metrics(emit=False)
            await actor._log_rollout_throughput_metrics()

        try:
            with patch(
                "nemo_rl.algorithms.single_controller.time.monotonic",
                new=_SteppingClock(start=10.0, step=10.0),
            ):
                asyncio.run(sample_twice())
        finally:
            actor._checkpointer.shutdown()

        logged = actor._logger.log_metrics.call_args.args[0]
        assert logged["generation_counter_discontinuity"] == 1.0
        assert "generation_output_tokens_per_second" not in logged

    def _saved_snapshot(self, actor, tmp_path: Path) -> Path:
        try:
            assert asyncio.run(actor._rollout_snapshots.save_snapshot(force=True))
        finally:
            actor._checkpointer.shutdown()
        return (
            tmp_path
            / "checkpoints"
            / BOOTSTRAP_DIRNAME
            / "rollout_snapshots"
            / "snapshot_000001"
        )

    def test_restore_rejects_capture_disabled_sidecar_under_capture(
        self, tmp_path: Path
    ):
        """A sidecar saved with capture off carries no reward settings to compare."""
        actor = self._actor(tmp_path)
        snapshot = self._saved_snapshot(actor, tmp_path)
        recovery_path = snapshot / ROLLOUT_RECOVERY_STATE_FILENAME
        state = torch.load(recovery_path, weights_only=True)
        state["reward_settings"] = None
        torch.save(state, recovery_path)
        actor._resume = ResumeSource(
            path=str(snapshot),
            data_plane_metadata={
                **actor._dp_client.save_calls[-1]["metadata"],
                "rollout_recovery_payload_sha256": hashlib.sha256(
                    recovery_path.read_bytes()
                ).hexdigest(),
            },
        )
        with pytest.raises(ValueError, match="saved with token capture disabled"):
            attach_rollout_checkpointing(actor)
            asyncio.run(
                actor._rollout_restorer._restore_recovery_ledger(
                    restored_replay_groups=0
                )
            )

    @pytest.mark.parametrize("checkpoint_kind", ["snapshot", "full"])
    def test_snapshot_persists_and_restores_pending_step_state(
        self, tmp_path: Path, checkpoint_kind: str
    ):
        """Only canonical groups' pending statistics are saved; restore keeps them."""
        from nemo_rl.experience.reward_penalties import (
            FinalizedReward,
            RewardLogContext,
        )
        from nemo_rl.experience.rollout_recovery import parse_rollout_recovery_state

        actor = self._actor(tmp_path)
        actor._rollout_runtime.steps_allowed_short = {0}
        actor._rollout_runtime.batch_shortfall = {0: 1}
        claimed_meta = KVBatchMeta(
            partition_id=_PARTITION_ID,
            task_name=None,
            sample_ids=["claimed-group_g0"],
            sequence_lengths=[16],
            tags=[{"weight_version": 0}],
        )
        canonical_group = {
            "meta": claimed_meta,
            "start_weight": 0,
            "end_weight": 0,
            "target_step": 0,
            "group_id": "claimed-group",
        }
        actor._buffer.training_claims = [canonical_group]
        actor._dp_client.sample_ids = list(claimed_meta.sample_ids)
        pending = {"finalize/reward_count": 1.0, "finalize/reward_sum": 2.0}
        actor._rollout_runtime.finalizer_metrics_by_group = {
            "claimed-group": dict(pending),
            "unfinished-group": {"finalize/reward_count": 9.0},
        }
        observations = [
            FinalizedReward(
                "claimed-group_g0",
                "physical-attempt",
                2.0,
                RewardLogContext("agent", '{"answer":"ok"}'),
            )
        ]
        actor._rollout_runtime.finalizer_rewards_by_group = {
            "claimed-group": observations,
            "unfinished-group": [],
        }
        if checkpoint_kind == "snapshot":
            snapshot = self._saved_snapshot(actor, tmp_path)
        else:
            actor._buffer.training_claims = []
            actor._buffer._metadata_state["groups"] = [canonical_group]
            actor._train_steps = 1
            actor._trainer_version = 1
            try:
                asyncio.run(
                    actor._save_checkpoint(
                        {}, is_policy_training_step=True, is_final_checkpoint=False
                    )
                )
            finally:
                actor._checkpointer.shutdown()
            snapshot = tmp_path / "checkpoints" / "step_1"
        state = torch.load(
            snapshot / ROLLOUT_RECOVERY_STATE_FILENAME, weights_only=True
        )
        assert state["steps_allowed_short"] == [0]
        assert state["batch_shortfall"] == {0: 1}
        assert state["finalizer_metrics_by_group"] == {"claimed-group": pending}
        assert parse_rollout_recovery_state(state).finalizer_rewards_by_group == {
            "claimed-group": observations
        }

        actor._rollout_runtime.steps_allowed_short = set()
        actor._rollout_runtime.batch_shortfall = {}
        actor._rollout_runtime.finalizer_metrics_by_group = {}
        actor._rollout_runtime.finalizer_rewards_by_group = {}
        actor._buffer.training_claims = []
        actor._buffer._metadata_state["groups"] = [canonical_group]
        actor._resume = ResumeSource(
            path=str(snapshot),
            data_plane_metadata=actor._dp_client.save_calls[-1]["metadata"],
        )
        attach_rollout_checkpointing(actor)
        asyncio.run(
            actor._rollout_restorer._restore_recovery_ledger(restored_replay_groups=1)
        )
        assert actor._rollout_runtime.finalizer_metrics_by_group == {
            "claimed-group": pending
        }
        assert actor._rollout_runtime.finalizer_rewards_by_group == {
            "claimed-group": observations
        }
        assert actor._rollout_runtime.steps_allowed_short == {0}
        assert actor._rollout_runtime.batch_shortfall == {0: 1}

    def test_snapshot_reindexes_rows_owned_by_active_streamed_step(
        self, tmp_path: Path
    ):
        actor = self._actor(tmp_path)
        actor._logger = MagicMock()
        claimed_meta = KVBatchMeta(
            partition_id=_PARTITION_ID,
            task_name=None,
            sample_ids=["claimed-group_g0"],
            sequence_lengths=[16],
            tags=[{"weight_version": 0, GROUP_ID_TAG: "claimed-group"}],
        )
        actor._buffer.training_claims = [
            {
                "meta": claimed_meta,
                "start_weight": 0,
                "end_weight": 0,
                "target_step": 0,
                "group_id": "claimed-group",
            }
        ]
        actor._dp_client.sample_ids = list(claimed_meta.sample_ids)

        try:
            result = asyncio.run(actor._rollout_snapshots.save_snapshot(force=True))
            assert result.saved
        finally:
            actor._checkpointer.shutdown()

        snapshot = (
            tmp_path
            / "checkpoints"
            / BOOTSTRAP_DIRNAME
            / "rollout_snapshots"
            / "snapshot_000001"
        )
        manifest = json.loads(
            (snapshot / ROLLOUT_SNAPSHOT_MANIFEST_FILENAME).read_text()
        )
        replay_state = torch.load(
            snapshot / REPLAY_BUFFER_METADATA_FILENAME,
            weights_only=False,
        )
        assert manifest["rolled_back_train_group_count"] == 1
        assert [group["group_id"] for group in replay_state["groups"]] == [
            "claimed-group"
        ]
        logged = actor._logger.log_metrics.call_args.args[0]
        assert logged["replay_rows"] == 1.0
        assert logged["snapshot_rows"] == 1.0

    def test_snapshot_skips_optimizer_commit_window(self, tmp_path: Path):
        actor = self._actor(tmp_path)
        actor._rollout_snapshots._optimizer_commit_in_progress = True
        try:
            result = asyncio.run(actor._rollout_snapshots.save_snapshot(force=True))
            assert not result.saved
            assert result.reason == "optimizer_commit_in_progress"
            assert actor._dp_client.save_calls == []
        finally:
            actor._checkpointer.shutdown()

    @pytest.mark.parametrize("when", ["before_attempt", "after_anchor"])
    def test_snapshot_waits_for_selection_shortfall_reconciliation(
        self, tmp_path: Path, when: str
    ) -> None:
        actor = self._actor(tmp_path)
        actor._algo_cfg.num_prompts_per_step = 4
        actor._async_cfg.rollout_failure.min_step_batch_fraction = 0.5
        actor._master_config.async_rl.sampler = ReadyFirstSamplerConfig(
            max_staleness_versions=1
        )
        actor._sampler = ReadyFirstSampler(actor._buffer, max_staleness_versions=1)
        actor._step_assembler._step_assembly = _StepAssembly(0, 0, [])
        attach_rollout_checkpointing(actor)

        def lose() -> None:
            for _ in range(3):
                actor._step_assembler.credit_shortfall(None)
            assert actor._rollout_runtime.batch_shortfall == {0: 3}

        async def exercise() -> None:
            if when == "before_attempt":
                lose()
            else:
                resolve_anchor = actor._rollout_snapshots._resolve_anchor

                async def lose_after_anchor():
                    anchor = await resolve_anchor()
                    lose()
                    return anchor

                actor._rollout_snapshots._resolve_anchor = lose_after_anchor
            skipped = await actor._rollout_snapshots.save_snapshot(force=True)
            assert not skipped.saved
            assert skipped.reason == "shortfall_reconciliation_pending"
            assert actor._dp_client.save_calls == []
            if when == "after_anchor":
                actor._rollout_snapshots._resolve_anchor = resolve_anchor
            async with actor._data_plane_checkpoint_barrier.checkpoint() as cut:
                with pytest.raises(RuntimeError, match="unreconciled selection"):
                    await actor._rollout_snapshots.capture(
                        cut, tmp_path / "unsafe", "rollout_snapshot"
                    )
            credits = actor._step_assembler._step_assembly.selection_credits
            actor._step_assembler._step_assembly.selection_credits = None
            actor._step_assembler._step_assembly.selected_groups = 3
            actor._step_assembler.reconcile_selection_credits(0, credits)
            assert actor._target_groups_for_step(0) == 3
            assert actor._target_groups_for_step(1) == 2
            saved = await actor._rollout_snapshots.save_snapshot(force=True)
            assert saved.saved

        try:
            asyncio.run(exercise())
            paths = list(tmp_path.rglob(ROLLOUT_RECOVERY_STATE_FILENAME))
            assert len(paths) == 1
            state = torch.load(paths[0], weights_only=True)
            assert state["batch_shortfall"] == {0: 1, 1: 2}
        finally:
            actor._checkpointer.shutdown()

    def test_snapshot_reports_no_new_mutations(self, tmp_path: Path) -> None:
        actor = self._actor(tmp_path)
        actor._rollout_snapshots._last_snapshot_mutation_version = (
            actor._data_plane_checkpoint_barrier.mutation_version
        )
        try:
            result = asyncio.run(actor._rollout_snapshots.save_snapshot())
        finally:
            actor._checkpointer.shutdown()

        assert not result.saved
        assert result.reason == "no_data_plane_mutations"
        assert actor._dp_client.save_calls == []

    def test_periodic_pump_wakes_early_for_a_new_trainer_checkpoint(
        self, tmp_path: Path
    ):
        """A turn trainer checkpoint needs a Gym snapshot soon, not an interval later."""
        actor = self._actor(tmp_path)
        actor._master_config.rollout_checkpointing.snapshot_attempt_interval_s = 3600.0
        actor._train_steps = 1

        async def _main() -> None:
            attempted = asyncio.Event()

            async def _save(*, force: bool = False, staged: bool = False) -> Any:
                del force
                attempted.set()
                return SimpleNamespace(saved=False, reason="no_data_plane_mutations")

            actor._rollout_snapshots.save_snapshot = _save
            pump = asyncio.create_task(actor._rollout_snapshots.run())
            await asyncio.sleep(0)
            actor._rollout_snapshots._wakeup.set()
            try:
                await asyncio.wait_for(attempted.wait(), timeout=1.0)
            finally:
                pump.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await pump
            assert not actor._rollout_snapshots._wakeup.is_set()

        try:
            asyncio.run(_main())
        finally:
            actor._checkpointer.shutdown()

    @pytest.mark.parametrize("on_trainer_checkpoint", [True, False])
    def test_pump_without_an_interval_waits_for_a_trainer_checkpoint(
        self, tmp_path: Path, on_trainer_checkpoint: bool
    ):
        actor, forced, attempted = self._interval_free_actor(tmp_path)
        actor._master_config.rollout_checkpointing.snapshot_on_trainer_checkpoint = (
            on_trainer_checkpoint
        )
        actor._train_steps = 1

        async def _main() -> None:
            pump = asyncio.create_task(actor._rollout_snapshots.run())
            try:
                await asyncio.sleep(0.05)
                assert forced == []
                actor._rollout_snapshots.trainer_checkpoint_published(1)
                if on_trainer_checkpoint:
                    await asyncio.wait_for(attempted.wait(), timeout=1.0)
                else:
                    await asyncio.sleep(0.05)
            finally:
                pump.cancel()
                await asyncio.gather(pump, return_exceptions=True)

        try:
            asyncio.run(_main())
        finally:
            actor._checkpointer.shutdown()

        assert forced == ([False] if on_trainer_checkpoint else [])

    def test_pump_without_an_interval_snapshots_at_a_pre_step_deadline(
        self, tmp_path: Path
    ):
        actor, forced, _ = self._interval_free_actor(
            tmp_path, timeout=TimeoutChecker(timeout="00:00:00:00")
        )
        try:
            asyncio.run(asyncio.wait_for(actor._rollout_snapshots.run(), timeout=5.0))
        finally:
            actor._checkpointer.shutdown()

        assert forced == [True]
        assert actor._rollout_snapshots.stop_requested

    def test_pump_without_an_interval_ignores_a_deadline_wait_after_step_one(
        self, tmp_path: Path
    ):
        """Past step 0 the train pump owns the deadline, so a stale wait saves nothing."""
        actor, forced, _ = self._interval_free_actor(tmp_path)

        async def _main() -> None:
            # Timed for a deadline 1s away, then step 1 finishes first.
            with patch.object(
                actor._rollout_snapshots,
                "_seconds_until_next_attempt",
                return_value=0.01,
            ):
                actor._train_steps = 1
                pump = asyncio.create_task(actor._rollout_snapshots.run())
                await asyncio.sleep(0.1)
                pump.cancel()
                await asyncio.gather(pump, return_exceptions=True)

        try:
            asyncio.run(_main())
        finally:
            actor._checkpointer.shutdown()

        assert forced == []

    @pytest.mark.parametrize(
        ("holds_rollout_state", "outcome", "expected"),
        [
            (False, "completed", "no attempt"),
            (True, "completed", "saved"),
            (True, "skipped", "warns"),
            (True, OSError("storage unavailable"), "warns"),
            (True, RuntimeError("broken checkpoint invariant"), "raises"),
        ],
        ids=["no-environment-state", "saved", "skipped", "io-error", "invariant"],
    )
    def test_deadline_snapshot(
        self, tmp_path: Path, holds_rollout_state, outcome, expected
    ):
        actor = self._actor(tmp_path)
        actor._logger = MagicMock()
        actor._environment_checkpoint = (
            _FakeEnvironmentCheckpoint()
            if holds_rollout_state
            else NoEnvironmentCheckpoint()
        )
        attach_rollout_checkpointing(actor)
        actor._train_steps = 1
        actor._rollout_snapshots._wakeup.set()
        forced: list[bool] = []

        async def _save(
            *, force: bool = False, staged: bool = False
        ) -> RolloutCheckpointSaveResult:
            forced.append(force)
            if isinstance(outcome, Exception):
                raise outcome
            if outcome == "skipped":
                return RolloutCheckpointSaveResult(
                    saved=False, reason="optimizer_commit_in_progress"
                )
            return RolloutCheckpointSaveResult(saved=True, reason="completed")

        actor._rollout_snapshots.save_snapshot = _save
        try:
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                if expected == "raises":
                    with pytest.raises(RuntimeError, match="broken checkpoint"):
                        asyncio.run(actor._rollout_snapshots.save_at_deadline())
                else:
                    asyncio.run(actor._rollout_snapshots.save_at_deadline())
        finally:
            actor._checkpointer.shutdown()

        deadline_warnings = [
            w for w in caught if "checkpoint deadline" in str(w.message)
        ]
        if expected == "no attempt":
            assert forced == []
            return
        assert forced == [True]
        assert not actor._rollout_snapshots._wakeup.is_set()
        assert bool(deadline_warnings) is (expected == "warns")

    def _staged_actor(self, tmp_path: Path, on_environment_save=lambda: None):
        """An actor at step 1 whose environment save runs ``on_environment_save``."""
        actor = self._actor(tmp_path)
        actor._logger = MagicMock()

        @contextlib.asynccontextmanager
        async def snapshot(_path):
            on_environment_save()
            yield _FakeEnvironmentSnapshot()

        actor._environment_checkpoint = _FakeEnvironmentCheckpoint(snapshot)
        attach_rollout_checkpointing(actor)
        actor._train_steps = actor._trainer_version = 1
        return actor

    def test_a_staged_snapshot_overlaps_the_policy_write_then_moves_into_step_n(
        self, tmp_path: Path
    ):
        checkpoints = tmp_path / "checkpoints"
        write_landed = threading.Event()
        published_at_environment_save: list[bool] = []

        def environment_save() -> None:
            published_at_environment_save.append((checkpoints / "step_1").exists())
            write_landed.set()

        actor = self._staged_actor(tmp_path, environment_save)
        # A staged snapshot a killed run left behind.
        (checkpoints / "tmp_rollout_snapshot_step_0").mkdir(parents=True)
        (checkpoints / "tmp_step_1").mkdir()
        # step_1's policy write lands only once the environment has been saved.
        actor._checkpointer.begin_finalization(
            checkpoints / "tmp_step_1", wait_fn=lambda: write_landed.wait(5.0)
        )
        try:
            result = asyncio.run(
                actor._rollout_snapshots.save_snapshot(force=True, staged=True)
            )
        finally:
            actor._checkpointer.shutdown()

        assert result.saved
        assert published_at_environment_save == [False]
        snapshot = checkpoints / "step_1" / "rollout_snapshots" / "snapshot_000001"
        assert (snapshot / ROLLOUT_SNAPSHOT_MANIFEST_FILENAME).is_file()
        assert list(checkpoints.glob("tmp_rollout_snapshot_step_*")) == []
        logged = actor._logger.log_metrics.call_args.args[0]
        assert logged["trainer_publish_wait_seconds"] >= 0.0

    def test_a_staged_snapshot_without_a_published_step_n_is_dropped(
        self, tmp_path: Path
    ):
        """A failed or missing policy write publishes no step_N; nothing is left."""
        actor = self._staged_actor(tmp_path)
        try:
            result = asyncio.run(
                actor._rollout_snapshots.save_snapshot(force=True, staged=True)
            )
        finally:
            actor._checkpointer.shutdown()

        assert not result.saved
        assert result.reason == "missing_trainer_anchor"
        checkpoints = tmp_path / "checkpoints"
        assert not (checkpoints / "step_1").exists()
        assert list(checkpoints.glob("tmp_rollout_snapshot_step_*")) == []

    @staticmethod
    def _record_releases(actor) -> list[list[Path]]:
        """Record the snapshot directories each environment release keeps."""
        released: list[list[Path]] = []

        async def release(snapshot_dirs) -> None:
            released.append(list(snapshot_dirs))

        actor._environment_checkpoint.release = release
        return released

    def test_a_published_snapshot_releases_the_environment_keeping_it(
        self, tmp_path: Path
    ):
        """The release comes after the publish, so the new snapshot is kept."""
        checkpoints = tmp_path / "checkpoints"
        actor = self._staged_actor(tmp_path)
        released = self._record_releases(actor)
        (checkpoints / "tmp_step_1").mkdir(parents=True)
        actor._checkpointer.begin_finalization(checkpoints / "tmp_step_1")
        try:
            result = asyncio.run(
                actor._rollout_snapshots.save_snapshot(force=True, staged=True)
            )
        finally:
            actor._checkpointer.shutdown()

        assert result.saved
        assert released == [
            [checkpoints / "step_1" / "rollout_snapshots" / "snapshot_000001"]
        ]

    def test_a_skipped_snapshot_does_not_release_the_environment(self, tmp_path: Path):
        actor = self._staged_actor(tmp_path)
        released = self._record_releases(actor)
        try:
            result = asyncio.run(
                actor._rollout_snapshots.save_snapshot(force=True, staged=True)
            )
        finally:
            actor._checkpointer.shutdown()

        assert not result.saved
        assert released == []

    def test_the_end_of_run_release_keeps_every_published_snapshot(
        self, tmp_path: Path
    ):
        checkpoints = tmp_path / "checkpoints"
        actor = self._staged_actor(tmp_path)
        released = self._record_releases(actor)
        published = [
            checkpoints / "step_1" / "rollout_snapshots" / "snapshot_000002",
            checkpoints / "step_2" / "rollout_snapshots" / "snapshot_000001",
        ]
        for path in published:
            path.mkdir(parents=True)

        asyncio.run(actor._rollout_snapshots.release_environment_state())

        assert released == [published]

    def test_a_release_that_cannot_list_the_snapshots_warns_and_skips(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ):
        """Releasing with an incomplete kept list would delete restorable state."""
        actor = self._staged_actor(tmp_path)
        released = self._record_releases(actor)

        def unlistable(checkpoint_dir: Path) -> list[Path]:
            raise OSError(f"cannot list {checkpoint_dir}")

        monkeypatch.setattr(snapshots_module, "published_snapshot_dirs", unlistable)

        with pytest.warns(UserWarning, match="Skipping the environment release"):
            asyncio.run(actor._rollout_snapshots.release_environment_state())
        assert released == []

    def test_a_backend_without_rollout_state_is_not_released(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ):
        """Every run releases at its end; one without such a backend lists nothing."""
        actor = self._actor(tmp_path)
        actor._environment_checkpoint = NoEnvironmentCheckpoint()
        attach_rollout_checkpointing(actor)
        listed: list[Path] = []
        monkeypatch.setattr(snapshots_module, "published_snapshot_dirs", listed.append)

        asyncio.run(actor._rollout_snapshots.release_environment_state())

        assert listed == []

    def test_a_release_still_deleting_holds_up_the_next_snapshot_only(
        self, tmp_path: Path
    ):
        """A trainer checkpoint takes the save lock while the environment deletes."""
        actor = self._staged_actor(tmp_path)
        events: list[str] = []

        async def exercise() -> None:
            deleted = asyncio.Event()

            async def wait_released() -> None:
                events.append("snapshot waits for the deletes")
                await deleted.wait()

            actor._environment_checkpoint.wait_released = wait_released
            snapshot = asyncio.create_task(
                actor._rollout_snapshots.save_snapshot(force=True)
            )
            await asyncio.sleep(0)
            async with asyncio.timeout(5):
                async with actor._rollout_snapshots.trainer_checkpoint():
                    events.append("trainer checkpoint")
            deleted.set()
            await snapshot

        try:
            asyncio.run(exercise())
        finally:
            actor._checkpointer.shutdown()

        assert events == ["snapshot waits for the deletes", "trainer checkpoint"]

    def test_the_end_of_run_release_waits_for_its_deletes(self, tmp_path: Path):
        actor = self._staged_actor(tmp_path)
        released = self._record_releases(actor)
        events: list[str] = []

        async def wait_released() -> None:
            events.append(f"waited after {len(released)} release")

        actor._environment_checkpoint.wait_released = wait_released

        asyncio.run(actor._rollout_snapshots.release_environment_state())

        assert events == ["waited after 1 release"]

    @pytest.mark.parametrize(
        ("prefix_cuts_enabled", "restore_level", "expect_save"),
        [
            (True, RecoveryTargetLevel.PREFIX, True),
            (False, RecoveryTargetLevel.PREFIX, False),
            (True, RecoveryTargetLevel.TURN, False),
        ],
    )
    def test_unchanged_data_plane_still_cuts_a_decoding_prefix(
        self,
        tmp_path: Path,
        prefix_cuts_enabled: bool,
        restore_level: RecoveryTargetLevel,
        expect_save: bool,
    ) -> None:
        """Decoding grows a recoverable prefix without mutating the data plane."""

        class _SaveStarted(Exception):
            pass

        actor = self._actor(tmp_path)
        snapshots = actor._rollout_snapshots
        # Only the cadence check reads the target; the rest of this actor is
        # built for sibling recovery.
        actor._master_config.rollout_recovery.target_level = (
            RecoveryTargetLevel.PREFIX
            if prefix_cuts_enabled
            else RecoveryTargetLevel.SIBLING
        )
        ledger = actor._rollout_recovery_ledger

        async def dispatch() -> None:
            async with actor._data_plane_checkpoint_barrier.mutation() as cut:
                ledger.reserve_group(
                    cut,
                    group_id="g7",
                    admission_id="batch-7",
                    prompt_id="7",
                    prompt_payload={"idx": 7, "message_log": []},
                    expected_generations=2,
                    target_step=0,
                    start_weight_version=0,
                    restore_level=restore_level,
                    admitted=True,
                )
                ledger.mark_group_dispatched(
                    cut, "g7", environment_instance_id="tools/replica-0"
                )

        asyncio.run(dispatch())
        snapshots._last_snapshot_mutation_version = (
            actor._data_plane_checkpoint_barrier.mutation_version
        )
        result = None
        try:
            with patch.object(
                actor._checkpointer, "finalize_pending", side_effect=_SaveStarted
            ):
                try:
                    result = asyncio.run(snapshots.save_snapshot())
                except _SaveStarted:
                    pass
        finally:
            actor._checkpointer.shutdown()

        if expect_save:
            assert result is None
        else:
            assert result is not None
            assert result.reason == "no_data_plane_mutations"

    def test_periodic_pump_reports_each_consecutive_failure(
        self,
        tmp_path: Path,
        capsys: pytest.CaptureFixture[str],
    ):
        actor = self._actor(tmp_path)
        actor._master_config.rollout_checkpointing.snapshot_attempt_interval_s = 0.001
        actor._train_steps = 1

        async def _main() -> None:
            two_failures = asyncio.Event()
            calls = 0

            async def _failing_save(
                *, force: bool = False, staged: bool = False
            ) -> bool:
                nonlocal calls
                del force
                calls += 1
                if calls == 2:
                    two_failures.set()
                raise OSError("storage unavailable")

            actor._rollout_snapshots.save_snapshot = _failing_save
            pump = asyncio.create_task(actor._rollout_snapshots.run())
            await asyncio.wait_for(two_failures.wait(), timeout=1.0)
            pump.cancel()
            await asyncio.gather(pump, return_exceptions=True)

        try:
            asyncio.run(_main())
        finally:
            actor._checkpointer.shutdown()

        output = capsys.readouterr().out
        assert output.count("Periodic rollout checkpoint failed") == 2
        assert "consecutive_failures=1" in output
        assert "consecutive_failures=2" in output

    def test_periodic_pump_aborts_after_repeated_failures(
        self,
        tmp_path: Path,
        capsys: pytest.CaptureFixture[str],
    ):
        actor = self._actor(tmp_path)
        actor._master_config.rollout_checkpointing.snapshot_attempt_interval_s = 0.001
        actor._master_config.rollout_checkpointing.max_consecutive_failures = 2
        actor._train_steps = 1

        async def _main() -> None:
            async def _failing_save(
                *, force: bool = False, staged: bool = False
            ) -> bool:
                del force
                raise OSError("storage unavailable")

            actor._rollout_snapshots.save_snapshot = _failing_save
            with pytest.raises(
                RuntimeError,
                match="periodic rollout checkpoint failed 2 consecutive times",
            ):
                await asyncio.wait_for(
                    actor._rollout_snapshots.run(),
                    timeout=1.0,
                )

        try:
            asyncio.run(_main())
        finally:
            actor._checkpointer.shutdown()

        output = capsys.readouterr().out
        assert output.count("Periodic rollout checkpoint failed") == 2

    @pytest.mark.parametrize(
        "error",
        [
            GymCheckpointNotReady({"tools/replica-0": {"agent": ("rollout-1",)}}),
            GymCheckpointOperationError(
                "prepare", {"tools/replica-0": TimeoutError("no reply")}
            ),
        ],
        ids=["not-ready", "unanswered"],
    )
    def test_periodic_pump_retries_a_gym_checkpoint_that_could_not_run(
        self,
        tmp_path: Path,
        capsys: pytest.CaptureFixture[str],
        error: Exception,
    ):
        actor = self._actor(tmp_path)
        actor._logger = MagicMock()
        actor._master_config.rollout_checkpointing.snapshot_attempt_interval_s = 0.001
        actor._train_steps = 1
        actor._environment_checkpoint = gym_environment_checkpoint(
            gym_coordinator(FakeGymActor()), manager=actor._rollout_manager
        )
        attach_rollout_checkpointing(actor)

        async def _main() -> None:
            two_failures = asyncio.Event()
            calls = 0

            async def _failing_save(
                *, force: bool = False, staged: bool = False
            ) -> bool:
                nonlocal calls
                del force
                calls += 1
                if calls == 2:
                    two_failures.set()
                raise error

            actor._rollout_snapshots.save_snapshot = _failing_save
            pump = asyncio.create_task(actor._rollout_snapshots.run())
            await asyncio.wait_for(two_failures.wait(), timeout=1.0)
            pump.cancel()
            await asyncio.gather(pump, return_exceptions=True)

        try:
            asyncio.run(_main())
        finally:
            actor._checkpointer.shutdown()

        output = capsys.readouterr().out
        assert "retaining the previous committed snapshot" in output
        assert "consecutive_failures=2" in output
        logged = actor._logger.log_metrics.call_args.args[0]
        assert logged["reason_gym_unavailable"] == 1.0

    def test_periodic_pump_does_not_retry_a_broken_gym_reply(self, tmp_path: Path):
        actor = self._actor(tmp_path)
        actor._logger = MagicMock()
        actor._master_config.rollout_checkpointing.snapshot_attempt_interval_s = 0.001
        actor._train_steps = 1
        actor._environment_checkpoint = gym_environment_checkpoint(
            gym_coordinator(FakeGymActor()), manager=actor._rollout_manager
        )
        attach_rollout_checkpointing(actor)
        calls = 0

        async def _main() -> None:
            async def _failing_save(
                *, force: bool = False, staged: bool = False
            ) -> bool:
                nonlocal calls
                del force
                calls += 1
                raise GymCheckpointOperationError(
                    "commit",
                    {"tools/replica-0": RuntimeError("unexpected participant set")},
                )

            actor._rollout_snapshots.save_snapshot = _failing_save
            with pytest.raises(GymCheckpointOperationError, match="participant set"):
                await asyncio.wait_for(
                    actor._rollout_snapshots.run(),
                    timeout=1.0,
                )

        try:
            asyncio.run(_main())
        finally:
            actor._checkpointer.shutdown()

        assert calls == 1
        logged = actor._logger.log_metrics.call_args.args[0]
        assert logged["reason_invariant_error"] == 1.0

    def test_periodic_pump_does_not_retry_invariant_failure(self, tmp_path: Path):
        actor = self._actor(tmp_path)
        actor._logger = MagicMock()
        actor._master_config.rollout_checkpointing.snapshot_attempt_interval_s = 0.001
        calls = 0

        async def _main() -> None:
            async def _failing_save(
                *, force: bool = False, staged: bool = False
            ) -> bool:
                nonlocal calls
                del force
                calls += 1
                raise RuntimeError("broken checkpoint invariant")

            actor._rollout_snapshots.save_snapshot = _failing_save
            with pytest.raises(RuntimeError, match="broken checkpoint invariant"):
                await asyncio.wait_for(
                    actor._rollout_snapshots.run(),
                    timeout=1.0,
                )

        try:
            asyncio.run(_main())
        finally:
            actor._checkpointer.shutdown()

        assert calls == 1
        logged = actor._logger.log_metrics.call_args.args[0]
        assert logged["failed"] == 1.0
        assert logged["reason_invariant_error"] == 1.0


class TestDataPlaneCheckpoint:
    @pytest.mark.parametrize("failure", [None, "persist", "release", "cancel"])
    def test_trainer_persists_retained_tq_after_barrier_before_publication(
        self, tmp_path: Path, failure: str | None
    ) -> None:
        actor = _ACTOR_CLS(
            _actor_master_config(tmp_path, buffer_checkpoint=True),
            _make_actor_args(),
            SetupTimingMetrics(),
        )
        actor._train_steps = actor._trainer_version = 1
        live_cursor = {"cursor": {"offset": 1}}
        actor._dataloader.state_dict = lambda: live_cursor
        entered = threading.Event()
        proceed = threading.Event()
        events = []
        cuts = []
        original_capture = actor._rollout_snapshots.capture

        async def capture(cut, *args, **kwargs):
            cuts.append(cut)
            return await original_capture(cut, *args, **kwargs)

        actor._rollout_snapshots.capture = capture

        class Capture(CheckpointCapture):
            def persist(self, *, extra_metadata=None) -> None:
                with pytest.raises(RuntimeError):
                    cuts[0].require_live()
                events.append("persist")
                entered.set()
                assert proceed.wait(timeout=10)
                events.append("persist_settled")
                if failure == "persist":
                    raise OSError("persist failed")

            def release(self) -> None:
                assert events[-1] == "persist_settled"
                events.append("release")
                if failure == "release":
                    raise OSError("release failed")

        def capture_checkpoint(checkpoint_dir, *, metadata):
            cuts[0].require_live()
            events.append("capture")
            return Capture()

        @contextlib.asynccontextmanager
        async def unexpected_environment_snapshot(_path):
            raise AssertionError("trainer checkpoints must not snapshot Gym")
            yield  # pragma: no cover

        actor._dp_client.capture_checkpoint = capture_checkpoint
        actor._environment_checkpoint = _FakeEnvironmentCheckpoint(
            unexpected_environment_snapshot
        )
        actor._rollout_snapshots._environment_checkpoint = actor._environment_checkpoint

        async def exercise() -> None:
            task = asyncio.create_task(
                actor._save_checkpoint(
                    {}, is_policy_training_step=True, is_final_checkpoint=False
                )
            )
            try:
                assert await asyncio.to_thread(entered.wait, 10)
                assert not actor._trainer.save_calls
                assert not (tmp_path / "checkpoints" / "step_1").exists()

                async def mutate() -> None:
                    async with actor._data_plane_checkpoint_barrier.mutation():
                        live_cursor["cursor"]["offset"] = 2

                await asyncio.wait_for(mutate(), timeout=5)
                if failure == "cancel":
                    task.cancel()
                    await asyncio.sleep(0)
                    assert not task.done()
                    assert "release" not in events
                proceed.set()
                if failure == "cancel":
                    with pytest.raises(asyncio.CancelledError):
                        await task
                elif failure is not None:
                    with pytest.raises(OSError, match=f"{failure} failed"):
                        await task
                else:
                    await task
                await asyncio.to_thread(actor._checkpointer.finalize_pending)
            finally:
                proceed.set()
                await asyncio.gather(task, return_exceptions=True)

        try:
            asyncio.run(exercise())
        finally:
            actor._checkpointer.shutdown()
        assert events == ["capture", "persist", "persist_settled", "release"]
        assert not actor._dp_client.save_calls
        published = tmp_path / "checkpoints" / "step_1"
        assert published.exists() == (failure is None)
        assert len(actor._trainer.save_calls) == int(failure is None)
        if failure is None:
            assert torch.load(published / "train_dataloader.pt", weights_only=True) == {
                "cursor": {"offset": 1}
            }

    def test_trainer_deferred_save_binds_recovery_hash_in_persisted_metadata(
        self, tmp_path: Path
    ) -> None:
        mc = _actor_master_config(
            tmp_path,
            max_num_steps=1,
            save_period=1,
            buffer_checkpoint=True,
            data_plane_checkpoint=True,
        )
        sample_ids = ["g0-0", "g0-1"]
        dp_client = _FakeDPClient(sample_ids=sample_ids)
        replay_metadata = {
            "schema_version": REPLAY_BUFFER_METADATA_SCHEMA_VERSION,
            "storage": REPLAY_BUFFER_METADATA_STORAGE,
            "partition_id": _PARTITION_ID,
            "saved_capacity": 4,
            "manifest_digest": "digest-1",
            "groups": [
                {
                    "meta": KVBatchMeta(
                        partition_id=_PARTITION_ID,
                        task_name="train",
                        sample_ids=sample_ids,
                        fields=["input_ids"],
                        sequence_lengths=[16, 16],
                        tags=[
                            {"weight_version": 0, GROUP_ID_TAG: "g0"},
                            {"weight_version": 0, GROUP_ID_TAG: "g0"},
                        ],
                    ),
                    "start_weight": 0,
                    "end_weight": 0,
                    "target_step": None,
                    "group_id": "g0",
                }
            ],
        }
        events: list[str] = []

        class Capture(CheckpointCapture):
            def __init__(self, checkpoint_dir, metadata):
                self.checkpoint_dir = Path(checkpoint_dir)
                self.metadata = metadata

            def persist(self, *, extra_metadata=None) -> None:
                events.append("persist")
                self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
                (self.checkpoint_dir / "metadata.json").write_text(
                    json.dumps(
                        {
                            "storage_saved": True,
                            "user_metadata": {
                                **self.metadata,
                                **(extra_metadata or {}),
                            },
                        }
                    )
                )

            def release(self) -> None:
                events.append("release")

        def capture_checkpoint(checkpoint_dir, *, metadata):
            events.append("capture")
            assert "rollout_recovery_payload_sha256" not in metadata
            return Capture(checkpoint_dir, metadata)

        dp_client.capture_checkpoint = capture_checkpoint
        _run_train_pump(
            mc,
            _make_actor_args(
                dp_client=dp_client,
                tq_buffer=_FakeTQBuffer(metadata_state=replay_metadata),
            ),
        )

        assert events == ["capture", "persist", "release"]
        assert not dp_client.save_calls
        step_dir = tmp_path / "checkpoints" / "step_1"
        recovery_path = step_dir / ROLLOUT_RECOVERY_STATE_FILENAME
        assert recovery_path.is_file()
        user_metadata = json.loads(
            (step_dir / "data_plane" / "metadata.json").read_text()
        )["user_metadata"]
        assert user_metadata["rollout_recovery_payload_sha256"] == (
            hashlib.sha256(recovery_path.read_bytes()).hexdigest()
        )

    def test_trainer_native_fallback_stays_inside_barrier(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        actor = _ACTOR_CLS(
            _actor_master_config(tmp_path),
            _make_actor_args(),
            SetupTimingMetrics(),
        )
        actor._train_steps = actor._trainer_version = 1
        cuts = []
        original_capture = actor._rollout_snapshots.capture
        original_save = actor._dp_client.save_checkpoint

        async def capture(cut, *args, **kwargs):
            cuts.append(cut)
            captured = await original_capture(cut, *args, **kwargs)
            assert captured.data_plane is None
            return captured

        def save_checkpoint(*args, **kwargs):
            cuts[0].require_live()
            return original_save(*args, **kwargs)

        actor._rollout_snapshots.capture = capture
        actor._dp_client.save_checkpoint = save_checkpoint
        try:
            asyncio.run(
                actor._save_checkpoint(
                    {}, is_policy_training_step=True, is_final_checkpoint=False
                )
            )
        finally:
            actor._checkpointer.shutdown()
        assert len(actor._dp_client.save_calls) == 1
        assert (tmp_path / "checkpoints" / "step_1").exists()
        output = capsys.readouterr().out
        assert output.count("data-plane checkpoint save started:") == 1
        assert "data-plane checkpoint captured:" not in output

    @pytest.mark.nemo_gym
    @pytest.mark.parametrize(
        "damage",
        [
            None,
            "missing_key",
            "missing_selection",
            "mode",
            "schema",
            "failed_without_row",
            "obsolete_empty",
        ],
    )
    def test_forest_recovery_validates_before_staging_cleanup(
        self, tmp_path: Path, damage: str | None
    ) -> None:
        ledger = _forest_sealed_ledger()
        keys = sorted(ledger.expected_staging_keys()) + ["orphan"]
        from nemo_rl.experience.reward_penalties import CaptureRewardSettings
        from nemo_rl.experience.rollout_recovery import build_rollout_recovery_state

        config = _actor_master_config(tmp_path, token_capture_enabled=True)
        state = build_rollout_recovery_state(
            ledger,
            batch_shortfall={},
            steps_allowed_short=set(),
            sampler_stamps_target_steps=True,
            reward_settings=CaptureRewardSettings.from_configs(
                config.reward_penalties, None, None
            ),
        )
        attempt = state["groups"][0]["siblings"][0]["attempts"][0]
        if damage == "missing_selection":
            attempt["logical_selection"] = None
            attempt["staging_keys"] = []
        if damage == "obsolete_empty":
            state = {"schema_version": 3, "groups": []}
        recovery_path = tmp_path / ROLLOUT_RECOVERY_STATE_FILENAME
        torch.save(state, recovery_path)
        if damage == "missing_key":
            keys.pop(0)
        if damage == "failed_without_row":
            keys.remove(f"{attempt['receipt']['capture_key']}/failed")
        dp = _StagingInventoryDPClient(keys, partition_id=_STAGING_PARTITION_ID)
        actor = _ACTOR_CLS(
            config,
            _make_actor_args(
                dp_client=dp,
                last_checkpoint_path=str(tmp_path),
                data_plane_checkpoint_metadata={
                    "forest_training": True,
                    "forest_execution_row_multiple": 1,
                    "rollout_recovery_schema_version": (
                        ROLLOUT_RECOVERY_SCHEMA_VERSION + 1
                        if damage == "schema"
                        else 3
                        if damage == "obsolete_empty"
                        else ROLLOUT_RECOVERY_SCHEMA_VERSION
                    ),
                    "rollout_recovery_payload_sha256": hashlib.sha256(
                        recovery_path.read_bytes()
                    ).hexdigest(),
                    "rollout_recovery_group_count": len(state["groups"]),
                },
            ),
            SetupTimingMetrics(),
        )
        actor._master_config.token_capture.forest = (
            ForestConfig(enabled=True) if damage != "mode" else ForestConfigDisabled()
        )
        actor._dataloader = SimpleNamespace(dataset={7: {"idx": 7}})
        attach_rollout_checkpointing(actor)
        try:
            if damage not in {None, "failed_without_row"}:
                expected_error = {
                    "missing_key": "staging rows missing from live TQ state",
                    "missing_selection": "sealed receipt staging manifest mismatch",
                    "mode": "forest_training mismatch: saved=True, current=False",
                    "schema": "rollout recovery schema mismatch",
                    "obsolete_empty": "checkpoint has schema 3",
                }[damage]
                with pytest.raises((ValueError, RuntimeError), match=expected_error):
                    asyncio.run(
                        actor._rollout_restorer._restore_recovery_ledger(
                            restored_replay_groups=0
                        )
                    )
                assert dp.clear_calls == []
            else:
                asyncio.run(
                    actor._rollout_restorer._restore_recovery_ledger(
                        restored_replay_groups=0
                    )
                )
                assert dp.clear_calls == [(["orphan"], _STAGING_PARTITION_ID)]
                restored = actor._rollout_recovery_ledger.get_group("g7")
                assert (
                    restored.siblings[0].current_attempt.logical_selection is not None
                )
                assert restored.siblings[1].current_attempt.status.value == "abandoned"
                assert restored.prompt_payload == {"idx": 7}
        finally:
            actor._checkpointer.shutdown()

    @pytest.mark.parametrize("forest_training", [False, True])
    def test_metadata_uses_explicit_snapshot_identity(self, tmp_path, forest_training):
        mc = _actor_master_config(
            tmp_path,
            max_num_steps=1,
            data_plane_checkpoint=True,
        )
        save_state = _initial_grpo_save_state()
        save_state.current_step = 3
        save_state.trainer_version = 7
        save_state.current_epoch = 2
        dp_client = _FakeDPClient()
        mc.token_capture.forest = (
            ForestConfig(enabled=True) if forest_training else ForestConfigDisabled()
        )

        actor = _ACTOR_CLS(
            mc,
            _make_actor_args(save_state=save_state, dp_client=dp_client),
            SetupTimingMetrics(),
        )
        # The helper receives one explicit identity instead of reading
        # mutable controller fields after checkpoint I/O has started.
        actor._trainer_version = 11
        actor._current_epoch = 5
        try:
            metadata = actor._rollout_snapshots._data_plane_checkpoint_metadata(
                train_steps=3,
                trainer_version=7,
                current_epoch=2,
            )
        finally:
            actor._checkpointer.shutdown()

        assert metadata["single_controller_train_steps"] == 3
        assert metadata["single_controller_trainer_version"] == 7
        assert metadata["single_controller_epoch"] == 2
        assert metadata["loss_normalization"] == "global_token_mean"
        assert metadata["forest_training"] is forest_training
        assert metadata["forest_execution_row_multiple"] == (
            1 if forest_training else None
        )

    def test_saves_authoritative_tq_state_and_metadata_only_replay_index(
        self, tmp_path
    ):
        mc = _actor_master_config(
            tmp_path,
            max_num_steps=1,
            save_period=1,
            buffer_checkpoint=True,
            data_plane_checkpoint=True,
        )
        sample_ids = ["g0-0", "g0-1"]
        dp_client = _FakeDPClient(sample_ids=sample_ids)
        replay_metadata = {
            "schema_version": REPLAY_BUFFER_METADATA_SCHEMA_VERSION,
            "storage": REPLAY_BUFFER_METADATA_STORAGE,
            "partition_id": _PARTITION_ID,
            "saved_capacity": 4,
            "manifest_digest": "digest-1",
            "groups": [
                {
                    "meta": KVBatchMeta(
                        partition_id=_PARTITION_ID,
                        task_name="train",
                        sample_ids=sample_ids,
                        fields=["input_ids"],
                        sequence_lengths=[16, 16],
                        tags=[
                            {"weight_version": 0, GROUP_ID_TAG: "g0"},
                            {"weight_version": 0, GROUP_ID_TAG: "g0"},
                        ],
                    ),
                    "start_weight": 0,
                    "end_weight": 0,
                    "target_step": None,
                    "group_id": "g0",
                }
            ],
        }
        buffer = _FakeTQBuffer(metadata_state=replay_metadata)

        _run_train_pump(
            mc,
            _make_actor_args(dp_client=dp_client, tq_buffer=buffer),
        )

        assert len(dp_client.save_calls) == 1
        save_call = dp_client.save_calls[0]
        assert save_call["checkpoint_dir"] == str(
            tmp_path / "checkpoints" / "tmp_step_1" / "data_plane"
        )
        expected_metadata = _data_plane_checkpoint_metadata(
            step=1,
            trainer_version=1,
            sampler_name="windowed",
            group_count=1,
        )
        assert {
            key: save_call["metadata"][key] for key in expected_metadata
        } == expected_metadata
        assert save_call["metadata"]["rollout_recovery_schema_version"] == (
            ROLLOUT_RECOVERY_SCHEMA_VERSION
        )
        assert save_call["metadata"]["rollout_recovery_group_count"] == 0
        step_dir = tmp_path / "checkpoints" / "step_1"
        assert (step_dir / "data_plane" / "metadata.json").is_file()
        assert (
            torch.load(step_dir / REPLAY_BUFFER_METADATA_FILENAME, weights_only=False)
            == replay_metadata
        )
        assert not (step_dir / "replay_buffer.pt").exists()
        recovery_path = step_dir / ROLLOUT_RECOVERY_STATE_FILENAME
        assert recovery_path.is_file()
        recovery_state = torch.load(recovery_path, weights_only=False)
        assert recovery_state["batch_shortfall"] == {}
        assert recovery_state["sampler_stamps_target_steps"] is False
        assert (
            hashlib.sha256(recovery_path.read_bytes()).hexdigest()
            == (save_call["metadata"]["rollout_recovery_payload_sha256"])
        )
        assert buffer.metadata_state_dict_calls == [4]

    @pytest.mark.parametrize(
        ("actual_sample_ids", "error_fragment"),
        [
            (["g0-0"], r"missing=\['g0-1'\]"),
            (
                ["g0-0", "g0-1", "orphan-0"],
                r"unexpected=\['orphan-0'\]",
            ),
            # Step padding copies belong only in rollout snapshots.
            (
                ["g0-0", "g0-1", "g0-0_pad0"],
                r"unexpected=\['g0-0_pad0'\]",
            ),
        ],
    )
    def test_tq_save_rejects_inventory_mismatch(
        self, tmp_path, actual_sample_ids, error_fragment
    ):
        mc = _actor_master_config(
            tmp_path,
            max_num_steps=1,
            save_period=1,
            buffer_checkpoint=True,
            data_plane_checkpoint=True,
        )
        sample_ids = ["g0-0", "g0-1"]
        replay_metadata = {
            "schema_version": REPLAY_BUFFER_METADATA_SCHEMA_VERSION,
            "storage": REPLAY_BUFFER_METADATA_STORAGE,
            "partition_id": _PARTITION_ID,
            "saved_capacity": 4,
            "manifest_digest": "digest-1",
            "groups": [
                {
                    "meta": KVBatchMeta(
                        partition_id=_PARTITION_ID,
                        task_name="train",
                        sample_ids=sample_ids,
                        fields=["input_ids"],
                        sequence_lengths=[16, 16],
                        tags=[
                            {"weight_version": 0, GROUP_ID_TAG: "g0"},
                            {"weight_version": 0, GROUP_ID_TAG: "g0"},
                        ],
                    ),
                    "start_weight": 0,
                    "end_weight": 0,
                    "target_step": None,
                    "group_id": "g0",
                }
            ],
        }

        with pytest.raises(RuntimeError, match=error_fragment):
            _run_train_pump(
                mc,
                _make_actor_args(
                    dp_client=_FakeDPClient(sample_ids=actual_sample_ids),
                    tq_buffer=_FakeTQBuffer(metadata_state=replay_metadata),
                ),
            )

        assert not (tmp_path / "checkpoints" / "step_1").exists()

    def test_rollout_recovery_inventory_rejects_missing_staging_rows(self):
        dp_client = _StagingInventoryDPClient([], partition_id=_STAGING)

        with pytest.raises(RuntimeError, match=r"missing=\['sealed-key'\]"):
            _validate_staging(dp_client, replay_metadata=None, clear_unreferenced=False)

    def test_rollout_recovery_inventory_merges_routes_and_clears_orphans(self):
        route_key = "canonical-route-key"
        route_plan = encode_route_plan(
            RouteAssemblyPlan(
                schema_version=ROUTE_PLAN_SCHEMA_VERSION,
                staging_partition=_STAGING,
                spans=(),
                cleanup_staging_keys=(route_key,),
                expected_token_length=0,
            )
        )
        replay_metadata = {
            "groups": [
                {
                    "meta": KVBatchMeta(
                        partition_id=_PARTITION_ID,
                        task_name="train",
                        sample_ids=["canonical-sample"],
                        tags=[{ROUTE_PLAN_TAG: route_plan}],
                    )
                }
            ]
        }
        dp_client = _StagingInventoryDPClient(
            ["sealed-key", route_key, "orphan-key"], partition_id=_STAGING
        )

        referenced = _validate_staging(
            dp_client, replay_metadata=replay_metadata, clear_unreferenced=True
        )

        assert referenced == 2
        assert dp_client.clear_calls == [(["orphan-key"], _STAGING)]
        assert sorted(dp_client.sample_ids) == [route_key, "sealed-key"]

    def test_rollout_recovery_inventory_preserves_gym_manifest_staging_keys(self):
        dp_client = _StagingInventoryDPClient(
            ["sealed-key", "gym-owned-key", "orphan-key"], partition_id=_STAGING
        )

        referenced = _validate_staging(
            dp_client,
            replay_metadata=None,
            clear_unreferenced=True,
            additional_expected_staging_keys={"gym-owned-key"},
        )

        assert referenced == 2
        assert dp_client.clear_calls == [(["orphan-key"], _STAGING)]
        assert sorted(dp_client.sample_ids) == ["gym-owned-key", "sealed-key"]

    def test_rollout_recovery_inventory_rejects_missing_gym_staging_key(self):
        dp_client = _StagingInventoryDPClient(["sealed-key"], partition_id=_STAGING)

        with pytest.raises(RuntimeError, match="staging rows missing"):
            _validate_staging(
                dp_client,
                replay_metadata=None,
                clear_unreferenced=True,
                additional_expected_staging_keys={"missing-gym-key"},
            )

        assert dp_client.clear_calls == []
        assert dp_client.sample_ids == ["sealed-key"]

    def test_gated_sampler_writes_authoritative_tq_checkpoint(self, tmp_path):
        mc = _actor_master_config(
            tmp_path,
            max_num_steps=1,
            save_period=1,
            buffer_checkpoint=False,
            data_plane_checkpoint=True,
        )
        dp_client = _FakeDPClient()
        buffer = _FakeTQBuffer()

        _run_train_pump(
            mc,
            _make_actor_args(dp_client=dp_client, tq_buffer=buffer),
        )

        assert dp_client.save_calls[0]["metadata"]["mode"] == "authoritative"
        step_dir = tmp_path / "checkpoints" / "step_1"
        assert (step_dir / REPLAY_BUFFER_METADATA_FILENAME).exists()
        assert not (step_dir / "replay_buffer.pt").exists()
        assert buffer.metadata_state_dict_calls == [4]

    def test_tq_save_failure_aborts_checkpoint(self, tmp_path):
        mc = _actor_master_config(
            tmp_path,
            max_num_steps=1,
            save_period=1,
            data_plane_checkpoint=True,
        )
        dp_client = _FakeDPClient(save_error=RuntimeError("injected TQ failure"))

        with pytest.raises(RuntimeError, match="injected TQ failure"):
            _run_train_pump(mc, _make_actor_args(dp_client=dp_client))

        assert not (tmp_path / "checkpoints" / "step_1").exists()

    def test_consumed_clear_waits_for_tq_save(self, tmp_path):
        mc = _actor_master_config(
            tmp_path,
            max_num_steps=1,
            save_period=1,
            data_plane_checkpoint=True,
        )
        dp_client = _BlockingDPClient()

        async def _main() -> None:
            actor = _ACTOR_CLS(
                mc, _make_actor_args(dp_client=dp_client), SetupTimingMetrics()
            )
            actor._train_steps = 1
            actor._trainer_version = 1
            save_task = asyncio.create_task(
                actor._save_checkpoint(
                    {"loss": 1.0},
                    is_policy_training_step=True,
                    is_final_checkpoint=False,
                )
            )
            started = await asyncio.to_thread(dp_client.save_started.wait, 30.0)
            assert started

            async def _clear() -> None:
                async with actor._data_plane_checkpoint_barrier.mutation() as cut:
                    await actor._cleanup_consumed_metas_unlocked(
                        cut, [_consumed_meta("sample-0")]
                    )

            clear_task = asyncio.create_task(_clear())
            await asyncio.sleep(0)
            assert dp_client.clear_calls == []

            dp_client.release_save.set()
            await save_task
            await clear_task
            actor._checkpointer.shutdown()

        asyncio.run(_main())
        assert dp_client.clear_calls == [(["sample-0"], _PARTITION_ID)]

    def test_consumed_clear_does_not_block_actor_event_loop(self, tmp_path):
        mc = _actor_master_config(tmp_path, max_num_steps=1, save_period=1)
        dp_client = _FakeDPClient()

        async def _main() -> int:
            actor = _ACTOR_CLS(
                mc, _make_actor_args(dp_client=dp_client), SetupTimingMetrics()
            )
            event_loop_thread_id = threading.get_ident()
            async with actor._data_plane_checkpoint_barrier.mutation() as cut:
                await actor._cleanup_consumed_metas_unlocked(
                    cut, [_consumed_meta("sample-0")]
                )
            actor._checkpointer.shutdown()
            return event_loop_thread_id

        event_loop_thread_id = asyncio.run(_main())
        assert dp_client.clear_thread_ids
        assert dp_client.clear_thread_ids[0] != event_loop_thread_id


# ── async-save finalization ──────────────────────────────────────────────────


class TestAsyncSaveFinalization:
    def test_missing_sidecar_before_finalization_falls_back_to_previous_step(
        self, tmp_path
    ):
        """A failed sidecar write leaves tmp_step_N invisible to resume lookup."""

        mc = _actor_master_config(tmp_path, max_num_steps=2, save_period=1)
        checkpoint_dir = tmp_path / "checkpoints"
        previous = checkpoint_dir / "step_1"
        previous.mkdir(parents=True)
        incomplete = checkpoint_dir / "tmp_step_2"
        (incomplete / "data_plane").mkdir(parents=True)
        # Model the cut after native TQ save but before rollout_recovery.pt is
        # written and begin_finalization renames the bundle.
        assert not (incomplete / ROLLOUT_RECOVERY_STATE_FILENAME).exists()

        checkpointer = CheckpointManager(mc.checkpointing)
        try:
            assert checkpointer.get_latest_checkpoint_path() == str(previous)
        finally:
            checkpointer.shutdown()

    def test_rename_deferred_until_async_writes_finish(self, tmp_path):
        mc = _actor_master_config(tmp_path, max_num_steps=2, save_period=2)
        trainer = _GatedFinalizeTrainer()

        actor = _run_train_pump(mc, _make_actor_args(trainer=trainer), flush=False)

        # The async writer hasn't finished: the checkpoint must still be a
        # tmp dir, invisible to resume lookups.
        ckpt_dir = tmp_path / "checkpoints"
        assert (ckpt_dir / "tmp_step_2").is_dir()
        assert not (ckpt_dir / "step_2").exists()

        trainer.release.set()
        actor._checkpointer.shutdown()

        assert (ckpt_dir / "step_2").is_dir()
        assert not (ckpt_dir / "tmp_step_2").exists()
        assert trainer.finalize_calls == 1

    def test_failed_background_finalization_raises_at_next_save(self, tmp_path):
        # The step-2 checkpoint's background finalization fails; the failure
        # must surface at the step-4 save's finalize_pending, not vanish.
        mc = _actor_master_config(tmp_path, max_num_steps=4, save_period=2)
        trainer = _FailingFinalizeTrainer()

        with pytest.raises(RuntimeError, match="finalization failed"):
            _run_train_pump(mc, _make_actor_args(trainer=trainer), flush=False)

    def test_failed_background_finalization_raises_at_shutdown(self, tmp_path):
        # Companion to the test above for the *last* save: nothing after it
        # calls finalize_pending, so the only thing that can surface the
        # failure is run()'s exit path, which goes through shutdown().
        mc = _actor_master_config(tmp_path, max_num_steps=2, save_period=2)
        trainer = _FailingFinalizeTrainer()

        actor = _run_train_pump(mc, _make_actor_args(trainer=trainer), flush=False)

        # The rename never happened: the checkpoint is still a tmp dir.
        ckpt_dir = tmp_path / "checkpoints"
        assert (ckpt_dir / "tmp_step_2").is_dir()
        assert not (ckpt_dir / "step_2").exists()

        with pytest.raises(RuntimeError, match="finalization failed"):
            actor._checkpointer.shutdown()


# ── PPO save ordering ────────────────────────────────────────────────────────


class _OrderRecordingPolicy:
    """Policy stand-in logging the residency calls _save_checkpoint drives."""

    def __init__(self, calls: list[str]) -> None:
        self.calls = calls

    def offload_to_cpu(self) -> None:
        self.calls.append("policy.offload_to_cpu")

    def prepare_for_training(self) -> None:
        self.calls.append("policy.prepare_for_training")

    def save_checkpoint(self, **kwargs: Any) -> None:
        self.save_kwargs = kwargs
        self.calls.append("policy.save_checkpoint")

    def finalize_async_save(self) -> None:
        pass


class _OrderRecordingCritic:
    """Critic stand-in sharing the policy's call log."""

    def __init__(self, calls: list[str]) -> None:
        self.calls = calls
        self._keep_resident = False

    def prepare_for_training(self) -> None:
        self.calls.append(
            "critic.prepare_for_training:resident"
            if self._keep_resident
            else "critic.prepare_for_training"
        )

    def save_checkpoint(self, **kwargs: Any) -> None:
        self.save_kwargs = kwargs
        self.calls.append("critic.save_checkpoint")

    def finish_training(self) -> None:
        self.calls.append(
            "critic.finish_training:resident"
            if self._keep_resident
            else "critic.finish_training"
        )


def _ppo_save_actor(tmp_path: Path, calls: list[str]):
    """Bare actor carrying only what _save_checkpoint reads."""
    actor = object.__new__(_ACTOR_CLS)
    actor._rollout_runtime = RolloutRuntimeState()
    checkpoint_path = tmp_path / "tmp_step_1"
    checkpoint_path.mkdir(parents=True, exist_ok=True)

    actor._data_plane_checkpoint_barrier = DataPlaneCheckpointBarrier()
    attach_rollout_checkpointing(actor)
    actor._save_state = SimpleNamespace()
    actor._rollout_manager = _FakeRolloutManager()
    actor._train_steps = 1
    actor._trainer_version = 1
    actor._current_epoch = 0
    actor._consumed_samples = 0
    actor._total_valid_tokens = 0
    actor._rollout_runtime.replacement_reserve = []
    actor._rollout_runtime.filtered_reserve = []
    actor._rollout_runtime.finalizer_metrics_by_group = {}
    actor._rollout_runtime.finalizer_rewards_by_group = {}
    actor._async_cfg = SimpleNamespace(
        sampler=SimpleNamespace(name="in_order"),
        max_buffered_rollouts=4,
    )
    actor._sampler = _FakeSampler()
    actor._master_config = SimpleNamespace(
        checkpointing=CheckpointingConfig.model_construct(
            metric_name=None, save_data_plane=False
        ),
        data_plane={},
    )
    actor._dataloader = SimpleNamespace(state_dict=lambda: {})
    actor._buffer = SimpleNamespace(state_dict=AsyncMock(return_value={}))
    actor._checkpointer = MagicMock()
    actor._checkpointer.save_optimizer = True
    actor._checkpointer.init_tmp_checkpoint.return_value = str(checkpoint_path)
    actor._environment_checkpoint = NoEnvironmentCheckpoint()
    attach_rollout_checkpointing(actor)
    actor._is_ppo = True
    actor._loss_fn = object()
    actor._value_dedicated = False
    actor._trainer = _OrderRecordingPolicy(calls)
    actor._value = _OrderRecordingCritic(calls)
    return actor


class TestPPOSaveOrder:
    def test_dedicated_models_save_without_migration(self, tmp_path, monkeypatch):
        monkeypatch.setattr(
            "nemo_rl.algorithms.single_controller._write_latest_checkpoint_status",
            lambda *args, **kwargs: None,
        )
        calls: list[str] = []
        actor = _ppo_save_actor(tmp_path, calls)
        actor._value_dedicated = True
        actor._value._keep_resident = True

        asyncio.run(
            actor._save_checkpoint(
                {}, is_policy_training_step=True, is_final_checkpoint=True
            )
        )

        assert calls == [
            "critic.prepare_for_training:resident",
            "critic.save_checkpoint",
            "critic.finish_training:resident",
            "policy.save_checkpoint",
        ]

    def test_failed_dedicated_critic_save_does_not_start_cleanup(self, tmp_path):
        calls: list[str] = []
        actor = _ppo_save_actor(tmp_path, calls)
        actor._value_dedicated = True
        actor._value._keep_resident = True
        actor._value.save_checkpoint = MagicMock(
            side_effect=RuntimeError("critic save failed")
        )

        with pytest.raises(RuntimeError, match="critic save failed"):
            asyncio.run(
                actor._save_checkpoint(
                    {}, is_policy_training_step=True, is_final_checkpoint=True
                )
            )

        assert calls == ["critic.prepare_for_training:resident"]

    def test_cancelled_critic_save_does_not_start_cleanup(self, tmp_path):
        calls: list[str] = []
        actor = _ppo_save_actor(tmp_path, calls)
        actor._value_dedicated = True
        actor._value._keep_resident = True
        started = threading.Event()
        release = threading.Event()

        def blocked_save(**kwargs: Any) -> None:
            started.set()
            release.wait(timeout=5)

        actor._value.save_checkpoint = blocked_save

        async def cancel_save() -> None:
            task = asyncio.create_task(
                actor._save_checkpoint(
                    {}, is_policy_training_step=True, is_final_checkpoint=True
                )
            )
            try:
                assert await asyncio.to_thread(started.wait, 2)
                task.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await asyncio.wait_for(task, 1)
            finally:
                release.set()

        asyncio.run(cancel_save())
        assert "critic.finish_training:resident" not in calls

    def test_the_policy_is_offloaded_across_the_critic_save(
        self, tmp_path, monkeypatch
    ):
        """The critic shares the training GPUs, so the two saves serialize.

        The critic goes first because offloading the policy runs
        finalize_async_save, which would block on the policy's own write if that
        had already been staged. The onload before the policy save is also what a
        critic-warmup step needs, having skipped prepare_for_training in the pump.
        """
        monkeypatch.setattr(
            "nemo_rl.algorithms.single_controller._write_latest_checkpoint_status",
            lambda *args, **kwargs: None,
        )
        calls: list[str] = []
        actor = _ppo_save_actor(tmp_path, calls)
        publish = actor._publish_when_policy_write_done

        async def _record_publish(checkpoint_path, **kwargs):
            calls.append("publish")
            await publish(checkpoint_path, **kwargs)

        actor._publish_when_policy_write_done = _record_publish

        asyncio.run(
            actor._save_checkpoint(
                {}, is_policy_training_step=True, is_final_checkpoint=True
            )
        )

        # Publishing comes last: the rename waits only for the policy's write.
        assert calls == [
            "policy.offload_to_cpu",
            "critic.prepare_for_training",
            "critic.save_checkpoint",
            "critic.finish_training",
            "policy.prepare_for_training",
            "policy.save_checkpoint",
            "publish",
        ]
        assert actor._trainer.save_kwargs["is_final_checkpoint"] is True
        assert actor._value.save_kwargs["is_final_checkpoint"] is True


class TestPPOWarmupCheckpoint:
    """During critic warmup the policy optimizer has never stepped."""

    @pytest.fixture
    def actor(self, tmp_path, monkeypatch):
        monkeypatch.setattr(
            "nemo_rl.algorithms.single_controller._write_latest_checkpoint_status",
            lambda *args, **kwargs: None,
        )
        return _ppo_save_actor(tmp_path, [])

    @pytest.mark.parametrize("is_policy_training_step", [False, True])
    def test_the_policy_optimizer_is_written_only_once_it_has_stepped(
        self, actor, is_policy_training_step
    ):
        asyncio.run(
            actor._save_checkpoint(
                {},
                is_policy_training_step=is_policy_training_step,
                is_final_checkpoint=False,
            )
        )

        written = actor._trainer.save_kwargs["optimizer_path"] is not None
        assert written is is_policy_training_step
        # The critic trains from step 0, so its optimizer is always written.
        assert actor._value.save_kwargs["optimizer_path"] is not None

    @pytest.mark.parametrize("consumed_samples", [0, 16])
    def test_grpo_skipped_step_checkpoint_preserves_only_initialized_optimizer(
        self, actor, consumed_samples
    ):
        actor._is_ppo = False
        actor._consumed_samples = consumed_samples
        actor._train_steps = 2

        asyncio.run(
            actor._save_checkpoint(
                {"skipped_step": 1},
                is_policy_training_step=True,
                is_final_checkpoint=True,
            )
        )

        assert actor._trainer.save_kwargs["weights_path"] is not None
        assert (actor._trainer.save_kwargs["optimizer_path"] is not None) == (
            consumed_samples > 0
        )
        assert actor._save_state.consumed_samples == consumed_samples

    def test_warmup_step_skips_the_top_k_metric(self, actor):
        """No policy metrics exist yet, so the checkpoint just is not a candidate."""
        actor._master_config.checkpointing.metric_name = "train:loss"
        # Seed it so the delattr in the warmup branch is observable; the bare
        # namespace never had the attribute, so the assertion would be vacuous.
        setattr(actor._save_state, "train:loss", 1.23)

        with pytest.warns(UserWarning, match="not available during PPO critic warmup"):
            asyncio.run(
                actor._save_checkpoint(
                    {}, is_policy_training_step=False, is_final_checkpoint=False
                )
            )

        assert not hasattr(actor._save_state, "train:loss")

    def test_a_training_step_still_raises_on_a_missing_metric(self, actor):
        """The warmup branch must not soften the misconfiguration error."""
        actor._master_config.checkpointing.metric_name = "train:loss"

        with pytest.raises(ValueError, match="not found in train metrics"):
            asyncio.run(
                actor._save_checkpoint(
                    {}, is_policy_training_step=True, is_final_checkpoint=False
                )
            )


# ── metric_name behavior ─────────────────────────────────────────────────────


def test_generation_metrics_preserve_rollout_admission_order(tmp_path, monkeypatch):
    mc = _actor_master_config(tmp_path, max_num_steps=2)
    mc.grpo.val_period = 2
    gen = _FakeGeneration()
    events: list[tuple[str, int]] = []

    def seed(actor):
        def get_step_metrics(*, keep_snapshot: bool) -> dict[str, float]:
            assert keep_snapshot
            assert actor._validation_complete.is_set() == (actor._trainer_version == 0)
            events.append(("metrics", actor._trainer_version))
            return {}

        async def validate(**_kwargs: Any) -> dict[str, float]:
            events.append(("validation", actor._trainer_version))
            return {"accuracy": 0.75}

        monkeypatch.setattr(gen, "get_step_metrics", get_step_metrics)
        monkeypatch.setattr(actor, "_run_validation", validate)

    _run_train_pump(mc, _make_actor_args(gen=gen), seed=seed)

    assert events == [
        ("metrics", 0),
        ("metrics", 2),
        ("validation", 2),
        ("metrics", 2),
    ]


class TestMetricName:
    def test_val_metric_rejected_at_validation(self, tmp_path):
        mc = _actor_master_config(
            tmp_path, max_num_steps=2, save_period=2, metric_name="val:accuracy"
        )

        with pytest.raises(ValueError, match="require validation to be enabled"):
            check_other(mc, entrypoint=EntryPoint.SINGLE_CONTROLLER)

    @pytest.mark.parametrize(
        ("training_limit", "validation_limit", "expected_peak"),
        [(2, None, 2), (1, 2, 2), (4, 2, 2), (1, 8, 4)],
    )
    @pytest.mark.parametrize("max_samples", [4, None])
    def test_validation_refills_slots_and_logs_in_prompt_order(
        self,
        tmp_path: Path,
        training_limit: int,
        validation_limit: int | None,
        expected_peak: int,
        max_samples: int | None,
    ) -> None:
        mc = _actor_master_config(tmp_path)
        mc.async_rl.max_inflight_prompts = training_limit
        mc.async_rl.max_inflight_val_prompts = validation_limit
        mc.grpo.val_batch_size = 3
        mc.grpo.max_val_samples = max_samples
        mc.grpo.val_num_generations_per_prompt = 2
        mc.policy["generation"].update(
            val_temperature=0.5, val_top_p=1.0, val_top_k=None
        )

        async def check() -> None:
            rewards = [(0, 0), (1, 0), (0, 1), (1, 1)]
            next_batch_started = asyncio.Event()
            active = peak = 0

            async def rollout(
                sample: dict[str, int], *, validation: ValidationRollout
            ) -> SimpleNamespace:
                nonlocal active, peak
                idx = sample["idx"]
                active += 1
                peak = max(peak, active)
                # The next batch must start while prompt 0 is still running.
                if idx == 0:
                    await asyncio.wait_for(next_batch_started.wait(), timeout=5)
                elif idx == 3:
                    next_batch_started.set()
                await asyncio.sleep(0)
                active -= 1
                return SimpleNamespace(
                    completions=[
                        SimpleNamespace(
                            reward=rewards[idx][i],
                            message_log=[
                                {"role": "assistant", "content": f"{idx}-{i}"}
                            ],
                        )
                        for i in range(validation.num_generations_per_prompt)
                    ],
                    rollout_metrics={"mean_gen_tokens_per_sample": idx + 1},
                )

            def batches() -> Iterator[BatchedDataDict]:
                yield BatchedDataDict({"idx": [0, 1, 2]})
                assert active > 0  # Fetch the next batch on demand.
                yield BatchedDataDict({"idx": [3] if max_samples is None else [3, 4]})

            actor = _ACTOR_CLS(mc, _make_actor_args(), SetupTimingMetrics())
            actor._val_dataloader = batches()
            actor._val_env_handles = {}
            actor._logger = MagicMock()
            actor._rollout_manager.run_rollout = rollout
            try:
                metrics = await actor._run_validation()
                assert peak == expected_peak
                assert actor._validation_completed_prompts == 4
                assert metrics == {
                    "accuracy": 0.5,
                    "pass_k": 0.75,
                    "num_samples": 8,
                    "avg_length": 2.5,
                }
                logged = actor._logger.log_batched_dict_as_jsonl.call_args.args[0]
                assert logged["rewards"] == [0, 0, 1, 0, 0, 1, 1, 1]
                assert [log[0]["content"] for log in logged["content"]] == [
                    f"{idx}-{i}" for idx in range(4) for i in range(2)
                ]
            finally:
                actor._checkpointer.shutdown()

        asyncio.run(check())

    def test_validation_cancelled_prompt_does_not_publish_metrics(
        self, tmp_path: Path
    ) -> None:
        mc = _actor_master_config(tmp_path)
        mc.policy["generation"].update(
            val_temperature=0.5, val_top_p=1.0, val_top_k=None
        )

        async def check() -> None:
            actor = _ACTOR_CLS(mc, _make_actor_args(), SetupTimingMetrics())
            actor._val_dataloader = [BatchedDataDict({"idx": [0]})]
            actor._val_env_handles = {}
            actor._logger = MagicMock()
            actor._rollout_manager.run_rollout = AsyncMock(
                side_effect=asyncio.CancelledError
            )
            try:
                with pytest.raises(asyncio.CancelledError):
                    await actor._run_validation()
                actor._logger.log_metrics.assert_not_called()
                actor._logger.log_batched_dict_as_jsonl.assert_not_called()
            finally:
                actor._checkpointer.shutdown()

        asyncio.run(check())

    def test_validation_truncates_prompt_batch_and_omits_unknown_length(self, tmp_path):
        mc = _actor_master_config(tmp_path)
        mc.grpo.max_val_samples = 2
        mc.policy["generation"].update(
            val_temperature=0.5, val_top_p=1.0, val_top_k=None
        )
        samples = BatchedDataDict({"idx": [0, 1, 2]})
        record = SimpleNamespace(
            completions=[
                SimpleNamespace(
                    reward=1.0, message_log=[{"role": "assistant", "content": "reply"}]
                )
            ],
            rollout_metrics={},
        )

        async def check():
            actor = _ACTOR_CLS(mc, _make_actor_args(), SetupTimingMetrics())
            actor._val_dataloader = [samples]
            actor._val_env_handles = {}
            actor._logger = MagicMock()
            actor._rollout_manager.run_rollout = AsyncMock(return_value=record)
            try:
                metrics = await actor._run_validation()
                assert metrics == {"accuracy": 1.0, "num_samples": 2}
                calls = actor._rollout_manager.run_rollout.await_args_list
                assert [call.args[0]["idx"] for call in calls] == [0, 1]
            finally:
                actor._checkpointer.shutdown()

        asyncio.run(check())

    def test_startup_only_does_not_rank_checkpoints(self, tmp_path):
        mc = _actor_master_config(tmp_path, metric_name="val:accuracy")
        mc.grpo.val_at_start = True
        with pytest.raises(ValueError, match="requires periodic or final validation"):
            check_other(mc, entrypoint=EntryPoint.SINGLE_CONTROLLER)

    @pytest.mark.parametrize(
        ("save_period", "periodic"), [(1, False), (4, False), (1, True), (4, True)]
    )
    def test_late_rollout_exhaustion_validates_last_step_once(
        self, tmp_path, save_period, periodic
    ):
        mc = _actor_master_config(
            tmp_path,
            max_num_steps=4,
            save_period=save_period,
            metric_name="val:accuracy",
        )
        mc.grpo.val_at_end = True
        mc.grpo.val_period = 1 if periodic else 0
        trainer = _FakeTrainer()
        validation = AsyncMock(return_value={"accuracy": 0.75})

        def seed(actor):
            class LateExhaustionSampler(_ExhaustingSampler):
                async def select(self, **kwargs):
                    batch, count = await super().select(**kwargs)
                    if batch is None:
                        actor._rollout_exhausted.set()
                    return batch, count

            actor._sampler = LateExhaustionSampler(steps=1)
            actor._run_validation = validation

        actor = _run_train_pump(mc, _make_actor_args(trainer=trainer), seed=seed)

        assert actor._train_steps == 1
        validation.assert_awaited_once()
        assert _training_info(tmp_path / "checkpoints", 1)["val:accuracy"] == 0.75
        assert len(trainer.save_calls) == 1

    def test_val_ranking_uses_same_step_and_top_k(self, tmp_path):
        mc = _actor_master_config(
            tmp_path, max_num_steps=4, save_period=1, metric_name="val:accuracy"
        )
        mc.grpo.val_period = 2
        mc.checkpointing.keep_top_k = 1
        mc.checkpointing.ft_keep_latest_k = 2
        check_other(mc, entrypoint=EntryPoint.SINGLE_CONTROLLER)
        validation_steps = []

        def seed(actor):
            async def validate(**_kwargs: Any):
                assert not actor._validation_complete.is_set()
                validation_steps.append(actor._train_steps)
                return {"accuracy": {2: 0.75, 4: 0.25}[actor._train_steps]}

            actor._run_validation = validate

        actor = _run_train_pump(mc, _make_actor_args(trainer=_FakeTrainer()), seed=seed)
        checkpoint_dir = tmp_path / "checkpoints"
        assert validation_steps == [2, 4]
        assert _training_info(checkpoint_dir, 2)["val:accuracy"] == 0.75
        assert "val:accuracy" not in _training_info(checkpoint_dir, 3)
        assert "val_reward" not in _training_info(checkpoint_dir, 3)
        assert _training_info(checkpoint_dir, 4)["val:accuracy"] == 0.25
        assert actor._checkpointer.get_best_checkpoint_path() == str(
            checkpoint_dir / "step_2"
        )

    def test_validation_early_stop_publishes_current_step(self, tmp_path):
        mc = _actor_master_config(
            tmp_path, max_num_steps=4, save_period=4, metric_name="val:accuracy"
        )
        mc.grpo.val_period = 2
        mc.grpo.stop_at_validation_metric = "accuracy"
        mc.grpo.stop_at_validation_threshold = 0.75
        check_other(mc, entrypoint=EntryPoint.SINGLE_CONTROLLER)

        def seed(actor):
            actor._run_validation = AsyncMock(return_value={"accuracy": 0.75})

        actor = _run_train_pump(mc, _make_actor_args(trainer=_FakeTrainer()), seed=seed)
        assert actor._train_steps == 2
        assert _training_info(tmp_path / "checkpoints", 2)["val:accuracy"] == 0.75

    def test_train_metric_lands_in_training_info(self, tmp_path):
        mc = _actor_master_config(
            tmp_path, max_num_steps=2, save_period=2, metric_name="train:loss"
        )
        trainer = _FakeTrainer(step_metrics={"loss": 0.5})

        _run_train_pump(mc, _make_actor_args(trainer=trainer))

        info = _training_info(tmp_path / "checkpoints", 2)
        assert info["train:loss"] == 0.5

    def test_adaptive_ppo_clip_state_advances_and_lands_in_training_info(
        self, tmp_path
    ):
        # Checkpoint on the logged k to read back the value step 2 logged.
        mc = _actor_master_config(
            tmp_path,
            max_num_steps=2,
            save_period=2,
            metric_name="train:cur_adaptive_ppo_clip_k",
        )
        loss_fn = ClippedPGLossFn(
            ClippedPGLossConfig(
                use_importance_sampling_correction=True,
                force_on_policy_ratio=True,
                truncated_importance_sampling_type="adaptive-ppo-clip",
                truncated_importance_sampling_ratio=1.0,
                truncated_importance_sampling_ratio_min=0.5,
                truncated_importance_sampling_adaptive_target_entropy=0.3,
            )
        )
        # Entropy below target widens the bound by one step per train step.
        trainer = _FakeTrainer(
            step_metrics={"all_mb_metrics": {"approx_entropy": [0.04, 0.06]}}
        )

        _run_train_pump(mc, _make_actor_args(trainer=trainer, loss_fn=loss_fn))

        assert loss_fn.cur_adaptive_ppo_clip_k == 0.5
        info = _training_info(tmp_path / "checkpoints", 2)
        assert info["cur_adaptive_ppo_clip_k"] == 0.5
        # Step 2 logs the k it trained with; the saved k is the one step 3 uses.
        assert info["train:cur_adaptive_ppo_clip_k"] == 0.25
        assert "last_entropy" not in info

    def test_train_metric_missing_key_raises(self, tmp_path):
        mc = _actor_master_config(
            tmp_path, max_num_steps=2, save_period=2, metric_name="train:not_a_metric"
        )

        with pytest.raises(ValueError, match="not found in train metrics"):
            _run_train_pump(mc, _make_actor_args())

    def test_metric_name_requires_source_prefix(self, tmp_path):
        mc = _actor_master_config(
            tmp_path, max_num_steps=2, save_period=2, metric_name="reward"
        )

        with pytest.raises(ValueError, match="requires train:<name> or val:<name>"):
            check_other(mc, entrypoint=EntryPoint.SINGLE_CONTROLLER)


class TestNonBlockingValidation:
    def test_overlaps_next_train_step_and_blocks_next_refit(self, tmp_path):
        mc = _actor_master_config(tmp_path, max_num_steps=2, save_period=2)
        mc.grpo.val_period = 1
        mc.grpo.val_at_end = False

        events: list[str] = []
        val_started = asyncio.Event()
        allow_val_finish = asyncio.Event()
        loop_holder: list[asyncio.AbstractEventLoop] = []

        class OverlapTrainer(_FakeTrainer):
            def train_microbatches_from_meta(
                self, meta: KVBatchMeta, *, train_fields: tuple[str, ...]
            ) -> None:
                super().train_microbatches_from_meta(meta, train_fields=train_fields)
                events.append(f"train_mb_{self.finish_calls + 1}")

            def finish_train_step(self) -> dict[str, Any]:
                result = super().finish_train_step()
                events.append(f"finish_step_{self.finish_calls}")
                if self.finish_calls == 2:
                    # Step 2 finished training while step 1 validation is still active.
                    assert val_started.is_set()
                    assert not allow_val_finish.is_set()
                    loop_holder[0].call_soon_threadsafe(allow_val_finish.set)
                return result

        trainer = OverlapTrainer()
        logged_val_steps: list[int] = []

        def seed(actor):
            loop_holder.append(asyncio.get_running_loop())
            orig_sync = actor._sync_weights

            async def tracked_sync(**kwargs):
                events.append(f"refit_v{actor._trainer_version}")
                return await orig_sync(**kwargs)

            async def validate(*, step: int | None = None, background: bool = False):
                assert step is not None
                logged_val_steps.append(step)
                if step == 1:
                    assert background is True
                    events.append("val_1_start")
                    val_started.set()
                    await allow_val_finish.wait()
                    events.append("val_1_done")
                return {"accuracy": 0.5}

            actor._sync_weights = tracked_sync
            actor._run_validation = validate

        actor = _run_train_pump(
            mc, _make_actor_args(trainer=trainer), seed=seed, timeout=10.0
        )

        assert actor._train_steps == 2
        assert logged_val_steps == [1, 2]
        assert events.index("val_1_start") < events.index("train_mb_2")
        assert events.index("finish_step_2") < events.index("val_1_done")
        assert events.index("val_1_done") < events.index("refit_v2")
        assert actor._pending_validation is None
        assert not actor._validation_in_progress

    def test_buffer_starvation_unblocks_when_background_validation_completes(
        self, tmp_path
    ):
        mc = _actor_master_config(tmp_path, max_num_steps=2, save_period=2)
        mc.grpo.val_period = 1
        mc.grpo.val_at_end = False

        allow_val_finish = asyncio.Event()
        starved_once = asyncio.Event()
        unblocked_for_step2 = False

        def seed(actor):
            orig_sampler = actor._sampler

            class GatedSampler:
                def __getattr__(self, name: str) -> Any:
                    return getattr(orig_sampler, name)

                async def evict(self, **kwargs: Any) -> int:
                    return await orig_sampler.evict(**kwargs)

                async def select(self, **kwargs: Any):
                    nonlocal unblocked_for_step2
                    if kwargs["current_train_weight"] == 1:
                        if not (
                            actor._validation_complete.is_set()
                            and actor._rollout_permitted.is_set()
                        ):
                            starved_once.set()
                            return None, 0
                        unblocked_for_step2 = True
                    return await orig_sampler.select(**kwargs)

            async def validate(*, step: int | None = None, background: bool = False):
                del background
                if step == 1:
                    await starved_once.wait()
                    allow_val_finish.set()
                return {"accuracy": 0.6}

            actor._sampler = GatedSampler()
            actor._run_validation = validate

        actor = _run_train_pump(
            mc, _make_actor_args(trainer=_FakeTrainer()), seed=seed, timeout=10.0
        )

        assert starved_once.is_set()
        assert allow_val_finish.is_set()
        assert unblocked_for_step2
        assert actor._train_steps == 2

    def test_early_stop_aborts_overlapped_step_and_saves_validated_step(self, tmp_path):
        mc = _actor_master_config(
            tmp_path, max_num_steps=4, save_period=4, metric_name="val:accuracy"
        )
        mc.grpo.val_period = 1
        mc.grpo.stop_at_validation_metric = "accuracy"
        mc.grpo.stop_at_validation_threshold = 0.75

        step2_started = asyncio.Event()
        allow_val_finish = asyncio.Event()
        loop_holder: list[asyncio.AbstractEventLoop] = []

        class Step2SignalTrainer(_FakeTrainer):
            def train_microbatches_from_meta(
                self, meta: KVBatchMeta, *, train_fields: tuple[str, ...]
            ) -> None:
                super().train_microbatches_from_meta(meta, train_fields=train_fields)
                if self.finish_calls == 1:
                    loop_holder[0].call_soon_threadsafe(step2_started.set)
                    loop_holder[0].call_soon_threadsafe(allow_val_finish.set)

        trainer = Step2SignalTrainer()

        def seed(actor):
            loop_holder.append(asyncio.get_running_loop())

            async def validate(**_kwargs: Any):
                await allow_val_finish.wait()
                return {"accuracy": 0.8}

            actor._run_validation = validate

        actor = _run_train_pump(
            mc, _make_actor_args(trainer=trainer), seed=seed, timeout=10.0
        )

        assert step2_started.is_set()
        assert actor._train_steps == 1
        assert trainer.finish_calls == 1
        assert trainer.abort_calls == 1
        assert _training_info(tmp_path / "checkpoints", 1)["val:accuracy"] == 0.8
        assert len(trainer.save_calls) == 1
        assert trainer.save_calls[0]["is_final_checkpoint"] is True
        assert not actor._validation_complete.is_set()
        assert not actor._rollout_permitted.is_set()

    def test_early_stop_during_buffer_starvation_exits_without_deadlock(self, tmp_path):
        mc = _actor_master_config(
            tmp_path, max_num_steps=4, save_period=4, metric_name="val:accuracy"
        )
        mc.grpo.val_period = 1
        mc.grpo.stop_at_validation_metric = "accuracy"
        mc.grpo.stop_at_validation_threshold = 0.75

        starved = asyncio.Event()
        trainer = _FakeTrainer()

        def seed(actor):
            orig_sampler = actor._sampler

            class StarvingStep2Sampler:
                def __getattr__(self, name: str) -> Any:
                    return getattr(orig_sampler, name)

                async def evict(self, **kwargs: Any) -> int:
                    return await orig_sampler.evict(**kwargs)

                async def select(self, **kwargs: Any):
                    if kwargs["current_train_weight"] == 1:
                        starved.set()
                        return None, 0
                    return await orig_sampler.select(**kwargs)

            async def validate(**_kwargs: Any):
                await starved.wait()
                return {"accuracy": 0.9}

            actor._sampler = StarvingStep2Sampler()
            actor._run_validation = validate

        actor = _run_train_pump(
            mc, _make_actor_args(trainer=trainer), seed=seed, timeout=10.0
        )

        assert starved.is_set()
        assert actor._train_steps == 1
        assert trainer.finish_calls == 1
        assert trainer.abort_calls == 0
        assert _training_info(tmp_path / "checkpoints", 1)["val:accuracy"] == 0.9

    def test_checkpoint_ranking_updates_and_prunes_top_k_after_overlap(self, tmp_path):
        mc = _actor_master_config(
            tmp_path, max_num_steps=3, save_period=1, metric_name="val:accuracy"
        )
        mc.grpo.val_period = 1
        mc.checkpointing.keep_top_k = 1
        mc.checkpointing.ft_keep_latest_k = 1

        step2_training = asyncio.Event()
        loop_holder: list[asyncio.AbstractEventLoop] = []

        class SignalTrainer(_FakeTrainer):
            def train_microbatches_from_meta(
                self, meta: KVBatchMeta, *, train_fields: tuple[str, ...]
            ) -> None:
                super().train_microbatches_from_meta(meta, train_fields=train_fields)
                if self.finish_calls == 1:
                    loop_holder[0].call_soon_threadsafe(step2_training.set)

        scores = {1: 0.9, 2: 0.2, 3: 0.5}

        def seed(actor):
            loop_holder.append(asyncio.get_running_loop())

            async def validate(*, step: int | None = None, background: bool = False):
                del background
                assert step is not None
                if step == 1:
                    await step2_training.wait()
                return {"accuracy": scores[step]}

            actor._run_validation = validate

        actor = _run_train_pump(
            mc, _make_actor_args(trainer=SignalTrainer()), seed=seed, timeout=10.0
        )
        checkpoint_dir = tmp_path / "checkpoints"

        assert actor._train_steps == 3
        assert (checkpoint_dir / "step_1").exists()
        assert not (checkpoint_dir / "step_2").exists()
        assert (checkpoint_dir / "step_3").exists()
        assert _training_info(checkpoint_dir, 1)["val:accuracy"] == 0.9
        assert _training_info(checkpoint_dir, 3)["val:accuracy"] == 0.5
        assert actor._checkpointer.get_best_checkpoint_path() == str(
            checkpoint_dir / "step_1"
        )

    def test_deferred_finalize_updates_tmp_checkpoint_without_midstep_collective(
        self, tmp_path
    ):
        mc = _actor_master_config(
            tmp_path,
            max_num_steps=3,
            save_period=1,
            metric_name="val:accuracy",
            defer_finalize=True,
        )
        mc.grpo.val_period = 1
        mc.checkpointing.keep_top_k = 1
        mc.checkpointing.ft_keep_latest_k = 1

        checkpoint_dir = tmp_path / "checkpoints"
        # First poll at start of step 2 returns False so tmp_step_1 stays pending
        # while step 1's background validation finishes.
        trainer = _PollingTrainer([False, True, True], checkpoint_dir)
        step2_training = asyncio.Event()
        loop_holder: list[asyncio.AbstractEventLoop] = []

        orig_train_mb = trainer.train_microbatches_from_meta

        def tracked_train_mb(meta: KVBatchMeta, *, train_fields: tuple[str, ...]):
            orig_train_mb(meta, train_fields=train_fields)
            if trainer.finish_calls == 1:
                loop_holder[0].call_soon_threadsafe(step2_training.set)

        trainer.train_microbatches_from_meta = tracked_train_mb  # type: ignore[method-assign]
        scores = {1: 0.95, 2: 0.1, 3: 0.4}

        def seed(actor):
            loop_holder.append(asyncio.get_running_loop())

            async def validate(*, step: int | None = None, background: bool = False):
                del background
                assert step is not None
                if step == 1:
                    await step2_training.wait()
                return {"accuracy": scores[step]}

            actor._run_validation = validate

        actor = _run_train_pump(
            mc, _make_actor_args(trainer=trainer), seed=seed, timeout=10.0
        )

        assert not trainer.polled_inside_a_train_step
        assert _training_info(checkpoint_dir, 1)["val:accuracy"] == 0.95
        assert not (checkpoint_dir / "step_2").exists()
        assert actor._checkpointer.get_best_checkpoint_path() == str(
            checkpoint_dir / "step_1"
        )

    def test_validation_exception_surfaces_and_clears_pending_state(self, tmp_path):
        mc = _actor_master_config(tmp_path, max_num_steps=3, save_period=3)
        mc.grpo.val_period = 1

        def seed(actor):
            async def validate(**_kwargs: Any):
                raise RuntimeError("val env crashed")

            actor._run_validation = validate

        actor_holder: list[Any] = []

        def seed_and_capture(actor):
            actor_holder.append(actor)
            seed(actor)

        with pytest.raises(RuntimeError, match="val env crashed"):
            _run_train_pump(
                mc,
                _make_actor_args(trainer=_FakeTrainer()),
                seed=seed_and_capture,
                timeout=10.0,
            )

        actor = actor_holder[0]
        assert actor._pending_validation is None
        assert not actor._validation_in_progress

    def test_trainer_exception_cancels_background_validation_cleanly(self, tmp_path):
        mc = _actor_master_config(tmp_path, max_num_steps=3, save_period=3)
        mc.grpo.val_period = 1

        val_cancelled = asyncio.Event()

        class FailingStep2Trainer(_FakeTrainer):
            def train_microbatches_from_meta(
                self, meta: KVBatchMeta, *, train_fields: tuple[str, ...]
            ) -> None:
                if self.finish_calls == 1:
                    raise RuntimeError("trainer OOM")
                super().train_microbatches_from_meta(meta, train_fields=train_fields)

        actor_holder: list[Any] = []

        def seed(actor):
            actor_holder.append(actor)

            async def validate(**_kwargs: Any):
                try:
                    await asyncio.Event().wait()
                except asyncio.CancelledError:
                    val_cancelled.set()
                    raise
                return {"accuracy": 0.5}

            actor._run_validation = validate

        with pytest.raises(RuntimeError, match="trainer OOM"):
            _run_train_pump(
                mc,
                _make_actor_args(trainer=FailingStep2Trainer()),
                seed=seed,
                timeout=10.0,
            )

        actor = actor_holder[0]
        assert val_cancelled.is_set()
        assert actor._pending_validation is None
        assert not actor._validation_in_progress

    def test_colocated_generation_keeps_validation_synchronous(self, tmp_path):
        mc = _actor_master_config(tmp_path, max_num_steps=2, save_period=2)
        mc.grpo.val_period = 1
        mc.grpo.val_at_end = False

        events: list[str] = []

        class TrackingTrainer(_RefitRecordingTrainer):
            def train_microbatches_from_meta(
                self, meta: KVBatchMeta, *, train_fields: tuple[str, ...]
            ) -> None:
                super().train_microbatches_from_meta(meta, train_fields=train_fields)
                events.append(f"train_mb_{self.finish_calls + 1}")

        def seed(actor):
            async def validate(*, step: int | None = None, background: bool = False):
                assert background is False
                events.append(f"val_{step}_start")
                await asyncio.sleep(0)
                events.append(f"val_{step}_done")
                return {"accuracy": 0.5}

            actor._run_validation = validate

        actor = _run_train_pump(
            mc,
            _make_actor_args(
                trainer=TrackingTrainer(events), gen=_FakeGeneration(events=events)
            ),
            seed=seed,
            timeout=10.0,
        )

        assert actor._train_steps == 2
        assert events.index("val_1_done") < events.index("train_mb_2")

    def test_early_stop_on_skipped_step_saves_checkpoint_and_exits_cleanly(
        self, tmp_path
    ):
        mc = _actor_master_config(
            tmp_path, max_num_steps=4, save_period=4, metric_name="val:accuracy"
        )
        mc.grpo.num_prompts_per_step = 4
        mc.grpo.val_period = 1
        mc.grpo.stop_at_validation_metric = "accuracy"
        mc.grpo.stop_at_validation_threshold = 0.75
        mc.async_rl.rollout_failure.min_step_batch_fraction = 0.5

        step2_started = asyncio.Event()
        allow_val_finish = asyncio.Event()
        loop_holder: list[asyncio.AbstractEventLoop] = []

        class Step2SkippedTrainer(_FakeTrainer):
            def train_microbatches_from_meta(
                self, meta: KVBatchMeta, *, train_fields: tuple[str, ...]
            ) -> None:
                super().train_microbatches_from_meta(meta, train_fields=train_fields)
                if self.finish_calls == 1:
                    loop_holder[0].call_soon_threadsafe(step2_started.set)
                    loop_holder[0].call_soon_threadsafe(allow_val_finish.set)

        trainer = Step2SkippedTrainer()

        def seed(actor):
            loop_holder.append(asyncio.get_running_loop())
            actor._rollout_runtime.steps_allowed_short.add(1)
            actor._rollout_runtime.batch_shortfall[1] = 3

            async def validate(**_kwargs: Any):
                await allow_val_finish.wait()
                return {"accuracy": 0.85}

            actor._run_validation = validate

        actor = _run_train_pump(
            mc, _make_actor_args(trainer=trainer), seed=seed, timeout=10.0
        )

        assert step2_started.is_set()
        assert actor._train_steps == 1
        assert trainer.finish_calls == 1
        assert trainer.abort_calls == 1
        assert _training_info(tmp_path / "checkpoints", 1)["val:accuracy"] == 0.85
        assert len(trainer.save_calls) == 1
        assert trainer.save_calls[0]["is_final_checkpoint"] is True

    def test_early_stop_during_inflight_validation_at_rollout_exhaustion(
        self, tmp_path
    ):
        mc = _actor_master_config(
            tmp_path, max_num_steps=4, save_period=4, metric_name="val:accuracy"
        )
        mc.grpo.val_period = 1
        mc.grpo.val_at_end = False
        mc.grpo.stop_at_validation_metric = "accuracy"
        mc.grpo.stop_at_validation_threshold = 0.75

        exhausted = asyncio.Event()
        trainer = _FakeTrainer()

        def seed(actor):
            class ExhaustAtStep2Sampler(_ExhaustingSampler):
                async def select(self, **kwargs):
                    batch, count = await super().select(**kwargs)
                    if batch is None:
                        actor._rollout_exhausted.set()
                        exhausted.set()
                    return batch, count

            async def validate(**_kwargs: Any):
                await exhausted.wait()
                return {"accuracy": 0.9}

            actor._sampler = ExhaustAtStep2Sampler(steps=1)
            actor._run_validation = validate

        actor = _run_train_pump(
            mc, _make_actor_args(trainer=trainer), seed=seed, timeout=10.0
        )

        assert exhausted.is_set()
        assert actor._train_steps == 1
        assert _training_info(tmp_path / "checkpoints", 1)["val:accuracy"] == 0.9
        assert len(trainer.save_calls) == 1
        assert trainer.save_calls[0]["is_final_checkpoint"] is True

    def test_validate_current_step_pins_step_and_step_finished_for_background(
        self, tmp_path
    ):
        mc = _actor_master_config(tmp_path, max_num_steps=3, save_period=3)
        mc.grpo.val_period = 1
        mc.grpo.max_val_samples = 1
        mc.grpo.val_num_generations_per_prompt = 1
        mc.policy["generation"].update(
            val_temperature=0.5, val_top_p=1.0, val_top_k=None
        )
        samples = BatchedDataDict({"idx": [0]})
        record = SimpleNamespace(
            completions=[
                SimpleNamespace(
                    reward=1.0, message_log=[{"role": "assistant", "content": "ok"}]
                )
            ],
            rollout_metrics={},
        )

        async def check():
            actor = _ACTOR_CLS(mc, _make_actor_args(), SetupTimingMetrics())
            actor._val_dataloader = [samples]
            actor._val_env_handles = {}
            actor._logger = MagicMock()
            actor._rollout_manager.run_rollout = AsyncMock(return_value=record)
            actor._train_steps = 2
            try:
                metrics = await actor._validate_current_step(step=1, background=True)
                assert metrics == {"accuracy": 1.0, "num_samples": 1}
                actor._logger.log_batched_dict_as_jsonl.assert_called_once()
                assert (
                    actor._logger.log_batched_dict_as_jsonl.call_args.args[1]
                    == "val_data_step1.jsonl"
                )
                log_calls = actor._logger.log_metrics.call_args_list
                assert any(
                    call.kwargs.get("prefix") == "validation"
                    and call.kwargs.get("step") == 1
                    for call in log_calls
                )
                assert any(
                    call.kwargs.get("prefix") == "timing/validation"
                    and call.kwargs.get("step") == 1
                    and call.kwargs.get("step_finished") is True
                    for call in log_calls
                )
            finally:
                actor._checkpointer.shutdown()

        asyncio.run(check())

    def test_timeout_checkpoint_runs_validation_synchronously_and_records_metrics(
        self, tmp_path
    ):
        mc = _actor_master_config(
            tmp_path, max_num_steps=3, save_period=3, metric_name="val:accuracy"
        )
        mc.grpo.val_period = 1
        events: list[str] = []
        trainer = _FakeTrainer()

        def seed(actor):
            actor._timeout.check_save = lambda: actor._train_steps == 1
            orig_save = actor._save_checkpoint

            async def tracked_save(*args, **kwargs):
                events.append("save")
                return await orig_save(*args, **kwargs)

            async def validate(*, step: int | None = None, background: bool = False):
                assert step == 1
                assert background is False
                events.append("validate")
                return {"accuracy": 0.77}

            actor._save_checkpoint = tracked_save
            actor._run_validation = validate

        actor = _run_train_pump(
            mc, _make_actor_args(trainer=trainer), seed=seed, timeout=10.0
        )

        assert actor._train_steps == 1
        assert events == ["validate", "save"]
        assert _training_info(tmp_path / "checkpoints", 1)["val:accuracy"] == 0.77


# ── setup resume-path wiring ─────────────────────────────────────────────────


_STEP_3_SAVE_STATE = {
    "consumed_samples": 24,
    "current_step": 3,
    "current_epoch": 1,
    "total_steps": 3,
    "total_valid_tokens": 999,
}


def _write_checkpoint(
    ckpt_dir: Path,
    step: int,
    save_state: Union[dict[str, Any], GRPOSaveState],
    *,
    with_optimizer: bool = True,
    dataloader_state: Optional[dict[str, Any]] = None,
    config: Optional[dict[str, Any]] = None,
) -> Path:
    step_dir = ckpt_dir / f"step_{step}"
    (step_dir / "policy" / "weights").mkdir(parents=True)
    if with_optimizer:
        (step_dir / "policy" / "optimizer").mkdir(parents=True)
    with open(step_dir / "training_info.json", "w") as f:
        # Mirror production serialization: the actor writes vars(save_state)
        # of the GRPOSaveState dataclass; plain dicts model legacy files.
        json.dump(save_state if isinstance(save_state, dict) else vars(save_state), f)
    if dataloader_state is not None:
        torch.save(dataloader_state, step_dir / "train_dataloader.pt")
    if config is not None:
        with open(step_dir / "config.yaml", "w") as f:
            yaml.safe_dump(config, f)
    return step_dir


def _write_periodic_snapshot(
    step_dir: Path,
    *,
    train_step: int = 3,
    bootstrap_fingerprint: Optional[str] = None,
    next_nemo_gym_task_index: Optional[int] = None,
) -> Path:
    """Write one committed rollout snapshot newer than its trainer anchor."""
    tmp_snapshot, final_snapshot, _ = prepare_snapshot_paths(step_dir)
    torch.save(
        {"fake_position": 7},
        tmp_snapshot / "train_dataloader.pt",
    )
    # Production periodic snapshots include replay metadata alongside the
    # dataloader and manifest. Keep this fixture representative so setup
    # exercises rollout-payload restore timing as well as cursor restoration.
    torch.save({"groups": []}, tmp_snapshot / REPLAY_BUFFER_METADATA_FILENAME)
    (tmp_snapshot / DATA_PLANE_CHECKPOINT_DIR).mkdir()
    manifest = RolloutSnapshotManifest(
        schema_version=ROLLOUT_SNAPSHOT_SCHEMA_VERSION,
        base_train_step=train_step,
        trainer_version=train_step,
        current_epoch=4,
        sampler_dispatch_index=6,
        mutation_version=9,
        rolled_back_train_group_count=0,
        bootstrap_fingerprint=bootstrap_fingerprint,
        next_nemo_gym_task_index=next_nemo_gym_task_index,
    )
    manifest_dict = manifest.to_dict()
    if next_nemo_gym_task_index is None:
        # Model snapshots written before the counter field existed.
        manifest_dict.pop("next_nemo_gym_task_index")
    (tmp_snapshot / ROLLOUT_SNAPSHOT_MANIFEST_FILENAME).write_text(
        json.dumps(manifest_dict)
    )
    commit_snapshot(tmp_snapshot, final_snapshot, keep_latest_k=2)
    return final_snapshot


def _setup_master_config(checkpoint_dir: str) -> MasterConfig:
    """Partially-populated MasterConfig for setup_single_controller tests.

    Same shape as test_setup._make_master_config, plus the
    checkpointing block setup now reads.
    """
    return MasterConfig.model_construct(
        data_plane={
            "enabled": True,
            "impl": "transfer_queue",
            "backend": "simple",
        },
        data={
            "use_multiple_dataloader": False,
            "shuffle": False,
            "num_workers": 0,
            "train": [{"env_name": "math"}],
        },
        grpo=GRPOConfig.model_construct(
            max_num_steps=100,
            max_num_epochs=1,
            num_prompts_per_step=4,
            num_generations_per_prompt=2,
            max_rollout_turns=1,
            seed=42,
            val_period=0,
            val_at_start=False,
            val_at_end=False,
        ),
        logger=LoggerConfig.model_construct(),
        policy={
            "train_global_batch_size": 8,
            "max_total_sequence_length": 32,
            "dynamic_batching": {"enabled": True},
            "tokenizer": {"use_fastokens": False},
            "megatron_cfg": {"enabled": False},
            "generation": {
                "backend": "vllm",
                "vllm_cfg": {"http_api_server_count": 1},
                "colocated": {"enabled": False, "resources": {}},
            },
        },
        loss_fn=ClippedPGLossConfig(),
        env={},
        cluster=ClusterConfig(num_nodes=1, gpus_per_node=1),
        async_rl=AsyncRLConfig(
            min_groups_for_streaming_train=4,
            max_buffered_rollouts=8,
        ),
        checkpointing=CheckpointingConfig(
            enabled=True,
            checkpoint_dir=checkpoint_dir,
            metric_name=None,
            higher_is_better=True,
            keep_top_k=None,
            save_period=2,
            save_optimizer=True,
            save_data_plane=True,
            checkpoint_must_save_by=None,
        ),
    )


class TestGetResumePaths:
    def test_resume_paths_from_fixture_layout(self, tmp_path):
        step_dir = _write_checkpoint(tmp_path, 3, _STEP_3_SAVE_STATE)

        weights_path, optimizer_path = CheckpointManager.get_resume_paths(str(step_dir))

        assert weights_path == step_dir / "policy" / "weights"
        assert optimizer_path == step_dir / "policy" / "optimizer"

    def test_resume_paths_without_optimizer_state(self, tmp_path):
        step_dir = _write_checkpoint(
            tmp_path, 3, _STEP_3_SAVE_STATE, with_optimizer=False
        )

        with pytest.warns(UserWarning, match="Optimizer state not found"):
            weights_path, optimizer_path = CheckpointManager.get_resume_paths(
                str(step_dir)
            )

        assert weights_path == step_dir / "policy" / "weights"
        assert optimizer_path is None

    def test_no_checkpoint_gives_none(self):
        assert CheckpointManager.get_resume_paths(None) == (None, None)


class TestSetupResumeWiring:
    def test_setup_forwards_latest_resume_paths(
        self,
        patched_factories,  # noqa: F811
        tmp_path,
    ):
        ckpt_dir = tmp_path / "ckpts"
        _write_checkpoint(
            ckpt_dir,
            1,
            {**_STEP_3_SAVE_STATE, "current_step": 1},
            dataloader_state={"fake_position": 1},
        )
        step_3 = _write_checkpoint(
            ckpt_dir, 3, _STEP_3_SAVE_STATE, dataloader_state={"fake_position": 3}
        )
        mc = _setup_master_config(str(ckpt_dir))

        actor_args, _ = setup_single_controller(mc, MagicMock(pad_token_id=0))

        # Latest checkpoint (step_3) wins; its paths reach the trainer factory.
        trainer_kwargs = patched_factories["_build_trainer"].call_args.kwargs
        assert trainer_kwargs["weights_path"] == step_3 / "policy" / "weights"
        assert trainer_kwargs["optimizer_path"] == step_3 / "policy" / "optimizer"
        # training_info.json is loaded into the actor args for the actor
        # (missing fields backfilled with the GRPOSaveState defaults).
        assert actor_args.save_state == _get_grpo_save_state(dict(_STEP_3_SAVE_STATE))
        assert actor_args.last_checkpoint_path == str(step_3)
        assert not actor_args.restored_from_rollout_snapshot

    @pytest.mark.parametrize("bootstrap", [False, True])
    @pytest.mark.parametrize("snapshot_counter", [None, 0, 123])
    def test_periodic_snapshot_restores_dispatch_cursor_and_task_counter(
        self,
        patched_factories,  # noqa: F811
        tmp_path,
        bootstrap: bool,
        snapshot_counter: Optional[int],
    ):
        ckpt_dir = tmp_path / "ckpts"
        mc = _setup_master_config(str(ckpt_dir))
        mc.checkpointing.save_period = 1
        mc.rollout_checkpointing = RolloutCheckpointConfig(
            snapshot_attempt_interval_s=120.0
        )
        mc.token_capture = TokenCaptureConfig(enabled=True)
        mc.policy["generation"].update(
            {
                "model_name": "test-model",
                "stop_strings": None,
                "stop_token_ids": None,
                "top_k": None,
                "vllm_cfg": {"async_engine": True},
            }
        )
        mc.logger.log_dir = str(tmp_path / "logs")
        bootstrap_identity = bootstrap_compatibility_identity(mc)
        if bootstrap:
            anchor = ensure_bootstrap_anchor(ckpt_dir, identity=bootstrap_identity)
            train_step = 0
            trainer_counter = 0
        else:
            train_step = 3
            trainer_counter = 42
            anchor = _write_checkpoint(
                ckpt_dir,
                train_step,
                {
                    **_STEP_3_SAVE_STATE,
                    "next_nemo_gym_task_index": trainer_counter,
                },
                dataloader_state={"fake_position": 3},
            )
        final_snapshot = _write_periodic_snapshot(
            anchor,
            train_step=train_step,
            bootstrap_fingerprint=(
                bootstrap_identity.fingerprint() if bootstrap else None
            ),
            next_nemo_gym_task_index=snapshot_counter,
        )
        patched_factories["setup_response_data"].return_value = (
            list(range(8)),
            None,
        )
        tq_metadata = _native_tq_metadata(
            step=train_step, trainer_version=train_step, epoch=4
        )
        tq_metadata["replay_group_count"] = 0
        patched_factories[
            "fake_policy"
        ].load_data_plane_checkpoint.return_value = tq_metadata

        with (
            patch(
                "nemo_rl.algorithms.single_controller_utils.setup.bootstrap_compatibility_identity",
                return_value=bootstrap_identity,
            ),
            patch(
                "nemo_rl.algorithms.single_controller_utils.setup.should_use_nemo_gym",
                return_value=True,
            ),
            patch(
                "nemo_rl.algorithms.single_controller_utils.setup.build_nemo_gym_actors",
                return_value=MagicMock(),
            ),
            patch(
                "nemo_rl.algorithms.single_controller_utils.setup.router_replay_enabled",
                return_value=False,
            ),
            patch(
                "nemo_rl.experience.rollout_reassembler_actor."
                "create_rollout_reassembler_actors",
                return_value=[MagicMock(name="finalizer")],
            ),
        ):
            actor_args, _ = setup_single_controller(mc, MagicMock(pad_token_id=0))

        assert actor_args.save_state.current_epoch == 4
        assert actor_args.save_state.sampler_dispatch_index == 6
        assert actor_args.save_state.next_nemo_gym_task_index == (
            trainer_counter if snapshot_counter is None else snapshot_counter
        )
        assert actor_args.last_checkpoint_path == str(final_snapshot)
        assert actor_args.restored_from_rollout_snapshot
        assert actor_args.rollout_checkpoint_load_metrics is not None
        assert {
            "snapshot_resolution_seconds",
            "dataloader_load_seconds",
            "tq_load_seconds",
        } <= actor_args.rollout_checkpoint_load_metrics.keys()

    def test_disabled_periodic_checkpointing_uses_trainer_anchor(
        self,
        patched_factories,  # noqa: F811
        tmp_path,
    ):
        ckpt_dir = tmp_path / "ckpts"
        step_3 = _write_checkpoint(
            ckpt_dir,
            3,
            _STEP_3_SAVE_STATE,
            dataloader_state={"fake_position": 3},
        )
        _write_periodic_snapshot(step_3)
        mc = _setup_master_config(str(ckpt_dir))
        mc.rollout_checkpointing = RolloutCheckpointConfig(
            snapshot_attempt_interval_s=None,
            restore_mode="latest",
        )

        actor_args, _ = setup_single_controller(mc, MagicMock(pad_token_id=0))

        assert actor_args.save_state.current_epoch == 1
        assert actor_args.save_state.sampler_dispatch_index is None
        assert actor_args.last_checkpoint_path == str(step_3)
        assert not actor_args.restored_from_rollout_snapshot

    def test_setup_fresh_start_passes_none_paths(
        self,
        patched_factories,  # noqa: F811
        tmp_path,
    ):
        ckpt_dir = tmp_path / "empty_ckpts"
        ckpt_dir.mkdir()
        mc = _setup_master_config(str(ckpt_dir))

        actor_args, _ = setup_single_controller(mc, MagicMock(pad_token_id=0))

        trainer_kwargs = patched_factories["_build_trainer"].call_args.kwargs
        assert trainer_kwargs["weights_path"] is None
        assert trainer_kwargs["optimizer_path"] is None
        assert actor_args.save_state == _initial_grpo_save_state()
        assert actor_args.last_checkpoint_path is None

    def test_setup_forwards_pretrained_checkpoint(
        self,
        patched_factories,  # noqa: F811
        tmp_path,
    ):
        mc = _setup_master_config(str(tmp_path / "ckpts"))
        pretrained = PretrainedCheckpointConfig(
            path="/some/ckpt", format="megatron_bridge"
        )
        mc.checkpointing.pretrained_checkpoint = pretrained

        setup_single_controller(mc, MagicMock(pad_token_id=0))

        assert mc.policy["pretrained_checkpoint"] == pretrained


def _make_int_dataloader() -> StatefulDataLoader:
    """8 ints, batch_size=2 → batches [0,1], [2,3], [4,5], [6,7]."""
    return StatefulDataLoader(
        list(range(8)),
        batch_size=2,
        shuffle=False,
        drop_last=True,
        num_workers=0,
    )


class TestDataloaderState:
    @pytest.mark.parametrize("shuffle", [False, True])
    def test_multiple_sources_resume_across_epoch_boundary(
        self, tmp_path: Path, shuffle: bool
    ) -> None:
        mc = _actor_master_config(
            tmp_path, max_num_steps=2, save_period=2, max_num_epochs=None
        )
        mc.async_rl.sampler = InOrderSamplerConfig(max_lookahead_versions=0)
        train: list[ResponseDatasetConfig] = [
            {"dataset_name": "short"},
            {"dataset_name": "long"},
        ]
        mc.data.update(
            use_multiple_dataloader=True,
            num_prompts_per_dataloader=1,
            custom_dataloader=(
                "examples.custom_dataloader.custom_dataloader.example_custom_dataloader"
            ),
            train=train,
            shuffle=shuffle,
            max_input_seq_length=None,
        )
        datasets = {
            task: [
                DatumSpec(
                    message_log=[],
                    length=1,
                    loss_multiplier=1.0,
                    extra_env_info=None,
                    idx=index,
                    task_name=task,
                )
                for index in range(size)
            ]
            for task, size in (("short", 2), ("long", 5))
        }

        def build(checkpoint: Path | None = None) -> MultipleDataloaderWrapper:
            loader = _build_training_dataloader(
                datasets,
                mc.data,
                num_prompts_per_step=2,
                recovery_checkpoint_path=str(checkpoint) if checkpoint else None,
            )
            assert isinstance(loader, MultipleDataloaderWrapper)
            return cloudpickle.loads(cloudpickle.dumps(loader))

        def ids(
            loader: MultipleDataloaderWrapper, steps: int
        ) -> list[list[tuple[str, int]]]:
            batches = [next(loader) for _ in range(steps)]
            return [list(zip(batch["task_name"], batch["idx"])) for batch in batches]

        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(42)
            dataloader = build()
            prefix = ids(dataloader, 2)
            assert all(
                [task for task, _ in batch] == ["short", "long"] for batch in prefix
            )
            _run_train_pump(mc, _make_actor_args(dataloader=dataloader))
            checkpoint = tmp_path / "checkpoints" / "step_2"
            assert {p.name for p in checkpoint.glob("train_dataloader*.pt")} == {
                "train_dataloader_short.pt",
                "train_dataloader_long.pt",
            }

            uninterrupted = ids(dataloader, 6)
            torch.manual_seed(123)
            assert ids(build(checkpoint), 6) == uninterrupted

            async def restore_without_native_metadata() -> None:
                actor = _ACTOR_CLS(
                    mc,
                    _make_actor_args(
                        dataloader=build(checkpoint),
                        last_checkpoint_path=str(checkpoint),
                    ),
                    SetupTimingMetrics(),
                )
                attach_rollout_checkpointing(actor)
                await actor._rollout_restorer._restore_replay_buffer()

            with pytest.raises(RuntimeError, match="requires native replay metadata"):
                asyncio.run(restore_without_native_metadata())

            async def restore_native_checkpoint() -> None:
                actor = _ACTOR_CLS(
                    mc,
                    _make_actor_args(dataloader=build(checkpoint)),
                    SetupTimingMetrics(),
                )
                ledger = RolloutRecoveryLedger()
                try:
                    async with actor._data_plane_checkpoint_barrier.mutation() as cut:
                        for task, source in datasets.items():
                            ledger.reserve_group(
                                cut,
                                group_id=task,
                                prompt_id="0",
                                prompt_payload=source[0],
                                expected_generations=2,
                                target_step=2,
                                start_weight_version=2,
                                admitted=True,
                            )
                    recovery_path = checkpoint / ROLLOUT_RECOVERY_STATE_FILENAME
                    torch.save(
                        build_rollout_recovery_state(
                            ledger,
                            batch_shortfall={},
                            steps_allowed_short=set(),
                            sampler_stamps_target_steps=True,
                        ),
                        recovery_path,
                    )
                    torch.save(
                        {"groups": []},
                        checkpoint / REPLAY_BUFFER_METADATA_FILENAME,
                    )
                    actor._resume = ResumeSource(
                        path=str(checkpoint),
                        data_plane_metadata={
                            **_data_plane_checkpoint_metadata(),
                            "forest_training": False,
                            "forest_execution_row_multiple": None,
                            "rollout_recovery_schema_version": ROLLOUT_RECOVERY_SCHEMA_VERSION,
                            "rollout_recovery_group_count": 2,
                            "rollout_recovery_payload_sha256": hashlib.sha256(
                                recovery_path.read_bytes()
                            ).hexdigest(),
                        },
                    )
                    mc.checkpointing.load_replay_buffer = True
                    attach_rollout_checkpointing(actor)
                    restored = await actor._rollout_restorer._restore_replay_buffer()
                    await actor._rollout_restorer._restore_recovery_ledger(
                        restored_replay_groups=restored
                    )
                    launch = AsyncMock()
                    await actor._rollout_restorer.redispatch_restored(
                        launch, AsyncMock()
                    )
                    assert launch.await_count == 2
                    dispatched = {
                        call.args[0]["task_name"]: call.args[0]["idx"]
                        for call in launch.await_args_list
                    }
                    assert dispatched == {"short": 0, "long": 0}
                    assert ids(actor._dataloader, 6) == uninterrupted
                finally:
                    actor._checkpointer.shutdown()

            asyncio.run(restore_native_checkpoint())

            train.reverse()
            with pytest.raises(ValueError, match="matching data configuration"):
                build(checkpoint)
            train.reverse()
            task_file = checkpoint / "train_dataloader_long.pt"
            torch.save({}, task_file)
            with pytest.raises(ValueError, match="nonempty dataloader state"):
                build(checkpoint)
            task_file.unlink()
            with pytest.raises(FileNotFoundError, match="train_dataloader_long"):
                build(checkpoint)

    def test_save_writes_dataloader_state(self, tmp_path):
        mc = _actor_master_config(tmp_path, max_num_steps=2, save_period=2)
        save_state = _initial_grpo_save_state()
        save_state.current_epoch = 3
        dataloader = _FakeDataloader(state={"fake_position": 7})

        _run_train_pump(
            mc, _make_actor_args(save_state=save_state, dataloader=dataloader)
        )

        ckpt_dir = tmp_path / "checkpoints"
        dl_state_path = ckpt_dir / "step_2" / "train_dataloader.pt"
        assert dl_state_path.exists()
        # The snapshot taken at save time round-trips through torch.save.
        assert torch.load(dl_state_path) == {"fake_position": 7}
        # current_epoch flows save_state → actor → training_info.json.
        assert _training_info(ckpt_dir, 2)["current_epoch"] == 3

    def test_stateful_dataloader_position_roundtrip(self, tmp_path):
        data_config = {"train": [{"dataset_name": "math_train"}]}
        dataloader = _make_int_dataloader()
        it = iter(dataloader)
        assert [next(it).tolist() for _ in range(2)] == [[0, 1], [2, 3]]

        step_dir = _write_checkpoint(
            tmp_path,
            5,
            _initial_grpo_save_state(),
            dataloader_state=dataloader.state_dict(),
            config={"data": {"train": [{"dataset_name": "math_train"}]}},
        )

        restored = _make_int_dataloader()
        load_dataloader_state(restored, str(step_dir), data_config)

        # Resumes at batch k+1, not from the top.
        assert next(iter(restored)).tolist() == [4, 5]

    def test_dataset_swap_skips_restore(self, tmp_path):
        dataloader = _make_int_dataloader()
        it = iter(dataloader)
        assert [next(it).tolist() for _ in range(2)] == [[0, 1], [2, 3]]

        step_dir = _write_checkpoint(
            tmp_path,
            5,
            _initial_grpo_save_state(),
            dataloader_state=dataloader.state_dict(),
            config={"data": {"train": [{"dataset_name": "old_dataset"}]}},
        )

        restored = _make_int_dataloader()
        load_dataloader_state(
            restored, str(step_dir), {"train": [{"dataset_name": "new_dataset"}]}
        )

        # Restore skipped on dataset swap: the new dataset starts from index 0.
        assert next(iter(restored)).tolist() == [0, 1]

    def test_setup_restores_dataloader_state(
        self,
        patched_factories,  # noqa: F811
        tmp_path,
    ):
        ckpt_dir = tmp_path / "ckpts"
        sentinel = {"fake_position": 123}
        _write_checkpoint(ckpt_dir, 3, _STEP_3_SAVE_STATE, dataloader_state=sentinel)
        mc = _setup_master_config(str(ckpt_dir))

        setup_single_controller(mc, MagicMock(pad_token_id=0))

        fake_dataloader = patched_factories["dataloader"]
        fake_dataloader.load_state_dict.assert_called_once()
        assert fake_dataloader.load_state_dict.call_args.args[0] == sentinel

    def test_setup_missing_dataloader_state_raises(
        self,
        patched_factories,  # noqa: F811
        tmp_path,
    ):
        # Checkpoint with training_info.json + policy/ but no
        # train_dataloader.pt. SC always writes it on save, so a missing file
        # means a corrupted checkpoint — setup must raise, not silently start
        # from a fresh dataloader position (matching GRPO's contract).
        ckpt_dir = tmp_path / "ckpts"
        _write_checkpoint(ckpt_dir, 3, _STEP_3_SAVE_STATE)
        mc = _setup_master_config(str(ckpt_dir))

        with pytest.raises(FileNotFoundError):
            setup_single_controller(mc, MagicMock(pad_token_id=0))

        patched_factories["dataloader"].load_state_dict.assert_not_called()


# ── replay buffer persistence ────────────────────────────────────────────────


def _matching_save_state() -> GRPOSaveState:
    """Return save state matching the default in-order actor config."""
    save_state = _initial_grpo_save_state()
    save_state.sampler_name = "in_order"
    return save_state


class TestReplayBufferPersistence:
    def test_checkpoint_capable_sampler_without_native_tq_is_rejected(self, tmp_path):
        mc = _actor_master_config(
            tmp_path,
            max_num_steps=2,
            save_period=2,
            buffer_checkpoint=True,
            data_plane_checkpoint=False,
        )

        with pytest.raises(
            ValueError,
            match="replay-checkpoint-capable sampler requires",
        ):
            _ACTOR_CLS(mc, _make_actor_args(), SetupTimingMetrics())

    def test_gated_sampler_writes_native_replay_metadata(self, tmp_path):
        mc = _actor_master_config(
            tmp_path,
            max_num_steps=2,
            save_period=2,
            buffer_checkpoint=False,
            data_plane_checkpoint=True,
        )
        buffer = _FakeTQBuffer()

        _run_train_pump(mc, _make_actor_args(tq_buffer=buffer))

        ckpt_dir = tmp_path / "checkpoints"
        assert (ckpt_dir / "step_2" / "training_info.json").exists()
        assert not (ckpt_dir / "step_2" / "replay_buffer.pt").exists()
        assert (ckpt_dir / "step_2" / REPLAY_BUFFER_METADATA_FILENAME).exists()
        assert buffer.metadata_state_dict_calls == [4]

    def test_run_restores_native_tq_replay_metadata_without_payload_reput(
        self, tmp_path
    ):
        ckpt_dir = tmp_path / "resume_ckpt"
        ckpt_dir.mkdir()
        sample_ids = ["g0-0", "g0-1", "g1-0", "g1-1"]
        groups = [
            {
                "meta": KVBatchMeta(
                    partition_id=_PARTITION_ID,
                    task_name=None,
                    sample_ids=[f"g{i}-0", f"g{i}-1"],
                    sequence_lengths=[16, 16],
                    tags=[
                        {"weight_version": 0, GROUP_ID_TAG: f"g{i}"},
                        {"weight_version": 0, GROUP_ID_TAG: f"g{i}"},
                    ],
                ),
                "start_weight": 0,
                "end_weight": 0,
                "target_step": i,
                "group_id": f"g{i}",
            }
            for i in range(2)
        ]
        envelope = {"groups": groups}
        torch.save(envelope, ckpt_dir / REPLAY_BUFFER_METADATA_FILENAME)
        tq_metadata = _data_plane_checkpoint_metadata(group_count=2)
        mc = _actor_master_config(
            tmp_path,
            max_num_steps=0,
            buffer_checkpoint=True,
            data_plane_checkpoint=True,
        )
        buffer = _FakeTQBuffer(load_return=2)
        save_state = _matching_save_state()
        save_state.sampler_dispatch_index = 1

        actor, result = _run_actor_run(
            mc,
            _make_actor_args(
                tq_buffer=buffer,
                dp_client=_FakeDPClient(sample_ids=sample_ids),
                last_checkpoint_path=str(ckpt_dir),
                data_plane_checkpoint_metadata=tq_metadata,
                save_state=save_state,
            ),
        )

        assert buffer.load_calls == [
            {
                "state": envelope,
                "max_groups": 4,
                "expected_partition_id": _PARTITION_ID,
                "expected_group_size": 2,
                "expected_manifest_digest": "digest-1",
            }
        ]
        assert actor._buffer_capacity._value == 2
        assert result["train_steps"] == 0
        # run()'s finally must tear the synchronizer down exactly once.
        assert actor._weight_synchronizer.shutdown_count == 1

    @pytest.mark.parametrize(
        ("checkpointing_enabled", "save_data_plane"),
        [(True, True), (False, True), (False, False)],
    )
    def test_replay_free_restore_discards_rows_and_queues_original_prompt(
        self, tmp_path, checkpointing_enabled, save_data_plane
    ):
        ckpt_dir = tmp_path / "resume_ckpt"
        ckpt_dir.mkdir()
        group = {
            "meta": KVBatchMeta(
                partition_id=_PARTITION_ID,
                task_name=None,
                sample_ids=["g0-0", "g0-1"],
                sequence_lengths=[16, 16],
                tags=[
                    {"weight_version": 0, "prompt_idx": 1},
                    {"weight_version": 0, "prompt_idx": 1},
                ],
            ),
            "start_weight": 0,
            "end_weight": 0,
            "target_step": 3,
            "group_id": "g0",
        }
        envelope = {"groups": [group]}
        torch.save(envelope, ckpt_dir / REPLAY_BUFFER_METADATA_FILENAME)
        mc = _actor_master_config(
            tmp_path,
            enabled=checkpointing_enabled,
            max_num_steps=0,
            buffer_checkpoint=True,
            data_plane_checkpoint=save_data_plane,
            load_replay_buffer=False,
        )
        buffer = _FakeTQBuffer(load_return=1)

        class RecordingRolloutManager(_FakeRolloutManager):
            def reserve_prompt_group(
                self,
                cut: DataPlaneMutationCut,
                input_sample: dict[str, Any],
                *,
                target_step: Optional[int],
                admitted: bool = True,
                admission_id: Optional[str] = None,
            ) -> str:
                super().reserve_prompt_group(
                    cut,
                    input_sample,
                    target_step=target_step,
                    admitted=admitted,
                    admission_id=admission_id,
                )
                return self.recovery_ledger.reserve_group(
                    cut,
                    prompt_id=str(input_sample["idx"]),
                    prompt_payload=input_sample,
                    expected_generations=2,
                    target_step=target_step,
                    start_weight_version=0,
                    admitted=admitted,
                    admission_id=admission_id,
                ).group_id

        rollout_manager = RecordingRolloutManager()
        rollout_manager.generate_and_push = AsyncMock()
        dataloader = _FakeDataloader(
            dataset=[{"idx": 0}, {"idx": 1, "message_log": ["fresh"]}]
        )

        async def _restore() -> Any:
            actor = _ACTOR_CLS(
                mc,
                _make_actor_args(
                    tq_buffer=buffer,
                    rollout_manager=rollout_manager,
                    dataloader=dataloader,
                    dp_client=_FakeDPClient(sample_ids=["g0-0", "g0-1"]),
                    last_checkpoint_path=str(ckpt_dir),
                    data_plane_checkpoint_metadata=(
                        _data_plane_checkpoint_metadata(group_count=1)
                    ),
                ),
                SetupTimingMetrics(),
            )
            restored = await actor._rollout_restorer._restore_replay_buffer()
            await actor._rollout_restorer._restore_recovery_ledger(
                restored_replay_groups=restored
            )
            # What _run_pumps does with restore's answer: dispatch through the
            # ledger, the only dispatch that can launch the queued groups.
            assert actor._rollout_restorer._requires_recovery_dispatch
            actor._rollout_recovery_enabled = True
            assert actor._buffer_capacity._value == 4
            actor._rollout_permitted.set()
            try:
                await asyncio.wait_for(actor._rollout_pump(), timeout=5)
            finally:
                actor._checkpointer.shutdown()
            return actor

        actor = asyncio.run(_restore())

        assert buffer.remove_calls == [{"idxs": [0], "remove_in_dp": True}]
        rollout_manager.generate_and_push.assert_awaited_once()
        dispatch = rollout_manager.generate_and_push.await_args
        assert dispatch.args == ({"idx": 1, "message_log": ["fresh"]},)
        assert dispatch.kwargs["target_step"] == 3
        assert dispatch.kwargs["lineage_group_id"] in {
            group.group_id for group in rollout_manager.recovery_ledger.groups()
        }
        assert actor._buffer_capacity._value == 3
        assert rollout_manager.reserved_prompts == [
            {
                "prompt": {"idx": 1, "message_log": ["fresh"]},
                "target_step": 3,
                "admitted": True,
            }
        ]

    @pytest.mark.parametrize(
        ("dataset_idx", "extra_info", "expected_error"),
        [
            (99, {}, "different prompt identity"),
            (True, {}, "different prompt identity"),
            (
                1,
                {
                    QUEUE_PROMPT_REF: {
                        "group_id": "g0",
                        "sample_id": "1",
                        "task_name": "old",
                    }
                },
                "resolved task_name",
            ),
            (
                1,
                {
                    QUEUE_PROMPT_REF: {
                        "group_id": "g0",
                        "sample_id": "1",
                        "task_name": "old",
                    },
                    QUEUE_DEQUEUE_VERSION: 2,
                    QUEUE_TRAIN_VERSION: 3,
                },
                "resolved task_name",
            ),
        ],
        ids=["different-index", "boolean-index", "queued-task", "prefetched-task"],
    )
    def test_replay_free_restore_rejects_changed_prompt_identity(
        self, dataset_idx, extra_info, expected_error
    ):
        actor = object.__new__(_ACTOR_CLS)
        actor._dataloader = _FakeDataloader(
            dataset=[{"idx": 0}, {"idx": dataset_idx, "task_name": "new"}]
        )
        actor._data_plane_checkpoint_barrier = DataPlaneCheckpointBarrier()
        actor._rollout_manager = _FakeRolloutManager()
        attach_rollout_checkpointing(actor)
        actor._rollout_restorer._groups_to_regenerate = [
            {
                "meta": KVBatchMeta(
                    partition_id=_PARTITION_ID,
                    task_name=None,
                    sample_ids=["g0-0", "g0-1"],
                    tags=[{"prompt_idx": 1}, {"prompt_idx": 1}],
                    extra_info=extra_info,
                ),
                "target_step": 3,
                "group_id": "g0",
            }
        ]

        async def regenerate() -> None:
            async with actor._data_plane_checkpoint_barrier.mutation() as cut:
                attach_rollout_checkpointing(actor)
                await actor._rollout_restorer._queue_replay_groups_for_regeneration(cut)

        with pytest.raises(ValueError, match=expected_error):
            asyncio.run(regenerate())
        assert actor._rollout_manager.reserved_prompts == []

    def test_restored_permits_are_released_by_a_live_pump(self, tmp_path):
        # The restore takes one capacity permit per group; a running pump must
        # give them all back. Every other restore test uses max_num_steps=0,
        # so the pump body never runs and a regression that leaks restored
        # permits (starving the rollout pump) would go unnoticed.
        # K == max_buffered_rollouts here, which also covers the full-capacity
        # acquisition shape.
        ckpt_dir = tmp_path / "resume_ckpt"
        ckpt_dir.mkdir()
        sample_ids = [f"g{i}-{j}" for i in range(4) for j in range(2)]
        groups = [
            {
                "meta": KVBatchMeta(
                    partition_id=_PARTITION_ID,
                    task_name=None,
                    sample_ids=[f"g{i}-0", f"g{i}-1"],
                    sequence_lengths=[16, 16],
                    # Has to agree with "group_id" below: this test is the one
                    # restore case that actually runs the pump body, and the
                    # pump cross-checks the ids it selects against the
                    # training claims the restore created.
                    tags=[
                        {"weight_version": 0, GROUP_ID_TAG: f"g{i}"},
                        {"weight_version": 0, GROUP_ID_TAG: f"g{i}"},
                    ],
                ),
                "start_weight": 0,
                "end_weight": 0,
                "target_step": None,
                "group_id": f"g{i}",
            }
            for i in range(4)
        ]
        torch.save({"groups": groups}, ckpt_dir / REPLAY_BUFFER_METADATA_FILENAME)
        tq_metadata = _data_plane_checkpoint_metadata(group_count=4)
        mc = _actor_master_config(
            tmp_path,
            max_num_steps=2,
            save_period=2,
            buffer_checkpoint=True,
            data_plane_checkpoint=True,
        )
        buffer = _FakeTQBuffer(load_return=4)

        actor = _run_restore_then_train_pump(
            mc,
            _make_actor_args(
                tq_buffer=buffer,
                dp_client=_FakeDPClient(sample_ids=sample_ids),
                last_checkpoint_path=str(ckpt_dir),
                data_plane_checkpoint_metadata=tq_metadata,
            ),
            restored_groups=groups,
        )

        assert len(buffer.load_calls) == 1
        assert actor._train_steps == 2
        # Restore drained the semaphore to 0; the pump released one permit per
        # selected group (2 steps x 2 prompt groups), so all 4 came back.
        assert actor._buffer_capacity._value == 4

    @pytest.mark.parametrize(
        ("actual_sample_ids", "error_fragment"),
        [
            (["g0-0"], r"missing=\['g0-1'\]"),
            (
                ["g0-0", "g0-1", "orphan-0"],
                r"unexpected=\['orphan-0'\]",
            ),
            # Step padding copies belong only in rollout snapshots.
            (
                ["g0-0", "g0-1", "g0-0_pad0"],
                r"unexpected=\['g0-0_pad0'\]",
            ),
        ],
    )
    def test_native_restore_rejects_tq_inventory_mismatch(
        self, tmp_path, actual_sample_ids, error_fragment
    ):
        ckpt_dir = tmp_path / "resume_ckpt"
        ckpt_dir.mkdir()
        envelope = {
            "groups": [
                {
                    "meta": KVBatchMeta(
                        partition_id=_PARTITION_ID,
                        task_name=None,
                        sample_ids=["g0-0", "g0-1"],
                        sequence_lengths=[16, 16],
                        tags=[
                            {"weight_version": 0, GROUP_ID_TAG: "g0"},
                            {"weight_version": 0, GROUP_ID_TAG: "g0"},
                        ],
                    ),
                    "start_weight": 0,
                    "end_weight": 0,
                    "target_step": 0,
                    "group_id": "g0",
                }
            ]
        }
        torch.save(envelope, ckpt_dir / REPLAY_BUFFER_METADATA_FILENAME)
        tq_metadata = _data_plane_checkpoint_metadata(group_count=1)
        mc = _actor_master_config(
            tmp_path,
            max_num_steps=0,
            buffer_checkpoint=True,
            data_plane_checkpoint=True,
        )
        dp_client = _FakeDPClient(sample_ids=actual_sample_ids)

        with pytest.raises(RuntimeError, match=error_fragment):
            _run_actor_run(
                mc,
                _make_actor_args(
                    tq_buffer=_FakeTQBuffer(load_return=1),
                    dp_client=dp_client,
                    last_checkpoint_path=str(ckpt_dir),
                    data_plane_checkpoint_metadata=tq_metadata,
                ),
            )
        # A full checkpoint never deletes rows it does not expect.
        assert dp_client.clear_calls == []

    def test_snapshot_restore_clears_step_padding_copies(self, tmp_path):
        """A Forest resume from a rollout snapshot deletes mid-step padding copies."""
        ckpt_dir = tmp_path / "resume_ckpt"
        ckpt_dir.mkdir()
        envelope = {
            "groups": [
                {
                    "meta": KVBatchMeta(
                        partition_id=_PARTITION_ID,
                        task_name=None,
                        sample_ids=["g0-0", "g0-1"],
                        sequence_lengths=[16, 16],
                        tags=[
                            {"weight_version": 0, GROUP_ID_TAG: "g0"},
                            {"weight_version": 0, GROUP_ID_TAG: "g0"},
                        ],
                    ),
                    "start_weight": 0,
                    "end_weight": 0,
                    "target_step": 0,
                    "group_id": "g0",
                }
            ]
        }
        torch.save(envelope, ckpt_dir / REPLAY_BUFFER_METADATA_FILENAME)
        tq_metadata = _data_plane_checkpoint_metadata(group_count=1) | {
            "forest_training": True,
            "forest_execution_row_multiple": 1,
        }
        mc = _actor_master_config(
            tmp_path,
            max_num_steps=0,
            buffer_checkpoint=True,
            data_plane_checkpoint=True,
        )
        mc.token_capture.forest = ForestConfig(enabled=True)
        copy = forest_step_padding_id("g0-0", 0)
        dp_client = _FakeDPClient(sample_ids=["g0-0", "g0-1", copy])
        args = dataclasses.replace(
            _make_actor_args(
                tq_buffer=_FakeTQBuffer(load_return=1),
                dp_client=dp_client,
                last_checkpoint_path=str(ckpt_dir),
                data_plane_checkpoint_metadata=tq_metadata,
            ),
            restored_from_rollout_snapshot=True,
        )

        async def _restore() -> int:
            actor = _ACTOR_CLS(mc, args, SetupTimingMetrics())
            try:
                return await actor._rollout_restorer._restore_replay_buffer()
            finally:
                actor._checkpointer.shutdown()

        assert asyncio.run(_restore()) == 1
        assert dp_client.clear_calls == [([copy], _PARTITION_ID)]

    def test_native_replay_metadata_requires_setup_side_tq_restore(self, tmp_path):
        ckpt_dir = tmp_path / "resume_ckpt"
        ckpt_dir.mkdir()
        torch.save({"groups": []}, ckpt_dir / REPLAY_BUFFER_METADATA_FILENAME)
        mc = _actor_master_config(
            tmp_path,
            max_num_steps=0,
            buffer_checkpoint=True,
            data_plane_checkpoint=True,
        )

        with pytest.raises(RuntimeError, match="native TQ checkpoint was not restored"):
            _run_actor_run(
                mc,
                _make_actor_args(last_checkpoint_path=str(ckpt_dir)),
            )

    def test_native_replay_metadata_rejects_group_count_mismatch(self, tmp_path):
        ckpt_dir = tmp_path / "resume_ckpt"
        ckpt_dir.mkdir()
        torch.save({"groups": []}, ckpt_dir / REPLAY_BUFFER_METADATA_FILENAME)
        mc = _actor_master_config(
            tmp_path,
            max_num_steps=0,
            buffer_checkpoint=True,
            data_plane_checkpoint=True,
        )
        buffer = _FakeTQBuffer()

        with pytest.raises(ValueError, match="group count does not match"):
            _run_actor_run(
                mc,
                _make_actor_args(
                    tq_buffer=buffer,
                    last_checkpoint_path=str(ckpt_dir),
                    data_plane_checkpoint_metadata=_data_plane_checkpoint_metadata(
                        group_count=2
                    ),
                ),
            )

        assert buffer.load_calls == []

    def test_run_missing_native_replay_metadata_starts_empty(self, tmp_path):
        ckpt_dir = tmp_path / "resume_ckpt"
        ckpt_dir.mkdir()
        mc = _actor_master_config(
            tmp_path,
            max_num_steps=0,
            buffer_checkpoint=True,
            data_plane_checkpoint=True,
        )
        buffer = _FakeTQBuffer()

        actor, _ = _run_actor_run(
            mc,
            _make_actor_args(tq_buffer=buffer, last_checkpoint_path=str(ckpt_dir)),
        )

        assert buffer.load_calls == []
        assert actor._buffer_capacity._value == 4  # zero permits consumed

    def test_run_restores_native_replay_state_with_in_order_sampler(self, tmp_path):
        ckpt_dir = tmp_path / "resume_ckpt"
        ckpt_dir.mkdir()
        envelope = {"groups": []}
        torch.save(envelope, ckpt_dir / REPLAY_BUFFER_METADATA_FILENAME)
        mc = _actor_master_config(
            tmp_path,
            max_num_steps=0,
            buffer_checkpoint=False,
            data_plane_checkpoint=True,
        )
        buffer = _FakeTQBuffer()

        _run_actor_run(
            mc,
            _make_actor_args(
                tq_buffer=buffer,
                last_checkpoint_path=str(ckpt_dir),
                save_state=_matching_save_state(),
                data_plane_checkpoint_metadata=_data_plane_checkpoint_metadata(),
            ),
        )

        assert buffer.load_calls == [
            {
                "state": envelope,
                "max_groups": 4,
                "expected_partition_id": _PARTITION_ID,
                "expected_group_size": 2,
                "expected_manifest_digest": "digest-1",
            }
        ]


# ── replacement reserve persistence ──────────────────────────────────────────


class TestReplacementReservePersistence:
    @pytest.mark.parametrize("schema", [2, 3, 4, 5])
    def test_missing_reserve_is_legacy_only(self, tmp_path: Path, schema: int) -> None:
        actor = _ACTOR_CLS(
            _actor_master_config(tmp_path), _make_actor_args(), SetupTimingMetrics()
        )
        actor._resume = ResumeSource(
            path=str(tmp_path),
            data_plane_metadata={"rollout_recovery_schema_version": schema},
        )
        attach_rollout_checkpointing(actor)
        try:
            if schema >= 5:
                with pytest.raises(FileNotFoundError, match="replacement_reserve"):
                    asyncio.run(actor._rollout_restorer._restore_spare_prompts())
            else:
                asyncio.run(actor._rollout_restorer._restore_spare_prompts())
            assert list(actor._rollout_runtime.replacement_reserve) == []
        finally:
            actor._checkpointer.shutdown()

    """The spare-prompt pool has to survive a restart, or the batch is lost.

    Diverting a batch into the pool advances the dataloader, so the dataloader state
    the checkpoint saves already records those prompts as consumed while they exist
    only in memory. Resuming without them leaves a run whose iterator is positioned
    past a batch nobody holds, and `_drain_reserve_into_steps` cannot get it back --
    it only recovers spares held by the process that diverted them.
    """

    def test_save_writes_the_pooled_spares(self, tmp_path):
        mc = _actor_master_config(tmp_path, max_num_steps=2, save_period=2)

        actor = _run_train_pump(
            mc,
            _make_actor_args(),
            seed=lambda a: a._rollout_runtime.replacement_reserve.extend(
                ["spare0", "spare1"]
            ),
        )

        reserve_path = tmp_path / "checkpoints" / "step_2" / "replacement_reserve.pt"
        assert reserve_path.exists()
        assert torch.load(reserve_path, weights_only=False) == {
            "replacement": ["spare0", "spare1"],
            "filtered": [],
        }
        # Saved, not consumed: the pool the run continues with is untouched.
        assert list(actor._rollout_runtime.replacement_reserve) == ["spare0", "spare1"]

    def test_save_writes_an_empty_reserve(self, tmp_path):
        """New checkpoints distinguish an empty pool from a missing sidecar."""
        mc = _actor_master_config(tmp_path, max_num_steps=2, save_period=2)

        _run_train_pump(mc, _make_actor_args())

        step_dir = tmp_path / "checkpoints" / "step_2"
        assert step_dir.exists()
        assert torch.load(step_dir / "replacement_reserve.pt", weights_only=False) == {
            "replacement": [],
            "filtered": [],
        }

    def test_run_restores_the_pooled_spares(self, tmp_path):
        ckpt_dir = tmp_path / "resume_ckpt"
        ckpt_dir.mkdir()
        torch.save(["spare0", "spare1"], ckpt_dir / "replacement_reserve.pt")
        mc = _actor_master_config(tmp_path, max_num_steps=0)

        actor = _run_reserve_restore(
            mc,
            _make_actor_args(
                last_checkpoint_path=str(ckpt_dir),
                save_state=_matching_save_state(),
            ),
        )

        assert list(actor._rollout_runtime.replacement_reserve) == ["spare0", "spare1"]

    def test_run_restores_the_pool_when_replay_metadata_is_absent(self, tmp_path):
        """An empty replay restore must not suppress the independent spare pool.

        Spares never reached `admit`, so they carry no target-step stamp and nothing
        about them depends on replay metadata. Skipping them here would strand the
        batch permanently even though starting with an empty replay index is valid.
        """
        ckpt_dir = tmp_path / "resume_ckpt"
        ckpt_dir.mkdir()
        # One spare is less than num_prompts_per_step, so the full run() path here
        # holds it back rather than draining it, and the pool is still observable.
        torch.save(["spare0"], ckpt_dir / "replacement_reserve.pt")
        mc = _actor_master_config(tmp_path, max_num_steps=0)
        buffer = _FakeTQBuffer(load_return=2)

        actor, _ = _run_actor_run(
            mc,
            _make_actor_args(
                tq_buffer=buffer,
                last_checkpoint_path=str(ckpt_dir),
                save_state=_matching_save_state(),
            ),
        )

        assert buffer.load_calls == []
        assert list(actor._rollout_runtime.replacement_reserve) == ["spare0"]

    def test_run_without_a_reserve_file_starts_with_an_empty_pool(self, tmp_path):
        """A checkpoint predating this file, or any run that never diverted."""
        ckpt_dir = tmp_path / "resume_ckpt"
        ckpt_dir.mkdir()
        mc = _actor_master_config(tmp_path, max_num_steps=0)

        actor, _ = _run_actor_run(
            mc,
            _make_actor_args(
                last_checkpoint_path=str(ckpt_dir),
                save_state=_matching_save_state(),
            ),
        )

        assert list(actor._rollout_runtime.replacement_reserve) == []
