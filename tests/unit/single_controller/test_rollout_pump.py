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

"""End-to-end test: SC._rollout_pump writes the expected rows to TQ."""

from __future__ import annotations

import asyncio
from collections import deque
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest
import ray
import torch

from nemo_rl.algorithms.async_utils.replay_buffer import (
    CheckpointMutationKind,
    DataPlaneCheckpointBarrier,
    DataPlaneMutationCut,
    TQReplayBuffer,
)
from nemo_rl.algorithms.async_utils.staleness_sampler import (
    InOrderSampler,
    ReadyFirstSampler,
    WeightFifoSampler,
    WindowedSampler,
    WindowedSamplerConfig,
)
from nemo_rl.algorithms.grpo import GRPOConfig, _initial_grpo_save_state
from nemo_rl.algorithms.loss import ClippedPGLossConfig
from nemo_rl.algorithms.metric_utils import SetupTimingMetrics
from nemo_rl.algorithms.single_controller import (
    RolloutRuntimeState,
    SingleControllerActor,
)
from nemo_rl.algorithms.single_controller_utils.config import (
    AsyncRLConfig,
    MasterConfig,
    RolloutRecoveryConfig,
)
from nemo_rl.algorithms.single_controller_utils.setup import SingleControllerActorArgs
from nemo_rl.algorithms.single_controller_utils.utils import (
    BelowValidFractionGroup,
    ZeroVarianceGroup,
)
from nemo_rl.data.interfaces import DatumSpec
from nemo_rl.distributed.batched_data_dict import BatchedDataDict
from nemo_rl.experience.rollout_manager import RolloutManager, RolloutOutcome
from nemo_rl.experience.rollout_reassembler import FinalizedGroup
from nemo_rl.experience.rollout_recovery import (
    RolloutRecoveryLedger,
    RolloutRecoveryState,
    build_rollout_recovery_state,
    parse_rollout_recovery_state,
)
from nemo_rl.utils.checkpoint import CheckpointingConfig
from nemo_rl.utils.logger import LoggerConfig

# Reuse fixtures from the experience tests; same shape as test_async_rollout_manager.
from tests.unit.experience.test_rollout_manager import (
    single_multi_step_calculator_input_sample,  # noqa: F401
)
from tests.unit.experience.test_rollouts import (
    initial_multi_step_calculator_batch,  # noqa: F401
    multi_step_calculator_environment,  # noqa: F401
    multi_step_setup_vllm_async,  # noqa: F401
    rollout_cluster,  # noqa: F401
    rollout_tokenizer,  # noqa: F401
)
from tests.unit.single_controller._dp_fakes import (
    _BULK_FIELDS,
    _PARTITION_ID,
    _SyncDPAdapter,
    _TQActor,
)
from tests.unit.single_controller._rollout_checkpoints import (
    attach_rollout_checkpointing,
)
from tests.unit.single_controller.test_finalizer_lifecycle import (
    _DataPlaneClient,
    _request,
    _signal_result,
)


def _failure_cfg(
    *,
    on_dropped_prompt: str = "shrink",
    max_replacement_attempts: int = 1,
    replacement_reserve_prompts: int = 1,
    min_step_batch_fraction: float = 0.9,
) -> SimpleNamespace:
    """The rollout_failure block the pump reads, defaulted to today's behaviour."""
    return SimpleNamespace(
        on_dropped_prompt=on_dropped_prompt,
        max_replacement_attempts=max_replacement_attempts,
        replacement_reserve_prompts=replacement_reserve_prompts,
        min_step_batch_fraction=min_step_batch_fraction,
    )


def _init_pump_ledgers(ctrl: Any) -> None:
    """Set the per-step bookkeeping the pump reads unconditionally.

    Empty is the neutral state, so tests that do not care about these can call this
    and forget them. They are collected here because every hand-built controller in
    this file needs all of them, and a field added to only some of the builders is a
    missing attribute rather than a wrong answer.
    """
    if not hasattr(ctrl, "_rollout_runtime"):
        ctrl._rollout_runtime = RolloutRuntimeState()
    ctrl._rollout_runtime.batch_shortfall = {}
    ctrl._batch_replacements = {}
    ctrl._batch_promotions = {}
    ctrl._rollout_runtime.sampler_stamps_target_steps = False
    # _step_assembler is a cached_property; leaving it unbuilt lets it seed from the
    # controller once the builder has set the sampler, config and runtime it reads.
    # Empty means the legacy (non-token-capture) dispatch path.
    ctrl._finalizer_actors = []
    ctrl._rollout_runtime.replacement_reserve = deque()
    ctrl._rollout_recovery_enabled = False
    # Dynamic sampling off: the filter never fires, so no test here draws on its
    # budget unless it opts in.
    ctrl._dynamic_sampling_enabled = False
    ctrl._is_ppo = False
    ctrl._filtered_spares_claimed = 0
    ctrl._filtered_prompt_budget = 0
    ctrl._rollout_runtime.filtered_reserve = deque()
    ctrl._filtered_prompts_by_step = {}
    ctrl._rollout_runtime.steps_allowed_short = set()
    ctrl._dataloader_exhausted = False
    ctrl._rollout_slot_waiters = 0
    ctrl._rollout_permitted_waiters = 0
    ctrl._buffer_capacity_waiters = 0
    ctrl._rollout_completion_durations_s = deque(maxlen=10_000)
    ctrl._rollout_queue_wait_durations_s = deque(maxlen=10_000)


class _PausingMutationBarrier(DataPlaneCheckpointBarrier):
    """Hold a mutation after its body so a concurrent checkpoint can be observed."""

    def __init__(self) -> None:
        super().__init__()
        self.mutation_applied = asyncio.Event()
        self.release_mutation = asyncio.Event()

    @asynccontextmanager
    async def mutation(
        self, kind: CheckpointMutationKind = "other"
    ) -> AsyncIterator[DataPlaneMutationCut]:
        async with super().mutation(kind) as cut:
            yield cut
            self.mutation_applied.set()
            await self.release_mutation.wait()


class _RecordingBuffer:
    """TQReplayBuffer stand-in recording the target_step of each reserve.

    Seeded entries stand for groups whose rollout has already finished; anything the
    pump reserves during the test is in flight and so unready, as in the real buffer.
    """

    def __init__(
        self,
        target_step_list: list[int | None] | None = None,
        ready_list: list[bool] | None = None,
    ) -> None:
        self.target_step_list: list[int | None] = list(target_step_list or [])
        self.ready_list: list[bool] = (
            list(ready_list)
            if ready_list is not None
            else [True] * len(self.target_step_list)
        )

    def reserve(self, *, target_step: int | None) -> None:
        self.target_step_list.append(target_step)
        self.ready_list.append(False)

    def count_for_target_step(self, target_step: int) -> int:
        return sum(1 for target in self.target_step_list if target == target_step)

    # The real thing, so the pump tests exercise the promotion the controller ships
    # rather than a second implementation of it that could drift.
    promote_ready_group = TQReplayBuffer.promote_ready_group


class _RecordingRolloutManager:
    def __init__(self, buffer: _RecordingBuffer) -> None:
        self._buffer = buffer

    async def generate_and_push(
        self,
        prompt: Any,
        *,
        target_step: int | None = None,
        inflight_registry: dict[str, tuple[asyncio.Task[None], int]] | None = None,
        replacement_index: int = 0,
    ) -> None:
        del prompt, inflight_registry, replacement_index
        self._buffer.reserve(target_step=target_step)


@pytest.mark.parametrize(
    ("make_sampler", "expected_target_steps"),
    [
        # weight_fifo gates but does not stamp target_step.
        (lambda buf: WeightFifoSampler(buf, max_staleness_versions=1), [None, None]),
        # in_order stamps the dispatch index as target_step.
        (lambda buf: InOrderSampler(buf, max_lookahead_versions=1), [0, 1]),
    ],
)
def test_rollout_pump_stamps_target_steps(
    make_sampler,
    expected_target_steps: list[int | None],
) -> None:
    buffer = _RecordingBuffer()
    controller_cls = SingleControllerActor.__ray_metadata__.modified_class
    ctrl = object.__new__(controller_cls)
    ctrl._rollout_runtime = RolloutRuntimeState()
    ctrl._buffer = buffer
    ctrl._async_cfg = SimpleNamespace(
        max_inflight_prompts=2,
        diagnostics=False,
        rollout_failure=_failure_cfg(),
    )
    ctrl._master_config = SimpleNamespace(
        grpo=GRPOConfig.model_construct(max_num_epochs=1)
    )
    ctrl._algo_cfg = ctrl._master_config.grpo
    ctrl._rollout_manager = _RecordingRolloutManager(buffer)
    ctrl._finalizer_actors = []
    # The sampler owns admission + target_step stamping (the dispatch counter
    # lives on the sampler, not the actor).
    ctrl._sampler = make_sampler(buffer)
    prompt_batch = BatchedDataDict(
        {"message_log": [[{"role": "user", "content": "prompt"}]]}
    )
    ctrl._dataloader = [prompt_batch, prompt_batch]
    ctrl._rollout_permitted = asyncio.Event()
    ctrl._rollout_permitted.set()
    ctrl._rollout_exhausted = asyncio.Event()
    ctrl._buffer_capacity = asyncio.Semaphore(2)
    ctrl._inflight_rollouts = 0
    ctrl._inflight_by_group_id = {}
    ctrl._dispatched_rollouts = set()
    ctrl._trainer_version = 0
    ctrl._current_epoch = 0
    _init_pump_ledgers(ctrl)

    asyncio.run(ctrl._rollout_pump())

    assert buffer.target_step_list == expected_target_steps
    assert ctrl._rollout_exhausted.is_set()


@pytest.mark.parametrize(
    ("outcome", "expect_permit_released"),
    [
        # A committed group transfers permit ownership to the train pump, which
        # releases it after consuming the group.
        (RolloutOutcome.COMMITTED, False),
        # A skipped prompt never reaches the buffer, so the train pump will never
        # see it and the dispatcher must release the permit itself. Getting this
        # wrong leaks one backpressure slot per skipped prompt until the pump wedges.
        (RolloutOutcome.SKIPPED, True),
    ],
)
def test_rollout_pump_releases_capacity_only_for_uncommitted_prompts(
    outcome: RolloutOutcome, expect_permit_released: bool
) -> None:
    class _OutcomeRolloutManager:
        async def generate_and_push(
            self,
            prompt: Any,
            *,
            target_step: int | None = None,
            inflight_registry: dict[str, Any] | None = None,
            replacement_index: int = 0,
        ) -> RolloutOutcome:
            del prompt, target_step, inflight_registry, replacement_index
            return outcome

    controller_cls = SingleControllerActor.__ray_metadata__.modified_class
    ctrl = object.__new__(controller_cls)
    ctrl._rollout_runtime = RolloutRuntimeState()
    ctrl._async_cfg = SimpleNamespace(
        max_inflight_prompts=2, diagnostics=False, rollout_failure=_failure_cfg()
    )
    ctrl._master_config = SimpleNamespace(
        grpo=GRPOConfig.model_construct(max_num_epochs=1)
    )
    ctrl._algo_cfg = ctrl._master_config.grpo
    ctrl._rollout_manager = _OutcomeRolloutManager()
    ctrl._sampler = WindowedSampler(None, max_staleness_versions=1)
    ctrl._dataloader = [
        BatchedDataDict({"message_log": [[{"role": "user", "content": "prompt"}]]})
    ]
    ctrl._rollout_permitted = asyncio.Event()
    ctrl._rollout_permitted.set()
    ctrl._rollout_exhausted = asyncio.Event()
    ctrl._buffer_capacity = asyncio.Semaphore(2)
    ctrl._inflight_rollouts = 0
    ctrl._dispatched_rollouts = set()
    ctrl._trainer_version = 0
    ctrl._current_epoch = 0
    ctrl._inflight_by_group_id = {}
    _init_pump_ledgers(ctrl)

    asyncio.run(ctrl._rollout_pump())

    # One prompt was dispatched out of a semaphore sized 2.
    expected = 2 if expect_permit_released else 1
    assert ctrl._buffer_capacity._value == expected
    assert ctrl._inflight_rollouts == 0


def test_reserved_admission_rejects_an_occupied_target_step() -> None:
    """A stale sampler cursor must not silently discard newly yielded prompts."""
    buffer = _RecordingBuffer([0])
    controller_cls = SingleControllerActor.__ray_metadata__.modified_class
    ctrl = object.__new__(controller_cls)
    ctrl._rollout_runtime = RolloutRuntimeState()
    ctrl._buffer = buffer
    ctrl._rollout_manager = SimpleNamespace(
        mark_prompt_group_admitted=MagicMock(),
        discard_prompt_group=MagicMock(),
    )
    ctrl._sampler = InOrderSampler(buffer, max_lookahead_versions=0)
    ctrl._trainer_version = 0
    ctrl._data_plane_checkpoint_barrier = DataPlaneCheckpointBarrier()

    with pytest.raises(RuntimeError, match="already contains 1 group"):
        asyncio.run(ctrl._admit_reserved_prompt_groups(["new-group"]))

    assert buffer.target_step_list == [0]
    ctrl._rollout_manager.mark_prompt_group_admitted.assert_not_called()
    ctrl._rollout_manager.discard_prompt_group.assert_not_called()


def test_non_recovery_reserve_drain_rejects_an_occupied_target_step() -> None:
    """The ordinary spare-pool admission enforces the same cursor invariant."""
    buffer = _RecordingBuffer([0])
    controller_cls = SingleControllerActor.__ray_metadata__.modified_class
    ctrl = object.__new__(controller_cls)
    ctrl._rollout_runtime = RolloutRuntimeState()
    ctrl._algo_cfg = SimpleNamespace(num_prompts_per_step=1)
    ctrl._buffer = buffer
    ctrl._rollout_runtime.replacement_reserve = deque([{"idx": 0}])
    ctrl._rollout_runtime.filtered_reserve = deque()
    ctrl._rollout_runtime.steps_allowed_short = set()
    ctrl._dynamic_sampling_enabled = False
    ctrl._rollout_recovery_enabled = False
    ctrl._sampler = InOrderSampler(buffer, max_lookahead_versions=0)
    ctrl._trainer_version = 0
    launched: list[Any] = []

    async def launch(*args: Any) -> None:
        launched.append(args)

    with pytest.raises(RuntimeError, match="already contains 1 group"):
        asyncio.run(ctrl._drain_reserve_into_steps(launch))

    assert launched == []


class _NoMutationBarrier(DataPlaneCheckpointBarrier):
    """Fail the test if dispatch takes a mutation slot."""

    @asynccontextmanager
    async def mutation(
        self, kind: CheckpointMutationKind = "other"
    ) -> AsyncIterator[DataPlaneMutationCut]:
        raise AssertionError(f"unrecorded dispatch took a {kind!r} mutation slot")
        yield  # pragma: no cover


def test_unrecorded_dispatch_takes_no_mutation_slot() -> None:
    """Without ledger dispatch, reserving, admitting and discarding record nothing.

    A run without recovery must not wait on a checkpoint to dispatch, and the
    rollout manager mints the group IDs when it runs the groups.
    """
    buffer = _RecordingBuffer([])
    controller_cls = SingleControllerActor.__ray_metadata__.modified_class
    ctrl = object.__new__(controller_cls)
    ctrl._rollout_runtime = RolloutRuntimeState(
        replacement_reserve=deque([{"idx": 0}, {"idx": 1}])
    )
    ctrl._algo_cfg = SimpleNamespace(num_prompts_per_step=2)
    ctrl._buffer = buffer
    ctrl._rollout_recovery_enabled = False
    ctrl._dynamic_sampling_enabled = False
    ctrl._data_plane_checkpoint_barrier = _NoMutationBarrier()
    ctrl._rollout_manager = SimpleNamespace()  # any ledger call would fail
    ctrl._sampler = InOrderSampler(buffer, max_lookahead_versions=0)
    ctrl._trainer_version = 0
    launched: list[Any] = []

    async def launch(*args: Any) -> None:
        launched.append(args)

    async def exercise() -> None:
        await ctrl._drain_reserve_into_steps(launch)
        async with ctrl._dispatch_reservation("group_removals") as cut:
            assert cut is None
            ctrl._discard_prompt_group(cut, None)

    asyncio.run(exercise())

    assert [(prompt["idx"], group_id) for prompt, _, group_id in launched] == [
        (0, None),
        (1, None),
    ]


class _SkippingRolloutManager:
    """Every prompt is given up on within budget, so nothing is ever committed."""

    async def generate_and_push(
        self,
        prompt: Any,
        *,
        target_step: int | None = None,
        inflight_registry: dict[str, Any] | None = None,
        replacement_index: int = 0,
    ) -> RolloutOutcome:
        del prompt, target_step, inflight_registry, replacement_index
        return RolloutOutcome.SKIPPED


@pytest.mark.parametrize(
    ("make_sampler", "expected_shortfall"),
    [
        # in_order matches a batch to one step exactly, so a group that is never
        # generated leaves that step permanently short. Without the credit the train
        # pump waits on it forever, turning a tolerated drop into a hung run.
        (lambda buf: InOrderSampler(buf, max_lookahead_versions=1), {0: 1, 1: 1}),
        # The gated samplers stamp nothing, but their gate still waits on the trainer, so
        # a step that never fills would hang the run. Both losses are charged to the
        # step being assembled, which no train pump has moved past here.
        (lambda buf: WeightFifoSampler(buf, max_staleness_versions=1), {0: 2}),
        (lambda buf: ReadyFirstSampler(buf, max_staleness_versions=1), {0: 2}),
        # windowed never stops producing, so later groups make up for a lost one and
        # there is nothing to charge.
        (lambda buf: WindowedSampler(buf, max_staleness_versions=1), {}),
    ],
    ids=["in_order", "weight_fifo", "ready_first", "windowed"],
)
def test_rollout_pump_charges_shortfall_as_the_sampler_decides(
    make_sampler,
    expected_shortfall: dict[int, int],
) -> None:
    buffer = _RecordingBuffer()
    controller_cls = SingleControllerActor.__ray_metadata__.modified_class
    ctrl = object.__new__(controller_cls)
    ctrl._rollout_runtime = RolloutRuntimeState()
    ctrl._buffer = buffer
    ctrl._async_cfg = SimpleNamespace(
        max_inflight_prompts=2, diagnostics=False, rollout_failure=_failure_cfg()
    )
    ctrl._master_config = SimpleNamespace(
        grpo=GRPOConfig.model_construct(max_num_epochs=1)
    )
    ctrl._algo_cfg = ctrl._master_config.grpo
    ctrl._rollout_manager = _SkippingRolloutManager()
    ctrl._sampler = make_sampler(buffer)
    prompt_batch = BatchedDataDict(
        {"message_log": [[{"role": "user", "content": "prompt"}]]}
    )
    ctrl._dataloader = [prompt_batch, prompt_batch]
    ctrl._rollout_permitted = asyncio.Event()
    ctrl._rollout_permitted.set()
    ctrl._rollout_exhausted = asyncio.Event()
    ctrl._buffer_capacity = asyncio.Semaphore(2)
    ctrl._inflight_rollouts = 0
    ctrl._inflight_by_group_id = {}
    ctrl._dispatched_rollouts = set()
    ctrl._trainer_version = 0
    ctrl._current_epoch = 0
    _init_pump_ledgers(ctrl)

    asyncio.run(ctrl._rollout_pump())

    assert ctrl._rollout_runtime.batch_shortfall == expected_shortfall
    # A dropped prompt commits nothing, so every permit comes back either way.
    assert ctrl._buffer_capacity._value == 2


def test_rollout_pump_accumulates_time_held_at_the_admission_gate() -> None:
    manager = _ScriptedRolloutManager([])
    ctrl = _pump_controller(
        manager, [_batch("a"), _batch("b")], on_dropped_prompt="shrink"
    )
    # A zero window holds the second batch until the trainer moves.
    ctrl._sampler = ReadyFirstSampler(ctrl._buffer, max_staleness_versions=0)

    async def exercise() -> None:
        pump = asyncio.create_task(ctrl._rollout_pump())
        # Wait until the pump parks, so a slow runner cannot shorten the timed hold.
        async with asyncio.timeout(5.0):
            while ctrl._admission_gate_wait_started is None:
                assert not pump.done(), "the pump never waited at the gate"
                await asyncio.sleep(0.005)
        await asyncio.sleep(0.05)
        ctrl._trainer_version = 1
        await asyncio.wait_for(pump, timeout=5.0)

    asyncio.run(exercise())

    assert manager.prompts_seen == ["a", "b"]
    assert ctrl._admission_gate_wait_started is None
    # The hold covers the 0.05 s sleep; the margin absorbs sleep jitter.
    assert ctrl._admission_gate_wait_seconds >= 0.04


class _ScriptedRolloutManager:
    """Returns a scripted outcome per call, recording which prompt each one saw."""

    def __init__(self, outcomes: list[RolloutOutcome]) -> None:
        self._outcomes = list(outcomes)
        self.prompts_seen: list[str] = []

    async def generate_and_push(
        self,
        prompt: Any,
        *,
        target_step: int | None = None,
        inflight_registry: dict[str, Any] | None = None,
        replacement_index: int = 0,
    ) -> RolloutOutcome:
        del target_step, inflight_registry, replacement_index
        self.prompts_seen.append(prompt["message_log"][0]["content"])
        if self._outcomes:
            return self._outcomes.pop(0)
        return RolloutOutcome.COMMITTED


def _batch(*contents: str) -> BatchedDataDict:
    """A dataloader batch holding one prompt per content string."""
    return BatchedDataDict(
        {"message_log": [[{"role": "user", "content": c}] for c in contents]}
    )


def _pump_controller(
    manager: Any,
    dataloader: list[BatchedDataDict],
    *,
    on_dropped_prompt: str = "replace",
    max_replacement_attempts: int = 1,
    num_prompts_per_step: int = 1,
    buffer: _RecordingBuffer | None = None,
    trainer_version: int = 0,
    dynamic_sampling_max_replacements: int | None = None,
):
    """A hand-built controller for the rollout pump.

    ``dynamic_sampling_max_replacements=None`` leaves dynamic sampling off; an int
    sets the total generation-batch allowance, including the initial batch.
    """
    buffer = _RecordingBuffer() if buffer is None else buffer
    controller_cls = SingleControllerActor.__ray_metadata__.modified_class
    ctrl = object.__new__(controller_cls)
    ctrl._rollout_runtime = RolloutRuntimeState()
    ctrl._buffer = buffer
    ctrl._async_cfg = SimpleNamespace(
        max_inflight_prompts=2,
        diagnostics=False,
        rollout_failure=_failure_cfg(
            on_dropped_prompt=on_dropped_prompt,
            max_replacement_attempts=max_replacement_attempts,
        ),
    )
    ctrl._master_config = SimpleNamespace(
        grpo=GRPOConfig.model_construct(
            max_num_epochs=1, num_prompts_per_step=num_prompts_per_step
        )
    )
    ctrl._algo_cfg = ctrl._master_config.grpo
    ctrl._rollout_manager = manager
    ctrl._sampler = InOrderSampler(buffer, max_lookahead_versions=1)
    ctrl._dataloader = dataloader
    ctrl._rollout_permitted = asyncio.Event()
    ctrl._rollout_permitted.set()
    ctrl._rollout_exhausted = asyncio.Event()
    ctrl._buffer_capacity = asyncio.Semaphore(4)
    ctrl._inflight_rollouts = 0
    ctrl._inflight_by_group_id = {}
    ctrl._dispatched_rollouts = set()
    ctrl._trainer_version = trainer_version
    ctrl._current_epoch = 0
    _init_pump_ledgers(ctrl)
    ctrl._dynamic_sampling_enabled = dynamic_sampling_max_replacements is not None
    # The budget includes the initial batch and all replacement prompts.
    ctrl._filtered_prompt_budget = (
        dynamic_sampling_max_replacements or 0
    ) * num_prompts_per_step
    ctrl._rollout_runtime.sampler_stamps_target_steps = False
    return ctrl


def test_validation_drain_allows_admitted_replacement() -> None:
    async def run():
        entered = asyncio.Event()
        release = asyncio.Event()
        seen = []

        class Manager:
            async def generate_and_push(self, prompt, **kwargs):
                name = prompt["message_log"][0]["content"]
                seen.append(name)
                if name == "ahead":
                    entered.set()
                    await release.wait()
                    return RolloutOutcome.SKIPPED
                return RolloutOutcome.COMMITTED

        ctrl = _pump_controller(Manager(), [_batch("ahead"), _batch("spare")])
        ctrl._validation_complete = asyncio.Event()
        ctrl._validation_complete.set()
        ctrl._sampler.restore_dispatch_index(0)
        pump = asyncio.create_task(ctrl._rollout_pump())
        try:
            await asyncio.wait_for(entered.wait(), 2)
            ctrl._trainer_version = 1
            drain = asyncio.create_task(ctrl._drain_training_rollouts_for_validation())
            await asyncio.sleep(0)
            release.set()
            await asyncio.wait_for(drain, 2)
            assert seen == ["ahead", "spare"]
        finally:
            pump.cancel()
            await asyncio.gather(pump, return_exceptions=True)

    asyncio.run(run())


def test_filtered_group_can_draw_from_the_next_epoch() -> None:
    manager = _ScriptedRolloutManager(
        [RolloutOutcome.FILTERED, RolloutOutcome.COMMITTED]
    )
    ctrl = _pump_controller(
        manager, [_batch("prompt")], dynamic_sampling_max_replacements=2
    )
    ctrl._algo_cfg.max_num_epochs = 2
    asyncio.run(asyncio.wait_for(ctrl._rollout_pump(), timeout=5))
    assert manager.prompts_seen == ["prompt", "prompt"]
    assert ctrl._current_epoch == 2
    assert ctrl._rollout_runtime.batch_shortfall == {}
    assert ctrl._rollout_runtime.steps_allowed_short == set()
    assert ctrl._filtered_prompts_by_step == {0: 1}


@pytest.mark.parametrize("windowed", [False, True], ids=["ready_first", "windowed"])
def test_streaming_sampler_filters_with_its_own_budget(windowed: bool) -> None:
    manager = _ScriptedRolloutManager(
        [RolloutOutcome.FILTERED, RolloutOutcome.COMMITTED]
    )
    ctrl = _pump_controller(
        manager,
        [_batch("uniform"), _batch("useful")],
        on_dropped_prompt="shrink",
        dynamic_sampling_max_replacements=2,
    )
    ctrl._sampler = (
        WindowedSampler(ctrl._buffer, max_staleness_versions=1)
        if windowed
        else ReadyFirstSampler(ctrl._buffer, max_staleness_versions=1)
    )
    asyncio.run(asyncio.wait_for(ctrl._rollout_pump(), timeout=3))
    assert manager.prompts_seen == ["uniform", "useful"]
    assert ctrl._filtered_prompts_by_step == {0: 1}
    assert not ctrl._rollout_runtime.batch_shortfall
    assert not ctrl._rollout_runtime.replacement_reserve
    assert ctrl._batch_replacements == ({} if windowed else {0: 1})


class TestDynamicSamplingReplacement:
    """A filtered group draws on its own pool and its own budget."""

    @pytest.mark.parametrize("pps", [1, 8])
    def test_filter_pool_low_water_mark_tracks_prompts_per_step(self, pps: int) -> None:
        ctrl = _pump_controller(
            _ScriptedRolloutManager([]),
            [],
            on_dropped_prompt="shrink",
            num_prompts_per_step=pps,
            dynamic_sampling_max_replacements=10,
        )
        ctrl._rollout_runtime.sampler_stamps_target_steps = True
        ctrl._rollout_runtime.filtered_reserve.extend(
            {"message_log": []} for _ in range(pps - 1)
        )
        batch = _batch(*(f"new{i}" for i in range(pps)))

        async def exercise() -> None:
            assert await ctrl._divert_batch_to_reserve(batch)
            assert len(ctrl._rollout_runtime.filtered_reserve) == 2 * pps - 1
            assert not await ctrl._divert_batch_to_reserve(batch)
            assert not ctrl._rollout_runtime.replacement_reserve

        asyncio.run(exercise())

    def test_normal_topup_wakes_all_parked_filter_consumers(self) -> None:
        async def exercise() -> None:
            ctrl = _pump_controller(
                _ScriptedRolloutManager([]),
                [],
                on_dropped_prompt="shrink",
                num_prompts_per_step=2,
                dynamic_sampling_max_replacements=10,
            )
            ctrl._rollout_runtime.sampler_stamps_target_steps = True

            async def take_replacement(step: int) -> DatumSpec | None:
                async with ctrl._replacement_mutation(filtered=True):
                    return ctrl._pop_filtered_replacement(step)

            waiters = [asyncio.create_task(take_replacement(step)) for step in range(2)]
            try:
                await asyncio.sleep(0)
                assert all(not waiter.done() for waiter in waiters)
                assert await ctrl._divert_batch_to_reserve(_batch("a", "b"))
                prompts = await asyncio.wait_for(asyncio.gather(*waiters), timeout=1)
                assert {prompt["message_log"][0]["content"] for prompt in prompts} == {
                    "a",
                    "b",
                }
                assert not ctrl._rollout_runtime.filtered_reserve
            finally:
                for waiter in waiters:
                    waiter.cancel()
                await asyncio.gather(*waiters, return_exceptions=True)

        asyncio.run(exercise())

    @pytest.mark.parametrize("recovery", [False, True])
    def test_main_loop_eof_wakes_parked_filter_consumers(self, recovery: bool) -> None:
        async def exercise() -> None:
            ctrl = _pump_controller(
                _ScriptedRolloutManager([]),
                [],
                on_dropped_prompt="shrink",
                dynamic_sampling_max_replacements=10,
            )
            ctrl._rollout_recovery_enabled = recovery
            ctrl._data_plane_checkpoint_barrier = DataPlaneCheckpointBarrier()
            ctrl._rollout_restorer = SimpleNamespace(redispatch_restored=AsyncMock())

            async def take_replacement() -> DatumSpec | None:
                async with ctrl._replacement_mutation(filtered=True):
                    return ctrl._pop_filtered_replacement(0)

            waiter = asyncio.create_task(take_replacement())
            try:
                await asyncio.sleep(0)
                assert not waiter.done()
                await asyncio.wait_for(ctrl._rollout_pump(), timeout=1)
                assert await asyncio.wait_for(waiter, timeout=1) is None
                assert ctrl._dataloader_exhausted
                assert 0 in ctrl._rollout_runtime.steps_allowed_short
            finally:
                waiter.cancel()
                await asyncio.gather(waiter, return_exceptions=True)

        asyncio.run(exercise())

    @pytest.mark.parametrize("filtered_attempts", [1, 5])
    def test_dispatch_wait_services_filter_pool_refills(
        self, filtered_attempts: int
    ) -> None:
        manager = _ScriptedRolloutManager([RolloutOutcome.FILTERED] * filtered_attempts)
        candidates = [f"spare{i}" for i in range(filtered_attempts + 1)]
        ctrl = _pump_controller(
            manager,
            [_batch("a", "b")]
            + [_batch(*candidates[i : i + 2]) for i in range(0, len(candidates), 2)],
            num_prompts_per_step=2,
            dynamic_sampling_max_replacements=10,
        )
        # Dispatch must refill even before the first batch is fully launched.
        ctrl._async_cfg.max_inflight_prompts = 1

        async def run() -> None:
            await asyncio.wait_for(ctrl._rollout_pump(), timeout=5)

        asyncio.run(run())

        assert manager.prompts_seen == ["a", *candidates[:filtered_attempts], "b"]
        assert ctrl._rollout_runtime.batch_shortfall == {}
        assert ctrl._rollout_exhausted.is_set()

    def test_a_filtered_group_is_replaced_even_under_shrink(self):
        # Filtering replaces groups independently of the rollout-failure policy.
        manager = _ScriptedRolloutManager([RolloutOutcome.FILTERED])
        ctrl = _pump_controller(
            manager,
            [_batch("step0"), _batch("spare")],
            on_dropped_prompt="shrink",
            dynamic_sampling_max_replacements=4,
        )

        asyncio.run(ctrl._rollout_pump())

        assert manager.prompts_seen == ["step0", "spare"]
        assert ctrl._rollout_runtime.batch_shortfall == {}
        assert ctrl._batch_replacements == {0: 1}

    def test_a_filtered_group_does_not_spend_the_failure_budget(self):
        # max_replacement_attempts=0 bars every fault-tolerance substitution. The
        # filtered group is still replaced, which is the whole point of the split.
        manager = _ScriptedRolloutManager([RolloutOutcome.FILTERED])
        ctrl = _pump_controller(
            manager,
            [_batch("step0"), _batch("spare")],
            max_replacement_attempts=0,
            dynamic_sampling_max_replacements=4,
        )

        asyncio.run(ctrl._rollout_pump())

        assert manager.prompts_seen == ["step0", "spare"]
        assert ctrl._rollout_runtime.batch_shortfall == {}

    def test_a_failure_does_not_spend_the_filter_budget(self):
        # The reverse direction: a generous filter budget must not rescue a slot whose
        # fault-tolerance budget is spent, or an infra failure would never shrink.
        manager = _ScriptedRolloutManager([RolloutOutcome.SKIPPED])
        ctrl = _pump_controller(
            manager,
            [_batch("step0"), _batch("spare")],
            max_replacement_attempts=0,
            dynamic_sampling_max_replacements=10,
        )

        asyncio.run(ctrl._rollout_pump())

        assert ctrl._batch_replacements == {}, "no substitution attempted"
        assert ctrl._rollout_runtime.batch_shortfall == {0: 1}

    def test_exhausting_the_generation_batch_allowance_raises(self):
        # v1 ends the run past dynamic_sampling_max_gen_batches. Shrinking instead
        # would hide a mis-tuned filter behind min_step_batch_fraction.
        manager = _ScriptedRolloutManager(
            [RolloutOutcome.FILTERED, RolloutOutcome.FILTERED]
        )
        ctrl = _pump_controller(
            manager,
            [_batch("step0"), _batch("spare"), _batch("spare2")],
            # One batch of allowance: the step may draw nothing beyond its own.
            dynamic_sampling_max_replacements=1,
        )

        with pytest.raises(BaseExceptionGroup) as exc_info:
            asyncio.run(ctrl._rollout_pump())

        assert exc_info.value.subgroup(RuntimeError) is not None

    @pytest.mark.parametrize("max_batches", [1, 10])
    def test_the_last_step_closes_short_when_the_data_runs_out(self, max_batches):
        # The dataloader running out is the end of the run, not a mis-tuned filter, so
        # the step closes on what arrived instead of raising against the floor.
        manager = _ScriptedRolloutManager([RolloutOutcome.FILTERED])
        ctrl = _pump_controller(
            manager,
            [_batch("step0")],
            dynamic_sampling_max_replacements=max_batches,
        )

        asyncio.run(ctrl._rollout_pump())

        assert manager.prompts_seen == ["step0"]
        assert ctrl._rollout_runtime.batch_shortfall == {0: 1}
        assert 0 in ctrl._rollout_runtime.steps_allowed_short, (
            "a step short because the data ran out must not fail the floor"
        )

        assert ctrl._filtered_prompts_by_step == {}

    @pytest.mark.parametrize("max_batches", [1, 10])
    def test_windowed_last_step_closes_short_without_failing_the_budget(
        self, max_batches
    ):
        # windowed draws no spare pool, so a filtered group at EOF cannot be refilled
        # by a later dispatch. The run must close the step short instead of charging a
        # replacement it never drew against an exhausted generation allowance.
        manager = _ScriptedRolloutManager([RolloutOutcome.FILTERED])
        ctrl = _pump_controller(
            manager,
            [_batch("step0")],
            dynamic_sampling_max_replacements=max_batches,
        )
        ctrl._sampler = WindowedSampler(ctrl._buffer, max_staleness_versions=1)

        asyncio.run(ctrl._rollout_pump())

        assert manager.prompts_seen == ["step0"]
        # Recorded but never raised: the train pump closes the short final step.
        assert ctrl._filtered_prompts_by_step == {0: 1}


class TestReplaceDroppedPrompt:
    """on_dropped_prompt="replace": hold the batch size by substituting a spare."""

    def test_a_spare_stands_in_so_the_step_keeps_its_batch_size(self):
        # The first batch is admitted as step 0; the second is diverted into the pool
        # while step 0's rollout is still in flight, which is what makes it available.
        manager = _ScriptedRolloutManager([RolloutOutcome.SKIPPED])
        ctrl = _pump_controller(manager, [_batch("step0"), _batch("spare")])

        asyncio.run(ctrl._rollout_pump())

        assert manager.prompts_seen == ["step0", "spare"]
        assert ctrl._rollout_runtime.batch_shortfall == {}, (
            "a group that was replaced must not also shrink its step -- crediting both "
            "would drop a group the step is actually going to receive"
        )
        assert ctrl._batch_replacements == {0: 1}

    def test_a_replacement_that_also_fails_falls_back_to_shrinking(self):
        """Bounded rounds are what guarantee the step still closes."""
        manager = _ScriptedRolloutManager(
            [RolloutOutcome.SKIPPED, RolloutOutcome.SKIPPED]
        )
        ctrl = _pump_controller(
            manager,
            [_batch("step0"), _batch("spare")],
            max_replacement_attempts=1,
        )

        asyncio.run(ctrl._rollout_pump())

        assert manager.prompts_seen == ["step0", "spare"], (
            "budget of 1 was not exceeded"
        )
        assert ctrl._rollout_runtime.batch_shortfall == {0: 1}
        assert ctrl._batch_replacements == {}
        # Nothing committed, so the slot's permit must come back exactly once.
        assert ctrl._buffer_capacity._value == 4

    @pytest.mark.parametrize(
        "make_sampler",
        [lambda buf: ReadyFirstSampler(buf, max_staleness_versions=1)],
        ids=["ready_first"],
    )
    def test_a_gated_sampler_that_stamps_nothing_still_substitutes(self, make_sampler):
        """The pool does not depend on a stamp: the same slot just takes a new prompt."""
        buffer = _RecordingBuffer()
        manager = _ScriptedRolloutManager([RolloutOutcome.SKIPPED])
        ctrl = _pump_controller(
            manager,
            [_batch("p0"), _batch("p1")],
            buffer=buffer,
        )
        ctrl._sampler = make_sampler(buffer)

        asyncio.run(ctrl._rollout_pump())

        assert manager.prompts_seen == ["p0", "p1"], "p1 stood in for p0"
        assert len(ctrl._rollout_runtime.replacement_reserve) == 0
        assert ctrl._rollout_runtime.batch_shortfall == {}
        assert ctrl._batch_replacements == {0: 1}, (
            "an unstamped group counts toward the step being assembled"
        )

    def test_windowed_uses_no_spare_pool_and_loses_the_group_quietly(self):
        """Its rollout keeps producing, so a lost group is made up by later ones."""
        buffer = _RecordingBuffer()
        manager = _ScriptedRolloutManager([RolloutOutcome.SKIPPED])
        ctrl = _pump_controller(
            manager,
            [_batch("p0"), _batch("p1")],
            buffer=buffer,
        )
        ctrl._sampler = WindowedSampler(buffer, max_staleness_versions=1)

        asyncio.run(ctrl._rollout_pump())

        assert manager.prompts_seen == ["p0", "p1"], "both batches were admitted"
        assert len(ctrl._rollout_runtime.replacement_reserve) == 0, (
            "no batch was diverted to a pool"
        )
        assert ctrl._rollout_runtime.batch_shortfall == {}, (
            "nothing is charged, so no step shrinks"
        )
        assert ctrl._batch_replacements == {}

    @pytest.mark.parametrize("on_dropped_prompt", ["shrink", "replace"])
    def test_a_clean_run_loses_neither_a_prompt_nor_a_step_to_the_pool(
        self, on_dropped_prompt: str
    ):
        """Enabling replace must be free when nothing fails.

        The pool is filled by diverting a batch, so without draining it at the end that
        batch is never trained on -- and since max_num_steps is derived from
        len(dataloader), the run would also finish a step short of its budget.

        Stamps contiguous from 0 are what pin the diverting order. Diverting *after*
        admit would leave step 0 with no group at all, and these stamps would start at
        1: a step the train pump waits on forever.
        """
        buffer = _RecordingBuffer()
        ctrl = _pump_controller(
            _RecordingRolloutManager(buffer),
            [_batch("a"), _batch("b")],
            on_dropped_prompt=on_dropped_prompt,
            buffer=buffer,
        )

        asyncio.run(ctrl._rollout_pump())

        assert buffer.target_step_list == [0, 1], "both batches became training steps"
        assert len(ctrl._rollout_runtime.replacement_reserve) == 0, (
            "the pool was handed back"
        )

    def test_a_partial_pool_is_not_dispatched_as_a_short_step(self):
        """A step short by construction would trip the floor and fail a finished run."""
        buffer = _RecordingBuffer()
        manager = _ScriptedRolloutManager([RolloutOutcome.SKIPPED])
        ctrl = _pump_controller(
            manager,
            [_batch("p0", "p1"), _batch("s0", "s1")],
            num_prompts_per_step=2,
            buffer=buffer,
        )

        asyncio.run(ctrl._rollout_pump())

        # s0 stood in for the dropped p0, which leaves the pool one short of a step.
        assert manager.prompts_seen == ["p0", "s0", "p1"]
        assert len(ctrl._rollout_runtime.replacement_reserve) == 1, (
            "s1 is left over, not a short step"
        )


class TestBorrowFromALaterStep:
    """Where a replacement is sent when a later step has finished work to lend.

    Same guarantee as any replacement -- the batch size holds -- but the dropped step
    closes on a group that already exists instead of one the trainer has to wait for.
    Each case seeds a finished group stamped for a later step, which is what a run with
    lookahead has in the buffer by the time a drop is declared.
    """

    @staticmethod
    def _with_lender(
        *,
        lender_step: int | None = 1,
        lender_ready: bool = True,
        trainer_version: int = 0,
        outcomes: list[RolloutOutcome] | None = None,
    ):
        buffer = _RecordingBuffer(
            target_step_list=[] if lender_step is None else [lender_step],
            ready_list=[] if lender_step is None else [lender_ready],
        )
        manager = _ScriptedRolloutManager(
            [RolloutOutcome.SKIPPED] if outcomes is None else outcomes
        )
        ctrl = _pump_controller(
            manager,
            [_batch("step0"), _batch("spare")],
            on_dropped_prompt="replace",
            buffer=buffer,
            trainer_version=trainer_version,
        )
        return ctrl, manager, buffer

    def test_the_lost_step_is_filled_now_and_the_lender_is_repaid_later(self):
        ctrl, manager, buffer = self._with_lender()

        asyncio.run(ctrl._rollout_pump())

        assert buffer.target_step_list == [0], (
            "the finished group was re-stamped, so step 0 is whole immediately"
        )
        assert manager.prompts_seen == ["step0", "spare"]
        assert ctrl._batch_promotions == {0: 1}, "step 0 borrowed one group"
        assert ctrl._batch_replacements == {1: 1}, (
            "the spare repays the lender, not the step that was dropped from"
        )
        assert ctrl._rollout_runtime.batch_shortfall == {}, "neither step ends up short"

    def test_nothing_to_borrow_degrades_to_replacing_in_place(self):
        # The shape at max_lookahead_versions=0, where the next batch is not dispatched
        # until this step trains, so no later step can ever have finished work.
        ctrl, manager, _ = self._with_lender(lender_step=None)

        asyncio.run(ctrl._rollout_pump())

        assert manager.prompts_seen == ["step0", "spare"]
        assert ctrl._batch_promotions == {}
        assert ctrl._batch_replacements == {0: 1}, "the spare filled step 0 itself"
        assert ctrl._rollout_runtime.batch_shortfall == {}

    def test_an_in_flight_group_is_not_borrowed(self):
        """Borrowing one would inherit its wait, which is the thing being avoided."""
        ctrl, manager, buffer = self._with_lender(lender_ready=False)

        asyncio.run(ctrl._rollout_pump())

        assert buffer.target_step_list == [1], "the reservation kept its own step"
        assert ctrl._batch_promotions == {}
        assert ctrl._batch_replacements == {0: 1}

    def test_a_step_the_trainer_has_passed_is_not_filled(self):
        """A second drop can land after the first already closed the step short.

        A group re-stamped for a finished step is selectable by nobody and evicted as
        stale, so the borrow would destroy the lender's work for nothing.
        """
        ctrl, manager, buffer = self._with_lender(lender_step=9, trainer_version=5)

        asyncio.run(ctrl._rollout_pump())

        assert buffer.target_step_list == [9], "the lender kept its group"
        assert ctrl._batch_promotions == {}
        assert ctrl._batch_replacements == {0: 1}

    def test_a_borrow_is_never_taken_without_a_spare_to_repay_it(self):
        """An unrepaid loan is the same hole one step later, carried to the last step."""
        buffer = _RecordingBuffer(target_step_list=[1], ready_list=[True])
        manager = _ScriptedRolloutManager([RolloutOutcome.SKIPPED])
        # One batch, so nothing is ever diverted and the pool stays empty.
        ctrl = _pump_controller(
            manager,
            [_batch("step0")],
            on_dropped_prompt="replace",
            buffer=buffer,
        )

        asyncio.run(ctrl._rollout_pump())

        assert buffer.target_step_list == [1], "no group was moved off the lender"
        assert ctrl._batch_promotions == {}
        assert ctrl._rollout_runtime.batch_shortfall == {0: 1}, "step 0 shrinks instead"

    @staticmethod
    def _eof_controller(*, exhausted: bool = True):
        buffer = _RecordingBuffer(target_step_list=[1], ready_list=[True])
        ctrl = _pump_controller(
            _ScriptedRolloutManager([]),
            [],
            buffer=buffer,
            dynamic_sampling_max_replacements=2,
        )
        ctrl._dataloader_exhausted = exhausted
        return ctrl, buffer

    def test_a_filtered_drop_at_eof_borrows_without_a_spare(self):
        """No spare is left to repay the loan, so the lender closes short instead."""
        ctrl, buffer = self._eof_controller()

        _, charged_step = ctrl._substitute_dropped_group(None, None, 0, filtered=True)

        assert buffer.target_step_list == [0], "step 0 closes on the finished group"
        assert charged_step == 1
        assert ctrl._batch_promotions == {0: 1}
        assert ctrl._rollout_runtime.batch_shortfall == {1: 1}
        assert ctrl._rollout_runtime.steps_allowed_short == {1}

    @pytest.mark.parametrize(("exhausted", "filtered"), [(False, True), (True, False)])
    def test_other_drops_without_a_spare_still_shrink_in_place(
        self, exhausted: bool, filtered: bool
    ):
        """Mid-run a spare is still coming; a failed group may not close short."""
        ctrl, buffer = self._eof_controller(exhausted=exhausted)

        ctrl._substitute_dropped_group(None, None, 0, filtered=filtered)

        assert buffer.target_step_list == [1]
        assert ctrl._batch_promotions == {}
        assert ctrl._rollout_runtime.batch_shortfall == {0: 1}

    def test_the_eof_borrow_survives_a_checkpoint_round_trip(self):
        """The receiver owns the moved group and the lender owns the hole after restore."""
        ctrl, buffer = self._eof_controller()
        ctrl._rollout_runtime.sampler_stamps_target_steps = True

        ctrl._substitute_dropped_group(None, None, 0, filtered=True)
        runtime = ctrl._rollout_runtime
        restored = parse_rollout_recovery_state(
            build_rollout_recovery_state(
                RolloutRecoveryLedger(),
                batch_shortfall=dict(runtime.batch_shortfall),
                steps_allowed_short=set(runtime.steps_allowed_short),
                sampler_stamps_target_steps=runtime.sampler_stamps_target_steps,
            )
        )

        assert buffer.target_step_list == [0]
        assert restored.batch_shortfall == {1: 1}
        assert restored.steps_allowed_short == {1}


class TestConsolidateExhaustedSteps:
    """Once rollout settles, finished groups fill the earliest steps first."""

    @staticmethod
    def _controller(
        target_steps: list[int],
        shortfall: dict[int, int],
        *,
        trainer_version: int = 0,
        stamps: bool = True,
    ):
        buffer = _RecordingBuffer(target_step_list=target_steps)
        ctrl = _pump_controller(
            _ScriptedRolloutManager([]),
            [],
            num_prompts_per_step=2,
            buffer=buffer,
            trainer_version=trainer_version,
            dynamic_sampling_max_replacements=2,
        )
        ctrl._rollout_runtime.sampler_stamps_target_steps = stamps
        ctrl._rollout_runtime.batch_shortfall = dict(shortfall)
        return ctrl, buffer

    def test_holes_move_to_the_last_step_and_empty_steps_disappear(self):
        ctrl, buffer = self._controller([0, 1, 2, 2], {0: 1, 1: 1})

        ctrl._consolidate_exhausted_steps()

        assert sorted(buffer.target_step_list) == [0, 0, 1, 1]
        assert ctrl._rollout_runtime.batch_shortfall == {}, (
            "step 2 lent both groups and is no longer a step"
        )
        assert ctrl._rollout_runtime.steps_allowed_short == set()
        assert ctrl._batch_promotions == {0: 1, 1: 1}

    def test_at_most_one_short_tail_remains_and_it_may_close_short(self):
        ctrl, buffer = self._controller([0, 1, 2], {0: 1, 1: 1, 2: 1})

        ctrl._consolidate_exhausted_steps()

        assert sorted(buffer.target_step_list) == [0, 0, 1]
        assert ctrl._rollout_runtime.batch_shortfall == {1: 1}
        assert ctrl._rollout_runtime.steps_allowed_short == {1}, (
            "the tail closes short; below the floor the pump skips it and ends"
        )

    def test_the_open_step_stays_the_tail_without_buffered_groups(self):
        """Groups the open step already claimed have left the buffer lists."""
        ctrl, buffer = self._controller([], {3: 1}, trainer_version=3)

        ctrl._consolidate_exhausted_steps()

        assert buffer.target_step_list == []
        assert ctrl._rollout_runtime.batch_shortfall == {3: 1}
        assert ctrl._rollout_runtime.steps_allowed_short == {3}

    def test_a_sampler_without_stamps_is_left_alone(self):
        ctrl, buffer = self._controller([1], {0: 1}, stamps=False)

        ctrl._consolidate_exhausted_steps()

        assert buffer.target_step_list == [1]
        assert ctrl._rollout_runtime.batch_shortfall == {0: 1}

    @pytest.mark.parametrize("dynamic_sampling", [False, True])
    def test_the_pump_consolidates_before_announcing_exhaustion(
        self, dynamic_sampling: bool
    ):
        ctrl, _ = self._controller([], {})
        ctrl._dynamic_sampling_enabled = dynamic_sampling
        seen_exhausted: list[bool] = []
        ctrl._consolidate_exhausted_steps = MagicMock(
            side_effect=lambda: seen_exhausted.append(ctrl._rollout_exhausted.is_set())
        )

        asyncio.run(ctrl._rollout_pump())

        assert seen_exhausted == ([False] if dynamic_sampling else [])
        assert ctrl._rollout_exhausted.is_set()


class TestTakeReplacement:
    """Every way a substitution can be unavailable falls back to shrinking."""

    @staticmethod
    def _controller(
        *,
        on_dropped_prompt: str = "replace",
        max_replacement_attempts: int = 1,
        spares: int = 0,
        windowed: bool = False,
    ):
        controller_cls = SingleControllerActor.__ray_metadata__.modified_class
        ctrl = object.__new__(controller_cls)
        ctrl._rollout_runtime = RolloutRuntimeState()
        ctrl._async_cfg = SimpleNamespace(
            rollout_failure=_failure_cfg(
                on_dropped_prompt=on_dropped_prompt,
                max_replacement_attempts=max_replacement_attempts,
            )
        )
        ctrl._rollout_runtime.replacement_reserve = deque(
            _batch(f"spare{i}") for i in range(spares)
        )
        buffer = _RecordingBuffer()
        ctrl._sampler = (
            WindowedSampler(buffer, max_staleness_versions=1)
            if windowed
            else InOrderSampler(buffer, max_lookahead_versions=1)
        )
        return ctrl

    def test_a_spare_is_handed_out_and_leaves_the_pool(self):
        ctrl = self._controller(spares=2)
        assert ctrl._take_replacement(0) is not None
        assert len(ctrl._rollout_runtime.replacement_reserve) == 1

    def test_shrink_mode_never_substitutes(self):
        ctrl = self._controller(on_dropped_prompt="shrink", spares=2)
        assert ctrl._take_replacement(0) is None
        assert len(ctrl._rollout_runtime.replacement_reserve) == 2, (
            "pool left untouched"
        )

    def test_a_sampler_without_a_pool_never_substitutes(self):
        # The sampler's capability decides, not this call's target_step: windowed keeps
        # producing, so even a valid target_step with spares on hand is not replaced.
        ctrl = self._controller(spares=2, windowed=True)
        assert ctrl._take_replacement(0) is None
        assert len(ctrl._rollout_runtime.replacement_reserve) == 2, (
            "pool left untouched"
        )

    def test_the_last_spare_is_still_substituted(self):
        """Take the last spare from the pool."""
        ctrl = self._controller(spares=1)
        assert ctrl._take_replacement(0) is not None

    def test_a_custom_sampler_without_the_hooks_is_rejected(self):
        """The capability is required and read directly, so a sampler that omits it
        fails loudly rather than silently getting a gated default."""

        class _PlainSampler:
            pass

        ctrl = self._controller(spares=1)
        ctrl._sampler = _PlainSampler()
        with pytest.raises(AttributeError, match="uses_pooled_replacements"):
            ctrl._take_replacement(0)

    def test_the_per_slot_budget_stops_substituting(self):
        ctrl = self._controller(max_replacement_attempts=2, spares=5)
        assert ctrl._take_replacement(1) is not None
        assert ctrl._take_replacement(2) is None

    def test_an_empty_pool_shrinks_instead_of_waiting(self):
        """At epoch end there is no more data; the step closes short, not never."""
        ctrl = self._controller(spares=0)
        assert ctrl._take_replacement(0) is None


class TestChargeShortfall:
    """Which step a permanently lost group is charged to, per sampler."""

    @staticmethod
    def _controller(sampler: Any, *, assembling_version: int = 5):
        controller_cls = SingleControllerActor.__ray_metadata__.modified_class
        ctrl = object.__new__(controller_cls)
        ctrl._sampler = sampler
        ctrl._algo_cfg = SimpleNamespace(num_prompts_per_step=4)
        ctrl._rollout_runtime = RolloutRuntimeState()
        # _step_assembler (cached_property) reads the three fields above when first
        # accessed, so build it only after they are set.
        ctrl._step_assembler._assembling_version = assembling_version
        ctrl._step_assembler._step_assembly = None
        return ctrl

    def test_a_stamped_group_is_charged_to_its_own_step(self):
        sampler = InOrderSampler(_RecordingBuffer(), max_lookahead_versions=1)
        ctrl = self._controller(sampler)
        ctrl._step_assembler.credit_shortfall(3)
        assert ctrl._rollout_runtime.batch_shortfall == {3: 1}

    @pytest.mark.parametrize(
        "make_sampler",
        [
            lambda buf: ReadyFirstSampler(buf, max_staleness_versions=1),
            lambda buf: WeightFifoSampler(buf, max_staleness_versions=1),
        ],
        ids=["ready_first", "weight_fifo"],
    )
    def test_an_unstamped_group_is_charged_to_the_step_being_assembled(
        self, make_sampler
    ):
        ctrl = self._controller(make_sampler(_RecordingBuffer()), assembling_version=5)
        ctrl._step_assembler.credit_shortfall(None)
        ctrl._step_assembler.credit_shortfall(None)
        assert ctrl._rollout_runtime.batch_shortfall == {5: 2}

    def test_windowed_charges_nothing(self):
        sampler = WindowedSampler(_RecordingBuffer(), max_staleness_versions=1)
        ctrl = self._controller(sampler)
        ctrl._step_assembler.credit_shortfall(None)
        ctrl._step_assembler.credit_shortfall(3)
        assert ctrl._rollout_runtime.batch_shortfall == {}

    def test_a_custom_sampler_without_the_hooks_is_rejected(self):
        """charge_step_for_lost_group is required and called directly, so a sampler
        that omits it fails loudly instead of falling back to a gated default."""

        class _PlainSampler:
            pass

        ctrl = self._controller(_PlainSampler(), assembling_version=2)
        with pytest.raises(AttributeError, match="charge_step_for_lost_group"):
            ctrl._step_assembler.credit_shortfall(None)

    def test_a_loss_after_selection_closed_counts_toward_the_next_step(self):
        """The train pump advances the version when it stops selecting for a step."""
        ctrl = self._controller(
            ReadyFirstSampler(_RecordingBuffer(), max_staleness_versions=1),
            assembling_version=5,
        )
        ctrl._step_assembler.credit_shortfall(None)
        ctrl._step_assembler._assembling_version = 6
        ctrl._step_assembler.credit_shortfall(None)
        assert ctrl._rollout_runtime.batch_shortfall == {5: 1, 6: 1}


class TestALostGroupDoesNotStallTheGate:
    """The hang a lost group used to cause under a gated sampler that stamps nothing.

    With a zero staleness window the gate admits the next batch only once the trainer has
    moved past the current one. A step that is waiting on a group nobody is generating
    never ends, so the trainer never moves and the gate never opens.
    """

    @staticmethod
    def _controller(sampler: Any) -> Any:
        controller_cls = SingleControllerActor.__ray_metadata__.modified_class
        ctrl = object.__new__(controller_cls)
        ctrl._sampler = sampler
        ctrl._rollout_runtime = RolloutRuntimeState()
        ctrl._algo_cfg = SimpleNamespace(num_prompts_per_step=2)
        # _step_assembler (cached_property) reads sampler/config/runtime on first
        # access, so build it only after they are set.
        ctrl._step_assembler._assembling_version = 0
        ctrl._step_assembler._step_assembly = None
        ctrl._async_cfg = SimpleNamespace(
            rollout_failure=SimpleNamespace(min_step_batch_fraction=0.5)
        )
        ctrl._grpo_group_multiple = 1
        return ctrl

    @pytest.mark.parametrize(
        "make_sampler",
        [
            lambda buf: WeightFifoSampler(buf, max_staleness_versions=0),
            lambda buf: ReadyFirstSampler(buf, max_staleness_versions=0),
        ],
        ids=["weight_fifo", "ready_first"],
    )
    def test_the_charged_step_closes_short_and_opens_the_gate(self, make_sampler):
        async def exercise() -> None:
            trainer = {"version": 0}
            ctrl = self._controller(make_sampler(_RecordingBuffer()))
            admit = lambda: ctrl._sampler.admit(  # noqa: E731
                trainer_version_fn=lambda: trainer["version"]
            )

            await admit()
            with pytest.raises(asyncio.TimeoutError):
                await asyncio.wait_for(admit(), timeout=0.05)

            # One group of step 0 is given up on, so the step can only ever hold one.
            ctrl._step_assembler.credit_shortfall(None)
            assert ctrl._target_groups_for_step(0) == 1

            # The train pump closes the step on what it has, and the version moves on.
            trainer["version"] = 1
            await asyncio.wait_for(admit(), timeout=1.0)

        asyncio.run(exercise())

    def test_windowed_never_gates_so_nothing_needs_charging(self):
        async def exercise() -> None:
            ctrl = self._controller(
                WindowedSampler(_RecordingBuffer(), max_staleness_versions=0)
            )
            for _ in range(3):
                await asyncio.wait_for(
                    ctrl._sampler.admit(trainer_version_fn=lambda: 0), timeout=1.0
                )
            ctrl._step_assembler.credit_shortfall(None)
            assert ctrl._target_groups_for_step(0) == 2, "the step keeps its size"

        asyncio.run(exercise())


class TestTargetGroupsForStep:
    """How many groups a step waits for, once some are known not to be coming."""

    @staticmethod
    def _controller(
        num_prompts_per_step: int,
        shortfall: dict[int, int],
        fraction: float = 0.9,
    ):
        controller_cls = SingleControllerActor.__ray_metadata__.modified_class
        ctrl = object.__new__(controller_cls)
        ctrl._rollout_runtime = RolloutRuntimeState()
        # No step is exempt: these cases are about the floor, not about data running out.
        ctrl._rollout_runtime.steps_allowed_short = set()
        ctrl._master_config = SimpleNamespace(
            grpo=GRPOConfig.model_construct(
                num_prompts_per_step=num_prompts_per_step,
            )
        )
        ctrl._algo_cfg = ctrl._master_config.grpo
        ctrl._async_cfg = SimpleNamespace(
            rollout_failure=SimpleNamespace(min_step_batch_fraction=fraction)
        )
        ctrl._rollout_runtime.batch_shortfall = dict(shortfall)
        ctrl._dynamic_sampling_enabled = False
        ctrl._grpo_group_multiple = 1
        return ctrl

    def test_an_untouched_step_waits_for_the_configured_batch(self):
        ctrl = self._controller(128, {})
        assert ctrl._target_groups_for_step(3) == 128

    def test_a_dropped_group_shrinks_only_the_step_it_was_stamped_for(self):
        ctrl = self._controller(128, {3: 2})
        assert ctrl._target_groups_for_step(3) == 126
        assert ctrl._target_groups_for_step(4) == 128, "neighbouring steps unaffected"

    def test_a_step_below_the_floor_fails_rather_than_training_a_part_batch(self):
        """The drop budgets are run-scoped and cannot bound one step's shrinkage."""
        # floor = ceil(0.9 * 128) = 116, so 12 drops are allowed and 13 are not.
        ctrl = self._controller(128, {0: 12})
        assert ctrl._target_groups_for_step(0) == 116

        ctrl = self._controller(128, {0: 13})
        with pytest.raises(RuntimeError, match="below the floor of 116"):
            ctrl._target_groups_for_step(0)

    def test_a_small_batch_is_protected_more_strictly(self):
        """Losing 1 of 4 is a 25% batch reduction; the fraction says no."""
        ctrl = self._controller(4, {0: 1})
        with pytest.raises(RuntimeError, match="below the floor of 4"):
            ctrl._target_groups_for_step(0)

    def test_a_step_stripped_of_every_group_never_reaches_an_empty_batch(self):
        """ceil() with a positive fraction keeps the floor >= 1, so this is caught."""
        ctrl = self._controller(4, {0: 4}, fraction=0.01)
        with pytest.raises(RuntimeError, match="leaving 0"):
            ctrl._target_groups_for_step(0)

    def test_a_shrunk_step_rounds_down_to_whole_group_multiples(self):
        """18 prompts, 1 dropped, multiple 3: close on 15 if the floor allows it."""
        ctrl = self._controller(18, {0: 1}, fraction=0.8)
        ctrl._grpo_group_multiple = 3
        assert ctrl._target_groups_for_step(0) == 15

        ctrl = self._controller(18, {0: 1}, fraction=0.9)
        ctrl._grpo_group_multiple = 3
        with pytest.raises(RuntimeError, match="so 2 more cannot train"):
            ctrl._target_groups_for_step(0)

    def test_a_fraction_of_one_forbids_shrinking_at_all(self):
        ctrl = self._controller(128, {0: 1}, fraction=1.0)
        with pytest.raises(RuntimeError, match="below the floor of 128"):
            ctrl._target_groups_for_step(0)

    @pytest.mark.parametrize("dynamic_sampling", [False, True])
    def test_floor_error_does_not_recommend_the_fault_tolerance_pool(
        self, dynamic_sampling
    ):
        ctrl = self._controller(128, {0: 128}, fraction=1.0)
        ctrl._dynamic_sampling_enabled = dynamic_sampling
        with pytest.raises(RuntimeError, match="below the floor of 128") as error:
            ctrl._target_groups_for_step(0)
        assert "replacement_reserve_prompts" not in str(error.value)
        assert "spare pool" not in str(error.value)


def test_abort_stale_inflight_cancels_only_out_of_window_rollouts() -> None:
    async def _main() -> None:
        fresh = asyncio.create_task(asyncio.Event().wait())
        stale = asyncio.create_task(asyncio.Event().wait())
        await asyncio.sleep(0)

        ledger = RolloutRecoveryLedger()
        barrier = DataPlaneCheckpointBarrier()
        async with barrier.mutation() as cut:
            for group_id, prompt_idx, start_weight_version in (
                ("fresh", 50, 5),
                ("stale", 10, 1),
            ):
                ledger.reserve_group(
                    cut,
                    group_id=group_id,
                    prompt_id=str(prompt_idx),
                    prompt_payload={"idx": prompt_idx, "message_log": []},
                    expected_generations=2,
                    target_step=None,
                    start_weight_version=start_weight_version,
                    admitted=True,
                )

        controller_cls = SingleControllerActor.__ray_metadata__.modified_class
        ctrl = object.__new__(controller_cls)
        ctrl._sampler = WindowedSampler(None, max_staleness_versions=2)
        ctrl._trainer_version = 5
        ctrl._inflight_by_group_id = {"fresh": (fresh, 5), "stale": (stale, 1)}
        ctrl._rollout_recovery_enabled = True
        ctrl._data_plane_checkpoint_barrier = barrier
        ctrl._rollout_manager = SimpleNamespace(
            recovery_ledger=ledger,
            discard_prompt_group=ledger.discard_group,
        )

        aborted = await ctrl._abort_stale_inflight()

        assert aborted == 1
        assert stale.cancelled()
        assert not fresh.cancelled()
        assert [group.group_id for group in ledger.groups()] == ["fresh"]

        fresh.cancel()
        with pytest.raises(asyncio.CancelledError):
            await fresh

    asyncio.run(_main())


def test_abort_stale_inflight_rechecks_registry_after_checkpoint_wait() -> None:
    """A group completed while checkpoint-blocked is not subsequently aborted."""

    async def _main() -> None:
        completed = asyncio.create_task(asyncio.Event().wait())
        await asyncio.sleep(0)
        ledger = RolloutRecoveryLedger()
        barrier = DataPlaneCheckpointBarrier()
        async with barrier.mutation() as cut:
            ledger.reserve_group(
                cut,
                group_id="completed",
                prompt_id="10",
                prompt_payload={"idx": 10, "message_log": []},
                expected_generations=2,
                target_step=None,
                start_weight_version=1,
                admitted=True,
            )

        controller_cls = SingleControllerActor.__ray_metadata__.modified_class
        ctrl = object.__new__(controller_cls)
        ctrl._sampler = WindowedSampler(None, max_staleness_versions=2)
        ctrl._trainer_version = 5
        ctrl._inflight_by_group_id = {"completed": (completed, 1)}
        ctrl._rollout_recovery_enabled = True
        ctrl._data_plane_checkpoint_barrier = barrier
        ctrl._rollout_manager = SimpleNamespace(
            recovery_ledger=ledger,
            discard_prompt_group=ledger.discard_group,
        )

        async with ctrl._data_plane_checkpoint_barrier.checkpoint() as cut:
            abort_task = asyncio.create_task(ctrl._abort_stale_inflight())
            await asyncio.sleep(0)
            assert not abort_task.done()
            ctrl._inflight_by_group_id.pop("completed")
            ledger.discard_group(cut, "completed")

        assert await asyncio.wait_for(abort_task, timeout=1.0) == 0
        assert not completed.cancelled()

        completed.cancel()
        with pytest.raises(asyncio.CancelledError):
            await completed

    asyncio.run(_main())


def test_checkpoint_observes_stale_abort_ledger_discard() -> None:
    """A checkpoint waiting on stale abort cannot persist its discarded owner."""

    async def _main() -> None:
        stale = asyncio.create_task(asyncio.Event().wait())
        await asyncio.sleep(0)
        ledger = RolloutRecoveryLedger()
        async with DataPlaneCheckpointBarrier().mutation() as cut:
            ledger.reserve_group(
                cut,
                group_id="stale",
                prompt_id="10",
                prompt_payload={"idx": 10, "message_log": []},
                expected_generations=2,
                target_step=None,
                start_weight_version=1,
                admitted=True,
            )
        barrier = _PausingMutationBarrier()

        controller_cls = SingleControllerActor.__ray_metadata__.modified_class
        ctrl = object.__new__(controller_cls)
        ctrl._sampler = WindowedSampler(None, max_staleness_versions=2)
        ctrl._trainer_version = 5
        ctrl._inflight_by_group_id = {"stale": (stale, 1)}
        ctrl._rollout_recovery_enabled = True
        ctrl._data_plane_checkpoint_barrier = barrier
        ctrl._rollout_manager = SimpleNamespace(
            recovery_ledger=ledger,
            discard_prompt_group=ledger.discard_group,
        )

        abort_task = asyncio.create_task(ctrl._abort_stale_inflight())
        await asyncio.wait_for(barrier.mutation_applied.wait(), timeout=1.0)

        checkpoint_entered = asyncio.Event()

        async def checkpoint_snapshot() -> RolloutRecoveryState:
            async with barrier.checkpoint():
                checkpoint_entered.set()
                return ledger.state_dict()

        checkpoint_task = asyncio.create_task(checkpoint_snapshot())
        await asyncio.sleep(0)
        assert not checkpoint_entered.is_set()

        barrier.release_mutation.set()
        checkpoint_state = await asyncio.wait_for(checkpoint_task, timeout=1.0)
        assert await asyncio.wait_for(abort_task, timeout=1.0) == 1
        assert checkpoint_state["groups"] == []
        assert stale.cancelled()

    asyncio.run(_main())


def test_abort_stale_inflight_aggregates_cleanup_failures() -> None:
    async def _main() -> None:
        async def _boom() -> None:
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                raise RuntimeError("cleanup boom")

        task = asyncio.create_task(_boom())
        await asyncio.sleep(0)

        controller_cls = SingleControllerActor.__ray_metadata__.modified_class
        ctrl = object.__new__(controller_cls)
        ctrl._sampler = WindowedSampler(None, max_staleness_versions=0)
        ctrl._trainer_version = 5
        ctrl._inflight_by_group_id = {"g": (task, 0)}
        ctrl._rollout_recovery_enabled = False

        with pytest.raises(BaseExceptionGroup) as exc_info:
            await ctrl._abort_stale_inflight()
        assert exc_info.value.subgroup(RuntimeError) is not None

    asyncio.run(_main())


def test_rollout_pump_failure_cancels_sibling_and_releases_capacity() -> None:
    class _FailingRolloutManager:
        def __init__(self) -> None:
            self._started = 0
            self._both_started = asyncio.Event()
            self.sibling_cancelled = False

        async def generate_and_push(
            self,
            prompt: Any,
            *,
            target_step: int | None = None,
            inflight_registry: dict[str, tuple[asyncio.Task[None], int]] | None = None,
            replacement_index: int = 0,
        ) -> None:
            del target_step, inflight_registry, replacement_index
            self._started += 1
            if self._started == 2:
                self._both_started.set()
            await self._both_started.wait()

            content = prompt["message_log"][0]["content"]
            if content == "fail":
                raise RuntimeError("injected rollout failure")

            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                self.sibling_cancelled = True
                raise

    async def _main() -> None:
        manager = _FailingRolloutManager()
        controller_cls = SingleControllerActor.__ray_metadata__.modified_class
        ctrl = object.__new__(controller_cls)
        ctrl._rollout_runtime = RolloutRuntimeState()
        ctrl._async_cfg = SimpleNamespace(
            max_inflight_prompts=2,
            diagnostics=False,
            rollout_failure=_failure_cfg(),
        )
        ctrl._master_config = SimpleNamespace(
            grpo=GRPOConfig.model_construct(max_num_epochs=1)
        )
        ctrl._algo_cfg = ctrl._master_config.grpo
        ctrl._rollout_manager = manager
        ctrl._finalizer_actors = []
        # Over-sampled windowed policy: admit never gates (buffer unused here).
        ctrl._sampler = WindowedSampler(None, max_staleness_versions=1)
        ctrl._dataloader = [
            BatchedDataDict(
                {
                    "message_log": [
                        [{"role": "user", "content": "fail"}],
                        [{"role": "user", "content": "sibling"}],
                    ]
                }
            )
        ]
        ctrl._rollout_permitted = asyncio.Event()
        ctrl._rollout_permitted.set()
        ctrl._rollout_exhausted = asyncio.Event()
        ctrl._buffer_capacity = asyncio.Semaphore(2)
        ctrl._inflight_rollouts = 0
        ctrl._inflight_by_group_id = {}
        ctrl._dispatched_rollouts = set()
        ctrl._trainer_version = 0
        ctrl._current_epoch = 0
        _init_pump_ledgers(ctrl)

        with pytest.raises(ExceptionGroup) as exc_info:
            await asyncio.wait_for(ctrl._rollout_pump(), timeout=1.0)

        assert exc_info.value.subgroup(RuntimeError) is not None
        assert manager.sibling_cancelled
        assert ctrl._inflight_rollouts == 0
        assert ctrl._buffer_capacity._value == 2
        assert ctrl._dispatched_rollouts == set()
        assert not ctrl._rollout_exhausted.is_set()

    asyncio.run(_main())


def test_rollout_pump_releases_permits_when_child_never_starts(monkeypatch) -> None:
    class _NeverCalledRolloutManager:
        async def generate_and_push(
            self,
            prompt: Any,
            *,
            target_step: int | None = None,
            inflight_registry: dict[str, tuple[asyncio.Task[None], int]] | None = None,
            replacement_index: int = 0,
        ) -> None:
            del prompt, target_step, inflight_registry, replacement_index
            raise AssertionError("cancelled child unexpectedly started")

    class _CancelBeforeStartTaskGroup:
        def __init__(self) -> None:
            self._tasks: list[asyncio.Task[None]] = []

        async def __aenter__(self) -> _CancelBeforeStartTaskGroup:
            return self

        async def __aexit__(self, *args: Any) -> bool:
            await asyncio.gather(*self._tasks, return_exceptions=True)
            return False

        def create_task(self, coro: Any) -> asyncio.Task[None]:
            task = asyncio.create_task(coro)
            task.cancel()
            self._tasks.append(task)
            return task

    real_semaphore = asyncio.Semaphore
    created_semaphores: list[asyncio.Semaphore] = []

    def _recording_semaphore(value: int) -> asyncio.Semaphore:
        semaphore = real_semaphore(value)
        created_semaphores.append(semaphore)
        return semaphore

    monkeypatch.setattr(asyncio, "Semaphore", _recording_semaphore)
    monkeypatch.setattr(asyncio, "TaskGroup", _CancelBeforeStartTaskGroup)

    async def _main() -> None:
        controller_cls = SingleControllerActor.__ray_metadata__.modified_class
        ctrl = object.__new__(controller_cls)
        ctrl._rollout_runtime = RolloutRuntimeState()
        ctrl._async_cfg = SimpleNamespace(
            max_inflight_prompts=1,
            diagnostics=False,
            rollout_failure=_failure_cfg(),
        )
        ctrl._master_config = SimpleNamespace(
            grpo=GRPOConfig.model_construct(max_num_epochs=1)
        )
        ctrl._algo_cfg = ctrl._master_config.grpo
        ctrl._rollout_manager = _NeverCalledRolloutManager()
        ctrl._finalizer_actors = []
        # Over-sampled windowed policy: admit never gates (buffer unused here).
        ctrl._sampler = WindowedSampler(None, max_staleness_versions=1)
        ctrl._dataloader = [
            BatchedDataDict({"message_log": [[{"role": "user", "content": "prompt"}]]})
        ]
        ctrl._rollout_permitted = asyncio.Event()
        ctrl._rollout_permitted.set()
        ctrl._rollout_exhausted = asyncio.Event()
        ctrl._buffer_capacity = real_semaphore(1)
        ctrl._inflight_rollouts = 0
        ctrl._inflight_by_group_id = {}
        ctrl._dispatched_rollouts = set()
        ctrl._trainer_version = 0
        ctrl._current_epoch = 0
        _init_pump_ledgers(ctrl)

        await ctrl._rollout_pump()
        await asyncio.sleep(0)

        assert ctrl._buffer_capacity._value == 1
        assert created_semaphores[0]._value == 1
        assert ctrl._inflight_rollouts == 0
        assert ctrl._dispatched_rollouts == set()
        assert ctrl._rollout_exhausted.is_set()

    asyncio.run(_main())


@pytest.mark.parametrize("row_counts", [(3, 4), (7, 8), (3, 8)])
@pytest.mark.parametrize("threshold", [None, 0.75, 0.8])
@pytest.mark.parametrize("forest_training", [False, True])
def test_min_valid_fraction_counts_rollouts_independently_of_segments(
    row_counts: tuple[int, int],
    threshold: float | None,
    forest_training: bool,
) -> None:
    valid_rows, total_rows = row_counts
    # Three of four owners verified, regardless of how many rows they produced.
    # Ordinary capture has one row per owner and needs no forest metrics.
    finalized = FinalizedGroup(
        meta=None,
        group_min_wv=0,
        group_max_wv=0,
        staging_keys=[],
        valid_row_count=valid_rows,
        total_row_count=total_rows,
        metrics=(
            {
                "finalize/logical_owner_count": 4.0,
                "finalize/valid_logical_owner_count": 3.0,
            }
            if forest_training
            else {}
        ),
    )
    counts = (3, 4) if forest_training else row_counts
    dropped = threshold is not None and counts[0] / counts[1] < threshold
    ctrl = object.__new__(SingleControllerActor.__ray_metadata__.modified_class)
    ctrl._master_config = SimpleNamespace(
        token_capture=SimpleNamespace(
            min_valid_fraction_per_group=threshold,
            forest=SimpleNamespace(enabled=forest_training),
        ),
    )

    assert ctrl._valid_fraction_counts(finalized) == (counts if dropped else None)


@pytest.mark.parametrize("has_spare", [False, True])
def test_below_valid_fraction_outcome_substitutes_or_closes_short(
    has_spare: bool, capsys: pytest.CaptureFixture[str]
) -> None:
    """The pump acts on the finalize cut's decision instead of re-deciding it."""
    spare = {"message_log": [[{"role": "user", "content": "spare"}]], "idx": 1}
    rejected = BelowValidFractionGroup(
        replacement=spare if has_spare else None,
        lineage_group_id="spare-group" if has_spare else None,
        target_step=0,
        reward_observations=[],
        zero_variance=True,
        valid_count=3,
        total_count=4,
    )
    committed = FinalizedGroup(
        meta=None, group_min_wv=0, group_max_wv=0, staging_keys=[]
    )

    async def run() -> None:
        ctrl = object.__new__(SingleControllerActor.__ray_metadata__.modified_class)
        ctrl._async_cfg = SimpleNamespace(
            max_inflight_prompts=1, diagnostics=False, rollout_failure=_failure_cfg()
        )
        ctrl._master_config = SimpleNamespace(
            grpo=GRPOConfig.model_construct(max_num_epochs=1),
            token_capture=SimpleNamespace(
                min_valid_fraction_per_group=0.8, forest=SimpleNamespace(enabled=False)
            ),
        )
        ctrl._algo_cfg = ctrl._master_config.grpo
        request = SimpleNamespace(group_id="group")
        ctrl._rollout_manager = SimpleNamespace(
            generate_for_finalization=AsyncMock(return_value=(request, {})),
            record_finalizer_dropped_prompt=MagicMock(),
            # The capture path tallies every finalized group's rewards before deciding
            # whether to keep it, so the fake needs this whatever the threshold does.
            record_group_rewards=MagicMock(),
            stats=SimpleNamespace(committed=0),
        )
        _init_pump_ledgers(ctrl)
        ctrl._finalizer_actors = [object()]
        ctrl._finalize_with_actor = AsyncMock(side_effect=[rejected, committed])
        # in_order stamps the batch for step 0, so the step the finalize cut
        # replaces into (or credits short) is visible.
        ctrl._buffer = _RecordingBuffer()
        ctrl._sampler = InOrderSampler(ctrl._buffer, max_lookahead_versions=1)
        ctrl._dataloader = [
            BatchedDataDict({"message_log": [[{"role": "user", "content": "prompt"}]]})
        ]
        ctrl._rollout_permitted = asyncio.Event()
        ctrl._rollout_permitted.set()
        ctrl._rollout_exhausted = asyncio.Event()
        ctrl._buffer_capacity = asyncio.Semaphore(1)
        ctrl._inflight_rollouts = 0
        ctrl._inflight_by_group_id = {}
        ctrl._dispatched_rollouts = set()
        ctrl._trainer_version = 0
        ctrl._current_epoch = 0

        await ctrl._rollout_pump()

        # The finalize cut decides replacement and shortfall from these, so the
        # pump must pass the stamped step and its replacement count.
        assert [call.kwargs for call in ctrl._finalize_with_actor.await_args_list] == [
            {"target_step": 0, "replacements_used": 0}
        ] + ([{"target_step": 0, "replacements_used": 1}] if has_spare else [])
        # The finalize cut owns the shortfall credit; the pump adds none.
        assert ctrl._rollout_runtime.batch_shortfall == {}
        assert ctrl._rollout_exhausted.is_set()
        assert ctrl._rollout_manager.stats.committed == int(has_spare)
        assert ctrl._buffer_capacity._value == int(not has_spare)
        assert ctrl._inflight_rollouts == 0
        generate = ctrl._rollout_manager.generate_for_finalization
        if has_spare:
            # The spare runs under the lineage reserved inside the finalize cut.
            assert generate.await_count == 2
            assert generate.await_args.args == (spare,)
            assert generate.await_args.kwargs["lineage_group_id"] == "spare-group"
            ctrl._rollout_manager.record_finalizer_dropped_prompt.assert_not_called()
        else:
            assert generate.await_count == 1
            ctrl._rollout_manager.record_finalizer_dropped_prompt.assert_called_once()

    asyncio.run(run())
    assert "(3/4 < 0.8)" in capsys.readouterr().out


@pytest.mark.parametrize("has_spare", [False, True])
def test_zero_variance_outcome_substitutes_from_the_filtered_pool_or_closes_short(
    has_spare: bool, capsys: pytest.CaptureFixture[str]
) -> None:
    """A filtered group draws only the dynamic-sampling budget, never a failure retry."""
    spare = {"message_log": [[{"role": "user", "content": "spare"}]], "idx": 1}
    # Step 1 lent the finished group that filled step 0, so the spare repays step 1.
    rejected = ZeroVarianceGroup(
        replacement=spare if has_spare else None,
        lineage_group_id="spare-group" if has_spare else None,
        target_step=1,
        reward_observations=[],
        zero_variance=True,
    )
    committed = FinalizedGroup(
        meta=None, group_min_wv=0, group_max_wv=0, staging_keys=[]
    )

    async def run() -> None:
        ctrl = object.__new__(SingleControllerActor.__ray_metadata__.modified_class)
        ctrl._async_cfg = SimpleNamespace(
            max_inflight_prompts=1, diagnostics=False, rollout_failure=_failure_cfg()
        )
        ctrl._master_config = SimpleNamespace(
            grpo=GRPOConfig.model_construct(max_num_epochs=1),
            token_capture=SimpleNamespace(
                min_valid_fraction_per_group=None, forest=SimpleNamespace(enabled=False)
            ),
        )
        ctrl._algo_cfg = ctrl._master_config.grpo
        request = SimpleNamespace(group_id="group")
        ctrl._rollout_manager = SimpleNamespace(
            generate_for_finalization=AsyncMock(return_value=(request, {})),
            record_finalizer_dropped_prompt=MagicMock(),
            record_group_rewards=MagicMock(),
            stats=SimpleNamespace(committed=0, zero_variance_groups=0),
        )
        _init_pump_ledgers(ctrl)
        ctrl._finalizer_actors = [object()]
        ctrl._finalize_with_actor = AsyncMock(side_effect=[rejected, committed])
        ctrl._buffer = _RecordingBuffer()
        ctrl._sampler = InOrderSampler(ctrl._buffer, max_lookahead_versions=1)
        ctrl._dataloader = [
            BatchedDataDict({"message_log": [[{"role": "user", "content": "prompt"}]]})
        ]
        ctrl._rollout_permitted = asyncio.Event()
        ctrl._rollout_permitted.set()
        ctrl._rollout_exhausted = asyncio.Event()
        ctrl._buffer_capacity = asyncio.Semaphore(1)
        ctrl._inflight_rollouts = 0
        ctrl._inflight_by_group_id = {}
        ctrl._dispatched_rollouts = set()
        ctrl._trainer_version = 0
        ctrl._current_epoch = 0

        await ctrl._rollout_pump()

        # The spare is generated for the step the finalize cut reserved it for, and
        # it does not spend the fault-tolerance budget.
        assert [call.kwargs for call in ctrl._finalize_with_actor.await_args_list] == [
            {"target_step": 0, "replacements_used": 0}
        ] + ([{"target_step": 1, "replacements_used": 0}] if has_spare else [])
        assert ctrl._rollout_manager.stats.zero_variance_groups == 1
        assert ctrl._rollout_manager.stats.committed == int(has_spare)
        assert ctrl._buffer_capacity._value == int(not has_spare)
        assert ctrl._inflight_rollouts == 0
        # A filtered group is a healthy rollout, not an infrastructure drop.
        ctrl._rollout_manager.record_finalizer_dropped_prompt.assert_not_called()
        generate = ctrl._rollout_manager.generate_for_finalization
        if has_spare:
            assert generate.await_count == 2
            assert generate.await_args.args == (spare,)
            assert generate.await_args.kwargs["lineage_group_id"] == "spare-group"
            # Counted against the step that was repaid.
            assert ctrl._batch_replacements == {1: 1}
            tallies = ctrl._rollout_manager.record_group_rewards.call_args_list
            assert [call.kwargs["replacement_index"] for call in tallies] == [0, 1]
        else:
            assert generate.await_count == 1

    asyncio.run(run())
    assert "its voting rewards carry no signal" in capsys.readouterr().out


def test_a_group_rejected_for_both_reasons_tallies_each_attempt_once(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Fault-tolerance and filtered replacements share one tally index sequence."""
    below_valid = BelowValidFractionGroup(
        replacement={"message_log": [[{"role": "user", "content": "a"}]], "idx": 1},
        lineage_group_id=None,
        target_step=0,
        reward_observations=[],
        zero_variance=False,
        valid_count=3,
        total_count=4,
    )
    zero_variance = ZeroVarianceGroup(
        replacement={"message_log": [[{"role": "user", "content": "b"}]], "idx": 2},
        lineage_group_id=None,
        target_step=0,
        reward_observations=[],
        zero_variance=True,
    )
    committed = FinalizedGroup(
        meta=None, group_min_wv=0, group_max_wv=0, staging_keys=[]
    )

    async def run() -> None:
        ctrl = object.__new__(SingleControllerActor.__ray_metadata__.modified_class)
        ctrl._async_cfg = SimpleNamespace(
            max_inflight_prompts=1, diagnostics=False, rollout_failure=_failure_cfg()
        )
        ctrl._master_config = SimpleNamespace(
            grpo=GRPOConfig.model_construct(max_num_epochs=1),
            token_capture=SimpleNamespace(
                min_valid_fraction_per_group=0.8, forest=SimpleNamespace(enabled=False)
            ),
        )
        ctrl._algo_cfg = ctrl._master_config.grpo
        request = SimpleNamespace(group_id="group")
        ctrl._rollout_manager = SimpleNamespace(
            generate_for_finalization=AsyncMock(return_value=(request, {})),
            record_finalizer_dropped_prompt=MagicMock(),
            record_group_rewards=MagicMock(),
            stats=SimpleNamespace(committed=0, zero_variance_groups=0),
        )
        _init_pump_ledgers(ctrl)
        ctrl._finalizer_actors = [object()]
        ctrl._finalize_with_actor = AsyncMock(
            side_effect=[below_valid, zero_variance, committed]
        )
        ctrl._buffer = _RecordingBuffer()
        ctrl._sampler = InOrderSampler(ctrl._buffer, max_lookahead_versions=1)
        ctrl._dataloader = [
            BatchedDataDict({"message_log": [[{"role": "user", "content": "prompt"}]]})
        ]
        ctrl._rollout_permitted = asyncio.Event()
        ctrl._rollout_permitted.set()
        ctrl._rollout_exhausted = asyncio.Event()
        ctrl._buffer_capacity = asyncio.Semaphore(1)
        ctrl._inflight_rollouts = 0
        ctrl._inflight_by_group_id = {}
        ctrl._dispatched_rollouts = set()
        ctrl._trainer_version = 0
        ctrl._current_epoch = 0

        await ctrl._rollout_pump()

        # Only the fault-tolerance replacement spends that budget.
        assert [
            call.kwargs["replacements_used"]
            for call in ctrl._finalize_with_actor.await_args_list
        ] == [0, 1, 1]
        tallies = ctrl._rollout_manager.record_group_rewards.call_args_list
        assert [call.kwargs["replacement_index"] for call in tallies] == [0, 1, 2]
        assert ctrl._rollout_manager.stats.zero_variance_groups == 1
        assert ctrl._rollout_manager.stats.committed == 1

    asyncio.run(run())
    capsys.readouterr()


def _claiming_controller(*, spares: int, exhausted: bool = False) -> Any:
    ctrl = object.__new__(SingleControllerActor.__ray_metadata__.modified_class)
    ctrl._dynamic_sampling_enabled = True
    # Claiming a filtered spare only applies to a sampler that pools replacements;
    # a non-pooled sampler (windowed) refills from later dispatches and never waits.
    ctrl._sampler = SimpleNamespace(uses_pooled_replacements=True)
    ctrl._rollout_runtime = RolloutRuntimeState()
    ctrl._rollout_runtime.filtered_reserve = deque({"idx": i} for i in range(spares))
    ctrl._filtered_spares_claimed = 0
    ctrl._dataloader_exhausted = exhausted
    return ctrl


def test_claiming_a_filtered_spare_waits_until_one_is_unclaimed() -> None:
    """Two finalizing groups cannot both count on the pool's only spare."""

    async def run() -> None:
        ctrl = _claiming_controller(spares=1)

        async def second_claim() -> int:
            async with ctrl._claim_filtered_spare():
                return ctrl._filtered_spares_claimed

        async with ctrl._claim_filtered_spare():
            assert ctrl._filtered_spares_claimed == 1
            waiting = asyncio.create_task(second_claim())
            await asyncio.sleep(0.25)
            assert not waiting.done()
            # The pump refilled the pool, so a second spare can be promised.
            ctrl._rollout_runtime.filtered_reserve.append({"idx": 9})
            assert await asyncio.wait_for(waiting, timeout=5) == 2
        assert ctrl._filtered_spares_claimed == 0

    asyncio.run(run())


def test_a_claim_is_released_when_finalization_fails() -> None:
    async def run() -> None:
        ctrl = _claiming_controller(spares=1)

        with pytest.raises(RuntimeError, match="boom"):
            async with ctrl._claim_filtered_spare():
                raise RuntimeError("boom")

        assert ctrl._filtered_spares_claimed == 0

    asyncio.run(run())


def test_no_claim_is_made_once_the_dataloader_is_exhausted() -> None:
    """Nothing will refill an empty pool, so waiting for it would hang the group."""

    async def run() -> None:
        ctrl = _claiming_controller(spares=0, exhausted=True)

        async with ctrl._claim_filtered_spare():
            assert ctrl._filtered_spares_claimed == 0

    asyncio.run(run())


def test_claiming_does_nothing_without_dynamic_sampling() -> None:
    async def run() -> None:
        ctrl = _claiming_controller(spares=0)
        ctrl._dynamic_sampling_enabled = False

        async with ctrl._claim_filtered_spare():
            assert ctrl._filtered_spares_claimed == 0

    asyncio.run(run())


def test_pump_claims_and_pops_a_filtered_spare_for_a_real_zero_variance_rejection() -> (
    None
):
    """The pump drives a real finalize that classifies and pops the filtered spare.

    This covers the ``_claim_filtered_spare`` wrapper around the real
    ``_finalize_with_actor``: a finalized group whose voting rewards carry no signal
    is classified (not mocked) inside the finalize cut, rejected, its spare popped
    from the filtered pool, and the step refilled by the committed replacement.
    """
    # The first group is uniform (zero variance -> rejected); its filtered spare is
    # the second group, which has reward spread and commits.
    results = iter([_signal_result([1.0, 1.0]), _signal_result([1.0, 0.0])])

    class _ClassifyingRolloutManager:
        """Owns the voting settings and classifies finalized capture groups."""

        def __init__(self) -> None:
            self._masked_reward_policy = "include"
            self._overlong_filtering = False
            self.stats = SimpleNamespace(committed=0, zero_variance_groups=0)
            self.record_group_rewards = MagicMock()
            self.record_finalizer_dropped_prompt = MagicMock()
            self.record_canonical_publication = MagicMock()
            self.generated: list[Any] = []

        def _is_zero_variance_finalized(self, finalized: FinalizedGroup) -> bool:
            return RolloutManager._is_zero_variance_finalized(self, finalized)

        async def generate_for_finalization(
            self, prompt: Any, *, target_step: int | None = None, **kwargs: Any
        ) -> Any:
            del target_step, kwargs
            self.generated.append(prompt)
            return _request(), {}

    manager = _ClassifyingRolloutManager()

    class _ResultActor:
        """Finalizer actor returning the next pre-built result each call."""

        def __init__(self) -> None:
            self.finalize = SimpleNamespace(remote=self._remote)

        async def _remote(self, request: Any) -> FinalizedGroup:
            del request
            return next(results)

    actor = _ResultActor()

    async def run() -> None:
        ctrl = object.__new__(SingleControllerActor.__ray_metadata__.modified_class)
        ctrl._async_cfg = SimpleNamespace(
            max_inflight_prompts=1, diagnostics=False, rollout_failure=_failure_cfg()
        )
        ctrl._master_config = SimpleNamespace(
            grpo=GRPOConfig.model_construct(max_num_epochs=1, num_prompts_per_step=1),
            token_capture=SimpleNamespace(
                min_valid_fraction_per_group=None,
                forest=SimpleNamespace(enabled=False),
                staging_partition="staging",
            ),
        )
        ctrl._algo_cfg = ctrl._master_config.grpo
        ctrl._is_ppo = False
        ctrl._partition_id = "canonical"
        ctrl._dp_client = _DataPlaneClient()
        ctrl._rollout_manager = manager
        _init_pump_ledgers(ctrl)

        # Run real controller finalization with fake actor and data-plane endpoints.
        ctrl._data_plane_checkpoint_barrier = DataPlaneCheckpointBarrier()
        ctrl._available_finalizers = asyncio.Queue()
        ctrl._available_finalizers.put_nowait(actor)
        ctrl._active_finalizers = 0
        ctrl._finalizer_waiters = 0
        ctrl._finalizer_unknown_outcomes = 0
        ctrl._rollout_recovery_ledger = MagicMock()
        ctrl._rollout_recovery_ledger.__contains__.return_value = False
        ctrl._rollout_recovery_enabled = False
        ctrl._refit_cuts = SimpleNamespace(tokens_by_version=lambda _: {})

        # Dynamic sampling on, with one spare in the filtered pool for the
        # zero-variance rejection to consume.
        ctrl._dynamic_sampling_enabled = True
        ctrl._dataloader_exhausted = False
        ctrl._filtered_spares_claimed = 0
        ctrl._filtered_prompt_budget = 10
        ctrl._filtered_prompts_by_step = {}
        ctrl._rollout_runtime.filtered_reserve = deque(
            [{"message_log": [[{"role": "user", "content": "spare"}]], "idx": 1}]
        )
        ctrl._rollout_runtime.steps_allowed_short = set()

        ctrl._buffer = _RecordingBuffer()
        ctrl._buffer.commit_finalized = AsyncMock()
        ctrl._buffer.abort = MagicMock()
        ctrl._sampler = InOrderSampler(ctrl._buffer, max_lookahead_versions=1)
        ctrl._finalizer_actors = [actor]
        ctrl._dataloader = [
            BatchedDataDict({"message_log": [[{"role": "user", "content": "prompt"}]]})
        ]
        ctrl._rollout_permitted = asyncio.Event()
        ctrl._rollout_permitted.set()
        ctrl._rollout_exhausted = asyncio.Event()
        ctrl._buffer_capacity = asyncio.Semaphore(1)
        ctrl._inflight_rollouts = 0
        ctrl._inflight_by_group_id = {}
        ctrl._dispatched_rollouts = set()
        ctrl._trainer_version = 0
        ctrl._current_epoch = 0

        # The pump must claim the spare before the finalize cut pops it, so record
        # the claim count held inside finalization.
        claims_during_finalize: list[int] = []
        finalize = ctrl._finalize_with_actor

        async def finalize_with_claim(*args: Any, **kwargs: Any) -> Any:
            claims_during_finalize.append(ctrl._filtered_spares_claimed)
            return await finalize(*args, **kwargs)

        ctrl._finalize_with_actor = finalize_with_claim

        await ctrl._rollout_pump()

        # The zero-variance group was classified and rejected, its spare popped
        # from the filtered pool and charged, and the replacement committed.
        assert manager.stats.zero_variance_groups == 1
        assert manager.stats.committed == 1
        assert not ctrl._rollout_runtime.filtered_reserve
        assert ctrl._filtered_prompts_by_step == {0: 1}
        # The pump held the spare's claim across finalization, then released it.
        assert claims_during_finalize[0] == 1
        assert ctrl._filtered_spares_claimed == 0
        # Two generations: the rejected group and its filtered replacement.
        assert len(manager.generated) == 2
        # Both tallies recorded; the rejection carried the zero-variance verdict.
        tallies = manager.record_group_rewards.call_args_list
        assert [call.kwargs["zero_variance"] for call in tallies] == [True, False]

    asyncio.run(run())


def test_actor_path_releases_generation_permit_before_finalization() -> None:
    class _SplitRolloutManager:
        def __init__(self) -> None:
            self.generated = 0
            self.two_generated = asyncio.Event()
            self.stats = SimpleNamespace(committed=0)

        def record_group_rewards(self, *args: Any, **kwargs: Any) -> None:
            del args, kwargs

        async def generate_for_finalization(
            self,
            prompt: Any,
            *,
            target_step: int | None = None,
            inflight_registry: dict[str, tuple[asyncio.Task[None], int]] | None = None,
        ) -> Any:
            del prompt, target_step, inflight_registry
            self.generated += 1
            if self.generated == 2:
                self.two_generated.set()
            return SimpleNamespace(group_id=f"g{self.generated}"), {}

    async def _main() -> None:
        manager = _SplitRolloutManager()
        release_finalizers = asyncio.Event()
        finalizers_started = 0

        async def _delayed_finalize(
            request: Any,
            rollout_metrics: dict[str, Any],
            *,
            target_step: int | None = None,
            replacements_used: int = 0,
        ) -> bool:
            nonlocal finalizers_started
            del request, rollout_metrics, target_step
            finalizers_started += 1
            await release_finalizers.wait()
            return FinalizedGroup(
                meta=None,
                group_min_wv=0,
                group_max_wv=0,
                staging_keys=[],
                valid_row_count=1,
                total_row_count=1,
            )

        controller_cls = SingleControllerActor.__ray_metadata__.modified_class
        ctrl = object.__new__(controller_cls)
        ctrl._rollout_runtime = RolloutRuntimeState()
        ctrl._async_cfg = SimpleNamespace(
            max_inflight_prompts=1,
            diagnostics=False,
            rollout_failure=_failure_cfg(),
        )
        ctrl._master_config = SimpleNamespace(
            grpo=GRPOConfig.model_construct(max_num_epochs=1),
            token_capture=SimpleNamespace(min_valid_fraction_per_group=None),
        )
        ctrl._algo_cfg = ctrl._master_config.grpo
        ctrl._rollout_manager = manager
        _init_pump_ledgers(ctrl)
        ctrl._finalizer_actors = [object()]
        ctrl._finalize_with_actor = _delayed_finalize
        ctrl._sampler = WindowedSampler(None, max_staleness_versions=1)
        ctrl._dataloader = [
            BatchedDataDict(
                {
                    "message_log": [
                        [{"role": "user", "content": "first"}],
                        [{"role": "user", "content": "second"}],
                    ]
                }
            )
        ]
        ctrl._rollout_permitted = asyncio.Event()
        ctrl._rollout_permitted.set()
        ctrl._rollout_exhausted = asyncio.Event()
        ctrl._buffer_capacity = asyncio.Semaphore(2)
        ctrl._inflight_rollouts = 0
        ctrl._inflight_by_group_id = {}
        ctrl._dispatched_rollouts = set()
        ctrl._trainer_version = 0
        ctrl._current_epoch = 0

        pump = asyncio.create_task(ctrl._rollout_pump())
        await asyncio.wait_for(manager.two_generated.wait(), timeout=1.0)
        await asyncio.sleep(0)
        assert finalizers_started == 2
        assert ctrl._inflight_rollouts == 0
        release_finalizers.set()
        await asyncio.wait_for(pump, timeout=1.0)

        # Successful commits transfer both buffer permits to the train pump.
        assert ctrl._buffer_capacity._value == 0
        assert ctrl._rollout_exhausted.is_set()

    asyncio.run(_main())


@pytest.mark.parametrize("committed", [False, True])
def test_actor_finalization_discards_recovery_ledger_ownership(
    committed: bool,
) -> None:
    class _RecoveryCaptureManager:
        def __init__(self) -> None:
            self.recovery_ledger = RolloutRecoveryLedger()
            self.stats = SimpleNamespace(committed=0)

        def record_group_rewards(self, *args: Any, **kwargs: Any) -> None:
            del args, kwargs

        def reserve_prompt_group(
            self,
            cut: DataPlaneMutationCut,
            prompt: Any,
            *,
            target_step: int | None,
            admitted: bool,
            admission_id: str,
        ) -> str:
            return self.recovery_ledger.reserve_group(
                cut,
                prompt_id=str(prompt["idx"]),
                prompt_payload=prompt,
                expected_generations=1,
                target_step=target_step,
                start_weight_version=0,
                admitted=admitted,
                admission_id=admission_id,
            ).group_id

        def mark_prompt_group_admitted(
            self,
            cut: DataPlaneMutationCut,
            group_id: str,
            *,
            target_step: int | None,
        ) -> None:
            self.recovery_ledger.mark_group_admitted(
                cut,
                group_id,
                target_step=target_step,
                start_weight_version=0,
            )

        def discard_prompt_group(
            self,
            cut: DataPlaneMutationCut,
            group_id: str,
        ) -> None:
            self.recovery_ledger.discard_group(cut, group_id)

        async def generate_for_finalization(
            self,
            prompt: Any,
            *,
            target_step: int | None,
            inflight_registry: dict[str, tuple[asyncio.Task[None], int]],
            lineage_group_id: str,
        ) -> Any:
            del prompt, target_step, inflight_registry
            assert self.recovery_ledger.get_group(lineage_group_id)
            return SimpleNamespace(group_id=lineage_group_id), {}

    async def _main() -> None:
        manager = _RecoveryCaptureManager()
        controller_cls = SingleControllerActor.__ray_metadata__.modified_class
        ctrl = object.__new__(controller_cls)
        ctrl._rollout_runtime = RolloutRuntimeState()
        ctrl._async_cfg = SimpleNamespace(
            max_inflight_prompts=1,
            diagnostics=False,
            rollout_failure=_failure_cfg(),
        )
        ctrl._master_config = SimpleNamespace(
            grpo=GRPOConfig.model_construct(max_num_epochs=1),
            token_capture=SimpleNamespace(min_valid_fraction_per_group=None),
        )
        ctrl._algo_cfg = ctrl._master_config.grpo
        ctrl._buffer = _RecordingBuffer()
        ctrl._rollout_manager = manager
        ctrl._sampler = WindowedSampler(None, max_staleness_versions=1)
        ctrl._dataloader = [
            BatchedDataDict(
                {
                    "idx": [7],
                    "message_log": [[{"role": "user", "content": "prompt"}]],
                }
            )
        ]
        ctrl._rollout_permitted = asyncio.Event()
        ctrl._rollout_permitted.set()
        ctrl._rollout_exhausted = asyncio.Event()
        ctrl._buffer_capacity = asyncio.Semaphore(1)
        ctrl._inflight_rollouts = 0
        ctrl._inflight_by_group_id = {}
        ctrl._dispatched_rollouts = set()
        ctrl._trainer_version = 0
        ctrl._current_epoch = 0
        ctrl._data_plane_checkpoint_barrier = DataPlaneCheckpointBarrier()
        _init_pump_ledgers(ctrl)
        ctrl._finalizer_actors = [object()]
        ctrl._rollout_recovery_enabled = True

        async def _finalize(
            request: Any,
            rollout_metrics: dict[str, Any],
            **_: Any,
        ) -> Any:
            async with ctrl._data_plane_checkpoint_barrier.mutation() as cut:
                manager.recovery_ledger.discard_group(cut, request.group_id)
            if not committed:
                return None
            return FinalizedGroup(
                meta=None,
                group_min_wv=0,
                group_max_wv=0,
                staging_keys=[],
                valid_row_count=1,
                total_row_count=1,
            )

        ctrl._finalize_with_actor = _finalize

        attach_rollout_checkpointing(ctrl)
        await ctrl._rollout_pump()

        assert manager.recovery_ledger.groups() == []
        assert manager.stats.committed == int(committed)
        # A committed group transfers its permit to the train pump; a dropped
        # group returns it immediately because no canonical replay row owns it.
        assert ctrl._buffer_capacity._value == (0 if committed else 1)
        assert ctrl._rollout_exhausted.is_set()

    asyncio.run(_main())


class _SnapshotSinkTrainer:
    """Picklable trainer stand-in: the controller registers snapshot sources on it."""

    def add_data_plane_snapshot_source(self, actor) -> None:
        pass

    def add_data_plane_snapshot_fn(self, fn) -> None:
        pass


@pytest.mark.vllm
def test_rollout_pump_writes_expected_tq_data(
    multi_step_setup_vllm_async,  # noqa: F811
    single_multi_step_calculator_input_sample,  # noqa: F811
    tmp_path,
):
    """SC._rollout_pump writes num_prompts * num_generations rows to TQ with the expected fields and tags."""
    vllm_generation, tokenizer, task_to_env, _, _ = multi_step_setup_vllm_async
    input_sample = single_multi_step_calculator_input_sample

    num_generations = 2
    num_prompts = 2
    # TQReplayBuffer.commit writes ``num_generations`` training rows per prompt.
    expected_samples = num_prompts * num_generations
    max_seq_len = 1024
    max_rollout_turns = input_sample["extra_env_info"]["max_steps"] + 1

    tq_actor = _TQActor.remote(
        partition_id=_PARTITION_ID,
        fields=_BULK_FIELDS,
        num_samples=expected_samples * 4,
        consumer_tasks=["train"],
    )
    dp_adapter = _SyncDPAdapter(tq_actor)

    master_config = MasterConfig.model_construct(
        data_plane={
            "enabled": True,
            "impl": "transfer_queue",
            "backend": "simple",
        },
        policy={
            "train_global_batch_size": expected_samples,
            "generation": {
                "top_k": None,
                "top_p": 1.0,
                "colocated": {"enabled": False},
            },
        },
        grpo=GRPOConfig.model_construct(
            num_prompts_per_step=num_prompts,
            num_generations_per_prompt=num_generations,
            max_num_steps=1,
            max_num_epochs=1,
        ),
        loss_fn=ClippedPGLossConfig(force_on_policy_ratio=False),
        async_rl=AsyncRLConfig(
            sampler=WindowedSamplerConfig(max_staleness_versions=1),
            min_groups_for_streaming_train=1,
            max_inflight_prompts=num_prompts,
            max_buffered_rollouts=num_prompts,
        ),
        logger=LoggerConfig(log_dir=str(tmp_path / "logs"), monitor_gpus=False),
        # Actor __init__ builds a CheckpointManager + TimeoutChecker from
        # this block; enabled=False keeps the run write-free.
        checkpointing=CheckpointingConfig(
            enabled=False,
            checkpoint_dir=str(tmp_path / "checkpoints"),
            metric_name=None,
            higher_is_better=False,
            keep_top_k=None,
            save_period=10_000,
            save_optimizer=False,
            checkpoint_must_save_by=None,
        ),
    )
    # Wrap each value in a single-element list so size==1 and v[0] returns the original field.
    batched_sample = BatchedDataDict({k: [v] for k, v in input_sample.items()})
    dataloader = [batched_sample] * num_prompts

    tq_buffer = TQReplayBuffer(
        dp_adapter,
        partition_id=_PARTITION_ID,
        pad_value_dict={"token_ids": int(tokenizer.pad_token_id or 0)},
        include_message_violation_fields=False,
    )
    rollout_manager = RolloutManager(
        tokenizer=tokenizer,
        task_to_env=task_to_env,
        num_generations_per_prompt=num_generations,
        max_seq_len=max_seq_len,
        rollout_recovery_config=RolloutRecoveryConfig(),
        max_rollout_turns=max_rollout_turns,
        policy_generation=vllm_generation,
        use_nemo_gym=False,
        tq_buffer=tq_buffer,
    )
    actor_args = SingleControllerActorArgs(
        gen_handle=vllm_generation,
        trainer_handle=_SnapshotSinkTrainer(),
        env_handles={},
        train_cluster=None,  # type: ignore[arg-type]  # unused by _rollout_pump
        inference_cluster=None,  # type: ignore[arg-type]
        dp_client=dp_adapter,
        dataloader=dataloader,
        weight_synchronizer=object(),  # type: ignore[arg-type]
        advantage_estimator=None,
        loss_fn=None,  # type: ignore[arg-type]
        rollout_manager=rollout_manager,
        tq_buffer=tq_buffer,
        partition_id=_PARTITION_ID,
        save_state=_initial_grpo_save_state(),
        last_checkpoint_path=None,
        finalizer_actors=[],
        advantage_actors=[],
    )
    ctrl = SingleControllerActor.remote(
        master_config=master_config,
        actor_args=actor_args,
        setup_timing_metrics=SetupTimingMetrics(),
    )

    vllm_generation.prepare_for_generation()
    ray.get(ctrl._rollout_pump.remote())
    vllm_generation.finish_generation()

    sample_ids = ray.get(tq_actor.list_sample_ids.remote(_PARTITION_ID))
    assert len(sample_ids) == expected_samples

    # pack_payload stamps sample_ids as ``{group_uuid}_g{i}``.
    group_ids: set[str] = set()
    for sid in sample_ids:
        head, _, tail = sid.rpartition("_g")
        assert head and tail.isdigit(), f"unexpected sample_id: {sid}"
        group_ids.add(head)
    assert len(group_ids) == num_prompts

    bulk = ray.get(
        tq_actor.get_samples.remote(
            sample_ids=sample_ids,
            partition_id=_PARTITION_ID,
            select_fields=_BULK_FIELDS,
        )
    )
    assert set(bulk.keys()) >= set(_BULK_FIELDS), (
        f"missing bulk fields: {set(_BULK_FIELDS) - set(bulk.keys())}"
    )

    input_lengths = bulk["input_lengths"].long()
    assert input_lengths.shape[0] == expected_samples
    assert torch.all(input_lengths > 0)
    assert torch.allclose(
        bulk["sample_mask"].float(),
        torch.ones(expected_samples, dtype=torch.float32),
    )
    assert not bulk["mask_sample"].bool().any()
    assert not bulk["truncated"].bool().any()

    # Same deterministic prompt as test_async_rollout_manager: the model
    # solves the calculator task every time -> reward == 1.0 and decoded
    # tail contains " 16".
    rewards = bulk["total_reward"].float().flatten()
    assert rewards.shape == (expected_samples,)
    assert torch.allclose(rewards, torch.ones(expected_samples)), (
        f"expected all rewards == 1.0, got {rewards.tolist()}"
    )

    input_ids = bulk["input_ids"]
    token_mask = bulk["token_mask"]
    for i in range(expected_samples):
        length = int(input_lengths[i])
        decoded = tokenizer.decode(
            input_ids[i, :length].tolist(), skip_special_tokens=False
        )
        assert " 16" in decoded[-64:], (
            f"sample {i}: decoded tail {decoded[-64:]!r} missing ' 16'"
        )
        assert int(token_mask[i, :length].sum().item()) > 0, (
            f"sample {i}: token_mask has no assistant tokens"
        )

    tags = ray.get(
        tq_actor.get_tags.remote(partition_id=_PARTITION_ID, sample_ids=sample_ids)
    )
    for tag in tags:
        assert tag["weight_version"] == 0
        assert tag["prompt_idx"] == input_sample["idx"]
        assert tag["rollout_category"] == input_sample["task_name"]
        assert set(tag) == {
            "weight_version",
            "prompt_idx",
            "group_id",
            "rollout_category",
            "num_invalid_tool_calls",
            "num_malformed_thinking",
            "num_assistant_messages",
            "num_routed_experts_backfilled",
        }


def test_dynamic_sampling_off_keeps_the_original_admission_wait() -> None:
    ctrl = _pump_controller(_ScriptedRolloutManager([]), [_batch("a"), _batch("b")])
    wait = AsyncMock(wraps=ctrl._sampler.wait_until_admissible)
    ctrl._sampler.wait_until_admissible = wait
    asyncio.run(asyncio.wait_for(ctrl._rollout_pump(), timeout=2))
    assert wait.await_count == 2
    assert not ctrl._rollout_runtime.filtered_reserve
