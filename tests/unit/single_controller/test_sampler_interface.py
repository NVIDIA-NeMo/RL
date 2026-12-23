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

"""Contract tests for the split PromptGroupSampler policies + factory.

CPU-only; mirrors the FakeBuffer surface used by test_staleness_sampler.py.
Covers what the split buys over the monolithic sampler: per-policy admission,
InOrderSampler's target_step-keyed evict (evict/select agree by construction),
and FQN loading of an out-of-repo sampler.
"""

from __future__ import annotations

import asyncio

import pytest
from pydantic import TypeAdapter, ValidationError

from nemo_rl.algorithms.async_utils.replay_buffer import DataPlaneCheckpointBarrier
from nemo_rl.algorithms.async_utils.staleness_sampler import (
    CustomSamplerConfig,
    InOrderSampler,
    InOrderSamplerConfig,
    PromptGroupSampler,
    ReadyFirstSampler,
    ReadyFirstSamplerConfig,
    SamplerConfig,
    TransactionalAdmissionSampler,
    WeightFifoSampler,
    WeightFifoSamplerConfig,
    WindowedSampler,
    WindowedSamplerConfig,
    create_sampler,
    require_drop_accounting_members,
    required_buffer_capacity_for_config,
    sampler_supports_buffer_checkpoint,
    sampler_supports_training_claims,
    sampler_supports_transactional_admission,
)
from nemo_rl.algorithms.single_controller_utils.config import (
    AsyncRLConfig,
    validate_sampler_buffer_capacity,
)
from nemo_rl.data_plane import KVBatchMeta
from nemo_rl.data_plane.schema import ROLLOUT_METRICS


class FakeBuffer:
    """Minimal TQReplayBuffer surface the samplers read/mutate."""

    def __init__(self, partition_id: str = "rollout_data") -> None:
        self._partition_id = partition_id
        self.meta_list: list[KVBatchMeta | None] = []
        self.start_weight_list: list[int] = []
        self.end_weight_list: list[int] = []
        self.target_step_list: list[int | None] = []
        self.ready_list: list[bool] = []
        self.remove_calls: list[tuple[list[int], bool]] = []
        self.claim_calls: list[list[int]] = []

    def add(
        self,
        group_id: str,
        weight: int,
        *,
        ready: bool = True,
        target_step: int | None = None,
        rollout_metrics: dict[str, float] | None = None,
    ) -> None:
        meta = KVBatchMeta(
            partition_id=self._partition_id,
            task_name=None,
            sample_ids=[f"{group_id}_g0"],
            extra_info={ROLLOUT_METRICS: [dict(rollout_metrics or {})]},
            tags=[{"weight_version": weight, "group_id": group_id}],
        )
        self.meta_list.append(meta if ready else None)
        self.start_weight_list.append(weight)
        self.end_weight_list.append(weight)
        self.target_step_list.append(target_step)
        self.ready_list.append(ready)

    async def remove(self, idxs: list[int], remove_in_dp: bool) -> int:
        self.remove_calls.append((list(idxs), remove_in_dp))
        for i in sorted(idxs, reverse=True):
            del self.meta_list[i]
            del self.start_weight_list[i]
            del self.end_weight_list[i]
            del self.target_step_list[i]
            del self.ready_list[i]
        return len(idxs)

    async def claim_for_training(self, idxs: list[int]) -> int:
        self.claim_calls.append(list(idxs))
        return await self.remove(idxs, remove_in_dp=False)


def _run(coro):
    return asyncio.run(coro)


class TestBuiltinsImplementInterface:
    @pytest.mark.parametrize(
        "sampler",
        [
            WindowedSampler(FakeBuffer(), max_staleness_versions=1),
            ReadyFirstSampler(FakeBuffer(), max_staleness_versions=1),
            WeightFifoSampler(FakeBuffer(), max_staleness_versions=1),
            InOrderSampler(FakeBuffer(), max_lookahead_versions=1),
        ],
    )
    def test_isinstance_protocol(self, sampler):
        assert isinstance(sampler, PromptGroupSampler)
        assert isinstance(sampler, TransactionalAdmissionSampler)


class TestDropAccounting:
    """What each built-in says losing a prompt group for good costs."""

    def test_in_order_charges_the_stamped_step_and_uses_the_pool(self):
        sampler = InOrderSampler(FakeBuffer(), max_lookahead_versions=1)
        charged = sampler.charge_step_for_lost_group(
            target_step=3, assembling_version=7
        )
        assert charged == 3
        assert sampler.uses_pooled_replacements is True
        assert sampler.closes_short_at_exhaustion is False

    @pytest.mark.parametrize(
        "sampler",
        [
            ReadyFirstSampler(FakeBuffer(), max_staleness_versions=1),
            WeightFifoSampler(FakeBuffer(), max_staleness_versions=1),
        ],
        ids=["ready_first", "weight_fifo"],
    )
    def test_gated_samplers_charge_the_step_being_assembled(self, sampler):
        unstamped = sampler.charge_step_for_lost_group(
            target_step=None, assembling_version=7
        )
        assert unstamped == 7
        assert sampler.closes_short_at_exhaustion is False

    def test_weight_fifo_has_no_spare_pool_but_ready_first_does(self):
        """A weight_fifo replacement lands in a newer weight bucket, so it has no pool."""
        buf = FakeBuffer()
        assert (
            WeightFifoSampler(buf, max_staleness_versions=1).uses_pooled_replacements
            is False
        )
        assert (
            ReadyFirstSampler(buf, max_staleness_versions=1).uses_pooled_replacements
            is True
        )

    def test_windowed_charges_nothing_and_closes_short_at_the_end(self):
        sampler = WindowedSampler(FakeBuffer(), max_staleness_versions=1)
        assert (
            sampler.charge_step_for_lost_group(target_step=None, assembling_version=7)
            is None
        )
        assert (
            sampler.charge_step_for_lost_group(target_step=3, assembling_version=7)
            is None
        )
        assert sampler.uses_pooled_replacements is False
        assert sampler.closes_short_at_exhaustion is True

    def test_a_custom_subclass_of_a_builtin_keeps_that_policy(self):
        sampler = EchoSampler(FakeBuffer(), max_lookahead_versions=1)
        charged = sampler.charge_step_for_lost_group(
            target_step=2, assembling_version=9
        )
        assert charged == 2


class TestAdmission:
    def test_wait_does_not_advance_gated_dispatch_cursor(self):
        sampler = InOrderSampler(FakeBuffer(), max_lookahead_versions=1)

        _run(sampler.wait_until_admissible(trainer_version_fn=lambda: 0))

        assert sampler.dispatch_index == -1

        async def commit() -> int | None:
            async with DataPlaneCheckpointBarrier().mutation() as cut:
                return sampler.commit_admission(cut)

        assert _run(commit()) == 0
        assert sampler.dispatch_index == 0

    def test_expired_cut_cannot_advance_gated_dispatch_cursor(self):
        sampler = InOrderSampler(FakeBuffer(), max_lookahead_versions=1)

        async def commit_after_cut_expires() -> None:
            async with DataPlaneCheckpointBarrier().mutation() as cut:
                pass

            with pytest.raises(RuntimeError, match="no longer active"):
                sampler.commit_admission(cut)

        _run(commit_after_cut_expires())
        assert sampler.dispatch_index == -1

    def test_windowed_never_gates_and_never_stamps(self):
        s = WindowedSampler(FakeBuffer(), max_staleness_versions=2)
        # trainer stuck at 0, but over-sampled admission returns immediately.
        assert _run(s.admit(trainer_version_fn=lambda: 0)) is None
        assert _run(s.admit(trainer_version_fn=lambda: 0)) is None

    def test_in_order_stamps_monotonic_dispatch_index(self):
        s = InOrderSampler(FakeBuffer(), max_lookahead_versions=5)
        assert _run(s.admit(trainer_version_fn=lambda: 10)) == 0
        assert _run(s.admit(trainer_version_fn=lambda: 10)) == 1

    def test_weight_fifo_gates_on_lookahead_and_does_not_stamp(self):
        # dispatch_index starts at -1; window 0 => admits exactly one batch
        # ahead of the trainer, then blocks. Assert the second admit would block
        # by giving it a trainer_version that keeps the gate closed.
        s = WeightFifoSampler(FakeBuffer(), max_staleness_versions=0)
        assert _run(s.admit(trainer_version_fn=lambda: 0)) is None  # -1 -> 0
        # Now dispatch_index=0, trainer=0, window=0 -> 0 >= 0 blocks forever.
        with pytest.raises(asyncio.TimeoutError):
            _run(asyncio.wait_for(s.admit(trainer_version_fn=lambda: 0), timeout=0.05))

    def test_ready_first_opens_one_more_batch_after_trainer_advances(self):
        trainer_version = 0
        s = ReadyFirstSampler(FakeBuffer(), max_staleness_versions=1)

        # eta=1 admits the live batch and one lookahead batch without stamping.
        assert _run(s.admit(trainer_version_fn=lambda: trainer_version)) is None
        assert _run(s.admit(trainer_version_fn=lambda: trainer_version)) is None
        with pytest.raises(asyncio.TimeoutError):
            _run(
                asyncio.wait_for(
                    s.admit(trainer_version_fn=lambda: trainer_version), timeout=0.05
                )
            )

        trainer_version = 1
        assert _run(s.admit(trainer_version_fn=lambda: trainer_version)) is None
        with pytest.raises(asyncio.TimeoutError):
            _run(
                asyncio.wait_for(
                    s.admit(trainer_version_fn=lambda: trainer_version), timeout=0.05
                )
            )


class TestInOrderEvictMatchesSelect:
    """The bug the split fixes: monolithic evict keyed on weight could drop a
    slot whose target_step was still upcoming. InOrderSampler keys evict on
    target_step, so it never drops a slot select would later match."""

    def test_future_target_not_evicted_even_if_weight_out_of_window(self):
        buf = FakeBuffer()
        # weight far below the window, but target_step is still upcoming.
        buf.add("g", weight=0, ready=True, target_step=2)
        s = InOrderSampler(buf, max_lookahead_versions=1)
        removed = _run(s.evict(current_train_weight=2))
        assert removed == 0  # target_step 2 == current, not past -> kept
        assert len(buf.target_step_list) == 1

    def test_past_target_ready_slot_is_evicted(self):
        buf = FakeBuffer()
        buf.add("g", weight=0, ready=True, target_step=1)
        s = InOrderSampler(buf, max_lookahead_versions=1)
        removed = _run(s.evict(current_train_weight=3))  # target 1 < 3 -> stale
        assert removed == 1

    def test_unready_slot_is_never_evicted(self):
        buf = FakeBuffer()
        buf.add("g", weight=0, ready=False, target_step=1)
        s = InOrderSampler(buf, max_lookahead_versions=1)
        # past target, but unready -> skipped to avoid the commit race.
        assert _run(s.evict(current_train_weight=5)) == 0

    def test_select_waits_for_complete_dp_multiple(self):
        buffer = FakeBuffer()
        for group_index in range(127):
            buffer.add(f"g{group_index}", weight=0, target_step=0)
        sampler = InOrderSampler(buffer, max_lookahead_versions=1)

        first_meta, first_count = _run(
            sampler.select(
                current_train_weight=0,
                min_prompt_groups=32,
                max_prompt_groups=128,
                group_multiple=2,
            )
        )
        assert first_count == 126
        assert len(first_meta.sample_ids) == 126
        assert len(buffer.meta_list) == 1

        waiting_meta, waiting_count = _run(
            sampler.select(
                current_train_weight=0,
                min_prompt_groups=2,
                max_prompt_groups=2,
                group_multiple=2,
            )
        )
        assert waiting_meta is None
        assert waiting_count == 0

        buffer.add("g127", weight=0, target_step=0)
        final_meta, final_count = _run(
            sampler.select(
                current_train_weight=0,
                min_prompt_groups=2,
                max_prompt_groups=2,
                group_multiple=2,
            )
        )
        assert final_count == 2
        assert len(final_meta.sample_ids) == 2


class TestFactory:
    @pytest.mark.parametrize(
        ("config", "expected"),
        [
            (WindowedSamplerConfig(), True),
            (ReadyFirstSamplerConfig(), True),
            (WeightFifoSamplerConfig(), True),
            (InOrderSamplerConfig(), True),
            (
                CustomSamplerConfig(target=f"{__name__}:EchoSampler"),
                False,
            ),
        ],
    )
    def test_capability_comes_from_sampler_class(self, config, expected):
        assert sampler_supports_buffer_checkpoint(config) is expected
        assert "supports_buffer_checkpoint" not in config.model_dump()

    def test_windowed_config_builds_windowed(self):
        s = create_sampler(
            FakeBuffer(), WindowedSamplerConfig(max_staleness_versions=3)
        )
        assert isinstance(s, WindowedSampler)
        assert s.max_staleness_versions == 3

    def test_in_order_config_builds_in_order(self):
        s = create_sampler(FakeBuffer(), InOrderSamplerConfig(max_lookahead_versions=2))
        assert isinstance(s, InOrderSampler)
        assert s.max_lookahead_versions == 2

    def test_weight_fifo_config_builds_weight_fifo(self):
        s = create_sampler(
            FakeBuffer(), WeightFifoSamplerConfig(max_staleness_versions=4)
        )
        assert isinstance(s, WeightFifoSampler)
        assert s.max_staleness_versions == 4

    def test_factory_rejects_dynamic_capability_before_construction(self):
        PropertyCapabilitySampler.constructed = False
        with pytest.raises(TypeError, match="boolean class attribute"):
            create_sampler(
                FakeBuffer(),
                CustomSamplerConfig(
                    target=f"{__name__}:PropertyCapabilitySampler",
                ),
            )
        assert not PropertyCapabilitySampler.constructed

    def test_custom_checkpoint_capability_is_discoverable_without_construction(self):
        CheckpointingEchoSampler.constructed = False
        assert sampler_supports_buffer_checkpoint(
            CustomSamplerConfig(
                target=f"{__name__}:CheckpointingEchoSampler",
            )
        )
        assert not CheckpointingEchoSampler.constructed

    @pytest.mark.parametrize(
        ("config", "expected"),
        [
            (InOrderSamplerConfig(), True),
            (CustomSamplerConfig(target=f"{__name__}:EchoSampler"), False),
            (
                CustomSamplerConfig(target=f"{__name__}:CheckpointingEchoSampler"),
                True,
            ),
        ],
    )
    def test_training_claim_capability_requires_custom_opt_in(self, config, expected):
        assert sampler_supports_training_claims(config) is expected

    def test_ready_first_config_builds_ready_first_sampler(self):
        s = create_sampler(
            FakeBuffer(),
            ReadyFirstSamplerConfig(max_staleness_versions=3),
        )
        assert isinstance(s, ReadyFirstSampler)
        assert s.max_staleness_versions == 3


class TestReadyFirstConfig:
    def test_discriminated_union_parses_ready_first(self):
        cfg = TypeAdapter(SamplerConfig).validate_python(
            {
                "name": "ready_first",
                "max_staleness_versions": 2,
            }
        )

        assert isinstance(cfg, ReadyFirstSamplerConfig)
        assert cfg.max_staleness_versions == 2

    @pytest.mark.parametrize(
        ("cfg", "expected", "instance_expected"),
        [
            pytest.param(
                ReadyFirstSamplerConfig(max_staleness_versions=2),
                12,
                12,
                id="gated_live_plus_lookahead",
            ),
            # Unordered + evicting, but claimed groups hold buffer permits until
            # step close: capacity must cover the step, not the dispatch floor.
            pytest.param(
                WindowedSamplerConfig(max_staleness_versions=1),
                4,
                4,
                id="windowed_step_size",
            ),
            pytest.param(
                CustomSamplerConfig(
                    target="nemo_rl.algorithms.async_utils.staleness_sampler:QueueRecycleSampler",
                    max_staleness_versions=2,
                ),
                1,
                1,
                id="custom_queue",
            ),
            pytest.param(
                CustomSamplerConfig(
                    target=f"{__name__}:EchoSampler", max_lookahead_versions=1
                ),
                None,
                8,
                id="custom_runtime_capacity",
            ),
        ],
    )
    def test_required_capacity_per_sampler_family(
        self, cfg, expected, instance_expected
    ):
        assert (
            required_buffer_capacity_for_config(
                cfg, groups_per_step=4, min_groups_for_streaming_train=3
            )
            == expected
        )
        sampler = create_sampler(FakeBuffer(), cfg, min_groups_for_streaming_train=3)
        assert sampler.required_buffer_capacity(groups_per_step=4) == instance_expected


class TestWindowedCapacity:
    """The streaming floor bounds a chunk; capacity must cover the whole step."""

    @pytest.mark.parametrize(
        ("groups_per_step", "floor"),
        [(4, 3), (8, 2), (1, 1)],
        ids=["step_above_floor", "step_above_lower_floor", "step_equals_floor"],
    )
    def test_capacity_is_the_step_size_not_the_streaming_floor(
        self, groups_per_step, floor
    ):
        cfg = WindowedSamplerConfig(max_staleness_versions=1)

        assert (
            required_buffer_capacity_for_config(
                cfg,
                groups_per_step=groups_per_step,
                min_groups_for_streaming_train=floor,
            )
            == groups_per_step
        )
        sampler = create_sampler(
            FakeBuffer(), cfg, min_groups_for_streaming_train=floor
        )
        assert (
            sampler.required_buffer_capacity(groups_per_step=groups_per_step)
            == groups_per_step
        )

    @pytest.mark.parametrize(
        ("max_buffered_rollouts", "should_raise"),
        [(64, False), (32, True)],
        ids=["capacity_equals_step", "capacity_at_streaming_floor"],
    )
    def test_setup_capacity_boundary_for_64_group_step(
        self, max_buffered_rollouts, should_raise
    ):
        cfg = WindowedSamplerConfig(max_staleness_versions=1)
        async_cfg = AsyncRLConfig(
            sampler=cfg,
            min_groups_for_streaming_train=32,
            max_buffered_rollouts=max_buffered_rollouts,
        )
        required = required_buffer_capacity_for_config(
            cfg, groups_per_step=64, min_groups_for_streaming_train=32
        )
        assert required == 64

        if should_raise:
            with pytest.raises(ValueError, match=r"required capacity \(64\)"):
                validate_sampler_buffer_capacity(
                    async_cfg,
                    required_capacity=required,
                    sampler_name=async_cfg.sampler.name,
                )
        else:
            validate_sampler_buffer_capacity(
                async_cfg,
                required_capacity=required,
                sampler_name=async_cfg.sampler.name,
            )

    def test_floor_may_stay_below_the_step_size(self):
        """The floor bounds one dispatch, so it may sit below the step size."""
        async_cfg = AsyncRLConfig(
            sampler=WindowedSamplerConfig(max_staleness_versions=1),
            min_groups_for_streaming_train=2,
            max_buffered_rollouts=3,
        )
        required = required_buffer_capacity_for_config(
            async_cfg.sampler,
            groups_per_step=3,
            min_groups_for_streaming_train=2,
        )
        assert required == 3
        validate_sampler_buffer_capacity(
            async_cfg,
            required_capacity=required,
            sampler_name=async_cfg.sampler.name,
        )

    def test_gated_capacity_is_unaffected_by_the_floor(self):
        """A gated sampler keeps its own formula whatever the floor is."""
        cfg = ReadyFirstSamplerConfig(max_staleness_versions=2)

        for floor in (2, 3, 32):
            assert (
                required_buffer_capacity_for_config(
                    cfg, groups_per_step=4, min_groups_for_streaming_train=floor
                )
                == 12
            )


class TestWarmupLookaheadWindow:
    """The PPO critic warmup widens the gate, so capacity must cover the peak."""

    def test_capacity_is_sized_from_the_warmup_window(self):
        cfg = InOrderSamplerConfig(
            max_lookahead_versions=1, warmup_lookahead_versions=3
        )

        # Steady state alone would be 4*(1+1)=8; the warmup peak needs 4*(3+1)=16.
        assert (
            required_buffer_capacity_for_config(
                cfg, groups_per_step=4, min_groups_for_streaming_train=1
            )
            == 16
        )
        sampler = create_sampler(FakeBuffer(), cfg)
        assert sampler.required_buffer_capacity(groups_per_step=4) == 16

    def test_capacity_is_unchanged_without_a_warmup_window(self):
        cfg = InOrderSamplerConfig(max_lookahead_versions=1)

        assert (
            required_buffer_capacity_for_config(
                cfg, groups_per_step=4, min_groups_for_streaming_train=1
            )
            == 8
        )
        sampler = create_sampler(FakeBuffer(), cfg)
        assert sampler.required_buffer_capacity(groups_per_step=4) == 8

    def test_capacity_does_not_shrink_when_the_gate_is_retuned(self):
        """Retuning must not let the reported requirement follow the live window."""
        sampler = InOrderSampler(
            FakeBuffer(), max_lookahead_versions=1, warmup_lookahead_versions=3
        )

        sampler.set_gate_window(1)

        assert sampler.required_buffer_capacity(groups_per_step=4) == 16

    def test_retuning_the_gate_reopens_admission(self):
        """The live window is what admit gates on, so widening it admits more."""
        s = InOrderSampler(
            FakeBuffer(), max_lookahead_versions=1, warmup_lookahead_versions=3
        )

        # dispatch_index starts at -1; window 1 admits the live batch and one
        # lookahead batch against a trainer parked at 0, then blocks.
        assert _run(s.admit(trainer_version_fn=lambda: 0)) == 0
        assert _run(s.admit(trainer_version_fn=lambda: 0)) == 1
        with pytest.raises(asyncio.TimeoutError):
            _run(asyncio.wait_for(s.admit(trainer_version_fn=lambda: 0), timeout=0.05))

        s.set_gate_window(3)

        assert _run(s.admit(trainer_version_fn=lambda: 0)) == 2
        assert _run(s.admit(trainer_version_fn=lambda: 0)) == 3
        with pytest.raises(asyncio.TimeoutError):
            _run(asyncio.wait_for(s.admit(trainer_version_fn=lambda: 0), timeout=0.05))

        # ...and shrinking it back closes the gate again: at dispatch_index 3 a
        # trainer on version 2 is inside the warmup window but outside the steady one.
        s.set_gate_window(1)

        with pytest.raises(asyncio.TimeoutError):
            _run(asyncio.wait_for(s.admit(trainer_version_fn=lambda: 2), timeout=0.05))

    def test_set_gate_window_rejects_a_negative_window(self):
        sampler = InOrderSampler(FakeBuffer(), max_lookahead_versions=1)

        with pytest.raises(ValueError, match="gate_window must be non-negative"):
            sampler.set_gate_window(-1)

    def test_only_gated_samplers_can_be_retuned(self):
        """WindowedSampler has no gate, so it deliberately has no setter.

        SC PPO is validated to run under in_order, so the driver never reaches
        a sampler that lacks it.
        """
        assert not hasattr(
            WindowedSampler(FakeBuffer(), max_staleness_versions=1),
            "set_gate_window",
        )

    def test_warmup_window_below_the_steady_window_is_rejected(self):
        with pytest.raises(ValidationError):
            InOrderSamplerConfig(max_lookahead_versions=2, warmup_lookahead_versions=1)

    def test_discriminated_union_parses_the_warmup_window(self):
        cfg = TypeAdapter(SamplerConfig).validate_python(
            {
                "name": "in_order",
                "max_lookahead_versions": 1,
                "warmup_lookahead_versions": 4,
            }
        )

        assert isinstance(cfg, InOrderSamplerConfig)
        assert cfg.warmup_lookahead_versions == 4


class TestCustomFqnSampler:
    def test_custom_target_must_be_a_class(self):
        with pytest.raises(TypeError, match="not a class"):
            create_sampler(
                FakeBuffer(),
                CustomSamplerConfig(
                    target=f"{__name__}:NOT_A_SAMPLER_CLASS",
                ),
            )

    def test_custom_target_loads_out_of_repo_sampler(self):
        # A user sampler defined anywhere importable; here, this test module.
        s = create_sampler(
            FakeBuffer(),
            CustomSamplerConfig(
                target=f"{__name__}:EchoSampler", max_lookahead_versions=1
            ),
        )
        assert isinstance(s, EchoSampler)
        assert isinstance(s, PromptGroupSampler)
        assert s.max_lookahead_versions == 1


def _custom(cls_name: str) -> CustomSamplerConfig:
    return CustomSamplerConfig(target=f"{__name__}:{cls_name}")


@pytest.mark.parametrize(
    ("cfg", "expected"),
    [
        (InOrderSamplerConfig(max_lookahead_versions=1), True),
        (ReadyFirstSamplerConfig(max_staleness_versions=1), True),
        (WindowedSamplerConfig(max_staleness_versions=1), True),
        (_custom("EchoSampler"), True),
        (_custom("NoDropAccounting"), False),
    ],
)
def test_filter_refill_requires_separate_admission_wait(cfg, expected):
    assert sampler_supports_transactional_admission(cfg) is expected


class TestRequireDropAccountingMembers:
    def test_raises_when_no_member_is_defined(self):
        with pytest.raises(ValueError, match="missing the required"):
            require_drop_accounting_members(_custom("NoDropAccounting"))

    def test_names_the_missing_members_of_a_partial_implementation(self):
        with pytest.raises(ValueError) as excinfo:
            require_drop_accounting_members(_custom("PartialDropAccounting"))
        text = str(excinfo.value)
        # The reported list names the three members this class omits and not the one
        # it declares (``uses_pooled_replacements``).
        reported = text.split("attribute(s) ", 1)[1].split("]", 1)[0]
        assert "closes_short_at_exhaustion" in reported
        assert "requires_shortfall_reconciliation" in reported
        assert "charge_step_for_lost_group" in reported
        assert "uses_pooled_replacements" not in reported

    @pytest.mark.parametrize(
        "cfg",
        [
            _custom("FullDropAccounting"),
            _custom("EchoSampler"),
            WindowedSamplerConfig(max_staleness_versions=1),
            InOrderSamplerConfig(max_lookahead_versions=1),
        ],
        ids=["full-protocol", "base-sampler-subclass", "windowed", "in_order"],
    )
    def test_silent_when_the_members_are_declared_or_sampler_is_built_in(self, cfg):
        # A fully-declared custom class, or any built-in, passes without raising.
        assert require_drop_accounting_members(cfg) is None

    def test_flags_assigned_in_init_are_rejected(self):
        """Setup inspects the class, before __init__ runs, so instance-only flags
        are invisible here and the check must reject the sampler.
        """
        with pytest.raises(ValueError) as excinfo:
            require_drop_accounting_members(_custom("InstanceAttrDropAccounting"))

        text = str(excinfo.value)
        assert "Declare them as class" in text
        # The flags set in __init__ are not visible to the pre-construction check,
        # so they are reported missing.
        assert "uses_pooled_replacements" in text


class TestWindowedSelect:
    def test_selects_ready_groups_in_window(self):
        buf = FakeBuffer()
        buf.add("a", weight=3)
        buf.add("b", weight=5)  # current
        buf.add("c", weight=1)  # below window (5-2=3)
        s = WindowedSampler(buf, max_staleness_versions=2)
        meta, n = _run(
            s.select(current_train_weight=5, min_prompt_groups=1, max_prompt_groups=8)
        )
        assert n == 2  # a(3) and b(5); c(1) excluded
        assert len(buf.start_weight_list) == 1  # only c remains

    def test_carries_metrics_only_for_selected_groups(self):
        buf = FakeBuffer()
        buf.add("a", weight=5, rollout_metrics={"metric": 1.0})
        buf.add("b", weight=5, rollout_metrics={"metric": 2.0})
        buf.add("not-selected", weight=5, rollout_metrics={"metric": 100.0})
        sampler = WindowedSampler(buf, max_staleness_versions=1)

        meta, num_groups = _run(
            sampler.select(
                current_train_weight=5,
                min_prompt_groups=1,
                max_prompt_groups=2,
            )
        )

        assert num_groups == 2
        assert meta is not None
        assert meta.extra_info[ROLLOUT_METRICS] == [
            {"metric": 1.0},
            {"metric": 2.0},
        ]
        assert buf.start_weight_list == [5]

    def test_carries_metrics_for_groups_restored_without_them(self):
        buf = FakeBuffer()
        buf.add("restored", weight=5)
        buf.add("fresh", weight=5, rollout_metrics={"metric": 2.0})
        # A checkpoint written before per-group metrics existed restores metas
        # whose extra_info has no ROLLOUT_METRICS key at all.
        restored_meta = buf.meta_list[0]
        assert restored_meta is not None
        restored_meta.extra_info.pop(ROLLOUT_METRICS)
        sampler = WindowedSampler(buf, max_staleness_versions=1)

        meta, num_groups = _run(
            sampler.select(
                current_train_weight=5,
                min_prompt_groups=1,
                max_prompt_groups=2,
            )
        )

        assert num_groups == 2
        assert meta is not None
        assert meta.extra_info[ROLLOUT_METRICS] == [{"metric": 2.0}]

    def test_below_min_returns_none(self):
        buf = FakeBuffer()
        buf.add("a", weight=5)
        s = WindowedSampler(buf, max_staleness_versions=2)
        assert _run(
            s.select(current_train_weight=5, min_prompt_groups=2, max_prompt_groups=8)
        ) == (None, 0)

    def test_unready_excluded(self):
        buf = FakeBuffer()
        buf.add("a", weight=5, ready=False)
        s = WindowedSampler(buf, max_staleness_versions=2)
        assert _run(
            s.select(current_train_weight=5, min_prompt_groups=1, max_prompt_groups=8)
        ) == (None, 0)

    def test_freshest_first_orders_by_lag(self):
        buf = FakeBuffer()
        buf.add("old", weight=1)
        buf.add("new", weight=5)
        s = WindowedSampler(buf, max_staleness_versions=10, sample_freshest_first=True)
        meta, n = _run(
            s.select(current_train_weight=5, min_prompt_groups=1, max_prompt_groups=1)
        )
        # freshest (weight 5) picked first -> "old" (weight 1) remains.
        assert n == 1
        assert buf.start_weight_list == [1]


class TestWeightFifoSelect:
    def test_drains_oldest_in_window_weight_first(self):
        buf = FakeBuffer()
        buf.add("old1", weight=3)
        buf.add("new", weight=5)
        buf.add("old2", weight=3)
        s = WeightFifoSampler(buf, max_staleness_versions=5)
        meta, n = _run(
            s.select(current_train_weight=5, min_prompt_groups=1, max_prompt_groups=8)
        )
        assert n == 2  # both weight-3 groups; weight-5 waits its turn
        assert buf.start_weight_list == [5]

    def test_waits_for_partial_oldest_batch(self):
        buf = FakeBuffer()
        buf.add("old", weight=3)
        s = WeightFifoSampler(buf, max_staleness_versions=5)
        # oldest weight has only 1 group but min is 2 -> wait (None), don't skip
        # ahead to a newer weight.
        assert _run(
            s.select(current_train_weight=5, min_prompt_groups=2, max_prompt_groups=8)
        ) == (None, 0)

    def test_empty_window_returns_none(self):
        buf = FakeBuffer()
        buf.add("future", weight=9)
        s = WeightFifoSampler(buf, max_staleness_versions=2)
        assert _run(
            s.select(current_train_weight=5, min_prompt_groups=1, max_prompt_groups=8)
        ) == (None, 0)


class TestReadyFirstSelect:
    def test_select_waits_for_complete_dp_multiple(self):
        buffer = FakeBuffer()
        for group_index in range(3):
            buffer.add(f"g{group_index}", weight=0)
        sampler = ReadyFirstSampler(buffer, max_staleness_versions=1)

        first_meta, first_count = _run(
            sampler.select(
                current_train_weight=0,
                min_prompt_groups=2,
                max_prompt_groups=4,
                group_multiple=2,
            )
        )
        assert first_count == 2
        assert len(first_meta.sample_ids) == 2
        assert len(buffer.meta_list) == 1

        waiting_meta, waiting_count = _run(
            sampler.select(
                current_train_weight=0,
                min_prompt_groups=2,
                max_prompt_groups=4,
                group_multiple=2,
            )
        )
        assert waiting_meta is None
        assert waiting_count == 0

    def test_mixes_ready_weight_versions_in_buffer_order(self):
        buf = FakeBuffer()
        buf.add("old", weight=1)
        buf.add("current", weight=3)
        buf.add("middle", weight=2)
        buf.add("future", weight=4)
        s = ReadyFirstSampler(buf, max_staleness_versions=1)

        meta, n = _run(
            s.select(current_train_weight=3, min_prompt_groups=3, max_prompt_groups=3)
        )

        assert n == 3
        assert meta is not None
        assert meta.sample_ids == ["old_g0", "current_g0", "middle_g0"]
        assert buf.start_weight_list == [4]

    def test_no_eviction_keeps_late_straggler_selectable(self):
        buf = FakeBuffer()
        buf.add("late", weight=0)
        s = ReadyFirstSampler(buf, max_staleness_versions=1)

        assert _run(s.evict(current_train_weight=5)) == 0
        meta, n = _run(
            s.select(current_train_weight=5, min_prompt_groups=1, max_prompt_groups=1)
        )

        assert n == 1
        assert meta is not None
        assert meta.sample_ids == ["late_g0"]
        assert buf.remove_calls == [([0], False)]


class TestInOrderSelect:
    def test_matches_target_step_ignoring_weight_window(self):
        buf = FakeBuffer()
        # weight far outside any window, but target_step == trainer version.
        buf.add("g", weight=100, target_step=5)
        s = InOrderSampler(buf, max_lookahead_versions=1)
        meta, n = _run(
            s.select(current_train_weight=5, min_prompt_groups=1, max_prompt_groups=8)
        )
        assert n == 1

    def test_non_matching_target_not_selected(self):
        buf = FakeBuffer()
        buf.add("g", weight=5, target_step=6)
        s = InOrderSampler(buf, max_lookahead_versions=1)
        assert _run(
            s.select(current_train_weight=5, min_prompt_groups=1, max_prompt_groups=8)
        ) == (None, 0)

    @pytest.mark.parametrize("lookahead", [1, 2, 4])
    def test_aligned_chunks_keep_lookahead_targets_separate(self, lookahead):
        buffer = FakeBuffer()
        sampler = InOrderSampler(buffer, max_lookahead_versions=lookahead)
        for index in range(4):
            buffer.add(f"future{index}", weight=0, target_step=lookahead)
            buffer.add(f"current{index}", weight=0, target_step=0)

        for start in (0, 2):
            meta, count = _run(
                sampler.select(
                    current_train_weight=0,
                    min_prompt_groups=1,
                    max_prompt_groups=2,
                    group_multiple=2,
                )
            )
            assert count == 2
            assert meta.sample_ids == [
                f"current{i}_g0" for i in range(start, start + 2)
            ]

        assert buffer.target_step_list == [lookahead] * 4


@pytest.fixture(
    params=[
        WindowedSamplerConfig(),
        ReadyFirstSamplerConfig(),
        WeightFifoSamplerConfig(),
        InOrderSamplerConfig(),
    ],
    ids=lambda config: config.name,
)
def aligned_sampler(request: pytest.FixtureRequest):
    buffer = FakeBuffer()
    return create_sampler(buffer, request.param), buffer


class TestGroupAlignedSelection:
    def test_keeps_unaligned_remainder_until_more_groups_arrive(self, aligned_sampler):
        sampler, buffer = aligned_sampler
        for index in range(53):
            buffer.add(str(index), weight=0, target_step=0)

        meta, count = _run(
            sampler.select(
                current_train_weight=0,
                min_prompt_groups=32,
                max_prompt_groups=256,
                group_multiple=8,
            )
        )

        assert count == 48
        assert meta.sample_ids == [f"{index}_g0" for index in range(48)]
        assert buffer.remove_calls == [(list(range(48)), False)]
        assert [meta.sample_ids for meta in buffer.meta_list] == [
            [f"{index}_g0"] for index in range(48, 53)
        ]
        for index in range(53, 56):
            buffer.add(str(index), weight=0, target_step=0)

        remaining, count = _run(
            sampler.select(
                current_train_weight=0,
                min_prompt_groups=8,
                max_prompt_groups=8,
                group_multiple=8,
            )
        )

        assert count == 8
        assert remaining.sample_ids == [f"{index}_g0" for index in range(48, 56)]
        assert buffer.meta_list == []

    def test_rounds_before_checking_readiness_threshold(self, aligned_sampler):
        sampler, buffer = aligned_sampler
        for index in range(35):
            buffer.add(str(index), weight=0, target_step=0)

        async def select():
            return await sampler.select(
                current_train_weight=0,
                min_prompt_groups=33,
                max_prompt_groups=64,
                group_multiple=8,
            )

        assert _run(select()) == (None, 0)
        assert buffer.remove_calls == []
        assert len(buffer.meta_list) == 35
        for index in range(35, 40):
            buffer.add(str(index), weight=0, target_step=0)

        meta, count = _run(select())
        assert count == 40
        assert meta.size == 40

    def test_caps_selection_before_rounding(self, aligned_sampler):
        sampler, buffer = aligned_sampler
        for index in range(53):
            buffer.add(str(index), weight=0, target_step=0)

        meta, count = _run(
            sampler.select(
                current_train_weight=0,
                min_prompt_groups=1,
                max_prompt_groups=50,
                group_multiple=8,
            )
        )

        assert count == meta.size == 48
        assert len(buffer.meta_list) == 5

    def test_does_not_claim_a_chunk_smaller_than_one_aligned_group_set(
        self, aligned_sampler
    ):
        sampler, buffer = aligned_sampler
        buffer.add("partial", weight=0, target_step=0)

        assert _run(
            sampler.select(
                current_train_weight=0,
                min_prompt_groups=1,
                max_prompt_groups=8,
                group_multiple=8,
            )
        ) == (None, 0)
        assert buffer.remove_calls == []

    @pytest.mark.parametrize("group_multiple", [0, -1])
    def test_rejects_nonpositive_multiple(self, aligned_sampler, group_multiple):
        sampler, buffer = aligned_sampler
        buffer.add("group", weight=0, target_step=0)

        with pytest.raises(ValueError, match="group_multiple"):
            _run(
                sampler.select(
                    current_train_weight=0,
                    min_prompt_groups=1,
                    max_prompt_groups=8,
                    group_multiple=group_multiple,
                )
            )
        assert buffer.remove_calls == []


class TestTailAwareSelection:
    def test_tail_aware_merges_88_32_8_into_88_40(self, aligned_sampler):
        sampler, buffer = aligned_sampler
        for index in range(88):
            buffer.add(str(index), weight=0, target_step=0)

        first, count = _run(
            sampler.select(
                current_train_weight=0,
                min_prompt_groups=32,
                max_prompt_groups=128,
                min_remaining_groups=16,
            )
        )
        assert count == first.size == 88
        for index in range(88, 120):
            buffer.add(str(index), weight=0, target_step=0)

        async def select_remaining():
            return await sampler.select(
                current_train_weight=0,
                min_prompt_groups=32,
                max_prompt_groups=40,
                min_remaining_groups=16,
            )

        # Repeated waiting polls neither claim nor remove the ready 32 groups.
        for _ in range(2):
            assert _run(select_remaining()) == (None, 0)
            assert buffer.claim_calls == [list(range(88))]
            assert buffer.remove_calls == [(list(range(88)), False)]
            assert len(buffer.meta_list) == 32
        for index in range(120, 128):
            buffer.add(str(index), weight=0, target_step=0)

        final, count = _run(select_remaining())
        assert count == final.size == 40
        assert first.sample_ids + final.sample_ids == [
            f"{index}_g0" for index in range(128)
        ]
        assert buffer.claim_calls == [list(range(88)), list(range(40))]
        assert buffer.meta_list == []

    def test_full_flush_caps_selection_before_claiming(
        self, aligned_sampler: tuple[PromptGroupSampler, FakeBuffer]
    ) -> None:
        sampler, buffer = aligned_sampler
        for index in range(136):
            buffer.add(
                str(index),
                weight=0,
                target_step=0,
                rollout_metrics={"metric": float(index)},
            )

        meta, count = _run(
            sampler.select(
                current_train_weight=0,
                min_prompt_groups=32,
                max_prompt_groups=128,
                group_multiple=8,
                min_remaining_groups=16,
            )
        )

        assert count == 128
        assert meta is not None
        assert meta.sample_ids == [f"{index}_g0" for index in range(128)]
        assert meta.extra_info[ROLLOUT_METRICS] == [
            {"metric": float(index)} for index in range(128)
        ]
        assert buffer.claim_calls == [list(range(128))]
        assert buffer.remove_calls == [(list(range(128)), False)]
        assert [item.sample_ids for item in buffer.meta_list] == [
            [f"{index}_g0"] for index in range(128, 136)
        ]

    @pytest.mark.parametrize(
        ("ready", "remaining", "minimum", "multiple", "expected"),
        [
            (8, 8, 8, 1, 8),  # The full final remainder may be below the floor.
            (31, 64, 32, 1, 0),
            (32, 64, 32, 1, 32),  # Equality at the chunk threshold is sufficient.
            (32, 48, 32, 1, 32),  # A tail exactly equal to the floor is sufficient.
            (114, 128, 32, 1, 0),
            (115, 128, 32, 8, 112),  # Apply the floor to the aligned candidate.
            (123, 128, 32, 8, 0),
        ],
    )
    def test_tail_aware_thresholds_and_full_flush(
        self, aligned_sampler, ready, remaining, minimum, multiple, expected
    ):
        sampler, buffer = aligned_sampler
        for index in range(ready):
            buffer.add(str(index), weight=0, target_step=0)

        meta, count = _run(
            sampler.select(
                current_train_weight=0,
                min_prompt_groups=minimum,
                max_prompt_groups=remaining,
                group_multiple=multiple,
                min_remaining_groups=16,
            )
        )
        assert count == expected
        assert len(buffer.meta_list) == ready - expected
        if expected:
            assert meta.size == expected
        else:
            assert meta is None
            assert buffer.claim_calls == buffer.remove_calls == []

    def test_defaults_preserve_unaligned_greedy_selection_and_small_tail(
        self, aligned_sampler
    ):
        sampler, buffer = aligned_sampler
        for index in range(119):
            buffer.add(str(index), weight=0, target_step=0)
        meta, count = _run(
            sampler.select(
                current_train_weight=0,
                min_prompt_groups=32,
                max_prompt_groups=128,
            )
        )
        assert count == meta.size == 119
        assert buffer.meta_list == []

    def test_tail_aware_rejects_negative_floor_without_claiming(self, aligned_sampler):
        sampler, buffer = aligned_sampler
        with pytest.raises(ValueError, match="min_remaining_groups"):
            _run(
                sampler.select(
                    current_train_weight=0,
                    min_prompt_groups=32,
                    max_prompt_groups=128,
                    min_remaining_groups=-1,
                )
            )
        assert buffer.remove_calls == []

    def test_tail_aware_rejects_unaligned_shrunken_target(self, aligned_sampler):
        sampler, buffer = aligned_sampler
        for index in range(125):
            buffer.add(str(index), weight=0, target_step=0)
        with pytest.raises(ValueError, match="max_prompt_groups.*multiple of 4"):
            _run(
                sampler.select(
                    current_train_weight=0,
                    min_prompt_groups=32,
                    max_prompt_groups=125,
                    group_multiple=4,
                    min_remaining_groups=16,
                )
            )
        assert buffer.remove_calls == []
        assert len(buffer.meta_list) == 125

    def test_tail_aware_does_not_fill_current_tail_with_future_batch(self):
        buffer = FakeBuffer()
        sampler = InOrderSampler(buffer, max_lookahead_versions=1)
        for index in range(32):
            buffer.add(f"current-{index}", weight=0, target_step=0)
        for index in range(8):
            buffer.add(f"future-{index}", weight=0, target_step=1)

        async def select():
            return await sampler.select(
                current_train_weight=0,
                min_prompt_groups=32,
                max_prompt_groups=40,
                min_remaining_groups=16,
            )

        assert _run(select()) == (None, 0)
        assert buffer.remove_calls == []
        for index in range(32, 40):
            buffer.add(f"current-{index}", weight=0, target_step=0)
        meta, count = _run(select())
        assert count == 40
        assert meta.sample_ids == [f"current-{index}_g0" for index in range(40)]
        assert buffer.target_step_list == [1] * 8


class TestDefaultEvictSkipsUnready:
    def test_windowed_evict_drops_ready_below_window(self):
        buf = FakeBuffer()
        buf.add("stale", weight=0, ready=True)
        buf.add("fresh", weight=5, ready=True)
        s = WindowedSampler(buf, max_staleness_versions=1)
        removed = _run(s.evict(current_train_weight=5))  # min_valid = 4
        assert removed == 1
        assert buf.start_weight_list == [5]

    def test_windowed_evict_skips_unready_stale(self):
        buf = FakeBuffer()
        buf.add("stale_unready", weight=0, ready=False)
        s = WindowedSampler(buf, max_staleness_versions=1)
        assert _run(s.evict(current_train_weight=5)) == 0


class TestDispatchCursorRestore:
    """Checkpoint resume restores the exact last admitted dispatch batch."""

    def test_resumed_in_order_stamps_after_exact_cursor(self):
        s = InOrderSampler(FakeBuffer(), max_lookahead_versions=1)
        s.restore_dispatch_index(6)
        assert s.dispatch_index == 6
        assert _run(s.admit(trainer_version_fn=lambda: 7)) == 7
        assert _run(s.admit(trainer_version_fn=lambda: 8)) == 8
        assert s.dispatch_index == 8

    def test_resumed_gate_admits_window_then_blocks(self):
        s = WeightFifoSampler(FakeBuffer(), max_staleness_versions=0)
        s.restore_dispatch_index(6)
        # Resumed at step 7, window 0: one batch admitted, then the gate
        # closes exactly as it would on a fresh run at step 0.
        assert _run(s.admit(trainer_version_fn=lambda: 7)) is None
        with pytest.raises(asyncio.TimeoutError):
            _run(asyncio.wait_for(s.admit(trainer_version_fn=lambda: 7), timeout=0.05))

    def test_fresh_start_is_a_noop_seed(self):
        s = InOrderSampler(FakeBuffer(), max_lookahead_versions=1)
        s.set_dispatch_index(0)
        assert _run(s.admit(trainer_version_fn=lambda: 0)) == 0

    def test_dispatch_index_below_initial_value_rejected(self):
        with pytest.raises(ValueError, match="dispatch_index"):
            WindowedSampler(
                FakeBuffer(), max_staleness_versions=1
            ).restore_dispatch_index(-2)

    def test_custom_fqn_sampler_supports_exact_restore(self):
        from nemo_rl.algorithms.async_utils.staleness_sampler import (
            CustomSamplerConfig,
        )

        s = create_sampler(
            FakeBuffer(),
            CustomSamplerConfig(
                target=f"{__name__}:EchoSampler", max_lookahead_versions=1
            ),
        )
        s.restore_dispatch_index(5)
        assert _run(s.admit(trainer_version_fn=lambda: 6)) == 6


class TestInflightAbortPolicy:
    def test_windowed_aborts_only_below_weight_window(self):
        sampler = WindowedSampler(
            FakeBuffer(),
            max_staleness_versions=2,
        )

        assert sampler.should_abort_inflight(
            start_weight_version=2,
            current_train_weight=5,
        )
        assert not sampler.should_abort_inflight(
            start_weight_version=3,
            current_train_weight=5,
        )

    @pytest.mark.parametrize(
        "sampler",
        [
            WeightFifoSampler(FakeBuffer(), max_staleness_versions=1),
            InOrderSampler(FakeBuffer(), max_lookahead_versions=1),
        ],
    )
    def test_gated_samplers_never_abort_inflight(self, sampler):
        assert not sampler.should_abort_inflight(
            start_weight_version=0,
            current_train_weight=5,
        )


class NoDropAccounting:
    """Defines none of the drop-accounting members."""


class PartialDropAccounting:
    """Defines one member, which isinstance ignores because the rest are missing."""

    uses_pooled_replacements = False


class InstanceAttrDropAccounting:
    """Assigns the flags in __init__, where the setup check cannot see them."""

    def __init__(self) -> None:
        self.uses_pooled_replacements = False
        self.closes_short_at_exhaustion = True

    def charge_step_for_lost_group(self, *, target_step, assembling_version):
        return None


class FullDropAccounting:
    uses_pooled_replacements = False
    closes_short_at_exhaustion = True
    requires_shortfall_reconciliation = False

    def charge_step_for_lost_group(self, *, target_step, assembling_version):
        return None


class EchoSampler(InOrderSampler):
    """Stand-in for a user-defined sampler loaded by FQN."""


class InheritedWeightFifoSampler(WeightFifoSampler):
    """Custom policy retaining strict single-weight selection."""


class CheckpointingEchoSampler(EchoSampler):
    """Custom sampler with a static replay-checkpoint capability."""

    supports_buffer_checkpoint = True
    supports_training_claims = True
    constructed = False

    def __init__(self, *args, **kwargs) -> None:
        type(self).constructed = True
        super().__init__(*args, **kwargs)


class PropertyCapabilitySampler:
    """Invalid custom sampler whose capability requires construction."""

    constructed = False

    def __init__(self, *args, **kwargs) -> None:
        type(self).constructed = True

    @property
    def supports_buffer_checkpoint(self) -> bool:
        return True


NOT_A_SAMPLER_CLASS = object()
