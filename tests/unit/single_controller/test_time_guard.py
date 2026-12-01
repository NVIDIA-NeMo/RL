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
"""SingleController ``checkpoint_must_save_by`` guard: exit drain and projections.

These drive the real train pump in-process with the fakes from
test_checkpointing.py, so every save and loop exit goes through the pump's
ordinary guard path.
"""

from __future__ import annotations

import asyncio
import re
import time
from pathlib import Path
from typing import Any, Callable, Optional
from unittest.mock import MagicMock, patch

import pytest
from pydantic import ValidationError

import nemo_rl.algorithms.single_controller as single_controller_module
from nemo_rl.algorithms.async_utils.staleness_sampler import (
    WindowedSamplerConfig,
    sampler_supports_buffer_checkpoint,
)
from nemo_rl.algorithms.metric_utils import SetupTimingMetrics
from nemo_rl.algorithms.single_controller_utils import setup_single_controller
from nemo_rl.algorithms.single_controller_utils.config import MasterConfig
from nemo_rl.utils.checkpoint import CheckpointingConfig
from nemo_rl.utils.timer import TimeoutChecker
from tests.unit.single_controller.test_checkpointing import (
    _ACTOR_CLS,
    _actor_master_config,
    _FakeGeneration,
    _FakeRolloutManager,
    _FakeSampler,
    _FakeTQBuffer,
    _FakeTrainer,
    _FakeWeightSynchronizer,
    _make_actor_args,
    _RefitRecordingTrainer,
    _run_train_pump,
    _step_dir_names,
)
from tests.unit.single_controller.test_setup import (
    _make_master_config,
    patched_factories,  # noqa: F401
)


def _checkpointing(tmp_path: Path, **overrides: Any) -> CheckpointingConfig:
    """A CheckpointingConfig the time-guard options accept, unless overridden."""
    kwargs: dict[str, Any] = {
        "enabled": True,
        "checkpoint_dir": str(tmp_path / "checkpoints"),
        "metric_name": None,
        "higher_is_better": False,
        "save_data_plane": True,
        "checkpoint_must_save_by": "00:03:30:00",
    }
    kwargs.update(overrides)
    return CheckpointingConfig(**kwargs)


def _fire_time_guard_once(
    monkeypatch: pytest.MonkeyPatch, *, remaining_s: float
) -> None:
    """Fire the time guard on the first step, with a fixed time to the deadline."""
    fired: list[bool] = []

    def check_save(self: TimeoutChecker, *args: Any, **kwargs: Any) -> bool:
        if fired:
            return False
        fired.append(True)
        return True

    monkeypatch.setattr(TimeoutChecker, "check_save", check_save)
    monkeypatch.setattr(TimeoutChecker, "remaining_s", lambda self: remaining_s)
    monkeypatch.setattr(single_controller_module, "_EXIT_DRAIN_POLL_S", 0.001)


def _logged(actor: Any, prefix: str) -> dict[str, Any]:
    """Return the last metrics the mocked logger received under ``prefix``."""
    logged = [
        call.args[0]
        for call in actor._logger.log_metrics.call_args_list
        if call.kwargs.get("prefix") == prefix
    ]
    assert logged, f"nothing logged under prefix={prefix!r}"
    return logged[-1]


# ── exit drain ───────────────────────────────────────────────────────────────


class TestExitDrain:
    """checkpointing.exit_drain_max_s holds the time-guard save for the next batch.

    The guard fires on step 1 in every case, so step 1's checkpoint is the job's
    last. With the next batch incomplete, that save waits until the batch is
    complete, the cap or checkpoint_must_save_by is reached, or the drain fails --
    and is written in every one of those cases. The generation engine serves
    continuously throughout (the default _FakeGeneration does not block training).
    """

    @staticmethod
    def _config(tmp_path: Path, **overrides: Any) -> MasterConfig:
        kwargs: dict[str, Any] = {
            "max_num_steps": 4,
            "save_period": 100,
            # Finite so the guard line prints; check_save itself is scripted.
            "checkpoint_must_save_by": "00:01:00:00",
            "exit_drain_max_s": 60.0,
        }
        kwargs.update(overrides)
        return _actor_master_config(tmp_path, **kwargs)

    @staticmethod
    def _seed(
        raw_timing: Optional[list[dict[str, Any]]] = None,
    ) -> Callable[[Any], None]:
        """Mock the logger, and record the timer's metrics before the pump edits them."""

        def seed(actor: Any) -> None:
            assert not actor._gen.blocks_training()
            actor._logger = MagicMock()
            if raw_timing is None:
                return
            get_timing_metrics = actor._timer.get_timing_metrics

            def recording(*args: Any, **kwargs: Any) -> dict[str, Any]:
                metrics = get_timing_metrics(*args, **kwargs)
                raw_timing.append(dict(metrics))
                return metrics

            actor._timer.get_timing_metrics = recording

        return seed

    def test_exit_drain_unset_keeps_todays_behavior(self, tmp_path, capsys):
        mc = _actor_master_config(
            tmp_path,
            max_num_steps=4,
            save_period=100,
            checkpoint_must_save_by="00:00:00:00",
        )
        assert mc.checkpointing.exit_drain_max_s is None
        buffer = _FakeTQBuffer(ready_counts=[0])

        actor = _run_train_pump(mc, _make_actor_args(tq_buffer=buffer))

        assert buffer.ready_count_calls == []
        assert _step_dir_names(tmp_path / "checkpoints") == {"step_1"}
        assert actor._train_steps == 1
        out = capsys.readouterr().out
        # The guard's decision is logged either way, just without the drain's field.
        assert "time_guard: step=1 " in out
        assert "fire=True" in out
        assert "next_batch_ready" not in out
        assert "exit drain" not in out

    def test_guard_line_needs_a_deadline(self, tmp_path, capsys):
        mc = _actor_master_config(tmp_path, max_num_steps=2, save_period=100)

        _run_train_pump(mc, _make_actor_args())

        assert "time_guard:" not in capsys.readouterr().out

    def test_exit_drain_holds_save_until_next_batch_complete(
        self, tmp_path, monkeypatch, capsys
    ):
        _fire_time_guard_once(monkeypatch, remaining_s=60.0)
        mc = self._config(tmp_path, num_prompts_per_step=2, exit_drain_max_s=60.0)
        events: list[str] = []
        buffer = _FakeTQBuffer(ready_counts=[0, 1, 2], events=events)
        raw_timing: list[dict[str, Any]] = []

        actor = _run_train_pump(
            mc,
            _make_actor_args(
                trainer=_RefitRecordingTrainer(events),
                gen=_FakeGeneration(),
                tq_buffer=buffer,
            ),
            seed=self._seed(raw_timing),
        )

        # The guard line reads 0/2, the drain's first poll 1/2 and its second 2/2;
        # only then is step 1 written.
        assert events == ["poll", "poll", "poll", "save"]
        # The next batch is stamped with the trainer version the finished step
        # already bumped, not that version + 1.
        assert actor._trainer_version == 1
        assert buffer.ready_count_calls == [actor._trainer_version] * 3
        assert _step_dir_names(tmp_path / "checkpoints") == {"step_1"}
        train = _logged(actor, "train")
        assert train["exit_drain_complete"] == 1.0
        out = capsys.readouterr().out
        assert "next_batch_ready=0/2" in out
        assert (
            "time_guard: holding step 1 checkpoint until the batch for step 2 "
            "(target_step=1) is complete: ready 1/2" in out
        )
        assert "reason=batch_complete" in out
        assert "ready 2/2" in out
        # The hold is reported on its own and kept out of total_step_time.
        timing = _logged(actor, "timing/train")
        drain_s = train["exit_drain_seconds"]
        assert drain_s > 0
        assert timing["exit_drain"] == drain_s
        assert timing["total_step_time"] == max(
            0.0, raw_timing[-1]["total_step_time"] - drain_s
        )

    def test_exit_drain_cap_still_saves(self, tmp_path, monkeypatch, capsys):
        _fire_time_guard_once(monkeypatch, remaining_s=60.0)
        mc = self._config(tmp_path, exit_drain_max_s=0.05)
        buffer = _FakeTQBuffer(ready_counts=[0])

        actor = _run_train_pump(
            mc, _make_actor_args(tq_buffer=buffer), seed=self._seed()
        )

        out = capsys.readouterr().out
        assert out.count("time_guard: holding step 1") == 1
        assert "reason=max_drain" in out
        assert _step_dir_names(tmp_path / "checkpoints") == {"step_1"}
        train = _logged(actor, "train")
        assert train["exit_drain_complete"] == 0.0
        # Held for the whole cap (less float rounding), then saved anyway.
        assert train["exit_drain_seconds"] >= 0.049

    def test_exit_drain_respects_must_save_by(self, tmp_path, monkeypatch, capsys):
        _fire_time_guard_once(monkeypatch, remaining_s=0.0)
        mc = self._config(tmp_path, exit_drain_max_s=60.0)
        buffer = _FakeTQBuffer(ready_counts=[0])

        actor = _run_train_pump(
            mc, _make_actor_args(tq_buffer=buffer), seed=self._seed()
        )

        out = capsys.readouterr().out
        # Already at the deadline: one look and straight to the save, no sleep.
        assert "time_guard: holding" not in out
        assert "reason=must_save_by" in out
        # The guard line's read, then the drain's single poll.
        assert len(buffer.ready_count_calls) == 2
        assert _step_dir_names(tmp_path / "checkpoints") == {"step_1"}
        assert _logged(actor, "train")["exit_drain_complete"] == 0.0

    def test_exit_drain_ends_when_rollout_exhausted(
        self, tmp_path, monkeypatch, capsys
    ):
        _fire_time_guard_once(monkeypatch, remaining_s=60.0)
        mc = self._config(tmp_path, exit_drain_max_s=60.0)
        buffer = _FakeTQBuffer(ready_counts=[0])

        def seed(actor: Any) -> None:
            self._seed()(actor)
            readiness = actor._next_batch_readiness
            calls: list[None] = []

            def exhaust_on_second_poll() -> tuple[int, int]:
                result = readiness()
                calls.append(None)
                # Call 1 is the guard line, call 2 the hold's first poll; rollout
                # settles during call 3, the hold's second poll.
                if len(calls) == 3:
                    actor._rollout_exhausted.set()
                return result

            actor._next_batch_readiness = exhaust_on_second_poll

        actor = _run_train_pump(mc, _make_actor_args(tq_buffer=buffer), seed=seed)

        out = capsys.readouterr().out
        assert "time_guard: holding step 1" in out
        assert "reason=rollout_exhausted" in out
        assert len(buffer.ready_count_calls) == 3
        assert _step_dir_names(tmp_path / "checkpoints") == {"step_1"}
        train = _logged(actor, "train")
        assert train["exit_drain_complete"] == 0.0
        # Ended by exhaustion, well before the 60 s cap.
        assert train["exit_drain_seconds"] < 30.0

    def test_exit_drain_skipped_when_batch_already_complete(
        self, tmp_path, monkeypatch, capsys
    ):
        _fire_time_guard_once(monkeypatch, remaining_s=60.0)
        mc = self._config(tmp_path)
        buffer = _FakeTQBuffer(ready_counts=[2])

        actor = _run_train_pump(
            mc, _make_actor_args(tq_buffer=buffer), seed=self._seed()
        )

        out = capsys.readouterr().out
        assert "time_guard: holding" not in out
        assert "reason=batch_complete" in out
        assert _step_dir_names(tmp_path / "checkpoints") == {"step_1"}
        assert _logged(actor, "train")["exit_drain_complete"] == 1.0

    def test_exit_drain_skipped_on_last_step(self, tmp_path, monkeypatch, capsys):
        _fire_time_guard_once(monkeypatch, remaining_s=60.0)
        mc = self._config(tmp_path, max_num_steps=1)
        buffer = _FakeTQBuffer(ready_counts=[0])

        actor = _run_train_pump(
            mc, _make_actor_args(tq_buffer=buffer), seed=self._seed()
        )

        # Nothing trains after the last step, so there is no batch to wait for.
        assert buffer.ready_count_calls == []
        assert "exit drain" not in capsys.readouterr().out
        assert _step_dir_names(tmp_path / "checkpoints") == {"step_1"}
        assert "exit_drain_seconds" not in _logged(actor, "train")

    def test_exit_drain_error_still_saves(self, tmp_path, monkeypatch, capsys):
        _fire_time_guard_once(monkeypatch, remaining_s=60.0)
        mc = self._config(tmp_path)
        buffer = _FakeTQBuffer(ready_counts=[0])

        def seed(actor: Any) -> None:
            self._seed()(actor)
            target_groups_for_step = actor._target_groups_for_step

            def below_floor_for_step_1(step: int) -> int:
                if step == 1:
                    raise RuntimeError("injected: step 1 fell below the batch floor")
                return target_groups_for_step(step)

            actor._target_groups_for_step = below_floor_for_step_1

        actor = _run_train_pump(mc, _make_actor_args(tq_buffer=buffer), seed=seed)

        out = capsys.readouterr().out
        assert "next_batch_ready=unavailable (RuntimeError)" in out
        assert "injected: step 1 fell below the batch floor" in out
        assert "reason=error" in out
        assert _step_dir_names(tmp_path / "checkpoints") == {"step_1"}
        assert _logged(actor, "train")["exit_drain_complete"] == 0.0

    def test_exit_drain_cancelled_leaves_previous_checkpoint(
        self, tmp_path, monkeypatch
    ):
        """A job killed mid-hold never writes the held step.

        This is the exposure the drain accepts: the step lives only in memory for
        the hold, so the next job resumes from the checkpoint before it -- here,
        none at all.
        """
        _fire_time_guard_once(monkeypatch, remaining_s=60.0)
        mc = self._config(tmp_path, exit_drain_max_s=60.0)
        buffer = _FakeTQBuffer(ready_counts=[0])
        trainer = _FakeTrainer()

        async def _main():
            actor = _ACTOR_CLS(
                mc,
                _make_actor_args(trainer=trainer, tq_buffer=buffer),
                SetupTimingMetrics(),
            )
            actor._sampler = _FakeSampler(
                supports_buffer_checkpoint=sampler_supports_buffer_checkpoint(
                    mc.async_rl.sampler
                )
            )
            with patch("ray.cluster_resources", return_value={"GPU": 0}):
                pump = asyncio.create_task(actor._train_pump())
                # The guard line's read, then the drain's first poll: it is holding.
                async with asyncio.timeout(30.0):
                    while len(buffer.ready_count_calls) < 2:
                        await asyncio.sleep(0.001)
                pump.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await pump
            actor._checkpointer.shutdown()
            return actor

        actor = asyncio.run(_main())

        assert actor._train_steps == 1
        assert trainer.save_calls == []
        assert _step_dir_names(tmp_path / "checkpoints") == set()


# ── ready-batch projection ───────────────────────────────────────────────────

# A first step 8368s long, ending 8368s into a 12600s budget with the next batch
# complete; 3100s of it was spent outside the rollout wait.
_GUARD_BUDGET = "00:03:30:00"  # 12600s
_FIRST_STEP_S = 8368.0
_FIRST_STEP_ROLLOUT_WAIT_S = 5268.0


def _stage_first_step(
    *,
    elapsed_s: float = _FIRST_STEP_S,
    step_s: float = _FIRST_STEP_S,
    rollout_wait_s: float = _FIRST_STEP_ROLLOUT_WAIT_S,
    no_rollout_wait_measurement: bool = False,
) -> Callable[[Any], None]:
    """Make the first step end ``elapsed_s`` into the job, ``step_s`` long.

    ``rollout_wait_s`` of the step is spent in exposed_generation. The guard's clock
    is shifted back instead of patching time.time, so every other clock the pump
    reads stays real; the step's own few real milliseconds land on top.
    """

    def seed(actor: Any) -> None:
        actor._logger = MagicMock()
        now = time.time()
        actor._timeout.start_time = now - elapsed_s
        actor._timeout.previous_iteration_time = now - step_s
        # The step's own selection waits add to this, as a real step's would.
        actor._timer.record("exposed_generation", rollout_wait_s)
        if no_rollout_wait_measurement:
            actor._step_rollout_wait_s = lambda: None

    return seed


def _guard_fields(out: str, step: int) -> dict[str, str]:
    """Return the key=value fields of the time_guard decision line for ``step``."""
    lines = [
        line
        for line in out.splitlines()
        if line.startswith(f"time_guard: step={step} ")
    ]
    assert len(lines) == 1, f"expected one guard line for step {step}: {lines}"
    return dict(re.findall(r"(\w+)=(\S+)", lines[0]))


def _seconds(field: str) -> float:
    """Parse a guard-line duration such as ``3875s``."""
    assert field.endswith("s"), field
    return float(field[:-1])


def _logged_at(actor: Any, prefix: str, step: int) -> dict[str, Any]:
    """Return the metrics the mocked logger received under ``prefix`` for ``step``."""
    logged = [
        call.args[0]
        for call in actor._logger.log_metrics.call_args_list
        if call.kwargs.get("prefix") == prefix and call.kwargs.get("step") == step
    ]
    assert len(logged) == 1, f"expected one {prefix!r} log for step {step}"
    return logged[0]


class TestReadyBatchProjection:
    """checkpointing.ready_batch_projection: project a ready batch without its wait.

    Every case stages the same first step -- 8368s long, 5268s of it waiting for
    rollouts, ending 8368s into a 12600s budget -- so mean_iter projects 16736s
    and fires, while 1.25 x the 3100s outside the wait projects 12243s and does not.
    Whichever projection is used, the save and the loop exit go through the
    pump's ordinary guard path.
    """

    @staticmethod
    def _config(tmp_path: Path, **overrides: Any) -> MasterConfig:
        kwargs: dict[str, Any] = {
            "max_num_steps": 2,
            "save_period": 100,
            "checkpoint_must_save_by": _GUARD_BUDGET,
            "ready_batch_projection": True,
        }
        kwargs.update(overrides)
        return _actor_master_config(tmp_path, **kwargs)

    def test_off_keeps_mean_iter_decision(self, tmp_path, capsys):
        mc = self._config(tmp_path, ready_batch_projection=False)
        buffer = _FakeTQBuffer(ready_counts=[2])

        actor = _run_train_pump(
            mc, _make_actor_args(tq_buffer=buffer), seed=_stage_first_step()
        )

        # mean_iter fires on step 1 although the batch is ready.
        assert actor._train_steps == 1
        assert _step_dir_names(tmp_path / "checkpoints") == {"step_1"}
        assert buffer.ready_count_calls == []
        fields = _guard_fields(capsys.readouterr().out, step=1)
        assert fields["fire"] == "True"
        assert _seconds(fields["projected_end"]) == pytest.approx(
            2 * _FIRST_STEP_S, abs=2
        )
        assert "projection" not in fields
        assert "next_batch_ready" not in fields
        train = _logged_at(actor, "train", step=1)
        assert not any(name.startswith("time_guard_") for name in train)

    @pytest.mark.parametrize(
        ("elapsed_s", "fire", "steps", "checkpoints"),
        [
            # 8368 + 1.25 * 3100 = 12243 < 12600: step 2 runs (and, as the last
            # step, saves).
            pytest.param(_FIRST_STEP_S, "False", 2, {"step_2"}, id="fits"),
            # 9000 + 3875 = 12875 >= 12600: the guard still fires, and saves.
            pytest.param(9000.0, "True", 1, {"step_1"}, id="does_not_fit"),
        ],
    )
    def test_ready_batch_projects_time_without_rollout_wait(
        self,
        tmp_path,
        capsys,
        elapsed_s: float,
        fire: str,
        steps: int,
        checkpoints: set[str],
    ):
        mc = self._config(tmp_path)
        buffer = _FakeTQBuffer(ready_counts=[2])

        actor = _run_train_pump(
            mc,
            _make_actor_args(tq_buffer=buffer),
            seed=_stage_first_step(elapsed_s=elapsed_s),
        )

        assert actor._train_steps == steps
        assert _step_dir_names(tmp_path / "checkpoints") == checkpoints
        # Read once, for the batch the in_order sampler stamps for step 2.
        assert buffer.ready_count_calls == [1]
        fields = _guard_fields(capsys.readouterr().out, step=1)
        assert fields["fire"] == fire
        assert fields["next_batch_ready"] == "2/2"
        assert fields["projection"] == "ready_batch"
        assert _seconds(fields["mean_iter"]) == pytest.approx(_FIRST_STEP_S, abs=2)
        est_s = _seconds(fields["est"])
        assert est_s == pytest.approx(1.25 * 3100.0, abs=2)
        assert _seconds(fields["projected_end"]) == pytest.approx(
            elapsed_s + est_s, abs=2
        )
        train = _logged_at(actor, "train", step=1)
        assert train["time_guard_ready_batch_projection_used"] == 1.0
        assert train["time_guard_ready_batch_estimate_s"] == pytest.approx(
            1.25 * 3100.0, abs=1
        )

    def test_margin_scales_the_projection(self, tmp_path, capsys):
        # 8368 + 2.0 * 3100 = 14568 >= 12600: the same step that fits at 1.25 fires.
        mc = self._config(tmp_path, ready_batch_projection_margin=2.0)
        buffer = _FakeTQBuffer(ready_counts=[2])

        actor = _run_train_pump(
            mc, _make_actor_args(tq_buffer=buffer), seed=_stage_first_step()
        )

        assert actor._train_steps == 1
        assert _step_dir_names(tmp_path / "checkpoints") == {"step_1"}
        fields = _guard_fields(capsys.readouterr().out, step=1)
        assert fields["fire"] == "True"
        assert fields["projection"] == "ready_batch"
        assert _seconds(fields["est"]) == pytest.approx(2.0 * 3100.0, abs=2)

    def test_incomplete_batch_keeps_mean_iter(self, tmp_path, capsys):
        mc = self._config(tmp_path)
        buffer = _FakeTQBuffer(ready_counts=[1])

        actor = _run_train_pump(
            mc, _make_actor_args(tq_buffer=buffer), seed=_stage_first_step()
        )

        # Step 2 would still wait for a rollout, so its time is not known to fit.
        assert actor._train_steps == 1
        assert _step_dir_names(tmp_path / "checkpoints") == {"step_1"}
        fields = _guard_fields(capsys.readouterr().out, step=1)
        assert fields["fire"] == "True"
        assert fields["next_batch_ready"] == "1/2"
        assert fields["projection"] == "mean_iter"
        assert "est" not in fields
        assert _seconds(fields["projected_end"]) == pytest.approx(
            2 * _FIRST_STEP_S, abs=2
        )
        train = _logged_at(actor, "train", step=1)
        assert train["time_guard_ready_batch_projection_used"] == 0.0
        # Still reported, so the margin can be judged on steps that did not use it.
        assert train["time_guard_ready_batch_estimate_s"] == pytest.approx(
            1.25 * 3100.0, abs=1
        )

    def test_unreadable_batch_keeps_mean_iter(self, tmp_path, capsys):
        mc = self._config(tmp_path)
        buffer = _FakeTQBuffer(ready_counts=[2])
        stage = _stage_first_step()

        def seed(actor: Any) -> None:
            stage(actor)
            target_groups_for_step = actor._target_groups_for_step

            def below_floor_for_step_1(step: int) -> int:
                if step == 1:
                    raise RuntimeError("injected: step 1 fell below the batch floor")
                return target_groups_for_step(step)

            actor._target_groups_for_step = below_floor_for_step_1

        actor = _run_train_pump(mc, _make_actor_args(tq_buffer=buffer), seed=seed)

        assert actor._train_steps == 1
        assert _step_dir_names(tmp_path / "checkpoints") == {"step_1"}
        out = capsys.readouterr().out
        assert "next_batch_ready=unavailable (RuntimeError)" in out
        fields = _guard_fields(out, step=1)
        assert fields["fire"] == "True"
        assert fields["projection"] == "mean_iter"

    def test_no_measurement_keeps_mean_iter(self, tmp_path, capsys):
        mc = self._config(tmp_path)
        buffer = _FakeTQBuffer(ready_counts=[2])

        actor = _run_train_pump(
            mc,
            _make_actor_args(tq_buffer=buffer),
            seed=_stage_first_step(no_rollout_wait_measurement=True),
        )

        # The batch is ready, but no step of this job has a time without its wait.
        assert actor._timeout.iteration_times_without_wait == []
        assert actor._train_steps == 1
        assert _step_dir_names(tmp_path / "checkpoints") == {"step_1"}
        fields = _guard_fields(capsys.readouterr().out, step=1)
        assert fields["fire"] == "True"
        assert fields["next_batch_ready"] == "2/2"
        assert fields["projection"] == "mean_iter"
        train = _logged_at(actor, "train", step=1)
        assert train["time_guard_ready_batch_projection_used"] == 0.0
        assert "time_guard_ready_batch_estimate_s" not in train

    def test_mean_over_this_jobs_steps(self, tmp_path, capsys):
        # Step 1 is staged; step 2 takes its real few milliseconds. Step 2's guard
        # therefore projects 1.25 x mean(3100, ~0), and mean_iter half of 8368.
        mc = self._config(tmp_path, max_num_steps=3)
        buffer = _FakeTQBuffer(ready_counts=[2])

        actor = _run_train_pump(
            mc, _make_actor_args(tq_buffer=buffer), seed=_stage_first_step()
        )

        assert actor._train_steps == 3
        fields = _guard_fields(capsys.readouterr().out, step=2)
        assert fields["fire"] == "False"
        assert fields["projection"] == "ready_batch"
        assert _seconds(fields["est"]) == pytest.approx(1.25 * 3100.0 / 2, abs=2)
        assert _seconds(fields["mean_iter"]) == pytest.approx(_FIRST_STEP_S / 2, abs=2)

    def test_fired_guard_still_drains_and_saves(self, tmp_path, capsys):
        # With exit drain also on, the batch is read once for both; a guard that
        # fires on the ready-batch projection goes on to the unchanged drain.
        mc = self._config(tmp_path, exit_drain_max_s=60.0)
        buffer = _FakeTQBuffer(ready_counts=[2])

        actor = _run_train_pump(
            mc,
            _make_actor_args(tq_buffer=buffer),
            seed=_stage_first_step(elapsed_s=9000.0),
        )

        assert actor._train_steps == 1
        assert _step_dir_names(tmp_path / "checkpoints") == {"step_1"}
        # The guard's read, then the drain's single poll.
        assert buffer.ready_count_calls == [1, 1]
        out = capsys.readouterr().out
        fields = _guard_fields(out, step=1)
        assert fields["fire"] == "True"
        assert fields["projection"] == "ready_batch"
        assert "reason=batch_complete" in out
        assert _logged_at(actor, "train", step=1)["exit_drain_complete"] == 1.0


# ── fresh-batch projection ───────────────────────────────────────────────────

# A 12600s guard budget, 8 prompt groups a step. The first step trains on a batch
# the job restored and ends 4643s in; the second ends 8161s in, only 3518s long
# because most of its wave started during the first. At that end none of the next
# batch is ready and mean_iter projects 12241s, so without the projection the
# guard starts a third step that the job's limit can cut short. 1600s of each step
# is outside the rollout wait, so 1.25 x 1600 = 2000s of non-generation time.
# Each step is (seconds into the job at its end, length, rollout wait).
_CARRIED_STEP = (4643.0, 4643.0, 3043.0)
_FRESH_STEP = (8161.0, 3518.0, 1918.0)
_WAVE_S = 6000.0
_NUM_GROUPS = 8
# At step 1's end, step 2's batch is 3/8 ready, the other 5 dispatched 3000s before:
# 3000s of wave left + 2000s = 5000s, so 9643s projected, which continues.
_STEP_1_READY = 3
_STEP_1_AGES_S: list[Optional[float]] = [3000.0] * 5


def _stage_steps(
    *steps: tuple[float, float, Optional[float]],
) -> Callable[[Any], None]:
    """Make the pump's step k end ``steps[k-1][0]`` into the job, ``[1]`` long.

    ``[2]`` of the step is spent in exposed_generation; None makes the step report
    no rollout-wait measurement. Each step is staged as the pump reads its rollout
    wait, right before it marks the iteration, by shifting the guard's clocks back
    rather than patching time.time. Steps past the script take their real few
    milliseconds.
    """

    def seed(actor: Any) -> None:
        actor._logger = MagicMock()
        script = list(steps)
        read_rollout_wait_s = actor._step_rollout_wait_s

        def staged_rollout_wait_s() -> Optional[float]:
            if not script:
                return read_rollout_wait_s()
            elapsed_s, step_s, rollout_wait_s = script.pop(0)
            now = time.time()
            actor._timeout.start_time = now - elapsed_s
            actor._timeout.previous_iteration_time = now - step_s
            if rollout_wait_s is None:
                return None
            # The step's own selection waits add to this, as a real step's would.
            actor._timer.record("exposed_generation", rollout_wait_s)
            return read_rollout_wait_s()

        actor._step_rollout_wait_s = staged_rollout_wait_s

    return seed


def _next_batches(
    step_2_ready: int = 0, step_2_ages_s: Optional[list[Optional[float]]] = None
) -> _FakeTQBuffer:
    """The next batch as step 1's guard and then step 2's read it.

    ``step_2_ages_s`` is how long before step 2's end each of step 3's unready groups
    was dispatched; by default all of them, 1500s before.
    """
    if step_2_ages_s is None:
        step_2_ages_s = [1500.0] * (_NUM_GROUPS - step_2_ready)
    return _FakeTQBuffer(
        ready_counts=[_STEP_1_READY, step_2_ready],
        unready_dispatch_ages_s=[_STEP_1_AGES_S, step_2_ages_s],
    )


class TestFreshBatchProjection:
    """checkpointing.fresh_batch_projection: project the rest of the next wave.

    Most cases stage the two steps above in a three-step run, so step 2's guard
    ends 8161s into a 12600s budget with mean_iter 4080s (12241s, which continues)
    and 2000s of non-generation time; what is left of step 3's wave decides.
    Whichever projection is used, the save and the loop exit go through the pump's
    ordinary guard path.
    """

    @staticmethod
    def _config(tmp_path: Path, **overrides: Any) -> MasterConfig:
        kwargs: dict[str, Any] = {
            "max_num_steps": 3,
            "save_period": 100,
            "num_prompts_per_step": _NUM_GROUPS,
            "checkpoint_must_save_by": _GUARD_BUDGET,
            "fresh_batch_projection": True,
            "fresh_batch_wave_s": _WAVE_S,
        }
        kwargs.update(overrides)
        return _actor_master_config(tmp_path, **kwargs)

    def test_fires_when_the_next_wave_outlasts_the_budget(self, tmp_path, capsys):
        # Step 3's 8 groups were dispatched 1500s before step 2's end, so 4500s of
        # their wave is left: 8161 + 4500 + 2000 = 14661 >= 12600 fires on step 2,
        # where mean_iter (12241) would start a step the job's limit cuts short.
        mc = self._config(tmp_path)
        buffer = _next_batches(step_2_ready=0)

        actor = _run_train_pump(
            mc,
            _make_actor_args(tq_buffer=buffer),
            seed=_stage_steps(_CARRIED_STEP, _FRESH_STEP),
        )

        assert actor._train_steps == 2
        assert _step_dir_names(tmp_path / "checkpoints") == {"step_2"}
        # Read once per guard, for the batch the in_order sampler stamps next.
        assert buffer.ready_count_calls == [1, 2]
        assert buffer.unready_reserved_at_calls == [1, 2]
        out = capsys.readouterr().out
        first = _guard_fields(out, step=1)
        assert first["fire"] == "False"
        assert first["next_batch_ready"] == "3/8"
        assert first["projection"] == "fresh_wave"
        assert _seconds(first["remaining_wave"]) == pytest.approx(3000.0, abs=2)
        assert _seconds(first["est"]) == pytest.approx(5000.0, abs=2)
        fields = _guard_fields(out, step=2)
        assert fields["fire"] == "True"
        assert fields["next_batch_ready"] == "0/8"
        assert fields["projection"] == "fresh_wave"
        elapsed_s = _seconds(fields["elapsed"])
        mean_iter_s = _seconds(fields["mean_iter"])
        assert elapsed_s == pytest.approx(8161.0, abs=2)
        assert mean_iter_s == pytest.approx(4080.0, abs=2)
        assert elapsed_s + mean_iter_s < 12600.0
        assert _seconds(fields["remaining_wave"]) == pytest.approx(4500.0, abs=2)
        est_s = _seconds(fields["est"])
        assert est_s == pytest.approx(4500.0 + 1.25 * 1600.0, abs=2)
        assert _seconds(fields["projected_end"]) == pytest.approx(
            elapsed_s + est_s, abs=2
        )
        train = _logged_at(actor, "train", step=2)
        assert train["time_guard_fresh_projection_used"] == 1.0
        assert train["time_guard_fresh_estimate_s"] == pytest.approx(6500.0, abs=2)
        assert train["time_guard_fresh_remaining_wave_s"] == pytest.approx(
            4500.0, abs=2
        )
        # Only the options that are on report metrics.
        assert not any(name.startswith("time_guard_ready_batch") for name in train)

    def test_wave_almost_done_continues(self, tmp_path, capsys):
        # Dispatched 5900s before, step 3's groups have at most 100s of wave left:
        # 100 + 2000 is below mean_iter, which projects 12241 < 12600 and continues.
        mc = self._config(tmp_path)
        buffer = _next_batches(step_2_ages_s=[5900.0] * _NUM_GROUPS)

        actor = _run_train_pump(
            mc,
            _make_actor_args(tq_buffer=buffer),
            seed=_stage_steps(_CARRIED_STEP, _FRESH_STEP),
        )

        # Step 3 runs and, as the last step, saves.
        assert actor._train_steps == 3
        assert _step_dir_names(tmp_path / "checkpoints") == {"step_3"}
        out = capsys.readouterr().out
        fields = _guard_fields(out, step=2)
        assert fields["fire"] == "False"
        assert fields["projection"] == "fresh_wave"
        assert _seconds(fields["remaining_wave"]) == pytest.approx(100.0, abs=2)
        assert _seconds(fields["est"]) == pytest.approx(
            _seconds(fields["mean_iter"]), abs=1
        )
        assert _seconds(fields["projected_end"]) == pytest.approx(12241.0, abs=2)
        # The last step has no next batch: mean_iter, nothing read.
        last = _guard_fields(out, step=3)
        assert last["projection"] == "mean_iter"
        assert "next_batch_ready" not in last
        assert buffer.unready_reserved_at_calls == [1, 2]
        last_train = _logged_at(actor, "train", step=3)
        assert last_train["time_guard_fresh_projection_used"] == 0.0
        assert "time_guard_fresh_estimate_s" not in last_train
        assert "time_guard_fresh_remaining_wave_s" not in last_train

    def test_newest_dispatch_bounds_the_wave(self, tmp_path, capsys):
        # Seven groups are nearly done, but one (a retry, say) was dispatched 60s
        # before: the batch is complete only once that one is, up to 5940s on.
        mc = self._config(tmp_path)
        buffer = _next_batches(step_2_ages_s=[5900.0] * 7 + [60.0])

        actor = _run_train_pump(
            mc,
            _make_actor_args(tq_buffer=buffer),
            seed=_stage_steps(_CARRIED_STEP, _FRESH_STEP),
        )

        assert actor._train_steps == 2
        fields = _guard_fields(capsys.readouterr().out, step=2)
        assert fields["fire"] == "True"
        assert _seconds(fields["remaining_wave"]) == pytest.approx(5940.0, abs=2)
        assert _seconds(fields["est"]) == pytest.approx(5940.0 + 2000.0, abs=2)

    @pytest.mark.parametrize(
        "step_2_ages_s",
        [
            # Only 6 of the 8 dispatched: the other two have their whole wave ahead.
            pytest.param([5900.0] * 6, id="two_not_dispatched"),
            pytest.param([5900.0] * 7 + [None], id="unknown_dispatch_time"),
        ],
    )
    def test_undispatched_group_projects_a_full_wave(
        self, tmp_path, capsys, step_2_ages_s: list[Optional[float]]
    ):
        # Had every needed group been dispatched 5900s before, this would continue.
        mc = self._config(tmp_path)
        buffer = _next_batches(step_2_ages_s=step_2_ages_s)

        actor = _run_train_pump(
            mc,
            _make_actor_args(tq_buffer=buffer),
            seed=_stage_steps(_CARRIED_STEP, _FRESH_STEP),
        )

        # 8161 + 6000 + 2000 = 16161 >= 12600.
        assert actor._train_steps == 2
        assert _step_dir_names(tmp_path / "checkpoints") == {"step_2"}
        fields = _guard_fields(capsys.readouterr().out, step=2)
        assert fields["fire"] == "True"
        assert fields["next_batch_ready"] == "0/8"
        assert _seconds(fields["remaining_wave"]) == pytest.approx(_WAVE_S, abs=1)
        assert _seconds(fields["est"]) == pytest.approx(_WAVE_S + 2000.0, abs=2)

    def test_colocated_engine_projects_a_full_wave(self, tmp_path, capsys):
        # A colocated engine stands generation down while the trainer trains, so a
        # group's age overstates its progress: step 1's groups, dispatched 3000s
        # before, would otherwise leave 3000s and continue (9643 < 12600).
        mc = self._config(tmp_path)
        events: list[str] = []
        buffer = _next_batches(step_2_ages_s=[5900.0] * _NUM_GROUPS)

        actor = _run_train_pump(
            mc,
            _make_actor_args(
                tq_buffer=buffer,
                trainer=_RefitRecordingTrainer(events),
                gen=_FakeGeneration(events),
                weight_synchronizer=_FakeWeightSynchronizer(events),
                rollout_manager=_FakeRolloutManager(events),
            ),
            seed=_stage_steps(_CARRIED_STEP, _FRESH_STEP),
        )

        # 4643 + 6000 + 2000 = 12643 >= 12600 fires on step 1.
        assert actor._gen.blocks_training()
        assert actor._train_steps == 1
        assert _step_dir_names(tmp_path / "checkpoints") == {"step_1"}
        assert buffer.unready_reserved_at_calls == []
        fields = _guard_fields(capsys.readouterr().out, step=1)
        assert fields["fire"] == "True"
        assert fields["projection"] == "fresh_wave"
        assert _seconds(fields["remaining_wave"]) == pytest.approx(_WAVE_S, abs=1)

    def test_unreadable_dispatch_projects_a_full_wave(self, tmp_path, capsys):
        mc = self._config(tmp_path)
        buffer = _next_batches(step_2_ages_s=[5900.0] * _NUM_GROUPS)

        def unreadable(target_step: int) -> list[Optional[float]]:
            raise RuntimeError(f"injected: step {target_step} unreadable")

        buffer.unready_reserved_at_for_target_step = unreadable

        actor = _run_train_pump(
            mc,
            _make_actor_args(tq_buffer=buffer),
            seed=_stage_steps(_CARRIED_STEP, _FRESH_STEP),
        )

        # Step 1: 4643 + 6000 + 2000 = 12643 >= 12600 already fires.
        assert actor._train_steps == 1
        assert _step_dir_names(tmp_path / "checkpoints") == {"step_1"}
        fields = _guard_fields(capsys.readouterr().out, step=1)
        assert fields["fire"] == "True"
        assert fields["next_batch_ready"] == "3/8"
        assert _seconds(fields["remaining_wave"]) == pytest.approx(_WAVE_S, abs=1)

    def test_unreadable_batch_projects_a_full_wave(self, tmp_path, capsys):
        mc = self._config(tmp_path)
        buffer = _next_batches(step_2_ages_s=[5900.0] * _NUM_GROUPS)

        def unreadable(target_step: int) -> int:
            raise RuntimeError(f"injected: step {target_step} unreadable")

        buffer.ready_count_for_target_step = unreadable

        actor = _run_train_pump(
            mc,
            _make_actor_args(tq_buffer=buffer),
            seed=_stage_steps(_CARRIED_STEP, _FRESH_STEP),
        )

        # With no readiness, nothing says which groups are in flight.
        assert buffer.unready_reserved_at_calls == []
        assert actor._train_steps == 1
        assert _step_dir_names(tmp_path / "checkpoints") == {"step_1"}
        out = capsys.readouterr().out
        assert "next_batch_ready=unavailable (RuntimeError)" in out
        fields = _guard_fields(out, step=1)
        assert fields["fire"] == "True"
        assert fields["projection"] == "fresh_wave"
        assert _seconds(fields["remaining_wave"]) == pytest.approx(_WAVE_S, abs=1)
        assert _seconds(fields["est"]) == pytest.approx(_WAVE_S + 2000.0, abs=2)

    def test_no_non_generation_measurement_uses_mean_iter(self, tmp_path, capsys):
        # Neither step reports its rollout wait, so the wave left is added to
        # mean_iter instead: step 1 projects 4643 + 3000 + 4643 = 12286 and
        # step 2 8161 + 100 + 4080 = 12341, both short of 12600.
        mc = self._config(tmp_path)
        buffer = _next_batches(step_2_ages_s=[5900.0] * _NUM_GROUPS)

        actor = _run_train_pump(
            mc,
            _make_actor_args(tq_buffer=buffer),
            seed=_stage_steps(
                (_CARRIED_STEP[0], _CARRIED_STEP[1], None),
                (_FRESH_STEP[0], _FRESH_STEP[1], None),
            ),
        )

        # Only the unstaged step 3, after both guards that matter here, measured one.
        assert len(actor._timeout.iteration_times_without_wait) == 1
        assert actor._train_steps == 3
        out = capsys.readouterr().out
        first = _guard_fields(out, step=1)
        assert first["fire"] == "False"
        assert _seconds(first["est"]) == pytest.approx(3000.0 + 4643.0, abs=2)
        fields = _guard_fields(out, step=2)
        assert fields["fire"] == "False"
        assert _seconds(fields["est"]) == pytest.approx(
            100.0 + _seconds(fields["mean_iter"]), abs=2
        )

    def test_margin_scales_the_non_generation_part(self, tmp_path, capsys):
        mc = self._config(tmp_path, ready_batch_projection_margin=2.0)

        actor = _run_train_pump(
            mc,
            _make_actor_args(tq_buffer=_next_batches(step_2_ready=0)),
            seed=_stage_steps(_CARRIED_STEP, _FRESH_STEP),
        )

        assert actor._train_steps == 2
        fields = _guard_fields(capsys.readouterr().out, step=2)
        assert _seconds(fields["est"]) == pytest.approx(4500.0 + 2.0 * 1600.0, abs=2)

    def test_off_keeps_mean_iter_decision(self, tmp_path, capsys):
        mc = self._config(
            tmp_path, fresh_batch_projection=False, fresh_batch_wave_s=None
        )
        buffer = _next_batches(step_2_ready=0)

        actor = _run_train_pump(
            mc,
            _make_actor_args(tq_buffer=buffer),
            seed=_stage_steps(_CARRIED_STEP, _FRESH_STEP),
        )

        # mean_iter lets step 3 start (here, as the last step, it saves).
        assert actor._train_steps == 3
        assert _step_dir_names(tmp_path / "checkpoints") == {"step_3"}
        assert buffer.ready_count_calls == []
        assert buffer.unready_reserved_at_calls == []
        fields = _guard_fields(capsys.readouterr().out, step=2)
        assert fields["fire"] == "False"
        assert _seconds(fields["mean_iter"]) == pytest.approx(4080.0, abs=2)
        assert _seconds(fields["projected_end"]) == pytest.approx(12241.0, abs=2)
        assert "projection" not in fields
        assert "next_batch_ready" not in fields
        train = _logged_at(actor, "train", step=2)
        assert not any(name.startswith("time_guard_") for name in train)

    def test_complete_batch_keeps_mean_iter(self, tmp_path, capsys):
        # Step 3's batch is already there, so it waits for no wave; without the
        # ready-batch projection, mean_iter decides.
        mc = self._config(tmp_path)
        buffer = _next_batches(step_2_ready=_NUM_GROUPS)

        actor = _run_train_pump(
            mc,
            _make_actor_args(tq_buffer=buffer),
            seed=_stage_steps(_CARRIED_STEP, _FRESH_STEP),
        )

        assert actor._train_steps == 3
        # Only step 1's batch was incomplete.
        assert buffer.unready_reserved_at_calls == [1]
        fields = _guard_fields(capsys.readouterr().out, step=2)
        assert fields["fire"] == "False"
        assert fields["next_batch_ready"] == "8/8"
        assert fields["projection"] == "mean_iter"
        assert "remaining_wave" not in fields
        train = _logged_at(actor, "train", step=2)
        assert train["time_guard_fresh_projection_used"] == 0.0
        assert "time_guard_fresh_estimate_s" not in train

    def test_ready_batch_decision_unchanged(self, tmp_path, capsys):
        # With step 3's batch complete, turning the fresh-batch projection on next to
        # the ready-batch one changes neither its decision nor its guard line.
        lines: dict[str, dict[str, str]] = {}
        for name, fresh_batch_projection in [("ready_only", False), ("both", True)]:
            (tmp_path / name).mkdir()
            mc = self._config(
                tmp_path / name,
                ready_batch_projection=True,
                fresh_batch_projection=fresh_batch_projection,
            )
            actor = _run_train_pump(
                mc,
                _make_actor_args(tq_buffer=_next_batches(step_2_ready=_NUM_GROUPS)),
                seed=_stage_steps(_CARRIED_STEP, _FRESH_STEP),
            )
            assert actor._train_steps == 3
            lines[name] = _guard_fields(capsys.readouterr().out, step=2)
            train = _logged_at(actor, "train", step=2)
            assert train["time_guard_ready_batch_projection_used"] == 1.0
            if fresh_batch_projection:
                assert train["time_guard_fresh_projection_used"] == 0.0

        both = lines["both"]
        assert both["projection"] == "ready_batch"
        assert _seconds(both["est"]) == pytest.approx(1.25 * 1600.0, abs=2)
        assert both["fire"] == "False"
        for field in ("fire", "projection", "next_batch_ready"):
            assert both[field] == lines["ready_only"][field]
        for field in ("est", "projected_end"):
            assert _seconds(both[field]) == pytest.approx(
                _seconds(lines["ready_only"][field]), abs=2
            )

    @pytest.mark.parametrize(
        ("step_2_ready", "projection", "fire", "steps"),
        [
            # 8161 + 2000 = 10161 < 12600.
            pytest.param(_NUM_GROUPS, "ready_batch", "False", 3, id="batch_complete"),
            # 8161 + 4500 + 2000 = 14661 >= 12600.
            pytest.param(0, "fresh_wave", "True", 2, id="batch_incomplete"),
        ],
    )
    def test_both_options_pick_by_batch_state(
        self,
        tmp_path,
        capsys,
        step_2_ready: int,
        projection: str,
        fire: str,
        steps: int,
    ):
        mc = self._config(tmp_path, ready_batch_projection=True)

        actor = _run_train_pump(
            mc,
            _make_actor_args(tq_buffer=_next_batches(step_2_ready=step_2_ready)),
            seed=_stage_steps(_CARRIED_STEP, _FRESH_STEP),
        )

        assert actor._train_steps == steps
        assert _step_dir_names(tmp_path / "checkpoints") == {f"step_{steps}"}
        fields = _guard_fields(capsys.readouterr().out, step=2)
        assert fields["fire"] == fire
        assert fields["projection"] == projection
        train = _logged_at(actor, "train", step=2)
        assert train["time_guard_ready_batch_projection_used"] == float(
            projection == "ready_batch"
        )
        assert train["time_guard_fresh_projection_used"] == float(
            projection == "fresh_wave"
        )
        # The ready-batch estimate is reported whichever one decided.
        assert train["time_guard_ready_batch_estimate_s"] == pytest.approx(
            1.25 * 1600.0, abs=2
        )
        if projection == "fresh_wave":
            assert train["time_guard_fresh_estimate_s"] == pytest.approx(6500.0, abs=2)
        else:
            assert "time_guard_fresh_estimate_s" not in train


class TestExitDrainWithFreshBatchProjection:
    """The drain skips (or ends) a hold that the next batch's wave would outlast.

    The guard fires on step 2 in every case, via the fresh-batch projection.
    """

    @staticmethod
    def _config(tmp_path: Path, exit_drain_max_s: float) -> MasterConfig:
        return TestFreshBatchProjection._config(
            tmp_path, exit_drain_max_s=exit_drain_max_s
        )

    def test_fired_guard_still_drains_and_saves(self, tmp_path, monkeypatch, capsys):
        # The batch completes on the drain's first poll, before the wave check.
        monkeypatch.setattr(single_controller_module, "_EXIT_DRAIN_POLL_S", 0.001)
        mc = self._config(tmp_path, exit_drain_max_s=60.0)
        buffer = _FakeTQBuffer(
            ready_counts=[_STEP_1_READY, 0, _NUM_GROUPS],
            unready_dispatch_ages_s=[_STEP_1_AGES_S, [1500.0] * _NUM_GROUPS],
        )

        actor = _run_train_pump(
            mc,
            _make_actor_args(tq_buffer=buffer),
            seed=_stage_steps(_CARRIED_STEP, _FRESH_STEP),
        )

        assert actor._train_steps == 2
        assert _step_dir_names(tmp_path / "checkpoints") == {"step_2"}
        # The guard's read on each step, then the drain's single poll.
        assert buffer.ready_count_calls == [1, 2, 2]
        out = capsys.readouterr().out
        fields = _guard_fields(out, step=2)
        assert fields["fire"] == "True"
        assert fields["next_batch_ready"] == "0/8"
        assert fields["projection"] == "fresh_wave"
        assert "reason=batch_complete" in out
        train = _logged_at(actor, "train", step=2)
        assert train["exit_drain_complete"] == 1.0
        assert train["exit_drain_wave_exceeded"] == 0.0

    @pytest.mark.parametrize(
        ("step_2_ages_s", "exit_drain_max_s", "remaining_wave_s"),
        [
            # 1800s of hold for a wave with 4500s left.
            pytest.param([1500.0] * _NUM_GROUPS, 1800.0, 4500.0, id="cap_binds"),
            # The cap would allow it, but checkpoint_must_save_by is ~4439s off.
            pytest.param([1000.0] * _NUM_GROUPS, 60000.0, 5000.0, id="deadline_binds"),
            # Two groups not dispatched yet: a whole wave.
            pytest.param([3000.0] * 6, 3600.0, _WAVE_S, id="undispatched"),
        ],
    )
    def test_wave_past_the_hold_saves_without_holding(
        self,
        tmp_path,
        monkeypatch,
        capsys,
        step_2_ages_s: list[float],
        exit_drain_max_s: float,
        remaining_wave_s: float,
    ):
        monkeypatch.setattr(single_controller_module, "_EXIT_DRAIN_POLL_S", 0.001)
        mc = self._config(tmp_path, exit_drain_max_s=exit_drain_max_s)
        buffer = _next_batches(step_2_ready=0, step_2_ages_s=step_2_ages_s)

        actor = _run_train_pump(
            mc,
            _make_actor_args(tq_buffer=buffer),
            seed=_stage_steps(_CARRIED_STEP, _FRESH_STEP),
        )

        assert actor._train_steps == 2
        assert _step_dir_names(tmp_path / "checkpoints") == {"step_2"}
        # The guard's reads on each step, then the drain's single poll.
        assert buffer.ready_count_calls == [1, 2, 2]
        assert buffer.unready_reserved_at_calls == [1, 2, 2]
        out = capsys.readouterr().out
        assert _guard_fields(out, step=2)["fire"] == "True"
        assert "time_guard: holding" not in out
        assert "reason=wave_exceeds_drain" in out
        skip_line = next(
            line for line in out.splitlines() if "skipping the hold" in line
        )
        assert _seconds(skip_line.split(" may need ")[1].split()[0]) == pytest.approx(
            remaining_wave_s, abs=2
        )
        train = _logged_at(actor, "train", step=2)
        assert train["exit_drain_wave_exceeded"] == 1.0
        assert train["exit_drain_complete"] == 0.0
        assert train["exit_drain_seconds"] < 1.0

    def test_wave_within_the_hold_still_drains(self, tmp_path, monkeypatch, capsys):
        # 3000s of wave left fires the guard (8161 + 3000 + 2000 = 13161) and fits the
        # 3600s hold, so the drain holds until the batch completes.
        monkeypatch.setattr(single_controller_module, "_EXIT_DRAIN_POLL_S", 0.001)
        mc = self._config(tmp_path, exit_drain_max_s=3600.0)
        buffer = _FakeTQBuffer(
            ready_counts=[_STEP_1_READY, 0, 0, _NUM_GROUPS],
            unready_dispatch_ages_s=[_STEP_1_AGES_S, [3000.0] * _NUM_GROUPS],
        )

        actor = _run_train_pump(
            mc,
            _make_actor_args(tq_buffer=buffer),
            seed=_stage_steps(_CARRIED_STEP, _FRESH_STEP),
        )

        assert actor._train_steps == 2
        assert _step_dir_names(tmp_path / "checkpoints") == {"step_2"}
        # The projection is read on the poll that holds, not on the one that ends it.
        assert buffer.ready_count_calls == [1, 2, 2, 2]
        assert buffer.unready_reserved_at_calls == [1, 2, 2]
        out = capsys.readouterr().out
        assert out.count("time_guard: holding step 2") == 1
        assert "reason=batch_complete" in out
        assert "the hold" not in out
        train = _logged_at(actor, "train", step=2)
        assert train["exit_drain_wave_exceeded"] == 0.0
        assert train["exit_drain_complete"] == 1.0

    def test_unreadable_dispatch_keeps_holding(self, tmp_path, monkeypatch, capsys):
        # The guard counts an unread dispatch as a whole wave, but the hold does not
        # end on it: it keeps polling, and here the batch completes on the next poll.
        monkeypatch.setattr(single_controller_module, "_EXIT_DRAIN_POLL_S", 0.001)
        mc = self._config(tmp_path, exit_drain_max_s=3600.0)
        buffer = _FakeTQBuffer(
            ready_counts=[_STEP_1_READY, 0, 0, _NUM_GROUPS],
            unready_dispatch_ages_s=[_STEP_1_AGES_S, [3000.0] * _NUM_GROUPS],
        )
        read_dispatch = buffer.unready_reserved_at_for_target_step

        def unreadable_in_the_hold(target_step: int) -> list[Optional[float]]:
            # The guards' reads (steps 1 and 2) succeed; the hold's first one fails.
            if len(buffer.unready_reserved_at_calls) == 2:
                buffer.unready_reserved_at_calls.append(target_step)
                raise RuntimeError(f"injected: step {target_step} unreadable")
            return read_dispatch(target_step)

        buffer.unready_reserved_at_for_target_step = unreadable_in_the_hold

        actor = _run_train_pump(
            mc,
            _make_actor_args(tq_buffer=buffer),
            seed=_stage_steps(_CARRIED_STEP, _FRESH_STEP),
        )

        assert actor._train_steps == 2
        assert _step_dir_names(tmp_path / "checkpoints") == {"step_2"}
        assert buffer.unready_reserved_at_calls == [1, 2, 2]
        out = capsys.readouterr().out
        assert out.count("time_guard: holding step 2") == 1
        assert "reason=batch_complete" in out
        assert "the hold" not in out
        train = _logged_at(actor, "train", step=2)
        assert train["exit_drain_wave_exceeded"] == 0.0
        assert train["exit_drain_complete"] == 1.0

    def test_redispatch_mid_hold_ends_the_hold(self, tmp_path, monkeypatch, capsys):
        # The hold starts with 3000s of wave left; a group re-dispatched 10s before
        # the next poll moves the batch's end ~5990s out, past the hold.
        monkeypatch.setattr(single_controller_module, "_EXIT_DRAIN_POLL_S", 0.001)
        mc = self._config(tmp_path, exit_drain_max_s=3600.0)
        buffer = _FakeTQBuffer(
            ready_counts=[_STEP_1_READY, 0],
            unready_dispatch_ages_s=[
                _STEP_1_AGES_S,
                [3000.0] * _NUM_GROUPS,
                [3000.0] * _NUM_GROUPS,
                [3000.0] * 7 + [10.0],
            ],
        )

        actor = _run_train_pump(
            mc,
            _make_actor_args(tq_buffer=buffer),
            seed=_stage_steps(_CARRIED_STEP, _FRESH_STEP),
        )

        assert actor._train_steps == 2
        assert _step_dir_names(tmp_path / "checkpoints") == {"step_2"}
        assert buffer.unready_reserved_at_calls == [1, 2, 2, 2]
        out = capsys.readouterr().out
        assert out.count("time_guard: holding step 2") == 1
        assert "reason=wave_exceeds_drain" in out
        assert "ending the hold" in out
        assert _logged_at(actor, "train", step=2)["exit_drain_wave_exceeded"] == 1.0


class TestExitDrainConfig:
    @pytest.mark.parametrize(
        ("overrides", "match"),
        [
            ({"enabled": False}, "requires checkpointing.enabled=true"),
            ({"save_data_plane": False}, "requires checkpointing.save_data_plane"),
            (
                {"checkpoint_must_save_by": None},
                "requires checkpointing.checkpoint_must_save_by",
            ),
        ],
    )
    def test_requires_its_checkpointing_prerequisites(
        self, tmp_path, overrides: dict[str, Any], match: str
    ):
        with pytest.raises(ValidationError, match=match):
            _checkpointing(tmp_path, exit_drain_max_s=1800.0, **overrides)

    def test_requires_in_order_sampler(self, tmp_path):
        # windowed does not stamp the next batch as target_step == trainer_version.
        mc = _make_master_config(
            sampler_cfg=WindowedSamplerConfig(max_staleness_versions=1)
        )
        mc.checkpointing = _checkpointing(tmp_path, exit_drain_max_s=1800.0)

        with pytest.raises(
            ValueError,
            match="exit_drain_max_s requires async_rl.sampler.name='in_order', "
            "got 'windowed'",
        ):
            setup_single_controller(mc, MagicMock(pad_token_id=0))

    def test_rejects_colocated_generation(self, tmp_path):
        # A colocated engine is stood down for the save, so nothing completes in a hold.
        mc = _make_master_config(
            colocated=True, backend="megatron", megatron_enabled=True
        )
        mc.checkpointing = _checkpointing(tmp_path, exit_drain_max_s=1800.0)

        with pytest.raises(
            ValueError,
            match="exit_drain_max_s requires policy.generation.colocated.enabled=false",
        ):
            setup_single_controller(mc, MagicMock(pad_token_id=0))

    @pytest.mark.parametrize(
        ("stall_action", "stall_timeout_s", "rejected"),
        [("abort", 1800.0, True), ("abort", 1801.0, False), ("warn", 600.0, False)],
    )
    def test_cap_must_be_below_an_aborting_stall_timeout(
        self,
        tmp_path,
        patched_factories,  # noqa: F811
        stall_action: str,
        stall_timeout_s: float,
        rejected: bool,
    ):
        # The watchdog keeps running during the hold; an abort there cancels the save.
        mc = _make_master_config()
        mc.checkpointing = _checkpointing(tmp_path, exit_drain_max_s=1800.0)
        mc.async_rl.stall_watchdog.stall_action = stall_action
        mc.async_rl.stall_watchdog.stall_timeout_s = stall_timeout_s

        if rejected:
            with pytest.raises(
                ValueError,
                match=r"exit_drain_max_s \(1800.0\) must be < .*stall_timeout_s",
            ):
                setup_single_controller(mc, MagicMock(pad_token_id=0))
        else:
            setup_single_controller(mc, MagicMock(pad_token_id=0))

    def test_accepted_without_token_capture(self, tmp_path, patched_factories):  # noqa: F811
        # The hold reuses the ordinary trainer save, unlike rollout snapshots, so
        # token capture is not a prerequisite.
        mc = _make_master_config()
        mc.checkpointing = _checkpointing(tmp_path, exit_drain_max_s=1800.0)
        assert not mc.token_capture.enabled

        setup_single_controller(mc, MagicMock(pad_token_id=0))

        patched_factories["_build_trainer"].assert_called_once()


class TestReadyBatchProjectionConfig:
    def test_off_by_default(self, tmp_path):
        config = _checkpointing(tmp_path)
        assert config.ready_batch_projection is False
        assert config.ready_batch_projection_margin == 1.25

    def test_requires_checkpoint_must_save_by(self, tmp_path):
        with pytest.raises(
            ValidationError,
            match="ready_batch_projection requires "
            "checkpointing.checkpoint_must_save_by",
        ):
            _checkpointing(
                tmp_path, ready_batch_projection=True, checkpoint_must_save_by=None
            )

    def test_off_needs_no_time_guard(self, tmp_path):
        # The default needs nothing the option needs.
        _checkpointing(tmp_path, checkpoint_must_save_by=None, save_data_plane=False)

    @pytest.mark.parametrize("margin", [1.0, 0.5, -2, float("inf"), float("nan")])
    def test_rejects_margin_not_above_one(self, tmp_path, margin: float):
        with pytest.raises(ValidationError, match="ready_batch_projection_margin"):
            _checkpointing(
                tmp_path,
                ready_batch_projection=True,
                ready_batch_projection_margin=margin,
            )

    def test_requires_in_order_sampler(self, tmp_path):
        mc = _make_master_config(
            sampler_cfg=WindowedSamplerConfig(max_staleness_versions=1)
        )
        mc.checkpointing = _checkpointing(tmp_path, ready_batch_projection=True)

        with pytest.raises(
            ValueError,
            match="ready_batch_projection requires async_rl.sampler.name="
            "'in_order', got 'windowed'",
        ):
            setup_single_controller(mc, MagicMock(pad_token_id=0))

    def test_accepted_without_exit_drain(self, tmp_path, patched_factories):  # noqa: F811
        # It changes only the guard's projection, not what is saved.
        mc = _make_master_config()
        mc.checkpointing = _checkpointing(
            tmp_path, ready_batch_projection=True, ready_batch_projection_margin=1.5
        )
        assert mc.checkpointing.exit_drain_max_s is None

        setup_single_controller(mc, MagicMock(pad_token_id=0))

        patched_factories["_build_trainer"].assert_called_once()


class TestFreshBatchProjectionConfig:
    def test_off_by_default(self, tmp_path):
        config = _checkpointing(tmp_path)
        assert config.fresh_batch_projection is False
        assert config.fresh_batch_wave_s is None

    @pytest.mark.parametrize(
        ("overrides", "match"),
        [
            (
                {"checkpoint_must_save_by": None},
                "fresh_batch_projection requires checkpointing.checkpoint_must_save_by",
            ),
            (
                {"fresh_batch_wave_s": None},
                "fresh_batch_projection requires checkpointing.fresh_batch_wave_s",
            ),
        ],
    )
    def test_requires_its_prerequisites(
        self, tmp_path, overrides: dict[str, Any], match: str
    ):
        kwargs: dict[str, Any] = {
            "fresh_batch_projection": True,
            "fresh_batch_wave_s": 6000.0,
            **overrides,
        }
        with pytest.raises(ValidationError, match=match):
            _checkpointing(tmp_path, **kwargs)

    @pytest.mark.parametrize("fresh_batch_projection", [True, False])
    @pytest.mark.parametrize("wave_s", [0, -6000.0, float("inf"), float("nan")])
    def test_wave_s_must_be_positive(
        self, tmp_path, fresh_batch_projection: bool, wave_s: float
    ):
        # Checked whenever set, so a typo surfaces before the option is turned on.
        with pytest.raises(ValidationError, match="fresh_batch_wave_s"):
            _checkpointing(
                tmp_path,
                fresh_batch_projection=fresh_batch_projection,
                fresh_batch_wave_s=wave_s,
            )

    def test_requires_in_order_sampler(self, tmp_path):
        mc = _make_master_config(
            sampler_cfg=WindowedSamplerConfig(max_staleness_versions=1)
        )
        mc.checkpointing = _checkpointing(
            tmp_path, fresh_batch_projection=True, fresh_batch_wave_s=6000.0
        )

        with pytest.raises(
            ValueError,
            match="fresh_batch_projection requires async_rl.sampler.name="
            "'in_order', got 'windowed'",
        ):
            setup_single_controller(mc, MagicMock(pad_token_id=0))

    @pytest.mark.parametrize("ready_batch_projection", [False, True])
    def test_accepted(self, tmp_path, patched_factories, ready_batch_projection: bool):  # noqa: F811
        # Alone or next to the ready-batch projection, and without exit drain.
        mc = _make_master_config()
        mc.checkpointing = _checkpointing(
            tmp_path,
            fresh_batch_projection=True,
            fresh_batch_wave_s=6000,
            ready_batch_projection=ready_batch_projection,
        )

        setup_single_controller(mc, MagicMock(pad_token_id=0))

        patched_factories["_build_trainer"].assert_called_once()
