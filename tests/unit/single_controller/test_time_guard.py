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
    _FakeSampler,
    _FakeTQBuffer,
    _FakeTrainer,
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
