# Copyright (c) 2025, NVIDIA CORPORATION.  All rights reserved.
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

import json
import logging
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from unittest.mock import MagicMock, call, patch

import numpy as np
import pytest
import torch
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
from tensorboard.backend.event_processing.event_file_loader import LegacyEventFileLoader
from torch.utils.tensorboard import SummaryWriter

from nemo_rl.telemetry.vocabulary import TELEMETRY_WALL_TIME_METRIC
from nemo_rl.utils.logger import (
    WANDB_CALLER_STEP_METRIC,
    GPUMonitoringConfig,
    Logger,
    LoggerConfig,
    MLflowConfig,
    MLflowLogger,
    RayGpuMonitorLogger,
    SwanlabConfig,
    SwanlabLogger,
    TensorboardConfig,
    TensorboardLogger,
    WandbConfig,
    WandbLogger,
    flatten_dict,
    log_container_init_timing,
    print_message_log_samples,
    should_log_nemo_gym_full_result_tables,
)


class TestFlattenDict:
    """Test the flatten_dict utility function."""

    def test_empty_dict(self):
        """Test flattening an empty dictionary."""
        assert flatten_dict({}) == {}

    def test_flat_dict(self):
        """Test flattening a dictionary that is already flat."""
        d = {"a": 1, "b": 2, "c": 3}
        assert flatten_dict(d) == d

    def test_nested_dict(self):
        """Test flattening a nested dictionary."""
        d = {"a": 1, "b": {"c": 2, "d": 3}, "e": {"f": {"g": 4}}}
        expected = {"a": 1, "b.c": 2, "b.d": 3, "e.f.g": 4}
        assert flatten_dict(d) == expected

    def test_custom_separator(self):
        """Test flattening with a custom separator."""
        d = {"a": 1, "b": {"c": 2, "d": 3}}
        expected = {"a": 1, "b_c": 2, "b_d": 3}
        assert flatten_dict(d, sep="_") == expected

    def test_expand_lists_false_keeps_lists_intact(self):
        """expand_lists=False keeps each list under a single stable key.

        Regression guard for metric-key cardinality explosion: variable-length
        per-event lists must not be expanded into one key per index.
        """
        d = {"m": {0: [1, 2, 3], 1: [4, 6]}, "scalar": 1}
        # Default behavior is unchanged: lists are expanded by index.
        assert flatten_dict(d) == {
            "m.0.0": 1,
            "m.0.1": 2,
            "m.0.2": 3,
            "m.1.0": 4,
            "m.1.1": 6,
            "scalar": 1,
        }
        # expand_lists=False keeps each list intact under one stable key.
        assert flatten_dict(d, expand_lists=False) == {
            "m.0": [1, 2, 3],
            "m.1": [4, 6],
            "scalar": 1,
        }

    def test_summarize_list(self):
        """_summarize_list reduces a numeric list to a bounded stat set."""
        from nemo_rl.utils.logger import _summarize_list

        stats = _summarize_list([1.0, 2.0, 3.0, 4.0])
        assert stats == {
            "mean": 2.5,
            "p50": 2.5,
            "p90": pytest.approx(3.7),
            "max": 4.0,
        }
        # The key set is fixed and bounded regardless of input length.
        assert set(_summarize_list([5.0])) == {"mean", "p50", "p90", "max"}
        # Empty / non-numeric inputs yield no metrics.
        assert _summarize_list([]) == {}
        assert _summarize_list(["x", True]) == {}
        # numpy scalars are accepted (parity with stock MLflow float coercion).
        import numpy as np

        assert _summarize_list([np.int64(2), np.float64(4)])["mean"] == 3.0

    def test_merge_generation_logger_workers(self):
        """Per-worker generation-logger lists merge into one list per metric."""
        from nemo_rl.utils.logger import _merge_generation_logger_workers

        metrics = {
            "generation_logger_metrics": {"kv": {0: [1, 2], 1: [3]}},
            "loss": 0.5,
        }
        merged = _merge_generation_logger_workers(metrics)
        assert merged["generation_logger_metrics"] == {"kv": [1, 2, 3]}
        assert merged["loss"] == 0.5
        # Input is not mutated (other backends still see per-worker data).
        assert metrics["generation_logger_metrics"]["kv"] == {0: [1, 2], 1: [3]}


@pytest.mark.parametrize(
    ("wandb_enabled", "table_flag", "expected"),
    [
        (False, None, False),
        (True, None, False),
        (False, True, False),
        (True, False, False),
        (True, True, True),
    ],
)
def test_should_log_nemo_gym_full_result_tables(wandb_enabled, table_flag, expected):
    """Full-result Tables require both an active W&B logger and explicit opt-in."""
    wandb_config = (
        WandbConfig.model_construct()
        if table_flag is None
        else WandbConfig.model_construct(log_nemo_gym_full_result_tables=table_flag)
    )

    assert (
        should_log_nemo_gym_full_result_tables(
            wandb_enabled=wandb_enabled, wandb_config=wandb_config
        )
        is expected
    )


class TestTensorboardLogger:
    """Test the TensorboardLogger class."""

    @pytest.fixture
    def temp_dir(self):
        """Create a temporary directory for logs."""
        temp_dir = tempfile.mkdtemp()
        yield temp_dir
        shutil.rmtree(temp_dir)

    def test_finish_flushes_final_scalars(self, tmp_path: Path) -> None:
        """Final-step metrics must survive logger teardown in a Ray actor."""
        logger = TensorboardLogger(TensorboardConfig(), log_dir=str(tmp_path))
        for step in (1, 2):
            logger.log_metrics({"loss": 8.0 - step, "global_valid_toks": 48}, step)

        logger.finish()
        # Repeated teardown must remain safe.
        logger.finish()

        events = EventAccumulator(str(tmp_path)).Reload()
        assert [(e.step, e.value) for e in events.Scalars("loss")] == [
            (1, 7.0),
            (2, 6.0),
        ]
        assert [(e.step, e.value) for e in events.Scalars("global_valid_toks")] == [
            (1, 48.0),
            (2, 48.0),
        ]

    @patch("nemo_rl.utils.logger.SummaryWriter")
    def test_init(self, mock_summary_writer, temp_dir):
        """Test initialization of TensorboardLogger."""
        cfg = {"log_dir": temp_dir}
        logger = TensorboardLogger(cfg, log_dir=temp_dir)

        # The log_dir is passed to SummaryWriter but not stored as an attribute
        mock_summary_writer.assert_called_once_with(log_dir=temp_dir)

    @patch("nemo_rl.utils.logger.SummaryWriter")
    def test_log_metrics(self, mock_summary_writer, temp_dir):
        """Test logging metrics to TensorboardLogger."""
        cfg = {"log_dir": temp_dir}
        logger = TensorboardLogger(cfg, log_dir=temp_dir)

        metrics = {"loss": 0.5, "accuracy": 0.8}
        step = 10
        logger.log_metrics(metrics, step)

        mock_writer = mock_summary_writer.return_value._get_file_writer.return_value
        mock_writer.add_summary.assert_called_once()
        summary, logged_step = mock_writer.add_summary.call_args.args
        assert logged_step == step
        assert {v.tag: v.simple_value for v in summary.value} == pytest.approx(metrics)

    def test_log_metrics_writes_one_record_per_call(self, tmp_path: Path) -> None:
        """Compare tags, steps and values with separate add_scalar calls."""
        metrics = {
            "loss": 0.5,
            "grad_norm": np.float32(1.25),
            "count": 7,
            "lr": torch.tensor(2.5e-4),
            "skipped": [1, 2],
        }
        logger = TensorboardLogger(
            TensorboardConfig(), log_dir=str(tmp_path / "batched")
        )
        with SummaryWriter(log_dir=str(tmp_path / "single")) as reference_writer:
            for step in (1, 2):
                logger.log_metrics(metrics, step, prefix="train")
                for name, value in metrics.items():
                    if name != "skipped":
                        reference_writer.add_scalar(f"train/{name}", value, step)
        logger.finish()

        scalars, records = {}, {}
        for mode in ("single", "batched"):
            log_dir = tmp_path / mode
            accumulator = EventAccumulator(str(log_dir), size_guidance={"scalars": 0})
            accumulator.Reload()
            scalars[mode] = {
                (tag, event.step): event.value
                for tag in accumulator.Tags()["scalars"]
                for event in accumulator.Scalars(tag)
            }
            (event_file,) = log_dir.glob("events.out.tfevents.*")
            records[mode] = sum(
                1 for _ in LegacyEventFileLoader(str(event_file)).Load()
            )

        assert len(scalars["single"]) == 8
        assert scalars["batched"] == scalars["single"]
        # One file_version record, then one record per scalar or per call.
        assert records["single"] == 1 + 8
        assert records["batched"] == 1 + 2

    def test_log_metrics_write_error_prints_a_warning(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        """An error from the event writer should warn once for the whole batch."""
        logger = TensorboardLogger(TensorboardConfig(), log_dir=str(tmp_path))
        writer = logger.writer._get_file_writer().event_writer
        with patch.object(
            writer, "add_event", side_effect=OSError(28, "No space left on device")
        ):
            logger.log_metrics({"loss": 0.5, "lr": 1e-4}, 2)
        logger.finish()

        assert capsys.readouterr().out.splitlines()[-1] == (
            "Warning: Failed to log 2 metrics to TensorBoard: [Errno 28] No space left on device"
        )

    @patch("nemo_rl.utils.logger.SummaryWriter")
    def test_log_metrics_skips_invalid_values(self, mock_writer: MagicMock) -> None:
        """A bad scalar must not drop its neighbors or produce an empty event."""
        logger = TensorboardLogger(TensorboardConfig())
        writer = mock_writer.return_value._get_file_writer.return_value
        logger.log_metrics({"skipped": [], "invalid": "oops"}, step=1)
        writer.add_summary.assert_not_called()
        logger.log_metrics({"loss": 0.5, "invalid": "oops", "count": 2}, step=2)
        writer.add_summary.assert_called_once()
        summary, step = writer.add_summary.call_args.args
        assert step == 2
        assert [(v.tag, v.simple_value) for v in summary.value] == [
            ("loss", 0.5),
            ("count", 2),
        ]

    @patch("nemo_rl.utils.logger.SummaryWriter")
    def test_log_histogram(self, mock_summary_writer, temp_dir):
        """TensorBoard receives numeric histogram observations."""
        logger = TensorboardLogger({"log_dir": temp_dir}, log_dir=temp_dir)

        logger.log_histogram([1.0, 2.0, 3.0], step=10, name="train/reward")

        name, values, step = (
            mock_summary_writer.return_value.add_histogram.call_args.args
        )
        assert name == "train/reward"
        np.testing.assert_array_equal(values, np.asarray([1.0, 2.0, 3.0]))
        assert step == 10

    @patch("nemo_rl.utils.logger.SummaryWriter")
    def test_log_histogram_skips_empty_observations(
        self, mock_summary_writer, temp_dir
    ):
        """An empty distribution does not fail TensorBoard logging."""
        logger = TensorboardLogger({"log_dir": temp_dir}, log_dir=temp_dir)

        logger.log_histogram([], step=10, name="train/reward")

        mock_summary_writer.return_value.add_histogram.assert_not_called()

    def test_json_dump_requires_tag_prefix_across_plugin_categories(self, tmp_path):
        """The functional gate accepts image tags and rejects missing prefixes."""
        log_dir = tmp_path / "tensorboard"
        writer = SummaryWriter(log_dir=str(log_dir))
        writer.add_image(
            "generation_metrics/per_worker_requests",
            torch.zeros((3, 1, 1)),
            global_step=1,
        )
        writer.add_scalar("train/loss", 1.0, global_step=1)
        writer.close()

        script = Path(__file__).parents[2] / "json_dump_tb_logs.py"
        metrics_path = tmp_path / "metrics.json"
        command = [
            sys.executable,
            str(script),
            str(log_dir),
            "--output_path",
            str(metrics_path),
            "--require-tag-prefix",
        ]

        found = subprocess.run(
            [*command, "generation_metrics/"],
            capture_output=True,
            text=True,
            check=False,
        )
        assert found.returncode == 0, found.stderr
        assert json.loads(metrics_path.read_text()) == {"train/loss": {"1": 1.0}}

        missing = subprocess.run(
            [*command, "missing/"],
            capture_output=True,
            text=True,
            check=False,
        )
        assert missing.returncode == 1
        assert "No TensorBoard tag starts with 'missing/'" in missing.stderr

    def test_json_dump_allow_conflicts_prefix(self, tmp_path):
        """A timer-logged prefix may conflict; every other tag still errors."""
        log_dir = tmp_path / "tensorboard"
        writer = SummaryWriter(log_dir=str(log_dir))
        writer.add_scalar("rollout/committed_total", 2.0, global_step=2)
        writer.add_scalar("rollout/committed_total", 4.0, global_step=2)
        writer.add_scalar("train/loss", 1.0, global_step=2)
        writer.close()

        script = Path(__file__).parents[2] / "json_dump_tb_logs.py"
        metrics_path = tmp_path / "metrics.json"
        command = [
            sys.executable,
            str(script),
            str(log_dir),
            "--output_path",
            str(metrics_path),
            "--error-on-conflicts",
        ]

        strict = subprocess.run(command, capture_output=True, text=True, check=False)
        assert strict.returncode == 1
        assert "rollout/committed_total" in strict.stderr

        tolerated = subprocess.run(
            [*command, "--allow-conflicts-prefix", "rollout/"],
            capture_output=True,
            text=True,
            check=False,
        )
        assert tolerated.returncode == 0, tolerated.stderr
        assert json.loads(metrics_path.read_text()) == {
            "rollout/committed_total": {"2": 4.0},
            "train/loss": {"2": 1.0},
        }

        writer = SummaryWriter(log_dir=str(log_dir))
        writer.add_scalar("train/loss", 3.0, global_step=2)
        writer.close()
        still_strict = subprocess.run(
            [*command, "--allow-conflicts-prefix", "rollout/"],
            capture_output=True,
            text=True,
            check=False,
        )
        assert still_strict.returncode == 1
        assert "train/loss" in still_strict.stderr

    @patch("nemo_rl.utils.logger.SummaryWriter")
    def test_log_metrics_with_prefix(self, mock_summary_writer, temp_dir):
        """Test logging metrics with a prefix to TensorboardLogger."""
        cfg = {"log_dir": temp_dir}
        logger = TensorboardLogger(cfg, log_dir=temp_dir)

        metrics = {"loss": 0.5, "accuracy": 0.8}
        step = 10
        prefix = "train"
        logger.log_metrics(metrics, step, prefix)

        mock_writer = mock_summary_writer.return_value._get_file_writer.return_value
        mock_writer.add_summary.assert_called_once()
        summary, logged_step = mock_writer.add_summary.call_args.args
        assert logged_step == step
        assert {v.tag: v.simple_value for v in summary.value} == pytest.approx(
            {f"train/{name}": value for name, value in metrics.items()}
        )

    @patch("nemo_rl.utils.logger.SummaryWriter")
    def test_log_hyperparams(self, mock_summary_writer, temp_dir):
        """Test logging hyperparameters to TensorboardLogger."""
        cfg = {"log_dir": temp_dir}
        logger = TensorboardLogger(cfg, log_dir=temp_dir)

        params = {"lr": 0.001, "batch_size": 32, "model": {"hidden_size": 128}}
        logger.log_hyperparams(params)

        # Check that add_hparams was called with flattened params
        mock_writer = mock_summary_writer.return_value
        mock_writer.add_hparams.assert_called_once()
        # First argument should be flattened dict
        called_params = mock_writer.add_hparams.call_args[0][0]
        assert called_params == {
            "lr": 0.001,
            "batch_size": 32,
            "model.hidden_size": 128,
        }

    @patch("nemo_rl.utils.logger.SummaryWriter")
    def test_coerce_to_scalar_python_primitives(self, mock_summary_writer, temp_dir):
        """Test that Python primitives pass through unchanged."""
        cfg = {"log_dir": temp_dir}
        logger = TensorboardLogger(cfg, log_dir=temp_dir)

        assert logger._coerce_to_scalar(42) == 42
        assert logger._coerce_to_scalar(3.14) == 3.14
        assert logger._coerce_to_scalar(True) is True
        assert logger._coerce_to_scalar("hello") == "hello"

    @patch("nemo_rl.utils.logger.SummaryWriter")
    def test_coerce_to_scalar_numpy_types(self, mock_summary_writer, temp_dir):
        """Test that numpy scalar types are coerced to Python primitives."""
        import numpy as np

        cfg = {"log_dir": temp_dir}
        logger = TensorboardLogger(cfg, log_dir=temp_dir)

        # numpy scalar types
        assert logger._coerce_to_scalar(np.float32(1.5)) == 1.5
        assert logger._coerce_to_scalar(np.float64(2.5)) == 2.5
        assert logger._coerce_to_scalar(np.int32(10)) == 10
        assert logger._coerce_to_scalar(np.int64(20)) == 20
        assert logger._coerce_to_scalar(np.bool_(True)) is True

        # 0-d numpy arrays
        assert logger._coerce_to_scalar(np.array(3.14)) == 3.14
        # 1-element numpy arrays
        assert logger._coerce_to_scalar(np.array([42])) == 42

        # Multi-element arrays should return None
        assert logger._coerce_to_scalar(np.array([1, 2, 3])) is None

    @patch("nemo_rl.utils.logger.SummaryWriter")
    def test_coerce_to_scalar_torch_tensors(self, mock_summary_writer, temp_dir):
        """Test that torch scalar tensors are coerced to Python primitives."""
        cfg = {"log_dir": temp_dir}
        logger = TensorboardLogger(cfg, log_dir=temp_dir)

        # 0-d tensors
        assert logger._coerce_to_scalar(torch.tensor(3.14)) == pytest.approx(3.14)
        assert logger._coerce_to_scalar(torch.tensor(42)) == 42

        # 1-element tensors
        assert logger._coerce_to_scalar(torch.tensor([99])) == 99

        # Multi-element tensors should return None
        assert logger._coerce_to_scalar(torch.tensor([1, 2, 3])) is None

    @patch("nemo_rl.utils.logger.SummaryWriter")
    def test_coerce_to_scalar_incompatible_types(self, mock_summary_writer, temp_dir):
        """Test that incompatible types return None."""
        cfg = {"log_dir": temp_dir}
        logger = TensorboardLogger(cfg, log_dir=temp_dir)

        assert logger._coerce_to_scalar({"key": "value"}) is None
        assert logger._coerce_to_scalar([1, 2, 3]) is None
        assert logger._coerce_to_scalar(None) is None
        assert logger._coerce_to_scalar(object()) is None

    @patch("nemo_rl.utils.logger.SummaryWriter")
    def test_log_metrics_coerces_numpy_and_torch(self, mock_summary_writer, temp_dir):
        """Test that log_metrics correctly logs numpy/torch scalars."""
        import numpy as np

        cfg = {"log_dir": temp_dir}
        logger = TensorboardLogger(cfg, log_dir=temp_dir)

        metrics = {
            "python_float": 1.0,
            "numpy_float32": np.float32(2.0),
            "numpy_float64": np.float64(3.0),
            "torch_scalar": torch.tensor(4.0),
            "numpy_0d": np.array(5.0),
            "torch_1elem": torch.tensor([6.0]),
            "skip_list": [1, 2, 3],
            "skip_dict": {"a": 1},
            "skip_multi_tensor": torch.tensor([1.0, 2.0]),
        }
        logger.log_metrics(metrics, step=1)

        mock_writer = mock_summary_writer.return_value._get_file_writer.return_value
        # Should log 6 scalars, skip 3 incompatible
        mock_writer.add_summary.assert_called_once()
        summary, logged_step = mock_writer.add_summary.call_args.args
        assert logged_step == 1
        assert len(summary.value) == 6

        # Verify each scalar was logged with correct value
        calls = {v.tag: v.simple_value for v in summary.value}
        assert calls["python_float"] == 1.0
        assert calls["numpy_float32"] == pytest.approx(2.0)
        assert calls["numpy_float64"] == pytest.approx(3.0)
        assert calls["torch_scalar"] == pytest.approx(4.0)
        assert calls["numpy_0d"] == pytest.approx(5.0)
        assert calls["torch_1elem"] == pytest.approx(6.0)


class TestWandbLogger:
    """Test the WandbLogger class."""

    @pytest.fixture
    def temp_dir(self):
        """Create a temporary directory for logs."""
        temp_dir = tempfile.mkdtemp()
        yield temp_dir
        shutil.rmtree(temp_dir)

    @patch("nemo_rl.utils.logger.wandb")
    def test_init_custom_config(self, mock_wandb, temp_dir):
        """Test initialization of WandbLogger with custom config."""
        cfg = WandbConfig(
            project="custom-project",
            name="custom-run",
            entity="custom-entity",
            group="custom-group",
            tags=["tag1", "tag2"],
            log_nemo_gym_full_result_tables=True,
        )
        WandbLogger(cfg, log_dir=temp_dir)

        mock_wandb.init.assert_called_once_with(
            project="custom-project",
            name="custom-run",
            entity="custom-entity",
            group="custom-group",
            tags=["tag1", "tag2"],
            dir=temp_dir,
        )

    @patch("nemo_rl.utils.logger.wandb")
    def test_log_table_logs_each_step_with_a_step_column(self, mock_wandb):
        """Each step logs its own table, its rows tagged with their step."""
        logger = WandbLogger(WandbConfig(project="test-project", name="test-run"))

        logger.log_table(["op", "ms"], [["put", 1.0], ["get", 2.0]], 1, "t")
        logger.log_table(["op", "ms"], [["put", 3.0]], 2, "t")

        assert mock_wandb.Table.call_args_list == [
            call(
                columns=["step", "op", "ms"],
                data=[[1, "put", 1.0], [1, "get", 2.0]],
            ),
            call(columns=["step", "op", "ms"], data=[[2, "put", 3.0]]),
        ]

    @patch("nemo_rl.utils.logger.wandb")
    def test_init_outside_a_git_work_tree_skips_the_git_artifacts(
        self, mock_wandb, capsys
    ):
        """The code tree a job runs from is uploaded without .git, so the
        source-code and git-diff artifacts are skipped with one line instead
        of running `git ls-files` and `git diff` into errors."""
        calls = []

        def fake_run(cmd, **kwargs):
            calls.append(cmd)
            return subprocess.CompletedProcess(
                cmd, returncode=128, stdout="", stderr="fatal: not a git repository"
            )

        with patch("nemo_rl.utils.logger.subprocess.run", side_effect=fake_run):
            WandbLogger(WandbConfig(project="p", name="n"))
        assert calls == [["git", "rev-parse", "--is-inside-work-tree"]]
        out = capsys.readouterr().out
        # git's own reason is printed, not a guess.
        assert (
            "fatal: not a git repository; skipping the wandb source-code and "
            "git-diff artifacts" in out
        )
        mock_wandb.Artifact.assert_not_called()

    @patch("nemo_rl.utils.logger.wandb")
    def test_init_inside_a_git_work_tree_logs_the_git_artifacts(self, mock_wandb):
        """Inside a work tree the gate lets both artifacts through: a gate that
        reported False everywhere would pass every other test in this module."""
        answers = {
            ("git", "rev-parse", "--is-inside-work-tree"): "true\n",
            ("git", "ls-files"): "pyproject.toml\n",
            ("git", "rev-parse", "--abbrev-ref", "HEAD"): "main\n",
            ("git", "diff", "HEAD"): "",
        }

        def fake_run(cmd, **kwargs):
            return subprocess.CompletedProcess(
                cmd, returncode=0, stdout=answers[tuple(cmd)], stderr=""
            )

        with patch("nemo_rl.utils.logger.subprocess.run", side_effect=fake_run):
            WandbLogger(WandbConfig(project="p", name="n"))
        assert [c.kwargs["type"] for c in mock_wandb.Artifact.call_args_list] == [
            "code",
            "git-diffs",
        ]

    @patch("nemo_rl.utils.logger.wandb")
    def test_init_without_a_git_binary_skips_the_git_artifacts(
        self, mock_wandb, capsys
    ):
        with patch(
            "nemo_rl.utils.logger.subprocess.run",
            side_effect=FileNotFoundError("No such file or directory: 'git'"),
        ):
            WandbLogger(WandbConfig(project="p", name="n"))
        out = capsys.readouterr().out
        assert "git is not available" in out
        assert "skipping the wandb source-code and git-diff artifacts" in out
        mock_wandb.Artifact.assert_not_called()

    @patch("nemo_rl.utils.logger.wandb")
    def test_log_metrics(self, mock_wandb):
        """Test logging metrics to WandbLogger."""
        cfg = WandbConfig(project="test-project", name="test-run")
        logger = WandbLogger(cfg)

        metrics = {"loss": 0.5, "accuracy": 0.8}
        step = 10
        logger.log_metrics(metrics, step, step_finished=True)

        # W&B's internal row step is implicit; the caller step is a custom axis.
        mock_run = mock_wandb.init.return_value
        mock_run.log.assert_called_once_with(
            {**metrics, WANDB_CALLER_STEP_METRIC: step}
        )

    @patch("nemo_rl.utils.logger.wandb")
    def test_log_metrics_with_prefix(self, mock_wandb):
        """Test logging metrics with a prefix to WandbLogger."""
        cfg = WandbConfig(project="test-project", name="test-run")
        logger = WandbLogger(cfg)

        metrics = {"loss": 0.5, "accuracy": 0.8}
        step = 10
        prefix = "train"
        logger.log_metrics(metrics, step, prefix, step_finished=True)

        # Check that prefixed metrics retain the caller step as a custom axis.
        mock_run = mock_wandb.init.return_value
        expected_metrics = {
            "train/loss": 0.5,
            "train/accuracy": 0.8,
            WANDB_CALLER_STEP_METRIC: step,
        }
        mock_run.log.assert_called_once_with(expected_metrics)

    @patch("nemo_rl.utils.logger.wandb")
    def test_log_metrics_with_step_metric(self, mock_wandb):
        """Test logging metrics with a step metric to WandbLogger."""
        cfg = WandbConfig(project="test-project", name="test-run")
        logger = WandbLogger(cfg)

        # Define step metric
        step_metric = "iteration"

        # Include the step metric in the metrics
        metrics = {"loss": 0.5, "accuracy": 0.8, "iteration": 15}
        step = 10  # This should be ignored when step_metric is provided

        logger.log_metrics(metrics, step, step_metric=step_metric)

        # The requested custom metric supplies the series x-axis. Independent
        # event streams must not also carry the trainer-step axis.
        mock_run = mock_wandb.init.return_value
        mock_run.log.assert_called_once_with(metrics)
        mock_run.define_metric.assert_any_call("loss", step_metric="iteration")
        mock_run.define_metric.assert_any_call("accuracy", step_metric="iteration")

    @patch("nemo_rl.utils.logger.wandb")
    def test_log_metrics_with_prefix_and_step_metric(self, mock_wandb):
        """Test logging metrics with both prefix and step metric."""
        cfg = WandbConfig(project="test-project", name="test-run")
        logger = WandbLogger(cfg)

        # Define prefix and step metric
        prefix = "train"
        step_metric = "train/iteration"

        # Include the step metric in the metrics
        metrics = {"loss": 0.5, "accuracy": 0.8, "iteration": 15}
        step = 10  # This should be ignored when step_metric is provided

        logger.log_metrics(metrics, step, prefix=prefix, step_metric=step_metric)

        # The step_metric key gets prefixed based on the current implementation.
        mock_run = mock_wandb.init.return_value
        expected_metrics = {
            "train/loss": 0.5,
            "train/accuracy": 0.8,
            "train/iteration": 15,
        }
        mock_run.log.assert_called_once_with(expected_metrics)
        mock_run.define_metric.assert_any_call(
            "train/loss", step_metric="train/iteration"
        )

    @patch("nemo_rl.utils.logger.wandb")
    def test_independent_events_do_not_reuse_wandb_internal_step(self, mock_wandb):
        """Telemetry commits must not make a later trainer step stale."""
        logger = WandbLogger(WandbConfig(project="test-project", name="test-run"))

        logger.log_metrics({"loss": 1.0}, step=1, prefix="train")
        logger.log_metrics({"seconds": 5.0}, step=1, prefix="timing/train")
        logger.log_metrics(
            {TELEMETRY_WALL_TIME_METRIC: 30.0, "tokens_per_second": 10.0},
            step=1,
            prefix="rollout/throughput",
            step_metric=TELEMETRY_WALL_TIME_METRIC,
        )
        logger.log_metrics(
            {"tokens_per_second": 20.0},
            step=1,
            prefix="performance",
            step_finished=True,
        )
        logger.log_metrics({"loss": 0.5}, step=2, prefix="train", step_finished=True)

        mock_run = mock_wandb.init.return_value
        assert mock_run.log.call_args_list == [
            call(
                {
                    TELEMETRY_WALL_TIME_METRIC: 30.0,
                    "rollout/throughput/tokens_per_second": 10.0,
                }
            ),
            call(
                {
                    "train/loss": 1.0,
                    "timing/train/seconds": 5.0,
                    "performance/tokens_per_second": 20.0,
                    WANDB_CALLER_STEP_METRIC: 1,
                }
            ),
            call({"train/loss": 0.5, WANDB_CALLER_STEP_METRIC: 2}),
        ]
        assert all("step" not in kwargs for _, kwargs in mock_run.log.call_args_list)

    @patch("nemo_rl.utils.logger.wandb")
    def test_define_metric(self, mock_wandb):
        """Test defining a metric with a custom step metric."""
        cfg = WandbConfig(project="test-project", name="test-run")
        logger = WandbLogger(cfg)

        # Define metric pattern and step metric
        logger.define_metric("ray/*", step_metric="ray/ray_step")

        logger.log_metrics(
            {"ray/ray_step": 15.0, "gpu_utilization": 80.0},
            step=10,
            prefix="ray",
            step_metric="ray/ray_step",
        )
        logger.log_metrics(
            {"ray/ray_step": 16.0, "gpu_utilization": 81.0},
            step=11,
            prefix="ray",
            step_metric="ray/ray_step",
        )

        # Patterns stay local; W&B receives deterministic exact-name rules.
        mock_run = mock_wandb.init.return_value
        assert call("ray/*", step_metric="ray/ray_step") not in (
            mock_run.define_metric.call_args_list
        )
        mock_run.define_metric.assert_any_call("ray/ray_step", hidden=True)
        mock_run.define_metric.assert_any_call(
            "ray/gpu_utilization", step_metric="ray/ray_step"
        )
        assert (
            mock_run.define_metric.call_args_list.count(
                call("ray/gpu_utilization", step_metric="ray/ray_step")
            )
            == 1
        )

    @patch("nemo_rl.utils.logger.wandb")
    def test_define_metric_rejects_conflicting_registration(self, mock_wandb):
        logger = WandbLogger(WandbConfig(project="test-project", name="test-run"))
        logger.define_metric("ray/*", step_metric="ray/ray_step")

        with pytest.raises(ValueError, match="already registered"):
            logger.define_metric("ray/*", step_metric="other/step")

    @patch("nemo_rl.utils.logger.wandb")
    def test_define_metric_rejects_non_terminal_wildcard(self, mock_wandb):
        logger = WandbLogger(WandbConfig(project="test-project", name="test-run"))

        with pytest.raises(ValueError, match="exactly one trailing"):
            logger.define_metric("ray/*/util", step_metric="ray/ray_step")

    @patch("nemo_rl.utils.logger.wandb")
    def test_log_metrics_requires_registered_step_metric(self, mock_wandb):
        logger = WandbLogger(WandbConfig(project="test-project", name="test-run"))
        logger.define_metric(
            "rollout/throughput/*",
            step_metric=TELEMETRY_WALL_TIME_METRIC,
        )

        with pytest.raises(ValueError, match="is missing from the logged event"):
            logger.log_metrics(
                {"rollout/throughput/tokens_per_second": 10.0},
                step=0,
            )

    @patch("nemo_rl.utils.logger.wandb")
    def test_define_metric_uses_longest_matching_prefix(self, mock_wandb):
        logger = WandbLogger(WandbConfig(project="test-project", name="test-run"))
        logger.define_metric("rollout/*", step_metric="rollout/step")
        logger.define_metric(
            "rollout/throughput/*",
            step_metric=TELEMETRY_WALL_TIME_METRIC,
        )

        logger.log_metrics(
            {
                TELEMETRY_WALL_TIME_METRIC: 30.0,
                "rollout/throughput/tokens_per_second": 10.0,
            },
            step=0,
        )

        mock_run = mock_wandb.init.return_value
        mock_run.define_metric.assert_any_call(
            "rollout/throughput/tokens_per_second",
            step_metric=TELEMETRY_WALL_TIME_METRIC,
        )

    @patch("nemo_rl.utils.logger.wandb")
    def test_does_not_define_catch_all_metric(self, mock_wandb):
        """Overlapping W&B globs must not choose axes nondeterministically."""
        WandbLogger(WandbConfig(project="test-project", name="test-run"))

        mock_run = mock_wandb.init.return_value
        assert call("*", step_metric=WANDB_CALLER_STEP_METRIC) not in (
            mock_run.define_metric.call_args_list
        )

    @patch("nemo_rl.utils.logger.atexit.register")
    @patch("nemo_rl.utils.logger.wandb")
    def test_registers_teardown_flush(self, mock_wandb, mock_atexit_register):
        """Driver entrypoints flush the final pending row at process exit."""
        logger = WandbLogger(WandbConfig(project="test-project", name="test-run"))
        logger.log_metrics({"loss": 0.5}, step=7, prefix="train")

        mock_atexit_register.assert_called_once_with(logger.finish)
        callback = mock_atexit_register.call_args.args[0]
        callback()

        mock_run = mock_wandb.init.return_value
        mock_run.log.assert_called_once_with(
            {"train/loss": 0.5, WANDB_CALLER_STEP_METRIC: 7}
        )
        mock_run.finish.assert_called_once_with()

    @patch("nemo_rl.utils.logger.wandb")
    def test_finish_flushes_pending_trainer_row(self, mock_wandb):
        """A final incomplete step is not lost during logger teardown."""
        logger = WandbLogger(WandbConfig(project="test-project", name="test-run"))
        logger.log_metrics({"loss": 0.5}, step=7, prefix="train")

        mock_run = mock_wandb.init.return_value
        mock_run.log.assert_not_called()
        logger.finish()

        mock_run.log.assert_called_once_with(
            {"train/loss": 0.5, WANDB_CALLER_STEP_METRIC: 7}
        )
        mock_run.finish.assert_called_once_with()

    @patch("nemo_rl.utils.logger.wandb")
    def test_finish_flushes_histogram_and_plot_with_pending_trainer_row(
        self, mock_wandb
    ) -> None:
        """Typed W&B values join the final scalar row instead of being lost."""
        histogram_value = MagicMock(name="histogram_value")
        plot_value = MagicMock(name="plot_value")
        mock_wandb.Histogram.return_value = histogram_value
        logger = WandbLogger(WandbConfig(project="test-project", name="test-run"))

        logger.log_metrics({"loss": 0.5}, step=7, prefix="train")
        logger.log_histogram([1.0, 2.0], step=7, name="train/reward_histogram")
        logger.log_plot(plot_value, step=7, name="train/reward_plot")

        mock_run = mock_wandb.init.return_value
        mock_run.log.assert_not_called()
        logger.finish()

        mock_run.log.assert_called_once_with(
            {
                "train/loss": 0.5,
                "train/reward_histogram": histogram_value,
                "train/reward_plot": plot_value,
                WANDB_CALLER_STEP_METRIC: 7,
            }
        )
        mock_run.finish.assert_called_once_with()

    @patch("nemo_rl.utils.logger.wandb")
    def test_log_hyperparams(self, mock_wandb):
        """Test logging hyperparameters to WandbLogger."""
        cfg = WandbConfig(project="test-project", name="test-run")
        logger = WandbLogger(cfg)

        params = {"lr": 0.001, "batch_size": 32, "model": {"hidden_size": 128}}
        logger.log_hyperparams(params)

        # Check that config.update was called with params
        mock_run = mock_wandb.init.return_value
        mock_run.config.update.assert_called_once_with(params, allow_val_change=True)


class TestSwanlabLogger:
    """Test the SwanlabLogger class."""

    @pytest.fixture
    def temp_dir(self):
        """Create a temporary directory for logs."""
        temp_dir = tempfile.mkdtemp()
        yield temp_dir
        shutil.rmtree(temp_dir)

    @patch("nemo_rl.utils.logger.swanlab")
    def test_init_custom_config(self, mock_swanlab, temp_dir):
        """Test initialization of SwanlabLogger with custom config."""
        cfg = SwanlabConfig(
            project="custom-project",
            name="custom-run",
            entity="custom-entity",
            group="custom-group",
            tags=["tag1", "tag2"],
        )
        SwanlabLogger(cfg, log_dir=temp_dir)

        mock_swanlab.init.assert_called_once_with(
            project="custom-project",
            name="custom-run",
            entity="custom-entity",
            group="custom-group",
            tags=["tag1", "tag2"],
            logdir=temp_dir,
        )

    @patch("nemo_rl.utils.logger.swanlab")
    def test_log_metrics(self, mock_swanlab):
        """Test logging metrics to SwanlabLogger."""
        cfg = SwanlabConfig(project="test-project", name="test-run")
        logger = SwanlabLogger(cfg)

        metrics = {"loss": 0.5, "accuracy": 0.8}
        step = 10
        logger.log_metrics(metrics, step)

        # Check that log was called with metrics and step
        mock_run = mock_swanlab.init.return_value
        mock_run.log.assert_called_once_with(metrics, step=step)

    @patch("nemo_rl.utils.logger.swanlab")
    def test_log_metrics_with_prefix(self, mock_swanlab):
        """Test logging metrics with a prefix to SwanlabLogger."""
        cfg = SwanlabConfig(project="test-project", name="test-run")
        logger = SwanlabLogger(cfg)

        metrics = {"loss": 0.5, "accuracy": 0.8}
        step = 10
        prefix = "train"
        logger.log_metrics(metrics, step, prefix)

        # Check that log was called with prefixed metrics and step
        mock_run = mock_swanlab.init.return_value
        expected_metrics = {"train/loss": 0.5, "train/accuracy": 0.8}
        mock_run.log.assert_called_once_with(expected_metrics, step=step)

    @patch("nemo_rl.utils.logger.swanlab")
    def test_log_metrics_with_step_metric(self, mock_swanlab):
        """Test logging metrics with a step metric to SwanlabLogger."""
        cfg = SwanlabConfig(project="test-project", name="test-run")
        logger = SwanlabLogger(cfg)

        # Define step metric
        step_metric = "iteration"

        # Include the step metric in the metrics
        metrics = {"loss": 0.5, "accuracy": 0.8, "iteration": 15}
        step = 10  # This should be ignored when step_metric is provided

        logger.log_metrics(metrics, step, step_metric=step_metric)

        # Check that log was called with metrics
        mock_run = mock_swanlab.init.return_value
        mock_run.log.assert_called_once_with(metrics, step=step)

    @patch("nemo_rl.utils.logger.swanlab")
    def test_log_metrics_with_prefix_and_step_metric(self, mock_swanlab):
        """Test logging metrics with both prefix and step metric."""
        cfg = SwanlabConfig(project="test-project", name="test-run")
        logger = SwanlabLogger(cfg)

        # Define prefix and step metric
        prefix = "train"
        step_metric = "train/iteration"

        # Include the step metric in the metrics
        metrics = {"loss": 0.5, "accuracy": 0.8, "iteration": 15}
        step = 10  # This should be ignored when step_metric is provided

        logger.log_metrics(metrics, step, prefix=prefix, step_metric=step_metric)

        # Check that log was called with prefixed metrics
        mock_run = mock_swanlab.init.return_value
        expected_metrics = {
            "train/loss": 0.5,
            "train/accuracy": 0.8,
            "train/iteration": 15,
        }
        mock_run.log.assert_called_once_with(expected_metrics, step=step)

    @patch("nemo_rl.utils.logger.swanlab")
    def test_log_hyperparams(self, mock_swanlab):
        """Test logging hyperparameters to SwanlabLogger."""
        cfg = SwanlabConfig(project="test-project", name="test-run")
        logger = SwanlabLogger(cfg)

        params = {"lr": 0.001, "batch_size": 32, "model": {"hidden_size": 128}}
        logger.log_hyperparams(params)

        # Check that config.update was called with params
        mock_run = mock_swanlab.init.return_value
        mock_run.config.update.assert_called_once_with(params, allow_val_change=True)


class TestMLflowLogger:
    """Test the MLflowLogger class."""

    @pytest.fixture
    def temp_dir(self):
        """Create a temporary directory for logs."""
        temp_dir = tempfile.mkdtemp()
        yield temp_dir
        shutil.rmtree(temp_dir)

    @patch("nemo_rl.utils.logger.mlflow")
    def test_init_basic_config(self, mock_mlflow, temp_dir):
        """Test initialization of MLflowLogger with basic config."""
        # Ensure active_run returns None so initialization logic runs
        mock_mlflow.active_run.return_value = None

        cfg = MLflowConfig(experiment_name="test-experiment", run_name="test-run")
        MLflowLogger(cfg, log_dir=temp_dir)

        mock_mlflow.set_experiment.assert_called_once_with("test-experiment")
        mock_mlflow.start_run.assert_called_once_with(run_name="test-run")

    @patch("nemo_rl.utils.logger.mlflow")
    def test_init_full_config(self, mock_mlflow, temp_dir):
        """Test initialization of MLflowLogger with full config."""
        # Ensure active_run returns None so initialization logic runs
        mock_mlflow.active_run.return_value = None
        # Mock is_tracking_uri_set to return False so set_tracking_uri is called
        mock_mlflow.is_tracking_uri_set.return_value = False

        cfg = MLflowConfig(
            experiment_name="test-experiment",
            run_name="test-run",
            tracking_uri="http://localhost:5000",
        )
        MLflowLogger(cfg, log_dir=temp_dir)

        mock_mlflow.set_tracking_uri.assert_called_once_with("http://localhost:5000")
        mock_mlflow.set_experiment.assert_called_once_with("test-experiment")
        mock_mlflow.start_run.assert_called_once_with(run_name="test-run")

    @patch("nemo_rl.utils.logger.mlflow")
    def test_log_metrics(self, mock_mlflow, temp_dir):
        """Test logging metrics to MLflowLogger."""
        cfg = MLflowConfig(experiment_name="test-experiment", run_name="test-run")
        logger = MLflowLogger(cfg, log_dir=temp_dir)

        metrics = {"loss": 0.5, "accuracy": 0.8}
        step = 10
        logger.log_metrics(metrics, step)

        # Check that log_metric was called for each metric
        assert mock_mlflow.log_metrics.call_count == 1
        mock_mlflow.log_metrics.assert_any_call(
            {"loss": 0.5, "accuracy": 0.8}, step=10, run_id=logger.run_id
        )

    @patch("nemo_rl.utils.logger.mlflow")
    def test_log_metrics_with_prefix(self, mock_mlflow, temp_dir):
        """Test logging metrics with a prefix to MLflowLogger."""
        cfg = MLflowConfig(experiment_name="test-experiment", run_name="test-run")
        logger = MLflowLogger(cfg, log_dir=temp_dir)

        metrics = {"loss": 0.5, "accuracy": 0.8}
        step = 10
        prefix = "train"
        logger.log_metrics(metrics, step, prefix)

        # Check that log_metric was called for each metric with prefix
        assert mock_mlflow.log_metrics.call_count == 1
        mock_mlflow.log_metrics.assert_any_call(
            {"train/loss": 0.5, "train/accuracy": 0.8}, step=10, run_id=logger.run_id
        )

    @patch("nemo_rl.utils.logger.mlflow")
    def test_log_metrics_summarizes_lists(self, mock_mlflow, temp_dir):
        """List-valued metrics are reduced to bounded per-step summary stats.

        Regression test for metric-key cardinality explosion: per-event async
        vLLM ``generation_logger_metrics`` (dict[str, dict[int, list]]) and
        per-sample histograms must not create one MLflow metric key per element.
        Each list collapses to a fixed set of summary statistics logged at the
        real training step (so the x-axis matches every other scalar metric).
        """
        cfg = MLflowConfig(experiment_name="test-experiment", run_name="test-run")
        logger = MLflowLogger(cfg, log_dir=temp_dir)

        metrics = {
            "generation_logger_metrics": {
                "num_pending_samples": {0: [1.0, 2.0, 3.0], 1: [4.0, 6.0]},
            },
            "loss": 0.5,
        }
        logger.log_metrics(metrics, step=7)

        # A single call at the real training step; no per-element keys and no
        # synthetic-step history series (MlflowClient.log_batch is never used).
        mock_mlflow.log_metrics.assert_called_once()
        mock_mlflow.MlflowClient.assert_not_called()
        args, kwargs = mock_mlflow.log_metrics.call_args
        logged = args[0]
        assert kwargs == {"step": 7, "run_id": logger.run_id}

        # Scalars pass through unchanged.
        assert logged["loss"] == 0.5

        # Per-worker lists are merged ([1,2,3,4,6]) and summarized under one
        # "/"-nested key per metric (so the MLflow UI groups them).
        base = "generation_logger_metrics/num_pending_samples"
        assert logged[f"{base}/mean"] == pytest.approx(3.2)
        assert logged[f"{base}/p50"] == 3.0
        assert logged[f"{base}/max"] == 6.0
        assert {k for k in logged if k.startswith("generation_logger_metrics")} == {
            f"{base}/mean",
            f"{base}/p50",
            f"{base}/p90",
            f"{base}/max",
        }

        # Bounded: 1 scalar + 4 stats; nothing exploded and no per-worker index.
        assert len(logged) == 1 + 4
        assert not any(seg.isdigit() for key in logged for seg in key.split("/"))

    @patch("nemo_rl.utils.logger.mlflow")
    def test_log_hyperparams(self, mock_mlflow, temp_dir):
        """Test logging hyperparameters to MLflowLogger."""
        cfg = MLflowConfig(experiment_name="test-experiment", run_name="test-run")
        logger = MLflowLogger(cfg, log_dir=temp_dir)

        params = {"lr": 0.001, "batch_size": 32, "model": {"hidden_size": 128}}
        logger.log_hyperparams(params)

        # Check that log_params was called with flattened params
        mock_mlflow.log_params.assert_called_once_with(
            {
                "lr": 0.001,
                "batch_size": 32,
                "model.hidden_size": 128,
            },
            run_id=logger.run_id,
        )

    @patch("nemo_rl.utils.logger.mlflow")
    @patch("nemo_rl.utils.logger.plt")
    def test_log_plot(self, mock_plt, mock_mlflow, temp_dir):
        """Test logging plots to MLflowLogger."""
        cfg = MLflowConfig(experiment_name="test-experiment", run_name="test-run")
        logger = MLflowLogger(cfg, log_dir=temp_dir)

        # Mock the figure
        mock_figure = mock_plt.Figure.return_value

        logger.log_plot(mock_figure, step=10, name="test_plot")

        # Check that log_figure was called
        mock_mlflow.log_figure.assert_called_once_with(
            mock_figure, "plots/test_plot.png", save_kwargs={"bbox_inches": "tight"}
        )

    @patch("nemo_rl.utils.logger.mlflow")
    def test_cleanup(self, mock_mlflow, temp_dir):
        """Test cleanup when logger is destroyed."""
        cfg = MLflowConfig(experiment_name="test-experiment", run_name="test-run")
        logger = MLflowLogger(cfg, log_dir=temp_dir)

        # Reset mocks to avoid counting calls from init
        mock_mlflow.end_run.reset_mock()

        # Trigger cleanup
        logger.__del__()

        # Check that end_run was called
        mock_mlflow.end_run.assert_called_once()

    @patch("nemo_rl.utils.logger.mlflow")
    def test_init_with_none_log_dir(self, mock_mlflow):
        """Test initialization with None log_dir uses server default artifact location."""
        # Ensure active_run returns None so initialization logic runs
        mock_mlflow.active_run.return_value = None

        cfg = MLflowConfig(
            experiment_name="test-experiment",
            run_name="test-run",
            tracking_uri="http://localhost:5000",
        )
        mock_mlflow.get_experiment_by_name.return_value = None

        MLflowLogger(cfg, log_dir=None)

        # Verify create_experiment was called without artifact_location
        mock_mlflow.create_experiment.assert_called_once_with(
            name="test-experiment", artifact_location=None
        )
        mock_mlflow.start_run.assert_called_once_with(run_name="test-run")

    @patch("nemo_rl.utils.logger.mlflow")
    def test_init_with_custom_log_dir(self, mock_mlflow):
        """Test initialization with custom log_dir sets artifact_location."""
        # Ensure active_run returns None so initialization logic runs
        mock_mlflow.active_run.return_value = None

        cfg = MLflowConfig(
            experiment_name="test-experiment",
            run_name="test-run",
            tracking_uri="http://localhost:5000",
        )
        mock_mlflow.get_experiment_by_name.return_value = None

        MLflowLogger(cfg, log_dir="/custom/path")

        # Verify create_experiment was called with artifact_location
        mock_mlflow.create_experiment.assert_called_once_with(
            name="test-experiment", artifact_location="/custom/path"
        )
        mock_mlflow.start_run.assert_called_once_with(run_name="test-run")

    @patch("nemo_rl.utils.logger.mlflow")
    def test_init_with_artifact_location_in_config(self, mock_mlflow):
        """Test initialization with artifact_location in config takes precedence over log_dir."""
        # Ensure active_run returns None so initialization logic runs
        mock_mlflow.active_run.return_value = None
        # Mock is_tracking_uri_set to return False so set_tracking_uri is called
        mock_mlflow.is_tracking_uri_set.return_value = False

        cfg = MLflowConfig(
            experiment_name="test-experiment",
            run_name="test-run",
            tracking_uri="http://localhost:5000",
            artifact_location="/config/artifact/path",
        )
        mock_mlflow.get_experiment_by_name.return_value = None

        MLflowLogger(cfg, log_dir="/fallback/path")

        # Verify create_experiment was called with artifact_location from config
        mock_mlflow.create_experiment.assert_called_once_with(
            name=cfg.experiment_name, artifact_location=cfg.artifact_location
        )
        mock_mlflow.set_tracking_uri.assert_called_once_with(cfg.tracking_uri)
        mock_mlflow.start_run.assert_called_once_with(run_name=cfg.run_name)

    @patch("nemo_rl.utils.logger.mlflow")
    def test_init_with_artifact_location_none_in_config(self, mock_mlflow):
        """Test initialization with artifact_location=None in config uses log_dir."""
        # Ensure active_run returns None so initialization logic runs
        mock_mlflow.active_run.return_value = None
        # Mock is_tracking_uri_set to return False so set_tracking_uri is called
        mock_mlflow.is_tracking_uri_set.return_value = False

        cfg = MLflowConfig(
            experiment_name="test-experiment",
            run_name="test-run",
            tracking_uri="http://localhost:5000",
        )
        mock_mlflow.get_experiment_by_name.return_value = None

        MLflowLogger(cfg, log_dir="/fallback/path")

        # Verify create_experiment was called with log_dir since config is None
        mock_mlflow.create_experiment.assert_called_once_with(
            name=cfg.experiment_name, artifact_location="/fallback/path"
        )
        mock_mlflow.set_tracking_uri.assert_called_once_with(cfg.tracking_uri)
        mock_mlflow.start_run.assert_called_once_with(run_name=cfg.run_name)

    @patch("nemo_rl.utils.logger.mlflow")
    def test_init_without_artifact_location_uses_log_dir(self, mock_mlflow):
        """Test initialization without artifact_location in config uses log_dir."""
        # Ensure active_run returns None so initialization logic runs
        mock_mlflow.active_run.return_value = None
        # Mock is_tracking_uri_set to return False so set_tracking_uri is called
        mock_mlflow.is_tracking_uri_set.return_value = False

        cfg = MLflowConfig(
            experiment_name="test-experiment",
            run_name="test-run",
            tracking_uri="http://localhost:5000",
        )
        mock_mlflow.get_experiment_by_name.return_value = None

        log_dir = "/fallback/path"
        MLflowLogger(cfg, log_dir=log_dir)

        # Verify create_experiment was called with log_dir as artifact_location
        mock_mlflow.create_experiment.assert_called_once_with(
            name=cfg.experiment_name, artifact_location=log_dir
        )
        mock_mlflow.set_tracking_uri.assert_called_once_with(cfg.tracking_uri)
        mock_mlflow.start_run.assert_called_once_with(run_name=cfg.run_name)


class TestRayGpuMonitorLogger:
    """Test the RayGpuMonitorLogger class."""

    @pytest.fixture
    def temp_dir(self):
        """Create a temporary directory for logs."""
        temp_dir = tempfile.mkdtemp()
        yield temp_dir
        shutil.rmtree(temp_dir)

    @pytest.fixture
    def mock_parent_logger(self):
        """Create a mock parent logger."""

        class MockLogger:
            def __init__(self):
                self.logged_metrics = []
                self.logged_steps = []
                self.logged_prefixes = []
                self.logged_step_metrics = []

            def log_metrics(self, metrics, step, prefix="", step_metric=None):
                self.logged_metrics.append(metrics)
                self.logged_steps.append(step)
                self.logged_prefixes.append(prefix)
                self.logged_step_metrics.append(step_metric)

        return MockLogger()

    @patch("nemo_rl.utils.logger.ray")
    def test_init(self, mock_ray):
        """Test initialization of RayGpuMonitorLogger."""
        # Mock ray.is_initialized to return True
        mock_ray.is_initialized.return_value = True

        # Initialize the monitor with standard settings
        monitor = RayGpuMonitorLogger(
            collection_interval=10.0,
            flush_interval=60.0,
            metric_prefix="test",
            step_metric="test/step",
            parent_logger=None,
        )

        # Verify initialization parameters
        assert monitor.collection_interval == 10.0
        assert monitor.flush_interval == 60.0
        assert monitor.metric_prefix == "test"
        assert monitor.step_metric == "test/step"
        assert monitor.parent_logger is None
        assert monitor.metrics_buffer == []
        assert monitor.is_running is False
        assert monitor.collection_thread is None

    @patch("nemo_rl.utils.logger.ray")
    @patch("nemo_rl.utils.logger.threading.Thread")
    def test_start(self, mock_thread, mock_ray):
        """Test start method of RayGpuMonitorLogger."""
        # Mock ray.is_initialized to return True
        mock_ray.is_initialized.return_value = True

        # Initialize the monitor
        monitor = RayGpuMonitorLogger(
            collection_interval=10.0,
            flush_interval=60.0,
            metric_prefix="test",
            step_metric="test/step",
            parent_logger=None,
        )

        # Start the monitor
        monitor.start()

        # Verify thread was created and started
        mock_thread.assert_called_once()
        mock_thread.return_value.start.assert_called_once()

        # Verify monitor state
        assert monitor.is_running is True
        assert monitor.collection_thread is mock_thread.return_value

    @patch("nemo_rl.utils.logger.ray")
    def test_start_ray_not_initialized(self, mock_ray):
        """Test start method when Ray is not initialized."""
        # Mock ray.is_initialized to return False
        mock_ray.is_initialized.return_value = False

        # Initialize the monitor
        monitor = RayGpuMonitorLogger(
            collection_interval=10.0,
            flush_interval=60.0,
            metric_prefix="test",
            step_metric="test/step",
            parent_logger=None,
        )

        # Starting should raise a ValueError
        with pytest.raises(ValueError):
            monitor.start()

    @patch("nemo_rl.utils.logger.ray")
    @patch("nemo_rl.utils.logger.threading.Thread")
    def test_stop(self, mock_thread, mock_ray):
        """Test stop method of RayGpuMonitorLogger."""
        # Mock ray.is_initialized to return True
        mock_ray.is_initialized.return_value = True

        # Initialize the monitor
        monitor = RayGpuMonitorLogger(
            collection_interval=10.0,
            flush_interval=60.0,
            metric_prefix="test",
            step_metric="test/step",
            parent_logger=None,
        )

        # Start the monitor
        monitor.start()

        # Create a spy for the flush method
        with patch.object(monitor, "flush") as mock_flush:
            # Stop the monitor
            monitor.stop()

            # Verify flush was called
            mock_flush.assert_called_once()

            # Verify monitor state
            assert monitor.is_running is False

    @patch("nemo_rl.utils.logger.ray")
    def test_parse_metric(self, mock_ray):
        """Test _parse_metric method."""
        # Mock ray.is_initialized to return True
        mock_ray.is_initialized.return_value = True

        # Initialize the monitor
        monitor = RayGpuMonitorLogger(
            collection_interval=10.0,
            flush_interval=60.0,
            metric_prefix="test",
            step_metric="test/step",
            parent_logger=None,
        )

        # Create a sample with GPU utilization metric
        from prometheus_client.samples import Sample

        utilization_sample = Sample(
            name="ray_node_gpus_utilization",
            labels={"GpuIndex": "0", "GpuDeviceName": "NVIDIA Test GPU"},
            value=75.5,
            timestamp=None,
            exemplar=None,
        )

        # Parse the sample
        result = monitor._parse_metric(utilization_sample, node_idx=1)

        # Verify the result
        assert result == {"node.1.gpu.0.util": 75.5}

        # Create a sample with GPU memory metric (in MB)
        memory_sample = Sample(
            name="ray_node_gram_used",
            labels={"GpuIndex": "0", "GpuDeviceName": "NVIDIA Test GPU"},
            value=80.0 * 1024,
            timestamp=None,
            exemplar=None,
        )

        # Parse the sample
        result = monitor._parse_metric(memory_sample, node_idx=1)

        # Verify the result
        assert result == {"node.1.gpu.0.mem_gb": 80.0}

        # Create a sample with system memory metric
        system_memory_sample = Sample(
            name="ray_node_mem_used",
            labels={"InstanceId": "n/a"},
            value=100.0 * 1024 * 1024 * 1024,
            timestamp=None,
            exemplar=None,
        )

        # Parse the sample
        result = monitor._parse_metric(system_memory_sample, node_idx=1)

        # Verify the result
        assert result == {"node.1.mem_gb": 100.0}

        # Create a sample with total system memory metric
        total_memory_sample = Sample(
            name="ray_node_mem_total",
            labels={"InstanceId": "n/a"},
            value=200.0 * 1024 * 1024 * 1024,
            timestamp=None,
            exemplar=None,
        )

        # Parse the sample
        result = monitor._parse_metric(total_memory_sample, node_idx=1)

        # Verify the result
        assert result == {"node.1.mem_total_gb": 200.0}

        # Test with an unexpected metric name
        other_sample = Sample(
            name="ray_node_cpu_utilization",
            labels={"GpuIndex": "0"},
            value=50.0,
            timestamp=None,
            exemplar=None,
        )

        # Parse the sample
        result = monitor._parse_metric(other_sample, node_idx=1)

        # Verify the result is empty
        assert result == {}

    @patch("nemo_rl.utils.logger.ray")
    @patch("nemo_rl.utils.logger.requests.get")
    def test_fetch_and_parse_metrics(self, mock_get, mock_ray):
        """Test _fetch_and_parse_metrics method."""
        # Mock ray.is_initialized to return True
        mock_ray.is_initialized.return_value = True

        # Set up mock response with Prometheus metrics
        mock_response = mock_get.return_value
        mock_response.status_code = 200
        # Simplified Prometheus format text with GPU metrics
        mock_response.text = f"""
# HELP ray_node_gpus_utilization GPU utilization
# TYPE ray_node_gpus_utilization gauge
ray_node_gpus_utilization{{GpuIndex="0",GpuDeviceName="NVIDIA Test GPU"}} 75.5
# HELP ray_node_gram_used GPU memory used
# TYPE ray_node_gram_used gauge
ray_node_gram_used{{GpuIndex="0",GpuDeviceName="NVIDIA Test GPU"}} {80.0 * 1024}
        """

        # Initialize the monitor
        monitor = RayGpuMonitorLogger(
            collection_interval=10.0,
            flush_interval=60.0,
            metric_prefix="test",
            step_metric="test/step",
            parent_logger=None,
        )

        # Mock the _parse_metric method to return expected values
        with patch.object(monitor, "_parse_metric") as mock_parse:
            mock_parse.side_effect = [
                {"node.2.gpu.0.util": 75.5},
                {"node.2.gpu.0.mem_gb": 80.0},
            ]

            # Call the method
            result = monitor._fetch_and_parse_metrics(
                node_idx=2,
                metric_address="test_ip:test_port",
                parser_fn=monitor._parse_metric,
            )

            # Verify request was made correctly
            mock_get.assert_called_once_with(
                "http://test_ip:test_port/metrics", timeout=5.0
            )

            # Verify parsing was done for both metrics
            assert mock_parse.call_count == 2

            # Verify the result combines both metrics
            assert result == {
                "node.2.gpu.0.util": 75.5,
                "node.2.gpu.0.mem_gb": 80.0,
            }

    @patch("nemo_rl.utils.logger.ray")
    def test_collect_metrics(self, mock_ray):
        """Test _collect_metrics method."""
        # Mock ray.is_initialized to return True
        mock_ray.is_initialized.return_value = True

        # Mock ray.nodes to return test nodes
        mock_ray.nodes.return_value = [
            {"NodeManagerAddress": "10.0.0.1", "MetricsExportPort": 8080},
            {"NodeManagerAddress": "10.0.0.2", "MetricsExportPort": 8080},
        ]

        # Initialize the monitor
        monitor = RayGpuMonitorLogger(
            collection_interval=10.0,
            flush_interval=60.0,
            metric_prefix="test",
            step_metric="test/step",
            parent_logger=None,
        )

        # Mock the _fetch_and_parse_metrics method
        with patch.object(monitor, "_fetch_and_parse_metrics") as mock_fetch:
            mock_fetch.side_effect = [
                {"node.0.gpu.0.util": 75.5, "node.0.gpu.0.mem_gb": 80.0},
                {"node.1.gpu.0.util": 50.0, "node.1.gpu.0.mem_gb": 20.0},
            ]

            # Call the method
            result = monitor._collect_metrics()

            # Verify _fetch_and_parse_metrics was called for each node
            assert mock_fetch.call_count == 2
            mock_fetch.assert_any_call(0, "10.0.0.1:8080", monitor._parse_metric)
            mock_fetch.assert_any_call(1, "10.0.0.2:8080", monitor._parse_metric)

            # Verify the result combines metrics from all nodes
            assert result == {
                "node.0.gpu.0.util": 75.5,
                "node.0.gpu.0.mem_gb": 80.0,
                "node.1.gpu.0.util": 50.0,
                "node.1.gpu.0.mem_gb": 20.0,
            }

    @patch("nemo_rl.utils.logger.ray")
    def test_flush_empty_buffer(self, mock_ray, mock_parent_logger):
        """Test flush method with empty buffer."""
        # Mock ray.is_initialized to return True
        mock_ray.is_initialized.return_value = True

        # Initialize the monitor with parent logger
        monitor = RayGpuMonitorLogger(
            collection_interval=10.0,
            flush_interval=60.0,
            metric_prefix="ray",
            step_metric="ray/ray_step",
            parent_logger=mock_parent_logger,
        )

        # Call flush with empty buffer
        monitor.flush()

        # Verify parent logger's log_metrics was not called
        assert len(mock_parent_logger.logged_metrics) == 0

    @patch("nemo_rl.utils.logger.ray")
    def test_flush(self, mock_ray, mock_parent_logger):
        """Test flush method with metrics in buffer."""
        # Mock ray.is_initialized to return True
        mock_ray.is_initialized.return_value = True

        # Initialize the monitor with parent logger
        monitor = RayGpuMonitorLogger(
            collection_interval=10.0,
            flush_interval=60.0,
            metric_prefix="ray",
            step_metric="ray/ray_step",
            parent_logger=mock_parent_logger,
        )

        # Add test metrics to buffer
        monitor.metrics_buffer = [
            {
                "step": 10,
                "metrics": {"node.0.gpu.0.util": 75.5, "node.0.gpu.0.mem_gb": 80.0},
            },
            {
                "step": 20,
                "metrics": {"node.0.gpu.0.util": 80.0, "node.0.gpu.0.mem_gb": 5120.0},
            },
        ]

        # Call flush
        monitor.flush()

        # Verify parent logger's log_metrics was called for each entry
        assert len(mock_parent_logger.logged_metrics) == 2

        # First metrics entry should include the step metric
        expected_first_metrics = {
            "node.0.gpu.0.util": 75.5,
            "node.0.gpu.0.mem_gb": 80.0,
            "ray/ray_step": 10,  # Step metric added
        }
        assert mock_parent_logger.logged_metrics[0] == expected_first_metrics
        assert mock_parent_logger.logged_steps[0] == 10
        assert mock_parent_logger.logged_prefixes[0] == "ray"
        assert mock_parent_logger.logged_step_metrics[0] == "ray/ray_step"

        # Second metrics entry should include the step metric
        expected_second_metrics = {
            "node.0.gpu.0.util": 80.0,
            "node.0.gpu.0.mem_gb": 5120.0,
            "ray/ray_step": 20,  # Step metric added
        }
        assert mock_parent_logger.logged_metrics[1] == expected_second_metrics
        assert mock_parent_logger.logged_steps[1] == 20
        assert mock_parent_logger.logged_prefixes[1] == "ray"
        assert mock_parent_logger.logged_step_metrics[1] == "ray/ray_step"

        # Verify buffer was cleared
        assert monitor.metrics_buffer == []

    @patch("nemo_rl.utils.logger.ray")
    def test_flush_with_custom_prefix(self, mock_ray, mock_parent_logger):
        """Test flush method with custom metric prefix."""
        # Mock ray.is_initialized to return True
        mock_ray.is_initialized.return_value = True

        # Initialize the monitor with parent logger and custom prefix
        custom_prefix = "custom_metrics"
        custom_step_metric = "custom_metrics/step"
        monitor = RayGpuMonitorLogger(
            collection_interval=10.0,
            flush_interval=60.0,
            metric_prefix=custom_prefix,
            step_metric=custom_step_metric,
            parent_logger=mock_parent_logger,
        )

        # Add test metrics to buffer
        monitor.metrics_buffer = [
            {
                "step": 15,
                "metrics": {"node.0.gpu.0.util": 60.0},
            }
        ]

        # Call flush
        monitor.flush()

        # Verify parent logger's log_metrics was called with the custom prefix
        assert len(mock_parent_logger.logged_metrics) == 1
        expected_metrics = {"node.0.gpu.0.util": 60.0, "custom_metrics/step": 15}
        assert mock_parent_logger.logged_metrics[0] == expected_metrics
        assert mock_parent_logger.logged_steps[0] == 15
        assert mock_parent_logger.logged_prefixes[0] == custom_prefix
        assert mock_parent_logger.logged_step_metrics[0] == custom_step_metric

    @patch("nemo_rl.utils.logger.ray")
    @patch("nemo_rl.utils.logger.time")
    def test_collection_loop(self, mock_time, mock_ray):
        """Test _collection_loop method (one iteration)."""
        # Mock ray.is_initialized to return True
        mock_ray.is_initialized.return_value = True

        # Set up time mocks for a single iteration
        mock_time.time.side_effect = [
            100.0,
            110.0,
            170.0,
            180.0,
        ]  # start_time, collection_time, flush_check_time, sleep_until

        # Initialize the monitor
        monitor = RayGpuMonitorLogger(
            collection_interval=10.0,
            flush_interval=60.0,
            metric_prefix="test",
            step_metric="test/step",
            parent_logger=None,
        )

        # Set start time and running flag
        monitor.start_time = 100.0
        monitor.is_running = True

        # Create a flag to only run one iteration
        monitor.iteration_done = False

        def side_effect():
            if not monitor.iteration_done:
                monitor.iteration_done = True
                return {"node.0.gpu.0.util": 75.5}
            else:
                monitor.is_running = False
                return {}

        # Mock _collect_metrics to return test metrics
        with patch.object(monitor, "_collect_metrics", side_effect=side_effect):
            # Mock flush method
            with patch.object(monitor, "flush") as mock_flush:
                # Run the collection loop (will stop after one iteration)
                monitor._collection_loop()

                # Verify monitor.metrics_buffer has the collected metrics
                assert len(monitor.metrics_buffer) == 1
                assert (
                    monitor.metrics_buffer[0]["step"] == 10
                )  # relative time (110 - 100)
                assert monitor.metrics_buffer[0]["metrics"] == {
                    "node.0.gpu.0.util": 75.5
                }

                # Verify flush was called (flush_interval elapsed)
                mock_flush.assert_called_once()

    @patch("nemo_rl.utils.logger.WandbLogger")
    @patch("nemo_rl.utils.logger.TensorboardLogger")
    @patch("nemo_rl.utils.logger.RayGpuMonitorLogger")
    def test_init_with_gpu_monitoring(
        self, mock_gpu_monitor, mock_tb_logger, mock_wandb_logger, temp_dir
    ):
        """Test initialization with GPU monitoring enabled."""
        cfg = LoggerConfig(
            wandb_enabled=True,
            tensorboard_enabled=True,
            gpu_monitoring=GPUMonitoringConfig(
                collection_interval=15.0, flush_interval=45.0
            ),
            wandb=WandbConfig(project="test-project", name="test-run"),
            tensorboard=TensorboardConfig(log_dir="test_logs"),
            log_dir=temp_dir,
        )
        logger = Logger(cfg)

        # Check that regular loggers were initialized
        assert len(logger.loggers) == 2
        mock_wandb_logger.assert_called_once()
        mock_tb_logger.assert_called_once()

        # Check that GPU monitor was initialized with correct parameters
        mock_gpu_monitor.assert_called_once_with(
            collection_interval=15.0,
            flush_interval=45.0,
            metric_prefix="ray",
            step_metric="ray/ray_step",
            parent_logger=logger,
        )

        # Check that GPU monitor was started
        mock_gpu_instance = mock_gpu_monitor.return_value
        mock_gpu_instance.start.assert_called_once()

        # Check that wandb metrics are defined with the step metric
        mock_wandb_instance = mock_wandb_logger.return_value
        mock_wandb_instance.define_metric.assert_called_once_with(
            "ray/*", step_metric="ray/ray_step"
        )

    @patch("nemo_rl.utils.logger.WandbLogger")
    @patch("nemo_rl.utils.logger.TensorboardLogger")
    @patch("nemo_rl.utils.logger.RayGpuMonitorLogger")
    def test_gpu_monitoring_without_wandb(
        self, mock_gpu_monitor, mock_tb_logger, mock_wandb_logger, temp_dir
    ):
        """Test GPU monitoring initialization when wandb is disabled."""
        cfg = LoggerConfig(
            tensorboard_enabled=True,
            gpu_monitoring=GPUMonitoringConfig(
                collection_interval=15.0, flush_interval=45.0
            ),
            tensorboard=TensorboardConfig(log_dir="test_logs"),
            log_dir=temp_dir,
        )
        logger = Logger(cfg)

        # Check that only tensorboard logger was initialized
        assert len(logger.loggers) == 1
        mock_wandb_logger.assert_not_called()
        mock_tb_logger.assert_called_once()

        # Check that GPU monitor was initialized with correct parameters
        mock_gpu_monitor.assert_called_once_with(
            collection_interval=15.0,
            flush_interval=45.0,
            metric_prefix="ray",
            step_metric="ray/ray_step",
            parent_logger=logger,
        )

        # Since wandb is disabled, define_metric should not be called
        mock_wandb_instance = mock_wandb_logger.return_value
        assert not mock_wandb_instance.define_metric.called

    @patch("nemo_rl.utils.logger.WandbLogger")
    @patch("nemo_rl.utils.logger.TensorboardLogger")
    @patch("nemo_rl.utils.logger.RayGpuMonitorLogger")
    def test_gpu_monitoring_no_main_loggers(
        self, mock_gpu_monitor, mock_tb_logger, mock_wandb_logger, temp_dir
    ):
        """Test GPU monitoring initialization when no main loggers (wandb/tensorboard) are enabled."""
        cfg = LoggerConfig(
            gpu_monitoring=GPUMonitoringConfig(
                collection_interval=15.0, flush_interval=45.0
            ),
            log_dir=temp_dir,
        )
        logger = Logger(cfg)

        # Check that regular loggers were NOT initialized
        assert len(logger.loggers) == 0
        mock_wandb_logger.assert_not_called()
        mock_tb_logger.assert_not_called()

        # Check that GPU monitor was initialized with correct parameters
        mock_gpu_monitor.assert_called_once_with(
            collection_interval=15.0,
            flush_interval=45.0,
            metric_prefix="ray",
            step_metric="ray/ray_step",
            parent_logger=logger,  # Logger instance is passed as parent
        )

        # Check that GPU monitor was started
        mock_gpu_instance = mock_gpu_monitor.return_value
        mock_gpu_instance.start.assert_called_once()

        # Since wandb is disabled, self.wandb_logger would be None,
        # and define_metric should not be called on it.
        # We access the mock_wandb_logger.return_value which is the mock object itself.
        mock_wandb_instance = mock_wandb_logger.return_value
        assert not mock_wandb_instance.define_metric.called


class TestLogger:
    """Test the main Logger class."""

    @pytest.fixture
    def temp_dir(self):
        """Create a temporary directory for logs."""
        temp_dir = tempfile.mkdtemp()
        yield temp_dir
        shutil.rmtree(temp_dir)

    @patch("nemo_rl.utils.logger.WandbLogger")
    @patch("nemo_rl.utils.logger.TensorboardLogger")
    def test_init_no_loggers(self, mock_tb_logger, mock_wandb_logger, temp_dir):
        """Test initialization with no loggers enabled."""
        cfg = LoggerConfig(monitor_gpus=False, log_dir=temp_dir)
        logger = Logger(cfg)

        assert len(logger.loggers) == 0
        mock_tb_logger.assert_not_called()
        mock_wandb_logger.assert_not_called()

    def test_init_extra_backends(self, temp_dir):
        """Test initialization with an extra backend loaded by name."""
        backend_cls = type("StubBackend", (MagicMock,), {})
        cfg = LoggerConfig(
            monitor_gpus=False,
            log_dir=temp_dir,
            extra_backends=["nemo_rl.utils.logger.TensorboardLogger"],
        )
        with patch("nemo_rl.utils.logger.TensorboardLogger", new=backend_cls):
            logger = Logger(cfg)

        assert len(logger.loggers) == 1
        assert isinstance(logger.loggers[0], backend_cls)

    @patch("nemo_rl.utils.logger.WandbLogger")
    @patch("nemo_rl.utils.logger.TensorboardLogger")
    def test_init_wandb_only(self, mock_tb_logger, mock_wandb_logger, temp_dir):
        """Test initialization with only WandbLogger enabled."""
        cfg = LoggerConfig(
            wandb_enabled=True,
            monitor_gpus=False,
            wandb=WandbConfig(project="test-project", name="test-run"),
            log_dir=temp_dir,
        )
        logger = Logger(cfg)

        assert len(logger.loggers) == 1
        mock_wandb_logger.assert_called_once()
        wandb_cfg = mock_wandb_logger.call_args[0][0]
        assert wandb_cfg.project == "test-project"
        mock_tb_logger.assert_not_called()

    @patch("nemo_rl.utils.logger.WandbLogger")
    @patch("nemo_rl.utils.logger.SwanlabLogger")
    @patch("nemo_rl.utils.logger.TensorboardLogger")
    def test_init_swanlab_only(
        self, mock_tb_logger, mock_swanlab_logger, mock_wandb_logger, temp_dir
    ):
        """Test initialization with only SwanlabLogger enabled."""
        cfg = LoggerConfig(
            swanlab_enabled=True,
            monitor_gpus=False,
            swanlab=SwanlabConfig(project="test-project", name="test-run"),
            log_dir=temp_dir,
        )
        logger = Logger(cfg)

        assert len(logger.loggers) == 1
        mock_swanlab_logger.assert_called_once()
        swanlab_cfg = mock_swanlab_logger.call_args[0][0]
        assert swanlab_cfg.project == "test-project"
        mock_tb_logger.assert_not_called()

    @patch("nemo_rl.utils.logger.WandbLogger")
    @patch("nemo_rl.utils.logger.TensorboardLogger")
    def test_init_tensorboard_only(self, mock_tb_logger, mock_wandb_logger, temp_dir):
        """Test initialization with only TensorboardLogger enabled."""
        cfg = LoggerConfig(
            tensorboard_enabled=True,
            monitor_gpus=False,
            tensorboard=TensorboardConfig(log_dir="test_logs"),
            log_dir=temp_dir,
        )
        logger = Logger(cfg)

        assert len(logger.loggers) == 1
        mock_tb_logger.assert_called_once()
        tb_cfg = mock_tb_logger.call_args[0][0]
        assert tb_cfg.log_dir == "test_logs"
        mock_wandb_logger.assert_not_called()

    @patch("nemo_rl.utils.logger.WandbLogger")
    @patch("nemo_rl.utils.logger.TensorboardLogger")
    def test_init_both_loggers(self, mock_tb_logger, mock_wandb_logger, temp_dir):
        """Test initialization with both loggers enabled."""
        cfg = LoggerConfig(
            wandb_enabled=True,
            tensorboard_enabled=True,
            monitor_gpus=False,
            wandb=WandbConfig(project="test-project", name="test-run"),
            tensorboard=TensorboardConfig(log_dir="test_logs"),
            log_dir=temp_dir,
        )
        logger = Logger(cfg)

        assert len(logger.loggers) == 2
        mock_wandb_logger.assert_called_once()
        wandb_cfg = mock_wandb_logger.call_args[0][0]
        assert wandb_cfg.project == "test-project"

        mock_tb_logger.assert_called_once()
        tb_cfg = mock_tb_logger.call_args[0][0]
        assert tb_cfg.log_dir == "test_logs"

    @patch("nemo_rl.utils.logger.WandbLogger")
    @patch("nemo_rl.utils.logger.TensorboardLogger")
    def test_log_metrics(self, mock_tb_logger, mock_wandb_logger, temp_dir):
        """Test logging metrics to all enabled loggers."""
        cfg = LoggerConfig(
            wandb_enabled=True,
            tensorboard_enabled=True,
            monitor_gpus=False,
            wandb=WandbConfig(project="test-project", name="test-run"),
            tensorboard=TensorboardConfig(log_dir="test_logs"),
            log_dir=temp_dir,
        )
        logger = Logger(cfg)

        # Create mock logger instances
        mock_wandb_instance = mock_wandb_logger.return_value
        mock_tb_instance = mock_tb_logger.return_value

        metrics = {"loss": 0.5, "accuracy": 0.8}
        step = 10
        logger.log_metrics(metrics, step)

        # Check that log_metrics was called on both loggers
        mock_wandb_instance.log_metrics.assert_called_once_with(
            metrics, step, "", None, False
        )
        mock_tb_instance.log_metrics.assert_called_once_with(
            metrics, step, "", None, False
        )

    @patch("nemo_rl.utils.logger.WandbLogger")
    @patch("nemo_rl.utils.logger.TensorboardLogger")
    def test_log_metrics_routes_histograms(
        self,
        mock_tb_logger,
        mock_wandb_logger,
        temp_dir,
    ):
        """Histogram metrics use the typed logger API."""
        cfg = LoggerConfig(
            wandb_enabled=True,
            tensorboard_enabled=True,
            monitor_gpus=False,
            wandb=WandbConfig(project="test-project", name="test-run"),
            tensorboard=TensorboardConfig(log_dir="test_logs"),
            log_dir=temp_dir,
        )
        logger = Logger(cfg)

        metrics = {
            "loss": 0.5,
            "agent/reward/histogram": [0.1, 0.2],
            "histogram/gen_tokens_length": [10, 20],
            "staleness/total/count_2": 1.0,
            "staleness/category/math/pre_queue/count_1": 2.0,
            "staleness/category/code/in_queue/count_0": 3.0,
        }
        logger.log_metrics(metrics, step=10)

        mock_wandb_logger.return_value.log_metrics.assert_called_once_with(
            {
                "loss": 0.5,
                "staleness/total/count_2": 1.0,
                "staleness/category/math/pre_queue/count_1": 2.0,
                "staleness/category/code/in_queue/count_0": 3.0,
            },
            10,
            "",
            None,
            False,
        )
        mock_tb_logger.return_value.log_metrics.assert_called_once_with(
            {
                "loss": 0.5,
                "staleness/total/count_2": 1.0,
                "staleness/category/math/pre_queue/count_1": 2.0,
                "staleness/category/code/in_queue/count_0": 3.0,
            },
            10,
            "",
            None,
            False,
        )
        for backend in (
            mock_wandb_logger.return_value,
            mock_tb_logger.return_value,
        ):
            assert backend.log_histogram.call_args_list == [
                call([0.1, 0.2], 10, "agent/reward/histogram"),
                call(
                    [10, 20],
                    10,
                    "generation_metrics/histogram/gen_tokens_length",
                ),
            ]
        assert metrics == {
            "loss": 0.5,
            "agent/reward/histogram": [0.1, 0.2],
            "histogram/gen_tokens_length": [10, 20],
            "staleness/total/count_2": 1.0,
            "staleness/category/math/pre_queue/count_1": 2.0,
            "staleness/category/code/in_queue/count_0": 3.0,
        }

    @patch("nemo_rl.utils.logger.WandbLogger")
    def test_log_metrics_prefixes_non_generation_histograms(
        self, mock_wandb_logger, temp_dir
    ):
        cfg = LoggerConfig(
            wandb_enabled=True,
            monitor_gpus=False,
            wandb=WandbConfig(project="test-project", name="test-run"),
            log_dir=temp_dir,
        )
        logger = Logger(cfg)

        logger.log_metrics(
            {"agent/reward/histogram": [0.1, 0.2]}, step=10, prefix="train"
        )

        mock_wandb_logger.return_value.log_histogram.assert_called_once_with(
            [0.1, 0.2], 10, "train/agent/reward/histogram"
        )

    @patch("nemo_rl.utils.logger.WandbLogger")
    def test_log_metrics_preserves_non_train_generation_histogram_prefix(
        self, mock_wandb_logger, temp_dir
    ):
        cfg = LoggerConfig(
            wandb_enabled=True,
            monitor_gpus=False,
            wandb=WandbConfig(project="test-project", name="test-run"),
            log_dir=temp_dir,
        )
        logger = Logger(cfg)

        logger.log_metrics(
            {"histogram/gen_tokens_length": [10, 20]},
            step=10,
            prefix="validation",
        )

        mock_wandb_logger.return_value.log_histogram.assert_called_once_with(
            [10, 20],
            10,
            "generation_metrics/validation/histogram/gen_tokens_length",
        )

    @patch("nemo_rl.utils.logger.WandbLogger")
    @patch("nemo_rl.utils.logger.TensorboardLogger")
    def test_define_metric_only_targets_wandb(
        self, mock_tb_logger, mock_wandb_logger, temp_dir
    ):
        cfg = LoggerConfig(
            wandb_enabled=True,
            tensorboard_enabled=True,
            monitor_gpus=False,
            wandb=WandbConfig(project="test-project", name="test-run"),
            tensorboard=TensorboardConfig(log_dir="test_logs"),
            log_dir=temp_dir,
        )
        logger = Logger(cfg)

        logger.define_metric(
            "rollout/throughput/*",
            step_metric=TELEMETRY_WALL_TIME_METRIC,
        )

        mock_wandb_logger.return_value.define_metric.assert_called_once_with(
            "rollout/throughput/*",
            step_metric=TELEMETRY_WALL_TIME_METRIC,
        )
        assert not mock_tb_logger.return_value.define_metric.called

    @patch("nemo_rl.utils.logger.WandbLogger")
    @patch("nemo_rl.utils.logger.TensorboardLogger")
    def test_log_hyperparams(self, mock_tb_logger, mock_wandb_logger, temp_dir):
        """Test logging hyperparameters to all enabled loggers."""
        cfg = LoggerConfig(
            wandb_enabled=True,
            tensorboard_enabled=True,
            monitor_gpus=False,
            wandb=WandbConfig(project="test-project", name="test-run"),
            tensorboard=TensorboardConfig(log_dir="test_logs"),
            log_dir=temp_dir,
        )
        logger = Logger(cfg)

        # Create mock logger instances
        mock_wandb_instance = mock_wandb_logger.return_value
        mock_tb_instance = mock_tb_logger.return_value

        params = {"lr": 0.001, "batch_size": 32}
        logger.log_hyperparams(params)

        # Check that log_hyperparams was called on both loggers
        mock_wandb_instance.log_hyperparams.assert_called_once_with(params)
        mock_tb_instance.log_hyperparams.assert_called_once_with(params)

    @patch("nemo_rl.utils.logger.WandbLogger")
    @patch("nemo_rl.utils.logger.TensorboardLogger")
    @patch("nemo_rl.utils.logger.RayGpuMonitorLogger")
    def test_init_with_gpu_monitoring(
        self, mock_gpu_monitor, mock_tb_logger, mock_wandb_logger, temp_dir
    ):
        """Test initialization with GPU monitoring enabled."""
        cfg = LoggerConfig(
            wandb_enabled=True,
            tensorboard_enabled=True,
            gpu_monitoring=GPUMonitoringConfig(
                collection_interval=15.0, flush_interval=45.0
            ),
            wandb=WandbConfig(project="test-project", name="test-run"),
            tensorboard=TensorboardConfig(log_dir="test_logs"),
            log_dir=temp_dir,
        )
        logger = Logger(cfg)

        # Check that regular loggers were initialized
        assert len(logger.loggers) == 2
        mock_wandb_logger.assert_called_once()
        mock_tb_logger.assert_called_once()

        # Check that GPU monitor was initialized with correct parameters
        mock_gpu_monitor.assert_called_once_with(
            collection_interval=15.0,
            flush_interval=45.0,
            metric_prefix="ray",
            step_metric="ray/ray_step",
            parent_logger=logger,
        )

        # Check that GPU monitor was started
        mock_gpu_instance = mock_gpu_monitor.return_value
        mock_gpu_instance.start.assert_called_once()

        # Check that wandb metrics are defined with the step metric
        mock_wandb_instance = mock_wandb_logger.return_value
        mock_wandb_instance.define_metric.assert_called_once_with(
            "ray/*", step_metric="ray/ray_step"
        )

    @patch("nemo_rl.utils.logger.WandbLogger")
    @patch("nemo_rl.utils.logger.TensorboardLogger")
    def test_log_metrics_with_prefix_and_step_metric(
        self, mock_tb_logger, mock_wandb_logger, temp_dir
    ):
        """Test logging metrics with prefix and step_metric."""
        cfg = LoggerConfig(
            wandb_enabled=True,
            tensorboard_enabled=True,
            monitor_gpus=False,
            wandb=WandbConfig(project="test-project", name="test-run"),
            tensorboard=TensorboardConfig(log_dir="test_logs"),
            log_dir=temp_dir,
        )
        logger = Logger(cfg)

        # Create mock logger instances
        mock_wandb_instance = mock_wandb_logger.return_value
        mock_tb_instance = mock_tb_logger.return_value

        # Create metrics with a step metric field
        metrics = {"loss": 0.5, "accuracy": 0.8, "iteration": 15}
        step = 10
        prefix = "train"
        step_metric = "iteration"

        # Log metrics with prefix and step_metric
        logger.log_metrics(metrics, step, prefix=prefix, step_metric=step_metric)

        # Check that log_metrics was called on both loggers with correct parameters
        mock_wandb_instance.log_metrics.assert_called_once_with(
            metrics, step, prefix, step_metric, False
        )
        mock_tb_instance.log_metrics.assert_called_once_with(
            metrics, step, prefix, step_metric, False
        )

    @patch("nemo_rl.utils.logger.WandbLogger")
    @patch("nemo_rl.utils.logger.TensorboardLogger")
    def test_log_plot_token_mult_prob_error(
        self, mock_tb_logger, mock_wandb_logger, temp_dir
    ):
        """Test logging token probability error plots."""
        cfg = LoggerConfig(
            wandb_enabled=True,
            tensorboard_enabled=True,
            monitor_gpus=False,
            wandb=WandbConfig(project="test-project", name="test-run"),
            tensorboard=TensorboardConfig(log_dir="test_logs"),
            log_dir=temp_dir,
        )
        logger = Logger(cfg)

        # Create mock logger instances
        mock_wandb_instance = mock_wandb_logger.return_value
        mock_tb_instance = mock_tb_logger.return_value

        # Create sample data
        data = {
            "token_mask": torch.ones((1, 10)),
            "sample_mask": torch.ones(1),
            "generation_logprobs": torch.randn((1, 10)),
            "prev_logprobs": torch.randn((1, 10)),
            "prompt_lengths": torch.tensor([2]),
            "full_lengths": torch.tensor([8]),
        }
        step = 10
        name = "test_plot"

        # Log the plot
        logger.log_plot_token_mult_prob_error(data, step, name)

        # Check that log_plot was called on both loggers
        mock_wandb_instance.log_plot.assert_called_once()
        mock_tb_instance.log_plot.assert_called_once()

        # Verify the plot was created with correct data
        wandb_call_args = mock_wandb_instance.log_plot.call_args[0]
        fig = wandb_call_args[0]
        ax = fig.axes[0]

        # Check plot elements
        assert len(ax.lines) == 5  # Three lines for data + two points for max errors
        assert ax.get_xlabel() == "Token Position (starting from prompt end)"
        assert ax.get_ylabel() == "Log Probability/Difference"
        assert ax.get_legend() is not None  # Legend should exist

        # Verify the legend labels
        legend_texts = [text.get_text() for text in ax.get_legend().get_texts()]
        assert any("Max abs error" in text for text in legend_texts)
        assert any("Max rel error (prob)" in text for text in legend_texts)

    @patch("nemo_rl.utils.logger.WandbLogger")
    @patch("nemo_rl.utils.logger.TensorboardLogger")
    @patch("nemo_rl.utils.logger.MLflowLogger")
    def test_init_mlflow_only(
        self, mock_mlflow_logger, mock_tb_logger, mock_wandb_logger, temp_dir
    ):
        """Test initialization with only MLflowLogger enabled."""
        cfg = LoggerConfig(
            mlflow_enabled=True,
            monitor_gpus=False,
            mlflow=MLflowConfig(experiment_name="test-experiment", run_name="test-run"),
            log_dir=temp_dir,
        )
        logger = Logger(cfg)

        assert len(logger.loggers) == 1
        mock_wandb_logger.assert_not_called()
        mock_tb_logger.assert_not_called()
        mock_mlflow_logger.assert_called_once()

    @patch("nemo_rl.utils.logger.WandbLogger")
    @patch("nemo_rl.utils.logger.TensorboardLogger")
    @patch("nemo_rl.utils.logger.MLflowLogger")
    @patch("nemo_rl.utils.logger.SwanlabLogger")
    def test_init_all_loggers(
        self,
        mock_swanlab_logger,
        mock_mlflow_logger,
        mock_tb_logger,
        mock_wandb_logger,
        temp_dir,
    ):
        """Test initialization with all loggers enabled."""
        cfg = LoggerConfig(
            wandb_enabled=True,
            tensorboard_enabled=True,
            mlflow_enabled=True,
            swanlab_enabled=True,
            monitor_gpus=False,
            wandb=WandbConfig(project="test-project", name="test-run"),
            swanlab=SwanlabConfig(project="test-project", name="test-run"),
            tensorboard=TensorboardConfig(log_dir="test_logs"),
            mlflow=MLflowConfig(experiment_name="test-experiment", run_name="test-run"),
            log_dir=temp_dir,
        )
        logger = Logger(cfg)

        assert len(logger.loggers) == 4
        mock_wandb_logger.assert_called_once()
        mock_tb_logger.assert_called_once()
        mock_mlflow_logger.assert_called_once()
        mock_swanlab_logger.assert_called_once()

    @patch("nemo_rl.utils.logger.WandbLogger")
    @patch("nemo_rl.utils.logger.TensorboardLogger")
    @patch("nemo_rl.utils.logger.MLflowLogger")
    @patch("nemo_rl.utils.logger.SwanlabLogger")
    def test_log_metrics_with_mlflow(
        self,
        mock_swanlab_logger,
        mock_mlflow_logger,
        mock_tb_logger,
        mock_wandb_logger,
        temp_dir,
    ):
        """Test logging metrics to all enabled loggers including MLflow."""
        cfg = LoggerConfig(
            wandb_enabled=True,
            swanlab_enabled=True,
            tensorboard_enabled=True,
            mlflow_enabled=True,
            monitor_gpus=False,
            wandb=WandbConfig(project="test-project", name="test-run"),
            swanlab=SwanlabConfig(project="test-project", name="test-run"),
            tensorboard=TensorboardConfig(log_dir="test_logs"),
            mlflow=MLflowConfig(experiment_name="test-experiment", run_name="test-run"),
            log_dir=temp_dir,
        )
        logger = Logger(cfg)

        # Create mock logger instances
        mock_wandb_instance = mock_wandb_logger.return_value
        mock_tb_instance = mock_tb_logger.return_value
        mock_mlflow_instance = mock_mlflow_logger.return_value
        mock_swanlab_instance = mock_swanlab_logger.return_value

        metrics = {"loss": 0.5, "accuracy": 0.8}
        step = 10
        logger.log_metrics(metrics, step)

        # Check that log_metrics was called on all loggers
        mock_wandb_instance.log_metrics.assert_called_once_with(
            metrics, step, "", None, False
        )
        mock_swanlab_instance.log_metrics.assert_called_once_with(
            metrics, step, "", None, False
        )
        mock_tb_instance.log_metrics.assert_called_once_with(
            metrics, step, "", None, False
        )
        mock_mlflow_instance.log_metrics.assert_called_once_with(
            metrics, step, "", None, False
        )

    @patch("nemo_rl.utils.logger.WandbLogger")
    @patch("nemo_rl.utils.logger.TensorboardLogger")
    @patch("nemo_rl.utils.logger.MLflowLogger")
    @patch("nemo_rl.utils.logger.SwanlabLogger")
    def test_log_hyperparams_with_mlflow(
        self,
        mock_swanlab_logger,
        mock_mlflow_logger,
        mock_tb_logger,
        mock_wandb_logger,
        temp_dir,
    ):
        """Test logging hyperparameters to all enabled loggers including MLflow."""
        cfg = LoggerConfig(
            wandb_enabled=True,
            swanlab_enabled=True,
            tensorboard_enabled=True,
            mlflow_enabled=True,
            monitor_gpus=False,
            wandb=WandbConfig(project="test-project", name="test-run"),
            swanlab=SwanlabConfig(project="test-project", name="test-run"),
            tensorboard=TensorboardConfig(log_dir="test_logs"),
            mlflow=MLflowConfig(experiment_name="test-experiment"),
            log_dir=temp_dir,
        )
        logger = Logger(cfg)

        # Create mock logger instances
        mock_wandb_instance = mock_wandb_logger.return_value
        mock_tb_instance = mock_tb_logger.return_value
        mock_mlflow_instance = mock_mlflow_logger.return_value
        mock_swanlab_instance = mock_swanlab_logger.return_value

        params = {"lr": 0.001, "batch_size": 32}
        logger.log_hyperparams(params)

        # Check that log_hyperparams was called on all loggers
        mock_wandb_instance.log_hyperparams.assert_called_once_with(params)
        mock_tb_instance.log_hyperparams.assert_called_once_with(params)
        mock_mlflow_instance.log_hyperparams.assert_called_once_with(params)
        mock_swanlab_instance.log_hyperparams.assert_called_once_with(params)

    def test_log_plot_per_worker_timeline_metrics_logs_expected_series(self):
        """Ensure per-worker and average plots are produced and logged."""
        logger = Logger.__new__(Logger)
        backend_logger = MagicMock()
        logger.loggers = [backend_logger]

        metrics = {
            0: [1, 2, 3],
            1: [2, 3, 4],
        }

        mock_fig_worker, mock_ax_worker = MagicMock(), MagicMock()
        mock_fig_avg, mock_ax_avg = MagicMock(), MagicMock()

        with (
            patch(
                "nemo_rl.utils.logger.plt.subplots",
                side_effect=[
                    (mock_fig_worker, mock_ax_worker),
                    (mock_fig_avg, mock_ax_avg),
                ],
            ) as mock_subplots,
            patch("nemo_rl.utils.logger.plt.close") as mock_close,
        ):
            logger.log_plot_per_worker_timeline_metrics(
                metrics,
                step=1,
                prefix="vllm",
                name="kv_cache",
                timeline_interval=0.5,
            )

        assert mock_subplots.call_count == 2
        expected_x = [0.0, 0.5, 1.0]
        mock_ax_worker.plot.assert_has_calls(
            [
                call(expected_x, [1.0, 2.0, 3.0], label="worker_0"),
                call(expected_x, [2.0, 3.0, 4.0], label="worker_1"),
            ],
            any_order=False,
        )

        avg_call = mock_ax_avg.plot.call_args_list[0]
        assert avg_call.args[0] == expected_x
        assert avg_call.args[1].tolist() == [1.5, 2.5, 3.5]
        assert avg_call.kwargs["label"] == "average"

        backend_logger.log_plot.assert_has_calls(
            [
                call(mock_fig_worker, 1, "vllm/per_worker_kv_cache"),
                call(mock_fig_avg, 1, "vllm/average_kv_cache"),
            ],
            any_order=False,
        )
        assert mock_close.call_args_list == [
            call(mock_fig_worker),
            call(mock_fig_avg),
        ]

    def test_log_plot_per_worker_timeline_metrics_requires_positive_interval(self):
        """timeline_interval must be positive."""
        logger = Logger.__new__(Logger)
        logger.loggers = [MagicMock()]

        with pytest.raises(ValueError):
            logger.log_plot_per_worker_timeline_metrics(
                metrics={0: [1, 2]},
                step=1,
                prefix="train",
                name="pending",
                timeline_interval=0.0,
            )

    def test_log_plot_per_worker_timeline_metrics_skips_when_no_data(self):
        """No plots should be produced when metrics are empty."""
        logger = Logger.__new__(Logger)
        backend_logger = MagicMock()
        logger.loggers = [backend_logger]

        with patch("nemo_rl.utils.logger.plt.subplots") as mock_subplots:
            logger.log_plot_per_worker_timeline_metrics(
                metrics={},
                step=1,
                prefix="train",
                name="pending",
                timeline_interval=1.0,
            )

        mock_subplots.assert_not_called()
        backend_logger.log_plot.assert_not_called()


class TestLogContainerInitTiming:
    def test_warns_when_job_start_unset(self, monkeypatch, caplog, capsys):
        monkeypatch.delenv("NRL_JOB_START_EPOCH", raising=False)
        with caplog.at_level(logging.WARNING):
            log_container_init_timing()
        assert "NRL_JOB_START_EPOCH not set" in caplog.text
        assert "CONTAINER INIT TIMING" not in capsys.readouterr().out

    def test_prints_total_only(self, monkeypatch, capsys):
        monkeypatch.delenv("SLURM_JOB_START_TIME", raising=False)
        monkeypatch.delenv("NRL_RAY_READY_EPOCH", raising=False)
        monkeypatch.setenv("NRL_JOB_START_EPOCH", "1.0")
        log_container_init_timing()
        out = capsys.readouterr().out
        assert "CONTAINER INIT TIMING" in out and "total:" in out
        assert "slurm_prologue" not in out and "cluster_startup" not in out

    def test_prints_full_breakdown(self, monkeypatch, capsys):
        monkeypatch.setenv("SLURM_JOB_START_TIME", "1.0")
        monkeypatch.setenv("NRL_JOB_START_EPOCH", "2.0")
        monkeypatch.setenv("NRL_RAY_READY_EPOCH", "3.0")
        log_container_init_timing()
        out = capsys.readouterr().out
        assert "slurm_prologue: 1.0s" in out
        assert "cluster_startup (orchestrator+container+ray): 1.0s" in out
        assert "driver_startup (launch+python+imports):" in out
        assert "total:" in out


def test_print_message_log_samples(capsys):
    """Test that print_message_log_samples displays full content correctly."""
    # Test message with full content (verifies our bug fix)
    message_logs = [
        [
            {"role": "user", "content": "What is 2+2?"},
            {"role": "assistant", "content": "2+2 = 4"},
        ]
    ]
    rewards = [1.0]

    print_message_log_samples(message_logs, rewards, num_samples=1, step=0)

    captured = capsys.readouterr()
    # Verify content is displayed properly
    assert "What is 2+2?" in captured.out
    assert "2+2 = 4" in captured.out
    assert "Sample 1 | Reward: 1.0000" in captured.out


@pytest.mark.parametrize("all_excluded", [False, True])
def test_filtered_plot_ignores_unsupported_and_masked_rows(all_excluded):
    logger = object.__new__(Logger)
    logger.gpu_monitor = None
    logger.log_plot = MagicMock()
    data = {
        "token_mask": torch.ones(3, 3),
        "sample_mask": torch.tensor([1, 1, 0]),
        "generation_logprobs": torch.zeros(3, 3),
        "prev_logprobs": torch.tensor(
            [[0.0, -torch.inf, -torch.inf], [0.0, -1.0, -2.0], [0.0, -99.0, -99.0]]
        ),
        "prompt_lengths": torch.ones(3, dtype=torch.long),
        "full_lengths": torch.full((3,), 3),
    }
    if all_excluded:
        data["sample_mask"][1] = 0
    logger.log_plot_token_mult_prob_error(data, 1, "support", filtering_on=True)
    if all_excluded:
        logger.log_plot.assert_not_called()
    else:
        logger.log_plot.assert_called_once()
        figure = logger.log_plot.call_args.args[0]
        assert list(figure.axes[0].lines[1].get_ydata()) == [-1.0, -2.0]


def test_legacy_train_dump_serializes_unsupported_logprobs_as_null(tmp_path):
    import json

    logger = object.__new__(Logger)
    logger.gpu_monitor = None
    logger.base_log_dir = str(tmp_path)
    values = torch.tensor([[0.0, -torch.inf]])
    logger.log_batched_dict_as_jsonl({"prev_logprobs": values}, "train.jsonl")

    def reject_nonfinite(value):
        raise AssertionError(value)

    row = json.loads(
        (tmp_path / "train.jsonl").read_text(), parse_constant=reject_nonfinite
    )
    assert row["prev_logprobs"] == [[0.0, None]]
    assert torch.isneginf(values[0, 1])
