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
import threading
import time
from concurrent.futures import Future
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pytest
import torch
import yaml

import nemo_rl.utils.checkpoint as checkpoint_module
from nemo_rl.utils.checkpoint import (
    CheckpointingConfig,
    CheckpointManager,
    PublishedCheckpoint,
)


@pytest.fixture
def checkpoint_dir(tmp_path):
    return tmp_path.resolve() / "checkpoints"


@pytest.fixture
def checkpoint_config(checkpoint_dir):
    return CheckpointingConfig(
        enabled=True,
        checkpoint_dir=checkpoint_dir,
        metric_name="loss",
        higher_is_better=False,
        save_period=1,
        keep_top_k=3,
        save_optimizer=True,
    )


@pytest.fixture
def checkpoint_manager(checkpoint_config):
    return CheckpointManager(checkpoint_config)


def test_checkpoint_manager_rejects_top_level_automodel_fields(checkpoint_config):
    legacy_fields = {
        "model_save_format": "torch_save",
        "save_consolidated": True,
        "single_rank_consolidation": False,
        "consolidation_timeout_minutes": 30,
        "model_cache_dir": "/tmp/model-cache",
        "model_repo_id": "org/model",
        "is_peft": False,
        "peft_config": None,
        "is_async": True,
    }
    with pytest.raises(ValueError) as error:
        # Legacy keys arrive through extra="allow" on the validated model.
        CheckpointManager(
            CheckpointingConfig(**checkpoint_config.model_dump(), **legacy_fields)
        )

    for field in legacy_fields:
        assert field in str(error.value)


def test_init_tmp_checkpoint(checkpoint_manager, checkpoint_dir):
    # Test creating a new checkpoint
    step = 1
    training_info = {"loss": 0.5, "tensor": torch.tensor(0.5), "numpy": np.array(0.5)}
    run_config = MagicMock()
    expected_config = {"model": "test"}
    run_config.model_dump.return_value = expected_config

    save_dir = checkpoint_manager.init_tmp_checkpoint(step, training_info, run_config)

    # Check if directory was created
    assert save_dir.exists()
    assert save_dir.name.startswith("tmp_step_")

    # Check if training metadata was saved correctly
    with open(save_dir / "training_info.json", "r") as f:
        saved_metadata = json.load(f)
        assert saved_metadata["loss"] == 0.5
        assert isinstance(saved_metadata["tensor"], (int, float))
        assert isinstance(saved_metadata["numpy"], (int, float))

    # Check if config was saved
    with open(save_dir / "config.yaml", "r") as f:
        saved_config = yaml.safe_load(f)
        assert saved_config == expected_config
    run_config.model_dump.assert_called_once_with(mode="json")


def test_finalize_checkpoint(checkpoint_manager, checkpoint_dir):
    # Create a temporary checkpoint
    step = 1
    training_info = {"loss": 0.5}
    tmp_dir = checkpoint_manager.init_tmp_checkpoint(step, training_info)

    # Complete the checkpoint
    checkpoint_manager.finalize_checkpoint(tmp_dir)

    # Check if temporary directory was renamed correctly
    assert not tmp_dir.exists()
    assert (checkpoint_dir / f"step_{step}").exists()


def test_remove_old_checkpoints(checkpoint_manager, checkpoint_dir):
    # Create multiple checkpoints with different loss values
    steps = [1, 2, 3, 4, 5, 6]
    losses = [0.5, 0.3, 0.7, 0.2, 0.4, 0.8]

    for step, loss in zip(steps, losses):
        training_info = {"loss": loss}
        tmp_dir = checkpoint_manager.init_tmp_checkpoint(step, training_info)
        checkpoint_manager.finalize_checkpoint(tmp_dir)

    # Check if only top-k checkpoints are kept
    remaining_dirs = list(checkpoint_dir.glob("step_*"))
    assert (
        len(remaining_dirs) == checkpoint_manager.keep_top_k + 1
    )  # +1 because we exclude the latest

    # Verify the remaining checkpoints are the ones with lowest loss
    remaining_losses = []
    for dir_path in remaining_dirs:
        with open(dir_path / "training_info.json", "r") as f:
            metadata = json.load(f)
            remaining_losses.append(metadata["loss"])

    assert sorted(remaining_losses) == sorted(losses)[
        : checkpoint_manager.keep_top_k
    ] + [0.8]  # exclude latest


def test_remove_old_checkpoints_topk_bias_recent_if_equal(
    checkpoint_manager, checkpoint_dir
):
    # Create multiple checkpoints with the same loss value
    # Create multiple checkpoints with the same loss value
    steps = [1, 2, 3, 4, 10, 12]
    losses = [0.5, 0.5, 0.5, 0.5, 0.5, 0.5]  # All checkpoints have the same loss

    for step, loss in zip(steps, losses):
        training_info = {"loss": loss}
        tmp_dir = checkpoint_manager.init_tmp_checkpoint(step, training_info)
        checkpoint_manager.finalize_checkpoint(tmp_dir)

    # Check if only top-k checkpoints are kept
    remaining_dirs = list(checkpoint_dir.glob("step_*"))
    assert (
        len(remaining_dirs) == checkpoint_manager.keep_top_k
    )  # +1 because we exclude the latest

    # When all losses are equal, the most recent checkpoints should be kept
    # (excluding the latest which is always kept)
    remaining_steps = []
    for dir_path in remaining_dirs:
        step_num = int(dir_path.name.split("_")[1])
        remaining_steps.append(step_num)

    # Should keep the most recent checkpoints (highest step numbers)
    expected_steps = sorted(steps)[-checkpoint_manager.keep_top_k :]
    assert sorted(remaining_steps) == sorted(expected_steps)


def test_remove_old_checkpoints_topk_some_missing_val_metric(
    checkpoint_manager, checkpoint_dir
):
    # Create checkpoints where some have validation metrics and others don't
    steps = [1, 2, 3, 4, 10, 11, 12]
    # Some checkpoints have loss metrics, others don't have any validation metrics
    training_infos = [
        {"loss": 0.5},  # step 1 - has loss
        {"loss": 0.3},  # step 2 - has loss
        {"other_metric": 0.8},  # step 3 - missing loss metric
        {"loss": 0.2},  # step 4 - has loss
        {},  # step 10 - missing loss metric
        {"loss": 1.0},  # has loss but not in top-k
        {},  # step 12 - missing loss (latest)
    ]

    for step, training_info in zip(steps, training_infos):
        tmp_dir = checkpoint_manager.init_tmp_checkpoint(step, training_info)
        checkpoint_manager.finalize_checkpoint(tmp_dir)

    # Check if only top-k checkpoints are kept
    remaining_dirs = list(checkpoint_dir.glob("step_*"))
    assert (
        len(remaining_dirs) == checkpoint_manager.keep_top_k + 1
    )  # +1 because we exclude the latest

    # Checkpoints with missing validation metrics should be treated as having the worst possible value
    # Since higher_is_better=False, missing metrics get float("inf") which is worst
    # So checkpoints with actual loss values should be preferred over those without
    remaining_steps = []
    for dir_path in remaining_dirs:
        step_num = int(dir_path.name.split("_")[1])
        remaining_steps.append(step_num)

    # Should keep checkpoints with actual loss values (steps 1, 2, 4, 12)
    # and exclude those without loss metrics (steps 3, 10)
    # The latest checkpoint (step 12) is always kept
    expected_steps = [1, 2, 4, 12]  # Steps with loss metrics, plus latest
    assert sorted(remaining_steps) == sorted(expected_steps)


def test_remove_old_checkpoints_topk_most_missing_val_metric(
    checkpoint_manager, checkpoint_dir
):
    # Create checkpoints where some have validation metrics and others don't
    steps = [1, 2, 3, 4, 10, 12]
    # Some checkpoints have loss metrics, others don't have any validation metrics
    training_infos = [
        {"loss": 0.2},  # step 1 - has loss
        {},  # step 2 - has loss
        {"other_metric": 0.8},  # step 3 - missing loss metric
        {},  # step 4 - has loss
        {},  # step 10 - missing loss metric
        {},  # step 12 - missing loss (latest)
    ]

    for step, training_info in zip(steps, training_infos):
        tmp_dir = checkpoint_manager.init_tmp_checkpoint(step, training_info)
        checkpoint_manager.finalize_checkpoint(tmp_dir)

    # Check if only top-k checkpoints are kept
    remaining_dirs = list(checkpoint_dir.glob("step_*"))
    assert len(remaining_dirs) == checkpoint_manager.keep_top_k

    # Checkpoints with missing validation metrics should be treated as having the worst possible value
    # Since higher_is_better=False, missing metrics get float("inf") which is worst
    # So checkpoints with actual loss values should be preferred over those without
    remaining_steps = []
    for dir_path in remaining_dirs:
        step_num = int(dir_path.name.split("_")[1])
        remaining_steps.append(step_num)

    # Should keep checkpoints with actual loss values (step 1)
    # followed by the most recent steps
    # The latest checkpoint (step 12) is always kept
    expected_steps = [1, 10, 12]  # Steps with loss metrics, plus latest
    assert sorted(remaining_steps) == sorted(expected_steps)


def test_get_best_checkpoint_path(checkpoint_manager, checkpoint_dir):
    # Create multiple checkpoints with different loss values
    steps = [1, 2, 3]
    losses = [0.5, 0.3, 0.7]

    for step, loss in zip(steps, losses):
        training_info = {"loss": loss}
        tmp_dir = checkpoint_manager.init_tmp_checkpoint(step, training_info)
        checkpoint_manager.finalize_checkpoint(tmp_dir)

    # Get best checkpoint path
    best_path = checkpoint_manager.get_best_checkpoint_path()

    # Verify it's the checkpoint with lowest loss
    with open(Path(best_path) / "training_info.json", "r") as f:
        metadata = json.load(f)
        assert metadata["loss"] == min(losses)


def test_get_best_checkpoint_path_bias_recent_if_equal(
    checkpoint_manager, checkpoint_dir, monkeypatch
):
    # Checkpoints that tie for the best (lowest) metric value at different steps.
    # The most recent tied checkpoint should be returned, matching the tie-breaking
    # used by remove_old_checkpoints (which keeps the more recent one on ties).
    steps = [1, 5, 10]
    losses = [0.2, 0.5, 0.2]  # steps 1 and 10 tie for the best (lowest) loss

    for step, loss in zip(steps, losses):
        training_info = {"loss": loss}
        tmp_dir = checkpoint_manager.init_tmp_checkpoint(step, training_info)
        checkpoint_manager.finalize_checkpoint(tmp_dir)

    # Force the checkpoint history into the adversarial (older-first) order so the
    # test fails deterministically without the recency tie-break, regardless of the
    # underlying filesystem's glob ordering.
    import glob

    orig_glob = glob.glob
    monkeypatch.setattr(
        glob,
        "glob",
        lambda pattern: sorted(
            orig_glob(pattern), key=lambda p: int(Path(p).name.split("_")[1])
        ),
    )

    best_path = checkpoint_manager.get_best_checkpoint_path()
    # Among the tied-best checkpoints (steps 1 and 10), the most recent (step 10) wins.
    assert Path(best_path).name == "step_10"


@pytest.mark.parametrize(
    "higher_is_better,values,expected_best,expected_remaining",
    [
        # Step 2 diverged to NaN and step 3 holds the best real value. Without NaN
        # handling the sort leaves step 1 first and step 2 second, so step 3 is deleted.
        (False, [0.3, float("nan"), 0.1, 0.5, 0.7], 3, [1, 3, 5]),
        (True, [0.1, float("nan"), 0.7, 0.5, 0.3], 3, [3, 4, 5]),
    ],
)
def test_nan_metric_ranks_worst(
    tmp_path, monkeypatch, higher_is_better, values, expected_best, expected_remaining
):
    # A diverged run writes NaN into training_info.json and json.load reads it back
    # as float("nan"). NaN must not take a top-k slot or win get_best_checkpoint_path.
    checkpoint_dir = tmp_path.resolve() / "checkpoints"
    config = {
        "enabled": True,
        "checkpoint_dir": checkpoint_dir,
        "metric_name": "val:loss",
        "higher_is_better": higher_is_better,
        "save_period": 1,
        "keep_top_k": None,  # save everything first, prune explicitly below
        "save_optimizer": True,
    }
    saver = CheckpointManager(config)
    steps = [1, 2, 3, 4, 5]
    for step, value in zip(steps, values):
        tmp_dir = saver.init_tmp_checkpoint(step, {"val:loss": value})
        saver.finalize_checkpoint(tmp_dir)

    # Pin the checkpoint history to step order so the result does not depend on
    # the filesystem's glob ordering.
    orig_glob = checkpoint_module.glob.glob
    monkeypatch.setattr(
        checkpoint_module.glob,
        "glob",
        lambda pattern: sorted(
            orig_glob(pattern), key=lambda p: int(Path(p).name.split("_")[1])
        ),
    )

    manager = CheckpointManager({**config, "keep_top_k": 2})

    with pytest.warns(
        UserWarning, match=r"Ignoring 1 checkpoint\(s\) at step\(s\) \[2\]"
    ):
        best_path = manager.get_best_checkpoint_path()
    assert Path(best_path).name == f"step_{expected_best}"

    manager.remove_old_checkpoints()
    remaining_steps = sorted(
        int(p.name.split("_")[1]) for p in checkpoint_dir.glob("step_*")
    )
    # The two best real values plus the latest step, which is always kept.
    assert remaining_steps == expected_remaining


def test_get_latest_checkpoint_path(checkpoint_manager, checkpoint_dir):
    # Create multiple checkpoints
    steps = [1, 2, 3]

    for step in steps:
        training_info = {"loss": 0.5}
        tmp_dir = checkpoint_manager.init_tmp_checkpoint(step, training_info)
        checkpoint_manager.finalize_checkpoint(tmp_dir)

    # Get latest checkpoint path
    latest_path = checkpoint_manager.get_latest_checkpoint_path()

    # Verify it's the checkpoint with highest step number
    assert Path(latest_path).name == f"step_{max(steps)}"


def test_get_latest_checkpoint_path_with_suffixes(checkpoint_manager, checkpoint_dir):
    """Test that having step_*-hf dirs alongside step_* checkpoints doesn't crash."""
    # Create a checkpoint
    step = 1
    training_info = {"loss": 0.5}
    tmp_dir = checkpoint_manager.init_tmp_checkpoint(step, training_info)
    checkpoint_manager.finalize_checkpoint(tmp_dir)

    # Create pseudo-converted checkpoint folder
    (checkpoint_dir / "step_1-hf").mkdir()

    # Get latest checkpoint path
    latest_path = checkpoint_manager.get_latest_checkpoint_path()

    # Verify the -hf suffix didn't affect the get_latest_checkpoint func
    assert Path(latest_path).name == "step_1"


def test_load_training_metadata(checkpoint_manager, checkpoint_dir):
    # Create a checkpoint
    step = 1
    training_info = {"loss": 0.5}
    tmp_dir = checkpoint_manager.init_tmp_checkpoint(step, training_info)
    checkpoint_manager.finalize_checkpoint(tmp_dir)

    # Load training metadata
    metadata = checkpoint_manager.load_training_info(checkpoint_dir / f"step_{step}")

    # Verify metadata was loaded correctly
    assert metadata == training_info


def test_checkpoint_without_keep_top_k(tmp_path):
    # Test checkpoint manager without keep_top_k
    config = CheckpointingConfig(
        enabled=True,
        checkpoint_dir=str((tmp_path.resolve() / "checkpoints")),
        metric_name="loss",
        higher_is_better=False,
        save_period=1,
        keep_top_k=None,
        save_optimizer=True,
    )
    manager = CheckpointManager(config)

    # Create multiple checkpoints
    steps = [1, 2, 3]
    for step in steps:
        training_info = {"loss": 0.5}
        tmp_dir = manager.init_tmp_checkpoint(step, training_info)
        manager.finalize_checkpoint(tmp_dir)

    # Verify all checkpoints are kept
    remaining_dirs = list(Path(tmp_path.resolve() / "checkpoints").glob("step_*"))
    assert len(remaining_dirs) == len(steps)


def test_load_checkpoint_empty_dir(checkpoint_manager, checkpoint_dir):
    """Test that loading from an empty checkpoint directory returns None."""
    # Get latest checkpoint path from empty directory
    latest_path = checkpoint_manager.get_latest_checkpoint_path()
    assert latest_path is None

    # Load training metadata from None path
    metadata = checkpoint_manager.load_training_info(None)
    assert metadata is None


def test_get_latest_checkpoint_path_across_digits(checkpoint_manager, checkpoint_dir):
    """Test that getting latest checkpoint works correctly when crossing digit boundaries.
    This ensures we're doing numerical comparison rather than string comparison,
    as string comparison would incorrectly order step_9 > step_10.
    """
    # Create checkpoints with steps that cross digit boundary
    steps = [8, 9, 10, 11]

    for step in steps:
        training_info = {"loss": 0.5}
        tmp_dir = checkpoint_manager.init_tmp_checkpoint(step, training_info)
        checkpoint_manager.finalize_checkpoint(tmp_dir)

    # Get latest checkpoint path
    latest_path = checkpoint_manager.get_latest_checkpoint_path()

    # Verify it's the checkpoint with highest numerical step (11)
    assert Path(latest_path).name == f"step_{max(steps)}"

    # Double check that all checkpoints exist and are properly ordered
    all_checkpoints = sorted(
        [d for d in Path(checkpoint_dir).glob("step_*")],
        key=lambda x: int(x.name.split("_")[1]),
    )
    assert len(all_checkpoints) == checkpoint_manager.keep_top_k
    assert all_checkpoints[-1].name == f"step_{max(steps)}"


def test_save_optimizer_flag_initialization(checkpoint_config):
    # Test that save_optimizer defaults to True
    manager = CheckpointManager(checkpoint_config)
    assert manager.save_optimizer is True

    # Test that save_optimizer respects explicit False
    checkpoint_config.save_optimizer = False
    manager = CheckpointManager(checkpoint_config)
    assert manager.save_optimizer is False


@pytest.mark.parametrize("model_component", ["policy", "value"])
@pytest.mark.parametrize("common_state_marker", ["common.pt", "metadata.json"])
def test_get_resume_paths_detects_megatron_optimizer(
    checkpoint_dir, monkeypatch, model_component, common_state_marker
):
    checkpoint_path = checkpoint_dir / "step_1"
    iteration_dir = checkpoint_path / model_component / "weights" / "iter_0000000"
    iteration_dir.mkdir(parents=True)
    (iteration_dir / common_state_marker).touch()
    load_common_state = MagicMock(return_value={"optimizer": {}})
    monkeypatch.setattr(
        checkpoint_module, "_load_megatron_common_state_dict", load_common_state
    )

    weights_path, optimizer_path = CheckpointManager.get_resume_paths(
        checkpoint_path,
        model_component=model_component,
    )

    assert weights_path == checkpoint_path / model_component / "weights"
    assert optimizer_path == checkpoint_path / model_component / "optimizer"
    load_common_state.assert_called_once_with(iteration_dir)


@pytest.mark.parametrize("model_component", ["policy", "value"])
def test_get_resume_paths_missing_optimizer(
    checkpoint_manager, checkpoint_dir, model_component
):
    # Create a checkpoint
    step = 1
    training_info = {"loss": 0.5}
    tmp_dir = checkpoint_manager.init_tmp_checkpoint(step, training_info)
    checkpoint_manager.finalize_checkpoint(tmp_dir)

    # Create checkpoint structure with weights but no optimizer (simulates save_optimizer=False)
    checkpoint_path = checkpoint_dir / f"step_{step}"
    expected_weights_path = checkpoint_path / model_component / "weights"
    expected_weights_path.mkdir(parents=True)

    # Get resume paths
    with pytest.warns(UserWarning, match="Optimizer state not found"):
        weights_path, optimizer_path = checkpoint_manager.get_resume_paths(
            checkpoint_path,
            model_component=model_component,
        )

    # Verify weights path is returned but optimizer path is None
    assert weights_path == expected_weights_path
    assert optimizer_path is None


@pytest.mark.parametrize("model_component", ["policy", "value"])
def test_get_resume_paths_separate_optimizer(checkpoint_dir, model_component):
    """Automodel checkpoints use a physical optimizer directory."""
    checkpoint_path = checkpoint_dir / "step_1"
    expected_weights_path = checkpoint_path / model_component / "weights"
    expected_optimizer_path = checkpoint_path / model_component / "optimizer"
    expected_weights_path.mkdir(parents=True)
    expected_optimizer_path.mkdir()

    weights_path, optimizer_path = CheckpointManager.get_resume_paths(
        checkpoint_path,
        model_component=model_component,
    )

    assert weights_path == expected_weights_path
    assert optimizer_path == expected_optimizer_path


def test_get_resume_paths_defaults_to_policy(checkpoint_dir):
    """Existing one-argument callers continue to resolve the policy subtree."""
    checkpoint_path = checkpoint_dir / "step_1"
    expected_weights_path = checkpoint_path / "policy" / "weights"
    expected_optimizer_path = checkpoint_path / "policy" / "optimizer"
    expected_weights_path.mkdir(parents=True)
    expected_optimizer_path.mkdir()

    weights_path, optimizer_path = CheckpointManager.get_resume_paths(checkpoint_path)

    assert weights_path == expected_weights_path
    assert optimizer_path == expected_optimizer_path


def test_get_resume_paths_warns_when_megatron_optimizer_missing(
    checkpoint_dir, monkeypatch
):
    checkpoint_path = checkpoint_dir / "step_1"
    iteration_dir = checkpoint_path / "policy" / "weights" / "iter_0000000"
    iteration_dir.mkdir(parents=True)
    (iteration_dir / "metadata.json").touch()
    monkeypatch.setattr(
        checkpoint_module,
        "_load_megatron_common_state_dict",
        MagicMock(return_value={"args": {}}),
    )
    monkeypatch.setattr(
        checkpoint_module,
        "_load_megatron_sharded_metadata_keys",
        MagicMock(return_value=set()),
    )

    with pytest.warns(UserWarning, match="Optimizer state not found"):
        weights_path, optimizer_path = CheckpointManager.get_resume_paths(
            checkpoint_path
        )

    assert weights_path == checkpoint_path / "policy" / "weights"
    assert optimizer_path is None


def test_get_resume_paths_prefers_automodel_optimizer(checkpoint_dir, monkeypatch):
    checkpoint_path = checkpoint_dir / "step_1"
    optimizer_path = checkpoint_path / "policy" / "optimizer"
    optimizer_path.mkdir(parents=True)
    iteration_dir = checkpoint_path / "policy" / "weights" / "iter_0000000"
    iteration_dir.mkdir(parents=True)
    (iteration_dir / "metadata.json").touch()
    load_common_state = MagicMock(side_effect=AssertionError("must not be called"))
    monkeypatch.setattr(
        checkpoint_module, "_load_megatron_common_state_dict", load_common_state
    )

    weights_path, returned_optimizer_path = CheckpointManager.get_resume_paths(
        checkpoint_path
    )

    assert weights_path == checkpoint_path / "policy" / "weights"
    assert returned_optimizer_path == optimizer_path
    load_common_state.assert_not_called()


@pytest.mark.parametrize(
    "load_error",
    [
        RuntimeError("Megatron-Core is required"),
        OSError("checkpoint is unreadable"),
    ],
)
def test_get_resume_paths_propagates_megatron_load_failure(
    checkpoint_dir, monkeypatch, load_error
):
    checkpoint_path = checkpoint_dir / "step_1"
    iteration_dir = checkpoint_path / "policy" / "weights" / "iter_0000000"
    iteration_dir.mkdir(parents=True)
    (iteration_dir / "metadata.json").touch()
    monkeypatch.setattr(
        checkpoint_module,
        "_load_megatron_common_state_dict",
        MagicMock(side_effect=load_error),
    )

    with pytest.raises(type(load_error), match=str(load_error)):
        CheckpointManager.get_resume_paths(checkpoint_path)


@pytest.mark.parametrize("model_component", ["policy", "value"])
def test_get_resume_paths_torch_dist_megatron_optimizer(
    checkpoint_dir, monkeypatch, model_component
):
    """Modern MCore manifests optimizer shards through torch_dist metadata."""
    checkpoint_path = checkpoint_dir / "step_1"
    expected_weights_path = checkpoint_path / model_component / "weights"
    iteration_path = expected_weights_path / "iter_0000000"
    iteration_path.mkdir(parents=True)
    (iteration_path / "metadata.json").touch()
    with open(iteration_path / "run_config.yaml", "w") as f:
        yaml.safe_dump({"checkpoint": {"save_optim": True}}, f)
    monkeypatch.setattr(
        checkpoint_module,
        "_load_megatron_common_state_dict",
        MagicMock(return_value={"args": {}}),
    )
    load_sharded_keys = MagicMock(
        return_value={
            "chained_1.optimizer.distributed.dp_group_idx_5.gbuf_idx_0."
            "dtype_(torch.bfloat16, torch.bfloat16)"
        }
    )
    monkeypatch.setattr(
        checkpoint_module,
        "_load_megatron_sharded_metadata_keys",
        load_sharded_keys,
    )

    expected_optimizer_path = checkpoint_path / model_component / "optimizer"
    assert not expected_optimizer_path.exists()
    assert not (iteration_path / "common.pt").exists()

    weights_path, optimizer_path = CheckpointManager.get_resume_paths(
        checkpoint_path,
        model_component=model_component,
    )

    assert weights_path == expected_weights_path
    assert optimizer_path == expected_optimizer_path
    load_sharded_keys.assert_called_once_with(iteration_path)


def test_get_resume_paths_ignores_save_optim_without_optimizer_shards(
    checkpoint_dir, monkeypatch
):
    """run_config records intent and must not masquerade as saved optimizer state."""
    checkpoint_path = checkpoint_dir / "step_1"
    weights_path = checkpoint_path / "policy" / "weights"
    iteration_path = weights_path / "iter_0000000"
    iteration_path.mkdir(parents=True)
    (iteration_path / "metadata.json").touch()
    with open(iteration_path / "run_config.yaml", "w") as f:
        yaml.safe_dump({"checkpoint": {"save_optim": True}}, f)
    monkeypatch.setattr(
        checkpoint_module,
        "_load_megatron_common_state_dict",
        MagicMock(return_value={"args": {}}),
    )
    monkeypatch.setattr(
        checkpoint_module,
        "_load_megatron_sharded_metadata_keys",
        MagicMock(return_value={"model.decoder.layers.weight"}),
    )

    with pytest.warns(UserWarning, match="Optimizer state not found"):
        returned_weights_path, optimizer_path = CheckpointManager.get_resume_paths(
            checkpoint_path
        )

    assert returned_weights_path == weights_path
    assert optimizer_path is None


def test_get_best_checkpoint_path_no_checkpoints(checkpoint_manager, checkpoint_dir):
    """Test that get_best_checkpoint_path returns None when no checkpoints exist."""
    result = checkpoint_manager.get_best_checkpoint_path()
    assert result is None


def test_get_best_checkpoint_path_some_missing_metric(tmp_path):
    """Test that get_best_checkpoint_path filters out checkpoints missing the metric and warns."""
    # Use keep_top_k=None to keep all checkpoints for this test
    config = CheckpointingConfig(
        enabled=True,
        checkpoint_dir=str((tmp_path.resolve() / "checkpoints")),
        metric_name="loss",
        higher_is_better=False,
        save_period=1,
        keep_top_k=None,
        save_optimizer=True,
    )
    manager = CheckpointManager(config)

    # Create checkpoints where some have the metric and others don't
    steps = [1, 2, 3, 4]
    training_infos = [
        {"loss": 0.5},  # step 1 - has loss
        {"other_metric": 0.8},  # step 2 - missing loss
        {"loss": 0.3},  # step 3 - has loss (best)
        {},  # step 4 - missing loss
    ]

    for step, training_info in zip(steps, training_infos):
        tmp_dir = manager.init_tmp_checkpoint(step, training_info)
        manager.finalize_checkpoint(tmp_dir)

    # Should warn about missing metrics but still return the best checkpoint
    import warnings

    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        best_path = manager.get_best_checkpoint_path()

        # Should have warned about 2 checkpoints missing the metric
        assert len(w) == 1
        assert "Ignoring 2 checkpoint(s)" in str(w[0].message)
        assert "val_at_end" in str(w[0].message)

    # Should return the checkpoint with the best (lowest) loss
    with open(Path(best_path) / "training_info.json", "r") as f:
        metadata = json.load(f)
        assert metadata["loss"] == 0.3  # step 3 has the best loss


def test_get_best_checkpoint_path_all_missing_metric(tmp_path):
    """Test that get_best_checkpoint_path returns latest checkpoint when all are missing the metric."""
    # Use keep_top_k=None to keep all checkpoints for this test
    config = CheckpointingConfig(
        enabled=True,
        checkpoint_dir=str((tmp_path.resolve() / "checkpoints")),
        metric_name="loss",
        higher_is_better=False,
        save_period=1,
        keep_top_k=None,
        save_optimizer=True,
    )
    manager = CheckpointManager(config)

    # Create checkpoints where none have the required metric
    steps = [1, 2, 3]
    training_infos = [
        {"other_metric": 0.5},  # step 1 - missing loss
        {},  # step 2 - missing loss
        {"different_metric": 0.3},  # step 3 - missing loss
    ]

    for step, training_info in zip(steps, training_infos):
        tmp_dir = manager.init_tmp_checkpoint(step, training_info)
        manager.finalize_checkpoint(tmp_dir)

    # Should warn and return latest checkpoint when no checkpoints have the metric
    import warnings

    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        best_path = manager.get_best_checkpoint_path()

        # Should have warned twice: once about ignoring all checkpoints, once about returning latest
        assert len(w) == 2
        assert "Ignoring 3 checkpoint(s)" in str(w[0].message)
        assert "No checkpoints contain metric 'loss'" in str(w[1].message)
        assert "Returning latest checkpoint" in str(w[1].message)
        assert "val_at_end" in str(w[1].message)

    # Should return the latest checkpoint (step 3)
    assert Path(best_path).name == "step_3"


def test_get_best_checkpoint_path_higher_is_better(tmp_path):
    """Test get_best_checkpoint_path with higher_is_better=True."""
    config = CheckpointingConfig(
        enabled=True,
        checkpoint_dir=str((tmp_path.resolve() / "checkpoints")),
        metric_name="accuracy",
        higher_is_better=True,
        save_period=1,
        keep_top_k=None,
        save_optimizer=True,
    )
    manager = CheckpointManager(config)

    # Create checkpoints with different accuracy values
    steps = [1, 2, 3]
    accuracies = [0.7, 0.9, 0.8]  # step 2 has the best accuracy

    for step, acc in zip(steps, accuracies):
        training_info = {"accuracy": acc}
        tmp_dir = manager.init_tmp_checkpoint(step, training_info)
        manager.finalize_checkpoint(tmp_dir)

    # Get best checkpoint path
    best_path = manager.get_best_checkpoint_path()

    # Verify it's the checkpoint with highest accuracy
    with open(Path(best_path) / "training_info.json", "r") as f:
        metadata = json.load(f)
        assert metadata["accuracy"] == 0.9  # step 2


@pytest.fixture
def async_checkpoint_config(checkpoint_dir):
    return CheckpointingConfig(
        enabled=True,
        checkpoint_dir=checkpoint_dir,
        metric_name=None,
        higher_is_better=False,
        save_period=1,
        keep_top_k=None,
        save_optimizer=True,
    )


@pytest.fixture
def async_manager(async_checkpoint_config):
    mgr = CheckpointManager(async_checkpoint_config)
    yield mgr
    mgr.shutdown()


class TestBeginFinalization:
    """Tests for CheckpointManager.begin_finalization()."""

    def test_basic_rename(self, async_manager, checkpoint_dir):
        """begin_finalization with no wait_fn renames immediately."""
        tmp = async_manager.init_tmp_checkpoint(1, {"loss": 0.1})
        async_manager.begin_finalization(tmp, wait_fn=None)
        async_manager.finalize_pending()

        assert not Path(tmp).exists()
        assert (checkpoint_dir / "step_1").exists()

    def test_wait_fn_called_before_rename(self, async_manager, checkpoint_dir):
        """wait_fn is called and completes before the rename happens."""
        call_order = []

        def mock_wait():
            call_order.append("wait_start")
            time.sleep(0.05)
            call_order.append("wait_end")

        tmp = async_manager.init_tmp_checkpoint(1, {"loss": 0.1})
        async_manager.begin_finalization(tmp, wait_fn=mock_wait)
        async_manager.finalize_pending()

        assert call_order == ["wait_start", "wait_end"]
        assert (checkpoint_dir / "step_1").exists()

    def test_begin_blocks_if_previous_pending(self, async_manager, checkpoint_dir):
        """Second begin_finalization blocks until first completes."""
        barrier = threading.Event()

        def slow_wait():
            barrier.wait(timeout=5)

        tmp1 = async_manager.init_tmp_checkpoint(1, {"loss": 0.1})
        async_manager.begin_finalization(tmp1, wait_fn=slow_wait)

        tmp2 = async_manager.init_tmp_checkpoint(2, {"loss": 0.2})
        barrier.set()
        async_manager.begin_finalization(tmp2, wait_fn=None)
        async_manager.finalize_pending()

        assert (checkpoint_dir / "step_1").exists()
        assert (checkpoint_dir / "step_2").exists()

    def test_sync_finalize_still_works(self, async_manager, checkpoint_dir):
        """Original synchronous finalize_checkpoint API still works."""
        tmp = async_manager.init_tmp_checkpoint(1, {"loss": 0.1})
        async_manager.finalize_checkpoint(tmp)

        assert (checkpoint_dir / "step_1").exists()
        assert not Path(tmp).exists()


class TestFinalizePending:
    """Tests for CheckpointManager.finalize_pending()."""

    def test_noop_when_nothing_pending(self, async_manager):
        """finalize_pending is a safe no-op when no finalization is active."""
        async_manager.finalize_pending()

    def test_idempotent_double_call(self, async_manager, checkpoint_dir):
        """Calling finalize_pending twice is harmless."""
        tmp = async_manager.init_tmp_checkpoint(1, {"loss": 0.1})
        async_manager.begin_finalization(tmp, wait_fn=None)
        async_manager.finalize_pending()
        async_manager.finalize_pending()
        assert (checkpoint_dir / "step_1").exists()

    def test_propagates_error_from_wait_fn(self, async_manager):
        """Exceptions in wait_fn are re-raised from finalize_pending."""

        def failing_wait():
            raise ValueError("Simulated async write failure")

        tmp = async_manager.init_tmp_checkpoint(1, {"loss": 0.1})
        async_manager.begin_finalization(tmp, wait_fn=failing_wait)

        with pytest.raises(
            RuntimeError, match="Background checkpoint finalization failed"
        ):
            async_manager.finalize_pending()

    def test_error_cleared_after_raise(self, async_manager, checkpoint_dir):
        """After an error is raised, manager is in clean state for next save."""

        def failing_wait():
            raise ValueError("boom")

        tmp1 = async_manager.init_tmp_checkpoint(1, {"loss": 0.1})
        async_manager.begin_finalization(tmp1, wait_fn=failing_wait)

        with pytest.raises(RuntimeError):
            async_manager.finalize_pending()

        tmp2 = async_manager.init_tmp_checkpoint(2, {"loss": 0.2})
        async_manager.begin_finalization(tmp2, wait_fn=None)
        async_manager.finalize_pending()
        assert (checkpoint_dir / "step_2").exists()


class TestShutdown:
    """Tests for CheckpointManager.shutdown()."""

    def test_waits_for_rename_and_deletion(self, checkpoint_dir):
        """shutdown() blocks until both rename and deletion complete."""
        config = CheckpointingConfig(
            enabled=True,
            checkpoint_dir=checkpoint_dir,
            metric_name=None,
            higher_is_better=False,
            save_period=1,
            keep_top_k=1,
            save_optimizer=True,
        )
        manager = CheckpointManager(config)

        for step in [1, 2, 3]:
            tmp = manager.init_tmp_checkpoint(step, {"loss": float(step)})
            manager.begin_finalization(tmp, wait_fn=None)

        manager.shutdown()

        remaining = sorted(checkpoint_dir.glob("step_*"))
        assert len(remaining) == 1
        assert remaining[0].name == "step_3"

    def test_noop_when_nothing_pending(self, async_manager):
        """shutdown is safe to call with no pending work."""
        async_manager.shutdown()

    def test_double_shutdown(self, async_manager, checkpoint_dir):
        """Calling shutdown twice is harmless."""
        tmp = async_manager.init_tmp_checkpoint(1, {"loss": 0.1})
        async_manager.begin_finalization(tmp, wait_fn=None)
        async_manager.shutdown()
        async_manager.shutdown()
        assert (checkpoint_dir / "step_1").exists()

    def test_usable_after_shutdown(self, async_manager, checkpoint_dir):
        """Manager can be used for new saves after shutdown."""
        tmp1 = async_manager.init_tmp_checkpoint(1, {"loss": 0.1})
        async_manager.begin_finalization(tmp1, wait_fn=None)
        async_manager.shutdown()

        tmp2 = async_manager.init_tmp_checkpoint(2, {"loss": 0.2})
        async_manager.begin_finalization(tmp2, wait_fn=None)
        async_manager.finalize_pending()
        assert (checkpoint_dir / "step_2").exists()


class TestHasPendingFinalization:
    """Tests for CheckpointManager.has_pending_finalization property."""

    def test_false_initially(self, async_manager):
        assert not async_manager.has_pending_finalization

    def test_true_while_active(self, async_manager):
        barrier = threading.Event()

        def slow_wait():
            barrier.wait(timeout=5)

        tmp = async_manager.init_tmp_checkpoint(1, {"loss": 0.1})
        async_manager.begin_finalization(tmp, wait_fn=slow_wait)

        assert async_manager.has_pending_finalization

        barrier.set()
        async_manager.finalize_pending()

    def test_false_after_finalize(self, async_manager, checkpoint_dir):
        tmp = async_manager.init_tmp_checkpoint(1, {"loss": 0.1})
        async_manager.begin_finalization(tmp, wait_fn=None)
        async_manager.finalize_pending()

        assert not async_manager.has_pending_finalization

    def test_false_after_error(self, async_manager):
        """has_pending_finalization is False after a failed finalization."""

        def failing_wait():
            raise ValueError("boom")

        tmp = async_manager.init_tmp_checkpoint(1, {"loss": 0.1})
        async_manager.begin_finalization(tmp, wait_fn=failing_wait)

        with pytest.raises(RuntimeError):
            async_manager.finalize_pending()

        assert not async_manager.has_pending_finalization


class TestDeletionSerialization:
    """Tests for old-checkpoint deletion via the background ThreadPoolExecutor."""

    def test_keep_top_k_with_async_finalization(self, checkpoint_dir):
        """Old checkpoints are deleted without blocking the main thread."""
        config = CheckpointingConfig(
            enabled=True,
            checkpoint_dir=checkpoint_dir,
            metric_name=None,
            higher_is_better=False,
            save_period=1,
            keep_top_k=2,
            save_optimizer=True,
        )
        manager = CheckpointManager(config)

        for step in range(1, 6):
            tmp = manager.init_tmp_checkpoint(step, {"loss": float(step)})
            manager.begin_finalization(tmp, wait_fn=None)

        manager.shutdown()

        remaining = sorted(
            checkpoint_dir.glob("step_*"), key=lambda p: int(p.name.split("_")[1])
        )
        assert len(remaining) == 2
        assert remaining[0].name == "step_4"
        assert remaining[1].name == "step_5"

    def test_deletion_does_not_block_next_save(self, checkpoint_dir):
        """Deletion runs asynchronously, so the next begin_finalization returns quickly."""
        config = CheckpointingConfig(
            enabled=True,
            checkpoint_dir=checkpoint_dir,
            metric_name=None,
            higher_is_better=False,
            save_period=1,
            keep_top_k=1,
            save_optimizer=True,
        )
        manager = CheckpointManager(config)

        tmp1 = manager.init_tmp_checkpoint(1, {"loss": 0.1})
        manager.begin_finalization(tmp1, wait_fn=None)
        manager.finalize_pending()

        tmp2 = manager.init_tmp_checkpoint(2, {"loss": 0.2})
        manager.begin_finalization(tmp2, wait_fn=None)
        manager.finalize_pending()

        manager.shutdown()
        remaining = sorted(checkpoint_dir.glob("step_*"))
        assert len(remaining) == 1
        assert remaining[0].name == "step_2"


class TestDeleteFailureVisibility:
    """Old-checkpoint deletion failures must be surfaced, not silently swallowed."""

    def test_warn_on_delete_failure_emits_warning(self):
        import warnings

        fut: Future = Future()
        fut.set_exception(RuntimeError("rmtree boom"))

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            CheckpointManager._warn_on_delete_failure(fut)

        assert any("prune old checkpoints" in str(w.message) for w in caught)
        assert any("rmtree boom" in str(w.message) for w in caught)

    def test_warn_on_delete_failure_silent_on_success(self):
        import warnings

        fut: Future = Future()
        fut.set_result(None)

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            CheckpointManager._warn_on_delete_failure(fut)

        assert len(caught) == 0

    def test_failing_prune_does_not_break_finalization(
        self, async_checkpoint_config, checkpoint_dir, monkeypatch
    ):
        """A raising remove_old_checkpoints does not corrupt the finalized rename."""
        manager = CheckpointManager(async_checkpoint_config)

        def boom():
            raise RuntimeError("simulated prune failure")

        monkeypatch.setattr(manager, "remove_old_checkpoints", boom)

        tmp = manager.init_tmp_checkpoint(1, {"loss": 0.1})
        manager.begin_finalization(tmp, wait_fn=None)
        # Rename must still succeed even though the background prune raises.
        manager.finalize_pending()
        manager.shutdown()

        assert (checkpoint_dir / "step_1").exists()
        assert not Path(tmp).exists()


class TestContextManager:
    """Tests for CheckpointManager as a context manager.

    The owner of the checkpointer uses ``with checkpointer:`` to guarantee that
    background async-finalization threads are flushed when leaving the block,
    including on early return or exception.
    """

    def test_flushes_pending_on_normal_exit(
        self, async_checkpoint_config, checkpoint_dir
    ):
        """A pending begin_finalization is flushed when the with-block exits."""
        with CheckpointManager(async_checkpoint_config) as manager:
            tmp = manager.init_tmp_checkpoint(1, {"loss": 0.1})
            manager.begin_finalization(tmp, wait_fn=None)
            # Not yet flushed inside the block.
            assert manager.has_pending_finalization

        assert (checkpoint_dir / "step_1").exists()
        assert not Path(tmp).exists()

    def test_flushes_pending_on_exception_without_masking(
        self, async_checkpoint_config, checkpoint_dir
    ):
        """On exception, the checkpoint is still flushed and the error propagates."""
        manager = CheckpointManager(async_checkpoint_config)
        with pytest.raises(ValueError, match="training blew up"):
            with manager:
                tmp = manager.init_tmp_checkpoint(1, {"loss": 0.1})
                manager.begin_finalization(tmp, wait_fn=None)
                raise ValueError("training blew up")

        # The successful checkpoint's rename completed despite the exception.
        assert (checkpoint_dir / "step_1").exists()

    def test_exit_does_not_mask_training_exception_on_finalize_error(
        self, async_checkpoint_config
    ):
        """If flushing fails while an exception propagates, the original is kept."""
        manager = CheckpointManager(async_checkpoint_config)

        def failing_wait():
            raise ValueError("async write failed")

        import warnings

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            with pytest.raises(ValueError, match="training blew up"):
                with manager:
                    tmp = manager.init_tmp_checkpoint(1, {"loss": 0.1})
                    manager.begin_finalization(tmp, wait_fn=failing_wait)
                    raise ValueError("training blew up")

        # The finalization failure is surfaced as a warning, not raised.
        assert any("finalization failed" in str(w.message).lower() for w in caught)

    def test_exit_propagates_finalize_error_on_normal_exit(
        self, async_checkpoint_config
    ):
        """On a clean exit, a finalization failure is raised (not silently dropped)."""
        manager = CheckpointManager(async_checkpoint_config)

        def failing_wait():
            raise ValueError("async write failed")

        with pytest.raises(
            RuntimeError, match="Background checkpoint finalization failed"
        ):
            with manager:
                tmp = manager.init_tmp_checkpoint(1, {"loss": 0.1})
                manager.begin_finalization(tmp, wait_fn=failing_wait)


class TestRenameCheckpointSwap:
    """Tests for publishing a checkpoint when the target step dir already exists."""

    def test_swaps_when_target_exists(self, checkpoint_manager, checkpoint_dir):
        """A pre-existing step_N is atomically replaced by the new tmp_step_N."""
        # First finalized checkpoint at step 1.
        tmp1 = checkpoint_manager.init_tmp_checkpoint(1, {"loss": 0.5})
        checkpoint_manager.finalize_checkpoint(tmp1)
        step_dir = checkpoint_dir / "step_1"
        assert step_dir.exists()
        # Marker file to prove the directory contents were replaced, not merged.
        (step_dir / "stale_marker").write_text("old")

        # Re-initialize step 1 (e.g. resuming) and finalize again.
        tmp2 = checkpoint_manager.init_tmp_checkpoint(1, {"loss": 0.2})
        checkpoint_manager.finalize_checkpoint(tmp2)

        assert step_dir.exists()
        assert not Path(tmp2).exists()
        # The old contents were removed by the swap (no leftover old_step_1).
        assert not (checkpoint_dir / "old_step_1").exists()
        assert not (step_dir / "stale_marker").exists()
        with open(step_dir / "training_info.json") as f:
            assert json.load(f)["loss"] == 0.2


# ---------------------------------------------------------------------------
# Fault tolerance (ft_keep_latest_k / ft_save_period) retention tests
# ---------------------------------------------------------------------------


class TestFTKeepLatestK:
    """Tests for the ft_keep_latest_k / periodic union retention policy.

    A checkpoint survives if ANY retention rule keeps it:
    - periodic (save_period-aligned) checkpoints — all when keep_top_k is None,
      else only the top-k best among them,
    - ft_keep_latest_k most recent checkpoints (recency only),
    - the latest checkpoint (when exclude_latest=True).
    When both keep_top_k and ft_keep_latest_k are None, nothing is deleted.
    """

    def _make_manager(
        self,
        checkpoint_dir,
        keep_top_k=None,
        ft_keep_latest_k=None,
        metric_name=None,
        higher_is_better=False,
        save_period=1,
    ):
        config = CheckpointingConfig(
            enabled=True,
            checkpoint_dir=checkpoint_dir,
            metric_name=metric_name,
            higher_is_better=higher_is_better,
            save_period=save_period,
            keep_top_k=keep_top_k,
            ft_keep_latest_k=ft_keep_latest_k,
            save_optimizer=True,
        )
        return CheckpointManager(config)

    @staticmethod
    def _remaining_steps(checkpoint_dir):
        return sorted(int(p.name.split("_")[1]) for p in checkpoint_dir.glob("step_*"))

    def test_both_none_keeps_everything(self, checkpoint_dir):
        """When both policies are None, no checkpoints are deleted."""
        manager = self._make_manager(checkpoint_dir)
        for step in range(1, 6):
            tmp = manager.init_tmp_checkpoint(step, {"loss": float(step)})
            manager.finalize_checkpoint(tmp)

        assert self._remaining_steps(checkpoint_dir) == [1, 2, 3, 4, 5]

    def test_ft_keep_1_only(self, checkpoint_dir):
        """ft_keep_latest_k=1 with no periodic checkpoints keeps only the most recent."""
        # save_period=100 so no steps in range are periodic — isolates ft behavior
        manager = self._make_manager(
            checkpoint_dir, ft_keep_latest_k=1, save_period=100
        )
        for step in range(1, 6):
            tmp = manager.init_tmp_checkpoint(step, {"loss": float(step)})
            manager.finalize_checkpoint(tmp)

        assert self._remaining_steps(checkpoint_dir) == [5]

    def test_ft_keep_2_only(self, checkpoint_dir):
        """ft_keep_latest_k=2 with no periodic checkpoints keeps the two most recent."""
        manager = self._make_manager(
            checkpoint_dir, ft_keep_latest_k=2, save_period=100
        )
        for step in range(1, 8):
            tmp = manager.init_tmp_checkpoint(step, {"loss": float(step)})
            manager.finalize_checkpoint(tmp)

        assert self._remaining_steps(checkpoint_dir) == [6, 7]

    def test_keep_top_k_only(self, checkpoint_dir):
        """keep_top_k=2 alone keeps the 2 most recent (no metric, save_period=1)."""
        manager = self._make_manager(checkpoint_dir, keep_top_k=2)
        for step in range(1, 6):
            tmp = manager.init_tmp_checkpoint(step, {"loss": float(step)})
            manager.finalize_checkpoint(tmp)

        assert self._remaining_steps(checkpoint_dir) == [4, 5]

    def test_union_of_both_policies(self, checkpoint_dir):
        """A checkpoint survives if either policy retains it (here they overlap)."""
        manager = self._make_manager(checkpoint_dir, keep_top_k=1, ft_keep_latest_k=1)
        for step in range(1, 10):
            tmp = manager.init_tmp_checkpoint(step, {"loss": float(step)})
            manager.finalize_checkpoint(tmp)

        assert self._remaining_steps(checkpoint_dir) == [9]

    def test_union_with_metric_picks_different_sets(self, checkpoint_dir):
        """Metric-based top-k and recency-based ft pick different checkpoints; union kept."""
        manager = self._make_manager(
            checkpoint_dir,
            keep_top_k=1,
            ft_keep_latest_k=1,
            metric_name="reward",
            higher_is_better=True,
        )
        data = [
            (1, {"reward": 0.5}),
            (2, {"reward": 0.9}),  # best by metric
            (3, {"reward": 0.3}),
            (4, {"reward": 0.1}),
            (5, {"reward": 0.2}),
            (6, {"reward": 0.4}),  # most recent
        ]
        for step, info in data:
            tmp = manager.init_tmp_checkpoint(step, info)
            manager.finalize_checkpoint(tmp)

        # keep_top_k=1 by metric -> step 2; ft_keep_latest_k=1 / exclude_latest -> step 6
        assert self._remaining_steps(checkpoint_dir) == [2, 6]

    def test_union_with_overlap(self, checkpoint_dir):
        """Overlapping protections are not double-counted."""
        manager = self._make_manager(
            checkpoint_dir,
            keep_top_k=2,
            ft_keep_latest_k=2,
            metric_name="reward",
            higher_is_better=True,
        )
        data = [
            (1, {"reward": 0.1}),
            (2, {"reward": 0.2}),
            (3, {"reward": 0.3}),
            (4, {"reward": 0.9}),  # top-2 by metric
            (5, {"reward": 0.8}),  # top-2 by metric AND latest-2
            (6, {"reward": 0.4}),  # latest-2 AND most recent
        ]
        for step, info in data:
            tmp = manager.init_tmp_checkpoint(step, info)
            manager.finalize_checkpoint(tmp)

        # top-2 by metric -> {4, 5}; latest-2 -> {5, 6}; union -> {4, 5, 6}
        assert self._remaining_steps(checkpoint_dir) == [4, 5, 6]

    def test_periodic_retention_all_when_no_keep_top_k(self, checkpoint_dir):
        """With keep_top_k=None, every save_period-aligned checkpoint is retained."""
        # save_period=2, ft_keep_latest_k=1: periodic {2,4,6} plus latest {6}.
        manager = self._make_manager(checkpoint_dir, ft_keep_latest_k=1, save_period=2)
        for step in range(1, 7):
            tmp = manager.init_tmp_checkpoint(step, {"loss": float(step)})
            manager.finalize_checkpoint(tmp)

        assert self._remaining_steps(checkpoint_dir) == [2, 4, 6]

    def test_periodic_retention_limited_by_keep_top_k(self, checkpoint_dir):
        """keep_top_k caps how many periodic checkpoints survive; ft adds recency."""
        # save_period=2 -> periodic {2,4,6,8}; keep_top_k=1 (no metric) -> newest periodic {8};
        # ft_keep_latest_k=1 -> {8}; latest -> {8}. Non-periodic never retained here.
        manager = self._make_manager(
            checkpoint_dir, keep_top_k=1, ft_keep_latest_k=1, save_period=2
        )
        for step in range(1, 9):
            tmp = manager.init_tmp_checkpoint(step, {"loss": float(step)})
            manager.finalize_checkpoint(tmp)

        assert self._remaining_steps(checkpoint_dir) == [8]

    def test_metric_topk_over_periodic_plus_ft(self, checkpoint_dir):
        """Top-k by metric (over periodic checkpoints) is retained alongside ft.

        Combines a periodic save_period, metric-based keep_top_k, and
        ft_keep_latest_k for crash recovery. The best periodic checkpoint by
        metric must survive even when it is not the most recent, in addition to
        the ft recency checkpoint.
        """
        manager = self._make_manager(
            checkpoint_dir,
            keep_top_k=1,
            ft_keep_latest_k=1,
            metric_name="reward",
            higher_is_better=True,
            save_period=2,
        )
        # save_period=2 -> periodic {2, 4, 6, 8}. Step 4 is the best periodic by
        # metric; the odd (non-periodic) steps have higher-looking values but are
        # not eligible for metric top-k (only ft recency could keep them).
        data = [
            (1, {"reward": 0.95}),  # non-periodic, high metric -> NOT metric-eligible
            (2, {"reward": 0.5}),
            (3, {"reward": 0.99}),  # non-periodic, highest metric -> NOT eligible
            (4, {"reward": 0.9}),  # best PERIODIC by metric
            (5, {"reward": 0.2}),
            (6, {"reward": 0.3}),
            (7, {"reward": 0.25}),
            (8, {"reward": 0.4}),  # most recent (periodic)
        ]
        for step, info in data:
            tmp = manager.init_tmp_checkpoint(step, info)
            manager.finalize_checkpoint(tmp)

        # keep_top_k=1 by metric over periodic {2,4,6,8} -> step 4 (reward 0.9).
        # ft_keep_latest_k=1 / exclude_latest -> step 8.
        # The high-metric non-periodic steps (1, 3) are correctly NOT retained.
        assert self._remaining_steps(checkpoint_dir) == [4, 8]

    def test_metric_topk_with_ft_keeps_best_and_recent_disjoint(self, checkpoint_dir):
        """save_period=1 (all periodic): top-k best by metric plus ft recency.

        Ensures the best-by-metric checkpoints and the most-recent (ft) ones are
        both retained when they are disjoint sets.
        """
        manager = self._make_manager(
            checkpoint_dir,
            keep_top_k=2,
            ft_keep_latest_k=2,
            metric_name="reward",
            higher_is_better=True,
        )
        data = [
            (1, {"reward": 0.9}),  # top-2 by metric
            (2, {"reward": 0.8}),  # top-2 by metric
            (3, {"reward": 0.1}),
            (4, {"reward": 0.2}),
            (5, {"reward": 0.3}),  # latest-2
            (6, {"reward": 0.4}),  # latest-2 / most recent
        ]
        for step, info in data:
            tmp = manager.init_tmp_checkpoint(step, info)
            manager.finalize_checkpoint(tmp)

        # top-2 by metric -> {1, 2}; ft latest-2 -> {5, 6}; union -> {1, 2, 5, 6}.
        assert self._remaining_steps(checkpoint_dir) == [1, 2, 5, 6]


def test_a_non_numeric_staging_name_costs_only_the_span_label(
    checkpoint_manager, checkpoint_dir
):
    """The span's step is read from the directory name, so it must never raise.

    ``_rename_checkpoint`` publishes whatever sits between the second and third
    underscore, so ``tmp_step_final`` becomes ``step_final``. The span wants an
    int and cannot have one here; it drops the label rather than failing the
    finalization that carries it.
    """
    staged = checkpoint_dir / "tmp_step_final"
    staged.mkdir(parents=True)

    checkpoint_manager.begin_finalization(staged, wait_fn=None)
    checkpoint_manager.finalize_pending()

    assert (checkpoint_dir / "step_final").exists()
    assert not staged.exists()


published_by_hook: list[PublishedCheckpoint] = []


def _record_publish(checkpoint: PublishedCheckpoint) -> None:
    # Hooks must only see a step that is already renamed to step_N.
    assert Path(checkpoint.path).is_dir()
    published_by_hook.append(checkpoint)


def _failing_publish(checkpoint: PublishedCheckpoint) -> None:
    raise RuntimeError("event API down")


@pytest.fixture
def hooked_manager(checkpoint_config):
    published_by_hook.clear()
    checkpoint_config.publish_hooks = [f"{__name__}._record_publish"]
    return CheckpointManager(checkpoint_config)


def test_publish_hooks_see_published_step(checkpoint_config, checkpoint_dir):
    published_by_hook.clear()
    checkpoint_config.publish_hooks = [
        f"{__name__}._failing_publish",
        f"{__name__}._record_publish",
    ]
    checkpoint_config.save_period = 2
    manager = CheckpointManager(checkpoint_config)

    with pytest.warns(UserWarning, match="failed for step 1: .*event API down"):
        manager.finalize_checkpoint(manager.init_tmp_checkpoint(1, {}))
    with pytest.warns(UserWarning, match="failed for step 2: .*event API down"):
        manager.begin_finalization(manager.init_tmp_checkpoint(2, {}))
        manager.shutdown()

    assert published_by_hook == [
        PublishedCheckpoint(1, str(checkpoint_dir / "step_1"), False),
        PublishedCheckpoint(2, str(checkpoint_dir / "step_2"), True),
    ]


def test_unresolvable_publish_hook_fails_at_startup(checkpoint_config):
    checkpoint_config.publish_hooks = [f"{__name__}._no_such_hook"]

    with pytest.raises(ImportError, match="_no_such_hook"):
        CheckpointManager(checkpoint_config)


def test_publish_hooks_wait_for_async_write(hooked_manager):
    written = threading.Event()
    hooked_manager.begin_finalization(
        hooked_manager.init_tmp_checkpoint(1, {}), wait_fn=written.wait
    )
    time.sleep(0.05)
    assert published_by_hook == []

    written.set()
    hooked_manager.finalize_pending()
    assert [checkpoint.step for checkpoint in published_by_hook] == [1]


@pytest.mark.parametrize("failing", ["write", "publish"])
def test_publish_hooks_skip_failed_checkpoint(hooked_manager, failing):
    wait_fn = MagicMock(side_effect=OSError("shard write failed"))
    if failing == "publish":
        wait_fn = None
        hooked_manager._storage.publish = MagicMock(side_effect=OSError("no rename"))
    hooked_manager.begin_finalization(
        hooked_manager.init_tmp_checkpoint(1, {}), wait_fn=wait_fn
    )

    with pytest.raises(RuntimeError, match="finalization failed"):
        hooked_manager.finalize_pending()
    assert published_by_hook == []
