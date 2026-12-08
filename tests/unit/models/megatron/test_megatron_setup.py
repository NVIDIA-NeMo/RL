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

"""
Unit tests for Megatron setup utilities.

This module tests the configuration validation and setup functions in
nemo_rl.models.megatron.setup, focusing on:
- Configuration validation functions
- Parallelism configuration application
- Precision and dtype configuration
- Checkpoint configuration creation
- Model path validation
"""

import datetime
import os
import pickle
import warnings
from dataclasses import dataclass, field, fields
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, call, patch

import pytest
import torch
import yaml

# The BF16 decoder-layer boundary a 48-layer model with 2 start / 4 end layers
# resolves to. The driver derives this and writes it into the rollout config;
# the Megatron worker verifies against it.
_EXPECTED_BF16_BOUNDARY = [
    "*.layers.0.mlp.experts*",
    "*.layers.1.mlp.experts*",
    "*.layers.44.mlp.experts*",
    "*.layers.45.mlp.experts*",
    "*.layers.46.mlp.experts*",
    "*.layers.47.mlp.experts*",
]


def _nvfp4_model_config() -> SimpleNamespace:
    # Megatron is optional outside the mcore test lane.
    from megatron.core.transformer.transformer_config import TransformerConfig

    boundary_fields = {
        "first_last_layers_bf16",
        "num_layers_at_start_in_bf16",
        "num_layers_at_end_in_bf16",
    }
    defaults = {
        item.name: item.default
        for item in fields(TransformerConfig)
        if item.name in boundary_fields
    }
    return SimpleNamespace(num_layers=48, **defaults)


@pytest.mark.mcore
def test_mcore_bf16_boundary_defaults_match_driver_constants() -> None:
    from nemo_rl.models.generation.vllm.quantization.nvfp4_pertoken_config import (
        MCORE_DEFAULT_NUM_LAYERS_AT_END_IN_BF16,
        MCORE_DEFAULT_NUM_LAYERS_AT_START_IN_BF16,
    )

    model_cfg = _nvfp4_model_config()
    assert (
        model_cfg.num_layers_at_start_in_bf16
        == MCORE_DEFAULT_NUM_LAYERS_AT_START_IN_BF16
    )
    assert (
        model_cfg.num_layers_at_end_in_bf16 == MCORE_DEFAULT_NUM_LAYERS_AT_END_IN_BF16
    )


@dataclass
class _NestedModelConfig:
    enabled: bool = False
    mode: str = "default"


@dataclass
class _SerializableModelConfig:
    masked_softmax_fusion: bool = True
    nested_config: _NestedModelConfig = field(default_factory=_NestedModelConfig)
    mapping_config: dict[str, Any] = field(
        default_factory=lambda: {"preserved": 1, "nested": {"old": 2}}
    )
    finalized: bool = field(default=False, init=False)

    def __post_init__(self) -> None:
        pass

    def finalize(self) -> None:
        self.finalized = True


@pytest.mark.mcore
def test_mcore_dcp_metadata_unpickler_accepts_this_pythons_posix_path():
    """DCP ``.metadata`` with this Python's PosixPath loads through Megatron-core's restricted unpickler."""
    import io

    # Importing nemo_rl installs the allowlist extension for Megatron-core.
    from megatron.core.safe_globals import SafeDCPUnpickler

    payload = pickle.dumps({"path": Path("/ckpt/__0_0.distcp")})

    assert SafeDCPUnpickler(io.BytesIO(payload)).load() == {
        "path": Path("/ckpt/__0_0.distcp")
    }


@pytest.mark.mcore
def test_resolve_optimizer_fp8_moment_dtypes():
    from nemo_rl.models.megatron.setup import _resolve_optimizer_dtype_kwargs

    resolved = _resolve_optimizer_dtype_kwargs(
        {
            "main_params_dtype": "float16",
            "exp_avg_dtype": "fp8",
            "exp_avg_sq_dtype": "torch.uint8",
        }
    )

    assert resolved["main_params_dtype"] is torch.float16
    assert resolved["exp_avg_dtype"] is torch.uint8
    assert resolved["exp_avg_sq_dtype"] is torch.uint8


@pytest.mark.mcore
def test_sync_consumed_samples_on_scheduler_load_survives_bridge_override():
    """Bridge overwrites num_steps with consumed_train_samples after loading the scheduler."""
    from nemo_rl.models.megatron.setup import _sync_consumed_samples_on_scheduler_load

    class _Scheduler:
        num_steps = 0

        def load_state_dict(self, state_dict):
            self.num_steps = state_dict["num_steps"]

    scheduler = _Scheduler()
    state = SimpleNamespace(train_state=None)

    with _sync_consumed_samples_on_scheduler_load(state, scheduler):
        # Bridge's load order: train_state from the checkpoint (0 in checkpoints
        # saved before the save-side fix), then the scheduler, then the
        # override_opt_param_scheduler copy.
        state.train_state = SimpleNamespace(consumed_train_samples=0)
        scheduler.load_state_dict({"num_steps": 96})
        scheduler.num_steps = state.train_state.consumed_train_samples

    assert scheduler.num_steps == 96
    assert state.train_state.consumed_train_samples == 96
    assert "load_state_dict" not in vars(scheduler)


@pytest.mark.mcore
def test_load_checkpoint_checkpoint_state_migration_hook_dne():
    """
    When this test fails, add a checkpoint hook to load_checkpoint()
    to set state.train_state.consumed_train_samples = scheduler.num_steps
    from the scheduler checkpoint and remove this context manager:
    _sync_consumed_samples_on_scheduler_load

    Draft PR: https://github.com/NVIDIA-NeMo/Megatron-Bridge/pull/6321

    False positives can happen, in which case just add the new arg to
    the list if it's not the hook this test is referring to.
    """
    import inspect

    from megatron.bridge.training.checkpointing import load_checkpoint

    assert list(inspect.signature(load_checkpoint).parameters) == [
        "state",
        "model",
        "optimizer",
        "opt_param_scheduler",
        "strict",
        "checkpointing_context",
        "skip_load_to_model_and_opt",
        "pg_collection",
        "module_name",
    ]


@pytest.mark.mcore
class TestValidateModelPaths:
    """Tests for validate_model_paths function."""

    @pytest.fixture(autouse=True)
    def _fixed_conversion_cache_tag(self):
        with patch(
            "nemo_rl.models.megatron.setup.get_megatron_conversion_cache_tag",
            return_value="mbridge_test",
        ):
            yield

    def test_model_name_is_hf_model(self, tmp_path):
        """Test with a HuggingFace model name (not a local path)."""
        from nemo_rl.models.megatron.setup import validate_model_paths

        config = {"model_name": "meta-llama/Llama-3.2-1B"}

        with patch(
            "nemo_rl.models.megatron.setup.get_megatron_checkpoint_dir",
            return_value=str(tmp_path),
        ):
            hf_model_name, pretrained_path, pt_checkpoint_exists = validate_model_paths(
                config
            )

        assert hf_model_name == "meta-llama/Llama-3.2-1B"
        assert pretrained_path == f"{tmp_path}/meta-llama/Llama-3.2-1B__mbridge_test"
        assert pt_checkpoint_exists is False

    def test_model_name_is_local_path(self, tmp_path):
        """Test with a local path as model name."""
        from nemo_rl.models.megatron.setup import validate_model_paths

        local_model_path = tmp_path / "local_model"
        local_model_path.mkdir()

        config = {"model_name": str(local_model_path)}

        with patch(
            "nemo_rl.models.megatron.setup.get_megatron_checkpoint_dir",
            return_value=str(tmp_path / "checkpoints"),
        ):
            hf_model_name, pretrained_path, pt_checkpoint_exists = validate_model_paths(
                config
            )

        assert hf_model_name == str(local_model_path)
        # Local path should be converted to model_<path> format
        assert "model_" in pretrained_path
        assert pt_checkpoint_exists is False

    def test_local_path_aliases_share_one_conversion(self, tmp_path):
        """A symlink and its target key the same conversion cache directory.

        MOPD names teachers that share one checkpoint through distinct links,
        so keying by the path as written would convert it once per alias.
        """
        from nemo_rl.models.megatron.setup import validate_model_paths

        target = tmp_path / "sft_ckpt"
        target.mkdir()
        alias = tmp_path / "teachers" / "rlhf"
        alias.parent.mkdir()
        alias.symlink_to(target)

        with patch(
            "nemo_rl.models.megatron.setup.get_megatron_checkpoint_dir",
            return_value=str(tmp_path / "checkpoints"),
        ):
            alias_name, alias_path, _ = validate_model_paths({"model_name": str(alias)})
            _, target_path, _ = validate_model_paths({"model_name": str(target)})

        # The configured name is untouched; only the cache key is resolved.
        assert alias_name == str(alias)
        assert alias_path == target_path
        assert target_path == (
            f"{tmp_path}/checkpoints/model_{str(target.resolve()).replace('/', '_')}"
            "__mbridge_test"
        )

    @pytest.mark.parametrize("complete", [True, False])
    def test_checkpoint_exists(self, tmp_path, complete):
        """Only a completed conversion counts; a bare iter_0000000/ (interrupted) must not."""
        from nemo_rl.models.megatron.setup import validate_model_paths

        # Create the checkpoint directory structure
        checkpoint_dir = tmp_path / "checkpoints" / "test-model__mbridge_test"
        iter_dir = checkpoint_dir / "iter_0000000"
        iter_dir.mkdir(parents=True)
        if complete:
            (iter_dir / "run_config.yaml").write_text("{}\n")
            (iter_dir / "__0_0.distcp").write_bytes(b"model shard")
            metadata = SimpleNamespace(
                storage_data={"weight": SimpleNamespace(relative_path="__0_0.distcp")}
            )
            (iter_dir / ".metadata").write_bytes(pickle.dumps(metadata))

        config = {"model_name": "test-model"}

        with patch(
            "nemo_rl.models.megatron.setup.get_megatron_checkpoint_dir",
            return_value=str(tmp_path / "checkpoints"),
        ):
            hf_model_name, pretrained_path, pt_checkpoint_exists = validate_model_paths(
                config
            )

        assert hf_model_name == "test-model"
        assert pt_checkpoint_exists is complete

    def test_hf_config_overrides_change_hashed_pretrained_path(self, tmp_path):
        """Test that different hf_config_overrides map to different hashed paths."""
        from nemo_rl.models.megatron.setup import validate_model_paths

        base_config = {"model_name": "test-model"}
        yarn_config = {
            "model_name": "test-model",
            "hf_config_overrides": {
                "rope_scaling": {
                    "rope_type": "yarn",
                    "factor": 4.0,
                    "original_max_position_embeddings": 32768,
                }
            },
        }

        with patch(
            "nemo_rl.models.megatron.setup.get_megatron_checkpoint_dir",
            return_value=str(tmp_path / "checkpoints"),
        ):
            _, base_pretrained_path, base_checkpoint_exists = validate_model_paths(
                base_config
            )
            _, yarn_pretrained_path, yarn_checkpoint_exists = validate_model_paths(
                yarn_config
            )

        assert (
            base_pretrained_path == f"{tmp_path}/checkpoints/test-model__mbridge_test"
        )
        assert "__hfovr_" not in base_pretrained_path
        assert yarn_pretrained_path.startswith(
            f"{tmp_path}/checkpoints/test-model__hfovr_"
        )
        assert yarn_pretrained_path.endswith("__mbridge_test")
        assert yarn_pretrained_path != base_pretrained_path
        assert base_checkpoint_exists is False
        assert yarn_checkpoint_exists is False

    def test_megatron_bridge_build_keys_the_conversion_cache(self, tmp_path):
        """A conversion written by one Megatron-Bridge build is not reused by another."""
        from nemo_rl.models.megatron.setup import validate_model_paths

        config = {"model_name": "test-model"}
        paths = []
        for tag in ("mbridge_0.9.0_aaaaaaa", "mbridge_0.9.0_bbbbbbb"):
            with (
                patch(
                    "nemo_rl.models.megatron.setup.get_megatron_checkpoint_dir",
                    return_value=str(tmp_path / "checkpoints"),
                ),
                patch(
                    "nemo_rl.models.megatron.setup.get_megatron_conversion_cache_tag",
                    return_value=tag,
                ),
            ):
                paths.append(validate_model_paths(config)[1])

        assert paths == [
            f"{tmp_path}/checkpoints/test-model__mbridge_0.9.0_aaaaaaa",
            f"{tmp_path}/checkpoints/test-model__mbridge_0.9.0_bbbbbbb",
        ]

    def test_pretrained_checkpoint_megatron_bridge_valid(self, tmp_path):
        """megatron_bridge format: path must be an iter dir containing run_config.yaml."""
        from nemo_rl.models.megatron.setup import validate_model_paths

        iter_dir = tmp_path / "checkpoints" / "iter_0010000"
        iter_dir.mkdir(parents=True)
        (iter_dir / "run_config.yaml").touch()

        config = {
            "model_name": "meta-llama/Llama-3.2-1B",
            "pretrained_checkpoint": {
                "path": str(iter_dir),
                "format": "megatron_bridge",
            },
        }

        hf_model_name, pretrained_path, pt_checkpoint_exists = validate_model_paths(
            config
        )

        assert hf_model_name == "meta-llama/Llama-3.2-1B"
        # pretrained_path is the iter dir itself, not the root
        assert pretrained_path == str(iter_dir)
        assert pt_checkpoint_exists is True

    def test_pretrained_checkpoint_megatron_bridge_root_dir_resolves_to_latest_iter(
        self, tmp_path
    ):
        """megatron_bridge format: root dir with iter_* subdirs resolves to the latest iter."""
        from nemo_rl.models.megatron.setup import validate_model_paths

        ckpt_root = tmp_path / "mbridge_ckpt"
        iter_old = ckpt_root / "iter_0000000"
        iter_new = ckpt_root / "iter_0010000"
        for d in (iter_old, iter_new):
            d.mkdir(parents=True)
            (d / "run_config.yaml").touch()

        config = {
            "model_name": "meta-llama/Llama-3.2-1B",
            "pretrained_checkpoint": {
                "path": str(ckpt_root),
                "format": "megatron_bridge",
            },
        }

        hf_model_name, pretrained_path, pt_checkpoint_exists = validate_model_paths(
            config
        )

        assert hf_model_name == "meta-llama/Llama-3.2-1B"
        # Should resolve to the latest iter dir, not the root
        assert pretrained_path == str(iter_new)
        assert pt_checkpoint_exists is True

    def test_pretrained_checkpoint_megatron_bridge_tracker_file_resolves_iteration(
        self, tmp_path
    ):
        """megatron_bridge format: latest_checkpointed_iteration.txt resolves to the named iter dir."""
        from nemo_rl.models.megatron.setup import validate_model_paths

        ckpt_root = tmp_path / "mbridge_ckpt"
        ckpt_root.mkdir(parents=True)
        iter_dir = ckpt_root / "iter_0007000"
        iter_dir.mkdir()
        (iter_dir / "run_config.yaml").touch()
        (ckpt_root / "latest_checkpointed_iteration.txt").write_text("7000")

        config = {
            "model_name": "meta-llama/Llama-3.2-1B",
            "pretrained_checkpoint": {
                "path": str(ckpt_root),
                "format": "megatron_bridge",
            },
        }

        hf_model_name, pretrained_path, pt_checkpoint_exists = validate_model_paths(
            config
        )

        assert hf_model_name == "meta-llama/Llama-3.2-1B"
        assert pretrained_path == str(iter_dir)
        assert pt_checkpoint_exists is True

    def test_pretrained_checkpoint_megatron_bridge_tracker_file_release_resolves(
        self, tmp_path
    ):
        """megatron_bridge format: tracker containing 'release' resolves to the release/ subdir."""
        from nemo_rl.models.megatron.setup import validate_model_paths

        ckpt_root = tmp_path / "mbridge_ckpt"
        ckpt_root.mkdir(parents=True)
        release_dir = ckpt_root / "release"
        release_dir.mkdir()
        (release_dir / "run_config.yaml").touch()
        (ckpt_root / "latest_checkpointed_iteration.txt").write_text("release")

        config = {
            "model_name": "meta-llama/Llama-3.2-1B",
            "pretrained_checkpoint": {
                "path": str(ckpt_root),
                "format": "megatron_bridge",
            },
        }

        hf_model_name, pretrained_path, pt_checkpoint_exists = validate_model_paths(
            config
        )

        assert hf_model_name == "meta-llama/Llama-3.2-1B"
        assert pretrained_path == str(release_dir)
        assert pt_checkpoint_exists is True

    def test_pretrained_checkpoint_megatron_bridge_tracker_file_invalid_value_raises(
        self, tmp_path
    ):
        """megatron_bridge format: non-integer, non-'release' tracker content raises ValueError."""
        from nemo_rl.models.megatron.setup import validate_model_paths

        ckpt_root = tmp_path / "mbridge_ckpt"
        ckpt_root.mkdir(parents=True)
        (ckpt_root / "latest_checkpointed_iteration.txt").write_text("not_a_number")

        config = {
            "model_name": "meta-llama/Llama-3.2-1B",
            "pretrained_checkpoint": {
                "path": str(ckpt_root),
                "format": "megatron_bridge",
            },
        }

        with pytest.raises(ValueError, match="latest_checkpointed_iteration.txt"):
            validate_model_paths(config)

    def test_pretrained_checkpoint_megatron_bridge_root_dir_missing_run_config_raises(
        self, tmp_path
    ):
        """megatron_bridge format: root dir whose iter subdir lacks run_config.yaml raises."""
        from nemo_rl.models.megatron.setup import validate_model_paths

        ckpt_root = tmp_path / "mbridge_ckpt"
        iter_dir = ckpt_root / "iter_0005000"
        iter_dir.mkdir(parents=True)
        # No run_config.yaml inside iter_dir

        config = {
            "model_name": "meta-llama/Llama-3.2-1B",
            "pretrained_checkpoint": {
                "path": str(ckpt_root),
                "format": "megatron_bridge",
            },
        }

        with pytest.raises(FileNotFoundError, match="run_config.yaml"):
            validate_model_paths(config)

    def test_pretrained_checkpoint_megatron_bridge_missing_run_config_raises(
        self, tmp_path
    ):
        """megatron_bridge format: raises FileNotFoundError when run_config.yaml is absent."""
        from nemo_rl.models.megatron.setup import validate_model_paths

        # Directory exists but has no run_config.yaml and no iter_* subdirs
        iter_dir = tmp_path / "iter_0001000"
        iter_dir.mkdir()

        config = {
            "model_name": "meta-llama/Llama-3.2-1B",
            "pretrained_checkpoint": {
                "path": str(iter_dir),
                "format": "megatron_bridge",
            },
        }

        with pytest.raises(FileNotFoundError, match="run_config.yaml"):
            validate_model_paths(config)

    def test_pretrained_checkpoint_megatron_lm_returns_path_directly(self, tmp_path):
        """megatron_lm format: root dir with iter_* subdirs resolves to the latest iter."""
        from nemo_rl.models.megatron.setup import validate_model_paths

        mlm_root = tmp_path / "my_mlm_ckpt"
        mlm_root.mkdir(parents=True)
        iter_dir = mlm_root / "iter_0005000"
        iter_dir.mkdir()
        (iter_dir / "metadata.json").touch()

        config = {
            "model_name": "meta-llama/Llama-3.2-1B",
            "pretrained_checkpoint": {
                "path": str(mlm_root),
                "format": "megatron_lm",
            },
        }

        hf_model_name, pretrained_path, pt_checkpoint_exists = validate_model_paths(
            config
        )

        assert hf_model_name == "meta-llama/Llama-3.2-1B"
        assert pretrained_path == str(iter_dir)
        assert pt_checkpoint_exists is True

    def test_pretrained_checkpoint_megatron_lm_iter_dir_returns_path_directly(
        self, tmp_path
    ):
        """megatron_lm format: an explicit iter dir is returned as-is, exists=True."""
        from nemo_rl.models.megatron.setup import validate_model_paths

        mlm_iter = tmp_path / "my_mlm_ckpt" / "iter_0005000"
        mlm_iter.mkdir(parents=True)
        (mlm_iter / "metadata.json").touch()

        config = {
            "model_name": "meta-llama/Llama-3.2-1B",
            "pretrained_checkpoint": {
                "path": str(mlm_iter),
                "format": "megatron_lm",
            },
        }

        hf_model_name, pretrained_path, pt_checkpoint_exists = validate_model_paths(
            config
        )

        assert hf_model_name == "meta-llama/Llama-3.2-1B"
        assert pretrained_path == str(mlm_iter)
        assert pt_checkpoint_exists is True

    def test_pretrained_checkpoint_megatron_lm_tracker_file_resolves_iteration(
        self, tmp_path
    ):
        """megatron_lm format: latest_checkpointed_iteration.txt resolves to the named iter dir."""
        from nemo_rl.models.megatron.setup import validate_model_paths

        mlm_root = tmp_path / "my_mlm_ckpt"
        mlm_root.mkdir(parents=True)
        iter_dir = mlm_root / "iter_0007000"
        iter_dir.mkdir()
        (iter_dir / "metadata.json").touch()
        (mlm_root / "latest_checkpointed_iteration.txt").write_text("7000")

        config = {
            "model_name": "meta-llama/Llama-3.2-1B",
            "pretrained_checkpoint": {
                "path": str(mlm_root),
                "format": "megatron_lm",
            },
        }

        hf_model_name, pretrained_path, pt_checkpoint_exists = validate_model_paths(
            config
        )

        assert hf_model_name == "meta-llama/Llama-3.2-1B"
        assert pretrained_path == str(iter_dir)
        assert pt_checkpoint_exists is True

    def test_pretrained_checkpoint_megatron_lm_tracker_file_release_resolves(
        self, tmp_path
    ):
        """megatron_lm format: tracker containing 'release' resolves to the release/ subdir."""
        from nemo_rl.models.megatron.setup import validate_model_paths

        mlm_root = tmp_path / "my_mlm_ckpt"
        mlm_root.mkdir(parents=True)
        release_dir = mlm_root / "release"
        release_dir.mkdir()
        (release_dir / "metadata.json").touch()
        (mlm_root / "latest_checkpointed_iteration.txt").write_text("release")

        config = {
            "model_name": "meta-llama/Llama-3.2-1B",
            "pretrained_checkpoint": {
                "path": str(mlm_root),
                "format": "megatron_lm",
            },
        }

        hf_model_name, pretrained_path, pt_checkpoint_exists = validate_model_paths(
            config
        )

        assert hf_model_name == "meta-llama/Llama-3.2-1B"
        assert pretrained_path == str(release_dir)
        assert pt_checkpoint_exists is True

    def test_pretrained_checkpoint_megatron_lm_tracker_file_invalid_value_raises(
        self, tmp_path
    ):
        """megatron_lm format: tracker content that is not an integer or 'release' raises ValueError."""
        from nemo_rl.models.megatron.setup import validate_model_paths

        mlm_root = tmp_path / "my_mlm_ckpt"
        mlm_root.mkdir(parents=True)
        (mlm_root / "latest_checkpointed_iteration.txt").write_text("not_a_number")

        config = {
            "model_name": "meta-llama/Llama-3.2-1B",
            "pretrained_checkpoint": {
                "path": str(mlm_root),
                "format": "megatron_lm",
            },
        }

        with pytest.raises(ValueError, match="latest_checkpointed_iteration.txt"):
            validate_model_paths(config)

    def test_pretrained_checkpoint_megatron_lm_no_iter_subdirs_raises(self, tmp_path):
        """megatron_lm format: root dir with no metadata.json, tracker, or iter_* subdirs raises."""
        from nemo_rl.models.megatron.setup import validate_model_paths

        mlm_root = tmp_path / "my_mlm_ckpt"
        mlm_root.mkdir(parents=True)

        config = {
            "model_name": "meta-llama/Llama-3.2-1B",
            "pretrained_checkpoint": {
                "path": str(mlm_root),
                "format": "megatron_lm",
            },
        }

        with pytest.raises(FileNotFoundError, match="iter_\\* subdirectories"):
            validate_model_paths(config)

    def test_pretrained_checkpoint_megatron_lm_iter_subdir_missing_metadata_raises(
        self, tmp_path
    ):
        """megatron_lm format: iter_* subdir found by scan but missing metadata.json raises."""
        from nemo_rl.models.megatron.setup import validate_model_paths

        mlm_root = tmp_path / "my_mlm_ckpt"
        mlm_root.mkdir(parents=True)
        (mlm_root / "iter_0003000").mkdir()
        # No metadata.json inside iter_0003000

        config = {
            "model_name": "meta-llama/Llama-3.2-1B",
            "pretrained_checkpoint": {
                "path": str(mlm_root),
                "format": "megatron_lm",
            },
        }

        with pytest.raises(FileNotFoundError, match="metadata.json"):
            validate_model_paths(config)

    def test_pretrained_checkpoint_megatron_lm_missing_path_raises(self, tmp_path):
        """megatron_lm format: raises FileNotFoundError when path does not exist."""
        from nemo_rl.models.megatron.setup import validate_model_paths

        config = {
            "model_name": "meta-llama/Llama-3.2-1B",
            "pretrained_checkpoint": {
                "path": str(tmp_path / "nonexistent"),
                "format": "megatron_lm",
            },
        }

        with pytest.raises(FileNotFoundError):
            validate_model_paths(config)

    def test_pretrained_checkpoint_unknown_format_raises(self, tmp_path):
        """Unknown format raises ValueError."""
        from nemo_rl.models.megatron.setup import validate_model_paths

        config = {
            "model_name": "meta-llama/Llama-3.2-1B",
            "pretrained_checkpoint": {
                "path": str(tmp_path),
                "format": "some_unknown_format",
            },
        }

        with pytest.raises(ValueError, match="Unknown pretrained_checkpoint format"):
            validate_model_paths(config)


@pytest.mark.mcore
class TestApplyModelOverrides:
    """Tests for generic Megatron Bridge model-provider overrides."""

    def test_constructs_provider_with_nested_and_mapping_overrides(self):
        """Overrides construct a new provider and preserve the original config."""
        from nemo_rl.models.megatron.setup import _merge_model_overrides

        model_cfg = _SerializableModelConfig()
        merged_model_cfg = _merge_model_overrides(
            model_cfg,
            {
                "masked_softmax_fusion": False,
                "nested_config": {"enabled": True},
                "mapping_config": {"nested": {"new": 3}},
            },
        )

        assert merged_model_cfg is not model_cfg
        assert merged_model_cfg.masked_softmax_fusion is False
        assert merged_model_cfg.nested_config is not model_cfg.nested_config
        assert merged_model_cfg.nested_config.enabled is True
        assert merged_model_cfg.nested_config.mode == "default"
        assert merged_model_cfg.mapping_config == {
            "preserved": 1,
            "nested": {"old": 2, "new": 3},
        }
        assert model_cfg.masked_softmax_fusion is True
        assert model_cfg.nested_config.enabled is False
        assert model_cfg.mapping_config == {
            "preserved": 1,
            "nested": {"old": 2},
        }

    @pytest.mark.parametrize(
        ("overrides", "expected_path"),
        [
            ({"typo": True}, "policy.megatron_cfg.model_overrides.typo"),
            (
                {"nested_config": {"typo": True}},
                "policy.megatron_cfg.model_overrides.nested_config.typo",
            ),
        ],
    )
    def test_unknown_object_attribute_raises_with_full_path(
        self, overrides, expected_path
    ):
        """Misspelled provider fields fail early with an actionable path."""
        from nemo_rl.models.megatron.setup import _merge_model_overrides

        model_cfg = _SerializableModelConfig()

        with pytest.raises(AttributeError, match=expected_path):
            _merge_model_overrides(model_cfg, overrides)

    def test_rejects_first_class_megatron_config_conflict(self):
        """A first-class field cannot also be supplied through model_overrides."""
        from nemo_rl.models.megatron.setup import (
            _validate_model_override_conflicts,
        )

        with pytest.raises(
            ValueError,
            match=(
                "policy.megatron_cfg.model_overrides.tensor_model_parallel_size "
                "conflicts with policy.megatron_cfg.tensor_model_parallel_size"
            ),
        ):
            _validate_model_override_conflicts(
                {"model_overrides": {"tensor_model_parallel_size": 2}},
                {"tensor_model_parallel_size": 2},
            )


@pytest.mark.mcore
class TestApplyParallelismConfig:
    """Tests for _apply_parallelism_config function."""

    def test_basic_parallelism_config(self):
        """Test applying basic parallelism configuration."""
        from nemo_rl.models.megatron.setup import _apply_parallelism_config

        model_cfg = MagicMock()
        config = {
            "megatron_cfg": {
                "tensor_model_parallel_size": 4,
                "pipeline_model_parallel_size": 2,
                "num_layers_in_first_pipeline_stage": None,
                "num_layers_in_last_pipeline_stage": None,
                "sequence_parallel": True,
                "context_parallel_size": 1,
            },
            "sequence_packing": {"enabled": False},
        }

        _apply_parallelism_config(model_cfg, config)

        assert model_cfg.tensor_model_parallel_size == 4
        assert model_cfg.pipeline_model_parallel_size == 2
        assert model_cfg.sequence_parallel is True
        assert model_cfg.context_parallel_size == 1

    def test_context_parallel_requires_sequence_packing(self):
        """Test that context parallelism > 1 requires sequence packing."""
        from nemo_rl.models.megatron.setup import _apply_parallelism_config

        model_cfg = MagicMock()
        config = {
            "megatron_cfg": {
                "tensor_model_parallel_size": 1,
                "pipeline_model_parallel_size": 1,
                "num_layers_in_first_pipeline_stage": None,
                "num_layers_in_last_pipeline_stage": None,
                "sequence_parallel": False,
                "context_parallel_size": 2,
            },
            "sequence_packing": {"enabled": False},
        }

        with pytest.raises(AssertionError) as exc_info:
            _apply_parallelism_config(model_cfg, config)

        assert "Sequence Packing must be enabled" in str(exc_info.value)

    def test_context_parallel_with_sequence_packing(self):
        """Test context parallelism with sequence packing enabled."""
        from nemo_rl.models.megatron.setup import _apply_parallelism_config

        model_cfg = MagicMock()
        config = {
            "megatron_cfg": {
                "tensor_model_parallel_size": 1,
                "pipeline_model_parallel_size": 1,
                "num_layers_in_first_pipeline_stage": None,
                "num_layers_in_last_pipeline_stage": None,
                "sequence_parallel": False,
                "context_parallel_size": 4,
            },
            "sequence_packing": {"enabled": True},
        }

        _apply_parallelism_config(model_cfg, config)

        assert model_cfg.context_parallel_size == 4


@pytest.mark.mcore
class TestApplyMultimodalConfig:
    @pytest.mark.parametrize(
        "key",
        [
            "radio_force_cpe_eval_mode",
            "freeze_vision_encoder",
            "freeze_vision_projector",
            "freeze_audio_encoder",
            "freeze_audio_projector",
        ],
    )
    def test_teacher_skips_inherited_tower_controls(self, key):
        from nemo_rl.models.megatron.setup import _apply_multimodal_config

        model_cfg = SimpleNamespace()
        config = {"megatron_cfg": {key: True, "_provider_override_allowlist": []}}
        _apply_multimodal_config(model_cfg, config)
        assert vars(model_cfg) == {}

    def test_teacher_applies_explicit_tower_control(self):
        from nemo_rl.models.megatron.setup import _apply_multimodal_config

        model_cfg = SimpleNamespace(radio_force_cpe_eval_mode=False)
        config = {
            "megatron_cfg": {
                "radio_force_cpe_eval_mode": True,
                "_provider_override_allowlist": ["radio_force_cpe_eval_mode"],
            }
        }
        _apply_multimodal_config(model_cfg, config)
        assert model_cfg.radio_force_cpe_eval_mode is True

    def test_teacher_rejects_explicit_unsupported_tower_control(self):
        from nemo_rl.models.megatron.setup import _apply_multimodal_config

        config = {
            "megatron_cfg": {
                "radio_force_cpe_eval_mode": True,
                "_provider_override_allowlist": ["radio_force_cpe_eval_mode"],
            }
        }
        with pytest.raises(ValueError, match="only supported by a multimodal provider"):
            _apply_multimodal_config(SimpleNamespace(), config)

    def test_maps_legacy_omni_freeze_controls(self):
        from nemo_rl.models.megatron.setup import _apply_multimodal_config

        model_cfg = SimpleNamespace(
            freeze_vision_model=False,
            freeze_vision_projection=False,
            freeze_sound_encoder=False,
            freeze_sound_projection=False,
            radio_force_cpe_eval_mode=False,
        )
        config = {
            "megatron_cfg": {
                "freeze_vision_encoder": False,
                "freeze_vision_projector": False,
                "freeze_audio_encoder": True,
                "freeze_audio_projector": True,
                "radio_force_cpe_eval_mode": True,
            }
        }

        _apply_multimodal_config(model_cfg, config)

        assert model_cfg.freeze_vision_model is False
        assert model_cfg.freeze_vision_projection is False
        assert model_cfg.freeze_sound_encoder is True
        assert model_cfg.freeze_sound_projection is True
        assert model_cfg.radio_force_cpe_eval_mode is True


@pytest.mark.mcore
class TestApplyMoeConfig:
    """Tests for _apply_moe_config function."""

    def test_moe_configuration(self):
        """Test applying MoE configuration."""
        from nemo_rl.models.megatron.setup import _apply_moe_config

        model_cfg = MagicMock()
        config = {
            "megatron_cfg": {
                "expert_tensor_parallel_size": 2,
                "expert_model_parallel_size": 4,
                "moe_router_dtype": "float32",
                "moe_router_load_balancing_type": "none",
                "moe_router_bias_update_rate": 0.0,
                "moe_permute_fusion": True,
                "moe_enable_deepep": False,
                "moe_token_dispatcher_type": "alltoall",
                "moe_shared_expert_overlap": True,
            }
        }

        _apply_moe_config(model_cfg, config)

        assert model_cfg.expert_tensor_parallel_size == 2
        assert model_cfg.expert_model_parallel_size == 4
        assert model_cfg.moe_router_dtype == "float32"
        assert model_cfg.moe_router_load_balancing_type == "none"
        assert model_cfg.moe_router_bias_update_rate == 0.0
        assert model_cfg.moe_permute_fusion is True
        assert model_cfg.moe_enable_deepep is False
        assert model_cfg.moe_token_dispatcher_type == "alltoall"
        assert model_cfg.moe_shared_expert_overlap is True

    @staticmethod
    def _base_moe_megatron_cfg() -> dict:
        return {
            "expert_tensor_parallel_size": 2,
            "expert_model_parallel_size": 4,
            "moe_router_dtype": "float32",
            "moe_router_load_balancing_type": "none",
            "moe_router_bias_update_rate": 0.0,
            "moe_permute_fusion": True,
            "moe_enable_deepep": False,
            "moe_token_dispatcher_type": "alltoall",
            "moe_shared_expert_overlap": True,
        }

    @staticmethod
    def _base_moe_cfg(**overrides):
        cfg = {
            "expert_tensor_parallel_size": 1,
            "expert_model_parallel_size": 8,
            "moe_router_dtype": "float32",
            "moe_router_load_balancing_type": "none",
            "moe_router_bias_update_rate": 0.0,
            "moe_permute_fusion": True,
            "moe_enable_deepep": False,
            "moe_token_dispatcher_type": "flex",
            "moe_shared_expert_overlap": True,
        }
        cfg.update(overrides)
        return {"megatron_cfg": cfg}

    @pytest.mark.parametrize("moe_grouped_gemm", [True, False])
    def test_moe_grouped_gemm_explicit(self, moe_grouped_gemm):
        """moe_grouped_gemm is applied when present in config."""
        from nemo_rl.models.megatron.setup import _apply_moe_config

        model_cfg = MagicMock()
        megatron_cfg = self._base_moe_megatron_cfg()
        megatron_cfg["moe_grouped_gemm"] = moe_grouped_gemm
        config = {"megatron_cfg": megatron_cfg}

        _apply_moe_config(model_cfg, config)

        assert model_cfg.moe_grouped_gemm is moe_grouped_gemm

    def test_moe_router_enable_expert_bias_is_applied_only_when_configured(self):
        from nemo_rl.models.megatron.setup import _apply_moe_config

        # An omitted key keeps the checkpoint's value, whatever it is.
        model_cfg = SimpleNamespace(moe_router_enable_expert_bias=True)
        config = {"megatron_cfg": self._base_moe_megatron_cfg()}

        _apply_moe_config(model_cfg, config)
        assert model_cfg.moe_router_enable_expert_bias is True

        config["megatron_cfg"]["moe_router_enable_expert_bias"] = False
        _apply_moe_config(model_cfg, config)
        assert model_cfg.moe_router_enable_expert_bias is False

    def test_moe_router_enable_expert_bias_skips_teachers_without_allowlist(self):
        from nemo_rl.models.megatron.setup import _apply_moe_config

        model_cfg = SimpleNamespace(moe_router_enable_expert_bias=True)
        megatron_cfg = self._base_moe_megatron_cfg()
        megatron_cfg["moe_router_enable_expert_bias"] = False
        megatron_cfg["_provider_override_allowlist"] = []

        _apply_moe_config(model_cfg, {"megatron_cfg": megatron_cfg})

        assert model_cfg.moe_router_enable_expert_bias is True

    def test_moe_grouped_gemm_absent_keeps_default(self):
        """Absent key leaves the attr unset on the model cfg."""
        from nemo_rl.models.megatron.setup import _apply_moe_config

        # spec lists everything _apply_moe_config writes so we can detect
        # whether the moe_grouped_gemm branch fires.
        model_cfg = MagicMock(
            spec=[
                "expert_tensor_parallel_size",
                "expert_model_parallel_size",
                "moe_router_dtype",
                "moe_router_load_balancing_type",
                "moe_router_bias_update_rate",
                "moe_permute_fusion",
                "moe_enable_deepep",
                "moe_token_dispatcher_type",
                "moe_shared_expert_overlap",
            ]
        )
        config = {"megatron_cfg": self._base_moe_megatron_cfg()}

        _apply_moe_config(model_cfg, config)

        assert not hasattr(model_cfg, "moe_grouped_gemm")
        assert not hasattr(model_cfg, "inference_flashinfer_mxfp8_token_capacity")

    def test_flashinfer_mxfp8_token_capacity_forwarded(self):
        """Without this key MCore runs FlashInfer MXFP8 MoE over the full dispatcher buffer."""
        from nemo_rl.models.megatron.setup import _apply_moe_config

        model_cfg = MagicMock()
        megatron_cfg = self._base_moe_megatron_cfg()
        megatron_cfg["inference_flashinfer_mxfp8_token_capacity"] = 512
        config = {"megatron_cfg": megatron_cfg}

        _apply_moe_config(model_cfg, config)

        assert model_cfg.inference_flashinfer_mxfp8_token_capacity == 512

    @pytest.mark.parametrize(
        "transformer_impl", ["inference_optimized", "transformer_engine"]
    )
    @pytest.mark.parametrize(
        ("num_groups", "group_topk", "expected"),
        [(1, 1, (None, None)), (8, 4, (8, 4)), (None, None, (None, None))],
    )
    def test_single_router_group_is_cleared_on_every_model(
        self, transformer_impl, num_groups, group_topk, expected
    ):
        """Training and generation must both drop a single group, or they route on different kernels."""
        from nemo_rl.models.megatron.setup import _apply_moe_config

        model_cfg = MagicMock()
        model_cfg.num_moe_experts = 128
        model_cfg.moe_router_num_groups = num_groups
        model_cfg.moe_router_group_topk = group_topk
        megatron_cfg = self._base_moe_megatron_cfg()
        megatron_cfg["transformer_impl"] = transformer_impl
        megatron_cfg["moe_router_dtype"] = "fp32"

        _apply_moe_config(model_cfg, {"megatron_cfg": megatron_cfg})

        assert (
            model_cfg.moe_router_num_groups,
            model_cfg.moe_router_group_topk,
        ) == expected

    @pytest.mark.parametrize(
        ("transformer_impl", "num_moe_experts", "moe_router_dtype", "raises"),
        [
            ("inference_optimized", 128, "fp64", True),
            ("inference_optimized", 128, None, True),
            ("inference_optimized", 128, "fp32", False),
            ("inference_optimized", None, "fp64", False),
            ("transformer_engine", 128, "fp64", False),
        ],
    )
    def test_inference_optimized_moe_requires_fp32_router(
        self, transformer_impl, num_moe_experts, moe_router_dtype, raises
    ):
        """MCore's inference-optimized MoE layers accept only an fp32 router."""
        from nemo_rl.models.megatron.setup import _apply_moe_config

        model_cfg = MagicMock()
        model_cfg.num_moe_experts = num_moe_experts
        megatron_cfg = self._base_moe_megatron_cfg()
        megatron_cfg["transformer_impl"] = transformer_impl
        megatron_cfg["moe_router_dtype"] = moe_router_dtype
        config = {"megatron_cfg": megatron_cfg}

        if raises:
            with pytest.raises(
                ValueError, match="mcore_generation_config.moe_router_dtype=fp32"
            ):
                _apply_moe_config(model_cfg, config)
        else:
            _apply_moe_config(model_cfg, config)
            assert model_cfg.moe_router_dtype == moe_router_dtype

    def test_hybridep_input_prepadding_wins_after_bridge_validation(self):
        from nemo_rl.models.megatron import setup

        validate_megatron_config = getattr(setup, "validate_megatron_config", None)
        assert validate_megatron_config is not None

        model_cfg = SimpleNamespace(
            moe_hybridep_pad_uneven_dispatch_inputs=False,
        )
        megatron_cfg = SimpleNamespace(model=model_cfg)

        def bridge_validate():
            model_cfg.moe_hybridep_pad_uneven_dispatch_inputs = True

        megatron_cfg.validate = MagicMock(side_effect=bridge_validate)
        config = self._base_moe_cfg(
            expert_model_parallel_size=8,
            moe_flex_dispatcher_backend="hybridep",
            moe_hybridep_prepad_packed_inputs=True,
            pipeline_model_parallel_size=1,
            mtp_num_layers=0,
        )
        config["sequence_packing"] = {"enabled": True}

        validate_megatron_config(megatron_cfg, config)

        megatron_cfg.validate.assert_called_once_with()
        assert model_cfg.moe_hybridep_pad_uneven_dispatch_inputs is False

    def test_hybridep_dispatch_padding_stays_enabled_without_input_prepadding(self):
        from nemo_rl.models.megatron.setup import validate_megatron_config

        model_cfg = SimpleNamespace(
            moe_hybridep_pad_uneven_dispatch_inputs=True,
        )
        megatron_cfg = SimpleNamespace(model=model_cfg)
        megatron_cfg.validate = MagicMock()
        config = self._base_moe_cfg(
            expert_model_parallel_size=8,
            moe_flex_dispatcher_backend="hybridep",
        )

        validate_megatron_config(megatron_cfg, config)

        megatron_cfg.validate.assert_called_once_with()
        assert model_cfg.moe_hybridep_pad_uneven_dispatch_inputs is True

    def test_hybridep_input_prepadding_requires_flex_dispatcher(self, monkeypatch):
        from nemo_rl.models.megatron.setup import _apply_moe_config

        monkeypatch.setenv("NUM_OF_HYBRID_EP_RANKS_PER_NVLINK_DOMAIN", "8")
        monkeypatch.setenv("USE_MNNVL", "0")
        model_cfg = SimpleNamespace(
            moe_hybridep_pad_uneven_dispatch_inputs=True,
        )
        config = self._base_moe_cfg(
            expert_model_parallel_size=8,
            moe_token_dispatcher_type="alltoall",
            moe_flex_dispatcher_backend="hybridep",
            moe_hybridep_prepad_packed_inputs=True,
            pipeline_model_parallel_size=1,
            mtp_num_layers=0,
        )
        config["sequence_packing"] = {"enabled": True}

        with pytest.raises(ValueError, match="flex token dispatcher"):
            _apply_moe_config(model_cfg, config)

    @pytest.mark.parametrize(
        ("overrides", "message"),
        [
            ({"pipeline_model_parallel_size": 8}, "pipeline parallel size 1"),
            ({"mtp_num_layers": 1}, "MTP disabled"),
        ],
    )
    def test_hybridep_input_prepadding_rejects_unsupported_layouts(
        self, monkeypatch, overrides, message
    ):
        from nemo_rl.models.megatron.setup import _apply_moe_config

        monkeypatch.setenv("NUM_OF_HYBRID_EP_RANKS_PER_NVLINK_DOMAIN", "8")
        monkeypatch.setenv("USE_MNNVL", "0")
        model_cfg = SimpleNamespace(
            moe_hybridep_pad_uneven_dispatch_inputs=True,
        )
        megatron_overrides = {
            "expert_model_parallel_size": 8,
            "moe_flex_dispatcher_backend": "hybridep",
            "moe_hybridep_prepad_packed_inputs": True,
            "pipeline_model_parallel_size": 1,
            "mtp_num_layers": 0,
            **overrides,
        }
        config = self._base_moe_cfg(**megatron_overrides)
        config["sequence_packing"] = {"enabled": True}

        with pytest.raises(ValueError, match=message):
            _apply_moe_config(model_cfg, config)

    def test_non_hybridep_preserves_uneven_dispatch_padding_default(self):
        from nemo_rl.models.megatron.setup import _apply_moe_config

        model_cfg = SimpleNamespace(
            moe_hybridep_pad_uneven_dispatch_inputs=False,
        )
        config = self._base_moe_cfg(
            moe_flex_dispatcher_backend="deepep",
        )

        _apply_moe_config(model_cfg, config)

        assert model_cfg.moe_hybridep_pad_uneven_dispatch_inputs is False

    def test_hybridep_env_vars_auto_set_with_warning(self, monkeypatch):
        """HybridEP backend with no env config: auto-set env vars and emit warnings."""
        from nemo_rl.models.megatron.setup import _apply_moe_config

        monkeypatch.delenv("NUM_OF_HYBRID_EP_RANKS_PER_NVLINK_DOMAIN", raising=False)
        monkeypatch.delenv("USE_MNNVL", raising=False)

        model_cfg = MagicMock()
        config = self._base_moe_cfg(
            expert_model_parallel_size=8,
            moe_flex_dispatcher_backend="hybridep",
            moe_hybridep_num_sms=32,
        )

        with pytest.warns(UserWarning) as warn_records:
            _apply_moe_config(model_cfg, config)

        assert model_cfg.moe_flex_dispatcher_backend == "hybridep"
        assert model_cfg.moe_flex_dispatcher_num_sms == 32
        # min(ep_size=8, 64) == 8
        assert os.environ["NUM_OF_HYBRID_EP_RANKS_PER_NVLINK_DOMAIN"] == "8"
        # int(ep_size=8 > 4) == 1
        assert os.environ["USE_MNNVL"] == "1"
        warn_messages = [str(w.message) for w in warn_records]
        assert any(
            "NUM_OF_HYBRID_EP_RANKS_PER_NVLINK_DOMAIN not configured" in m
            for m in warn_messages
        )
        assert any("USE_MNNVL not configured" in m for m in warn_messages)

    def test_hybridep_num_sms_supports_old_mcore(self, monkeypatch):
        """The existing recipe key still targets legacy MCore releases."""
        from nemo_rl.models.megatron.setup import _apply_moe_config

        monkeypatch.setenv("NUM_OF_HYBRID_EP_RANKS_PER_NVLINK_DOMAIN", "8")
        monkeypatch.setenv("USE_MNNVL", "1")
        model_cfg = SimpleNamespace()
        config = self._base_moe_cfg(
            expert_model_parallel_size=8,
            moe_flex_dispatcher_backend="hybridep",
            moe_hybridep_num_sms=32,
        )

        with patch("nemo_rl.models.megatron.setup.TransformerConfig", new=object):
            _apply_moe_config(model_cfg, config)

        assert not hasattr(model_cfg, "moe_flex_dispatcher_num_sms")
        assert model_cfg.moe_hybridep_num_sms == 32

    def test_hybridep_env_vars_from_explicit_config(self, monkeypatch):
        """Explicit hybridep_* config keys override defaults without warnings."""
        from nemo_rl.models.megatron.setup import _apply_moe_config

        monkeypatch.delenv("NUM_OF_HYBRID_EP_RANKS_PER_NVLINK_DOMAIN", raising=False)
        monkeypatch.delenv("USE_MNNVL", raising=False)

        model_cfg = MagicMock()
        config = self._base_moe_cfg(
            expert_model_parallel_size=128,
            moe_flex_dispatcher_backend="hybridep",
            moe_hybridep_num_sms=24,
            hybridep_num_ranks_per_nvlink_domain=72,
            hybridep_use_mnnvl=True,
        )

        import warnings as _warnings

        with _warnings.catch_warnings(record=True) as caught:
            _warnings.simplefilter("always")
            _apply_moe_config(model_cfg, config)

        assert os.environ["NUM_OF_HYBRID_EP_RANKS_PER_NVLINK_DOMAIN"] == "72"
        assert os.environ["USE_MNNVL"] == "1"
        # Bool False path also tested in dedicated test below; here ensure no auto warning fired.
        hybridep_warns = [w for w in caught if "HybridEP" in str(w.message)]
        assert hybridep_warns == []

    def test_hybridep_use_mnnvl_explicit_false(self, monkeypatch):
        """hybridep_use_mnnvl=False → USE_MNNVL='0'."""
        from nemo_rl.models.megatron.setup import _apply_moe_config

        monkeypatch.delenv("NUM_OF_HYBRID_EP_RANKS_PER_NVLINK_DOMAIN", raising=False)
        monkeypatch.delenv("USE_MNNVL", raising=False)

        model_cfg = MagicMock()
        config = self._base_moe_cfg(
            expert_model_parallel_size=4,
            moe_flex_dispatcher_backend="hybridep",
            hybridep_num_ranks_per_nvlink_domain=4,
            hybridep_use_mnnvl=False,
        )

        _apply_moe_config(model_cfg, config)

        assert os.environ["USE_MNNVL"] == "0"

    def test_hybridep_preserves_preexisting_env(self, monkeypatch):
        """Pre-existing env vars must not be overwritten when config is absent."""
        from nemo_rl.models.megatron.setup import _apply_moe_config

        monkeypatch.setenv("NUM_OF_HYBRID_EP_RANKS_PER_NVLINK_DOMAIN", "16")
        monkeypatch.setenv("USE_MNNVL", "1")

        model_cfg = MagicMock()
        config = self._base_moe_cfg(
            expert_model_parallel_size=64,
            moe_flex_dispatcher_backend="hybridep",
        )

        _apply_moe_config(model_cfg, config)

        assert os.environ["NUM_OF_HYBRID_EP_RANKS_PER_NVLINK_DOMAIN"] == "16"
        assert os.environ["USE_MNNVL"] == "1"

    def test_hybridep_skipped_when_backend_not_hybridep(self, monkeypatch):
        """Non-hybridep backend leaves env vars untouched and skips num_sms gate."""
        from nemo_rl.models.megatron.setup import _apply_moe_config

        monkeypatch.delenv("NUM_OF_HYBRID_EP_RANKS_PER_NVLINK_DOMAIN", raising=False)
        monkeypatch.delenv("USE_MNNVL", raising=False)

        model_cfg = MagicMock()
        # backend present but not "hybridep"
        config = self._base_moe_cfg(
            expert_model_parallel_size=8,
            moe_flex_dispatcher_backend="alltoall",
        )

        _apply_moe_config(model_cfg, config)

        assert model_cfg.moe_flex_dispatcher_backend == "alltoall"
        assert "NUM_OF_HYBRID_EP_RANKS_PER_NVLINK_DOMAIN" not in os.environ
        assert "USE_MNNVL" not in os.environ

    def test_hybridep_keys_absent_no_setattr(self, monkeypatch):
        """When neither moe_flex_dispatcher_backend nor moe_hybridep_num_sms is in cfg,
        the corresponding model_cfg attributes must not be set."""
        from nemo_rl.models.megatron.setup import _apply_moe_config

        monkeypatch.delenv("NUM_OF_HYBRID_EP_RANKS_PER_NVLINK_DOMAIN", raising=False)
        monkeypatch.delenv("USE_MNNVL", raising=False)

        # Use a SimpleNamespace-like object (not MagicMock) so we can detect
        # missing attribute access cleanly.
        class _Cfg:
            expert_model_parallel_size = 4

        model_cfg = _Cfg()
        config = self._base_moe_cfg(
            expert_model_parallel_size=4,
            moe_token_dispatcher_type="alltoall",
        )

        _apply_moe_config(model_cfg, config)

        assert not hasattr(model_cfg, "moe_flex_dispatcher_backend")
        assert not hasattr(model_cfg, "moe_hybridep_num_sms")
        assert "NUM_OF_HYBRID_EP_RANKS_PER_NVLINK_DOMAIN" not in os.environ
        assert "USE_MNNVL" not in os.environ


@pytest.mark.mcore
class TestApplyPrecisionConfig:
    """Tests for _apply_precision_config function."""

    @staticmethod
    def _quant_recipe(configs: dict[str, dict[str, Any]]) -> SimpleNamespace:
        return SimpleNamespace(
            matchers=[SimpleNamespace(config_key=config_key) for config_key in configs],
            configs=configs,
        )

    @pytest.mark.parametrize(
        "dtype,expected_bf16,expected_fp16,expected_params_dtype",
        [
            (torch.bfloat16, True, False, torch.bfloat16),
            (torch.float16, False, True, torch.float16),
            (torch.float32, False, False, torch.float32),
        ],
        ids=["bfloat16", "float16", "float32"],
    )
    def test_precision_configurations(
        self, dtype, expected_bf16, expected_fp16, expected_params_dtype
    ):
        """Test precision configuration for different dtypes."""
        from nemo_rl.models.megatron.setup import _apply_precision_config

        model_cfg = MagicMock()
        model_cfg.bf16 = False
        model_cfg.fp16 = False
        config = {
            "megatron_cfg": {
                "pipeline_dtype": "bfloat16",
            }
        }

        _apply_precision_config(model_cfg, config, dtype)

        assert model_cfg.bf16 == expected_bf16
        assert model_cfg.fp16 == expected_fp16
        assert model_cfg.params_dtype == expected_params_dtype

    def test_pipeline_dtype_mapping(self):
        """Test that pipeline dtype is correctly mapped."""
        from nemo_rl.models.megatron.setup import _apply_precision_config

        model_cfg = MagicMock()
        model_cfg.bf16 = False
        model_cfg.fp16 = False

        for dtype_str, expected_dtype in [
            ("float32", torch.float32),
            ("bfloat16", torch.bfloat16),
            ("float16", torch.float16),
        ]:
            config = {
                "megatron_cfg": {
                    "pipeline_dtype": dtype_str,
                }
            }
            _apply_precision_config(model_cfg, config, torch.float32)
            assert model_cfg.pipeline_dtype == expected_dtype

    def test_fp32_lm_head_sets_logit_dtype(self):
        """The fp32 LM-head knob maps to Megatron-Bridge provider logit_dtype."""
        from nemo_rl.models.megatron.setup import _apply_precision_config

        model_cfg = SimpleNamespace(bf16=False, fp16=False, logit_dtype=None)
        config = {
            "megatron_cfg": {
                "pipeline_dtype": "bfloat16",
                "fp32_lm_head": True,
            }
        }

        _apply_precision_config(model_cfg, config, torch.bfloat16)

        assert model_cfg.logit_dtype is torch.float32

    def test_fp32_lm_head_requires_provider_logit_dtype(self):
        """Fail loudly when the Bridge provider cannot emit fp32 logits."""
        from nemo_rl.models.megatron.setup import _apply_precision_config

        model_cfg = SimpleNamespace(bf16=False, fp16=False)
        config = {
            "megatron_cfg": {
                "pipeline_dtype": "bfloat16",
                "fp32_lm_head": True,
            }
        }

        with pytest.raises(ValueError, match="logit_dtype"):
            _apply_precision_config(model_cfg, config, torch.bfloat16)

    @patch("nemo_rl.models.megatron.setup.load_quantization_recipe")
    def test_loads_te_precision_config_when_configured(
        self, mock_load_recipe, tmp_path
    ):
        """The loader attaches Megatron's parsed recipe to the model config."""
        from nemo_rl.models.megatron.setup import _apply_precision_config

        recipe_file = tmp_path / "te_precision.yaml"
        recipe_file.write_text("{}")
        model_cfg = MagicMock(bf16=False, fp16=False)
        recipe = MagicMock()
        mock_load_recipe.return_value = recipe
        config = {
            "megatron_cfg": {
                "pipeline_dtype": "bfloat16",
                "te_precision_config_file": str(recipe_file),
            }
        }

        _apply_precision_config(model_cfg, config, torch.bfloat16)

        mock_load_recipe.assert_called_once_with(str(recipe_file))
        assert model_cfg.quant_recipe is recipe

    @patch("nemo_rl.models.megatron.setup.load_quantization_recipe")
    def test_te_precision_config_allows_matching_fp8_recipe_when_fp8_cfg_enabled(
        self, mock_load_recipe, tmp_path
    ):
        """A matching per-module FP8 recipe can share NeMo-RL's outer FP8 config."""
        from nemo_rl.models.megatron.setup import _apply_precision_config

        recipe_file = tmp_path / "te_precision.yaml"
        recipe_file.write_text("{}")
        model_cfg = SimpleNamespace(bf16=False, fp16=False)
        recipe = self._quant_recipe(
            {
                "mxfp8": {
                    "training_recipe": {"fp8_quantization_recipe": "mxfp8"},
                    "evaluation_recipe": {},
                }
            }
        )
        mock_load_recipe.return_value = recipe
        config = {
            "megatron_cfg": {
                "pipeline_dtype": "bfloat16",
                "te_precision_config_file": str(recipe_file),
                "fp8_cfg": {
                    "enabled": True,
                    "fp8": "e4m3",
                    "fp8_recipe": "mxfp8",
                    "fp8_param": False,
                },
            }
        }

        with pytest.warns(UserWarning, match="fp8_cfg"):
            _apply_precision_config(model_cfg, config, torch.bfloat16)

        assert model_cfg.quant_recipe is recipe

    @patch("nemo_rl.models.megatron.setup.load_quantization_recipe")
    def test_te_precision_config_rejects_conflicting_fp8_recipe(
        self, mock_load_recipe, tmp_path
    ):
        """Mixed FP8 recipes are rejected because outer fp8_cfg drives padding."""
        from nemo_rl.models.megatron.setup import _apply_precision_config

        recipe_file = tmp_path / "te_precision.yaml"
        recipe_file.write_text("{}")
        model_cfg = SimpleNamespace(bf16=False, fp16=False)
        mock_load_recipe.return_value = self._quant_recipe(
            {
                "blockwise": {
                    "training_recipe": {"fp8_quantization_recipe": "blockwise"},
                }
            }
        )
        config = {
            "megatron_cfg": {
                "pipeline_dtype": "bfloat16",
                "te_precision_config_file": str(recipe_file),
                "fp8_cfg": {
                    "enabled": True,
                    "fp8": "e4m3",
                    "fp8_recipe": "mxfp8",
                    "fp8_param": False,
                },
            }
        }

        with (
            pytest.warns(UserWarning, match="fp8_cfg"),
            pytest.raises(ValueError, match="mixed FP8 precision recipes"),
        ):
            _apply_precision_config(model_cfg, config, torch.bfloat16)

    @patch("nemo_rl.models.megatron.setup.load_quantization_recipe")
    def test_te_precision_config_rejects_fp4_recipe_when_fp8_cfg_enabled(
        self, mock_load_recipe, tmp_path
    ):
        """FP4 precision recipes cannot share NeMo-RL's outer FP8 config."""
        from nemo_rl.models.megatron.setup import _apply_precision_config

        recipe_file = tmp_path / "te_precision.yaml"
        recipe_file.write_text("{}")
        model_cfg = SimpleNamespace(bf16=False, fp16=False)
        mock_load_recipe.return_value = self._quant_recipe(
            {
                "fp4": {
                    "training_recipe": {"fp4_quantization_recipe": "nvfp4"},
                }
            }
        )
        config = {
            "megatron_cfg": {
                "pipeline_dtype": "bfloat16",
                "te_precision_config_file": str(recipe_file),
                "fp8_cfg": {
                    "enabled": True,
                    "fp8": "e4m3",
                    "fp8_recipe": "mxfp8",
                    "fp8_param": False,
                },
            }
        }

        with (
            pytest.warns(UserWarning, match="fp8_cfg"),
            pytest.raises(ValueError, match="mixed FP4/FP8 precision recipes"),
        ):
            _apply_precision_config(model_cfg, config, torch.bfloat16)

    @patch("nemo_rl.models.megatron.setup.load_quantization_recipe")
    @pytest.mark.parametrize(
        ("zero_train_gen_mismatch", "fp8_cfg_param", "error_match"),
        [
            (True, True, None),
            (True, False, "only with megatron_cfg.fp8_cfg.fp8_param enabled"),
            (False, True, "sets fp8_param or fp4_param"),
            (False, False, "sets fp8_param or fp4_param"),
        ],
    )
    def test_te_precision_config_fp8_param_only_under_zero_kl(
        self,
        mock_load_recipe,
        tmp_path,
        zero_train_gen_mismatch,
        fp8_cfg_param,
        error_match,
    ):
        """A per-module fp8_param needs zero_train_gen_mismatch and fp8_cfg.fp8_param."""
        from nemo_rl.models.megatron.setup import _apply_precision_config

        recipe_file = tmp_path / "te_precision.yaml"
        recipe_file.write_text("{}")
        model_cfg = SimpleNamespace(bf16=False, fp16=False)
        block = {
            "fp8_quantization_recipe": "mxfp8",
            "fp8_param": True,
            "override_quantized_autocast": True,
            "override_nonquantized_autocast": True,
        }
        mock_load_recipe.return_value = self._quant_recipe(
            {"mxfp8": {"training_recipe": block, "evaluation_recipe": dict(block)}}
        )
        config = {
            "megatron_cfg": {
                "pipeline_dtype": "bfloat16",
                "te_precision_config_file": str(recipe_file),
                "zero_train_gen_mismatch": zero_train_gen_mismatch,
                "fp8_cfg": {
                    "enabled": True,
                    "fp8": "e4m3",
                    "fp8_recipe": "mxfp8",
                    "fp8_param": fp8_cfg_param,
                },
            }
        }

        with pytest.warns(UserWarning, match="fp8_cfg"):
            if error_match:
                with pytest.raises(ValueError, match=error_match):
                    _apply_precision_config(model_cfg, config, torch.bfloat16)
            else:
                _apply_precision_config(model_cfg, config, torch.bfloat16)

    @patch("nemo_rl.models.megatron.setup.load_quantization_recipe")
    @pytest.mark.parametrize(
        "flag",
        ["override_quantized_autocast", "override_nonquantized_autocast"],
    )
    @pytest.mark.parametrize("block", ["training_recipe", "evaluation_recipe"])
    @pytest.mark.parametrize("zero_train_gen_mismatch", [True, False])
    def test_zero_kl_mxfp8_requires_both_autocast_overrides(
        self, mock_load_recipe, tmp_path, flag, block, zero_train_gen_mismatch
    ):
        """Zero-KL MXFP8 needs both autocast overrides; other MXFP8 recipes do not."""
        from nemo_rl.models.megatron.setup import _apply_precision_config

        recipe_file = tmp_path / "te_precision.yaml"
        recipe_file.write_text("{}")
        model_cfg = SimpleNamespace(bf16=False, fp16=False)
        recipe = {
            "fp8_quantization_recipe": "mxfp8",
            "override_quantized_autocast": True,
            "override_nonquantized_autocast": True,
        }
        recipes = {
            "training_recipe": dict(recipe),
            "evaluation_recipe": dict(recipe),
        }
        recipes[block][flag] = False
        mock_load_recipe.return_value = self._quant_recipe({"mxfp8": recipes})
        config = {
            "megatron_cfg": {
                "pipeline_dtype": "bfloat16",
                "zero_train_gen_mismatch": zero_train_gen_mismatch,
                "te_precision_config_file": str(recipe_file),
                "fp8_cfg": {
                    "enabled": True,
                    "fp8": "e4m3",
                    "fp8_recipe": "mxfp8",
                    "fp8_param": False,
                },
            }
        }

        with pytest.warns(UserWarning, match="fp8_cfg"):
            if zero_train_gen_mismatch:
                with pytest.raises(ValueError, match=flag):
                    _apply_precision_config(model_cfg, config, torch.bfloat16)
            else:
                _apply_precision_config(model_cfg, config, torch.bfloat16)

    _MXFP8_BLOCK = {
        "fp8_quantization_recipe": "mxfp8",
        "override_quantized_autocast": True,
        "override_nonquantized_autocast": True,
    }

    @patch("nemo_rl.models.megatron.setup.load_quantization_recipe")
    @pytest.mark.parametrize(
        ("recipes", "mismatch"),
        [
            ({"training_recipe": _MXFP8_BLOCK, "evaluation_recipe": {}}, True),
            ({"training_recipe": {}, "evaluation_recipe": _MXFP8_BLOCK}, True),
            ({"training_recipe": _MXFP8_BLOCK}, False),
            (
                {"training_recipe": _MXFP8_BLOCK, "evaluation_recipe": _MXFP8_BLOCK},
                False,
            ),
            ({"training_recipe": {}, "evaluation_recipe": {}}, False),
        ],
        ids=["mxfp8-empty", "empty-mxfp8", "mxfp8-inherit", "mxfp8-mxfp8", "bf16-bf16"],
    )
    @pytest.mark.parametrize("zero_train_gen_mismatch", [True, False])
    def test_zero_kl_requires_matching_training_and_evaluation_precision(
        self, mock_load_recipe, tmp_path, recipes, mismatch, zero_train_gen_mismatch
    ):
        """An explicit empty evaluation_recipe is BF16, not inherited training."""
        from nemo_rl.models.megatron.setup import _apply_precision_config

        recipe_file = tmp_path / "te_precision.yaml"
        recipe_file.write_text("{}")
        model_cfg = SimpleNamespace(bf16=False, fp16=False)
        mock_load_recipe.return_value = self._quant_recipe(
            {"block": {k: dict(v) for k, v in recipes.items()}}
        )
        config = {
            "megatron_cfg": {
                "pipeline_dtype": "bfloat16",
                "zero_train_gen_mismatch": zero_train_gen_mismatch,
                "te_precision_config_file": str(recipe_file),
                "fp8_cfg": {
                    "enabled": True,
                    "fp8": "e4m3",
                    "fp8_recipe": "mxfp8",
                    "fp8_param": False,
                },
            }
        }

        with pytest.warns(UserWarning, match="fp8_cfg"):
            if zero_train_gen_mismatch and mismatch:
                with pytest.raises(ValueError, match="the same precision"):
                    _apply_precision_config(model_cfg, config, torch.bfloat16)
            else:
                _apply_precision_config(model_cfg, config, torch.bfloat16)

    @patch("nemo_rl.models.megatron.setup.load_quantization_recipe")
    @pytest.mark.parametrize(
        "megatron_cfg",
        [
            {"pipeline_dtype": "bfloat16"},
            {"pipeline_dtype": "bfloat16", "te_precision_config_file": None},
        ],
    )
    def test_skips_te_precision_config_when_not_configured(
        self, mock_load_recipe, megatron_cfg
    ):
        """An unset config key leaves quant_recipe untouched."""
        from nemo_rl.models.megatron.setup import _apply_precision_config

        model_cfg = SimpleNamespace(bf16=False, fp16=False)
        config = {"megatron_cfg": megatron_cfg}

        _apply_precision_config(model_cfg, config, torch.bfloat16)

        mock_load_recipe.assert_not_called()
        assert not hasattr(model_cfg, "quant_recipe")

    @patch("nemo_rl.models.megatron.setup.load_quantization_recipe")
    def test_te_precision_config_missing_file_raises(self, mock_load_recipe, tmp_path):
        """A nonexistent recipe path fails fast with a NeMo-RL-level error."""
        from nemo_rl.models.megatron.setup import _apply_precision_config

        model_cfg = SimpleNamespace(bf16=False, fp16=False)
        config = {
            "megatron_cfg": {
                "pipeline_dtype": "bfloat16",
                "te_precision_config_file": str(tmp_path / "absent.yaml"),
            }
        }

        with pytest.raises(FileNotFoundError, match="te_precision_config_file"):
            _apply_precision_config(model_cfg, config, torch.bfloat16)

        mock_load_recipe.assert_not_called()

    @patch("nemo_rl.models.megatron.setup.load_quantization_recipe")
    def test_te_precision_config_warns_when_fp8_cfg_also_enabled(
        self, mock_load_recipe, tmp_path
    ):
        """Setting both fp8_cfg and a precision recipe surfaces the precedence."""
        from nemo_rl.models.megatron.setup import _apply_precision_config

        recipe_file = tmp_path / "te_precision.yaml"
        recipe_file.write_text("{}")
        model_cfg = MagicMock(bf16=False, fp16=False)
        mock_load_recipe.return_value = self._quant_recipe({})
        config = {
            "megatron_cfg": {
                "pipeline_dtype": "bfloat16",
                "te_precision_config_file": str(recipe_file),
                "fp8_cfg": {
                    "enabled": True,
                    "fp8": "e4m3",
                    "fp8_recipe": "default",
                    "fp8_param": False,
                },
            }
        }

        with pytest.warns(UserWarning, match="fp8_cfg"):
            _apply_precision_config(model_cfg, config, torch.bfloat16)

        mock_load_recipe.assert_called_once_with(str(recipe_file))

    def test_te_precision_config_parses_real_recipe_file(self, tmp_path):
        """A real recipe file parses, and matchers need an explicit enabled flag."""
        from megatron.core.quantization.utils import load_quantization_recipe

        recipe_file = tmp_path / "te_precision.yaml"
        recipe_file.write_text(
            "configs:\n"
            "  mxfp8:\n"
            "    transformer_engine_config_type: TEQuantizationParams\n"
            "    training_recipe: {fp8_quantization_recipe: mxfp8}\n"
            "    evaluation_recipe: {}\n"
            "matchers:\n"
            "  all: {config: mxfp8, type: glob, pattern: '*', enabled: true}\n"
        )
        recipe = load_quantization_recipe(str(recipe_file))
        assert len(recipe.matchers) == 1
        assert "mxfp8" in recipe.configs

        # A matcher without `enabled: true` is dropped, so nothing matches.
        disabled_file = tmp_path / "disabled.yaml"
        disabled_file.write_text(
            "configs:\n"
            "  mxfp8:\n"
            "    transformer_engine_config_type: TEQuantizationParams\n"
            "    training_recipe: {fp8_quantization_recipe: mxfp8}\n"
            "matchers:\n"
            "  all: {config: mxfp8, type: glob, pattern: '*'}\n"
        )
        assert load_quantization_recipe(str(disabled_file)).matchers == []

    @patch("nemo_rl.models.megatron.setup.load_quantization_recipe")
    def test_te_precision_config_does_not_warn_when_fp8_cfg_disabled(
        self, mock_load_recipe, tmp_path
    ):
        """A disabled fp8_cfg does not conflict with a precision recipe."""
        from nemo_rl.models.megatron.setup import _apply_precision_config

        recipe_file = tmp_path / "te_precision.yaml"
        recipe_file.write_text("{}")
        model_cfg = MagicMock(bf16=False, fp16=False)
        mock_load_recipe.return_value = self._quant_recipe(
            {
                "blockwise": {
                    "training_recipe": {"fp8_quantization_recipe": "blockwise"},
                }
            }
        )
        config = {
            "megatron_cfg": {
                "pipeline_dtype": "bfloat16",
                "te_precision_config_file": str(recipe_file),
                "fp8_cfg": {"enabled": False},
            }
        }

        with warnings.catch_warnings(record=True) as warning_records:
            warnings.simplefilter("always")
            _apply_precision_config(model_cfg, config, torch.bfloat16)

        assert len(warning_records) == 0
        mock_load_recipe.assert_called_once_with(str(recipe_file))

    @pytest.mark.parametrize(
        ("fp8_recipe", "fp8_quantizer_factory"),
        [
            ("default", None),
            ("custom", "test_quantizers.create_quantizers"),
        ],
        ids=["factory-absent", "factory-present"],
    )
    def test_fp8_configuration(
        self, fp8_recipe: str, fp8_quantizer_factory: str | None
    ) -> None:
        """Test FP8 configuration."""
        from nemo_rl.models.megatron.setup import _apply_precision_config

        model_cfg = MagicMock()
        fp8_cfg = {
            "enabled": True,
            "fp8": "e4m3",
            "fp8_recipe": fp8_recipe,
            "fp8_param": False,
        }
        if fp8_quantizer_factory is not None:
            fp8_cfg["fp8_quantizer_factory"] = fp8_quantizer_factory
        config = {
            "megatron_cfg": {
                "pipeline_dtype": "bfloat16",
                "fp8_cfg": fp8_cfg,
            }
        }

        _apply_precision_config(model_cfg, config, torch.bfloat16)

        assert model_cfg.fp8 == "e4m3"
        assert model_cfg.fp8_recipe == fp8_recipe
        assert model_cfg.fp8_param is False
        assert model_cfg.fp8_quantizer_factory == fp8_quantizer_factory

    def test_fp4_configuration_uses_nvfp4_parameter_defaults(self):
        """Apply NVFP4 defaults without repeating them in the recipe."""
        from nemo_rl.models.megatron.setup import _apply_precision_config

        model_cfg = SimpleNamespace(fp8=None)
        config = {
            "megatron_cfg": {
                "pipeline_dtype": "bfloat16",
                "fp4_cfg": {
                    "enabled": True,
                    "fp4": "e2m1",
                },
            }
        }

        _apply_precision_config(model_cfg, config, torch.bfloat16)

        assert model_cfg.fp4 == "e2m1"
        assert model_cfg.fp4_recipe == "nvfp4"
        assert model_cfg.fp4_param is False
        assert model_cfg.fp8 is None

    def test_fp4_param_rejects_generation_refit(self):
        """Reject FP4 parameter storage when generation requires weight refit."""
        from nemo_rl.models.megatron.setup import _apply_precision_config

        config = {
            "generation": {"backend": "vllm"},
            "megatron_cfg": {
                "pipeline_dtype": "bfloat16",
                "fp4_cfg": {
                    "enabled": True,
                    "fp4": "e2m1",
                    "fp4_param": True,
                },
            },
        }

        with pytest.raises(ValueError, match="no FP4 parameter-and-scale export path"):
            _apply_precision_config(SimpleNamespace(), config, torch.bfloat16)

    def test_fp4_param_allows_training_without_refit(self):
        """Allow FP4 parameter storage when no generation refit is configured."""
        from nemo_rl.models.megatron.setup import _apply_precision_config

        model_cfg = SimpleNamespace(fp8=None)
        config = {
            "megatron_cfg": {
                "pipeline_dtype": "bfloat16",
                "fp4_cfg": {
                    "enabled": True,
                    "fp4": "e2m1",
                    "fp4_param": True,
                },
            }
        }

        _apply_precision_config(model_cfg, config, torch.bfloat16)

        assert model_cfg.fp4_param is True

    def test_fp8_and_fp4_are_mutually_exclusive(self):
        from nemo_rl.models.megatron.setup import _apply_precision_config

        with pytest.raises(ValueError, match="cannot both"):
            _apply_precision_config(
                SimpleNamespace(),
                {
                    "megatron_cfg": {
                        "pipeline_dtype": "bfloat16",
                        "fp8_cfg": {
                            "enabled": True,
                            "fp8": "e4m3",
                            "fp8_recipe": "default",
                            "fp8_param": False,
                        },
                        "fp4_cfg": {"enabled": True},
                    }
                },
                torch.bfloat16,
            )

    def test_fp4_requires_format_when_enabled(self):
        from nemo_rl.models.megatron.setup import _apply_precision_config

        with pytest.raises(KeyError, match="'fp4'"):
            _apply_precision_config(
                SimpleNamespace(),
                {
                    "megatron_cfg": {
                        "pipeline_dtype": "bfloat16",
                        "fp4_cfg": {"enabled": True},
                    }
                },
                torch.bfloat16,
            )

    def test_fp4_rejects_unknown_fields(self):
        from nemo_rl.models.megatron.setup import _apply_precision_config

        with pytest.raises(ValueError, match="extra_forbidden"):
            _apply_precision_config(
                SimpleNamespace(),
                {
                    "megatron_cfg": {
                        "pipeline_dtype": "bfloat16",
                        "fp4_cfg": {"enabled": False, "fp4_recipie": "nvfp4"},
                    }
                },
                torch.bfloat16,
            )

    def test_fp4_disabled_leaves_precision_unchanged(self):
        from nemo_rl.models.megatron.setup import _apply_precision_config

        model_cfg = SimpleNamespace()
        _apply_precision_config(
            model_cfg,
            {
                "megatron_cfg": {
                    "pipeline_dtype": "bfloat16",
                    "fp4_cfg": {"enabled": False},
                }
            },
            torch.bfloat16,
        )

        assert not hasattr(model_cfg, "fp4")

    @pytest.mark.parametrize(
        "policy_update",
        [
            {"precision": "float32"},
            {"quant_cfg": "examples/modelopt/quant_configs/nvfp4_experts.yaml"},
            {"megatron_cfg": {"fp4_cfg": {"enabled": False}}},
            {"megatron_cfg": {"fp4_cfg": {"fp4_recipe": "other"}}},
            {"megatron_cfg": {"env_vars": {"NVTE_BACKWARD_OVERRIDE": "dequantized"}}},
            {"megatron_cfg": {"te_precision_config_file": None}},
        ],
    )
    def test_nvfp4_pertoken_requires_validated_training_contract(self, policy_update):
        from pathlib import Path

        from nemo_rl.models.megatron.setup import _apply_precision_config

        config = {
            "precision": "bfloat16",
            "generation": {
                "backend": "vllm",
                "nvfp4_pertoken_rollout": {"enabled": True},
            },
            "megatron_cfg": {
                "pipeline_dtype": "bfloat16",
                "fp4_cfg": {
                    "enabled": True,
                    "fp4": "e2m1",
                },
                "env_vars": {
                    "NVTE_NVFP4_ROW_SCALED_ACTIVATION": "1",
                    "NVTE_NVFP4_DISABLE_RHT": "1",
                    "NVTE_NVFP4_DISABLE_2D_QUANTIZATION": "1",
                    "NVTE_BACKWARD_OVERRIDE": "dequantized",
                },
                "te_precision_config_file": str(
                    Path(__file__).resolve().parents[4]
                    / "examples/te_precision/attn_bf16_mlp_nvfp4.yaml"
                ),
            },
        }
        if "precision" in policy_update:
            config["precision"] = policy_update["precision"]
        if "quant_cfg" in policy_update:
            config["quant_cfg"] = policy_update["quant_cfg"]
        if "megatron_cfg" in policy_update:
            for key, value in policy_update["megatron_cfg"].items():
                if key == "fp4_cfg":
                    config["megatron_cfg"]["fp4_cfg"].update(value)
                else:
                    config["megatron_cfg"][key] = value

        with pytest.raises(ValueError, match="requires policy.precision"):
            _apply_precision_config(_nvfp4_model_config(), config, torch.bfloat16)

    @patch("nemo_rl.models.megatron.setup.load_quantization_recipe")
    def test_nvfp4_pertoken_accepts_complete_training_contract(self, mock_load_recipe):
        from pathlib import Path

        from megatron.core.quantization.utils import load_quantization_recipe

        from nemo_rl.models.megatron.setup import _apply_precision_config

        mock_load_recipe.side_effect = load_quantization_recipe

        model_cfg = _nvfp4_model_config()
        config = {
            "precision": "bfloat16",
            "generation": {
                "backend": "vllm",
                "nvfp4_pertoken_rollout": {
                    "enabled": True,
                    # The driver derives and writes this before workers start;
                    # the trainer only verifies it against its own MCore config.
                    "additional_ignore": _EXPECTED_BF16_BOUNDARY,
                },
            },
            "megatron_cfg": {
                "pipeline_dtype": "bfloat16",
                "fp4_cfg": {"enabled": True, "fp4": "e2m1"},
                "first_last_layers_bf16": True,
                "num_layers_at_start_in_bf16": 2,
                "num_layers_at_end_in_bf16": 4,
                "te_precision_config_file": str(
                    Path(__file__).resolve().parents[4]
                    / "examples/te_precision/attn_bf16_mlp_nvfp4.yaml"
                ),
                "env_vars": {
                    "NVTE_NVFP4_ROW_SCALED_ACTIVATION": "1",
                    "NVTE_NVFP4_DISABLE_RHT": "1",
                    "NVTE_NVFP4_DISABLE_2D_QUANTIZATION": "1",
                    "NVTE_BACKWARD_OVERRIDE": "dequantized",
                },
            },
        }

        _apply_precision_config(model_cfg, config, torch.bfloat16)

        assert (
            config["generation"]["nvfp4_pertoken_rollout"]["additional_ignore"]
            == _EXPECTED_BF16_BOUNDARY
        )
        mock_load_recipe.assert_called_once_with(
            config["megatron_cfg"]["te_precision_config_file"]
        )

    @pytest.fixture
    def nvfp4_policy(self, tmp_path: Path) -> dict[str, Any]:
        recipe_path = tmp_path / "precision.yaml"
        recipe_path.write_text(
            (
                Path(__file__).resolve().parents[4]
                / "examples/te_precision/attn_bf16_mlp_nvfp4.yaml"
            ).read_text()
        )
        return {
            "precision": "bfloat16",
            "generation": {
                "backend": "vllm",
                "nvfp4_pertoken_rollout": {"enabled": True},
            },
            "megatron_cfg": {
                "pipeline_dtype": "bfloat16",
                "fp4_cfg": {"enabled": True, "fp4": "e2m1"},
                "te_precision_config_file": str(recipe_path),
                "env_vars": {
                    "NVTE_NVFP4_ROW_SCALED_ACTIVATION": "1",
                    "NVTE_NVFP4_DISABLE_RHT": "1",
                    "NVTE_NVFP4_DISABLE_2D_QUANTIZATION": "1",
                    "NVTE_BACKWARD_OVERRIDE": "dequantized",
                },
            },
        }

    @pytest.mark.parametrize(
        "variable",
        [
            "NVTE_NVFP4_ROW_SCALED_ACTIVATION",
            "NVTE_NVFP4_DISABLE_RHT",
            "NVTE_NVFP4_DISABLE_2D_QUANTIZATION",
            "NVTE_BACKWARD_OVERRIDE",
        ],
    )
    @pytest.mark.parametrize("value", [None, "0"])
    def test_nvfp4_pertoken_requires_each_env_variable(
        self, nvfp4_policy: dict[str, Any], variable: str, value: str | None
    ) -> None:
        from nemo_rl.models.megatron.setup import _apply_precision_config

        env_vars = nvfp4_policy["megatron_cfg"]["env_vars"]
        expected = env_vars.pop(variable)
        if value is not None:
            env_vars[variable] = value
        with pytest.raises(ValueError, match="invalid env values") as exc_info:
            _apply_precision_config(_nvfp4_model_config(), nvfp4_policy, torch.bfloat16)
        message = str(exc_info.value)
        assert f"{variable}={expected}" in message
        assert f"invalid env values: {{{variable!r}: {value!r}}}" in message
        for key, required in env_vars.items():
            if key != variable:
                assert f"{key}={required}" in message

    def test_nvfp4_pertoken_stochastic_rounding_flag_is_optional(
        self, nvfp4_policy: dict[str, Any]
    ) -> None:
        from nemo_rl.models.megatron.setup import _apply_precision_config

        assert (
            "NVTE_NVFP4_DISABLE_STOCHASTIC_ROUNDING"
            not in nvfp4_policy["megatron_cfg"]["env_vars"]
        )
        _apply_precision_config(_nvfp4_model_config(), nvfp4_policy, torch.bfloat16)

    @pytest.mark.parametrize("evaluation", [False, True])
    def test_nvfp4_pertoken_accepts_arbitrary_recipe_keys(
        self, nvfp4_policy: dict[str, Any], evaluation: bool
    ) -> None:
        from nemo_rl.models.megatron.setup import _apply_precision_config

        recipe_path = Path(nvfp4_policy["megatron_cfg"]["te_precision_config_file"])
        recipe = yaml.safe_load(recipe_path.read_text())
        for old, new in (("bf16", "high_precision"), ("nvfp4", "expert_precision")):
            recipe["configs"][new] = recipe["configs"].pop(old)
            if evaluation:
                recipe["configs"][new]["evaluation_recipe"] = recipe["configs"][new][
                    "training_recipe"
                ].copy()
            for matcher in recipe["matchers"].values():
                if matcher["config"] == old:
                    matcher["config"] = new
        recipe_path.write_text(yaml.safe_dump(recipe, sort_keys=False))
        _apply_precision_config(_nvfp4_model_config(), nvfp4_policy, torch.bfloat16)

    @pytest.mark.parametrize("catchall_first", [False, True])
    def test_nvfp4_pertoken_rejects_missing_or_misordered_catchall(
        self, nvfp4_policy: dict[str, Any], catchall_first: bool
    ) -> None:
        from nemo_rl.models.megatron.setup import _apply_precision_config

        recipe_path = Path(nvfp4_policy["megatron_cfg"]["te_precision_config_file"])
        recipe = yaml.safe_load(recipe_path.read_text())
        catchall = recipe["matchers"].pop("fallthrough_bf16")
        if catchall_first:
            recipe["matchers"] = {"fallthrough_bf16": catchall, **recipe["matchers"]}
        recipe_path.write_text(yaml.safe_dump(recipe, sort_keys=False))
        with pytest.raises(ValueError, match="mismatches") as exc_info:
            _apply_precision_config(_nvfp4_model_config(), nvfp4_policy, torch.bfloat16)
        message = str(exc_info.value)
        for mode in ("training", "evaluation"):
            if catchall_first:
                assert (
                    f"mlp.experts.linear_fc1 ({mode}): expected nvfp4, got bf16"
                    in message
                )
            else:
                assert f"mlp.linear_fc1 ({mode}): expected bf16, got nvfp4" in message
                assert (
                    f"mlp.shared_experts.linear_fc2 ({mode}): expected bf16, got nvfp4"
                    in message
                )

    @pytest.mark.parametrize("mode", ["training", "evaluation"])
    @pytest.mark.parametrize(
        "module_path",
        [
            "self_attention.linear_qkv",
            "mlp.linear_fc1",
            "mlp.shared_experts.linear_fc2",
        ],
    )
    @pytest.mark.parametrize("precision", ["nvfp4", "mxfp8"])
    def test_nvfp4_pertoken_rejects_quantized_protected_modules(
        self, nvfp4_policy: dict[str, Any], mode: str, module_path: str, precision: str
    ) -> None:
        from nemo_rl.models.megatron.setup import _apply_precision_config

        recipe_path = Path(nvfp4_policy["megatron_cfg"]["te_precision_config_file"])
        recipe = yaml.safe_load(recipe_path.read_text())
        recipe["configs"]["bad_precision"] = {
            "transformer_engine_config_type": "TEQuantizationParams",
            "training_recipe": {},
        }
        field = (
            "fp4_quantization_recipe"
            if precision == "nvfp4"
            else "fp8_quantization_recipe"
        )
        recipe["configs"]["bad_precision"][f"{mode}_recipe"] = {field: precision}
        recipe["matchers"] = {
            "bad_override": {
                "config": "bad_precision",
                "type": "glob",
                "pattern": f"*.{module_path}",
                "enabled": True,
            },
            **recipe["matchers"],
        }
        recipe_path.write_text(yaml.safe_dump(recipe, sort_keys=False))
        with pytest.raises(ValueError, match="mismatches") as exc_info:
            _apply_precision_config(_nvfp4_model_config(), nvfp4_policy, torch.bfloat16)
        message = str(exc_info.value)
        assert f"{module_path} ({mode}): expected bf16, got" in message
        assert precision in message
        if mode == "evaluation":
            assert "(training)" not in message

    @pytest.mark.parametrize("mode", ["training", "evaluation"])
    def test_nvfp4_pertoken_rejects_bf16_without_autocast_override(
        self, nvfp4_policy: dict[str, Any], mode: str
    ) -> None:
        from nemo_rl.models.megatron.setup import _apply_precision_config

        recipe_path = Path(nvfp4_policy["megatron_cfg"]["te_precision_config_file"])
        recipe = yaml.safe_load(recipe_path.read_text())
        recipe["configs"]["bf16"][f"{mode}_recipe"] = {
            "override_quantized_autocast": False
        }
        recipe_path.write_text(yaml.safe_dump(recipe, sort_keys=False))
        with pytest.raises(ValueError, match="mismatches") as exc_info:
            _apply_precision_config(_nvfp4_model_config(), nvfp4_policy, torch.bfloat16)
        assert f"self_attention.linear_qkv ({mode}): expected bf16, got nvfp4" in str(
            exc_info.value
        )

    @pytest.mark.parametrize(
        "evaluation_recipe", [{}, {"fp8_quantization_recipe": "mxfp8"}]
    )
    def test_nvfp4_pertoken_rejects_non_nvfp4_expert_evaluation(
        self, nvfp4_policy: dict[str, Any], evaluation_recipe: dict[str, str]
    ) -> None:
        from nemo_rl.models.megatron.setup import _apply_precision_config

        recipe_path = Path(nvfp4_policy["megatron_cfg"]["te_precision_config_file"])
        recipe = yaml.safe_load(recipe_path.read_text())
        recipe["configs"]["nvfp4"]["evaluation_recipe"] = evaluation_recipe
        recipe_path.write_text(yaml.safe_dump(recipe, sort_keys=False))
        with pytest.raises(ValueError, match="mismatches") as exc_info:
            _apply_precision_config(_nvfp4_model_config(), nvfp4_policy, torch.bfloat16)
        message = str(exc_info.value)
        assert "mlp.experts.linear_fc1 (evaluation): expected nvfp4, got" in message
        assert "(training)" not in message

    def test_nvfp4_pertoken_rejects_unnormalized_rollout_boundary(self):
        """A missed driver-side normalization must fail here, not run split.

        ``normalize_nvfp4_pertoken_policy_config`` has to run on every entry
        point. If one is missed the rollout arrives with no BF16 boundary while
        the trainer keeps first/last layers in BF16, so the two would disagree
        on precision with nothing to signal it.
        """
        from pathlib import Path

        from nemo_rl.models.megatron.setup import _apply_precision_config

        model_cfg = _nvfp4_model_config()
        config = {
            "precision": "bfloat16",
            "generation": {
                "backend": "vllm",
                "nvfp4_pertoken_rollout": {"enabled": True},
            },
            "megatron_cfg": {
                "pipeline_dtype": "bfloat16",
                "fp4_cfg": {"enabled": True, "fp4": "e2m1"},
                "first_last_layers_bf16": True,
                "num_layers_at_start_in_bf16": 2,
                "num_layers_at_end_in_bf16": 4,
                "te_precision_config_file": str(
                    Path(__file__).resolve().parents[4]
                    / "examples/te_precision/attn_bf16_mlp_nvfp4.yaml"
                ),
                "env_vars": {
                    "NVTE_NVFP4_ROW_SCALED_ACTIVATION": "1",
                    "NVTE_NVFP4_DISABLE_RHT": "1",
                    "NVTE_NVFP4_DISABLE_2D_QUANTIZATION": "1",
                    "NVTE_BACKWARD_OVERRIDE": "dequantized",
                },
            },
        }

        with pytest.raises(ValueError, match="did not run for this entry point"):
            _apply_precision_config(model_cfg, config, torch.bfloat16)

    def test_first_and_last_bf16_layers_are_forwarded(self):
        from nemo_rl.models.megatron.setup import _apply_precision_config

        model_cfg = SimpleNamespace()
        _apply_precision_config(
            model_cfg,
            {
                "megatron_cfg": {
                    "pipeline_dtype": "bfloat16",
                    "first_last_layers_bf16": True,
                    "num_layers_at_start_in_bf16": 2,
                    "num_layers_at_end_in_bf16": 4,
                }
            },
            torch.bfloat16,
        )

        assert model_cfg.first_last_layers_bf16 is True
        assert model_cfg.num_layers_at_start_in_bf16 == 2
        assert model_cfg.num_layers_at_end_in_bf16 == 4


@pytest.mark.mcore
class TestApplyPerformanceConfig:
    """Tests for _apply_performance_config function."""

    @staticmethod
    def _config(*, attention_backend=None):
        megatron_cfg = {
            "activation_checkpointing": False,
            "apply_rope_fusion": False,
            "bias_activation_fusion": False,
            "gradient_accumulation_fusion": False,
            "use_fused_weighted_squared_relu": False,
        }
        if attention_backend is not None:
            megatron_cfg["attention_backend"] = attention_backend
        return {"megatron_cfg": megatron_cfg}

    def test_cuda_graph_training_values_are_forwarded(self):
        """Explicit training CUDA Graph settings are normalized on assignment."""
        from megatron.core.transformer.enums import CudaGraphModule

        from nemo_rl.models.megatron.setup import _apply_performance_config

        model_cfg = SimpleNamespace(
            gated_linear_unit=True,
            cuda_graph_modules=["attn"],
            cuda_graph_warmup_steps=1,
        )
        config = {
            "megatron_cfg": {
                "activation_checkpointing": False,
                "apply_rope_fusion": False,
                "bias_activation_fusion": False,
                "gradient_accumulation_fusion": False,
                "use_fused_weighted_squared_relu": False,
                "cuda_graph_modules": ["attn", "mlp"],
                "cuda_graph_warmup_steps": 3,
            }
        }

        _apply_performance_config(model_cfg, config)

        assert model_cfg.cuda_graph_modules == [
            CudaGraphModule.attn,
            CudaGraphModule.mlp,
        ]
        assert model_cfg.cuda_graph_warmup_steps == 3

    def test_omitted_cuda_graph_training_values_preserve_model_config(self):
        """Omitted training CUDA Graph settings retain Megatron-Core values."""
        from nemo_rl.models.megatron.setup import _apply_performance_config

        model_cfg = SimpleNamespace(
            gated_linear_unit=True,
            cuda_graph_modules=["attn"],
            cuda_graph_warmup_steps=1,
        )
        config = {
            "megatron_cfg": {
                "activation_checkpointing": False,
                "apply_rope_fusion": False,
                "bias_activation_fusion": False,
                "gradient_accumulation_fusion": False,
                "use_fused_weighted_squared_relu": False,
            }
        }

        _apply_performance_config(model_cfg, config)

        assert model_cfg.cuda_graph_modules == ["attn"]
        assert model_cfg.cuda_graph_warmup_steps == 1

    @pytest.mark.parametrize(
        ("configured", "expected"),
        [
            ({}, 2),
            ({"flash_attention_version": None}, 2),
            ({"flash_attention_version": 2}, 2),
            ({"flash_attention_version": 3}, 3),
            ({"flash_attention_version": 4}, 4),
        ],
    )
    def test_flash_attention_version_defaults_to_fa2(self, configured, expected):
        """Unset means FA2 (not TE's auto choice, which would be FA4); explicit wins."""
        from nemo_rl.models.megatron.setup import _apply_performance_config

        model_cfg = SimpleNamespace(gated_linear_unit=True)
        config = self._config()
        config["megatron_cfg"].update(configured)

        _apply_performance_config(model_cfg, config)

        assert model_cfg.flash_attention_version == expected

    def test_basic_performance_config(self):
        """Test applying basic performance configuration."""
        from nemo_rl.models.megatron.setup import _apply_performance_config

        model_cfg = MagicMock()
        model_cfg.gated_linear_unit = True
        config = {
            "megatron_cfg": {
                "activation_checkpointing": False,
                "apply_rope_fusion": True,
                "bias_activation_fusion": True,
                "gradient_accumulation_fusion": False,
                "use_fused_weighted_squared_relu": False,
            }
        }

        _apply_performance_config(model_cfg, config)

        assert model_cfg.parallel_output is True
        assert model_cfg.apply_rope_fusion is True
        assert model_cfg.bias_activation_fusion is True

    def test_activation_checkpointing_enabled(self):
        """Test activation checkpointing configuration."""
        from nemo_rl.models.megatron.setup import _apply_performance_config

        model_cfg = MagicMock()
        model_cfg.gated_linear_unit = True
        config = {
            "megatron_cfg": {
                "activation_checkpointing": True,
                "apply_rope_fusion": False,
                "bias_activation_fusion": False,
                "gradient_accumulation_fusion": False,
                "use_fused_weighted_squared_relu": False,
            }
        }

        _apply_performance_config(model_cfg, config)

        assert model_cfg.recompute_granularity == "full"
        assert model_cfg.recompute_method == "uniform"
        assert model_cfg.recompute_num_layers == 1

    def test_expanded_omni_defaults_to_auto_attention(self, monkeypatch):
        """Expanded Omni uses backend dispatch without relying on a recipe."""
        from megatron.core.transformer.enums import AttnBackend

        from nemo_rl.models.megatron.setup import _apply_performance_config

        for variable in ("NVTE_FUSED_ATTN", "NVTE_FLASH_ATTN", "NVTE_UNFUSED_ATTN"):
            monkeypatch.setenv(variable, "1")

        model_cfg = SimpleNamespace(
            gated_linear_unit=True,
            attention_backend=AttnBackend.flash,
            nemotron_omni_contract="expanded_sequence_v1",
        )
        _apply_performance_config(model_cfg, self._config())

        assert model_cfg.attention_backend is AttnBackend.auto
        for variable in ("NVTE_FUSED_ATTN", "NVTE_FLASH_ATTN", "NVTE_UNFUSED_ATTN"):
            assert variable not in os.environ

    @pytest.mark.parametrize("attention_backend", ["auto", "flash", "unfused"])
    def test_expanded_omni_preserves_supported_explicit_attention_backend(
        self, attention_backend
    ):
        """Expanded Omni preserves an explicitly selected attention backend."""
        from megatron.core.transformer.enums import AttnBackend

        from nemo_rl.models.megatron.setup import _apply_performance_config

        model_cfg = SimpleNamespace(
            gated_linear_unit=True,
            attention_backend=AttnBackend.flash,
            nemotron_omni_contract="expanded_sequence_v1",
        )
        _apply_performance_config(
            model_cfg, self._config(attention_backend=attention_backend)
        )

        assert model_cfg.attention_backend is AttnBackend[attention_backend]

    @pytest.mark.parametrize(
        "model_contract",
        [None, "llava_collapse_expand_v1"],
        ids=["non-omni", "legacy-llava"],
    )
    def test_non_expanded_model_preserves_provider_attention_backend(
        self, model_contract
    ):
        """Models outside the expanded Omni contract retain provider defaults."""
        from megatron.core.transformer.enums import AttnBackend

        from nemo_rl.models.megatron.setup import _apply_performance_config

        model_cfg = SimpleNamespace(
            gated_linear_unit=True,
            attention_backend=AttnBackend.flash,
            nemotron_omni_contract=model_contract,
        )
        _apply_performance_config(model_cfg, self._config())

        assert model_cfg.attention_backend is AttnBackend.flash

    def test_invalid_attention_backend_raises(self):
        """Invalid explicit backends retain the generic validation behavior."""
        from nemo_rl.models.megatron.setup import _apply_performance_config

        model_cfg = SimpleNamespace(gated_linear_unit=True)
        with pytest.raises(ValueError, match="Invalid attention backend"):
            _apply_performance_config(
                model_cfg, self._config(attention_backend="invalid")
            )

    def test_activation_func_required_when_not_gated(self):
        """Test that activation_func is required when not using gated_linear_unit."""
        from nemo_rl.models.megatron.setup import _apply_performance_config

        model_cfg = MagicMock()
        model_cfg.gated_linear_unit = False
        model_cfg.activation_func = None
        config = {
            "megatron_cfg": {
                "activation_checkpointing": False,
                "apply_rope_fusion": False,
                "bias_activation_fusion": False,
                "gradient_accumulation_fusion": False,
                "use_fused_weighted_squared_relu": False,
            }
        }

        with pytest.raises(AssertionError) as exc_info:
            _apply_performance_config(model_cfg, config)

        assert "activation_func must be set" in str(exc_info.value)

    def test_fine_grained_activation_offloading_enabled(self):
        """Test happy path: enabled with non-empty offload_modules list."""
        from nemo_rl.models.megatron.setup import _apply_performance_config

        model_cfg = MagicMock()
        model_cfg.gated_linear_unit = True
        model_cfg.num_moe_experts = 8
        offload_modules = ["mlp_norm", "moe_act"]
        config = {
            "megatron_cfg": {
                "activation_checkpointing": False,
                "apply_rope_fusion": False,
                "bias_activation_fusion": False,
                "gradient_accumulation_fusion": False,
                "use_fused_weighted_squared_relu": False,
                "fine_grained_activation_offloading": True,
                "offload_modules": offload_modules,
            }
        }

        _apply_performance_config(model_cfg, config)

        assert model_cfg.fine_grained_activation_offloading is True
        assert model_cfg.offload_modules == offload_modules

    def test_absent_offloading_flag_leaves_attrs_unset(self):
        """When the key is absent and the provider has no offload attrs, none are added."""
        from nemo_rl.models.megatron.setup import _apply_performance_config

        model_cfg = SimpleNamespace(gated_linear_unit=True)
        config = {
            "megatron_cfg": {
                "activation_checkpointing": False,
                "apply_rope_fusion": False,
                "bias_activation_fusion": False,
                "gradient_accumulation_fusion": False,
                "use_fused_weighted_squared_relu": False,
            }
        }

        _apply_performance_config(model_cfg, config)

        assert not hasattr(model_cfg, "fine_grained_activation_offloading")
        assert not hasattr(model_cfg, "offload_modules")

    def test_missing_offloading_flag_preserves_provider_values(self):
        """An omitted setting does not overwrite the provider's offload configuration."""
        from nemo_rl.models.megatron.setup import _apply_performance_config

        offload_modules = ["core_attn"]
        model_cfg = SimpleNamespace(
            gated_linear_unit=True,
            fine_grained_activation_offloading=True,
            offload_modules=offload_modules,
        )

        _apply_performance_config(model_cfg, self._config())

        assert model_cfg.fine_grained_activation_offloading is True
        assert model_cfg.offload_modules == offload_modules

    def test_explicitly_disabled_offloading_clears_provider_values(self):
        """An explicit false overrides enabled provider values from a checkpoint."""
        from nemo_rl.models.megatron.setup import _apply_performance_config

        config = self._config()
        config["megatron_cfg"].update(
            {
                "fine_grained_activation_offloading": False,
                "offload_modules": None,
            }
        )
        model_cfg = SimpleNamespace(
            gated_linear_unit=True,
            fine_grained_activation_offloading=True,
            offload_modules=["core_attn"],
        )

        _apply_performance_config(model_cfg, config)

        assert model_cfg.fine_grained_activation_offloading is False
        assert model_cfg.offload_modules == []

    @pytest.mark.parametrize(
        "offload_modules",
        [[], None, "moe_act", 42],
        ids=["empty_list", "none", "string", "int"],
    )
    def test_fine_grained_activation_offloading_invalid_modules_raises(
        self, offload_modules
    ):
        """offload_modules must be a non-empty list when feature is enabled."""
        from nemo_rl.models.megatron.setup import _apply_performance_config

        model_cfg = MagicMock()
        model_cfg.gated_linear_unit = True
        config = {
            "megatron_cfg": {
                "activation_checkpointing": False,
                "apply_rope_fusion": False,
                "bias_activation_fusion": False,
                "gradient_accumulation_fusion": False,
                "use_fused_weighted_squared_relu": False,
                "fine_grained_activation_offloading": True,
                "offload_modules": offload_modules,
            }
        }

        with pytest.raises(
            ValueError, match="offload_modules must be a non-empty list"
        ):
            _apply_performance_config(model_cfg, config)

    def test_fine_grained_activation_offloading_missing_modules_raises(self):
        """When enabled but offload_modules key is absent, defaults to None → raises."""
        from nemo_rl.models.megatron.setup import _apply_performance_config

        model_cfg = MagicMock()
        model_cfg.gated_linear_unit = True
        config = {
            "megatron_cfg": {
                "activation_checkpointing": False,
                "apply_rope_fusion": False,
                "bias_activation_fusion": False,
                "gradient_accumulation_fusion": False,
                "use_fused_weighted_squared_relu": False,
                "fine_grained_activation_offloading": True,
            }
        }

        with pytest.raises(
            ValueError, match="offload_modules must be a non-empty list"
        ):
            _apply_performance_config(model_cfg, config)

    @pytest.mark.parametrize(
        "offload_module",
        ["expert_fc1", "moe_act", "fused_group_mlp"],
    )
    def test_moe_only_offload_module_rejected_for_dense_model(self, offload_module):
        """MoE-only offload modules cannot silently no-op for dense models."""
        from nemo_rl.models.megatron.setup import _apply_performance_config

        config = self._config()
        config["megatron_cfg"].update(
            {
                "fine_grained_activation_offloading": True,
                "offload_modules": [offload_module],
            }
        )
        model_cfg = SimpleNamespace(gated_linear_unit=True, num_moe_experts=None)

        with pytest.raises(ValueError, match="requires a MoE model"):
            _apply_performance_config(model_cfg, config)

    def test_recompute_granularity_full_explicit(self):
        """granularity='full' sets uniform method with 1 layer."""
        from nemo_rl.models.megatron.setup import _apply_performance_config

        model_cfg = MagicMock()
        model_cfg.gated_linear_unit = True
        config = {
            "megatron_cfg": {
                "activation_checkpointing": True,
                "recompute_granularity": "full",
                "apply_rope_fusion": False,
                "bias_activation_fusion": False,
                "gradient_accumulation_fusion": False,
                "use_fused_weighted_squared_relu": False,
            }
        }

        _apply_performance_config(model_cfg, config)

        assert model_cfg.recompute_granularity == "full"
        assert model_cfg.recompute_method == "uniform"
        assert model_cfg.recompute_num_layers == 1

    def test_recompute_granularity_selective_with_modules(self):
        """granularity='selective' with explicit modules sets recompute_modules."""
        from nemo_rl.models.megatron.setup import _apply_performance_config

        model_cfg = MagicMock()
        model_cfg.gated_linear_unit = True
        modules = ["core_attn", "moe_act"]
        config = {
            "megatron_cfg": {
                "activation_checkpointing": True,
                "recompute_granularity": "selective",
                "recompute_modules": modules,
                "apply_rope_fusion": False,
                "bias_activation_fusion": False,
                "gradient_accumulation_fusion": False,
                "use_fused_weighted_squared_relu": False,
            }
        }

        _apply_performance_config(model_cfg, config)

        assert model_cfg.recompute_granularity == "selective"
        assert model_cfg.recompute_modules == modules

    def test_recompute_granularity_selective_without_modules_uses_mcore_default(self):
        """granularity='selective' without recompute_modules leaves attr untouched (MCore default applies)."""
        from nemo_rl.models.megatron.setup import _apply_performance_config

        model_cfg = MagicMock(spec=["gated_linear_unit"])
        model_cfg.gated_linear_unit = True
        config = {
            "megatron_cfg": {
                "activation_checkpointing": True,
                "recompute_granularity": "selective",
                "apply_rope_fusion": False,
                "bias_activation_fusion": False,
                "gradient_accumulation_fusion": False,
                "use_fused_weighted_squared_relu": False,
            }
        }

        _apply_performance_config(model_cfg, config)

        assert model_cfg.recompute_granularity == "selective"
        assert not hasattr(model_cfg, "recompute_modules")
        assert not hasattr(model_cfg, "recompute_method")
        assert not hasattr(model_cfg, "recompute_num_layers")

    def test_recompute_granularity_invalid_raises(self):
        """Invalid granularity raises ValueError with a helpful message."""
        from nemo_rl.models.megatron.setup import _apply_performance_config

        model_cfg = MagicMock()
        model_cfg.gated_linear_unit = True
        config = {
            "megatron_cfg": {
                "activation_checkpointing": True,
                "recompute_granularity": "block",
                "apply_rope_fusion": False,
                "bias_activation_fusion": False,
                "gradient_accumulation_fusion": False,
                "use_fused_weighted_squared_relu": False,
            }
        }

        with pytest.raises(ValueError, match="Invalid recompute_granularity"):
            _apply_performance_config(model_cfg, config)


@pytest.mark.mcore
class TestValidateOptimizerConfig:
    """Tests for _validate_optimizer_config function."""

    @pytest.mark.parametrize("optimizer", ["adam", "sgd"])
    def test_cpu_offload_accepts_fractional_offload(self, optimizer):
        """Supported optimizers delegate fractional offload to MCore."""
        from nemo_rl.models.megatron.setup import _validate_optimizer_config

        config = {
            "megatron_cfg": {
                "optimizer": {
                    "optimizer": optimizer,
                    "use_distributed_optimizer": True,
                    "optimizer_cpu_offload": True,
                    "optimizer_offload_fraction": 0.5,
                    "overlap_cpu_optimizer_d2h_h2d": False,
                }
            }
        }

        _validate_optimizer_config(config)

    @pytest.mark.parametrize("fraction", [-0.1, 0.0, 1.1])
    def test_cpu_offload_rejects_invalid_fraction(self, fraction):
        """Enabled CPU offload requires a fraction in the interval (0, 1]."""
        from nemo_rl.models.megatron.setup import _validate_optimizer_config

        config = {
            "megatron_cfg": {
                "optimizer": {
                    "optimizer_cpu_offload": True,
                    "optimizer_offload_fraction": fraction,
                    "overlap_cpu_optimizer_d2h_h2d": False,
                }
            }
        }

        with pytest.raises(ValueError, match=r"0 < optimizer_offload_fraction <= 1"):
            _validate_optimizer_config(config)

    def test_cpu_offload_with_full_fraction(self):
        """Test that CPU offload works with full fraction."""
        from nemo_rl.models.megatron.setup import _validate_optimizer_config

        config = {
            "megatron_cfg": {
                "optimizer": {
                    "optimizer": "adam",
                    "use_distributed_optimizer": True,
                    "optimizer_cpu_offload": True,
                    "optimizer_offload_fraction": 1.0,
                    "overlap_cpu_optimizer_d2h_h2d": False,
                }
            }
        }

        # Should not raise
        _validate_optimizer_config(config)

    def test_cpu_offload_requires_distributed_optimizer(self):
        """CPU offload is unsupported by the non-distributed BF16 wrapper."""
        from nemo_rl.models.megatron.setup import _validate_optimizer_config

        config = {
            "megatron_cfg": {
                "optimizer": {
                    "use_distributed_optimizer": False,
                    "optimizer_cpu_offload": True,
                    "optimizer_offload_fraction": 0.5,
                    "overlap_cpu_optimizer_d2h_h2d": False,
                }
            }
        }

        with pytest.raises(
            ValueError,
            match="optimizer_cpu_offload=True requires use_distributed_optimizer=True",
        ):
            _validate_optimizer_config(config)

    @pytest.mark.parametrize("optimizer", ["lion", "muon"])
    def test_cpu_offload_rejects_optimizers_without_hybrid_device_support(
        self, optimizer
    ):
        """Pinned MCore only constructs HybridDeviceOptimizer for Adam and SGD."""
        from nemo_rl.models.megatron.setup import _validate_optimizer_config

        config = {
            "megatron_cfg": {
                "optimizer": {
                    "optimizer": optimizer,
                    "use_distributed_optimizer": True,
                    "optimizer_cpu_offload": True,
                    "optimizer_offload_fraction": 0.5,
                    "overlap_cpu_optimizer_d2h_h2d": False,
                }
            }
        }

        with pytest.raises(
            ValueError,
            match="optimizer_cpu_offload=True requires optimizer to be adam or sgd",
        ):
            _validate_optimizer_config(config)

    def test_no_cpu_offload(self):
        """Test configuration without CPU offload."""
        from nemo_rl.models.megatron.setup import _validate_optimizer_config

        config = {
            "megatron_cfg": {
                "optimizer": {
                    "optimizer_cpu_offload": False,
                    "optimizer_offload_fraction": 0.5,  # Should be ignored
                    "overlap_cpu_optimizer_d2h_h2d": False,
                }
            }
        }

        # Should not raise
        _validate_optimizer_config(config)

    def test_missing_transfer_overlap_uses_disabled_default(self):
        """Older configs may omit the newly exposed transfer-overlap setting."""
        from nemo_rl.models.megatron.setup import _validate_optimizer_config

        config = {
            "megatron_cfg": {
                "optimizer": {
                    "use_distributed_optimizer": True,
                    "optimizer_cpu_offload": False,
                    "optimizer_offload_fraction": 0.0,
                }
            }
        }

        _validate_optimizer_config(config)

    def test_transfer_overlap_requires_cpu_offload(self):
        """Transfer overlap is invalid when CPU offload is disabled."""
        from nemo_rl.models.megatron.setup import _validate_optimizer_config

        config = {
            "megatron_cfg": {
                "optimizer": {
                    "optimizer_cpu_offload": False,
                    "optimizer_offload_fraction": 0.0,
                    "overlap_cpu_optimizer_d2h_h2d": True,
                }
            }
        }

        with pytest.raises(
            ValueError,
            match="overlap_cpu_optimizer_d2h_h2d=True requires optimizer_cpu_offload=True",
        ):
            _validate_optimizer_config(config)


@pytest.mark.mcore
class TestValidateChunkingConfig:
    """Tests for _validate_chunking_config function."""

    def test_logprob_chunk_requires_defer_fp32_logits(self):
        """Test that logprob chunking requires defer_fp32_logits=True."""
        from nemo_rl.models.megatron.setup import _validate_chunking_config

        config = {
            "logprob_chunk_size": 1024,
            "megatron_cfg": {
                "defer_fp32_logits": False,
            },
        }

        with pytest.raises(AssertionError) as exc_info:
            _validate_chunking_config(config)

        assert "defer_fp32_logits must be True" in str(exc_info.value)

    def test_logprob_chunk_with_defer_fp32_logits(self):
        """Test that logprob chunking works with defer_fp32_logits=True."""
        from nemo_rl.models.megatron.setup import _validate_chunking_config

        config = {
            "logprob_chunk_size": 1024,
            "megatron_cfg": {
                "defer_fp32_logits": True,
            },
        }

        # Should not raise
        _validate_chunking_config(config)

    @pytest.mark.parametrize(
        "logprob_chunk_size",
        [None, 0, -1],
        ids=["none", "zero", "negative"],
    )
    def test_no_chunking_skips_validation(self, logprob_chunk_size):
        """Test that validation is skipped when chunking is disabled."""
        from nemo_rl.models.megatron.setup import _validate_chunking_config

        config = {
            "logprob_chunk_size": logprob_chunk_size,
            "megatron_cfg": {
                "defer_fp32_logits": False,  # Doesn't matter when chunking is disabled
            },
        }

        # Should not raise
        _validate_chunking_config(config)

    def test_missing_logprob_chunk_size(self):
        """Test that missing logprob_chunk_size is handled."""
        from nemo_rl.models.megatron.setup import _validate_chunking_config

        config = {
            "megatron_cfg": {
                "defer_fp32_logits": False,
            },
        }

        # Should not raise
        _validate_chunking_config(config)

    @staticmethod
    def _reuse_config(**overrides):
        config = {
            "logprob_chunk_size": 1024,
            "megatron_cfg": {"defer_fp32_logits": True, "reuse_logits_storage": True},
            "sequence_packing": {"enabled": True, "fuse_loss": True},
        }
        config.update(overrides)
        return config

    def test_logits_storage_reuse_with_fused_chunked_packing(self):
        from nemo_rl.models.megatron.setup import _validate_chunking_config

        _validate_chunking_config(self._reuse_config())

    @pytest.mark.parametrize(
        "overrides",
        [
            {"logprob_chunk_size": None},
            {"logprob_chunk_size": 0},
            {"sequence_packing": {"enabled": False}},
            {"sequence_packing": {"enabled": True, "fuse_loss": False}},
            {"sequence_packing": {"enabled": True}},
        ],
        ids=["no-chunk", "zero-chunk", "no-packing", "unfused", "fuse-unset"],
    )
    def test_logits_storage_reuse_rejects_paths_that_ignore_it(self, overrides):
        from nemo_rl.models.megatron.setup import _validate_chunking_config

        config = self._reuse_config(**overrides)
        with pytest.raises(ValueError, match="reuse_logits_storage=true requires"):
            _validate_chunking_config(config)

    def test_logits_storage_reuse_off_skips_its_checks(self):
        from nemo_rl.models.megatron.setup import _validate_chunking_config

        config = self._reuse_config(sequence_packing={"enabled": False})
        config["megatron_cfg"]["reuse_logits_storage"] = False
        _validate_chunking_config(config)

    @pytest.mark.parametrize(
        "generation",
        [{"top_k": 10, "top_p": 1.0}, {"top_k": None, "top_p": 0.9}],
        ids=["top-k", "top-p"],
    )
    def test_logits_storage_reuse_rejects_training_filtering(self, generation):
        from nemo_rl.models.megatron.setup import _validate_chunking_config

        config = self._reuse_config(generation=generation)
        with pytest.raises(ValueError, match="top-k/top-p filtering"):
            _validate_chunking_config(config)

        # Filtering alone is fine when the reuse is off.
        config["megatron_cfg"]["reuse_logits_storage"] = False
        _validate_chunking_config(config)

    @pytest.mark.parametrize("top_k", [None, -1], ids=["none", "negative"])
    def test_logits_storage_reuse_with_unfiltered_generation(self, top_k):
        from nemo_rl.models.megatron.setup import _validate_chunking_config

        config = self._reuse_config(generation={"top_k": top_k, "top_p": 1.0})
        _validate_chunking_config(config)


@pytest.mark.mcore
class TestCreateCheckpointConfig:
    """Tests for _create_checkpoint_config function."""

    def test_basic_checkpoint_config(self, tmp_path):
        """Test creating basic checkpoint configuration."""
        from nemo_rl.models.megatron.setup import _create_checkpoint_config

        pretrained_path = str(tmp_path / "pretrained")
        weights_path = str(tmp_path / "weights")
        optimizer_path = str(tmp_path / "optimizer")

        checkpoint_config = _create_checkpoint_config(
            pretrained_path,
            weights_path,
            optimizer_path,
            ckpt_cfg={
                "async_save": False,
                "ckpt_assume_constant_structure": False,
            },
        )

        assert checkpoint_config.save == weights_path
        assert checkpoint_config.load == weights_path
        assert checkpoint_config.load_optim is True
        assert checkpoint_config.pretrained_checkpoint == pretrained_path
        assert checkpoint_config.async_save is False
        assert checkpoint_config.fully_parallel_save is True
        assert checkpoint_config.fully_parallel_load is True
        assert checkpoint_config.load_rng is True

    @pytest.mark.parametrize("resume_weights", [False, True])
    @pytest.mark.parametrize("resume_optimizer", [False, True])
    def test_rng_restore_follows_training_weights(
        self, tmp_path, resume_weights, resume_optimizer
    ):
        from nemo_rl.models.megatron.setup import _create_checkpoint_config

        config = _create_checkpoint_config(
            str(tmp_path / "pretrained"),
            str(tmp_path / "weights") if resume_weights else None,
            str(tmp_path / "optimizer") if resume_optimizer else None,
        )
        assert config.load_rng is resume_weights
        assert config.load_optim is resume_optimizer

    def test_missing_ckpt_cfg_defaults_to_sync_save(self, tmp_path):
        """An absent checkpoint block keeps Megatron Bridge's default (sync save).

        async_save has no call-site default — it is presence-checked and forwarded
        only when set — so a Megatron config that omits the checkpoint block (e.g.
        a config that predates the block or builds megatron_cfg programmatically)
        keeps working via Bridge's own default instead of crashing with a KeyError.
        """
        from nemo_rl.models.megatron.setup import _create_checkpoint_config

        weights_path = str(tmp_path / "weights")
        checkpoint_config = _create_checkpoint_config(
            str(tmp_path / "pretrained"),
            weights_path,
            str(tmp_path / "optimizer"),
            ckpt_cfg=None,
        )

        assert checkpoint_config.async_save is False
        # No fallback substitution for save when sync.
        assert checkpoint_config.save == weights_path

    def test_partial_ckpt_cfg_missing_async_save_defaults_to_sync_save(self, tmp_path):
        """A checkpoint block that omits async_save keeps Bridge's default (sync)."""
        from nemo_rl.models.megatron.setup import _create_checkpoint_config

        checkpoint_config = _create_checkpoint_config(
            str(tmp_path / "pretrained"),
            str(tmp_path / "weights"),
            str(tmp_path / "optimizer"),
            ckpt_cfg={"ckpt_assume_constant_structure": True},
        )

        assert checkpoint_config.async_save is False
        assert checkpoint_config.ckpt_assume_constant_structure is True

    def test_absent_ckpt_assume_constant_structure_uses_bridge_default(self, tmp_path):
        """ckpt_assume_constant_structure is omitted unless set in YAML."""
        from megatron.bridge.training.config import (
            CheckpointConfig as BridgeCheckpointConfig,
        )

        from nemo_rl.models.megatron.setup import _create_checkpoint_config

        pretrained_path = str(tmp_path / "pretrained")
        weights_path = str(tmp_path / "weights")
        optimizer_path = str(tmp_path / "optimizer")

        checkpoint_config = _create_checkpoint_config(
            pretrained_path,
            weights_path,
            optimizer_path,
            ckpt_cfg={"async_save": False},
        )
        bridge_default = BridgeCheckpointConfig(
            save_interval=100,
            save=weights_path,
            load=weights_path,
            load_optim=True,
            pretrained_checkpoint=pretrained_path,
            async_save=False,
            fully_parallel_save=True,
            fully_parallel_load=True,
            load_rng=False,
            load_main_params_from_ckpt=False,
        )

        assert (
            checkpoint_config.ckpt_assume_constant_structure
            == bridge_default.ckpt_assume_constant_structure
        )

    def test_async_save_config_wired_through(self, tmp_path):
        """async_save / ckpt_assume_constant_structure / parallel-IO fields propagate."""
        from nemo_rl.models.megatron.setup import _create_checkpoint_config

        ckpt_cfg = {
            "async_save": True,
            "ckpt_assume_constant_structure": True,
            "ckpt_fully_parallel_save_process_group": "ep_dp",
            "ckpt_fully_parallel_load_process_group": "ep_dp",
            "ckpt_fully_parallel_load_exchange_algo": "broadcast",
        }

        checkpoint_config = _create_checkpoint_config(
            str(tmp_path / "pretrained"),
            str(tmp_path / "weights"),
            str(tmp_path / "optimizer"),
            ckpt_cfg=ckpt_cfg,
        )

        assert checkpoint_config.async_save is True
        assert checkpoint_config.ckpt_assume_constant_structure is True
        assert checkpoint_config.ckpt_fully_parallel_save_process_group == "ep_dp"
        assert checkpoint_config.ckpt_fully_parallel_load_process_group == "ep_dp"
        assert checkpoint_config.ckpt_fully_parallel_load_exchange_algo == "broadcast"

    def test_cold_start_save_falls_back_to_pretrained(self, tmp_path):
        """With async_save and no weights_path (cold start), save falls back to pretrained."""
        from nemo_rl.models.megatron.setup import _create_checkpoint_config

        pretrained_path = str(tmp_path / "pretrained")

        checkpoint_config = _create_checkpoint_config(
            pretrained_path,
            None,  # cold start: no prior checkpoint
            None,
            ckpt_cfg={
                "async_save": True,
                "ckpt_assume_constant_structure": False,
            },
        )

        # Megatron-Bridge requires save != None when async_save is enabled.
        assert checkpoint_config.save == pretrained_path
        assert checkpoint_config.load is None
        assert checkpoint_config.async_save is True

    def test_cold_start_no_fallback_when_sync(self, tmp_path):
        """Without async_save, a None weights_path leaves save=None (no fallback)."""
        from nemo_rl.models.megatron.setup import _create_checkpoint_config

        checkpoint_config = _create_checkpoint_config(
            str(tmp_path / "pretrained"),
            None,
            None,
            ckpt_cfg={
                "async_save": False,
                "ckpt_assume_constant_structure": False,
            },
        )

        assert checkpoint_config.save is None
        assert checkpoint_config.async_save is False


@pytest.mark.mcore
class TestValidateTrainingConfig:
    """Tests for _validate_training_config function."""

    def test_train_iters_required(self):
        """Test that train_iters must be set."""
        from nemo_rl.models.megatron.setup import _validate_training_config

        model_cfg = MagicMock()
        model_cfg.moe_router_load_balancing_type = "none"
        model_cfg.moe_aux_loss_coeff = 0
        config = {
            "megatron_cfg": {},
        }

        with pytest.raises(AssertionError) as exc_info:
            _validate_training_config(config, model_cfg)

        assert "train_iters must be set" in str(exc_info.value)

    def test_training_config_sets_required_flags(self):
        """Test that training config sets required model flags."""
        from nemo_rl.models.megatron.setup import _validate_training_config

        model_cfg = MagicMock()
        model_cfg.moe_router_load_balancing_type = "none"
        model_cfg.moe_aux_loss_coeff = 0
        config = {
            "megatron_cfg": {
                "train_iters": 1000,
            },
        }

        _validate_training_config(config, model_cfg)

        assert model_cfg.calculate_per_token_loss is True
        assert model_cfg.perform_initialization is True

    def test_moe_aux_loss_now_supported(self):
        """Test that MoE aux loss with a non-zero coefficient is now allowed.

        Aux-loss gradient normalization is handled via moe_grad_scale_func in
        megatron_policy_worker.py, so the previous blocking assertion was removed.
        """
        from nemo_rl.models.megatron.setup import _validate_training_config

        model_cfg = MagicMock()
        model_cfg.moe_router_load_balancing_type = "aux_loss"
        model_cfg.moe_aux_loss_coeff = 0.1  # Non-zero
        config = {
            "megatron_cfg": {
                "train_iters": 1000,
            },
        }

        # Should not raise now that aux loss is supported.
        _validate_training_config(config, model_cfg)

        assert model_cfg.calculate_per_token_loss is True
        assert model_cfg.perform_initialization is True

    def test_moe_aux_loss_with_zero_coeff_is_ok(self):
        """Test that MoE aux loss with zero coefficient is allowed."""
        from nemo_rl.models.megatron.setup import _validate_training_config

        model_cfg = MagicMock()
        model_cfg.moe_router_load_balancing_type = "aux_loss"
        model_cfg.moe_aux_loss_coeff = 0  # Zero is OK
        config = {
            "megatron_cfg": {
                "train_iters": 1000,
            },
        }

        # Should not raise
        _validate_training_config(config, model_cfg)


@pytest.mark.mcore
class TestValidateDtypeConfig:
    """Tests for _validate_dtype_config function."""

    def test_bfloat16_validation(self):
        """Test bfloat16 dtype validation."""
        from nemo_rl.models.megatron.setup import _validate_dtype_config

        model_cfg = MagicMock()
        model_cfg.bf16 = True
        model_cfg.fp16 = False

        optimizer_cfg = MagicMock()
        optimizer_cfg.use_precision_aware_optimizer = False
        optimizer_cfg.bf16 = False
        optimizer_cfg.fp16 = False

        # Should not raise
        _validate_dtype_config(torch.bfloat16, model_cfg, optimizer_cfg)

    def test_bfloat16_model_flag_mismatch(self):
        """Test bfloat16 validation fails when model.bf16=False."""
        from nemo_rl.models.megatron.setup import _validate_dtype_config

        model_cfg = MagicMock()
        model_cfg.bf16 = False  # Mismatch!
        model_cfg.fp16 = False

        optimizer_cfg = MagicMock()
        optimizer_cfg.use_precision_aware_optimizer = False

        with pytest.raises(AssertionError) as exc_info:
            _validate_dtype_config(torch.bfloat16, model_cfg, optimizer_cfg)

        assert "bf16=True must be set" in str(exc_info.value)

    def test_bfloat16_with_precision_aware_optimizer(self):
        """Test bfloat16 with precision aware optimizer requires optimizer.bf16=True."""
        from nemo_rl.models.megatron.setup import _validate_dtype_config

        model_cfg = MagicMock()
        model_cfg.bf16 = True
        model_cfg.fp16 = False

        optimizer_cfg = MagicMock()
        optimizer_cfg.use_precision_aware_optimizer = True
        optimizer_cfg.bf16 = False  # Mismatch!

        with pytest.raises(AssertionError) as exc_info:
            _validate_dtype_config(torch.bfloat16, model_cfg, optimizer_cfg)

        assert "optimizer.bf16=True must be set" in str(exc_info.value)

    def test_float16_validation(self):
        """Test float16 dtype validation."""
        from nemo_rl.models.megatron.setup import _validate_dtype_config

        model_cfg = MagicMock()
        model_cfg.bf16 = False
        model_cfg.fp16 = True

        optimizer_cfg = MagicMock()
        optimizer_cfg.use_precision_aware_optimizer = False

        # Should not raise
        _validate_dtype_config(torch.float16, model_cfg, optimizer_cfg)

    def test_float16_model_flag_mismatch(self):
        """Test float16 validation fails when model.fp16=False."""
        from nemo_rl.models.megatron.setup import _validate_dtype_config

        model_cfg = MagicMock()
        model_cfg.bf16 = False
        model_cfg.fp16 = False  # Mismatch!

        optimizer_cfg = MagicMock()
        optimizer_cfg.use_precision_aware_optimizer = False

        with pytest.raises(AssertionError) as exc_info:
            _validate_dtype_config(torch.float16, model_cfg, optimizer_cfg)

        assert "fp16=True must be set" in str(exc_info.value)

    def test_float32_validation(self):
        """Test float32 dtype validation."""
        from nemo_rl.models.megatron.setup import _validate_dtype_config

        model_cfg = MagicMock()
        model_cfg.bf16 = False
        model_cfg.fp16 = False

        optimizer_cfg = MagicMock()
        optimizer_cfg.bf16 = False
        optimizer_cfg.fp16 = False

        # Should not raise
        _validate_dtype_config(torch.float32, model_cfg, optimizer_cfg)

    def test_float32_with_bf16_model_flag(self):
        """Test float32 validation fails when model has bf16=True."""
        from nemo_rl.models.megatron.setup import _validate_dtype_config

        model_cfg = MagicMock()
        model_cfg.bf16 = True  # Mismatch!
        model_cfg.fp16 = False

        optimizer_cfg = MagicMock()
        optimizer_cfg.bf16 = False
        optimizer_cfg.fp16 = False

        with pytest.raises(AssertionError) as exc_info:
            _validate_dtype_config(torch.float32, model_cfg, optimizer_cfg)

        assert "bf16=False" in str(exc_info.value)

    def test_float32_with_fp16_optimizer_flag(self):
        """Test float32 validation fails when optimizer has fp16=True."""
        from nemo_rl.models.megatron.setup import _validate_dtype_config

        model_cfg = MagicMock()
        model_cfg.bf16 = False
        model_cfg.fp16 = False

        optimizer_cfg = MagicMock()
        optimizer_cfg.bf16 = False
        optimizer_cfg.fp16 = True  # Mismatch!

        with pytest.raises(AssertionError) as exc_info:
            _validate_dtype_config(torch.float32, model_cfg, optimizer_cfg)

        assert "optimizer" in str(exc_info.value).lower()


def _megatron_config(**megatron_overrides: Any) -> dict[str, Any]:
    megatron_cfg = {
        "optimizer": {"use_distributed_optimizer": False},
        "scheduler": {},
        "distributed_data_parallel_config": {
            "overlap_param_gather": False,
            "grad_reduce_in_fp32": False,
            "overlap_grad_reduce": False,
            "data_parallel_sharding_strategy": "no_shard",
        },
        "train_iters": 10,
    }
    megatron_cfg.update(megatron_overrides)
    return {"megatron_cfg": megatron_cfg, "train_global_batch_size": 8}


def _dist_config_passed_to_container(config: dict[str, Any]) -> Any:
    """Return the dist config _create_megatron_config hands to ConfigContainer.

    The container and sibling sub-config builders are patched so only the
    DistributedInitConfig branch is exercised; DistributedInitConfig itself
    stays real so the asserted attribute reflects actual behavior.
    """
    # Megatron is optional outside the mcore test lane.
    from nemo_rl.models.megatron.setup import _create_megatron_config

    with (
        patch("nemo_rl.models.megatron.setup.ConfigContainer") as mock_container,
        patch("nemo_rl.models.megatron.setup.TrainingConfig"),
        patch("nemo_rl.models.megatron.setup.OptimizerConfig"),
        patch("nemo_rl.models.megatron.setup.DistributedDataParallelConfig"),
        patch("nemo_rl.models.megatron.setup.SchedulerConfig"),
        patch("nemo_rl.models.megatron.setup.TokenizerConfig"),
        patch("nemo_rl.models.megatron.setup.LoggerConfig"),
    ):
        _create_megatron_config(
            model_cfg=MagicMock(),
            checkpoint_config=MagicMock(),
            config=config,
            hf_model_name="test-model",
            dtype=torch.bfloat16,
        )

    return mock_container.call_args.kwargs["dist"]


@pytest.mark.mcore
class TestCreateMegatronConfigGlooProcessGroups:
    """Tests for use_gloo_process_groups plumbing in _create_megatron_config."""

    @pytest.mark.parametrize("value", [True, False])
    def test_explicit_value_is_forwarded(self, value):
        """An explicit use_gloo_process_groups is applied to the dist config."""
        dist_config = _dist_config_passed_to_container(
            _megatron_config(use_gloo_process_groups=value)
        )

        assert dist_config.use_gloo_process_groups is value

    def test_absent_key_defers_to_bridge_default(self):
        """Omitting the key leaves the Megatron Bridge default untouched."""
        from megatron.bridge.training.config import DistributedInitConfig

        dist_config = _dist_config_passed_to_container(_megatron_config())

        assert (
            dist_config.use_gloo_process_groups
            == DistributedInitConfig().use_gloo_process_groups
        )


@pytest.mark.mcore
class TestDistributedTimeoutMinutes:
    """distributed_timeout_minutes reaches the default and model-parallel groups."""

    @staticmethod
    def _init_process_group_call(megatron_cfg):
        from nemo_rl.models.megatron.setup import setup_distributed

        with (
            patch("nemo_rl.models.megatron.setup.configure_dynamo_cache"),
            patch("nemo_rl.models.megatron.setup.destroy_parallel_state"),
            patch("torch.distributed.init_process_group") as mock_init,
        ):
            setup_distributed({"megatron_cfg": megatron_cfg, "generation": None})

        mock_init.assert_called_once()
        return mock_init.call_args

    @pytest.mark.parametrize("minutes", [30, 0.5])
    def test_setup_distributed_forwards_timeout(self, minutes):
        call_args = self._init_process_group_call(
            {"distributed_timeout_minutes": minutes}
        )

        assert call_args.args == ("nccl",)
        assert call_args.kwargs == {"timeout": datetime.timedelta(minutes=minutes)}

    @pytest.mark.parametrize(
        "megatron_cfg", [{}, {"distributed_timeout_minutes": None}]
    )
    def test_setup_distributed_unset_keeps_torch_default(self, megatron_cfg):
        call_args = self._init_process_group_call(megatron_cfg)

        assert call_args.args == ("nccl",)
        assert call_args.kwargs == {}

    @pytest.mark.parametrize("minutes", [0, -5])
    def test_non_positive_timeout_is_rejected(self, minutes):
        with pytest.raises(
            ValueError,
            match=r"^megatron_cfg\.distributed_timeout_minutes must be positive",
        ):
            self._init_process_group_call({"distributed_timeout_minutes": minutes})

    def test_missing_megatron_config_is_rejected(self) -> None:
        # Megatron is optional outside the mcore test lane.
        from nemo_rl.models.megatron.setup import _distributed_timeout_minutes

        with pytest.raises(KeyError, match="megatron_cfg"):
            _distributed_timeout_minutes({})

    @pytest.mark.parametrize("minutes", [30, 0.5])
    def test_forwarded_to_bridge_dist_config(self, minutes):
        cfg = _megatron_config(distributed_timeout_minutes=minutes)
        dist_config = _dist_config_passed_to_container(cfg)

        assert dist_config.distributed_timeout_minutes == minutes

    @pytest.mark.parametrize("overrides", [{}, {"distributed_timeout_minutes": None}])
    def test_unset_defers_to_bridge_default(self, overrides):
        # Megatron is optional outside the mcore test lane.
        from megatron.bridge.training.config import DistributedInitConfig

        cfg = _megatron_config(**overrides)
        dist_config = _dist_config_passed_to_container(cfg)

        assert (
            dist_config.distributed_timeout_minutes
            == DistributedInitConfig().distributed_timeout_minutes
        )


@pytest.mark.mcore
@pytest.mark.parametrize("worker_kind", ["policy", "value"])
class TestReplicaGroupTimeout:
    """Both workers apply the timeout to every replica group they create."""

    @pytest.mark.parametrize(
        "megatron_cfg, expected_timeout",
        [
            ({"distributed_timeout_minutes": 30}, datetime.timedelta(minutes=30)),
            ({"distributed_timeout_minutes": 0.5}, datetime.timedelta(seconds=30)),
            ({}, None),
            ({"distributed_timeout_minutes": None}, None),
        ],
    )
    def test_timeout_and_cached_group(
        self,
        worker_kind: str,
        megatron_cfg: dict[str, Any],
        expected_timeout: datetime.timedelta | None,
    ) -> None:
        # Worker imports require the optional Megatron/TransformerEngine stack.
        from megatron.core import parallel_state

        if worker_kind == "policy":
            from nemo_rl.models.policy.workers.megatron_policy_worker import (
                MegatronPolicyWorkerImpl,
            )

            get_replica_group = MegatronPolicyWorkerImpl._get_replica_group
        else:
            from nemo_rl.models.value.workers.megatron_value_worker import (
                MegatronValueWorkerImpl,
            )

            get_replica_group = MegatronValueWorkerImpl._get_replica_group

        worker = SimpleNamespace(cfg={"megatron_cfg": megatron_cfg})
        # Two replicas ensure the timeout reaches all collectively created groups,
        # including the group to which this rank does not belong.
        dp_ranks = torch.tensor([0, 0, 1, 1])
        groups = [MagicMock(), MagicMock()]
        with (
            patch("torch.distributed.is_initialized", return_value=True),
            patch("torch.distributed.get_world_size", return_value=4),
            patch("torch.distributed.get_rank", return_value=2),
            patch.object(parallel_state, "get_data_parallel_rank", return_value=1),
            patch("torch.full", return_value=dp_ranks),
            patch("torch.distributed.all_reduce") as mock_reduce,
            patch("torch.distributed.new_group", side_effect=groups) as mock_group,
        ):
            assert get_replica_group(worker) is groups[1]
            assert get_replica_group(worker) is groups[1]

        assert mock_group.call_args_list == [
            call(ranks=[0, 1], backend="nccl", timeout=expected_timeout),
            call(ranks=[2, 3], backend="nccl", timeout=expected_timeout),
        ]
        mock_reduce.assert_called_once()


@pytest.mark.mcore
class TestCreateMegatronConfigOptimizerFp8Recipe:
    """Tests for optimizer FP8 recipe plumbing in _create_megatron_config."""

    @staticmethod
    def _config(fp8_cfg: dict[str, Any] | None) -> dict[str, Any]:
        megatron_cfg = {
            "optimizer": {"use_distributed_optimizer": True},
            "scheduler": {},
            "distributed_data_parallel_config": {
                "overlap_param_gather": False,
                "grad_reduce_in_fp32": False,
                "overlap_grad_reduce": False,
                "data_parallel_sharding_strategy": "optim_grads_params",
            },
            "train_iters": 10,
        }
        if fp8_cfg is not None:
            megatron_cfg["fp8_cfg"] = fp8_cfg
        return {"megatron_cfg": megatron_cfg, "train_global_batch_size": 8}

    @staticmethod
    def _optimizer_passed_to_container(
        config: dict[str, Any], *, fp8_param_enabled: bool
    ) -> Any:
        from nemo_rl.models.megatron.setup import _create_megatron_config

        with (
            patch("nemo_rl.models.megatron.setup.ConfigContainer") as mock_container,
            patch("nemo_rl.models.megatron.setup.TrainingConfig"),
            patch("nemo_rl.models.megatron.setup.DistributedDataParallelConfig"),
            patch("nemo_rl.models.megatron.setup.SchedulerConfig"),
            patch("nemo_rl.models.megatron.setup.TokenizerConfig"),
            patch("nemo_rl.models.megatron.setup.LoggerConfig"),
        ):
            _create_megatron_config(
                model_cfg=MagicMock(),
                checkpoint_config=MagicMock(),
                config=config,
                hf_model_name="test-model",
                dtype=torch.bfloat16,
                fp8_param_enabled=fp8_param_enabled,
            )

        return mock_container.call_args.kwargs["optimizer"]

    def test_enabled_mxfp8_fp8_param_forwards_recipe(self) -> None:
        optimizer = self._optimizer_passed_to_container(
            self._config(
                {
                    "enabled": True,
                    "fp8": "hybrid",
                    "fp8_recipe": "mxfp8",
                    "fp8_param": True,
                }
            ),
            fp8_param_enabled=True,
        )

        assert optimizer.fp8_recipe == "mxfp8"

    @pytest.mark.parametrize(
        "fp8_cfg",
        [
            pytest.param(None, id="absent"),
            pytest.param(
                {
                    "enabled": False,
                    "fp8": "hybrid",
                    "fp8_recipe": "mxfp8",
                    "fp8_param": False,
                },
                id="disabled",
            ),
        ],
    )
    def test_disabled_or_absent_fp8_preserves_optimizer_default(
        self, fp8_cfg: dict[str, Any] | None
    ) -> None:
        optimizer = self._optimizer_passed_to_container(
            self._config(fp8_cfg), fp8_param_enabled=False
        )

        assert optimizer.fp8_recipe is None


@pytest.mark.mcore
class TestCreateMegatronConfigFP8Buffers:
    """Tests for MXFP8 parameter-buffer plumbing into optimizer and DDP."""

    @staticmethod
    def _subconfig_kwargs():
        from nemo_rl.models.megatron.setup import _create_megatron_config

        config = {
            "megatron_cfg": {
                "optimizer": {"use_distributed_optimizer": True},
                "scheduler": {},
                "distributed_data_parallel_config": {
                    "overlap_param_gather": True,
                    "grad_reduce_in_fp32": False,
                    "overlap_grad_reduce": True,
                    "data_parallel_sharding_strategy": "optim_grads_params",
                },
                "fp8_cfg": {
                    "enabled": True,
                    "fp8_recipe": "mxfp8",
                    "fp8_param": True,
                },
                "train_iters": 10,
            },
            "train_global_batch_size": 8,
        }
        with (
            patch("nemo_rl.models.megatron.setup.ConfigContainer"),
            patch("nemo_rl.models.megatron.setup.TrainingConfig"),
            patch("nemo_rl.models.megatron.setup.OptimizerConfig") as mock_optimizer,
            patch(
                "nemo_rl.models.megatron.setup.DistributedDataParallelConfig"
            ) as mock_ddp,
            patch("nemo_rl.models.megatron.setup.SchedulerConfig"),
            patch("nemo_rl.models.megatron.setup.TokenizerConfig"),
            patch("nemo_rl.models.megatron.setup.LoggerConfig"),
        ):
            _create_megatron_config(
                model_cfg=MagicMock(),
                checkpoint_config=MagicMock(),
                config=config,
                hf_model_name="test-model",
                dtype=torch.bfloat16,
                fp8_param_enabled=True,
            )

        return mock_optimizer.call_args.kwargs, mock_ddp.call_args.kwargs

    def test_mxfp8_recipe_and_param_gather_are_forwarded(self):
        optimizer_kwargs, ddp_kwargs = self._subconfig_kwargs()

        assert optimizer_kwargs["fp8_recipe"] == "mxfp8"
        assert optimizer_kwargs["reuse_grad_buf_for_mxfp8_param_ag"] is True
        assert ddp_kwargs["fp8_param_gather"] is True
        assert ddp_kwargs["reuse_grad_buf_for_mxfp8_param_ag"] is True


@pytest.mark.mcore
class TestCreateMegatronConfigOptimizerOffload:
    """Tests for optimizer CPU-offload plumbing into Megatron Core."""

    @pytest.mark.parametrize("transfer_overlap", [True, False, None])
    def test_fraction_and_transfer_overlap_are_forwarded(self, transfer_overlap):
        """Explicit values are forwarded; omission defers to the Bridge default."""
        from nemo_rl.models.megatron.setup import _create_megatron_config

        optimizer_config = {
            "use_distributed_optimizer": True,
            "optimizer_cpu_offload": True,
            "optimizer_offload_fraction": 0.5,
        }
        if transfer_overlap is not None:
            optimizer_config["overlap_cpu_optimizer_d2h_h2d"] = transfer_overlap

        config = {
            "megatron_cfg": {
                "optimizer": optimizer_config,
                "scheduler": {},
                "distributed_data_parallel_config": {
                    "overlap_param_gather": False,
                    "grad_reduce_in_fp32": False,
                    "overlap_grad_reduce": False,
                    "data_parallel_sharding_strategy": "optim_grads_params",
                },
                "train_iters": 10,
            },
            "train_global_batch_size": 8,
        }

        with (
            patch("nemo_rl.models.megatron.setup.ConfigContainer"),
            patch("nemo_rl.models.megatron.setup.TrainingConfig"),
            patch(
                "nemo_rl.models.megatron.setup.OptimizerConfig"
            ) as mock_optimizer_config,
            patch("nemo_rl.models.megatron.setup.DistributedDataParallelConfig"),
            patch("nemo_rl.models.megatron.setup.SchedulerConfig"),
            patch("nemo_rl.models.megatron.setup.TokenizerConfig"),
            patch("nemo_rl.models.megatron.setup.LoggerConfig"),
        ):
            _create_megatron_config(
                model_cfg=MagicMock(),
                checkpoint_config=MagicMock(),
                config=config,
                hf_model_name="test-model",
                dtype=torch.bfloat16,
            )

        optimizer_kwargs = mock_optimizer_config.call_args.kwargs
        assert optimizer_kwargs["optimizer_cpu_offload"] is True
        assert optimizer_kwargs["optimizer_offload_fraction"] == 0.5
        if transfer_overlap is None:
            assert "overlap_cpu_optimizer_d2h_h2d" not in optimizer_kwargs
        else:
            assert optimizer_kwargs["overlap_cpu_optimizer_d2h_h2d"] is transfer_overlap


@pytest.mark.mcore
class TestValidateAndSetConfig:
    """Tests for validate_and_set_config function."""

    def test_reward_model_not_supported(self):
        """Test that reward models are not supported."""
        from nemo_rl.models.megatron.setup import validate_and_set_config

        config = {
            "reward_model_cfg": {"enabled": True},
            "precision": "bfloat16",
            "megatron_cfg": {
                "optimizer": {
                    "optimizer_cpu_offload": False,
                },
            },
            "offload_optimizer_for_logprob": False,
            "offload_optimizer_for_refit": True,
        }

        with pytest.raises(NotImplementedError) as exc_info:
            validate_and_set_config(
                config=config,
                rank=0,
                hf_model_name="test-model",
                pretrained_path="/path/to/model",
                weights_path=None,
                optimizer_path=None,
            )

        assert "Reward models are not yet supported" in str(exc_info.value)

    @pytest.mark.parametrize(
        ("backend", "colocated", "expected_cumem"),
        [("vllm", True, None), ("vllm", False, "1"), ("sglang", False, "0")],
    )
    @patch.dict(os.environ, {}, clear=True)
    def test_generation_refit_environment(self, backend, colocated, expected_cumem):
        from nemo_rl.models.megatron.setup import (
            configure_refit_environment,
            validate_and_set_config,
        )

        config = {
            "generation": {
                "backend": backend,
                "temperature": 1.0,
                "top_p": 1.0,
                "top_k": None,
                "colocated": {"enabled": colocated},
            },
            "precision": "bfloat16",
            "megatron_cfg": {
                "optimizer": {
                    "optimizer_cpu_offload": False,
                },
                "tensor_model_parallel_size": 2,
            },
            "offload_optimizer_for_logprob": False,
            "offload_optimizer_for_refit": True,
        }

        configure_refit_environment(config)

        with patch(
            "nemo_rl.models.megatron.setup.setup_model_config"
        ) as mock_setup_model_config:
            mock_megatron_cfg = MagicMock()
            mock_megatron_cfg.model.vocab_size = 32000
            mock_setup_model_config.return_value = (mock_megatron_cfg, MagicMock())

            with patch(
                "nemo_rl.models.megatron.setup.calculate_padded_vocab_size",
                return_value=32000,
            ):
                runtime_config = validate_and_set_config(
                    config=config,
                    rank=0,
                    hf_model_name="test-model",
                    pretrained_path="/path/to/model",
                    weights_path=None,
                    optimizer_path=None,
                )

                assert runtime_config.is_generation_colocated is colocated
                assert runtime_config.offload_optimizer_for_refit is True
                assert os.environ.get("NCCL_CUMEM_ENABLE") == expected_cumem


@pytest.mark.mcore
class TestModelAndOptimizerStateNamedTuple:
    """Tests for ModelAndOptimizerState named tuple."""

    def test_model_and_optimizer_state_fields(self):
        """Test that ModelAndOptimizerState has all expected fields."""
        from nemo_rl.models.megatron.config import ModelAndOptimizerState

        state = ModelAndOptimizerState(
            state=MagicMock(),
            model=MagicMock(),
            optimizer=MagicMock(),
            scheduler=MagicMock(),
            checkpointing_context={"test": "context"},
            param_sync_func=lambda: None,
        )

        assert state.checkpointing_context == {"test": "context"}
        assert callable(state.param_sync_func)


@pytest.mark.mcore
class TestMakePolicyLikeConfig:
    """Tests for make_policy_like_config."""

    @staticmethod
    def _minimal_value_config():
        """Build the minimum ValueConfig shape used by make_policy_like_config."""
        return {
            "model_name": "test-model",
            "tokenizer": {"name": "test-model"},
            "train_global_batch_size": 8,
            "train_micro_batch_size": 2,
            "precision": "bfloat16",
            "megatron_cfg": {
                "enabled": True,
                "tensor_model_parallel_size": 1,
                "pipeline_model_parallel_size": 1,
                "context_parallel_size": 1,
            },
            "dynamic_batching": {"enabled": False},
            "make_sequence_length_divisible_by": 1,
            "max_total_sequence_length": 128,
        }

    def test_adds_policy_fields_and_megatron_defaults(self):
        """Value configs are adapted into the policy shape with setup defaults."""
        from nemo_rl.models.megatron.setup import make_policy_like_config

        value_config = self._minimal_value_config()

        policy_config = make_policy_like_config(value_config)

        assert policy_config["model_name"] == value_config["model_name"]
        assert policy_config["tokenizer"] == value_config["tokenizer"]
        assert (
            policy_config["logprob_batch_size"]
            == value_config["train_micro_batch_size"]
        )
        assert policy_config["sequence_packing"] == {"enabled": False}
        assert policy_config["max_grad_norm"] == 1.0
        assert policy_config["hf_config_overrides"] == {}
        assert policy_config["offload_optimizer_for_logprob"] is False
        assert policy_config["offload_policy_before_refit"] is False
        assert policy_config["offload_optimizer_for_refit"] is True
        assert policy_config["generation"] is None

        megatron_cfg = policy_config["megatron_cfg"]
        assert megatron_cfg is not value_config["megatron_cfg"]
        assert megatron_cfg["empty_unused_memory_level"] == 1
        assert megatron_cfg["freeze_moe_router"] is False
        assert megatron_cfg["moe_token_dispatcher_type"] == "allgather"
        assert megatron_cfg["apply_rope_fusion"] is True
        assert megatron_cfg["bias_activation_fusion"] is True
        assert megatron_cfg["gradient_accumulation_fusion"] is False
        assert megatron_cfg["use_fused_weighted_squared_relu"] is False
        assert megatron_cfg["defer_fp32_logits"] is False
        assert megatron_cfg["force_overwrite_initial_ckpt"] is False

        assert "use_fused_weighted_squared_relu" not in value_config["megatron_cfg"]

    def test_preserves_explicit_value_config_overrides(self):
        """Explicit ValueConfig settings should win over adapter defaults."""
        from nemo_rl.models.megatron.setup import make_policy_like_config

        value_config = self._minimal_value_config()
        value_config.update(
            {
                "logprob_batch_size": 4,
                "sequence_packing": {"enabled": True, "train_mb_tokens": 256},
                "max_grad_norm": None,
                "hf_config_overrides": {"rope_scaling": {"rope_type": "yarn"}},
            }
        )
        value_config["megatron_cfg"].update(
            {
                "freeze_moe_router": True,
                "bias_activation_fusion": False,
                "gradient_accumulation_fusion": True,
                "use_fused_weighted_squared_relu": True,
            }
        )

        policy_config = make_policy_like_config(value_config)

        assert policy_config["logprob_batch_size"] == 4
        assert policy_config["sequence_packing"] == {
            "enabled": True,
            "train_mb_tokens": 256,
        }
        assert policy_config["max_grad_norm"] is None
        assert policy_config["hf_config_overrides"] == {
            "rope_scaling": {"rope_type": "yarn"}
        }
        assert policy_config["megatron_cfg"]["freeze_moe_router"] is True
        assert policy_config["megatron_cfg"]["bias_activation_fusion"] is False
        assert policy_config["megatron_cfg"]["gradient_accumulation_fusion"] is True
        assert policy_config["megatron_cfg"]["use_fused_weighted_squared_relu"] is True


@pytest.mark.mcore
def test_apply_mtp_config_removes_inherited_mtp_when_disabled() -> None:
    from nemo_rl.models.megatron.setup import _apply_mtp_config

    model_cfg = SimpleNamespace(
        mtp_num_layers=1,
        mtp_use_repeated_layer=True,
        mtp_hybrid_override_pattern="decoder/MTP",
        hybrid_layer_pattern="decoder/MTP",
        hybrid_override_pattern="decoder/MTP",
    )

    _apply_mtp_config(model_cfg, {"megatron_cfg": {"mtp_num_layers": 0}})

    assert model_cfg.mtp_num_layers == 0
    assert model_cfg.mtp_use_repeated_layer is False
    assert model_cfg.mtp_hybrid_override_pattern is None
    assert model_cfg.hybrid_layer_pattern == "decoder"
    assert model_cfg.hybrid_override_pattern == "decoder"


@pytest.mark.mcore
class TestSetupModelConfig:
    """Tests for setup_model_config override handling."""

    _HELPER_PATCHES = [
        "nemo_rl.models.megatron.setup._create_megatron_config",
        "nemo_rl.models.megatron.setup._validate_training_config",
        "nemo_rl.models.megatron.setup._create_checkpoint_config",
        "nemo_rl.models.megatron.setup._validate_chunking_config",
        "nemo_rl.models.megatron.setup._validate_optimizer_config",
        "nemo_rl.models.megatron.setup._validate_dtype_config",
        "nemo_rl.models.megatron.setup._apply_performance_config",
        "nemo_rl.models.megatron.setup._apply_precision_config",
        "nemo_rl.models.megatron.setup._apply_mtp_config",
        "nemo_rl.models.megatron.setup._apply_moe_config",
        "nemo_rl.models.megatron.setup._apply_parallelism_config",
    ]

    def _apply_patches(self, request):
        """Apply all helper patches and return a dict of mocks."""
        mocks = {}
        for target in self._HELPER_PATCHES:
            name = target.rsplit(".", 1)[-1]
            p = patch(target)
            mocks[name] = p.start()
            request.addfinalizer(p.stop)
        return mocks

    @staticmethod
    def _make_model_cfg_mock() -> MagicMock:
        """Mock megatron provider that satisfies ModelProviderMixin and tolerates __post_init__()."""
        from megatron.bridge.models.gpt_provider import GPTModelProvider

        model_cfg = MagicMock(spec=GPTModelProvider)
        model_cfg.__post_init__ = MagicMock()
        return model_cfg

    @classmethod
    def _make_rebuilt_provider_mock(cls) -> MagicMock:
        """Mock megatron provider whose numeric fields match default BridgeGPTModelConfig values."""
        model_cfg = cls._make_model_cfg_mock()
        model_cfg.layernorm_epsilon = 1e-5
        model_cfg.rotary_base = 10000
        model_cfg.rotary_percent = 1.0
        model_cfg.qk_layernorm = False
        return model_cfg

    @staticmethod
    def _make_serializable_provider_config() -> Any:
        """Build a dataclass-backed ModelProviderMixin instance for override/serialization tests."""
        from megatron.bridge.models.model_provider import ModelProviderMixin

        @dataclass
        class _SerializableProviderConfig(_SerializableModelConfig, ModelProviderMixin):
            def provide(self, pre_process=None, post_process=None, vp_stage=None):
                return None

        return _SerializableProviderConfig()

    @staticmethod
    def _write_builder_run_config(
        iter_dir: Path,
        *,
        layernorm_epsilon: float = 1e-5,
        qk_layernorm: bool = False,
        **model_kwargs: Any,
    ) -> None:
        """Write a serialized builder-format BridgeGPTModelConfig run_config.yaml."""
        from megatron.bridge.models.gpt.model_config import BridgeGPTModelConfig
        from megatron.bridge.models.transformer_config import (
            TransformerConfig as BridgeTransformerConfig,
        )
        from megatron.bridge.training.config import ConfigContainer

        builder_cfg = BridgeGPTModelConfig(
            transformer=BridgeTransformerConfig(
                num_layers=2,
                hidden_size=16,
                num_attention_heads=2,
                layernorm_epsilon=layernorm_epsilon,
                qk_layernorm=qk_layernorm,
            ),
            vocab_size=128,
            **model_kwargs,
        )
        ConfigContainer(
            model=builder_cfg,
            train=None,
            optimizer=None,
            scheduler=None,
            dataset=None,
            logger=None,
            tokenizer=None,
            checkpoint=None,
        ).to_yaml(str(iter_dir / "run_config.yaml"))

    @pytest.mark.parametrize(
        ("pretrained_checkpoint", "skip_weight_load"),
        [
            ({"format": "megatron_lm", "path": "/ckpt"}, False),
            # Refit-fed policies derive from the HF config even without a cache.
            (None, True),
        ],
    )
    def test_hf_derived_provider_passes_hf_config_overrides_to_autoconfig(
        self, request, pretrained_checkpoint, skip_weight_load
    ):
        """Both from_hf_config routes forward hf_config_overrides to AutoConfig."""
        from nemo_rl.models.megatron.setup import setup_model_config

        self._apply_patches(request)

        mock_model_cfg = self._make_model_cfg_mock()
        mock_provider = MagicMock()
        mock_provider.to_megatron_provider.return_value = mock_model_cfg

        overrides = {"rope_scaling": {"rope_type": "yarn", "factor": 4.0}}
        config = {
            "pretrained_checkpoint": pretrained_checkpoint,
            "hf_config_overrides": overrides,
            "megatron_cfg": {},
        }

        with (
            patch("transformers.AutoConfig.from_pretrained") as mock_ac,
            patch("nemo_rl.models.megatron.setup.AutoBridge") as mock_ab,
        ):
            mock_ab.from_hf_config.return_value = mock_provider
            setup_model_config(
                config,
                rank=0,
                dtype=torch.bfloat16,
                hf_model_name="test-model",
                pretrained_path="/ckpt/iter_0005000",
                skip_weight_load=skip_weight_load,
            )

        mock_ac.assert_called_once_with(
            "test-model",
            trust_remote_code=True,
            rope_scaling={"rope_type": "yarn", "factor": 4.0},
        )

    @pytest.mark.parametrize(
        ("field_name", "field_value"),
        [
            ("multi_latent_attention", True),
            ("experimental_attention_variant", "gated_delta_net"),
        ],
    )
    def test_zero_kl_rejects_unsupported_architecture_from_provider(
        self, request, field_name, field_value
    ):
        """The architecture lives on the HF-derived provider, not in megatron_cfg."""
        from nemo_rl.models.megatron.setup import setup_model_config

        self._apply_patches(request)

        model_cfg = self._make_model_cfg_mock()
        model_cfg.multi_latent_attention = False
        model_cfg.is_hybrid_model = False
        model_cfg.hybrid_layer_pattern = None
        model_cfg.experimental_attention_variant = None
        setattr(model_cfg, field_name, field_value)
        bridge = MagicMock()
        bridge.to_megatron_provider.return_value = model_cfg
        config = {
            "pretrained_checkpoint": {"format": "megatron_lm", "path": "/ckpt"},
            "megatron_cfg": {"zero_train_gen_mismatch": True},
        }

        with (
            patch("transformers.AutoConfig.from_pretrained"),
            patch("nemo_rl.models.megatron.setup.AutoBridge") as mock_auto_bridge,
            pytest.raises(ValueError, match=field_name),
        ):
            mock_auto_bridge.from_hf_config.return_value = bridge
            setup_model_config(
                config,
                rank=0,
                dtype=torch.bfloat16,
                hf_model_name="test-model",
                pretrained_path="/ckpt/iter_0005000",
            )

    def test_zero_kl_accepts_supported_provider(self, request):
        from nemo_rl.models.megatron.setup import setup_model_config

        self._apply_patches(request)

        model_cfg = self._make_model_cfg_mock()
        model_cfg.multi_latent_attention = False
        model_cfg.is_hybrid_model = False
        model_cfg.hybrid_layer_pattern = None
        model_cfg.experimental_attention_variant = None
        bridge = MagicMock()
        bridge.to_megatron_provider.return_value = model_cfg
        config = {
            "pretrained_checkpoint": {"format": "megatron_lm", "path": "/ckpt"},
            "megatron_cfg": {"zero_train_gen_mismatch": True},
        }

        with (
            patch("transformers.AutoConfig.from_pretrained"),
            patch("nemo_rl.models.megatron.setup.AutoBridge") as mock_auto_bridge,
        ):
            mock_auto_bridge.from_hf_config.return_value = bridge
            setup_model_config(
                config,
                rank=0,
                dtype=torch.bfloat16,
                hf_model_name="test-model",
                pretrained_path="/ckpt/iter_0005000",
            )

    @pytest.mark.parametrize("fmt", [None, "megatron_bridge"])
    def test_skip_weight_load_has_no_pretrained_checkpoint_dependency(
        self, tmp_path, request, fmt
    ):
        """Refit-fed policies carry no pretrained path or checkpoint knobs.

        hf format derives the provider from the HF config (the conversion cache
        may not exist yet during parallel init); megatron_bridge keeps its
        user-supplied serialized provider.
        """
        from nemo_rl.models.megatron.setup import setup_model_config

        mocks = self._apply_patches(request)

        mock_model_cfg = self._make_model_cfg_mock()
        mock_provider = MagicMock()
        mock_provider.to_megatron_provider.return_value = mock_model_cfg

        if fmt == "megatron_bridge":
            (tmp_path / "run_config.yaml").touch()
            pretrained_ckpt = {"format": "megatron_bridge", "path": str(tmp_path)}
            pretrained_path = str(tmp_path)
        else:
            pretrained_ckpt = None
            pretrained_path = str(tmp_path / "never-published")

        config = {
            "pretrained_checkpoint": pretrained_ckpt,
            "megatron_cfg": {"checkpoint": {"async_save": True}},
        }

        with (
            patch("transformers.AutoConfig.from_pretrained"),
            patch("nemo_rl.models.megatron.setup.AutoBridge") as mock_ab,
            patch(
                "nemo_rl.models.megatron.setup.load_model_config",
                return_value=(self._make_model_cfg_mock(), None),
            ) as mock_load,
        ):
            mock_ab.from_hf_config.return_value = mock_provider
            setup_model_config(
                config,
                rank=0,
                dtype=torch.bfloat16,
                hf_model_name="test-model",
                pretrained_path=pretrained_path,
                skip_weight_load=True,
            )

        if fmt == "megatron_bridge":
            mock_load.assert_called_once()
            mock_ab.from_hf_config.assert_not_called()
        else:
            mock_load.assert_not_called()
            # Freshly derived providers must be finalized before __post_init__.
            mock_model_cfg.finalize.assert_called_once()
        ckpt_call = mocks["_create_checkpoint_config"].call_args
        assert ckpt_call.args[0] is None
        assert ckpt_call.kwargs["ckpt_cfg"] is None

    def test_model_overrides_are_finalized_and_serialized(self, tmp_path, request):
        """The reconstructed provider is the finalized, serializable config."""
        from megatron.bridge.training.config import ConfigContainer

        from nemo_rl.models.megatron.setup import setup_model_config

        mocks = self._apply_patches(request)

        iteration_dir = tmp_path / "iter_0000000"
        iteration_dir.mkdir()
        (iteration_dir / "run_config.yaml").touch()
        model_cfg = self._make_serializable_provider_config()
        config = {
            "pretrained_checkpoint": None,
            "megatron_cfg": {
                "model_overrides": {
                    "masked_softmax_fusion": False,
                    "nested_config": {"enabled": True},
                    "mapping_config": {"nested": {"new": 3}},
                }
            },
        }

        with patch(
            "nemo_rl.models.megatron.setup.load_model_config",
            return_value=(model_cfg, None),
        ):
            _, merged_model_cfg = setup_model_config(
                config,
                rank=0,
                dtype=torch.bfloat16,
                hf_model_name="test-model",
                pretrained_path=str(tmp_path),
            )

        container_model_cfg = mocks["_create_megatron_config"].call_args.args[0]
        serialized_model_cfg = ConfigContainer._convert_value_to_dict(
            container_model_cfg
        )

        assert merged_model_cfg is container_model_cfg
        assert merged_model_cfg is not model_cfg
        assert merged_model_cfg.finalized is True
        assert serialized_model_cfg["masked_softmax_fusion"] is False
        assert serialized_model_cfg["nested_config"]["enabled"] is True
        assert serialized_model_cfg["mapping_config"] == {
            "preserved": 1,
            "nested": {"old": 2, "new": 3},
        }
        assert model_cfg.masked_softmax_fusion is True

    def test_megatron_lm_no_overrides_calls_autoconfig_without_extra_kwargs(
        self, request
    ):
        """When hf_config_overrides is absent, AutoConfig.from_pretrained gets no extra kwargs."""
        from nemo_rl.models.megatron.setup import setup_model_config

        self._apply_patches(request)

        mock_provider = MagicMock()
        mock_provider.to_megatron_provider.return_value = self._make_model_cfg_mock()

        config = {
            "pretrained_checkpoint": {"format": "megatron_lm", "path": "/ckpt"},
            "megatron_cfg": {},
        }

        with (
            patch("transformers.AutoConfig.from_pretrained") as mock_ac,
            patch("nemo_rl.models.megatron.setup.AutoBridge") as mock_ab,
        ):
            mock_ab.from_hf_config.return_value = mock_provider
            setup_model_config(
                config,
                rank=0,
                dtype=torch.bfloat16,
                hf_model_name="test-model",
                pretrained_path="/ckpt/iter_0005000",
            )

        mock_ac.assert_called_once_with("test-model", trust_remote_code=True)

    def test_megatron_bridge_with_hf_config_overrides_warns(self, tmp_path, request):
        """hf_config_overrides set with megatron_bridge format must emit a UserWarning."""
        from nemo_rl.models.megatron.setup import setup_model_config

        self._apply_patches(request)

        # Create a minimal run_config.yaml so the filesystem check passes.
        (tmp_path / "run_config.yaml").touch()

        config = {
            "pretrained_checkpoint": {
                "format": "megatron_bridge",
                "path": str(tmp_path),
            },
            "hf_config_overrides": {
                "rope_scaling": {"rope_type": "yarn", "factor": 4.0}
            },
            "megatron_cfg": {},
        }

        mock_model_cfg = self._make_model_cfg_mock()

        with patch(
            "nemo_rl.models.megatron.setup.load_model_config",
            return_value=(mock_model_cfg, None),
        ) as mock_load_model_config:
            with pytest.warns(
                UserWarning, match="hf_config_overrides is set but will be ignored"
            ):
                setup_model_config(
                    config,
                    rank=0,
                    dtype=torch.bfloat16,
                    hf_model_name="test-model",
                    pretrained_path=str(tmp_path),
                )

        mock_load_model_config.assert_called_once_with(str(tmp_path))

    def test_megatron_bridge_without_hf_config_overrides_no_warning(
        self, tmp_path, request
    ):
        """No warning when hf_config_overrides is absent for megatron_bridge format."""
        import warnings as _warnings

        from nemo_rl.models.megatron.setup import setup_model_config

        self._apply_patches(request)

        (tmp_path / "run_config.yaml").touch()

        config = {
            "pretrained_checkpoint": {
                "format": "megatron_bridge",
                "path": str(tmp_path),
            },
            "megatron_cfg": {},
        }

        mock_model_cfg = self._make_model_cfg_mock()

        with patch(
            "nemo_rl.models.megatron.setup.load_model_config",
            return_value=(mock_model_cfg, None),
        ) as mock_load_model_config:
            with _warnings.catch_warnings():
                _warnings.simplefilter("error", UserWarning)
                # Should not raise
                setup_model_config(
                    config,
                    rank=0,
                    dtype=torch.bfloat16,
                    hf_model_name="test-model",
                    pretrained_path=str(tmp_path),
                )

        mock_load_model_config.assert_called_once_with(str(tmp_path))

    def test_hf_conversion_loads_model_config_from_iteration_dir(
        self, tmp_path, request
    ):
        """Converted HF caches enter through Bridge's compatibility loader."""
        from nemo_rl.models.megatron.setup import setup_model_config

        self._apply_patches(request)

        iteration_dir = tmp_path / "iter_0000000"
        iteration_dir.mkdir()
        (iteration_dir / "run_config.yaml").touch()
        mock_model_cfg = self._make_model_cfg_mock()

        config = {
            "pretrained_checkpoint": None,
            "megatron_cfg": {},
        }

        with patch(
            "nemo_rl.models.megatron.setup.load_model_config",
            return_value=(mock_model_cfg, None),
        ) as mock_load_model_config:
            setup_model_config(
                config,
                rank=0,
                dtype=torch.bfloat16,
                hf_model_name="test-model",
                pretrained_path=str(tmp_path),
            )

        mock_load_model_config.assert_called_once_with(str(iteration_dir))

    def test_megatron_bridge_builder_checkpoint_rebuilds_provider_from_hf(
        self, tmp_path, request
    ):
        """Builder-format megatron_bridge checkpoints rebuild the provider from HF while loading checkpoint weights."""
        from nemo_rl.models.megatron.setup import setup_model_config

        mocks = self._apply_patches(request)
        self._write_builder_run_config(tmp_path)

        rebuilt_provider = self._make_rebuilt_provider_mock()
        mock_bridge = MagicMock()
        mock_bridge.to_megatron_provider.return_value = rebuilt_provider

        config = {
            "pretrained_checkpoint": {
                "format": "megatron_bridge",
                "path": str(tmp_path),
            },
            "megatron_cfg": {},
        }

        with (
            patch(
                "nemo_rl.models.megatron.setup.AutoConfig.from_pretrained"
            ) as mock_ac,
            patch("nemo_rl.models.megatron.setup.AutoBridge") as mock_ab,
            warnings.catch_warnings(),
        ):
            warnings.simplefilter("error", UserWarning)
            mock_ab.from_hf_config.return_value = mock_bridge
            _, returned_model_cfg = setup_model_config(
                config,
                rank=0,
                dtype=torch.bfloat16,
                hf_model_name="test-model",
                pretrained_path=str(tmp_path),
            )

        mock_ac.assert_called_once_with("test-model", trust_remote_code=True)
        mock_ab.from_hf_config.assert_called_once_with(mock_ac.return_value)
        mock_bridge.to_megatron_provider.assert_called_once_with(load_weights=False)
        rebuilt_provider.finalize.assert_called_once()
        rebuilt_provider.__post_init__.assert_called_once()
        assert returned_model_cfg is rebuilt_provider
        assert mocks["_create_megatron_config"].call_args.args[0] is rebuilt_provider
        assert mocks["_create_checkpoint_config"].call_args.args[0] == str(tmp_path)

    def test_megatron_bridge_builder_checkpoint_forwards_hf_config_overrides_without_warning(
        self, tmp_path, request
    ):
        """Builder-format megatron_bridge checkpoints forward hf_config_overrides to AutoConfig without warning."""
        from nemo_rl.models.megatron.setup import setup_model_config

        self._apply_patches(request)
        self._write_builder_run_config(tmp_path)

        mock_bridge = MagicMock()
        mock_bridge.to_megatron_provider.return_value = (
            self._make_rebuilt_provider_mock()
        )
        overrides = {"rms_norm_eps": 1e-5}
        config = {
            "pretrained_checkpoint": {
                "format": "megatron_bridge",
                "path": str(tmp_path),
            },
            "hf_config_overrides": overrides,
            "megatron_cfg": {},
        }

        with (
            patch(
                "nemo_rl.models.megatron.setup.AutoConfig.from_pretrained"
            ) as mock_ac,
            patch("nemo_rl.models.megatron.setup.AutoBridge") as mock_ab,
            warnings.catch_warnings(),
        ):
            warnings.simplefilter("error", UserWarning)
            mock_ab.from_hf_config.return_value = mock_bridge
            setup_model_config(
                config,
                rank=0,
                dtype=torch.bfloat16,
                hf_model_name="test-model",
                pretrained_path=str(tmp_path),
            )

        mock_ac.assert_called_once_with(
            "test-model",
            trust_remote_code=True,
            rms_norm_eps=1e-5,
        )

    def test_megatron_bridge_builder_checkpoint_with_skip_weight_load_drops_ckpt_path(
        self, tmp_path, request
    ):
        """Refit-fed policies with a builder-format megatron_bridge checkpoint rebuild from HF and omit ckpt load."""
        from nemo_rl.models.megatron.setup import setup_model_config

        mocks = self._apply_patches(request)
        self._write_builder_run_config(tmp_path, layernorm_epsilon=1e-6)

        rebuilt_provider = self._make_model_cfg_mock()
        mock_bridge = MagicMock()
        mock_bridge.to_megatron_provider.return_value = rebuilt_provider
        config = {
            "pretrained_checkpoint": {
                "format": "megatron_bridge",
                "path": str(tmp_path),
            },
            "megatron_cfg": {"checkpoint": {"async_save": True}},
        }

        with (
            patch("nemo_rl.models.megatron.setup.AutoConfig.from_pretrained"),
            patch("nemo_rl.models.megatron.setup.AutoBridge") as mock_ab,
            warnings.catch_warnings(),
        ):
            warnings.simplefilter("error", UserWarning)
            mock_ab.from_hf_config.return_value = mock_bridge
            _, returned_model_cfg = setup_model_config(
                config,
                rank=0,
                dtype=torch.bfloat16,
                hf_model_name="test-model",
                pretrained_path=str(tmp_path),
                skip_weight_load=True,
            )

        assert returned_model_cfg is rebuilt_provider
        rebuilt_provider.finalize.assert_called_once()
        ckpt_call = mocks["_create_checkpoint_config"].call_args
        assert ckpt_call.args[0] is None
        assert ckpt_call.kwargs["ckpt_cfg"] is None

    def test_megatron_bridge_builder_checkpoint_applies_model_overrides_to_rebuilt_provider(
        self, tmp_path, request
    ):
        """model_overrides merge onto the HF-rebuilt provider when loading a builder-format checkpoint."""
        from nemo_rl.models.megatron.setup import setup_model_config

        self._apply_patches(request)
        self._write_builder_run_config(tmp_path)

        rebuilt_provider = self._make_serializable_provider_config()
        mock_bridge = MagicMock()
        mock_bridge.to_megatron_provider.return_value = rebuilt_provider
        config = {
            "pretrained_checkpoint": {
                "format": "megatron_bridge",
                "path": str(tmp_path),
            },
            "megatron_cfg": {
                "model_overrides": {
                    "masked_softmax_fusion": False,
                    "nested_config": {"enabled": True},
                }
            },
        }

        with (
            patch("nemo_rl.models.megatron.setup.AutoConfig.from_pretrained"),
            patch("nemo_rl.models.megatron.setup.AutoBridge") as mock_ab,
        ):
            mock_ab.from_hf_config.return_value = mock_bridge
            _, merged_model_cfg = setup_model_config(
                config,
                rank=0,
                dtype=torch.bfloat16,
                hf_model_name="test-model",
                pretrained_path=str(tmp_path),
            )

        assert merged_model_cfg is not rebuilt_provider
        assert merged_model_cfg.masked_softmax_fusion is False
        assert merged_model_cfg.nested_config.enabled is True
        assert merged_model_cfg.finalized is True

    def test_megatron_bridge_builder_checkpoint_warns_on_numerics_mismatch(
        self, tmp_path, request
    ):
        """Builder checkpoints whose numeric config differs from the rebuilt provider emit a UserWarning."""
        from nemo_rl.models.megatron.setup import setup_model_config

        self._apply_patches(request)
        self._write_builder_run_config(tmp_path, layernorm_epsilon=1e-6)

        mock_bridge = MagicMock()
        mock_bridge.to_megatron_provider.return_value = (
            self._make_rebuilt_provider_mock()
        )
        config = {
            "pretrained_checkpoint": {
                "format": "megatron_bridge",
                "path": str(tmp_path),
            },
            "megatron_cfg": {},
        }

        with (
            patch("nemo_rl.models.megatron.setup.AutoConfig.from_pretrained"),
            patch("nemo_rl.models.megatron.setup.AutoBridge") as mock_ab,
            pytest.warns(
                UserWarning,
                match=r"layernorm_epsilon: checkpoint=1e-06, policy=1e-05",
            ) as caught,
        ):
            mock_ab.from_hf_config.return_value = mock_bridge
            setup_model_config(
                config,
                rank=0,
                dtype=torch.bfloat16,
                hf_model_name="test-model",
                pretrained_path=str(tmp_path),
            )

        msg = str(caught[0].message)
        assert str(tmp_path / "run_config.yaml") in msg
        assert "policy.hf_config_overrides" in msg
        assert "policy.megatron_cfg.model_overrides" in msg

    def test_megatron_bridge_builder_checkpoint_quiet_when_override_matches_checkpoint(
        self, tmp_path, request
    ):
        """Aligning layernorm_epsilon in megatron_cfg with the builder checkpoint suppresses the warning."""
        from nemo_rl.models.megatron.setup import setup_model_config

        self._apply_patches(request)
        self._write_builder_run_config(tmp_path, layernorm_epsilon=1e-6)

        mock_bridge = MagicMock()
        mock_bridge.to_megatron_provider.return_value = (
            self._make_rebuilt_provider_mock()
        )
        config = {
            "pretrained_checkpoint": {
                "format": "megatron_bridge",
                "path": str(tmp_path),
            },
            "megatron_cfg": {"layernorm_epsilon": 1e-6},
        }

        with (
            patch("nemo_rl.models.megatron.setup.AutoConfig.from_pretrained"),
            patch("nemo_rl.models.megatron.setup.AutoBridge") as mock_ab,
            warnings.catch_warnings(),
        ):
            warnings.simplefilter("error", UserWarning)
            mock_ab.from_hf_config.return_value = mock_bridge
            setup_model_config(
                config,
                rank=0,
                dtype=torch.bfloat16,
                hf_model_name="test-model",
                pretrained_path=str(tmp_path),
            )

    def test_megatron_bridge_builder_checkpoint_quiet_on_sequence_and_float_rotary_base(
        self, tmp_path, request
    ):
        """YAML list vs tuple and int vs float rotary_base values do not emit false-positive warnings."""
        from nemo_rl.models.megatron.setup import setup_model_config

        self._apply_patches(request)
        self._write_builder_run_config(tmp_path, rotary_base=[10_000, 1_000_000])

        rebuilt_provider = self._make_rebuilt_provider_mock()
        rebuilt_provider.rotary_base = (10_000, 1_000_000.0)
        mock_bridge = MagicMock()
        mock_bridge.to_megatron_provider.return_value = rebuilt_provider
        config = {
            "pretrained_checkpoint": {
                "format": "megatron_bridge",
                "path": str(tmp_path),
            },
            "megatron_cfg": {},
        }

        with (
            patch("nemo_rl.models.megatron.setup.AutoConfig.from_pretrained"),
            patch("nemo_rl.models.megatron.setup.AutoBridge") as mock_ab,
            warnings.catch_warnings(),
        ):
            warnings.simplefilter("error", UserWarning)
            mock_ab.from_hf_config.return_value = mock_bridge
            setup_model_config(
                config,
                rank=0,
                dtype=torch.bfloat16,
                hf_model_name="test-model",
                pretrained_path=str(tmp_path),
            )

    def test_megatron_bridge_builder_checkpoint_warns_on_qk_layernorm_mismatch(
        self, tmp_path, request
    ):
        """Builder checkpoints with qk_layernorm=True warn when rebuilt provider has False, and stay quiet with model_overrides."""
        from megatron.bridge.models.gpt_provider import GPTModelProvider

        from nemo_rl.models.megatron.setup import setup_model_config

        self._apply_patches(request)
        self._write_builder_run_config(tmp_path, qk_layernorm=True)

        def make_provider():
            return GPTModelProvider(
                num_layers=2,
                hidden_size=16,
                num_attention_heads=2,
                vocab_size=128,
            )

        mock_bridge = MagicMock()
        mock_bridge.to_megatron_provider.side_effect = (
            lambda load_weights=False: make_provider()
        )
        base_ckpt = {"format": "megatron_bridge", "path": str(tmp_path)}

        with (
            patch("nemo_rl.models.megatron.setup.AutoConfig.from_pretrained"),
            patch("nemo_rl.models.megatron.setup.AutoBridge") as mock_ab,
            pytest.warns(
                UserWarning,
                match=r"qk_layernorm: checkpoint=True, policy=False",
            ),
        ):
            mock_ab.from_hf_config.return_value = mock_bridge
            setup_model_config(
                {"pretrained_checkpoint": base_ckpt, "megatron_cfg": {}},
                rank=0,
                dtype=torch.bfloat16,
                hf_model_name="test-model",
                pretrained_path=str(tmp_path),
            )

        with (
            patch("nemo_rl.models.megatron.setup.AutoConfig.from_pretrained"),
            patch("nemo_rl.models.megatron.setup.AutoBridge") as mock_ab,
            warnings.catch_warnings(),
        ):
            warnings.filterwarnings(
                "error", message="Builder checkpoint config", category=UserWarning
            )
            mock_ab.from_hf_config.return_value = mock_bridge
            _, merged_model_cfg = setup_model_config(
                {
                    "pretrained_checkpoint": base_ckpt,
                    "megatron_cfg": {"model_overrides": {"qk_layernorm": True}},
                },
                rank=0,
                dtype=torch.bfloat16,
                hf_model_name="test-model",
                pretrained_path=str(tmp_path),
            )

        assert merged_model_cfg.qk_layernorm is True

    @pytest.mark.parametrize(
        ("hf_config_cls", "extra_hf_kwargs", "expected_qk_layernorm"),
        [
            ("LlamaConfig", {"architectures": ["LlamaForCausalLM"]}, False),
            (
                "Qwen3Config",
                {"architectures": ["Qwen3ForCausalLM"], "head_dim": 8},
                True,
            ),
        ],
    )
    def test_megatron_bridge_builder_checkpoint_quiet_on_plain_hf_conversion(
        self,
        tmp_path,
        request,
        hf_config_cls,
        extra_hf_kwargs,
        expected_qk_layernorm,
    ):
        """Plain HF-to-builder conversions stay quiet when rebuilt through the same model bridge."""
        import transformers
        from megatron.bridge import AutoBridge
        from megatron.bridge.training.config import ConfigContainer

        from nemo_rl.models.megatron.setup import setup_model_config

        self._apply_patches(request)
        cfg_cls = getattr(transformers, hf_config_cls)
        hf_cfg = cfg_cls(
            num_hidden_layers=2,
            hidden_size=16,
            intermediate_size=32,
            num_attention_heads=2,
            num_key_value_heads=2,
            vocab_size=128,
            **extra_hf_kwargs,
        )
        builder_cfg = AutoBridge.from_hf_config(hf_cfg).get_model_config()
        ConfigContainer(
            model=builder_cfg,
            train=None,
            optimizer=None,
            scheduler=None,
            dataset=None,
            logger=None,
            tokenizer=None,
            checkpoint=None,
        ).to_yaml(str(tmp_path / "run_config.yaml"))

        config = {
            "pretrained_checkpoint": {
                "format": "megatron_bridge",
                "path": str(tmp_path),
            },
            "megatron_cfg": {},
        }

        with (
            patch(
                "nemo_rl.models.megatron.setup.AutoConfig.from_pretrained",
                return_value=hf_cfg,
            ),
            warnings.catch_warnings(),
        ):
            warnings.filterwarnings(
                "error", message="Builder checkpoint config", category=UserWarning
            )
            _, returned_model_cfg = setup_model_config(
                config,
                rank=0,
                dtype=torch.bfloat16,
                hf_model_name="test-model",
                pretrained_path=str(tmp_path),
            )

        assert returned_model_cfg.qk_layernorm is expected_qk_layernorm

    def test_megatron_bridge_unrecognized_model_config_raises_type_error(
        self, tmp_path, request
    ):
        """Unrecognized model config in run_config.yaml raises TypeError."""
        from nemo_rl.models.megatron.setup import setup_model_config

        self._apply_patches(request)
        run_config_path = tmp_path / "run_config.yaml"
        run_config_path.write_text("model: {}\n")
        config = {
            "pretrained_checkpoint": {
                "format": "megatron_bridge",
                "path": str(tmp_path),
            },
            "megatron_cfg": {},
        }

        with pytest.raises(
            TypeError,
            match="expected ModelProviderMixin or ModelConfig, got dict",
        ) as exc_info:
            setup_model_config(
                config,
                rank=0,
                dtype=torch.bfloat16,
                hf_model_name="test-model",
                pretrained_path=str(tmp_path),
            )

        assert str(run_config_path) in str(exc_info.value)


def _handle_import_with_one_rank_seeing_cache(rank: int, tmp_path: Path) -> None:
    """Check that both ranks act the same after each probed the cache by itself.

    - "lagging": rank 0 saw the cache, rank 1 did not yet but can read it: both skip.
    - "fresh": no rank saw a cache: both import and nobody waits.
    - "missing": rank 1 never sees rank 0's cache: both raise, naming rank 1.
    - "all_seen": every rank saw a cache: both skip and nobody waits.
    - "force_reconvert": force_reconvert_from_hf is set: both import and nobody waits.
    """
    torch.distributed.init_process_group(
        "gloo",
        init_method=(tmp_path / "rendezvous").as_uri(),
        rank=rank,
        world_size=2,
        timeout=datetime.timedelta(seconds=30),
    )
    try:
        from nemo_rl.models.megatron import community_import, setup

        for case in ("lagging", "fresh", "missing", "all_seen", "force_reconvert"):
            pretrained_path = tmp_path / case / "model"
            # "all_seen" and "force_reconvert" write no files, so a wait would raise.
            if rank == 0 and case in ("lagging", "missing"):
                iter_dir = pretrained_path / "iter_0000000"
                iter_dir.mkdir(parents=True)
                (iter_dir / "run_config.yaml").write_text("{}\n")
                (iter_dir / "__0_0.distcp").write_bytes(b"model shard")
                metadata = SimpleNamespace(
                    storage_data={
                        "weight": SimpleNamespace(relative_path="__0_0.distcp")
                    }
                )
                (iter_dir / ".metadata").write_bytes(pickle.dumps(metadata))
            torch.distributed.barrier()
            # In "missing", rank 1 reads a path that stays empty, like a node whose
            # view of the shared filesystem never updates.
            if case == "missing" and rank == 1:
                pretrained_path = tmp_path / case / "stale-view"

            imported = []
            megatron_cfg = (
                {"force_reconvert_from_hf": True} if case == "force_reconvert" else {}
            )
            pt_checkpoint_exists = case == "all_seen" or (rank == 0 and case != "fresh")

            def run_import() -> None:
                setup.handle_model_import(
                    {"model_name": "test-model", "megatron_cfg": megatron_cfg},
                    "test-model",
                    str(pretrained_path),
                    pt_checkpoint_exists=pt_checkpoint_exists,
                )

            with (
                patch.object(
                    setup,
                    "import_model_from_hf_name",
                    lambda *args, **kwargs: imported.append(rank),
                ),
                # Timeout 0: a rank that misses the cache on its first check fails at once.
                patch.object(
                    setup,
                    "_wait_for_published_conversion",
                    partial(
                        community_import._wait_for_published_conversion,
                        timeout_seconds=0,
                    ),
                ),
            ):
                if case == "missing":
                    with pytest.raises(RuntimeError, match="rank 1 on "):
                        run_import()
                else:
                    run_import()
            should_import = case in ("fresh", "force_reconvert")
            assert imported == ([rank] if should_import else []), case
    finally:
        torch.distributed.destroy_process_group()


@pytest.mark.mcore
class TestHandleModelImport:
    """Tests for handle_model_import function."""

    def test_skip_import_when_checkpoint_exists(self, tmp_path, capsys):
        """Test that import is skipped when checkpoint exists."""
        from nemo_rl.models.megatron.setup import handle_model_import

        pretrained_path = str(tmp_path / "model")
        config = {"model_name": "test-model", "megatron_cfg": {}}

        handle_model_import(
            config, "test-model", pretrained_path, pt_checkpoint_exists=True
        )

        captured = capsys.readouterr()
        assert "Checkpoint already exists" in captured.out

    @patch("nemo_rl.models.megatron.setup.import_model_from_hf_name")
    @patch("nemo_rl.models.megatron.setup.parallel_state")
    def test_import_when_checkpoint_missing(self, mock_ps, mock_import, tmp_path):
        """Test that model is imported when checkpoint doesn't exist."""
        from nemo_rl.models.megatron.setup import handle_model_import

        mock_ps.model_parallel_is_initialized.return_value = False

        pretrained_path = str(tmp_path / "model")
        config = {
            "model_name": "test-model",
            "megatron_cfg": {"some_config": "value"},
            "hf_config_overrides": None,
        }

        handle_model_import(
            config, "test-model", pretrained_path, pt_checkpoint_exists=False
        )

        mock_import.assert_called_once_with(
            "test-model",
            pretrained_path,
            {"some_config": "value"},
            model_post_wrap_hook=None,
            transformer_layer_spec=None,
            mamba_stack_spec=None,
            overwrite=False,
        )

    @patch("nemo_rl.models.megatron.setup.import_model_from_hf_name")
    @patch("nemo_rl.models.megatron.setup.parallel_state")
    def test_reinitialize_parallel_state_after_import(
        self, mock_ps, mock_import, tmp_path, capsys
    ):
        """Test that parallel state is destroyed after model import."""
        from nemo_rl.models.megatron.setup import handle_model_import

        mock_ps.model_parallel_is_initialized.return_value = True

        pretrained_path = str(tmp_path / "model")
        config = {
            "model_name": "test-model",
            "megatron_cfg": {},
            "hf_config_overrides": {},
        }

        handle_model_import(
            config, "test-model", pretrained_path, pt_checkpoint_exists=False
        )

        mock_ps.destroy_model_parallel.assert_called_once()

        captured = capsys.readouterr()
        assert "Reinitializing model parallel" in captured.out

    @patch("nemo_rl.models.megatron.setup.import_model_from_hf_name")
    @patch("nemo_rl.models.megatron.setup.parallel_state")
    def test_force_reconvert_from_hf_when_checkpoint_exists(
        self, mock_ps, mock_import, tmp_path
    ):
        """Test that force_reconvert_from_hf forces reimport even when checkpoint exists."""
        from nemo_rl.models.megatron.setup import handle_model_import

        mock_ps.model_parallel_is_initialized.return_value = False

        pretrained_path = str(tmp_path / "model")
        print(f"pretrained_path: {pretrained_path}")
        yarn_overrides = {
            "rope_scaling": {
                "rope_type": "yarn",
                "factor": 4.0,
                "original_max_position_embeddings": 32768,
            }
        }
        config = {
            "model_name": "test-model",
            "megatron_cfg": {"force_reconvert_from_hf": True},
            "hf_config_overrides": yarn_overrides,
        }

        handle_model_import(
            config, "test-model", pretrained_path, pt_checkpoint_exists=True
        )

        mock_import.assert_called_once_with(
            "test-model",
            pretrained_path,
            {"force_reconvert_from_hf": True},
            model_post_wrap_hook=None,
            transformer_layer_spec=None,
            mamba_stack_spec=None,
            # The forced re-conversion must atomically replace the published cache.
            overwrite=True,
            rope_scaling={
                "rope_type": "yarn",
                "factor": 4.0,
                "original_max_position_embeddings": 32768,
            },
        )
        mock_ps.destroy_model_parallel.assert_not_called()

    def test_ranks_agree_when_one_rank_sees_existing_checkpoint(self, tmp_path):
        """A rank that does not see the cache yet waits for it instead of importing."""
        torch.multiprocessing.spawn(
            _handle_import_with_one_rank_seeing_cache,
            args=(tmp_path,),
            nprocs=2,
            join=True,
        )


@pytest.mark.mcore
class TestSetupModelAndOptimizer:
    """Tests for setup_model_and_optimizer function."""

    @patch("nemo_rl.models.megatron.setup.ProcessGroupCollection")
    @patch("nemo_rl.models.megatron.setup.GlobalState")
    @patch("nemo_rl.models.megatron.setup.initialize_megatron")
    @patch("nemo_rl.models.megatron.setup.set_jit_fusion_options")
    @patch("nemo_rl.models.megatron.setup.init_checkpointing_context")
    @patch("nemo_rl.models.megatron.setup.build_tokenizer")
    @patch("nemo_rl.models.megatron.setup.get_model")
    @patch("nemo_rl.models.megatron.setup.setup_optimizer")
    @patch("nemo_rl.models.megatron.setup.checkpoint_exists")
    @patch("nemo_rl.models.megatron.setup.MoEFloat16Module")
    @patch("torch.distributed.all_reduce")
    @patch("torch.distributed.barrier")
    @patch("torch.tensor")
    def test_setup_with_param_sync_and_frozen_moe_router(
        self,
        mock_tensor,
        mock_barrier,
        mock_all_reduce,
        mock_custom_float16,
        mock_checkpoint_exists,
        mock_setup_optimizer,
        mock_get_model,
        mock_build_tokenizer,
        mock_init_ckpt_context,
        mock_set_jit,
        mock_init_megatron,
        mock_global_state,
        mock_pg_collection,
    ):
        """Test setup_model_and_optimizer with MoE router freezing."""
        from megatron.core.transformer.module import Float16Module

        from nemo_rl.models.megatron.setup import setup_model_and_optimizer

        # Setup mocks
        mock_state = MagicMock()
        mock_state.start_time = 0.0
        mock_global_state.return_value = mock_state

        mock_megatron_cfg = MagicMock()
        mock_megatron_cfg.ft = None
        mock_megatron_cfg.model.vocab_size = 32000
        mock_megatron_cfg.model.make_vocab_size_divisible_by = 128
        mock_megatron_cfg.model.tensor_model_parallel_size = 1
        # Enable param gather overlap
        mock_megatron_cfg.ddp.overlap_param_gather = True
        mock_megatron_cfg.ddp.align_param_gather = True
        mock_megatron_cfg.checkpoint.load = None
        mock_megatron_cfg.checkpoint.pretrained_checkpoint = None

        mock_model_chunk = MagicMock()
        mock_model_chunk.start_param_sync = MagicMock()
        mock_model = [mock_model_chunk]
        mock_get_model.return_value = mock_model

        mock_optimizer = MagicMock()
        mock_scheduler = MagicMock()
        mock_setup_optimizer.return_value = (mock_optimizer, mock_scheduler)

        mock_tensor_instance = MagicMock()
        mock_tensor_instance.item.return_value = 0.0
        mock_tensor.return_value = mock_tensor_instance

        mock_checkpoint_exists.return_value = False

        policy_cfg = {
            "megatron_cfg": {
                "freeze_moe_router": True,  # Enable MoE router freezing
                "freeze_config": {"unfreeze_indexer": True},
                "freeze_params_regex": r"^decoder\.indexer\.",
            }
        }

        def _replace_indexer(megatron_model):
            chunks = (
                megatron_model if isinstance(megatron_model, list) else [megatron_model]
            )
            for model_module in chunks:
                target = (
                    model_module.module
                    if isinstance(model_module, Float16Module)
                    else model_module
                )
                target.decoder.indexer = torch.nn.Linear(4, 4, bias=False)

        result = setup_model_and_optimizer(
            policy_cfg=policy_cfg,
            megatron_cfg=mock_megatron_cfg,
            load_optimizer=True,
            additional_pre_wrap_hooks=[_replace_indexer],
        )

        # Verify get_model was called (the mixed_precision_wrapper should be CustomFloat16Module)
        mock_get_model.assert_called_once()
        call_kwargs = mock_get_model.call_args[1]
        hooks = call_kwargs.get("pre_wrap_hook", [])
        assert len(hooks) == 4

        # Verify hooks handle both production list-of-unwrapped-chunks and Float16Module
        # inputs, unwrap inner_layer, and run freeze_params_regex last.
        def _make_fake_model():
            def _router_layer():
                layer = torch.nn.Module()
                layer.mlp = torch.nn.Module()
                layer.mlp.router = torch.nn.Linear(4, 4, bias=False)
                return layer

            direct_layer = _router_layer()
            wrapped_layer = torch.nn.Module()
            wrapped_layer.inner_layer = _router_layer()
            model = torch.nn.Module()
            model.decoder = torch.nn.Module()
            model.decoder.layers = torch.nn.ModuleList([direct_layer, wrapped_layer])
            model.decoder.indexer = torch.nn.Linear(4, 4, bias=False)
            model.proj = torch.nn.Linear(4, 4, bias=False)
            model.freeze = lambda unfreeze_indexer=False: (
                model.decoder.indexer.weight.requires_grad_(True)
                if unfreeze_indexer
                else None
            )
            return model, direct_layer, wrapped_layer

        chunk_specs = [_make_fake_model(), _make_fake_model()]
        chunk_list = [m for m, _, _ in chunk_specs]
        for hook in hooks:
            hook(chunk_list)
        for model, direct_layer, wrapped_layer in chunk_specs:
            assert direct_layer.mlp.router.weight.requires_grad is False
            assert wrapped_layer.inner_layer.mlp.router.weight.requires_grad is False
            assert model.decoder.indexer.weight.requires_grad is False
            assert model.proj.weight.requires_grad is True

        wrapped_model, direct_layer, wrapped_layer = _make_fake_model()
        fp16_wrapped = Float16Module.__new__(Float16Module)
        torch.nn.Module.__init__(fp16_wrapped)
        fp16_wrapped.module = wrapped_model
        for hook in hooks:
            hook(fp16_wrapped)
        assert direct_layer.mlp.router.weight.requires_grad is False
        assert wrapped_layer.inner_layer.mlp.router.weight.requires_grad is False
        assert wrapped_model.decoder.indexer.weight.requires_grad is False
        assert wrapped_model.proj.weight.requires_grad is True

        # A pattern matching zero parameters across all ranks fails loud.
        from nemo_rl.models.megatron.setup import _create_freeze_params_regex_hook

        no_match_hook = _create_freeze_params_regex_hook(r"^does_not_exist\.")
        with pytest.raises(ValueError, match="matched 0 parameters across all ranks"):
            no_match_hook([wrapped_model])

        assert result.param_sync_func == mock_model_chunk.start_param_sync

    def test_moe_float16_module_re_enables_float32_bias_through_inner_layer(self):
        """MoEFloat16Module.re_enable_float32_expert_bias reaches direct, wrapped, VLM, and MTP routers."""
        from nemo_rl.models.megatron.setup import MoEFloat16Module

        def _make_router():
            router = torch.nn.Module()
            router._maintain_float32_expert_bias = MagicMock()
            return router

        def _make_layer():
            layer = torch.nn.Module()
            layer.mlp = torch.nn.Module()
            layer.mlp.router = _make_router()
            return layer

        direct_layer = _make_layer()
        wrapped_layer = torch.nn.Module()
        wrapped_layer.inner_layer = _make_layer()
        mtp_router = _make_router()

        fake_model = torch.nn.Module()
        fake_model.thinker = torch.nn.Module()
        fake_model.thinker.language_model = torch.nn.Module()
        fake_model.thinker.language_model.decoder = torch.nn.Module()
        fake_model.thinker.language_model.decoder.layers = torch.nn.ModuleList(
            [direct_layer, wrapped_layer]
        )
        fake_model.thinker.language_model.mtp = torch.nn.Module()
        fake_model.thinker.language_model.mtp.router = mtp_router

        moe_fp16 = MoEFloat16Module.__new__(MoEFloat16Module)
        torch.nn.Module.__init__(moe_fp16)
        moe_fp16.module = fake_model
        moe_fp16.re_enable_float32_expert_bias()
        direct_layer.mlp.router._maintain_float32_expert_bias.assert_called_once()
        wrapped_router = wrapped_layer.inner_layer.mlp.router
        wrapped_router._maintain_float32_expert_bias.assert_called_once()
        mtp_router._maintain_float32_expert_bias.assert_called_once()

    def test_freeze_params_regex_rejects_asymmetric_tied_embedding_freeze_under_pp(
        self, monkeypatch
    ):
        """Under PP > 1 with tied embeddings, freezing only one side fails fast."""
        from nemo_rl.models.megatron import setup as setup_mod

        embd_group = object()

        def _fake_model(*, share_tied: bool = True):
            model = torch.nn.Module()
            model.embedding = torch.nn.Module()
            model.embedding.word_embeddings = torch.nn.Linear(4, 4, bias=False)
            model.share_embeddings_and_output_weights = share_tied
            model.config = SimpleNamespace(mtp_num_layers=0)
            model.shared_embedding_or_output_weight = (
                lambda: model.embedding.word_embeddings.weight
            )
            return model

        def _run_with_peer_state(*, peer_has_weight: int, peer_frozen: int):
            model = _fake_model()

            def _fake_all_reduce(tensor, op=None, group=None):
                if group is embd_group:
                    tensor[0] += peer_has_weight
                    tensor[1] += peer_frozen

            monkeypatch.setattr(
                setup_mod.torch.distributed, "is_initialized", lambda: True
            )
            monkeypatch.setattr(
                setup_mod.torch.distributed, "get_backend", lambda: "gloo"
            )
            monkeypatch.setattr(setup_mod.torch.distributed, "get_rank", lambda: 0)
            monkeypatch.setattr(
                setup_mod.torch.distributed,
                "get_world_size",
                lambda group=None: 2 if group is embd_group else 2,
            )
            monkeypatch.setattr(
                setup_mod.torch.distributed,
                "get_process_group_ranks",
                lambda group: [0, 1],
            )
            monkeypatch.setattr(
                setup_mod.torch.distributed, "all_reduce", _fake_all_reduce
            )
            monkeypatch.setattr(
                setup_mod.parallel_state, "model_parallel_is_initialized", lambda: True
            )
            monkeypatch.setattr(
                setup_mod.parallel_state,
                "get_embedding_group",
                lambda check_initialized=False: embd_group,
            )
            monkeypatch.setattr(
                setup_mod.parallel_state,
                "is_pipeline_first_stage",
                lambda ignore_virtual=True: True,
            )
            hook = setup_mod._create_freeze_params_regex_hook(
                r"^embedding\.word_embeddings\."
            )
            hook([model])

        # Stage 0 froze word_embeddings while stage 1 left output_layer unfrozen -> fail fast.
        with pytest.raises(ValueError, match="only a subset of pipeline stages"):
            _run_with_peer_state(peer_has_weight=1, peer_frozen=0)

        # Both stages froze their side of the tied embedding -> allowed.
        _run_with_peer_state(peer_has_weight=1, peer_frozen=1)


@pytest.mark.mcore
class TestSetupReferenceModelState:
    """Tests for setup_reference_model_state function."""

    @pytest.mark.parametrize("peft_enabled", [False, True])
    @patch("nemo_rl.models.megatron.setup._create_peft_pre_wrap_hook")
    @patch("nemo_rl.models.megatron.setup.ProcessGroupCollection")
    @patch("nemo_rl.models.megatron.setup.init_checkpointing_context")
    @patch("nemo_rl.models.megatron.setup.GlobalState")
    @patch("nemo_rl.models.megatron.setup.get_model")
    @patch("nemo_rl.models.megatron.setup.checkpoint_exists")
    @patch("nemo_rl.models.megatron.setup.clear_global_router_replay_instances")
    @patch("nemo_rl.models.megatron.setup.load_checkpoint")
    @patch("nemo_rl.models.megatron.setup.HAVE_FSDP2", False)
    def test_setup_reference_model(
        self,
        mock_load_checkpoint,
        mock_clear_global_router_replay_instances,
        mock_checkpoint_exists,
        mock_get_model,
        mock_global_state,
        mock_init_ckpt_context,
        mock_pg_collection,
        mock_create_peft_pre_wrap_hook: MagicMock,
        peft_enabled: bool,
        capsys,
    ):
        """Test setup_reference_model_state when checkpoint exists."""
        from nemo_rl.models.megatron.setup import setup_reference_model_state

        # Setup mocks
        mock_state = MagicMock()
        mock_global_state.return_value = mock_state

        mock_megatron_cfg = MagicMock()
        mock_megatron_cfg.dist.use_torch_fsdp2 = False

        # Create mock model with state dict
        mock_model = MagicMock()
        mock_model.state_dict.return_value = {
            "layer1.weight": torch.nn.Parameter(
                torch.tensor([1.0, 2.0]), requires_grad=False
            ),
            "layer1.adapter.weight": torch.nn.Parameter(torch.tensor([3.0])),
            "expert_bias": torch.tensor([0.1]),
            "_extra_state": {"step": 4},
        }
        mock_get_model.return_value = [mock_model]

        mock_checkpoint_exists.return_value = True

        config = {
            "megatron_cfg": {
                "freeze_moe_router": False,
                "peft": {
                    "enabled": peft_enabled,
                    "dim": 8,
                    "alpha": 16,
                    "target_modules": [],
                    "exclude_modules": [],
                    "dropout": 0.0,
                    "dropout_position": "pre",
                    "a2a_experimental": False,
                    "lora_dtype": None,
                },
            }
        }

        result = setup_reference_model_state(
            config=config,
            megatron_cfg=mock_megatron_cfg,
            pretrained_path="/path/to/pretrained",
        )

        # Verify checkpoint was loaded
        assert mock_load_checkpoint.call_count == int(not peft_enabled)

        # Verify model was set to eval mode
        mock_model.eval.assert_called_once()

        # Verify state dict is returned
        assert isinstance(result, dict)
        assert ("layer1.weight" in result) == (not peft_enabled)
        assert "layer1.adapter.weight" in result
        assert "expert_bias" in result
        assert result["_extra_state"] == {"step": 4}
        mock_model.state_dict.assert_called_once_with(keep_vars=True)

        # Verify tensors are on CPU
        adapter = result["layer1.adapter.weight"]
        assert adapter.device.type == "cpu"
        assert not adapter.requires_grad
        torch.testing.assert_close(adapter, torch.tensor([3.0]))
        assert (
            adapter.data_ptr()
            != mock_model.state_dict.return_value["layer1.adapter.weight"].data_ptr()
        )

        captured = capsys.readouterr()
        assert "Reference model loaded" in captured.out
        mock_clear_global_router_replay_instances.assert_called_once()

    @patch("nemo_rl.models.megatron.setup.ProcessGroupCollection")
    @patch("nemo_rl.models.megatron.setup.init_checkpointing_context")
    @patch("nemo_rl.models.megatron.setup.GlobalState")
    @patch("nemo_rl.models.megatron.setup.get_model")
    @patch("nemo_rl.models.megatron.setup.clear_global_router_replay_instances")
    def test_setup_reference_model_clears_router_replay_on_get_model_error(
        self,
        mock_clear_global_router_replay_instances,
        mock_get_model,
        mock_global_state,
        mock_init_ckpt_context,
        mock_pg_collection,
    ):
        """Test setup_reference_model_state cleans the temporary RouterReplay registry on setup errors."""
        from nemo_rl.models.megatron.setup import setup_reference_model_state

        mock_global_state.return_value = MagicMock()
        mock_megatron_cfg = MagicMock()
        mock_get_model.side_effect = RuntimeError("reference model setup failed")

        config = {
            "megatron_cfg": {
                "freeze_moe_router": False,
            }
        }

        with pytest.raises(RuntimeError, match="reference model setup failed"):
            setup_reference_model_state(
                config=config,
                megatron_cfg=mock_megatron_cfg,
                pretrained_path="/path/to/pretrained",
            )

        mock_clear_global_router_replay_instances.assert_called_once()


@pytest.mark.mcore
class TestFinalizeMegatronSetup:
    """Tests for finalize_megatron_setup function."""

    @pytest.mark.parametrize("use_gigatoken", [None, False, True])
    @patch("nemo_rl.models.megatron.setup.ProcessGroupCollection")
    @patch("nemo_rl.models.megatron.setup._update_model_config_funcs")
    @patch("nemo_rl.models.megatron.setup.build_tokenizer")
    @patch("nemo_rl.models.megatron.setup.AutoBridge")
    @patch("nemo_rl.models.megatron.setup.get_model_config")
    def test_basic_finalize_setup(
        self,
        mock_get_model_config,
        mock_auto_bridge,
        mock_build_tokenizer,
        mock_update_model_config,
        mock_pg_collection,
        use_gigatoken,
    ):
        """Test basic finalize_megatron_setup."""
        from nemo_rl.models.megatron.setup import finalize_megatron_setup

        # Setup mocks
        mock_megatron_cfg = MagicMock()
        mock_megatron_cfg.model.make_vocab_size_divisible_by = 128

        mock_model = MagicMock()
        runtime_model_config = MagicMock()
        mock_get_model_config.return_value = runtime_model_config
        mock_optimizer = MagicMock()

        mock_worker_sharding = MagicMock()
        mock_worker_sharding.get_axis_size.return_value = 4  # dp_size = 4

        mock_tokenizer = MagicMock()
        mock_build_tokenizer.return_value = mock_tokenizer

        mock_bridge = MagicMock()
        mock_auto_bridge.from_hf_pretrained.return_value = mock_bridge

        config = {
            "megatron_cfg": {
                "tensor_model_parallel_size": 2,
                "optimizer": {
                    "use_distributed_optimizer": False,
                },
                "distributed_data_parallel_config": {
                    "overlap_param_gather": False,
                },
            }
        }
        if use_gigatoken is not None:
            config["tokenizer"] = {"use_gigatoken": use_gigatoken}

        result = finalize_megatron_setup(
            config=config,
            megatron_cfg=mock_megatron_cfg,
            hf_model_name="test-model",
            worker_sharding_annotations=mock_worker_sharding,
            model=mock_model,
            optimizer=mock_optimizer,
        )

        # Verify return values
        megatron_tokenizer, megatron_bridge, should_disable_hook, dp_size = result
        assert megatron_tokenizer == mock_tokenizer
        assert megatron_bridge == mock_bridge
        assert should_disable_hook is False
        assert dp_size == 4

        # Verify function calls
        mock_update_model_config.assert_called_once()
        mock_get_model_config.assert_called_once_with(mock_model)
        assert mock_update_model_config.call_args.args[1] is runtime_model_config
        mock_build_tokenizer.assert_called_once()
        assert mock_build_tokenizer.call_args.args[0].use_gigatoken is bool(
            use_gigatoken
        )
        mock_auto_bridge.from_hf_pretrained.assert_called_once_with(
            "test-model", trust_remote_code=True
        )


@pytest.mark.mcore
class TestDraftSetup:
    """Tests for Eagle draft-model setup utilities."""

    @staticmethod
    def _build_model_provider():
        return SimpleNamespace(
            tensor_model_parallel_size=1,
            pipeline_model_parallel_size=1,
            expert_tensor_parallel_size=1,
            sequence_parallel=False,
            use_cpu_initialization=True,
            fp16=False,
            bf16=False,
            params_dtype=torch.float32,
            pipeline_dtype=torch.float32,
            ffn_hidden_size=16,
            num_attention_heads=2,
            kv_channels=4,
            num_query_groups=2,
            init_method_std=0.02,
            layernorm_epsilon=1e-5,
            add_bias_linear=False,
            attention_dropout=0.0,
            hidden_size=8,
            vocab_size=8,
            seq_length=16,
            position_embedding_type="rope",
            rotary_percent=1.0,
            rotary_base=10000,
            rope_scaling=None,
            rope_scaling_factor=None,
            num_layers=4,
        )

    @patch("nemo_rl.models.megatron.setup.get_pg_collection")
    @patch("nemo_rl.models.megatron.draft.training.build_draft_model")
    def test_draft_pre_wrap_hook_attaches_only_owner_chunk(
        self, mock_build_draft_model, mock_get_pg_collection
    ):
        """The nested draft model should attach only to the owner post-process chunk."""
        from nemo_rl.models.megatron.setup import _create_draft_pre_wrap_hook
        from nemo_rl.models.policy.draft_config import Eagle3DraftConfig

        class DummyChunk(torch.nn.Module):
            def __init__(self, *, post_process: bool = False):
                super().__init__()
                self.post_process = post_process

        chunks = [
            DummyChunk(post_process=False),
            DummyChunk(post_process=True),
            DummyChunk(post_process=False),
        ]
        draft_model = torch.nn.Linear(2, 2, bias=False)
        mock_build_draft_model.return_value = draft_model
        mock_get_pg_collection.return_value = MagicMock()

        hook = _create_draft_pre_wrap_hook(
            policy_cfg={"draft": Eagle3DraftConfig(enabled=True, model_name=None)},
            megatron_cfg=MagicMock(),
            state=MagicMock(),
            preload_policy_from_pretrained=False,
        )

        returned_model = hook(chunks)

        assert returned_model is chunks
        assert getattr(chunks[0], "draft_model", None) is None
        assert chunks[1].draft_model is draft_model
        assert getattr(chunks[2], "draft_model", None) is None
        mock_build_draft_model.assert_called_once()
        assert (
            mock_build_draft_model.call_args.kwargs["policy_model_chunk"] is chunks[1]
        )

    @pytest.mark.parametrize(
        "draft_cfg_kind", ["absent", "dict-disabled", "typed-disabled"]
    )
    @patch("nemo_rl.models.megatron.setup._load_checkpoint_from_path")
    @patch("nemo_rl.models.megatron.setup.get_pg_collection")
    @patch("nemo_rl.models.megatron.draft.training.build_draft_model")
    def test_draft_pre_wrap_hook_is_identity_when_draft_disabled(
        self,
        mock_build_draft_model,
        mock_get_pg_collection,
        mock_load_checkpoint,
        draft_cfg_kind,
    ):
        """A disabled draft config must leave the policy chunks untouched.

        `_create_draft_pre_wrap_hook` resolves the speculator eagerly, so a
        disabled or absent config has to short-circuit before the builder, the
        process-group lookup and the pretrained preload run.
        """
        from nemo_rl.models.megatron.setup import _create_draft_pre_wrap_hook
        from nemo_rl.models.policy.draft_config import Eagle3DraftConfig

        class DummyChunk(torch.nn.Module):
            def __init__(self, *, post_process: bool = False):
                super().__init__()
                self.post_process = post_process

        chunks = [
            DummyChunk(post_process=False),
            DummyChunk(post_process=True),
        ]
        if draft_cfg_kind == "absent":
            policy_cfg = {}
        elif draft_cfg_kind == "dict-disabled":
            policy_cfg = {"draft": {"enabled": False}}
        else:
            policy_cfg = {"draft": Eagle3DraftConfig(enabled=False, model_name=None)}

        hook = _create_draft_pre_wrap_hook(
            policy_cfg=policy_cfg,
            megatron_cfg=MagicMock(),
            state=MagicMock(),
            # True so the preload branch would fire if the disabled config were
            # not short-circuited.
            preload_policy_from_pretrained=True,
        )

        returned_model = hook(chunks)

        assert returned_model is chunks
        assert all(getattr(chunk, "draft_model", None) is None for chunk in chunks)
        mock_build_draft_model.assert_not_called()
        mock_get_pg_collection.assert_not_called()
        mock_load_checkpoint.assert_not_called()

    @patch("nemo_rl.models.megatron.draft.utils.copy_policy_lm_head_to_draft")
    @patch("nemo_rl.models.megatron.draft.utils.load_hf_weights_to_eagle")
    @patch("nemo_rl.models.megatron.draft.eagle.EagleModel")
    @patch("transformers.AutoConfig.from_pretrained")
    def test_build_draft_model_falls_back_to_policy_lm_head(
        self,
        mock_auto_config,
        mock_eagle_model,
        mock_load_hf_weights,
        mock_copy_lm_head,
    ):
        """Missing draft LM-head weights should fall back to the policy LM head."""
        from nemo_rl.models.megatron.draft.utils import build_draft_model
        from nemo_rl.models.policy.draft_config import Eagle3DraftConfig

        mock_auto_config.return_value.to_dict.return_value = {
            "num_hidden_layers": 2,
            "intermediate_size": 16,
            "num_attention_heads": 2,
            "head_dim": 4,
            "num_key_value_heads": 2,
            "rms_norm_eps": 1e-5,
            "attention_dropout": 0.0,
            "hidden_size": 8,
            "vocab_size": 8,
            "eagle_aux_hidden_state_layer_ids": [0, 2],
        }
        draft_model = MagicMock()
        draft_model.modules.return_value = []
        mock_eagle_model.return_value = draft_model
        mock_load_hf_weights.return_value = (
            ["eagle_module.eagle_output_layer.weight"],
            [],
        )
        policy_model_chunk = MagicMock()

        returned_model = build_draft_model(
            model_provider=self._build_model_provider(),
            draft_config=Eagle3DraftConfig(enabled=True, model_name="dummy-draft"),
            pg_collection=SimpleNamespace(tp=None),
            policy_model_chunk=policy_model_chunk,
        )

        assert returned_model is draft_model
        mock_copy_lm_head.assert_called_once_with(
            draft_model=draft_model,
            policy_model_chunk=policy_model_chunk,
        )

    @patch("nemo_rl.models.megatron.draft.utils.unwrap_model")
    def test_copy_policy_lm_head_to_draft_raises_on_shape_mismatch(
        self, mock_unwrap_model
    ):
        """Selected policy rows must match the draft LM-head shard shape."""
        from nemo_rl.models.megatron.draft.utils import copy_policy_lm_head_to_draft

        policy_model = SimpleNamespace(
            share_embeddings_and_output_weights=False,
            output_layer=SimpleNamespace(weight=torch.randn(2, 4)),
        )
        mock_unwrap_model.return_value = policy_model
        draft_model = SimpleNamespace(
            config=SimpleNamespace(draft_vocab_size=2),
            eagle_module=SimpleNamespace(
                eagle_output_layer=SimpleNamespace(weight=torch.zeros(3, 4)),
                d2t=None,
            ),
        )

        with pytest.raises(RuntimeError, match="local shard shapes differ"):
            copy_policy_lm_head_to_draft(
                draft_model=draft_model,
                policy_model_chunk=MagicMock(),
            )

    @patch("nemo_rl.models.megatron.setup.get_pg_collection")
    @patch("nemo_rl.models.megatron.draft.training.build_draft_model")
    def test_attached_draft_state_is_serializable(
        self, mock_build_draft_model, mock_get_pg_collection
    ):
        """Attached draft modules should be part of the owner chunk state_dict."""
        from nemo_rl.models.megatron.setup import _create_draft_pre_wrap_hook
        from nemo_rl.models.policy.draft_config import Eagle3DraftConfig

        class DummyChunk(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.post_process = True
                self.base = torch.nn.Linear(2, 2, bias=False)

        mock_get_pg_collection.return_value = MagicMock()

        def attach_fresh_draft():
            chunk = DummyChunk()
            hook = _create_draft_pre_wrap_hook(
                policy_cfg={"draft": Eagle3DraftConfig(enabled=True, model_name=None)},
                megatron_cfg=MagicMock(),
                state=MagicMock(),
                preload_policy_from_pretrained=False,
            )
            hook([chunk])
            return chunk

        original_draft = torch.nn.Linear(2, 2, bias=False)
        with torch.no_grad():
            original_draft.weight.fill_(3.14)
        mock_build_draft_model.return_value = original_draft
        owner_chunk = attach_fresh_draft()
        state_dict = owner_chunk.state_dict()

        assert "draft_model.weight" in state_dict

        restored_draft = torch.nn.Linear(2, 2, bias=False)
        mock_build_draft_model.return_value = restored_draft
        restored_chunk = attach_fresh_draft()
        restored_chunk.load_state_dict(state_dict)

        torch.testing.assert_close(
            restored_chunk.draft_model.weight,
            owner_chunk.draft_model.weight,
        )


@pytest.mark.mcore
class TestForceSyncOptimizerFp32FromModel:
    """Tests for _force_sync_optimizer_fp32_from_model.

    Regression coverage for the optimizer_cpu_offload=True bug where the FP32
    master copies kept by HybridDeviceOptimizer were left at random init after a
    fine-tune checkpoint load, so the first optimizer step reverted the BF16
    model to ~random. The helper must propagate the loaded BF16 model params to
    all three FP32 levels (GPU shards, CPU clones, and the extra FP32 copy).
    """

    @staticmethod
    def _patch_hdo_class(monkeypatch, hdo_cls):
        """Make the in-function ``import HybridDeviceOptimizer`` resolve to hdo_cls.

        The helper imports it lazily from
        ``megatron.core.optimizer.cpu_offloading.hybrid_optimizer``; that module
        may be absent (or fail to import) in a CPU-only unit-test env, so we
        inject a stub module exposing the class we want isinstance() to match.
        """
        import sys
        import types

        pkg_path = "megatron.core.optimizer.cpu_offloading.hybrid_optimizer"
        # Ensure every intermediate package exists so the dotted import resolves.
        accum = ""
        for part in pkg_path.split("."):
            accum = f"{accum}.{part}" if accum else part
            if accum not in sys.modules:
                monkeypatch.setitem(sys.modules, accum, types.ModuleType(accum))
        stub_mod = sys.modules[pkg_path]
        monkeypatch.setattr(stub_mod, "HybridDeviceOptimizer", hdo_cls, raising=False)

    def _make_distrib_opt(
        self,
        hdo_cls,
        *,
        param_start=0,
        param_end=4,
        shard_is_none=False,
        with_hdo_attrs=True,
    ):
        """Build a fake distributed optimizer wrapping a HybridDeviceOptimizer.

        - Level 1: a BF16 model param with distinct per-element values (so a
          partial shard slice is genuinely exercised) and a stale FP32 GPU shard
          (zeros) covering ``[param_start:param_end]``.
        - Level 2: a CPU clone (stale zeros) keyed by a GPU *model* param holding
          its loaded weights -- mirroring the real
          ``gpu_params_map_cpu_copy`` semantic where the key IS the model param,
          so after the sync the clone must hold those loaded weights.
        - Level 3: tracked via update_fp32_param_by_new_param() being called.

        shard_is_none      -> Level 1 shard param is None (must be skipped).
        with_hdo_attrs=False -> HDO exposes neither gpu_params_map_cpu_copy nor
                                update_fp32_param_by_new_param (levels 2 & 3 skip).
        """
        model_param = torch.tensor([10.0, 11.0, 12.0, 13.0])
        shard_len = param_end - param_start
        shard_main_param = None if shard_is_none else torch.zeros(shard_len)

        # The dict key is a GPU model param holding loaded weights; the helper
        # copies key.data -> clone, so the clone must end up == these weights.
        gpu_model_param = torch.tensor([20.0, 21.0])
        cpu_clone = torch.zeros(2)  # stale "random init"

        level3_called = {"count": 0}

        class _HDO(hdo_cls):
            def __init__(self):
                if with_hdo_attrs:
                    self.gpu_params_map_cpu_copy = {gpu_model_param: cpu_clone}

            if with_hdo_attrs:

                def update_fp32_param_by_new_param(self):
                    level3_called["count"] += 1

        hdo = _HDO()

        class _DistribOpt:
            def __init__(self):
                self.optimizer = hdo
                self.model_float16_groups = [[model_param]]
                self.shard_fp32_from_float16_groups = [[shard_main_param]]

            def _get_model_param_range_map(self, param):
                return {"param": SimpleNamespace(start=param_start, end=param_end)}

        return SimpleNamespace(
            distrib_opt=_DistribOpt(),
            model_param=model_param,
            shard_main_param=shard_main_param,
            param_start=param_start,
            param_end=param_end,
            gpu_model_param=gpu_model_param,
            cpu_clone=cpu_clone,
            level3_called=level3_called,
        )

    def test_syncs_all_three_fp32_levels(self, monkeypatch):
        """All three FP32 copies must be refreshed from the BF16 model params."""
        from nemo_rl.models.megatron import setup as setup_mod

        class _HybridDeviceOptimizer:
            pass

        self._patch_hdo_class(monkeypatch, _HybridDeviceOptimizer)
        fake = self._make_distrib_opt(_HybridDeviceOptimizer)

        setup_mod._force_sync_optimizer_fp32_from_model(
            fake.distrib_opt, model=MagicMock()
        )

        # Level 1: GPU FP32 shard now matches the model param slice (not zeros).
        torch.testing.assert_close(
            fake.shard_main_param, fake.model_param[fake.param_start : fake.param_end]
        )
        # Level 2: CPU clone now holds the loaded weights from its model param key.
        torch.testing.assert_close(fake.cpu_clone, fake.gpu_model_param)
        # Level 3: the extra FP32 working-copy refresh hook fired exactly once.
        assert fake.level3_called["count"] == 1

    def test_syncs_partial_shard_slice(self, monkeypatch):
        """A non-trivial per-DP-rank shard range must copy the right model slice.

        The whole point of the distributed optimizer is partial shards; the
        helper slices ``model_param.view(-1)[start:end]``. A full-range-only
        test would pass even if the offset arithmetic were wrong.
        """
        from nemo_rl.models.megatron import setup as setup_mod

        class _HybridDeviceOptimizer:
            pass

        self._patch_hdo_class(monkeypatch, _HybridDeviceOptimizer)
        fake = self._make_distrib_opt(
            _HybridDeviceOptimizer, param_start=2, param_end=4
        )

        setup_mod._force_sync_optimizer_fp32_from_model(
            fake.distrib_opt, model=MagicMock()
        )

        # shard covers elements [2:4] -> must be [12.0, 13.0], not [10.0, 11.0].
        torch.testing.assert_close(fake.shard_main_param, torch.tensor([12.0, 13.0]))

    def test_skips_none_shard_param(self, monkeypatch):
        """A None FP32 shard param is skipped without crashing; levels 2/3 run."""
        from nemo_rl.models.megatron import setup as setup_mod

        class _HybridDeviceOptimizer:
            pass

        self._patch_hdo_class(monkeypatch, _HybridDeviceOptimizer)
        fake = self._make_distrib_opt(_HybridDeviceOptimizer, shard_is_none=True)

        # Must not raise on the None shard, and must still sync levels 2 & 3.
        setup_mod._force_sync_optimizer_fp32_from_model(
            fake.distrib_opt, model=MagicMock()
        )

        torch.testing.assert_close(fake.cpu_clone, fake.gpu_model_param)
        assert fake.level3_called["count"] == 1

    def test_skips_absent_hdo_attrs(self, monkeypatch):
        """If the HDO lacks the level-2/3 members, those levels are safely skipped.

        Level 1 (on the distributed optimizer) must still run.
        """
        from nemo_rl.models.megatron import setup as setup_mod

        class _HybridDeviceOptimizer:
            pass

        self._patch_hdo_class(monkeypatch, _HybridDeviceOptimizer)
        fake = self._make_distrib_opt(_HybridDeviceOptimizer, with_hdo_attrs=False)

        setup_mod._force_sync_optimizer_fp32_from_model(
            fake.distrib_opt, model=MagicMock()
        )

        # Level 1 still applied; levels 2/3 silently skipped (no clone sync, no
        # level-3 call) and no crash.
        torch.testing.assert_close(
            fake.shard_main_param, fake.model_param[fake.param_start : fake.param_end]
        )
        torch.testing.assert_close(fake.cpu_clone, torch.zeros(2))
        assert fake.level3_called["count"] == 0

    def test_handles_chained_optimizers(self, monkeypatch):
        """A ChainedOptimizer is walked sub-optimizer by sub-optimizer."""
        from nemo_rl.models.megatron import setup as setup_mod

        class _HybridDeviceOptimizer:
            pass

        self._patch_hdo_class(monkeypatch, _HybridDeviceOptimizer)
        a = self._make_distrib_opt(_HybridDeviceOptimizer)
        b = self._make_distrib_opt(_HybridDeviceOptimizer)

        chained = SimpleNamespace(
            chained_optimizers=[
                SimpleNamespace(chained_optimizers=[a.distrib_opt, b.distrib_opt])
            ]
        )

        setup_mod._force_sync_optimizer_fp32_from_model(chained, model=MagicMock())

        for fake in (a, b):
            torch.testing.assert_close(
                fake.shard_main_param,
                fake.model_param[fake.param_start : fake.param_end],
            )
            torch.testing.assert_close(fake.cpu_clone, fake.gpu_model_param)
            assert fake.level3_called["count"] == 1

    def test_noop_when_not_hybrid_device_optimizer(self, monkeypatch):
        """A non-HybridDeviceOptimizer inner optimizer must be left untouched."""
        from nemo_rl.models.megatron import setup as setup_mod

        class _HybridDeviceOptimizer:
            pass

        # The real HDO class is patched in, but our optimizer is NOT an instance.
        self._patch_hdo_class(monkeypatch, _HybridDeviceOptimizer)

        shard_main_param = torch.zeros(4)
        plain_opt = SimpleNamespace(
            optimizer=object(),  # not a HybridDeviceOptimizer
            model_float16_groups=[[torch.full((4,), 7.0)]],
            shard_fp32_from_float16_groups=[[shard_main_param]],
        )

        setup_mod._force_sync_optimizer_fp32_from_model(plain_opt, model=MagicMock())

        # Untouched: the helper short-circuits before touching the FP32 shard.
        torch.testing.assert_close(shard_main_param, torch.zeros(4))

    def test_noop_when_hybrid_optimizer_import_unavailable(self, monkeypatch):
        """If HybridDeviceOptimizer can't be imported, the helper is a safe no-op."""
        import sys

        from nemo_rl.models.megatron import setup as setup_mod

        # Force the lazy import to fail by removing the module and blocking reimport.
        pkg_path = "megatron.core.optimizer.cpu_offloading.hybrid_optimizer"
        monkeypatch.setitem(sys.modules, pkg_path, None)

        shard_main_param = torch.zeros(4)
        fake_opt = SimpleNamespace(
            optimizer=object(),
            model_float16_groups=[[torch.full((4,), 7.0)]],
            shard_fp32_from_float16_groups=[[shard_main_param]],
        )

        # Must not raise even though the import fails.
        setup_mod._force_sync_optimizer_fp32_from_model(fake_opt, model=MagicMock())

        torch.testing.assert_close(shard_main_param, torch.zeros(4))

    def test_megatron_internals_have_not_drifted(self):
        """Tripwire: fail loudly if Megatron renames the internals we depend on.

        The helper guards every access with isinstance/hasattr, so if upstream
        renames any of these members it silently becomes a no-op -- the bug
        returns while every stub-based test above stays green. This is the one
        test that catches that, by asserting the real classes still expose the
        exact names the helper reads. Instance attributes are set in __init__
        (so not visible on the class object); we assert their names still appear
        in the class source. Skips when mcore/Megatron is unavailable.
        """
        import inspect

        pytest.importorskip(
            "megatron.core.optimizer.cpu_offloading.hybrid_optimizer",
            reason="requires the mcore extra (real Megatron)",
        )
        from megatron.core.optimizer.cpu_offloading.hybrid_optimizer import (
            HybridDeviceOptimizer,
        )
        from megatron.core.optimizer.distrib_optimizer import DistributedOptimizer

        # Methods -- directly checkable on the class object.
        assert hasattr(HybridDeviceOptimizer, "update_fp32_param_by_new_param"), (
            "HybridDeviceOptimizer.update_fp32_param_by_new_param was renamed/removed; "
            "_force_sync_optimizer_fp32_from_model's level-3 sync is now a silent no-op."
        )
        assert hasattr(DistributedOptimizer, "_get_model_param_range_map"), (
            "DistributedOptimizer._get_model_param_range_map was renamed/removed; "
            "_force_sync_optimizer_fp32_from_model's level-1 slicing will break."
        )

        # Instance attributes -- assert their names still appear in the source.
        hdo_src = inspect.getsource(HybridDeviceOptimizer)
        for name in ("gpu_params_map_cpu_copy", "param_to_fp32_param"):
            assert name in hdo_src, (
                f"HybridDeviceOptimizer no longer references {name!r}; "
                "_force_sync_optimizer_fp32_from_model's level-2/3 sync is now a silent no-op."
            )
        do_src = inspect.getsource(DistributedOptimizer)
        for name in ("model_float16_groups", "shard_fp32_from_float16_groups"):
            assert name in do_src, (
                f"DistributedOptimizer no longer references {name!r}; "
                "_force_sync_optimizer_fp32_from_model's level-1 sync is now a silent no-op."
            )


@pytest.mark.mcore
class TestForceSyncModelFromOptimizerFp32:
    """Regression tests for the first forward after a full optimizer resume."""

    @staticmethod
    def _make_distrib_opt(hdo_cls, model_values=(0.0, 0.0), master_values=(3.0, 4.0)):
        model_param = torch.tensor(model_values)
        fp32_master = torch.tensor(master_values)

        class _HDO(hdo_cls):
            def __init__(self):
                self.param_to_fp32_param = {model_param: fp32_master}

        model_chunk = MagicMock()
        distrib_opt = SimpleNamespace(
            optimizer=_HDO(),
            model_chunks=[model_chunk],
        )
        return SimpleNamespace(
            distrib_opt=distrib_opt,
            model_param=model_param,
            fp32_master=fp32_master,
            model_chunk=model_chunk,
        )

    def test_restores_compute_params_and_forces_dp_sync(self, monkeypatch):
        """Loaded FP32 masters must reach BF16 shards before the first forward."""
        from nemo_rl.models.megatron import setup as setup_mod

        class _HybridDeviceOptimizer:
            pass

        TestForceSyncOptimizerFp32FromModel._patch_hdo_class(
            monkeypatch, _HybridDeviceOptimizer
        )
        fake = self._make_distrib_opt(_HybridDeviceOptimizer)

        setup_mod._force_sync_model_from_optimizer_fp32(fake.distrib_opt)

        torch.testing.assert_close(fake.model_param, fake.fp32_master)
        fake.model_chunk.start_param_sync.assert_called_once_with(force_sync=True)

    def test_handles_chained_optimizers(self, monkeypatch):
        """Every distributed optimizer in a chain is restored and synchronized."""
        from nemo_rl.models.megatron import setup as setup_mod

        class _HybridDeviceOptimizer:
            pass

        TestForceSyncOptimizerFp32FromModel._patch_hdo_class(
            monkeypatch, _HybridDeviceOptimizer
        )
        a = self._make_distrib_opt(
            _HybridDeviceOptimizer, model_values=(0.0, 0.0), master_values=(1.0, 2.0)
        )
        b = self._make_distrib_opt(
            _HybridDeviceOptimizer, model_values=(0.0, 0.0), master_values=(5.0, 6.0)
        )
        chained = SimpleNamespace(
            chained_optimizers=[
                SimpleNamespace(chained_optimizers=[a.distrib_opt, b.distrib_opt])
            ]
        )

        setup_mod._force_sync_model_from_optimizer_fp32(chained)

        for fake in (a, b):
            torch.testing.assert_close(fake.model_param, fake.fp32_master)
            fake.model_chunk.start_param_sync.assert_called_once_with(force_sync=True)

    def test_noop_for_non_hybrid_optimizer(self, monkeypatch):
        """Other optimizer implementations must remain untouched."""
        from nemo_rl.models.megatron import setup as setup_mod

        class _HybridDeviceOptimizer:
            pass

        TestForceSyncOptimizerFp32FromModel._patch_hdo_class(
            monkeypatch, _HybridDeviceOptimizer
        )
        model_chunk = MagicMock()
        plain_opt = SimpleNamespace(
            optimizer=object(),
            model_chunks=[model_chunk],
        )

        setup_mod._force_sync_model_from_optimizer_fp32(plain_opt)

        model_chunk.start_param_sync.assert_not_called()


@pytest.mark.mcore
class TestPeftWarmStart:
    """Tests for the megatron_cfg.peft.restore_from warm-start path."""

    @staticmethod
    def _peft_cfg(**overrides):
        """A complete megatron_cfg.peft config for an enabled LoRA run."""
        cfg = {
            "enabled": True,
            "target_modules": ["linear_qkv"],
            "exclude_modules": [],
            "dim": 8,
            "alpha": 32,
            "dropout": 0.0,
            "dropout_position": "pre",
            "lora_A_init_method": "xavier",
            "lora_B_init_method": "zero",
            "a2a_experimental": False,
            "lora_dtype": None,
        }
        cfg.update(overrides)
        return cfg

    def _make_donor_iter_dir(self, tmp_path, peft_section=None):
        """Create a donor iteration directory with a run_config.yaml."""
        iter_dir = tmp_path / "donor" / "iter_0000005"
        iter_dir.mkdir(parents=True)
        run_config = {"peft": peft_section} if peft_section is not None else {}
        with open(iter_dir / "run_config.yaml", "w") as f:
            yaml.dump(run_config, f)
        return iter_dir

    @pytest.mark.parametrize("key", ["target_modules", "exclude_modules"])
    def test_null_module_list_matches_empty(self, tmp_path, key):
        from nemo_rl.models.megatron.setup import _validate_peft_restore_config

        donor = self._peft_cfg(**{key: None})
        iter_dir = self._make_donor_iter_dir(tmp_path, donor)
        _validate_peft_restore_config(str(iter_dir), self._peft_cfg(**{key: []}))

    def test_moe_layout_uses_bridge_defaults(self, tmp_path):
        import nemo_rl.models.megatron.setup as setup_mod

        @dataclass
        class UpdatedLoRA(setup_mod.LoRA):
            normalize_moe_lora: bool = True

        iter_dir = self._make_donor_iter_dir(
            tmp_path, self._peft_cfg(normalize_moe_lora=True)
        )
        with patch.object(setup_mod, "LoRA", UpdatedLoRA):
            setup_mod._validate_peft_restore_config(str(iter_dir), self._peft_cfg())

    def test_resolve_iter_dir_directly(self, tmp_path):
        from nemo_rl.models.megatron.setup import _resolve_peft_restore_dir

        iter_dir = self._make_donor_iter_dir(tmp_path, {"dim": 8, "alpha": 32})
        assert _resolve_peft_restore_dir(str(iter_dir)) == str(iter_dir)

    def test_resolve_root_with_tracker_file(self, tmp_path):
        from nemo_rl.models.megatron.setup import _resolve_peft_restore_dir

        iter_dir = self._make_donor_iter_dir(tmp_path, {"dim": 8, "alpha": 32})
        with open(tmp_path / "donor" / "latest_checkpointed_iteration.txt", "w") as f:
            f.write("5")
        assert _resolve_peft_restore_dir(str(tmp_path / "donor")) == str(iter_dir)

    def test_resolve_root_with_iter_subdirs_fallback(self, tmp_path):
        from nemo_rl.models.megatron.setup import _resolve_peft_restore_dir

        iter_dir = self._make_donor_iter_dir(tmp_path, {"dim": 8, "alpha": 32})
        # No tracker file: falls back to scanning iter_* subdirectories.
        assert _resolve_peft_restore_dir(str(tmp_path / "donor")) == str(iter_dir)

    def test_resolve_missing_path_raises(self, tmp_path):
        from nemo_rl.models.megatron.setup import _resolve_peft_restore_dir

        with pytest.raises(FileNotFoundError, match="does not exist"):
            _resolve_peft_restore_dir(str(tmp_path / "nonexistent"))

    def test_resolve_root_without_iterations_raises(self, tmp_path):
        from nemo_rl.models.megatron.setup import _resolve_peft_restore_dir

        empty_root = tmp_path / "donor"
        empty_root.mkdir()
        with pytest.raises(FileNotFoundError, match="iter_"):
            _resolve_peft_restore_dir(str(empty_root))

    def test_resolve_iter_dir_missing_run_config_raises(self, tmp_path):
        from nemo_rl.models.megatron.setup import _resolve_peft_restore_dir

        iter_dir = tmp_path / "donor" / "iter_0000005"
        iter_dir.mkdir(parents=True)
        with pytest.raises(FileNotFoundError, match="run_config.yaml"):
            _resolve_peft_restore_dir(str(tmp_path / "donor"))

    def test_validate_config_match_passes(self, tmp_path):
        from nemo_rl.models.megatron.setup import _validate_peft_restore_config

        iter_dir = self._make_donor_iter_dir(tmp_path, self._peft_cfg())
        _validate_peft_restore_config(
            str(iter_dir), self._peft_cfg()
        )  # should not raise

    def test_validate_config_dim_mismatch_raises(self, tmp_path):
        from nemo_rl.models.megatron.setup import _validate_peft_restore_config

        iter_dir = self._make_donor_iter_dir(tmp_path, self._peft_cfg(dim=16))
        with pytest.raises(ValueError, match="dim"):
            _validate_peft_restore_config(str(iter_dir), self._peft_cfg())

    def test_validate_config_alpha_mismatch_raises(self, tmp_path):
        from nemo_rl.models.megatron.setup import _validate_peft_restore_config

        iter_dir = self._make_donor_iter_dir(tmp_path, self._peft_cfg(alpha=64))
        with pytest.raises(ValueError, match="alpha"):
            _validate_peft_restore_config(str(iter_dir), self._peft_cfg())

    def test_validate_config_missing_peft_section_raises(self, tmp_path):
        from nemo_rl.models.megatron.setup import _validate_peft_restore_config

        iter_dir = self._make_donor_iter_dir(tmp_path, peft_section=None)
        with pytest.raises(ValueError, match="no 'peft' section"):
            _validate_peft_restore_config(str(iter_dir), self._peft_cfg())

    def test_validate_config_missing_dim_key_raises(self, tmp_path):
        from nemo_rl.models.megatron.setup import _validate_peft_restore_config

        donor_section = self._peft_cfg()
        del donor_section["dim"]
        iter_dir = self._make_donor_iter_dir(tmp_path, donor_section)
        with pytest.raises(ValueError, match="'dim'"):
            _validate_peft_restore_config(str(iter_dir), self._peft_cfg())

    def test_validate_config_target_modules_mismatch_raises(self, tmp_path):
        """A superset donor must fail closed, not load silently.

        The adapter-only distributed load discards unrequested donor keys
        without any diagnostics (DCP ASSUME_OK_UNEXPECTED skips the mismatch
        check), so this comparison is the only thing standing between a
        superset donor and a partial warm start.
        """
        from nemo_rl.models.megatron.setup import _validate_peft_restore_config

        iter_dir = self._make_donor_iter_dir(
            tmp_path,
            self._peft_cfg(
                target_modules=[
                    "linear_qkv",
                    "linear_proj",
                    "linear_fc1",
                    "linear_fc2",
                ]
            ),
        )
        with pytest.raises(ValueError, match="target_modules"):
            _validate_peft_restore_config(str(iter_dir), self._peft_cfg())

    def test_validate_config_exclude_modules_mismatch_raises(self, tmp_path):
        from nemo_rl.models.megatron.setup import _validate_peft_restore_config

        iter_dir = self._make_donor_iter_dir(
            tmp_path, self._peft_cfg(exclude_modules=["lm_head"])
        )
        with pytest.raises(ValueError, match="exclude_modules"):
            _validate_peft_restore_config(str(iter_dir), self._peft_cfg())

    def test_validate_config_missing_target_modules_key_raises(self, tmp_path):
        from nemo_rl.models.megatron.setup import _validate_peft_restore_config

        donor_section = self._peft_cfg()
        del donor_section["target_modules"]
        iter_dir = self._make_donor_iter_dir(tmp_path, donor_section)
        with pytest.raises(ValueError, match="'target_modules'"):
            _validate_peft_restore_config(str(iter_dir), self._peft_cfg())

    def test_validate_config_module_order_does_not_matter(self, tmp_path):
        from nemo_rl.models.megatron.setup import _validate_peft_restore_config

        iter_dir = self._make_donor_iter_dir(
            tmp_path, self._peft_cfg(target_modules=["linear_qkv", "linear_proj"])
        )
        _validate_peft_restore_config(
            str(iter_dir),
            self._peft_cfg(target_modules=["linear_proj", "linear_qkv"]),
        )  # should not raise

    def test_validate_config_moe_shaping_mismatch_raises(self, tmp_path):
        from nemo_rl.models.megatron.setup import _validate_peft_restore_config

        donor_section = self._peft_cfg()
        donor_section["normalize_moe_lora"] = True  # run uses the default False
        iter_dir = self._make_donor_iter_dir(tmp_path, donor_section)
        with pytest.raises(ValueError, match="normalize_moe_lora"):
            _validate_peft_restore_config(str(iter_dir), self._peft_cfg())

    def test_validate_config_absent_moe_shaping_keys_pass(self, tmp_path):
        """Donors saved before these bridge fields existed are not blocked."""
        from nemo_rl.models.megatron.setup import _validate_peft_restore_config

        iter_dir = self._make_donor_iter_dir(tmp_path, self._peft_cfg())
        _validate_peft_restore_config(
            str(iter_dir), self._peft_cfg()
        )  # should not raise

    def test_warm_start_hook_loads_adapter_only_and_restores_cfg(self, tmp_path):
        from megatron.core.rerun_state_machine import RerunMode

        from nemo_rl.models.megatron.setup import _create_peft_warm_start_hook

        ckpt_cfg = SimpleNamespace(
            load="/runs/current/policy/weights",
            finetune=True,  # left over from the PEFT base-weights hook
            load_optim=True,
            load_rng=True,
        )
        # GlobalState.cfg's setter installs a signal handler based on
        # cfg.train, so the namespace needs a train section too.
        megatron_cfg = SimpleNamespace(
            checkpoint=ckpt_cfg,
            train=SimpleNamespace(exit_signal_handler=False),
        )

        from megatron.bridge.training.state import GlobalState

        state = GlobalState()
        # In production state.cfg IS megatron_cfg (setup.py assigns it), and
        # _load_checkpoint_from_path reads its config off state.cfg.
        state.cfg = megatron_cfg
        state.train_state.step = 123
        state.train_state.consumed_train_samples = 456

        class FakeRerunStateMachine:
            def __init__(self):
                self.mode = RerunMode.VALIDATE_RESULTS

            def get_mode(self):
                return self.mode

            def set_mode(self, mode):
                self.mode = mode

        rerun_state_machine = FakeRerunStateMachine()

        captured = {}

        def fake_load(**kwargs):
            # Capture the checkpoint config as seen mid-load.
            captured["load"] = ckpt_cfg.load
            captured["finetune"] = ckpt_cfg.finetune
            captured["load_optim"] = ckpt_cfg.load_optim
            captured["load_rng"] = ckpt_cfg.load_rng
            # The loader reads its config off state.cfg: assert the mutation
            # is visible there, not just on the local SimpleNamespace.
            captured["state_cfg_finetune"] = kwargs["state"].cfg.checkpoint.finetune
            captured["load_dir"] = kwargs["load_dir"]
            captured["optimizer"] = kwargs["optimizer"]
            captured["opt_param_scheduler"] = kwargs["opt_param_scheduler"]
            captured["skip_load_to_model_and_opt"] = kwargs[
                "skip_load_to_model_and_opt"
            ]
            captured["ignore_ckpt_step"] = kwargs["ignore_ckpt_step"]
            captured["checkpointing_context"] = kwargs["checkpointing_context"]
            captured["rerun_mode"] = rerun_state_machine.get_mode()
            return 0, 0

        model = [MagicMock()]
        with (
            patch(
                "nemo_rl.models.megatron.setup._load_checkpoint_from_path",
                autospec=True,
                side_effect=fake_load,
            ),
            patch(
                "nemo_rl.models.megatron.setup.update_num_microbatches"
            ) as mock_update_microbatches,
            patch(
                "nemo_rl.models.megatron.setup.get_rerun_state_machine",
                return_value=rerun_state_machine,
            ),
        ):
            hook = _create_peft_warm_start_hook(
                megatron_cfg, state, "/donor/iter_0000005"
            )
            result = hook(model)

        assert result is model
        # The load was routed through the PEFT-resume path: checkpoint.load
        # pointed at the donor with finetune=False (adapter-only, non-strict
        # load) but optimizer/RNG state disabled.
        assert captured["load_dir"] == "/donor/iter_0000005"
        assert captured["load"] == "/donor/iter_0000005"
        assert captured["finetune"] is False
        assert captured["state_cfg_finetune"] is False
        assert captured["load_optim"] is False
        assert captured["load_rng"] is False
        assert captured["optimizer"] is None
        assert captured["opt_param_scheduler"] is None
        assert captured["skip_load_to_model_and_opt"] is False
        assert captured["ignore_ckpt_step"] is True
        # An empty context isolates the donor load from the run's own
        # dataloader-state directory.
        assert captured["checkpointing_context"] == {}
        assert captured["rerun_mode"] is RerunMode.DISABLED
        # Config restored after the load.
        assert ckpt_cfg.load == "/runs/current/policy/weights"
        assert ckpt_cfg.finetune is True
        assert ckpt_cfg.load_optim is True
        assert ckpt_cfg.load_rng is True
        assert rerun_state_machine.get_mode() is RerunMode.VALIDATE_RESULTS
        # Train state reset so the run starts at step 0.
        assert state.train_state.step == 0
        assert state.train_state.consumed_train_samples == 0
        mock_update_microbatches.assert_called_once_with(
            consumed_samples=0, verbose=False
        )

    def test_warm_start_hook_restores_cfg_on_load_failure(self):
        from megatron.core.rerun_state_machine import RerunMode

        from nemo_rl.models.megatron.setup import _create_peft_warm_start_hook

        ckpt_cfg = SimpleNamespace(
            load="/runs/current/policy/weights",
            finetune=True,
            load_optim=True,
            load_rng=True,
        )
        megatron_cfg = SimpleNamespace(checkpoint=ckpt_cfg)

        from megatron.bridge.training.state import GlobalState

        state = GlobalState()
        rerun_state_machine = MagicMock()
        rerun_state_machine.get_mode.return_value = RerunMode.VALIDATE_RESULTS

        with (
            patch(
                "nemo_rl.models.megatron.setup._load_checkpoint_from_path",
                side_effect=RuntimeError("boom"),
            ),
            patch("nemo_rl.models.megatron.setup.update_num_microbatches"),
            patch(
                "nemo_rl.models.megatron.setup.get_rerun_state_machine",
                return_value=rerun_state_machine,
            ),
        ):
            hook = _create_peft_warm_start_hook(
                megatron_cfg, state, "/donor/iter_0000005"
            )
            with pytest.raises(RuntimeError, match="boom"):
                hook([MagicMock()])

        # Even on failure the run's own checkpoint config is restored.
        assert ckpt_cfg.load == "/runs/current/policy/weights"
        assert ckpt_cfg.finetune is True
        assert ckpt_cfg.load_optim is True
        assert ckpt_cfg.load_rng is True
        assert rerun_state_machine.set_mode.call_args_list == [
            call(RerunMode.DISABLED),
            call(RerunMode.VALIDATE_RESULTS),
        ]

    def test_restore_from_without_peft_enabled_raises(self):
        """restore_from with PEFT disabled must fail loudly, not silently no-op."""
        import nemo_rl.models.megatron.setup as setup_mod

        mock_state = MagicMock()
        mock_state.start_time = 0.0

        megatron_cfg = MagicMock()
        megatron_cfg.ft = None
        megatron_cfg.model.vocab_size = 32000
        megatron_cfg.model.make_vocab_size_divisible_by = 128
        megatron_cfg.model.tensor_model_parallel_size = 1

        policy_cfg = {
            "megatron_cfg": {
                "peft": {"enabled": False, "restore_from": "/donor"},
            }
        }

        with (
            patch.object(setup_mod, "GlobalState", return_value=mock_state),
            patch.object(setup_mod, "_patch_bridge_signal_handler_for_worker_threads"),
            patch.object(setup_mod, "initialize_megatron"),
            patch.object(setup_mod, "set_jit_fusion_options"),
            patch.object(setup_mod, "init_checkpointing_context"),
            patch.object(setup_mod, "build_tokenizer"),
            patch("torch.distributed.barrier"),
            patch("torch.distributed.all_reduce"),
            patch("torch.tensor") as mock_tensor,
        ):
            mock_tensor_instance = MagicMock()
            mock_tensor_instance.item.return_value = 0.0
            mock_tensor.return_value = mock_tensor_instance

            with pytest.raises(ValueError, match="peft.restore_from is set"):
                setup_mod.setup_model_and_optimizer(
                    policy_cfg=policy_cfg,
                    megatron_cfg=megatron_cfg,
                )

    def test_bridge_peft_resume_filters_adapters_and_loads_non_strict(self):
        """Exercise both Bridge behaviors required by the warm-start hook."""
        checkpointing = pytest.importorskip(
            "megatron.bridge.training.checkpointing",
            reason="requires the mcore extra (Megatron-Bridge)",
        )
        from megatron.bridge.training.config import OptimizerConfig
        from megatron.bridge.training.state import TrainState

        load_dir = "/donor/iter_0000005"
        peft = MagicMock()
        cfg = SimpleNamespace(
            peft=peft,
            checkpoint=SimpleNamespace(
                load=load_dir,
                pretrained_checkpoint="/base-model",
                finetune=False,
                load_rng=False,
                load_optim=False,
                ckpt_format="torch_dist",
                fully_parallel_save=True,
                stage_precision_aware_optimizer_state_on_cpu=False,
                load_main_params_from_ckpt=False,
            ),
            model=SimpleNamespace(
                tensor_model_parallel_size=1,
                pipeline_model_parallel_size=1,
                fp16=False,
                bf16=False,
            ),
            optimizer=OptimizerConfig(use_distributed_optimizer=False),
            rng=SimpleNamespace(data_parallel_random_init=False),
            ddp=SimpleNamespace(
                use_megatron_fsdp=False,
                fp8_param_gather=False,
                fp4_param_gather=False,
            ),
        )
        state = SimpleNamespace(
            cfg=cfg,
            train_state=TrainState(),
            wandb_logger=None,
            mlflow_logger=None,
            comet_logger=None,
        )
        model = [MagicMock()]
        pg_collection = MagicMock()
        pg_collection.tp.rank.return_value = 0
        pg_collection.tp.size.return_value = 1
        pg_collection.pp.rank.return_value = 0
        pg_collection.pp.size.return_value = 1
        pg_collection.dp_cp = MagicMock()

        full_state_dict = {
            "model": {
                "decoder.layers.0.linear.weight": torch.ones(2, 2),
                "decoder.layers.0.linear.adapter.lora_A": torch.ones(1, 2),
            },
            "checkpoint_version": 3.0,
        }
        filtered_state_dict = {
            "model": {
                "decoder.layers.0.linear.adapter.lora_A": torch.ones(1, 2),
            },
            "checkpoint_version": 3.0,
        }

        def fake_load_base(*args, rank0, **kwargs):
            loaded = (
                {"checkpoint_version": 3.0} if rank0 else kwargs["sharded_state_dict"]
            )
            return loaded, load_dir, False, None

        run_config = {
            "model": {
                "tensor_model_parallel_size": 1,
                "pipeline_model_parallel_size": 1,
            },
            "checkpoint": {
                "save_rng": False,
                "save_optim": False,
                "fully_parallel_save": True,
            },
        }

        with (
            patch.object(
                checkpointing,
                "_load_base_checkpoint",
                side_effect=fake_load_base,
            ),
            patch.object(
                checkpointing,
                "generate_state_dict",
                return_value=full_state_dict,
            ),
            patch.object(
                checkpointing,
                "apply_peft_adapter_filter_to_state_dict",
                return_value=filtered_state_dict,
            ) as mock_filter,
            patch.object(
                checkpointing.dist_checkpointing,
                "load_content_metadata",
                return_value={},
            ),
            patch.object(checkpointing, "read_run_config", return_value=run_config),
            patch.object(checkpointing, "file_exists", return_value=True),
            patch.object(checkpointing, "read_train_state", return_value=TrainState()),
            patch.object(checkpointing, "update_num_microbatches"),
            patch.object(checkpointing, "set_checkpoint_version"),
            patch.object(checkpointing, "get_checkpoint_version", return_value=3.0),
            patch.object(
                checkpointing,
                "_get_model_glu_interleave_sizes",
                return_value=(None, None),
            ),
            patch.object(checkpointing, "_load_model_state_dict") as mock_model_load,
            patch.object(checkpointing, "is_hf_checkpoint_dir", return_value=False),
            patch.object(checkpointing, "unwrap_model", return_value=model),
            patch.object(checkpointing.wandb_utils, "on_load_checkpoint_success"),
            patch.object(checkpointing.mlflow_utils, "on_load_checkpoint_success"),
            patch.object(checkpointing.comet_utils, "on_load_checkpoint_success"),
            patch("torch.distributed.is_initialized", return_value=False),
            patch("torch.cuda.empty_cache"),
        ):
            checkpointing._load_checkpoint_from_path(
                load_dir=load_dir,
                state=state,
                model=model,
                optimizer=None,
                opt_param_scheduler=None,
                strict=True,
                checkpointing_context={},
                skip_load_to_model_and_opt=False,
                ignore_ckpt_step=True,
                pg_collection=pg_collection,
            )

        mock_filter.assert_called_once_with(full_state_dict, peft)
        mock_model_load.assert_called_once_with(
            model[0], filtered_state_dict["model"], False
        )

    def _run_policy_setup(
        self, tmp_path, *, resume_exists, share_expert_adapters: bool | None = None
    ):
        """Run setup_model_and_optimizer with PEFT warm start configured.

        Returns the warm-start hook factory mock and the actual pre-wrap hooks
        passed to get_model, so callers can check presence and ordering.
        """
        import nemo_rl.models.megatron.setup as setup_mod

        peft_cfg = self._peft_cfg()
        if share_expert_adapters is not None:
            peft_cfg["share_expert_adapters"] = share_expert_adapters
        donor_iter_dir = self._make_donor_iter_dir(tmp_path, peft_cfg)

        mock_state = MagicMock()
        mock_state.start_time = 0.0

        megatron_cfg = MagicMock()
        megatron_cfg.ft = None
        megatron_cfg.model.vocab_size = 32000
        megatron_cfg.model.make_vocab_size_divisible_by = 128
        megatron_cfg.model.tensor_model_parallel_size = 1
        megatron_cfg.ddp.overlap_param_gather = False
        megatron_cfg.checkpoint.load = (
            "/runs/current/policy/weights" if resume_exists else None
        )
        megatron_cfg.checkpoint.pretrained_checkpoint = None

        policy_cfg = {
            "megatron_cfg": {
                "freeze_moe_router": False,
                "peft": {
                    **peft_cfg,
                    "restore_from": str(donor_iter_dir),
                },
            }
        }

        mock_model_chunk = MagicMock()
        mock_optimizer = MagicMock()
        mock_scheduler = MagicMock()
        mock_tensor_instance = MagicMock()
        mock_tensor_instance.item.return_value = 0.0

        with (
            patch.object(setup_mod, "GlobalState", return_value=mock_state),
            patch.object(setup_mod, "_patch_bridge_signal_handler_for_worker_threads"),
            patch.object(setup_mod, "ProcessGroupCollection"),
            patch.object(setup_mod, "initialize_megatron"),
            patch.object(setup_mod, "set_jit_fusion_options"),
            patch.object(setup_mod, "init_checkpointing_context"),
            patch.object(setup_mod, "build_tokenizer"),
            patch.object(
                setup_mod, "get_model", return_value=[mock_model_chunk]
            ) as mock_get_model,
            patch.object(
                setup_mod,
                "setup_optimizer",
                return_value=(mock_optimizer, mock_scheduler),
            ),
            patch.object(
                setup_mod,
                "_create_peft_pre_wrap_hook",
                return_value=lambda model: model,
            ),
            patch.object(setup_mod, "_create_peft_warm_start_hook") as mock_hook,
            patch.object(setup_mod, "checkpoint_exists", return_value=resume_exists),
            patch.object(setup_mod, "load_checkpoint"),
            patch.object(setup_mod, "get_attached_draft_model", return_value=None),
            patch("torch.distributed.barrier"),
            patch("torch.distributed.all_reduce"),
            patch("torch.tensor", return_value=mock_tensor_instance),
        ):
            setup_mod.setup_model_and_optimizer(
                policy_cfg=policy_cfg,
                megatron_cfg=megatron_cfg,
            )
        return (
            mock_hook,
            mock_get_model.call_args.kwargs["pre_wrap_hook"],
            megatron_cfg.peft,
        )

    def test_policy_warm_start_hook_appended_on_fresh_run(self, tmp_path):
        """No resume checkpoint -> the policy warm-start hook is composed."""
        mock_hook, hooks, _ = self._run_policy_setup(tmp_path, resume_exists=False)
        mock_hook.assert_called_once()
        peft_index = next(
            i
            for i, hook in enumerate(hooks)
            if hook is not mock_hook.return_value
            and hook.__name__ == "composed_peft_hook"
        )
        assert hooks[peft_index + 1] is mock_hook.return_value

    def test_policy_warm_start_hook_skipped_on_resume(self, tmp_path):
        """Resume checkpoint already carries this run's adapters -> no hook."""
        mock_hook, hooks, _ = self._run_policy_setup(tmp_path, resume_exists=True)
        mock_hook.assert_not_called()
        assert mock_hook.return_value not in hooks

    def test_policy_forwards_share_expert_adapters(self, tmp_path):
        _, _, peft = self._run_policy_setup(
            tmp_path,
            resume_exists=False,
            share_expert_adapters=False,
        )
        assert peft.share_expert_adapters is False

    def test_policy_preserves_bridge_default_when_option_is_omitted(self, tmp_path):
        _, _, peft = self._run_policy_setup(tmp_path, resume_exists=False)
        assert peft.share_expert_adapters is True

    def test_reference_warm_start_hook_appended_unconditionally(self, tmp_path):
        """The reference model warm-starts even when the policy resumes.

        This asymmetry is the KL-anchoring story: on a resume the policy's
        adapters come from the resume checkpoint, but the reference must stay
        anchored to the initial (donor warm-started) policy. A regression that
        drops the reference hook produces a silently wrong KL anchor rather
        than a crash.
        """
        import nemo_rl.models.megatron.setup as setup_mod

        peft_cfg = self._peft_cfg(share_expert_adapters=False)
        donor_iter_dir = self._make_donor_iter_dir(tmp_path, peft_cfg)

        megatron_cfg = MagicMock()
        megatron_cfg.dist.use_torch_fsdp2 = False

        mock_model = MagicMock()
        mock_model.state_dict.return_value = {
            "layer1.weight": torch.tensor([1.0, 2.0]),
        }

        config = {
            "megatron_cfg": {
                "freeze_moe_router": False,
                "peft": {
                    **peft_cfg,
                    "restore_from": str(donor_iter_dir),
                },
            }
        }

        with (
            patch.object(setup_mod, "ProcessGroupCollection"),
            patch.object(setup_mod, "init_checkpointing_context"),
            patch.object(setup_mod, "GlobalState", return_value=MagicMock()),
            patch.object(setup_mod, "get_model", return_value=[mock_model]),
            patch.object(setup_mod, "checkpoint_exists", return_value=False),
            patch.object(setup_mod, "clear_global_router_replay_instances"),
            patch.object(setup_mod, "load_checkpoint"),
            patch.object(
                setup_mod,
                "_create_peft_pre_wrap_hook",
                return_value=lambda model: model,
            ),
            patch.object(setup_mod, "_create_peft_warm_start_hook") as mock_hook,
            patch.object(setup_mod, "HAVE_FSDP2", False),
        ):
            setup_mod.setup_reference_model_state(
                config=config,
                megatron_cfg=megatron_cfg,
                pretrained_path="/path/to/pretrained",
            )

        mock_hook.assert_called_once()
        # The hook receives the resolved donor iteration directory.
        assert mock_hook.call_args.args[2] == str(donor_iter_dir)
        assert mock_hook.call_args.args[0].peft.share_expert_adapters is False


@pytest.mark.mcore
def test_apply_mtp_config_nonzero_layers_keeps_mtp_sources():
    from types import SimpleNamespace

    from nemo_rl.models.megatron.setup import _apply_mtp_config

    model_cfg = SimpleNamespace(
        mtp_num_layers=0,
        mtp_hybrid_override_pattern="M",
        mtp_use_repeated_layer=True,
        hybrid_override_pattern="M-M*-/M",
    )
    config = {"megatron_cfg": {"mtp_num_layers": 1}}

    _apply_mtp_config(model_cfg, config)

    assert model_cfg.mtp_num_layers == 1
    assert model_cfg.mtp_hybrid_override_pattern == "M"
    assert model_cfg.mtp_use_repeated_layer is True
    assert model_cfg.hybrid_override_pattern == "M-M*-/M"


@pytest.mark.mcore
def test_apply_mtp_config_respects_teacher_provider_allowlist():
    """MTP settings apply only when the teacher provider allowlist permits them."""
    from types import SimpleNamespace

    from nemo_rl.models.megatron.setup import _apply_mtp_config

    model_cfg = SimpleNamespace(mtp_num_layers=1, mtp_use_repeated_layer=True)
    config = {
        "megatron_cfg": {
            "mtp_num_layers": 0,
            "_provider_override_allowlist": ["tensor_model_parallel_size"],
        }
    }

    _apply_mtp_config(model_cfg, config)

    assert model_cfg.mtp_num_layers == 1
    assert model_cfg.mtp_use_repeated_layer is True
