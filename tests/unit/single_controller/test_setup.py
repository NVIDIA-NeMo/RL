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

"""Unit tests for setup_single_controller (factories monkey-patched)."""

from __future__ import annotations

import asyncio
import contextlib
import copy
import dataclasses
import json
import math
import os
import threading
import warnings
from concurrent.futures import Future
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Optional, cast
from unittest.mock import ANY, MagicMock, patch

import pytest
import torch
from omegaconf import OmegaConf
from pydantic import ValidationError

import nemo_rl.algorithms.single_controller_utils.setup as sc_setup_mod
import nemo_rl.algorithms.single_controller_utils.simulator as sc_simulator_mod
from nemo_rl.algorithms.advantage_estimator import (
    AdvEstimatorConfig,
    GAEConfig,
    OPDAdvantageEstimator,
)
from nemo_rl.algorithms.async_utils.replay_buffer import (
    DATA_PLANE_CHECKPOINT_DIR,
    LEGACY_REPLAY_BUFFER_FILENAME,
    REPLAY_BUFFER_METADATA_FILENAME,
    REPLAY_BUFFER_METADATA_SCHEMA_VERSION,
    DataPlaneCheckpointMetadata,
)
from nemo_rl.algorithms.async_utils.staleness_sampler import (
    CustomSamplerConfig,
    InOrderSampler,
    InOrderSamplerConfig,
    ReadyFirstSamplerConfig,
    SamplerConfig,
    WindowedSampler,
    WindowedSamplerConfig,
)
from nemo_rl.algorithms.grpo import (
    AgentOverrideConfig,
    GRPOConfig,
    GRPOSaveState,
    RewardPenaltyConfig,
    _initial_grpo_save_state,
)
from nemo_rl.algorithms.loss import ClippedPGLossConfig, ClippedPGLossFn
from nemo_rl.algorithms.loss.loss_functions import MseValueLossConfig
from nemo_rl.algorithms.opd import (
    OnPolicyDistillationConfig,
    get_opd_full_config,
    opd_full_teacher_index_field,
)
from nemo_rl.algorithms.ppo import PPOConfig
from nemo_rl.algorithms.reward_functions import RewardShapingConfig
from nemo_rl.algorithms.rollout_checkpointing.manifest import (
    bootstrap_compatibility_identity,
    ensure_bootstrap_anchor,
)
from nemo_rl.algorithms.single_controller_utils import (
    AsyncRLConfig,
    MasterConfig,
    NoOpTrainer,
    NoOpWeightSynchronizer,
    SimulatorConfig,
    SingleControllerActorArgs,
    setup_single_controller,
)
from nemo_rl.algorithms.single_controller_utils.advantage_stage import (
    AdvantageStageConfig,
)
from nemo_rl.algorithms.single_controller_utils.config import (
    ForestConfig,
    ForestConfigDisabled,
    RolloutCheckpointConfig,
    RolloutRecoveryConfig,
    TokenCaptureConfig,
    TrainerWarmupConfig,
    _forest_consumer_row_multiple,
    _warn_opd_full_config,
    forest_execution_row_multiple,
    validate_single_controller_config,
)
from nemo_rl.config import EntryPoint
from nemo_rl.config.utils import skip_policy_logprob, skip_reference_logprob
from nemo_rl.config.validation import validate_config
from nemo_rl.config.validation.incompatible_checks import check_incompatible_config
from nemo_rl.config.validation.incompatible_checks.algo import check_common
from nemo_rl.config.validation.incompatible_checks.algo import (
    check_single_controller as check_single_controller_compatibility,
)
from nemo_rl.config.validation.incompatible_checks.cross_section import (
    check_cross_section,
)
from nemo_rl.config.validation.incompatible_checks.generation import (
    check_generation as check_generation_compatibility,
)
from nemo_rl.config.validation.incompatible_checks.other import (
    check_other as check_other_compatibility,
)
from nemo_rl.config.validation.incompatible_checks.policy import (
    check_policy as check_policy_compatibility,
)
from nemo_rl.config.validation.unsupported_checks.algo import (
    check_common as check_common_support,
)
from nemo_rl.config.validation.unsupported_checks.algo import check_single_controller
from nemo_rl.config.validation.unsupported_checks.cross_section import (
    check_cross_section as check_cross_section_support,
)
from nemo_rl.config.validation.unsupported_checks.generation import check_generation
from nemo_rl.config.validation.unsupported_checks.other import check_other
from nemo_rl.config.validation.unsupported_checks.policy import check_policy
from nemo_rl.data import DataConfig, ResponseDatasetConfig
from nemo_rl.data import utils as data_utils
from nemo_rl.data.multimodal_utils import WIRE_MULTIMODAL_FIELDS
from nemo_rl.data_plane import DATA_PLANE_CHECKPOINT_SCHEMA_VERSION
from nemo_rl.data_plane.schema import (
    GROUP_TOKEN_MEAN_WEIGHT,
    OPD_FULL_TEACHER_INDEX_FIELD,
    SC_ROLLOUT_SCHEMA_FIELDS,
)
from nemo_rl.data_plane.tq_token_sink import MEDIA_STAGING_FIELDS
from nemo_rl.distributed.batched_data_dict import BatchedDataDict
from nemo_rl.distributed.virtual_cluster import ClusterConfig
from nemo_rl.environments.nemo_gym import validate_dataset_agent_coverage
from nemo_rl.experience.interfaces import DEFAULT_POLICY_FAILURE_KINDS
from nemo_rl.experience.mask_sample_rules import MaskSampleRule
from nemo_rl.experience.rollout_recovery import RecoveryTargetLevel
from nemo_rl.experience.rollouts import EffortLevelsConfig
from nemo_rl.models.generation.interfaces import SamplerReplayConfig
from nemo_rl.models.generation.megatron.megatron_generation import MegatronGeneration
from nemo_rl.models.generation.vllm.config import VllmConfig
from nemo_rl.models.policy import MegatronConfig
from nemo_rl.utils.checkpoint import CheckpointingConfig
from nemo_rl.utils.config import (
    load_config,
    register_omegaconf_resolvers,
)
from nemo_rl.utils.length_penalty import LengthPenaltyConfig
from nemo_rl.utils.logger import LoggerConfig, WandbConfig
from tests.unit.single_controller._dp_fakes import _ReadyGroupBuffer
from tests.unit.single_controller.test_ppo_setup import _ppo_master_config

# Captured at import, before the patched_factories fixture swaps it for a mock.
_REAL_BUILD_GENERATION = sc_setup_mod._build_generation


class _CheckpointingCustomSampler(WindowedSampler):
    """Custom sampler whose static capability must be validated during setup."""

    supports_buffer_checkpoint = True
    supports_training_claims = True

    def __init__(self, buffer: Any) -> None:
        super().__init__(buffer, max_staleness_versions=1)


class _NonCheckpointingCustomSampler(WindowedSampler):
    """Custom sampler that explicitly opts out of replay recovery."""

    supports_buffer_checkpoint = False

    def __init__(self, buffer: Any) -> None:
        super().__init__(buffer, max_staleness_versions=1)


class _CheckpointingNonClaimingCustomSampler(WindowedSampler):
    """Replay-capable custom sampler that retains legacy local selection."""

    supports_buffer_checkpoint = True

    def __init__(self, buffer: Any) -> None:
        super().__init__(buffer, max_staleness_versions=1)


def _make_master_config(
    *,
    dp_enabled: bool = True,
    use_multiple_dataloader: bool = False,
    colocated: bool = False,
    backend: str = "vllm",
    megatron_enabled: bool = False,
    env: dict | None = None,
    max_num_steps: int = 100,
    max_num_epochs: int | None = 1,
    num_prompts_per_step: int = 4,
    sampler_cfg: SamplerConfig | None = None,
    loss_cfg: ClippedPGLossConfig | None = None,
) -> MasterConfig:
    """Build a partially-populated MasterConfig for unit tests.

    Cross-cutting components (cluster/checkpointing/...) are required by pydantic for
    normal load but unused here — model_construct skips validation, and we hand-fill
    only the dict-shaped fields setup reads.
    """
    generation_config: dict = {
        "backend": backend,
        "vllm_cfg": {"http_api_server_count": 1},
        "top_logprobs": 0,
        "colocated": {
            "enabled": colocated,
            "resources": {"gpus_per_node": 8, "num_nodes": 1},
        },
    }
    policy_config: dict = {
        "train_global_batch_size": num_prompts_per_step * 2,
        "max_total_sequence_length": 32,
        "dynamic_batching": {"enabled": True},
        "tokenizer": {"use_fastokens": False},
        "megatron_cfg": {"enabled": megatron_enabled},
        "generation": generation_config,
    }
    if backend == "megatron":
        # The megatron build path reads these before any generation factory runs.
        generation_config["mcore_generation_config"] = {
            "expose_http_server": False,
            "kv_cache_management_mode": "recompute",
        }
        policy_config["model_name"] = "test-model"
    if backend == "sglang":
        generation_config["sglang_cfg"] = {
            "sglang_fault_tolerance_config": {"use_fault_tolerance": False}
        }
    master_config = MasterConfig.model_construct(
        data_plane={
            "enabled": dp_enabled,
            "impl": "transfer_queue",
            "backend": "simple",
            # Required: start_token_capture validates the config it is sent.
            "claim_meta_poll_interval_s": 0.01,
        },
        data={
            "use_multiple_dataloader": use_multiple_dataloader,
            "shuffle": False,
            "num_workers": 0,
            "train": [{"env_name": "math"}],
        },
        grpo=GRPOConfig.model_construct(
            async_grpo=None,
            seed=42,
            max_num_steps=max_num_steps,
            max_num_epochs=max_num_epochs,
            num_prompts_per_step=num_prompts_per_step,
            num_generations_per_prompt=2,
            max_rollout_turns=1,
            val_period=0,
            val_at_start=False,
            val_at_end=False,
        ),
        policy=policy_config,
        # Setup needs checkpoint settings for resume lookup even when saving is
        # disabled. Nothing is written while enabled=False and the dir doesn't exist.
        checkpointing=CheckpointingConfig(
            enabled=False,
            checkpoint_dir="results/_sc_setup_test_ckpt",
            metric_name=None,
            higher_is_better=False,
            keep_top_k=None,
            save_period=10,
            save_optimizer=False,
        ),
        logger=LoggerConfig(log_dir="/tmp/test-logs"),
        cluster=ClusterConfig(num_nodes=2, gpus_per_node=8),
        loss_fn=loss_cfg if loss_cfg is not None else ClippedPGLossConfig(),
        env=env if env is not None else {},
        async_rl=AsyncRLConfig(
            min_groups_for_streaming_train=num_prompts_per_step,
            max_buffered_rollouts=num_prompts_per_step * 2,
            **({} if sampler_cfg is None else {"sampler": sampler_cfg}),
        ),
    )
    if backend == "sglang":
        # SGLang cannot enforce a refit deadline, so setup requires null.
        master_config.async_rl.generation_fleet_health.refit_timeout_s = None
    return master_config


def _native_tq_metadata(
    *, step: int = 3, trainer_version: Optional[int] = None, epoch: int = 1
) -> DataPlaneCheckpointMetadata:
    return {
        "data_plane_checkpoint_schema_version": (DATA_PLANE_CHECKPOINT_SCHEMA_VERSION),
        "single_controller_train_steps": step,
        "single_controller_trainer_version": (
            step if trainer_version is None else trainer_version
        ),
        "single_controller_epoch": epoch,
        "partition_id": "rollout_data",
        "sampler_name": "in_order",
        "mode": "authoritative",
        "replay_metadata_schema_version": REPLAY_BUFFER_METADATA_SCHEMA_VERSION,
        "replay_manifest_digest": "digest-1",
        "replay_group_count": 2,
    }


def _save_state(
    *, step: int = 3, trainer_version: Optional[int] = None, epoch: int = 1
) -> GRPOSaveState:
    state = _initial_grpo_save_state()
    state.current_step = step
    state.current_epoch = epoch
    state.trainer_version = trainer_version
    return state


@pytest.fixture
def patched_factories():
    """Patch every external factory setup calls.

    Returns a dict of mocks keyed by name so individual tests can assert on call args
    without re-importing the patch handles.
    """
    fake_dataset = list(range(8))
    fake_dataloader = MagicMock(name="dataloader")
    # len(dataloader) used by the Megatron train_iters injection.
    fake_dataloader.__len__ = MagicMock(return_value=4)
    fake_env_handles = {"math": MagicMock(name="math_env")}
    # Real return objects; _build_generation and _build_trainer return (obj, elapsed_s) tuples.
    fake_gen = MagicMock(name="gen")
    fake_policy = MagicMock(name="policy")
    fake_policy.sharding_annotations.get_axis_size.return_value = 1

    with (
        patch.object(
            sc_setup_mod,
            "setup_response_data",
            return_value=(fake_dataset, None, fake_env_handles, {}),
        ) as mock_setup_response,
        patch.object(
            sc_setup_mod,
            "StatefulDataLoader",
            return_value=fake_dataloader,
        ) as mock_dataloader,
        patch.object(
            sc_setup_mod,
            "_build_clusters",
            return_value=(
                MagicMock(name="train_cluster"),
                MagicMock(name="inference_cluster"),
                None,
                None,
            ),
        ) as mock_clusters,
        patch.object(
            sc_setup_mod, "_build_generation", return_value=(fake_gen, 0.0)
        ) as mock_gen,
        patch.object(
            sc_setup_mod, "_build_trainer", return_value=(fake_policy, 0.0)
        ) as mock_trainer,
        patch.object(
            sc_setup_mod,
            "build_data_plane_client",
            return_value=MagicMock(name="dp_client"),
        ) as mock_dp_client,
        patch.object(
            sc_setup_mod,
            "create_weight_synchronizer",
            return_value=MagicMock(name="weight_sync"),
        ) as mock_weight_sync,
        patch(
            "nemo_rl.algorithms.grpo._create_advantage_estimator",
            return_value=MagicMock(name="adv"),
        ) as mock_adv,
        patch.object(
            sc_setup_mod, "ClippedPGLossFn", return_value=MagicMock(name="loss_fn")
        ) as mock_loss,
        patch.object(
            sc_setup_mod,
            "_generation_max_seq_len",
            return_value=32,
        ),
        patch.object(sc_setup_mod, "validate_dataset_agent_coverage"),
        patch.object(
            sc_setup_mod, "validate_policy_failure_kinds"
        ) as mock_validate_kinds,
    ):
        yield {
            "setup_response_data": mock_setup_response,
            "validate_policy_failure_kinds": mock_validate_kinds,
            "StatefulDataLoader": mock_dataloader,
            "_build_clusters": mock_clusters,
            "_build_generation": mock_gen,
            "_build_trainer": mock_trainer,
            "build_data_plane_client": mock_dp_client,
            "create_weight_synchronizer": mock_weight_sync,
            "_create_advantage_estimator": mock_adv,
            "ClippedPGLossFn": mock_loss,
            "dataloader": fake_dataloader,
            "env_handles": fake_env_handles,
            "fake_gen": fake_gen,
            "fake_policy": fake_policy,
        }


def test_nccl_reshard_requires_non_colocated_generation() -> None:
    config = _make_master_config(megatron_enabled=True, colocated=True)
    generation = config.policy["generation"]
    generation["refit_transport"] = "nccl_reshard"

    with pytest.raises(ValueError, match=r"nccl_reshard refit.*colocated generation"):
        check_cross_section_support(config, entrypoint=EntryPoint.SINGLE_CONTROLLER)

    generation["colocated"]["enabled"] = False
    check_cross_section_support(config, entrypoint=EntryPoint.SINGLE_CONTROLLER)


def test_build_generation_passes_sglang_config():
    """SGLangGeneration receives the complete generation config by keyword."""
    master_config = _make_master_config(backend="sglang")
    master_config.policy["model_name"] = "Qwen/Qwen3-0.6B"
    inference_cluster = MagicMock(name="inference_cluster")

    with patch(
        "nemo_rl.models.generation.sglang.sglang_generation.SGLangGeneration"
    ) as mock_sglang:
        generation, _ = sc_setup_mod._build_generation(
            inference_cluster,
            master_config,
        )

    mock_sglang.assert_called_once_with(
        cluster=inference_cluster,
        sglang_cfg=master_config.policy["generation"],
    )
    assert master_config.policy["generation"]["sglang_cfg"]["model_path"] == (
        "Qwen/Qwen3-0.6B"
    )
    generation.finish_generation.assert_called_once_with()


def test_build_generation_merges_vllm_hf_overrides():
    """Generation-only vLLM HF overrides survive next to the policy's."""
    master_config = _make_master_config()
    master_config.policy["model_name"] = "Qwen/Qwen3-0.6B"
    master_config.policy["hf_config_overrides"] = {"rope_theta": 10000}
    master_config.policy["generation"]["vllm_kwargs"] = {
        "hf_overrides": {"generation_only": 1}
    }

    with patch("nemo_rl.models.generation.vllm.VllmGeneration") as mock_vllm:
        sc_setup_mod._build_generation(MagicMock(name="cluster"), master_config)

    vllm_kwargs = mock_vllm.call_args.kwargs["config"]["vllm_kwargs"]
    assert vllm_kwargs["hf_overrides"] == {"generation_only": 1, "rope_theta": 10000}


def test_single_controller_rejects_sglang_fault_tolerance():
    """The health monitor cannot follow the handle into the SC actor."""
    master_config = _make_master_config(backend="sglang")
    master_config.policy["generation"]["sglang_cfg"][
        "sglang_fault_tolerance_config"
    ] = {"use_fault_tolerance": True}

    with pytest.raises(ValueError, match="fault tolerance"):
        check_generation(master_config, entrypoint=EntryPoint.SINGLE_CONTROLLER)


def test_single_controller_rejects_sglang_fleet_health():
    """SGLang has no worker-group shards for fleet health to track."""
    master_config = _make_master_config(backend="sglang")
    master_config.async_rl.generation_fleet_health.enabled = True

    with pytest.raises(ValueError, match="fleet_health.*backend='sglang'"):
        check_generation(master_config, entrypoint=EntryPoint.SINGLE_CONTROLLER)


def test_single_controller_rejects_sglang_refit_deadline():
    """SGLang workers cannot abort a refit, so a deadline would be silently ignored."""
    master_config = _make_master_config(backend="sglang")
    master_config.async_rl.generation_fleet_health.refit_timeout_s = 300.0

    with pytest.raises(ValueError, match="refit deadline.*SGLang"):
        check_generation(master_config, entrypoint=EntryPoint.SINGLE_CONTROLLER)


def _make_forest_master_config() -> MasterConfig:
    mc = _make_master_config(
        megatron_enabled=True,
        env={"should_use_nemo_gym": True},
        sampler_cfg=InOrderSamplerConfig(max_lookahead_versions=0),
    )
    mc.token_capture.enabled = True
    mc.token_capture.forest = ForestConfig(enabled=True)
    mc.async_rl.rollout_failure.min_step_batch_fraction = 1
    mc.policy.update(
        sequence_packing={"enabled": False},
        dynamic_batching={"enabled": False},
        train_micro_batch_size=1,
        logprob_batch_size=1,
    )
    mc.policy["generation"].update(
        model_name="test-model",
        stop_strings=None,
        stop_token_ids=None,
        top_k=None,
        vllm_cfg={"async_engine": True, "expose_http_server": True},
    )
    return mc


@pytest.mark.parametrize(
    "saving,interval,restore_mode",
    [
        (False, None, "latest"),
        (True, None, "latest"),
        (True, 60, "latest"),
        (True, 60, "trainer_checkpoint"),
    ],
)
@pytest.mark.parametrize("packing", [False, True])
def test_forest_restores_discovered_checkpoint(
    tmp_path: Path,
    patched_factories: dict[str, Any],
    saving: bool,
    packing: bool,
    interval: int | None,
    restore_mode: str,
) -> None:
    mc = _make_forest_master_config()
    mc.policy["sequence_packing"]["enabled"] = packing
    mc.checkpointing.checkpoint_dir = str(tmp_path)
    mc.checkpointing.enabled = saving
    mc.checkpointing.save_data_plane = True
    mc.checkpointing.save_period = 1
    mc.rollout_checkpointing = RolloutCheckpointConfig(
        snapshot_attempt_interval_s=interval, restore_mode=restore_mode
    )
    checkpoint = tmp_path / "step_3"
    (checkpoint / "policy" / "weights").mkdir(parents=True)
    (checkpoint / "policy" / "optimizer").mkdir()
    (checkpoint / DATA_PLANE_CHECKPOINT_DIR).mkdir()
    (checkpoint / REPLAY_BUFFER_METADATA_FILENAME).touch()
    (checkpoint / "training_info.json").write_text(json.dumps(vars(_save_state())))
    torch.save({"cursor": 3}, checkpoint / "train_dataloader.pt")
    policy = patched_factories["fake_policy"]
    policy.cfg = mc.policy
    policy.sharding_annotations.get_axis_size.return_value = 1
    policy.load_data_plane_checkpoint.return_value = _native_tq_metadata()
    patched_factories["setup_response_data"].return_value = (list(range(8)), None)
    gym = MagicMock()
    with (
        patch.object(sc_setup_mod, "build_nemo_gym_actors", return_value=gym),
        patch.object(sc_setup_mod.ray, "get", return_value=None),
        patch.object(sc_setup_mod, "router_replay_enabled", return_value=False),
        patch(
            "nemo_rl.experience.rollout_reassembler_actor.create_rollout_reassembler_actors",
            return_value=[MagicMock()],
        ),
        patch.object(
            sc_setup_mod,
            "resolve_latest_snapshot",
            wraps=sc_setup_mod.resolve_latest_snapshot,
        ) as resolve,
    ):
        actor_args, _ = setup_single_controller(mc, MagicMock(pad_token_id=0))
    assert actor_args.last_checkpoint_path == str(checkpoint)
    assert actor_args.save_state.current_step == 3
    assert actor_args.data_plane_checkpoint_metadata == _native_tq_metadata()
    policy.load_data_plane_checkpoint.assert_called_once_with(
        checkpoint / DATA_PLANE_CHECKPOINT_DIR
    )
    patched_factories["dataloader"].load_state_dict.assert_called_once_with(
        {"cursor": 3}
    )
    trainer_kwargs = patched_factories["_build_trainer"].call_args.kwargs
    assert trainer_kwargs["weights_path"] == checkpoint / "policy" / "weights"
    assert trainer_kwargs["optimizer_path"] == checkpoint / "policy" / "optimizer"
    if interval is not None and restore_mode == "latest":
        resolve.assert_called_once_with(
            checkpoint,
            expected_train_step=3,
            expected_trainer_version=3,
            expected_bootstrap_fingerprint=None,
        )
    else:
        resolve.assert_not_called()


@pytest.mark.parametrize(
    "invalid,reason",
    [
        ("no_data", "requires checkpointing.save_data_plane=true"),
        ("no_trainer", "requires checkpointing.enabled=true"),
    ],
)
def test_forest_retains_shared_checkpoint_requirements(
    invalid: str,
    reason: str,
) -> None:
    mc = _make_forest_master_config()
    mc.checkpointing.enabled = invalid != "no_trainer"
    mc.checkpointing.save_data_plane = invalid != "no_data"
    mc.rollout_checkpointing.snapshot_attempt_interval_s = 60
    with pytest.raises(ValueError, match=reason):
        check_other_compatibility(mc, entrypoint=EntryPoint.SINGLE_CONTROLLER)


def test_single_controller_rejects_pipeline_parallel_fp8_kv_calibration() -> None:
    mc = _make_master_config(megatron_enabled=True)
    cast(MegatronConfig, mc.policy["megatron_cfg"])["pipeline_model_parallel_size"] = 2
    vllm = cast(VllmConfig, mc.policy["generation"])["vllm_cfg"]
    vllm.update(precision="fp8", kv_cache_dtype="fp8_e4m3")
    with pytest.raises(
        ValueError, match="policy.megatron_cfg.pipeline_model_parallel_size=1"
    ):
        check_generation(mc, entrypoint=EntryPoint.SINGLE_CONTROLLER)

    vllm["kv_cache_dtype"] = "fp8_per_token_head"
    check_generation(mc, entrypoint=EntryPoint.SINGLE_CONTROLLER)


def test_single_controller_requires_kv_recompute_for_fp8_kv_calibration() -> None:
    mc = _make_master_config(megatron_enabled=True)
    cast(MegatronConfig, mc.policy["megatron_cfg"])["pipeline_model_parallel_size"] = 1
    vllm = cast(VllmConfig, mc.policy["generation"])["vllm_cfg"]
    vllm.update(precision="fp8", kv_cache_dtype="fp8")
    mc.async_rl.recompute_kv_cache_after_weight_updates = False
    with pytest.raises(
        ValueError, match="recompute_kv_cache_after_weight_updates=true"
    ):
        check_generation(mc, entrypoint=EntryPoint.SINGLE_CONTROLLER)

    vllm["kv_cache_dtype"] = "fp8_per_token_head"
    check_generation(mc, entrypoint=EntryPoint.SINGLE_CONTROLLER)


def test_single_controller_rejects_discard_weights_on_sleep() -> None:
    master_config = _make_master_config(colocated=True, backend="vllm")
    master_config.policy["generation"]["vllm_cfg"]["discard_weights_on_sleep"] = True

    with pytest.raises(ValueError, match="discard_weights_on_sleep.*4659"):
        check_generation(master_config, entrypoint=EntryPoint.SINGLE_CONTROLLER)


@pytest.mark.parametrize("packing", [False, True])
def test_forest_ppo_restores_discovered_checkpoint(
    tmp_path: Path, patched_factories: dict[str, Any], packing: bool
) -> None:
    mc = _forest_ppo_config(_make_forest_master_config())
    mc.policy["sequence_packing"]["enabled"] = packing
    mc.value["sequence_packing"]["enabled"] = packing
    mc.checkpointing.checkpoint_dir = str(tmp_path)
    mc.checkpointing.enabled = True
    mc.checkpointing.save_data_plane = True
    mc.checkpointing.save_period = 1
    checkpoint = tmp_path / "step_3"
    for component in ("policy", "value"):
        (checkpoint / component / "weights").mkdir(parents=True)
        (checkpoint / component / "optimizer").mkdir()
    (checkpoint / DATA_PLANE_CHECKPOINT_DIR).mkdir()
    (checkpoint / REPLAY_BUFFER_METADATA_FILENAME).touch()
    (checkpoint / "training_info.json").write_text(json.dumps(vars(_save_state())))
    torch.save({"cursor": 3}, checkpoint / "train_dataloader.pt")
    policy = patched_factories["fake_policy"]
    policy.cfg = mc.policy
    policy.sharding_annotations.get_axis_size.return_value = 1
    policy.load_data_plane_checkpoint.return_value = _native_tq_metadata()
    value = MagicMock(name="value")
    value.cfg = mc.value
    value.sharding_annotations.get_axis_size.return_value = 1
    patched_factories["setup_response_data"].return_value = (list(range(8)), None)
    with (
        patch.object(
            sc_setup_mod, "_build_value", return_value=(value, 0.0)
        ) as build_value,
        patch.object(sc_setup_mod, "build_nemo_gym_actors", return_value=MagicMock()),
        patch.object(sc_setup_mod.ray, "get", return_value=None),
        patch.object(sc_setup_mod, "router_replay_enabled", return_value=False),
        patch(
            "nemo_rl.experience.rollout_reassembler_actor.create_rollout_reassembler_actors",
            return_value=[MagicMock()],
        ),
    ):
        actor_args, _ = setup_single_controller(mc, MagicMock(pad_token_id=0))
    assert actor_args.last_checkpoint_path == str(checkpoint)
    assert actor_args.save_state.current_step == 3
    assert actor_args.data_plane_checkpoint_metadata == _native_tq_metadata()
    assert actor_args.value_handle is value
    policy.load_data_plane_checkpoint.assert_called_once_with(
        checkpoint / DATA_PLANE_CHECKPOINT_DIR
    )
    trainer_kwargs = patched_factories["_build_trainer"].call_args.kwargs
    assert trainer_kwargs["weights_path"] == checkpoint / "policy" / "weights"
    assert trainer_kwargs["optimizer_path"] == checkpoint / "policy" / "optimizer"
    value_kwargs = build_value.call_args.kwargs
    assert value_kwargs["weights_path"] == checkpoint / "value" / "weights"
    assert value_kwargs["optimizer_path"] == checkpoint / "value" / "optimizer"


def test_build_clusters_rejects_unsupported_topology_backend(monkeypatch):
    """Topology planning reports the supported SC backends instead of KeyError."""
    master_config = _make_master_config(colocated=False, backend="unknown_backend")
    master_config.cluster = ClusterConfig(num_nodes=2, gpus_per_node=8, segment_size=1)
    master_config.policy["generation"]["colocated"]["resources"] = {
        "gpus_per_node": 8,
        "num_nodes": 1,
    }
    monkeypatch.setattr(
        sc_setup_mod,
        "prepare_segment_topology",
        lambda *args, **kwargs: (
            [{"nvlink_domain": 0.001}],
            ["inference"],
            {
                "training": ("nvlink_domain", 0),
                "inference": ("nvlink_domain", 1),
            },
        ),
    )

    with pytest.raises(
        ValueError,
        match="only supports vllm, sglang, trtllm, or megatron generation; got 'unknown_backend'",
    ):
        sc_setup_mod._build_clusters(master_config)


def test_build_clusters_leaves_dedicated_teacher_nodes(monkeypatch):
    """Teacher nodes are removed before the student train/inference split."""
    master_config = _make_master_config(colocated=False)
    master_config.cluster = ClusterConfig(num_nodes=3, gpus_per_node=8)
    master_config.policy["generation"]["colocated"]["resources"] = {
        "gpus_per_node": 8,
        "num_nodes": 1,
    }
    master_config.on_policy_distillation = OnPolicyDistillationConfig(
        enabled=True,
        teacher_model_by_agent_name={"default_teacher": "Qwen/Qwen3-1.7B"},
        default_teacher_alias="default_teacher",
        non_colocated_teachers={"enabled": True},
    )
    constructed = []

    class FakeCluster:
        def __init__(self, **kwargs):
            self.kwargs = kwargs
            constructed.append(kwargs)

    monkeypatch.setattr(sc_setup_mod, "RayVirtualCluster", FakeCluster)

    _, _, value_cluster, teacher_topology = sc_setup_mod._build_clusters(master_config)

    assert constructed[0]["bundle_ct_per_node_list"] == [8]
    assert constructed[1]["bundle_ct_per_node_list"] == [8]
    assert teacher_topology is None
    assert value_cluster is None


def test_teacher_must_fit_on_one_cluster_node():
    mc = _make_master_config()
    mc.cluster = ClusterConfig(num_nodes=3, gpus_per_node=4)
    mc.on_policy_distillation = OnPolicyDistillationConfig(
        enabled=True,
        teacher_model_by_agent_name={"teacher": "/ckpt/teacher"},
        non_colocated_teachers={
            "enabled": True,
            "default_teacher_cfg": {"num_nodes": 1, "gpus_per_node": 8},
        },
    )
    with pytest.raises(ValueError, match="OPD teacher.*gpus_per_node=8"):
        check_cross_section(mc, entrypoint=EntryPoint.SINGLE_CONTROLLER)


def test_build_clusters_supports_two_node_shared_student_layout(monkeypatch):
    """One student node can split train/inference while node two hosts teacher."""
    master_config = _make_master_config(colocated=False)
    master_config.cluster = ClusterConfig(num_nodes=2, gpus_per_node=8)
    master_config.policy["generation"]["colocated"]["resources"] = {
        "gpus_per_node": 4,
        "num_nodes": 1,
    }
    master_config.on_policy_distillation = OnPolicyDistillationConfig(
        enabled=True,
        teacher_model_by_agent_name={"default": "/ckpt/teacher"},
        default_teacher_alias="default",
        non_colocated_teachers={
            "enabled": True,
            "default_teacher_cfg": {"num_nodes": 1, "gpus_per_node": 8},
        },
    )
    constructed = []

    class FakeCluster:
        def __init__(self, **kwargs):
            self.kwargs = kwargs
            constructed.append(self)

    monkeypatch.setattr(sc_setup_mod, "RayVirtualCluster", FakeCluster)

    train_cluster, inference_cluster, value_cluster, teacher_topology = (
        sc_setup_mod._build_clusters(master_config)
    )

    assert train_cluster.kwargs["bundle_ct_per_node_list"] == [4]
    assert inference_cluster.kwargs["bundle_ct_per_node_list"] == [4]
    assert teacher_topology is None
    assert value_cluster is None


def _reward_model_master_config(
    *,
    num_nodes: int,
    gpus_per_node: int,
    rm_resources: dict[str, int],
    colocated: bool = False,
    rm_parallel: dict[str, int] | None = None,
) -> MasterConfig:
    """Reward-model config; by default one model copy (TP over a node, PP over nodes)."""
    automodel_cfg = (
        rm_parallel
        if rm_parallel is not None
        else {
            "tensor_parallel_size": rm_resources["gpus_per_node"],
            "context_parallel_size": 1,
            "pipeline_parallel_size": rm_resources["num_nodes"],
        }
    )
    master_config = _make_master_config(
        colocated=colocated,
        backend="megatron" if colocated else "vllm",
        env={
            "reward_model": {
                "resources": rm_resources,
                "automodel_cfg": automodel_cfg,
            }
        },
    )
    master_config.data["train"] = [{"env_name": "reward_model"}]
    master_config.cluster = ClusterConfig(
        num_nodes=num_nodes, gpus_per_node=gpus_per_node
    )
    return master_config


class _RecordingCluster:
    def __init__(self, **kwargs):
        self.kwargs = kwargs


@pytest.mark.parametrize(
    ("num_nodes", "gpus_per_node", "rm_resources", "inference", "train_bundles"),
    [
        # One node: the reward model takes its GPUs out of the node the student uses.
        (1, 3, {"num_nodes": 1, "gpus_per_node": 1}, (1, 1), [1]),
        (1, 8, {"num_nodes": 1, "gpus_per_node": 2}, (4, 1), [2]),
        # Several nodes: the reward model takes whole nodes instead.
        (3, 8, {"num_nodes": 1, "gpus_per_node": 8}, (8, 1), [8]),
        # Two nodes: the reward model takes one; the student splits the other.
        (2, 8, {"num_nodes": 1, "gpus_per_node": 8}, (4, 1), [4]),
    ],
    ids=[
        "one_node_3gpu",
        "one_node_8gpu",
        "dedicated_rm_node",
        "two_node_shared_student_dedicated_rm",
    ],
)
def test_build_clusters_leaves_reward_model_gpus(
    monkeypatch, num_nodes, gpus_per_node, rm_resources, inference, train_bundles
):
    """The student clusters leave free the GPUs the reward-model env claims for itself."""
    master_config = _reward_model_master_config(
        num_nodes=num_nodes, gpus_per_node=gpus_per_node, rm_resources=rm_resources
    )
    inference_gpus_per_node, inference_nodes = inference
    master_config.policy["generation"]["colocated"]["resources"] = {
        "gpus_per_node": inference_gpus_per_node,
        "num_nodes": inference_nodes,
    }
    check_cross_section(master_config, entrypoint=EntryPoint.SINGLE_CONTROLLER)
    monkeypatch.setattr(sc_setup_mod, "RayVirtualCluster", _RecordingCluster)

    train_cluster, inference_cluster, _, _ = sc_setup_mod._build_clusters(master_config)

    assert train_cluster.kwargs["bundle_ct_per_node_list"] == train_bundles
    assert train_cluster.kwargs["num_gpus_per_node"] == train_bundles[0]
    assert (
        inference_cluster.kwargs["bundle_ct_per_node_list"]
        == [inference_gpus_per_node] * inference_nodes
    )


def test_build_clusters_rejects_rm_plus_inference_leaving_no_train_gpus(monkeypatch):
    """GPUs left after the reward model, but none left after generation, still fail."""
    master_config = _reward_model_master_config(
        num_nodes=1, gpus_per_node=2, rm_resources={"num_nodes": 1, "gpus_per_node": 1}
    )
    master_config.policy["generation"]["colocated"]["resources"] = {
        "gpus_per_node": 1,
        "num_nodes": 1,
    }
    monkeypatch.setattr(sc_setup_mod, "RayVirtualCluster", _RecordingCluster)

    with pytest.raises(
        AssertionError, match=r"Not enough GPUs for training: 1 - 1 = 0"
    ):
        sc_setup_mod._build_clusters(master_config)


def test_build_clusters_reserves_reward_model_from_data_default(monkeypatch):
    """The example config routes to the reward model via data.default.env_name."""
    master_config = _reward_model_master_config(
        num_nodes=1, gpus_per_node=3, rm_resources={"num_nodes": 1, "gpus_per_node": 1}
    )
    master_config.data["train"] = {"dataset_name": "OpenMathInstruct-2"}
    master_config.data["default"] = {"env_name": "reward_model"}
    master_config.policy["generation"]["colocated"]["resources"] = {
        "gpus_per_node": 1,
        "num_nodes": 1,
    }
    monkeypatch.setattr(sc_setup_mod, "RayVirtualCluster", _RecordingCluster)

    train_cluster, inference_cluster, _, _ = sc_setup_mod._build_clusters(master_config)

    assert train_cluster.kwargs["bundle_ct_per_node_list"] == [1]
    assert train_cluster.kwargs["num_gpus_per_node"] == 1
    assert inference_cluster.kwargs["bundle_ct_per_node_list"] == [1]


def test_build_clusters_leaves_reward_model_gpus_colocated(monkeypatch):
    """Colocated Megatron generation shares what the reward model leaves of the node."""
    master_config = _reward_model_master_config(
        num_nodes=1,
        gpus_per_node=2,
        rm_resources={"num_nodes": 1, "gpus_per_node": 1},
        colocated=True,
    )
    monkeypatch.setattr(sc_setup_mod, "RayVirtualCluster", _RecordingCluster)

    train_cluster, inference_cluster, _, _ = sc_setup_mod._build_clusters(master_config)

    assert train_cluster is inference_cluster
    assert train_cluster.kwargs["bundle_ct_per_node_list"] == [1]
    assert train_cluster.kwargs["num_gpus_per_node"] == 1


@pytest.mark.parametrize(
    ("num_nodes", "rm_resources", "match"),
    [
        (1, {"num_nodes": 1, "gpus_per_node": 8}, "policy_gpus=0"),
        (2, {"num_nodes": 2, "gpus_per_node": 8}, "policy_nodes=0"),
    ],
    ids=["rm_takes_the_node", "rm_takes_every_node"],
)
def test_config_rejects_reward_model_leaving_no_student_room(
    num_nodes, rm_resources, match
):
    master_config = _reward_model_master_config(
        num_nodes=num_nodes, gpus_per_node=8, rm_resources=rm_resources
    )

    with pytest.raises(ValueError, match=match):
        check_cross_section(master_config, entrypoint=EntryPoint.SINGLE_CONTROLLER)


@pytest.mark.parametrize(
    ("num_nodes", "rm_resources", "match"),
    [
        (1, {"num_nodes": 0, "gpus_per_node": 1}, "requires positive num_nodes"),
        (2, {"num_nodes": 1, "gpus_per_node": 0}, "requires positive num_nodes"),
        (2, {"num_nodes": 1, "gpus_per_node": 16}, "exceeds cluster.gpus_per_node=8"),
        # The env would place two 2-GPU groups (4 GPUs) on the one node.
        (1, {"num_nodes": 2, "gpus_per_node": 2}, "exceeds cluster.num_nodes=1"),
    ],
    ids=["zero_nodes", "zero_gpus", "more_gpus_than_a_node", "multi_node_on_one_node"],
)
def test_config_rejects_invalid_reward_model_resources(num_nodes, rm_resources, match):
    """Resources the reward-model env could never place fail during validation."""
    master_config = _reward_model_master_config(
        num_nodes=num_nodes, gpus_per_node=8, rm_resources=rm_resources
    )

    with pytest.raises(ValueError, match=match):
        check_cross_section(master_config, entrypoint=EntryPoint.SINGLE_CONTROLLER)


@pytest.mark.parametrize(
    ("num_nodes", "rm_resources", "rm_parallel"),
    [
        # Two whole copies on one node.
        (
            1,
            {"num_nodes": 1, "gpus_per_node": 2},
            {
                "tensor_parallel_size": 1,
                "context_parallel_size": 1,
                "pipeline_parallel_size": 1,
            },
        ),
        # A dedicated node where TP covers only half the GPUs.
        (
            3,
            {"num_nodes": 1, "gpus_per_node": 8},
            {
                "tensor_parallel_size": 4,
                "context_parallel_size": 1,
                "pipeline_parallel_size": 1,
            },
        ),
    ],
    ids=["two_copies_on_one_node", "half_node_tp_on_dedicated_node"],
)
def test_config_rejects_data_parallel_reward_model(
    num_nodes, rm_resources, rm_parallel
):
    """SC scores one sample at a time, so data-parallel reward-model copies are rejected."""
    master_config = _reward_model_master_config(
        num_nodes=num_nodes,
        gpus_per_node=8,
        rm_resources=rm_resources,
        rm_parallel=rm_parallel,
    )

    with pytest.raises(ValueError, match="would run 2 data-parallel copies"):
        check_cross_section(master_config, entrypoint=EntryPoint.SINGLE_CONTROLLER)


@pytest.mark.parametrize(
    "entrypoint", [EntryPoint.GRPO, EntryPoint.PPO, EntryPoint.SINGLE_CONTROLLER]
)
def test_reward_model_must_fit_on_cluster_nodes(entrypoint):
    config = _reward_model_master_config(
        num_nodes=2, gpus_per_node=4, rm_resources={"num_nodes": 1, "gpus_per_node": 8}
    )
    with pytest.raises(ValueError, match="exceeds cluster.gpus_per_node=4"):
        check_cross_section(config, entrypoint=entrypoint)


def test_reward_model_requires_positive_parallel_sizes():
    config = _reward_model_master_config(
        num_nodes=2,
        gpus_per_node=8,
        rm_resources={"num_nodes": 1, "gpus_per_node": 1},
        rm_parallel={"tensor_parallel_size": 0},
    )
    with pytest.raises(ValueError, match="parallel sizes must be positive"):
        check_cross_section(config, entrypoint=EntryPoint.SINGLE_CONTROLLER)


def test_non_colocated_generation_requires_explicit_gpu_count():
    config = _make_master_config()
    config.policy["generation"]["colocated"]["resources"]["gpus_per_node"] = None
    with pytest.raises(ValueError, match="colocated.resources.gpus_per_node"):
        check_cross_section(config, entrypoint=EntryPoint.SINGLE_CONTROLLER)


def test_simulator_can_allocate_every_node_to_inference():
    config = _make_master_config()
    config.policy["generation"]["colocated"]["resources"]["num_nodes"] = (
        config.cluster.num_nodes
    )
    check_cross_section(config, entrypoint=EntryPoint.SINGLE_CONTROLLER)


def test_build_clusters_ignores_reward_model_config_no_dataset_uses(monkeypatch):
    """An env.reward_model block that no dataset routes to reserves nothing."""
    master_config = _reward_model_master_config(
        num_nodes=1,
        gpus_per_node=2,
        rm_resources={"num_nodes": 1, "gpus_per_node": 1},
    )
    master_config.data["train"] = [{"env_name": "math"}]
    master_config.policy["generation"]["colocated"]["resources"] = {
        "gpus_per_node": 1,
        "num_nodes": 1,
    }
    monkeypatch.setattr(sc_setup_mod, "RayVirtualCluster", _RecordingCluster)

    train_cluster, _, _, _ = sc_setup_mod._build_clusters(master_config)

    assert train_cluster.kwargs["bundle_ct_per_node_list"] == [1]


@pytest.mark.parametrize(
    "env",
    [
        {"reward_model": {"resources": {"num_nodes": 1, "gpus_per_node": 1}}},
        {},
    ],
    ids=["reward_model_block_kept", "reward_model_block_removed"],
)
def test_build_clusters_reserves_nothing_for_reward_model_on_nemo_gym(monkeypatch, env):
    """NeMo-Gym builds no native envs, so a reward_model env_name reserves no GPUs."""
    master_config = _reward_model_master_config(
        num_nodes=1,
        gpus_per_node=2,
        rm_resources={"num_nodes": 1, "gpus_per_node": 1},
    )
    master_config.env = env
    master_config.policy["generation"]["colocated"]["resources"] = {
        "gpus_per_node": 1,
        "num_nodes": 1,
    }
    master_config.env["should_use_nemo_gym"] = True
    check_cross_section(master_config, entrypoint=EntryPoint.SINGLE_CONTROLLER)
    monkeypatch.setattr(sc_setup_mod, "RayVirtualCluster", _RecordingCluster)

    train_cluster, _, _, _ = sc_setup_mod._build_clusters(master_config)

    assert train_cluster.kwargs["bundle_ct_per_node_list"] == [1]


@pytest.mark.parametrize(
    ("shared_tp", "prefill", "decode", "inference_nodes", "segment_size"),
    [
        # Every engine TP 4: two 12-GPU replicas fill three nodes, but only one
        # engine needs NVLink, so a segment is one node.
        (4, {}, {}, 3, 1),
        # Per-role widths, not the shared TP 2, size the segment: a TP 8 prefill
        # engine fills one node.
        (
            2,
            {"tensor_model_parallel_size": 8},
            {"tensor_model_parallel_size": 4},
            2,
            1,
        ),
        # A TP 16 prefill engine spans two 8-GPU nodes, so a segment is two.
        (
            2,
            {"tensor_model_parallel_size": 16},
            {"tensor_model_parallel_size": 8},
            4,
            2,
        ),
    ],
    ids=["uniform_tp4", "prefill_tp8_decode_tp4", "prefill_tp16"],
)
def test_build_clusters_sizes_megatron_dynamo_replicas_from_the_engine_layouts(
    monkeypatch, shared_tp, prefill, decode, inference_nodes, segment_size
):
    """Behind Dynamo the NVLink segment is the widest engine, not the replica."""
    from tests.unit.models.generation.test_megatron_dynamo_config import (
        MEGATRON_POLICY,
        _megatron_config,
    )

    master_config = _make_master_config(backend="megatron", megatron_enabled=True)
    generation = _megatron_config(prefill_engine=prefill, decode_engine=decode)
    generation["mcore_generation_config"]["tensor_model_parallel_size"] = shared_tp
    generation["colocated"] = {
        "enabled": False,
        "resources": {"gpus_per_node": 8, "num_nodes": inference_nodes},
    }
    master_config.policy["megatron_cfg"] = dict(MEGATRON_POLICY["megatron_cfg"])
    master_config.policy["generation"] = generation
    cluster_nodes = 2 + inference_nodes
    master_config.cluster = ClusterConfig(
        num_nodes=cluster_nodes, gpus_per_node=8, segment_size=1
    )
    segment_calls = []

    def fake_prepare_segment_topology(segment_size, num_nodes, *, topology=None, role):
        segment_calls.append((role, segment_size, num_nodes))
        if topology is None:
            topology = {f"node{i}": ("nvlink_domain", i) for i in range(cluster_nodes)}
        node_ids = list(topology)
        return [{}] * num_nodes, node_ids[num_nodes:], topology

    monkeypatch.setattr(
        sc_setup_mod, "prepare_segment_topology", fake_prepare_segment_topology
    )
    monkeypatch.setattr(
        sc_setup_mod, "RayVirtualCluster", lambda **kwargs: SimpleNamespace(**kwargs)
    )

    _, inference_cluster, _, _ = sc_setup_mod._build_clusters(master_config)

    assert segment_calls == [
        ("training", 1, 2),
        ("inference", segment_size, inference_nodes),
    ]
    assert inference_cluster.segment_size == segment_size


def test_single_controller_mopd_recipe_builds_tropd_estimator(monkeypatch):
    """TROPD knobs reach the SC advantage estimator from the recipe YAML."""
    monkeypatch.setenv("HF_HOME", "/tmp/nemo-rl-test-hf")
    register_omegaconf_resolvers()
    repo_root = Path(__file__).resolve().parents[3]
    recipe = repo_root / (
        "examples/configs/recipes/llm/"
        "mopd-qwen3-1.7b-3n8g-megatron-pack-single-controller.yaml"
    )
    overrides = OmegaConf.from_dotlist(
        [
            "grpo.adv_estimator.proximal_teacher_alpha=0.5",
            "grpo.adv_estimator.subtract_global_baseline=true",
        ]
    )
    resolved = OmegaConf.to_container(
        OmegaConf.merge(load_config(recipe), overrides), resolve=True
    )

    assert isinstance(resolved, dict)
    config = MasterConfig.model_validate(resolved)
    validate_single_controller_config(config)
    estimator = sc_setup_mod._build_advantage_estimator(config)

    assert isinstance(estimator, OPDAdvantageEstimator)
    assert estimator.proximal_teacher_alpha == 0.5
    assert estimator.subtract_global_baseline is True


@pytest.mark.parametrize(
    "tropd_override",
    [{"proximal_teacher_alpha": 0.2}, {"subtract_global_baseline": True}],
)
def test_fullvocab_recipe_rejects_tropd_before_allocation(tropd_override):
    """Full-vocab MOPD ignores advantages, so SC rejects TROPD before allocating."""
    config = _load_fullvocab_master_config()
    config.grpo.adv_estimator = config.grpo.adv_estimator.model_copy(
        update=tropd_override
    )
    with pytest.raises(ValueError, match="ignores advantages"):
        check_incompatible_config(config, entrypoint=EntryPoint.SINGLE_CONTROLLER)


@pytest.mark.parametrize(
    ("dump", "opd_full", "ppo_epochs", "expected"),
    [
        (False, None, None, False),
        (True, None, None, True),
        (True, object(), None, False),
        (True, None, 1, True),
        (True, None, 2, False),
    ],
)
def test_loss_returns_row_outputs_only_for_a_dump_it_can_trust(
    dump, opd_full, ppo_epochs, expected
):
    mc = _make_master_config()
    mc.async_rl.log_full_train_data = dump
    if ppo_epochs is not None:
        mc.ppo = PPOConfig.model_construct(**dict(mc.grpo), ppo_epochs=ppo_epochs)
        mc.grpo = None
    assert sc_setup_mod._dump_loss_outputs(mc, opd_full=opd_full) is expected


def test_generation_top_logprobs_requires_capture():
    mc = _make_master_config(loss_cfg=ClippedPGLossConfig(score_centering=True))
    mc.policy["generation"].update(
        top_logprobs=4, temperature=1.0, top_p=1.0, top_k=None
    )
    with pytest.raises(ValueError, match="token_capture.enabled"):
        check_generation_compatibility(mc, entrypoint=EntryPoint.SINGLE_CONTROLLER)
    mc.token_capture.enabled = True
    check_generation_compatibility(mc, entrypoint=EntryPoint.SINGLE_CONTROLLER)


@pytest.mark.parametrize("token_capture", [False, True])
def test_gdpo_accepts_rollouts_with_and_without_token_capture(token_capture):
    mc = _make_master_config(megatron_enabled=True)
    mc.grpo.adv_estimator = AdvEstimatorConfig(name="gdpo")
    mc.token_capture.enabled = token_capture
    check_common_support(mc, entrypoint=EntryPoint.SINGLE_CONTROLLER)
    check_single_controller(mc)
    validate_single_controller_config(mc)


@pytest.mark.parametrize(
    ("use_kl_in_reward", "coefficient"), [(True, 0.01), (False, 0.01), (True, 0.0)]
)
def test_gdpo_reward_side_kl(use_kl_in_reward, coefficient):
    mc = _make_master_config(
        megatron_enabled=True,
        loss_cfg=ClippedPGLossConfig(
            use_kl_in_reward=use_kl_in_reward, reference_policy_kl_penalty=coefficient
        ),
    )
    mc.grpo.adv_estimator = AdvEstimatorConfig(name="gdpo")
    if use_kl_in_reward and coefficient:
        with pytest.raises(ValueError, match="use_kl_in_reward=false"):
            check_common_support(mc, entrypoint=EntryPoint.SINGLE_CONTROLLER)
    else:
        check_common_support(mc, entrypoint=EntryPoint.SINGLE_CONTROLLER)


def test_gdpo_rejects_reward_shaping():
    mc = _make_master_config(megatron_enabled=True)
    mc.grpo.adv_estimator = AdvEstimatorConfig(name="gdpo")
    mc.grpo.reward_shaping = RewardShapingConfig(
        enabled=True,
        overlong_buffer_length=512,
        overlong_buffer_penalty=1,
        max_response_length=4096,
    )
    with pytest.raises(ValueError, match="reward_shaping.enabled=false"):
        check_common_support(mc, entrypoint=EntryPoint.SINGLE_CONTROLLER)


def test_gdpo_rejects_length_penalty():
    mc = _make_master_config(megatron_enabled=True, env={"should_use_nemo_gym": True})
    mc.grpo.adv_estimator = AdvEstimatorConfig(name="gdpo")
    mc.grpo.length_penalty = LengthPenaltyConfig()
    with pytest.raises(ValueError, match="remove grpo.length_penalty"):
        check_common_support(mc, entrypoint=EntryPoint.SINGLE_CONTROLLER)


def test_gdpo_rejects_reward_penalties():
    mc = _make_master_config(megatron_enabled=True, env={"should_use_nemo_gym": True})
    mc.grpo.adv_estimator = AdvEstimatorConfig(name="gdpo")
    mc.reward_penalties = RewardPenaltyConfig(penalize_empty_final_answer=True)
    with pytest.raises(ValueError, match="reward_penalties.penalize_"):
        check_common_support(mc, entrypoint=EntryPoint.SINGLE_CONTROLLER)


def test_gdpo_rejects_effort_shaping():
    mc = _make_master_config(
        megatron_enabled=True,
        env={
            "should_use_nemo_gym": True,
            "nemo_gym": {
                "effort_levels": {"low_weight": 1.0, "low_string": "<budget>"}
            },
        },
    )
    mc.grpo.adv_estimator = AdvEstimatorConfig(name="gdpo")
    with pytest.raises(ValueError, match="env.nemo_gym.effort_levels"):
        check_common_support(mc, entrypoint=EntryPoint.SINGLE_CONTROLLER)


def test_token_capture_top_logprobs_rejects_megatron_generation():
    mc = _make_master_config(
        backend="megatron",
        megatron_enabled=True,
        loss_cfg=ClippedPGLossConfig(score_centering=True),
    )
    mc.token_capture.enabled = True
    mc.policy["generation"]["top_logprobs"] = 4
    check_generation_compatibility(mc, entrypoint=EntryPoint.SINGLE_CONTROLLER)
    with pytest.raises(ValueError, match="top_logprobs.*megatron generation"):
        check_generation(mc, entrypoint=EntryPoint.SINGLE_CONTROLLER)


@pytest.mark.parametrize(
    "target_level", [RecoveryTargetLevel.PREFIX, RecoveryTargetLevel.TURN]
)
def test_rollout_recovery_accepts_sampler_top_k_capture(target_level):
    # Each prefix cut stages its tokens' sampler top-k with them.
    mc = _make_master_config(
        env={"should_use_nemo_gym": True},
        loss_cfg=ClippedPGLossConfig(score_centering=True),
    )
    mc.token_capture.enabled = True
    mc.policy["generation"].update(
        top_logprobs=4, temperature=1.0, top_p=1.0, top_k=None
    )
    mc.rollout_recovery.target_level = target_level
    check_generation_compatibility(mc, entrypoint=EntryPoint.SINGLE_CONTROLLER)
    validate_single_controller_config(mc)


def test_score_centering_requires_top_logprobs():
    mc = _make_master_config(loss_cfg=ClippedPGLossConfig(score_centering=True))

    with pytest.raises(ValueError, match="policy.generation.top_logprobs > 0"):
        check_generation_compatibility(mc, entrypoint=EntryPoint.SINGLE_CONTROLLER)


def test_score_centering_with_filtered_sampling_requires_head_covering_top_k():
    """The captured head must be at least top_k wide to hold the sampler's kept set."""
    mc = _make_master_config(loss_cfg=ClippedPGLossConfig(score_centering=True))
    mc.token_capture.enabled = True
    generation = mc.policy["generation"]
    generation.update(
        top_logprobs=4,
        vllm_kwargs={"max_logprobs": 20},
        temperature=1.0,
        top_p=0.9,
        top_k=20,
        sampler_replay=SamplerReplayConfig(enabled=True),
    )
    generation.setdefault("vllm_cfg", {})["logprobs_mode"] = "processed_logprobs"
    for top_logprobs in (4, 19):
        generation["top_logprobs"] = top_logprobs
        with pytest.raises(ValueError, match="top_logprobs >= policy.generation.top_k"):
            check_generation_compatibility(mc, entrypoint=EntryPoint.SINGLE_CONTROLLER)

    generation["top_logprobs"] = 20
    check_generation_compatibility(mc, entrypoint=EntryPoint.SINGLE_CONTROLLER)


def test_score_centering_with_filtered_sampling_requires_sampler_support_replay():
    """Centering under filters is exact only over the sampler's realized support."""
    mc = _make_master_config(loss_cfg=ClippedPGLossConfig(score_centering=True))
    mc.token_capture.enabled = True
    generation = mc.policy["generation"]
    generation.update(
        top_logprobs=20,
        vllm_kwargs={"max_logprobs": 20},
        temperature=1.0,
        top_p=0.9,
        top_k=20,
    )
    generation.setdefault("vllm_cfg", {})["logprobs_mode"] = "processed_logprobs"
    with pytest.raises(ValueError, match="sampler_replay.enabled=true"):
        check_generation_compatibility(mc, entrypoint=EntryPoint.SINGLE_CONTROLLER)


def test_sampler_support_replay_without_score_centering():
    """Replay alone reads the captured head, which must hold the whole kept set."""
    mc = _make_master_config()
    mc.token_capture.enabled = True
    generation = mc.policy["generation"]
    generation.update(
        top_logprobs=19,
        vllm_kwargs={"max_logprobs": 20},
        temperature=1.0,
        top_p=0.9,
        top_k=20,
        sampler_replay=SamplerReplayConfig(enabled=True),
    )
    generation.setdefault("vllm_cfg", {})["logprobs_mode"] = "processed_logprobs"
    with pytest.raises(ValueError, match="top_logprobs >= policy.generation.top_k"):
        check_generation_compatibility(mc, entrypoint=EntryPoint.SINGLE_CONTROLLER)

    generation["top_logprobs"] = 20
    check_generation_compatibility(mc, entrypoint=EntryPoint.SINGLE_CONTROLLER)


@pytest.mark.parametrize(
    "temperature,mode,valid",
    [
        (1.0, None, True),
        (1.0, "raw_logprobs", True),
        (0.7, None, False),
        (0.7, "raw_logprobs", False),
        (0.7, "processed_logprobs", True),
        (1.3, "processed_logprobs", True),
        (0.0, "processed_logprobs", False),
        (-1.0, "processed_logprobs", False),
        (float("nan"), "processed_logprobs", False),
        (float("inf"), "processed_logprobs", False),
        (1.0, "raw_logits", False),
        (1.0, "processed_logits", False),
    ],
)
@pytest.mark.parametrize("source", ["vllm_cfg", "vllm_kwargs"])
def test_score_centering_validates_sampler_distribution(
    temperature, mode, valid, source
):
    mc = _make_master_config(loss_cfg=ClippedPGLossConfig(score_centering=True))
    mc.token_capture.enabled = True
    mc.policy["generation"]["top_logprobs"] = 4
    generation = mc.policy["generation"]
    generation.update(
        temperature=temperature, top_p=1.0, top_k=None, vllm_kwargs={"max_logprobs": 4}
    )
    generation.setdefault(source, {})["logprobs_mode"] = mode
    if valid:
        check_generation_compatibility(mc, entrypoint=EntryPoint.SINGLE_CONTROLLER)
    else:
        with pytest.raises(ValueError, match="score_centering requires"):
            check_generation_compatibility(mc, entrypoint=EntryPoint.SINGLE_CONTROLLER)


@pytest.mark.parametrize(
    ("reference_policy_kl_penalty", "expected_init_reference_model"),
    [(0.0, False), (0.01, True)],
)
def test_build_trainer_initializes_reference_model_only_for_nonzero_kl(
    reference_policy_kl_penalty: float,
    expected_init_reference_model: bool,
) -> None:
    master_config = _make_master_config(
        loss_cfg=ClippedPGLossConfig(
            reference_policy_kl_penalty=reference_policy_kl_penalty
        )
    )

    with patch("nemo_rl.models.policy.tq_policy.TQPolicy") as mock_policy:
        sc_setup_mod._build_trainer(
            MagicMock(name="train_cluster"),
            master_config,
            MagicMock(name="tokenizer"),
            None,
            weights_path=None,
            optimizer_path=None,
            checkpointing=True,
            reserved_http_server_ports={0: 5555, 2: 6666},
        )

    assert (
        mock_policy.call_args.kwargs["init_reference_model"]
        is expected_init_reference_model
    )
    assert mock_policy.call_args.kwargs["checkpointing"] is True
    assert mock_policy.call_args.kwargs["reserved_http_server_ports"] == {
        0: 5555,
        2: 6666,
    }


@pytest.mark.parametrize(
    ("target_level", "turn_checkpointing", "generation_prefix_cuts"),
    [
        (RecoveryTargetLevel.PREFIX, True, True),
        (RecoveryTargetLevel.TURN, True, False),
        (RecoveryTargetLevel.SIBLING, False, False),
        (RecoveryTargetLevel.PROMPT_GROUP, False, False),
    ],
)
def test_recovery_target_enables_required_checkpoint_capabilities(
    target_level: RecoveryTargetLevel,
    turn_checkpointing: bool,
    generation_prefix_cuts: bool,
):
    config = RolloutRecoveryConfig(target_level=target_level)

    assert config.turn_checkpointing_enabled is turn_checkpointing
    assert config.generation_prefix_cuts_enabled is generation_prefix_cuts


@contextlib.contextmanager
def _patched_gym_token_capture(finalizer_actors, *, router_replay: bool = False):
    """Patch the Gym and finalizer actors a Gym token-capture setup builds.

    Yields the Gym spin-up and finalizer-creation mocks.
    """
    with (
        patch.object(sc_setup_mod, "should_use_nemo_gym", return_value=True),
        patch.object(
            sc_setup_mod, "build_nemo_gym_actors", return_value=MagicMock()
        ) as spinup,
        patch.object(sc_setup_mod, "router_replay_enabled", return_value=router_replay),
        patch.object(sc_setup_mod, "media_capture_family", return_value="omni"),
        patch(
            "nemo_rl.experience.rollout_reassembler_actor."
            "create_rollout_reassembler_actors",
            return_value=finalizer_actors,
        ) as create_finalizers,
    ):
        yield spinup, create_finalizers


class TestSetup:
    """setup arg validation + actor_args assembly."""

    @pytest.mark.parametrize(
        ("algorithm", "entry_point"),
        [
            ("grpo", "single_controller"),
            ("disabled_distillation", "single_controller"),
            ("distillation", "single_controller_distillation"),
            ("ppo", "single_controller_ppo"),
        ],
    )
    def test_nvfp4_pertoken_entry_point_names_the_algorithm(
        self, patched_factories: dict[str, Any], algorithm: str, entry_point: str
    ) -> None:
        """Only plain GRPO is validated; PPO and enabled distillation must warn."""

        class _ReachedNormalization(Exception):
            pass

        mc = _make_master_config(
            megatron_enabled=True,
            env={"should_use_nemo_gym": algorithm == "distillation"},
        )
        mc.policy["generation"]["nvfp4_pertoken_rollout"] = {"enabled": True}
        if algorithm == "ppo":
            mc.ppo = PPOConfig.model_construct(**dict(mc.grpo))
            mc.grpo = None
            mc.value = {"megatron_cfg": {"enabled": True}, "train_global_batch_size": 8}
            mc.value_loss_fn = MseValueLossConfig()
        elif algorithm == "distillation":
            mc.grpo.adv_estimator = AdvEstimatorConfig(name="opd")
            mc.on_policy_distillation = OnPolicyDistillationConfig(
                enabled=True,
                teacher_model_by_agent_name={"teacher": "/ckpt/teacher"},
                default_teacher_alias="teacher",
                non_colocated_teachers={"enabled": True},
            )
        elif algorithm == "disabled_distillation":
            mc.on_policy_distillation = OnPolicyDistillationConfig(enabled=False)

        # Stop setup at the call: the builders must not have run before it.
        with (
            patch.object(
                sc_setup_mod,
                "normalize_nvfp4_pertoken_policy_config",
                side_effect=_ReachedNormalization,
            ) as normalize,
            pytest.raises(_ReachedNormalization),
        ):
            setup_single_controller(mc, MagicMock(pad_token_id=0))

        normalize.assert_called_once_with(mc.policy, entry_point=entry_point)
        for factory in ("_build_clusters", "_build_generation", "_build_trainer"):
            patched_factories[factory].assert_not_called()

    def test_materializes_native_lora_before_build_factories(self, patched_factories):
        mc = _make_master_config()
        mc.policy.update(
            {
                "precision": "bfloat16",
                "dynamic_batching": {"enabled": False},
                "train_micro_batch_size": 1,
                "automodel_cfg": {
                    "enabled": True,
                    "pipeline_parallel_size": 1,
                    "lora_cfg": {"enabled": True, "dim": 16, "alpha": 64},
                },
            }
        )
        mc.policy["generation"].update(
            {
                "lora_refit_mode": "native",
                "refit_transport": None,
                "vllm_cfg": {
                    "async_engine": False,
                    "precision": "bfloat16",
                    "load_format": "dummy",
                },
                "vllm_kwargs": {},
            }
        )

        captured = {}
        original_build = patched_factories["_build_generation"].return_value

        def build_generation(inference_cluster, master_config, **kwargs):
            del inference_cluster, kwargs
            generation_config = master_config.policy["generation"]
            captured["load_format"] = generation_config["vllm_cfg"]["load_format"]
            captured["enable_lora"] = generation_config["vllm_kwargs"].get(
                "enable_lora"
            )
            return original_build

        patched_factories["_build_generation"].side_effect = build_generation

        setup_single_controller(mc, MagicMock(pad_token_id=0))

        assert captured == {"load_format": "auto", "enable_lora": True}
        generation_config = mc.policy["generation"]
        assert generation_config["vllm_cfg"]["load_format"] == "auto"
        assert generation_config["vllm_kwargs"]["enable_lora"] is True
        assert generation_config["vllm_kwargs"]["additional_config"][
            "nemo_rl_native_lora"
        ] == {"rank": 16, "alpha": 64}
        patched_factories["_build_generation"].assert_called_once()
        patched_factories["_build_trainer"].assert_called_once()

    def test_automodel_merged_lora_setup(
        self, patched_factories: dict[str, MagicMock]
    ) -> None:
        mc = _make_master_config()
        mc.policy["dynamic_batching"]["enabled"] = False
        mc.policy["train_micro_batch_size"] = 1
        mc.policy["automodel_cfg"] = {
            "enabled": True,
            "pipeline_parallel_size": 1,
            "lora_cfg": {"enabled": True},
        }
        mc.policy["generation"]["lora_refit_mode"] = "merged"
        setup_single_controller(mc, MagicMock(pad_token_id=0))
        patched_factories["fake_policy"].run_all_workers_single_data.assert_any_call(
            "validate_sc_lora"
        )

    def test_rejects_legacy_async_grpo(self):
        mc = _make_master_config(megatron_enabled=True)
        mc.grpo.async_grpo = GRPOConfig().async_grpo
        with pytest.raises(ValueError, match="grpo.async_grpo: null"):
            check_single_controller_compatibility(mc)

    def test_accepts_null_legacy_async_grpo(self):
        mc = _make_master_config(megatron_enabled=True)
        mc.grpo.async_grpo = None
        check_incompatible_config(mc, entrypoint=EntryPoint.SINGLE_CONTROLLER)

    def test_reward_penalties_are_typed(self):
        assert isinstance(_make_master_config().reward_penalties, RewardPenaltyConfig)

    def test_reward_penalties_require_gym(self):
        mc = _make_master_config(megatron_enabled=True)
        mc.reward_penalties = RewardPenaltyConfig(penalize_empty_final_answer=True)

        with pytest.raises(ValueError, match="reward_penalties require the NeMo-Gym"):
            check_incompatible_config(mc, entrypoint=EntryPoint.SINGLE_CONTROLLER)

    def test_unwanted_token_penalty_requires_explicit_ids(self):
        mc = _make_master_config(
            megatron_enabled=True, env={"should_use_nemo_gym": True}
        )
        mc.reward_penalties = RewardPenaltyConfig(penalize_unwanted_tokens=True)
        with pytest.raises(ValueError, match="reward_penalties.token_ids.unwanted"):
            check_incompatible_config(mc, entrypoint=EntryPoint.SINGLE_CONTROLLER)

    def test_token_capture_rejects_message_level_advantage_penalties(self):
        mc = _make_master_config(env={"should_use_nemo_gym": True})
        mc.token_capture.enabled = True
        mc.grpo.invalid_tool_call_advantage = -5.0

        with pytest.raises(ValueError, match="message-level advantage"):
            check_single_controller(mc)

    @pytest.mark.parametrize(
        "budget", ["max_skipped_prompts", "max_consecutive_dropped_prompts"]
    )
    def test_token_capture_rejects_replacing_a_dropped_prompt(self, budget):
        mc = _make_master_config(env={"should_use_nemo_gym": True})
        mc.token_capture.enabled = True
        mc.async_rl.rollout_failure.on_dropped_prompt = "replace"
        setattr(mc.async_rl.rollout_failure, budget, 1)

        with pytest.raises(ValueError, match="on_dropped_prompt='replace'"):
            check_single_controller(mc)

    def test_replace_with_a_drop_budget_passes_without_token_capture(self):
        mc = _make_master_config(env={"should_use_nemo_gym": True})
        mc.async_rl.rollout_failure.on_dropped_prompt = "replace"
        mc.async_rl.rollout_failure.max_skipped_prompts = 1
        mc.async_rl.rollout_failure.max_consecutive_dropped_prompts = 1

        check_single_controller(mc)

    def test_token_capture_allows_replace_without_a_drop_budget(self):
        mc = _make_master_config(env={"should_use_nemo_gym": True})
        mc.token_capture.enabled = True
        mc.async_rl.rollout_failure.on_dropped_prompt = "replace"

        check_single_controller(mc)

    @pytest.mark.parametrize("token_capture", [False, True])
    def test_the_floor_warning_advises_replace_only_without_token_capture(
        self, patched_factories, token_capture
    ):
        mc = _make_master_config()
        mc.env["should_use_nemo_gym"] = True
        mc.token_capture.enabled = token_capture
        mc.async_rl.rollout_failure.max_skipped_prompts = 1
        mc.async_rl.rollout_failure.min_step_batch_fraction = 1.0

        with pytest.warns(UserWarning, match="gives a floor of") as record:
            validate_single_controller_config(mc)

        (floor_warning,) = [
            str(w.message) for w in record if "gives a floor of" in str(w.message)
        ]
        assert ("on_dropped_prompt='replace'" in floor_warning) is not token_capture

    def test_capture_allows_malformed_thinking_reward_penalty(self, patched_factories):
        mc = _make_master_config()
        mc.env["should_use_nemo_gym"] = True
        mc.token_capture.enabled = True
        mc.reward_penalties = RewardPenaltyConfig(penalize_malformed_think_tag=True)
        validate_single_controller_config(mc)

    def test_capture_allows_text_and_token_penalties_without_warning(
        self, patched_factories
    ):
        mc = _make_master_config()
        mc.env["should_use_nemo_gym"] = True
        mc.token_capture.enabled = True
        mc.reward_penalties = RewardPenaltyConfig(
            penalize_duplicated_reasoning=True,
            penalize_empty_final_answer=True,
            penalize_unwanted_tokens=True,
            token_ids={"unwanted": [99]},
        )
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            validate_single_controller_config(mc)
        assert not [w for w in caught if "reward_penalties" in str(w.message)]

    def test_resolves_and_passes_reward_penalties(self, patched_factories):
        mc = _make_master_config()
        tokenizer = MagicMock(pad_token_id=0)
        thinking_tags = ["<reason>", "</reason>"]
        resolved = {"penalize_malformed_think_tag": True}

        with (
            patch.object(
                sc_setup_mod, "get_nemo_gym_thinking_tags", return_value=thinking_tags
            ) as get_tags,
            patch.object(
                sc_setup_mod, "resolve_reward_penalty_config", return_value=resolved
            ) as resolve_config,
            patch.object(sc_setup_mod, "RolloutManager") as rollout_manager,
        ):
            actor_args, _ = setup_single_controller(mc, tokenizer)

        get_tags.assert_called_once_with(mc.env)
        resolve_config.assert_called_once_with(
            mc.reward_penalties,
            tokenizer,
            thinking_tags=thinking_tags,
        )
        assert rollout_manager.call_args.kwargs["reward_penalty_config"] is resolved
        assert actor_args.rollout_manager is rollout_manager.return_value

    @pytest.mark.parametrize("use_dynamic_sampling", [True, False])
    def test_checks_a_custom_sampler_for_drop_accounting(self, use_dynamic_sampling):
        # The drop-accounting members are read off the sampler on the async SC path
        # regardless of dynamic sampling, so config validation requires them always.
        mc = _make_master_config()
        mc.grpo.use_dynamic_sampling = use_dynamic_sampling

        with patch(
            "nemo_rl.algorithms.single_controller_utils.config."
            "require_drop_accounting_members"
        ) as require_members:
            validate_single_controller_config(mc)

        require_members.assert_called_once_with(mc.async_rl.sampler)

    def test_token_capture_requires_gym_rollouts(self):
        mc = _make_master_config()
        mc.token_capture.enabled = True
        with pytest.raises(
            ValueError, match="token_capture.enabled requires the NeMo-Gym"
        ):
            check_single_controller_compatibility(mc)

    def test_deferred_routes_require_router_replay(self):
        mc = _make_master_config(env={"should_use_nemo_gym": True})
        mc.token_capture.enabled = True
        mc.token_capture.defer_routed_experts_to_policy = True
        with pytest.raises(
            ValueError, match="requires policy.router_replay.enabled=true"
        ):
            check_single_controller_compatibility(mc)

    def test_router_requires_gym_rollouts(self):
        mc = _make_master_config()
        mc.async_rl.generation_router.enabled = True
        with pytest.raises(ValueError, match="generation_router.enabled=true.*native"):
            check_generation_compatibility(mc, entrypoint=EntryPoint.SINGLE_CONTROLLER)

    def test_fleet_health_requires_one_http_api_server(self):
        mc = _make_master_config()
        mc.policy["generation"]["vllm_cfg"].update(
            async_engine=True, expose_http_server=True, http_api_server_count=2
        )
        mc.async_rl.generation_fleet_health.enabled = True
        with pytest.raises(
            ValueError, match="multiple HTTP API servers.*generation_fleet_health"
        ):
            check_generation(mc, entrypoint=EntryPoint.SINGLE_CONTROLLER)

    def test_raises_when_data_plane_disabled(self):
        mc = _make_master_config(dp_enabled=False)
        with pytest.raises(ValueError, match="data_plane.enabled=True"):
            check_other_compatibility(mc, entrypoint=EntryPoint.SINGLE_CONTROLLER)

    def test_nonzero_kl_rejects_skipping_reference_logprobs(self):
        mc = _make_master_config(
            megatron_enabled=True,
            loss_cfg=ClippedPGLossConfig(reference_policy_kl_penalty=0.01),
        )
        mc.grpo.skip_reference_policy_logprobs_calculation = True

        with pytest.raises(
            ValueError, match="requires loss_fn.reference_policy_kl_penalty=0"
        ):
            check_incompatible_config(mc, entrypoint=EntryPoint.SINGLE_CONTROLLER)

    def test_reward_kl_rejects_skipping_policy_logprobs(self):
        mc = _make_master_config(
            loss_cfg=ClippedPGLossConfig(
                reference_policy_kl_penalty=0.01,
                use_kl_in_reward=True,
                force_on_policy_ratio=True,
            )
        )

        with pytest.raises(ValueError, match="requires policy logprobs"):
            check_common(mc, entrypoint=EntryPoint.SINGLE_CONTROLLER)

        mc.grpo.seq_logprob_error_threshold = 1.05
        check_common(mc, entrypoint=EntryPoint.SINGLE_CONTROLLER)

    def test_warns_when_rollout_telemetry_lacks_vllm_metrics(self, patched_factories):
        mc = _make_master_config()
        mc.rollout_checkpointing.telemetry_interval_s = 30.0
        mc.policy["generation"]["vllm_cfg"] = {"async_engine": True}

        with pytest.warns(UserWarning, match="vLLM token, request, and KV-cache"):
            setup_single_controller(mc, MagicMock(pad_token_id=0))

    def test_warns_when_vllm_telemetry_uses_sync_engine(self, patched_factories):
        mc = _make_master_config()
        mc.rollout_checkpointing.telemetry_interval_s = 30.0
        mc.policy["generation"]["vllm_cfg"] = {
            "async_engine": False,
            "enable_vllm_metrics_logger": True,
        }

        with pytest.warns(UserWarning, match="async_engine=true"):
            setup_single_controller(mc, MagicMock(pad_token_id=0))

    def test_non_vllm_telemetry_warning_has_no_vllm_config_guidance(
        self, patched_factories
    ):
        mc = _make_master_config(backend="sglang")
        mc.rollout_checkpointing.telemetry_interval_s = 30.0

        with pytest.warns(UserWarning) as warning_records:
            setup_single_controller(mc, MagicMock(pad_token_id=0))

        messages = [str(record.message) for record in warning_records]
        assert any("backend='sglang'" in message for message in messages)
        assert all("enable_vllm_metrics_logger" not in message for message in messages)

    def test_rejects_unknown_backend_data_plane_checkpointing(self):
        mc = _make_master_config()
        mc.data_plane["backend"] = "future_backend"
        mc.checkpointing.save_data_plane = True
        with pytest.raises(ValueError, match="backend='future_backend'"):
            check_other(mc, entrypoint=EntryPoint.SINGLE_CONTROLLER)

    @pytest.mark.parametrize(
        "backend,checkpointing_enabled,save_data_plane,restart_dead_shards",
        [
            ("mooncake_cpu", True, True, True),
            ("mooncake_cpu", True, True, False),
            ("simple", True, True, True),
            ("mooncake_cpu", False, True, True),
            ("mooncake_cpu", False, False, True),
            ("mooncake_cpu", True, False, True),
        ],
    )
    def test_generation_shard_restarts_are_accepted_with_any_checkpointing(
        self,
        patched_factories: dict[str, MagicMock],
        backend: str,
        checkpointing_enabled: bool,
        save_data_plane: bool,
        restart_dead_shards: bool,
    ) -> None:
        mc = _make_master_config(
            sampler_cfg=CustomSamplerConfig(
                target=f"{__name__}:_NonCheckpointingCustomSampler"
            )
        )
        mc.data_plane["backend"] = backend
        mc.checkpointing.enabled = checkpointing_enabled
        mc.checkpointing.save_data_plane = save_data_plane
        mc.async_rl.generation_fleet_health.enabled = True
        mc.async_rl.generation_fleet_health.restart_dead_shards = restart_dead_shards
        patched_factories["fake_gen"].worker_group.dp_size = 1

        setup_single_controller(mc, MagicMock(pad_token_id=0))

        patched_factories["_build_generation"].assert_called_once()

    def test_periodic_checkpointing_requires_trainer_checkpointing(self):
        mc = _make_master_config()
        mc.checkpointing.enabled = False
        mc.checkpointing.save_data_plane = True
        mc.rollout_checkpointing = RolloutCheckpointConfig(
            snapshot_attempt_interval_s=1.0
        )

        with pytest.raises(ValueError, match="requires checkpointing.enabled=true"):
            check_other_compatibility(mc, entrypoint=EntryPoint.SINGLE_CONTROLLER)

    def test_periodic_checkpointing_requires_data_plane_save(self):
        mc = _make_master_config()
        mc.checkpointing.enabled = True
        mc.checkpointing.save_data_plane = False
        mc.rollout_checkpointing = RolloutCheckpointConfig(
            snapshot_attempt_interval_s=1.0
        )

        with pytest.raises(
            ValueError, match="requires checkpointing.save_data_plane=true"
        ):
            check_other_compatibility(mc, entrypoint=EntryPoint.SINGLE_CONTROLLER)

    def test_periodic_checkpointing_requires_token_capture(self):
        mc = _make_master_config()
        mc.checkpointing.enabled = True
        mc.checkpointing.save_data_plane = True
        mc.rollout_checkpointing = RolloutCheckpointConfig(
            snapshot_attempt_interval_s=1.0
        )

        with pytest.raises(ValueError, match="requires token_capture.enabled=true"):
            check_other_compatibility(mc, entrypoint=EntryPoint.SINGLE_CONTROLLER)

    def test_agent_overrides_require_token_capture(self):
        """Without token capture no row is tagged, so the overrides would be ignored."""
        mc = _make_master_config()
        mc.grpo.agent_overrides = {
            "rubric_judge_agent": AgentOverrideConfig(normalize_rewards=False)
        }

        with pytest.raises(
            ValueError, match="grpo.agent_overrides requires token_capture.enabled=true"
        ):
            check_single_controller_compatibility(mc)

    def test_periodic_checkpointing_requires_replay_capable_sampler(self):
        mc = _make_master_config(
            sampler_cfg=CustomSamplerConfig(
                target=f"{__name__}:_NonCheckpointingCustomSampler"
            )
        )
        mc.checkpointing.enabled = True
        mc.checkpointing.save_data_plane = True
        mc.token_capture = TokenCaptureConfig(enabled=True)
        mc.rollout_checkpointing = RolloutCheckpointConfig(
            snapshot_attempt_interval_s=1.0
        )

        with (
            pytest.warns(UserWarning, match="cannot recover completed buffered"),
            pytest.raises(ValueError, match="supports replay-buffer recovery"),
        ):
            setup_single_controller(mc, MagicMock(pad_token_id=0))

    def test_periodic_checkpointing_requires_claim_aware_custom_sampler(self):
        mc = _make_master_config(
            sampler_cfg=CustomSamplerConfig(
                target=(f"{__name__}:_CheckpointingNonClaimingCustomSampler")
            )
        )
        mc.checkpointing.enabled = True
        mc.checkpointing.save_data_plane = True
        mc.token_capture = TokenCaptureConfig(enabled=True)
        mc.rollout_checkpointing = RolloutCheckpointConfig(
            snapshot_attempt_interval_s=1.0
        )

        with pytest.raises(ValueError, match="supports training-claim ownership"):
            setup_single_controller(mc, MagicMock(pad_token_id=0))

    def test_periodic_checkpointing_does_not_enable_gym_participants(self):
        mc = _make_master_config(env={"should_use_nemo_gym": True})
        mc.policy["generation"]["model_name"] = "test-model"
        mc.rollout_checkpointing = RolloutCheckpointConfig(
            snapshot_attempt_interval_s=1.0
        )

        with patch.object(
            sc_setup_mod,
            "build_nemo_gym_actors",
            return_value=MagicMock(),
        ) as mock_spinup:
            sc_setup_mod._spinup_gym(
                mc,
                ["http://generation"],
                MagicMock(name="tokenizer"),
                policy_api_key=None,
            )

        assert mock_spinup.call_args.kwargs["turn_checkpointing_enabled"] is False
        assert mock_spinup.call_args.kwargs["checkpoint_state_root"] is None

    @pytest.mark.parametrize(
        ("target_level", "generation_prefix_cuts"),
        [(RecoveryTargetLevel.TURN, False), (RecoveryTargetLevel.PREFIX, True)],
    )
    def test_gym_spinup_passes_generation_prefix_cuts_explicitly(
        self, target_level: RecoveryTargetLevel, generation_prefix_cuts: bool
    ):
        mc = _make_master_config(env={"should_use_nemo_gym": True})
        mc.policy["generation"]["model_name"] = "test-model"
        mc.token_capture.enabled = True
        mc.rollout_recovery.target_level = target_level

        with patch.object(
            sc_setup_mod,
            "build_nemo_gym_actors",
            return_value=MagicMock(),
        ) as mock_spinup:
            sc_setup_mod._spinup_gym(
                mc,
                ["http://generation"],
                MagicMock(name="tokenizer"),
                policy_api_key=None,
            )

        kwargs = mock_spinup.call_args.kwargs
        assert kwargs["turn_checkpointing_enabled"] is True
        assert kwargs["generation_prefix_cuts_enabled"] is generation_prefix_cuts
        # One per run, kept across restarts: inside the run's checkpoint_dir.
        assert kwargs["checkpoint_state_root"] == os.path.join(
            os.path.abspath(mc.checkpointing.checkpoint_dir), "gym_checkpoint_state"
        )
        # The flag is a typed keyword, not an undeclared key in the capture config.
        assert "generation_prefix_cuts_enabled" not in kwargs["token_capture"]

    def test_data_plane_snapshots_reject_an_msc_checkpoint_dir(self):
        mc = _make_master_config()
        mc.checkpointing.checkpoint_dir = "msc://bucket/run/checkpoints"
        mc.checkpointing.save_data_plane = True

        with pytest.raises(ValueError, match="checkpointing.save_data_plane.*msc://"):
            check_other(mc, entrypoint=EntryPoint.SINGLE_CONTROLLER)

    @pytest.mark.parametrize(
        "target_level", [RecoveryTargetLevel.TURN, RecoveryTargetLevel.PREFIX]
    )
    def test_gym_state_recovery_rejects_a_config_that_never_saves(
        self, target_level: RecoveryTargetLevel
    ):
        mc = _make_master_config(env={"should_use_nemo_gym": True})
        mc.policy["generation"]["vllm_cfg"] = {
            "async_engine": True,
            "expose_http_server": True,
        }
        mc.checkpointing.enabled = True
        mc.checkpointing.save_data_plane = True
        mc.token_capture.enabled = True
        mc.rollout_recovery.target_level = target_level
        mc.rollout_checkpointing = RolloutCheckpointConfig(
            snapshot_on_trainer_checkpoint=False
        )

        with pytest.raises(
            ValueError,
            match=(
                f"target_level='{target_level.value}' would never save "
                "environment state"
            ),
        ):
            check_other_compatibility(mc, entrypoint=EntryPoint.SINGLE_CONTROLLER)

    @pytest.mark.parametrize("save_data_plane", [False, True])
    @pytest.mark.parametrize(
        ("target_level", "snapshot_attempt_interval_s", "cause"),
        [
            (RecoveryTargetLevel.TURN, None, "rollout_recovery.target_level='turn'"),
            (
                RecoveryTargetLevel.PREFIX,
                None,
                "rollout_recovery.target_level='prefix'",
            ),
            (
                RecoveryTargetLevel.SIBLING,
                60.0,
                "rollout_checkpointing.snapshot_attempt_interval_s",
            ),
        ],
    )
    def test_rollout_snapshots_reject_an_msc_checkpoint_dir(
        self,
        target_level: RecoveryTargetLevel,
        snapshot_attempt_interval_s: float | None,
        cause: str,
        save_data_plane: bool,
    ):
        """Report the rollout setting even when data-plane snapshots are enabled."""
        mc = _make_master_config()
        mc.rollout_recovery.target_level = target_level
        mc.rollout_checkpointing = RolloutCheckpointConfig(
            snapshot_attempt_interval_s=snapshot_attempt_interval_s
        )
        mc.checkpointing.enabled = True
        mc.checkpointing.checkpoint_dir = "msc://bucket/run/checkpoints"
        mc.checkpointing.save_data_plane = save_data_plane

        with pytest.raises(ValueError, match="rollout snapshots.*msc://") as raised:
            check_other(mc, entrypoint=EntryPoint.SINGLE_CONTROLLER)

        assert cause in str(raised.value)

    @pytest.mark.parametrize(
        ("target", "backend"),
        [
            (RecoveryTargetLevel.PREFIX, "megatron"),
            (RecoveryTargetLevel.TURN, "sglang"),
        ],
    )
    def test_recovery_rejects_unsupported_backends(self, target, backend):
        mc = _make_master_config(env={"should_use_nemo_gym": True}, backend=backend)
        mc.token_capture.enabled = True
        mc.rollout_recovery.target_level = target

        with pytest.raises(
            ValueError, match=f"target_level='{target.value}'.*{backend} generation"
        ):
            check_other(mc, entrypoint=EntryPoint.SINGLE_CONTROLLER)

    @pytest.mark.parametrize(
        ("overrides", "match"),
        [
            (
                {"use_gym": False},
                "target_level='turn' requires the NeMo-Gym",
            ),
            (
                {"token_capture": False},
                r"target_level='turn' requires token_capture\.enabled=true",
            ),
            (
                {"restore_mode": "trainer_checkpoint"},
                "target_level='turn' requires rollout_checkpointing.restore_mode",
            ),
        ],
        ids=["no-gym", "no-token-capture", "trainer-restore"],
    )
    def test_turn_recovery_rejects_each_missing_prerequisite(self, overrides, match):
        mc = _make_master_config(
            env={"should_use_nemo_gym": overrides.pop("use_gym", True)},
        )
        mc.policy["generation"]["vllm_cfg"] = {
            "async_engine": True,
            "expose_http_server": True,
        }
        mc.checkpointing.enabled = True
        mc.checkpointing.save_data_plane = True
        mc.token_capture.enabled = overrides.pop("token_capture", True)
        mc.rollout_recovery.target_level = RecoveryTargetLevel.TURN
        mc.rollout_checkpointing = RolloutCheckpointConfig(
            snapshot_attempt_interval_s=1.0,
            restore_mode=overrides.pop("restore_mode", "latest"),
        )

        with pytest.raises(ValueError, match=match):
            check_other_compatibility(mc, entrypoint=EntryPoint.SINGLE_CONTROLLER)

    @pytest.mark.parametrize(
        ("prepare_s", "control_s", "stall_s", "rejected"),
        [
            (300.0, 60.0, 600.0, False),  # defaults: 600 > 300 + 2 * 60
            (600.0, 60.0, 600.0, True),  # a raised prepare timeout outlasts it
            (300.0, 150.0, 600.0, True),  # equal is still a false stall
            (600.0, 60.0, 900.0, False),
        ],
    )
    def test_turn_recovery_stall_timeout_must_outlast_a_gym_park(
        self, prepare_s, control_s, stall_s, rejected
    ):
        mc = _make_master_config(env={"should_use_nemo_gym": True})
        mc.token_capture.enabled = True
        mc.checkpointing.enabled = True
        mc.checkpointing.save_data_plane = True
        mc.token_capture.control_timeout_s = control_s
        mc.rollout_recovery.target_level = RecoveryTargetLevel.TURN
        mc.rollout_recovery.gym_prepare_timeout_s = prepare_s
        mc.async_rl.stall_watchdog.stall_timeout_s = stall_s

        if rejected:
            with pytest.raises(
                ValueError, match=r"stall_timeout_s \(.*\) must be > .*gym_prepare"
            ):
                check_other_compatibility(mc, entrypoint=EntryPoint.SINGLE_CONTROLLER)
        else:
            check_other_compatibility(mc, entrypoint=EntryPoint.SINGLE_CONTROLLER)

    def test_stall_timeout_is_not_tied_to_gym_without_turn_recovery(self):
        mc = _make_master_config(env={"should_use_nemo_gym": True})
        mc.token_capture.enabled = True
        mc.rollout_recovery.target_level = RecoveryTargetLevel.SIBLING
        mc.rollout_recovery.gym_prepare_timeout_s = 900.0

        check_other_compatibility(mc, entrypoint=EntryPoint.SINGLE_CONTROLLER)

    @pytest.mark.parametrize(
        ("interval_s", "on_trainer_checkpoint", "must_save_by"),
        [(1.0, True, None), (None, True, None), (None, False, "01:00:00:00")],
        ids=["periodic", "every-trainer-checkpoint", "deadline-only"],
    )
    def test_periodic_checkpointing_warns_without_per_step_trainer_anchors(
        self,
        tmp_path: Path,
        patched_factories,
        interval_s,
        on_trainer_checkpoint,
        must_save_by,
    ):
        mc = _make_master_config(colocated=False, backend="vllm")
        mc.checkpointing.checkpoint_dir = str(tmp_path / "checkpoints")
        mc.checkpointing.enabled = True
        mc.checkpointing.save_data_plane = True
        mc.checkpointing.save_period = 2
        mc.checkpointing.checkpoint_must_save_by = must_save_by
        mc.policy["generation"].update(
            {
                "model_name": "test-model",
                "stop_strings": None,
                "stop_token_ids": None,
                "top_k": None,
                "vllm_cfg": {"async_engine": True},
            }
        )
        mc.token_capture.enabled = True
        mc.rollout_recovery.target_level = RecoveryTargetLevel.TURN
        mc.rollout_checkpointing = RolloutCheckpointConfig(
            snapshot_attempt_interval_s=interval_s,
            snapshot_on_trainer_checkpoint=on_trainer_checkpoint,
        )
        fake_finalizers = [MagicMock(name="finalizer")]
        patched_factories["setup_response_data"].return_value = (
            list(range(8)),
            None,
        )

        with (
            warnings.catch_warnings(record=True) as caught,
            patch.object(sc_setup_mod, "should_use_nemo_gym", return_value=True),
            patch.object(
                sc_setup_mod, "build_nemo_gym_actors", return_value=MagicMock()
            ) as mock_spinup,
            patch.object(sc_setup_mod, "router_replay_enabled", return_value=False),
            patch(
                "nemo_rl.experience.rollout_reassembler_actor."
                "create_rollout_reassembler_actors",
                return_value=fake_finalizers,
            ),
        ):
            warnings.simplefilter("always")
            actor_args, _ = setup_single_controller(
                mc,
                MagicMock(pad_token_id=0),
            )

        assert actor_args.finalizer_actors == fake_finalizers
        assert mock_spinup.call_args.kwargs["turn_checkpointing_enabled"] is True
        # Turn recovery alone snapshots after each trainer checkpoint, so only
        # a periodic interval needs a step_N for every step.
        assert any("checkpointing.save_period=2" in str(w.message) for w in caught) is (
            interval_s is not None
        )

    def test_nemo_gym_log_dir_is_set_before_gym_build(
        self, patched_factories, tmp_path
    ):
        """Gym's server logs go under this run's log dir, set before Gym is built."""
        mc = _make_master_config(backend="vllm")
        mc.policy["generation"]["model_name"] = "test-model"
        mc.policy["generation"]["stop_strings"] = None
        mc.policy["generation"]["stop_token_ids"] = None
        mc.policy["generation"]["top_k"] = None
        mc.logger.log_dir = str(tmp_path / "exp_001")
        mc.env["nemo_gym"] = {"nemo_gym_log_dir": "logs/nemo_gym"}
        patched_factories["setup_response_data"].return_value = (list(range(8)), None)
        gym_log_dirs_at_build = []

        def record_gym_log_dir(env_configs, **_kwargs):
            gym_log_dirs_at_build.append(env_configs["nemo_gym"]["nemo_gym_log_dir"])
            return MagicMock(name="nemo_gym_shards")

        with (
            patch.object(sc_setup_mod, "should_use_nemo_gym", return_value=True),
            patch.object(
                sc_setup_mod, "build_nemo_gym_actors", side_effect=record_gym_log_dir
            ),
            patch.object(sc_setup_mod, "validate_dataset_agent_coverage"),
            patch.object(sc_setup_mod, "router_replay_enabled", return_value=False),
            pytest.warns(UserWarning, match="nemo_gym_log_dir='logs/nemo_gym'"),
        ):
            tokenizer = MagicMock(pad_token_id=0)
            processor = MagicMock(tokenizer=tokenizer)
            setup_single_controller(mc, tokenizer, processor=processor)

        assert gym_log_dirs_at_build == [str(tmp_path / "exp_001" / "nemo_gym")]

    @pytest.mark.parametrize("router_replay", [False, True])
    def test_prefix_recovery_accepts_multimodal_capture(
        self,
        tmp_path: Path,
        patched_factories,
        router_replay: bool,
    ):
        mc = _make_master_config(colocated=False, backend="vllm", megatron_enabled=True)
        mc.policy["router_replay"] = {"enabled": router_replay}
        mc.checkpointing.checkpoint_dir = str(tmp_path / "checkpoints")
        mc.checkpointing.enabled = True
        mc.checkpointing.save_data_plane = True
        mc.checkpointing.save_period = 1
        mc.policy["generation"].update(
            {
                "model_name": "test-model",
                "stop_strings": None,
                "stop_token_ids": None,
                "top_k": None,
                "vllm_cfg": {"async_engine": True},
            }
        )
        mc.token_capture.enabled = True
        mc.rollout_recovery.target_level = RecoveryTargetLevel.PREFIX
        mc.rollout_checkpointing = RolloutCheckpointConfig(
            snapshot_attempt_interval_s=1.0
        )
        patched_factories["setup_response_data"].return_value = (list(range(8)), None)
        tokenizer = MagicMock(pad_token_id=0)

        with _patched_gym_token_capture(
            [MagicMock(name="finalizer")], router_replay=router_replay
        ):
            setup_single_controller(
                mc, tokenizer, processor=MagicMock(tokenizer=tokenizer)
            )

        generation, _ = patched_factories["_build_generation"].return_value
        _, setup_kwargs = generation.setup_token_capture.call_args
        assert setup_kwargs["capture_media"] is True
        assert setup_kwargs["media_family"] == "omni"
        assert setup_kwargs["generation_prefix_cuts_enabled"] is True

    def test_setup_forwards_prefix_writers_to_the_workers(
        self, tmp_path: Path, patched_factories
    ):
        mc = _make_master_config(colocated=False, backend="vllm")
        mc.checkpointing.checkpoint_dir = str(tmp_path / "checkpoints")
        mc.checkpointing.enabled = True
        mc.checkpointing.save_data_plane = True
        mc.checkpointing.save_period = 1
        mc.policy["generation"].update(
            {
                "model_name": "test-model",
                "stop_strings": None,
                "stop_token_ids": None,
                "top_k": None,
                "vllm_cfg": {"async_engine": True},
            }
        )
        mc.token_capture.enabled = True
        mc.rollout_recovery.target_level = RecoveryTargetLevel.PREFIX
        mc.rollout_recovery.prefix_writers = 3
        mc.rollout_checkpointing = RolloutCheckpointConfig(
            snapshot_attempt_interval_s=1.0
        )
        patched_factories["setup_response_data"].return_value = (list(range(8)), None)

        with _patched_gym_token_capture([MagicMock(name="finalizer")]):
            setup_single_controller(mc, MagicMock(pad_token_id=0))

        generation, _ = patched_factories["_build_generation"].return_value
        assert generation.setup_token_capture.call_args.kwargs["prefix_writers"] == 3

    def test_disabled_periodic_checkpointing_ignores_existing_snapshots(
        self,
        tmp_path: Path,
        patched_factories,
    ):
        mc = _make_master_config()
        checkpoint_dir = tmp_path / "checkpoints"
        mc.checkpointing.checkpoint_dir = str(checkpoint_dir)
        mc.rollout_checkpointing = RolloutCheckpointConfig(
            snapshot_attempt_interval_s=None,
            restore_mode="latest",
        )
        (checkpoint_dir / "bootstrap" / "rollout_snapshots").mkdir(parents=True)

        with patch.object(sc_setup_mod, "resolve_latest_snapshot") as resolve:
            actor_args, _ = setup_single_controller(
                mc,
                MagicMock(pad_token_id=0),
            )

        resolve.assert_not_called()
        assert actor_args.last_checkpoint_path is None

    def test_trainer_checkpoint_restore_preserves_bootstrap_state(
        self,
        tmp_path: Path,
        patched_factories,
    ):
        mc = _make_master_config(colocated=False, backend="vllm")
        checkpoint_dir = tmp_path / "checkpoints"
        mc.checkpointing.checkpoint_dir = str(checkpoint_dir)
        mc.checkpointing.enabled = True
        mc.checkpointing.save_data_plane = True
        mc.checkpointing.save_period = 1
        mc.policy["generation"].update(
            {
                "model_name": "test-model",
                "stop_strings": None,
                "stop_token_ids": None,
                "top_k": None,
                "vllm_cfg": {"async_engine": True},
            }
        )
        mc.token_capture.enabled = True
        mc.rollout_checkpointing = RolloutCheckpointConfig(
            snapshot_attempt_interval_s=1.0,
            restore_mode="trainer_checkpoint",
        )
        anchor = ensure_bootstrap_anchor(
            checkpoint_dir,
            identity=bootstrap_compatibility_identity(mc),
        )
        payload = anchor / "rollout_snapshots" / "snapshot_000001" / "payload"
        payload.parent.mkdir(parents=True)
        payload.write_text("preserve me")
        before = {
            path.relative_to(anchor): path.read_bytes()
            for path in anchor.rglob("*")
            if path.is_file()
        }

        with (
            patch.object(sc_setup_mod, "should_use_nemo_gym", return_value=True),
            pytest.raises(
                ValueError,
                match="Existing checkpoint state was not modified",
            ),
        ):
            setup_single_controller(mc, MagicMock(pad_token_id=0))

        after = {
            path.relative_to(anchor): path.read_bytes()
            for path in anchor.rglob("*")
            if path.is_file()
        }
        assert after == before
        patched_factories["setup_response_data"].assert_not_called()

    @pytest.mark.parametrize("enabled", [False, True])
    @pytest.mark.parametrize("save_data_plane", [False, True])
    def test_mooncake_checkpoint_mode_follows_existing_settings(
        self, patched_factories, enabled, save_data_plane
    ):
        mc = _make_master_config(
            sampler_cfg=CustomSamplerConfig(
                target=f"{__name__}:_NonCheckpointingCustomSampler"
            )
        )
        mc.data_plane["backend"] = "mooncake_cpu"
        mc.checkpointing.enabled = enabled
        mc.checkpointing.save_data_plane = save_data_plane

        actor_args, _ = setup_single_controller(mc, MagicMock(pad_token_id=0))

        assert patched_factories["_build_trainer"].call_args.kwargs[
            "checkpointing"
        ] is (enabled and save_data_plane)
        assert (
            actor_args.dp_client
            is patched_factories["build_data_plane_client"].return_value
        )

    def test_grpo_streaming_chunk_shards_across_policy_dp(self, patched_factories):
        """21 ready groups of 16 samples on policy DP 32 must not reach training as 336."""
        patched_factories[
            "fake_policy"
        ].sharding_annotations.get_axis_size.return_value = 32
        mc = _make_master_config(num_prompts_per_step=32)
        mc.grpo.num_generations_per_prompt = 16
        mc.policy["train_global_batch_size"] = 512
        actor_args, _ = setup_single_controller(mc, MagicMock(pad_token_id=0))
        buffer = _ReadyGroupBuffer(generations=16)
        buffer.add_groups(21)

        chunk, _ = asyncio.run(
            InOrderSampler(buffer, max_lookahead_versions=1).select(
                current_train_weight=0,
                min_prompt_groups=1,
                max_prompt_groups=32,
                group_multiple=actor_args.grpo_group_multiple,
            )
        )

        assert actor_args.grpo_group_multiple == 2
        assert len(chunk.sample_ids) == 20 * 16, (
            "the 21st group waits for the next chunk"
        )
        batch = BatchedDataDict({"x": torch.zeros(len(chunk.sample_ids))})
        assert len(batch.shard_by_batch_size(32)) == 32

    def test_rejects_windowed_checkpointing_without_native_tq(self):
        mc = _make_master_config()
        mc.checkpointing.enabled = True
        mc.checkpointing.save_data_plane = False
        mc.async_rl.sampler = WindowedSamplerConfig(max_staleness_versions=1)
        mc.data_plane["backend"] = "simple"

        with pytest.raises(
            ValueError,
            match=(
                "replay-checkpoint-capable sampler requires "
                "checkpointing.save_data_plane=true"
            ),
        ):
            setup_single_controller(mc, MagicMock(pad_token_id=0))

    def test_mooncake_checkpointing_requires_only_the_shared_data_plane_setting(self):
        mc = _make_master_config()
        mc.checkpointing.enabled = True
        mc.checkpointing.save_data_plane = False
        mc.async_rl.sampler = WindowedSamplerConfig(max_staleness_versions=1)
        mc.data_plane["backend"] = "mooncake_cpu"

        with pytest.raises(
            ValueError,
            match=(
                "replay-checkpoint-capable sampler requires "
                "checkpointing.save_data_plane=true"
            ),
        ):
            setup_single_controller(mc, MagicMock(pad_token_id=0))

    def test_rejects_checkpointing_custom_sampler_without_native_tq(self):
        mc = _make_master_config()
        mc.checkpointing.enabled = True
        mc.checkpointing.save_data_plane = False
        mc.async_rl.sampler = CustomSamplerConfig(
            target=f"{__name__}:_CheckpointingCustomSampler"
        )
        mc.data_plane["backend"] = "simple"

        with pytest.raises(
            ValueError,
            match=(
                "replay-checkpoint-capable sampler requires "
                "checkpointing.save_data_plane=true"
            ),
        ):
            setup_single_controller(mc, MagicMock(pad_token_id=0))

    def test_msc_checkpoint_dir_replaces_native_tq_requirement_with_warning(
        self, patched_factories, tmp_path, monkeypatch
    ):
        # setup builds a real CheckpointManager, which resolves the MSC profile.
        (tmp_path / "objects").mkdir()
        msc_config = tmp_path / "msc.json"
        msc_config.write_text(
            json.dumps(
                {
                    "profiles": {
                        "profile": {
                            "storage_provider": {
                                "type": "file",
                                "options": {"base_path": str(tmp_path / "objects")},
                            }
                        }
                    }
                }
            )
        )
        monkeypatch.setenv("MSC_CONFIG", str(msc_config))
        mc = _make_master_config()
        mc.checkpointing.enabled = True
        mc.checkpointing.save_data_plane = False
        mc.checkpointing.checkpoint_dir = "msc://profile/run"
        mc.async_rl.sampler = WindowedSamplerConfig(max_staleness_versions=1)
        mc.data_plane["backend"] = "simple"

        with pytest.warns(UserWarning, match="msc:// checkpoint_dir"):
            setup_single_controller(mc, MagicMock(pad_token_id=0))

    def test_warns_when_custom_sampler_cannot_recover_buffered_rollouts(
        self, patched_factories
    ):
        mc = _make_master_config()
        mc.checkpointing.enabled = True
        mc.checkpointing.save_data_plane = False
        mc.async_rl.sampler = CustomSamplerConfig(
            target=f"{__name__}:_NonCheckpointingCustomSampler"
        )
        mc.data_plane["backend"] = "simple"

        with pytest.warns(
            UserWarning, match="cannot recover completed buffered rollouts"
        ):
            setup_single_controller(mc, MagicMock(pad_token_id=0))

    @pytest.mark.parametrize(
        ("setting", "message"),
        [
            ("ppo", "PPO"),
            ("gym", "should_use_nemo_gym=true"),
            ("opd", "on_policy_distillation.enabled=true"),
            ("dynamic_sampling", "use_dynamic_sampling=true"),
            ("sampler", "sampler.name=in_order"),
            ("lookahead", "max_lookahead_versions=0"),
            ("epochs", "max_num_epochs=null"),
            ("three_sources", "more than two data.train sources"),
            ("skip_save", "save_data_plane=true"),
            ("skip_load", "load_replay_buffer=true"),
        ],
    )
    def test_multiple_dataloader_rejects_unsupported_config(
        self, setting: str, message: str
    ) -> None:
        mc = _make_master_config(
            use_multiple_dataloader=True,
            max_num_epochs=None,
            sampler_cfg=InOrderSamplerConfig(max_lookahead_versions=0),
        )
        mc.data.update(
            num_prompts_per_dataloader=2,
            custom_dataloader="my_project.data.sample_batches",
            train=[{"dataset_name": "short"}, {"dataset_name": "long"}],
        )
        mc.checkpointing.enabled = True
        mc.checkpointing.save_data_plane = setting != "skip_save"
        mc.checkpointing.load_replay_buffer = setting != "skip_load"
        match setting:
            case "ppo":
                mc.grpo = None
                mc.ppo = _ppo_master_config().ppo
            case "gym":
                mc.env["should_use_nemo_gym"] = True
            case "opd":
                mc.on_policy_distillation = OnPolicyDistillationConfig(enabled=True)
            case "dynamic_sampling":
                mc.grpo.use_dynamic_sampling = True
            case "sampler":
                mc.async_rl.sampler = ReadyFirstSamplerConfig()
            case "lookahead":
                mc.async_rl.sampler = InOrderSamplerConfig(max_lookahead_versions=1)
            case "epochs":
                mc.grpo.max_num_epochs = 1
            case "three_sources":
                mc.data["train"].append({"dataset_name": "extra"})
        with pytest.raises(
            ValueError, match=f"data.use_multiple_dataloader.*{message}"
        ):
            check_other(mc, entrypoint=EntryPoint.SINGLE_CONTROLLER)

    @pytest.mark.parametrize(
        ("field", "value"),
        [
            ("num_prompts_per_dataloader", None),
            ("num_prompts_per_dataloader", 0),
            ("num_prompts_per_dataloader", 3),
            ("custom_dataloader", None),
        ],
    )
    def test_multiple_dataloader_prerequisites(
        self, field: str, value: int | None
    ) -> None:
        mc = _make_master_config(
            use_multiple_dataloader=True,
            max_num_epochs=None,
            sampler_cfg=InOrderSamplerConfig(max_lookahead_versions=0),
        )
        mc.data.update(
            num_prompts_per_dataloader=2,
            custom_dataloader="my_project.data.sample_batches",
            train=[{"dataset_name": "short"}, {"dataset_name": "long"}],
        )
        if value is None:
            mc.data.pop(field)
        else:
            mc.data[field] = value

        with pytest.raises(ValueError, match=field):
            check_other_compatibility(mc, entrypoint=EntryPoint.SINGLE_CONTROLLER)

    @pytest.mark.parametrize(
        "train",
        [
            {"dataset_name": "short"},
            [],
            [{"dataset_name": "short"}],
        ],
    )
    def test_multiple_dataloader_rejects_too_few_sources(
        self,
        train: ResponseDatasetConfig | list[ResponseDatasetConfig],
    ) -> None:
        mc = _make_master_config(
            use_multiple_dataloader=True,
            max_num_epochs=None,
            sampler_cfg=InOrderSamplerConfig(max_lookahead_versions=0),
        )
        mc.data.update(
            num_prompts_per_dataloader=2,
            custom_dataloader=(
                "examples.custom_dataloader.custom_dataloader.example_custom_dataloader"
            ),
            train=train,
        )
        with pytest.raises(ValueError, match="exactly two task sources"):
            check_other_compatibility(mc, entrypoint=EntryPoint.SINGLE_CONTROLLER)

    @pytest.mark.parametrize("prompts_per_step", [2, 6])
    def test_example_custom_dataloader_rejects_wrong_batch_size(
        self, prompts_per_step: int
    ) -> None:
        mc = _make_master_config(
            use_multiple_dataloader=True,
            max_num_epochs=None,
            num_prompts_per_step=prompts_per_step,
            sampler_cfg=InOrderSamplerConfig(max_lookahead_versions=0),
        )
        mc.data.update(
            num_prompts_per_dataloader=2,
            custom_dataloader=(
                "examples.custom_dataloader.custom_dataloader.example_custom_dataloader"
            ),
            train=[{"dataset_name": "short"}, {"dataset_name": "long"}],
        )

        with pytest.raises(ValueError, match="twice data.num_prompts_per_dataloader"):
            check_other_compatibility(mc, entrypoint=EntryPoint.SINGLE_CONTROLLER)

    @pytest.mark.parametrize(
        ("callback", "prompts_per_step"),
        [
            (
                "examples.custom_dataloader.custom_dataloader.example_custom_dataloader",
                4,
            ),
            ("my_project.data.sample_batches", 6),
        ],
    )
    def test_multiple_dataloader_accepts_callback_specific_batch_size(
        self, callback: str, prompts_per_step: int
    ) -> None:
        mc = _make_master_config(
            use_multiple_dataloader=True,
            max_num_epochs=None,
            num_prompts_per_step=prompts_per_step,
            sampler_cfg=InOrderSamplerConfig(max_lookahead_versions=0),
        )
        mc.data.update(
            num_prompts_per_dataloader=2,
            custom_dataloader=callback,
            train=[{"dataset_name": "short"}, {"dataset_name": "long"}],
        )

        check_other_compatibility(mc, entrypoint=EntryPoint.SINGLE_CONTROLLER)
        check_other(mc, entrypoint=EntryPoint.SINGLE_CONTROLLER)

    @pytest.mark.parametrize(
        ("enabled", "save_data_plane", "message"),
        [
            (True, False, "data.use_multiple_dataloader.*msc://"),
            (True, True, "checkpointing.save_data_plane=true.*msc://"),
            (False, False, None),
        ],
    )
    def test_multiple_dataloader_msc_checkpoint_support(
        self, enabled: bool, save_data_plane: bool, message: str | None
    ) -> None:
        mc = _make_master_config(
            use_multiple_dataloader=True,
            max_num_epochs=None,
            sampler_cfg=InOrderSamplerConfig(max_lookahead_versions=0),
        )
        mc.data.update(
            num_prompts_per_dataloader=2,
            custom_dataloader=(
                "examples.custom_dataloader.custom_dataloader.example_custom_dataloader"
            ),
            train=[{"dataset_name": "short"}, {"dataset_name": "long"}],
        )
        mc.checkpointing.enabled = enabled
        mc.checkpointing.checkpoint_dir = "msc://profile/run"
        mc.checkpointing.save_data_plane = save_data_plane
        mc.checkpointing.load_replay_buffer = enabled
        if message is None:
            check_other(mc, entrypoint=EntryPoint.SINGLE_CONTROLLER)
        else:
            with pytest.raises(ValueError, match=message):
                check_other(mc, entrypoint=EntryPoint.SINGLE_CONTROLLER)

    @pytest.mark.parametrize(
        ("resume_case", "expected"),
        [
            ("legacy_sync", "missing: replay_buffer_metadata.pt, rollout_recovery.pt"),
            ("no_metadata", "missing: replay_buffer_metadata.pt"),
            ("no_ledger", "missing: rollout_recovery.pt"),
            ("no_replay", "checkpointing.load_replay_buffer=true"),
            ("msc", "msc:// is unsupported"),
            ("complete", None),
        ],
    )
    def test_multiple_dataloader_preflights_selected_resume_checkpoint(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        patched_factories: dict[str, Any],
        resume_case: str,
        expected: str | None,
    ) -> None:
        mc = _make_master_config(
            use_multiple_dataloader=True,
            max_num_epochs=None,
            sampler_cfg=InOrderSamplerConfig(max_lookahead_versions=0),
        )
        mc.data.update(
            num_prompts_per_dataloader=2,
            custom_dataloader=(
                "examples.custom_dataloader.custom_dataloader.example_custom_dataloader"
            ),
            train=[{"dataset_name": "short"}, {"dataset_name": "long"}],
        )
        mc.checkpointing.checkpoint_dir = str(tmp_path)
        mc.checkpointing.enabled = False
        mc.checkpointing.load_replay_buffer = resume_case != "no_replay"
        checkpoint = tmp_path / "step_3"
        (checkpoint / "policy" / "optimizer").mkdir(parents=True)
        (checkpoint / "training_info.json").write_text(json.dumps(vars(_save_state())))
        if resume_case not in {"legacy_sync", "no_metadata"}:
            (checkpoint / REPLAY_BUFFER_METADATA_FILENAME).touch()
        if resume_case not in {"legacy_sync", "no_ledger"}:
            (checkpoint / sc_setup_mod.ROLLOUT_RECOVERY_STATE_FILENAME).touch()
        if resume_case == "msc":
            checkpointer = MagicMock()
            checkpointer.get_latest_checkpoint_path.return_value = (
                "msc://profile/step_3"
            )
            checkpointer.load_training_info.return_value = vars(_save_state())
            checkpointer.get_resume_paths.return_value = (None, None)
            monkeypatch.setattr(
                sc_setup_mod, "CheckpointManager", MagicMock(return_value=checkpointer)
            )

        data_setup = patched_factories["setup_response_data"]
        if expected is None:
            data_setup.side_effect = RuntimeError("reached data setup")
            with pytest.raises(RuntimeError, match="reached data setup"):
                setup_single_controller(mc, MagicMock(pad_token_id=0))
            data_setup.assert_called_once()
        else:
            with pytest.raises(RuntimeError, match=expected):
                setup_single_controller(mc, MagicMock(pad_token_id=0))
            data_setup.assert_not_called()
        patched_factories["_build_clusters"].assert_not_called()

    @pytest.mark.parametrize("same_task", [False, True])
    def test_real_data_setup_preserves_distinct_source_tasks(
        self, monkeypatch: pytest.MonkeyPatch, same_task: bool
    ) -> None:
        task_names = ("short_task", "short_task" if same_task else "long_task")
        response_sources = [
            SimpleNamespace(
                task_name=task,
                task_spec=MagicMock(),
                processor=MagicMock(),
                dataset=list(range(size)),
            )
            for task, size in zip(task_names, (2, 6), strict=True)
        ]
        load_source = MagicMock(side_effect=response_sources)
        monkeypatch.setattr(data_utils, "load_response_dataset", load_source)
        data_config: DataConfig = {
            "use_multiple_dataloader": True,
            "num_prompts_per_dataloader": 2,
            "custom_dataloader": (
                "examples.custom_dataloader.custom_dataloader.example_custom_dataloader"
            ),
            "train": [{"dataset_name": "short"}, {"dataset_name": "long"}],
            "max_input_seq_length": 32,
            "shuffle": False,
            "num_workers": 0,
        }
        sources, _ = data_utils.setup_response_data(
            MagicMock(), data_config, load_validation=False
        )
        if same_task:
            with pytest.raises(ValueError, match="distinct task names"):
                sc_setup_mod._build_training_dataloader(
                    sources,
                    data_config,
                    num_prompts_per_step=4,
                    recovery_checkpoint_path=None,
                )
        else:
            dataloader = sc_setup_mod._build_training_dataloader(
                sources,
                data_config,
                num_prompts_per_step=4,
                recovery_checkpoint_path=None,
            )
            assert list(dataloader.dataloaders) == list(task_names)
            assert [len(child) for child in dataloader.dataloaders.values()] == [1, 3]
            for task in task_names:
                assert dataloader.dataloaders[task].dataset is sources[task]
        assert load_source.call_count == 2

    @pytest.mark.parametrize("checkpoint_enabled", [False, True])
    @pytest.mark.parametrize("validation_enabled", [False, True])
    def test_setup_builds_two_sources_with_step_budget(
        self, patched_factories, checkpoint_enabled: bool, validation_enabled: bool
    ) -> None:
        mc = _make_master_config(
            use_multiple_dataloader=True,
            max_num_steps=5,
            max_num_epochs=None,
            sampler_cfg=InOrderSamplerConfig(max_lookahead_versions=0),
        )
        mc.data.update(
            num_prompts_per_dataloader=2,
            custom_dataloader=(
                "examples.custom_dataloader.custom_dataloader.example_custom_dataloader"
            ),
            train=[{"dataset_name": "short"}, {"dataset_name": "long"}],
        )
        sources = {"short": list(range(2)), "long": list(range(6))}
        val_dataset = [42]
        val_env_handles = {"validation": MagicMock()} if validation_enabled else {}
        val_dataloader = MagicMock()
        patched_factories["setup_response_data"].return_value = (
            sources,
            val_dataset if validation_enabled else None,
            {},
            val_env_handles,
        )
        loaders = [MagicMock(__len__=lambda _: 1), MagicMock(__len__=lambda _: 3)]
        expected_datasets = [sources["short"], sources["long"]]
        if validation_enabled:
            mc.grpo.val_at_start = True
            mc.grpo.val_batch_size = 1
            loaders.append(val_dataloader)
            expected_datasets.append(val_dataset)
        patched_factories["StatefulDataLoader"].side_effect = loaders

        mc.checkpointing.enabled = checkpoint_enabled
        mc.checkpointing.load_replay_buffer = checkpoint_enabled
        mc.checkpointing.save_data_plane = checkpoint_enabled

        check_other(mc, entrypoint=EntryPoint.SINGLE_CONTROLLER)
        actor_args, _ = setup_single_controller(mc, MagicMock(pad_token_id=0))

        assert isinstance(actor_args.dataloader, sc_setup_mod.MultipleDataloaderWrapper)
        assert list(actor_args.dataloader.dataloaders) == ["short", "long"]
        assert [
            call.args[0]
            for call in patched_factories["StatefulDataLoader"].call_args_list
        ] == expected_datasets
        expected_val_dataloader = val_dataloader if validation_enabled else None
        assert actor_args.val_dataloader is expected_val_dataloader
        assert actor_args.val_env_handles == val_env_handles
        assert mc.grpo.max_num_steps == 5

    @pytest.mark.parametrize(
        (
            "opd_enabled",
            "teacher_enabled",
            "adv_name",
            "use_nemo_gym",
            "match",
        ),
        [
            (
                False,
                False,
                "opd",
                True,
                "requires on_policy_distillation.enabled=true",
            ),
            (
                True,
                True,
                "grpo",
                True,
                "requires grpo.adv_estimator.name='opd'",
            ),
            (True, False, "opd", True, "non_colocated_teachers.enabled=true"),
            (True, True, "opd", False, "requires env.should_use_nemo_gym=true"),
        ],
    )
    def test_rejects_invalid_mopd_config(
        self,
        opd_enabled: bool,
        teacher_enabled: bool,
        adv_name: str,
        use_nemo_gym: bool,
        match: str,
    ):
        mc = _make_master_config()
        mc.env["should_use_nemo_gym"] = use_nemo_gym
        mc.grpo.adv_estimator = AdvEstimatorConfig(name=adv_name)
        mc.on_policy_distillation = OnPolicyDistillationConfig(
            enabled=opd_enabled,
            teacher_model_by_agent_name={"teacher": "/ckpt/teacher"},
            non_colocated_teachers={"enabled": teacher_enabled},
        )

        with pytest.raises(ValueError, match=match):
            check_common(mc, entrypoint=EntryPoint.SINGLE_CONTROLLER)
            check_single_controller_compatibility(mc)
            check_single_controller(mc)

    def test_mopd_global_baseline_requires_one_streaming_chunk_per_step(
        self, patched_factories
    ):
        mc = _make_master_config(env={"should_use_nemo_gym": True})
        mc.grpo.adv_estimator = AdvEstimatorConfig(
            name="opd", subtract_global_baseline=True
        )
        mc.on_policy_distillation = OnPolicyDistillationConfig(
            enabled=True,
            teacher_model_by_agent_name={"teacher": "/ckpt/teacher"},
            default_teacher_alias="teacher",
            non_colocated_teachers={"enabled": True},
        )
        # One chunk per step: the estimator's batch is the whole step.
        validate_single_controller_config(mc)

        mc.async_rl.min_groups_for_streaming_train = mc.grpo.num_prompts_per_step // 2
        with pytest.raises(ValueError, match="subtract_global_baseline"):
            setup_single_controller(mc, MagicMock(pad_token_id=0))

        patched_factories["_build_clusters"].assert_not_called()

        # Only the global baseline needs the whole step; plain MOPD may stream.
        mc.grpo.adv_estimator = AdvEstimatorConfig(name="opd")
        validate_single_controller_config(mc)

    def test_mopd_reserves_before_models_and_initializes_teacher_last(
        self, patched_factories, monkeypatch
    ):
        mc = _make_master_config(env={"should_use_nemo_gym": True})
        mc.cluster = ClusterConfig(num_nodes=3, gpus_per_node=8)
        mc.policy["generation"]["vllm_cfg"] = {
            "async_engine": True,
            "expose_http_server": True,
        }
        mc.policy["generation"].update(
            {"stop_strings": None, "stop_token_ids": None, "top_k": None}
        )
        mc.grpo.adv_estimator = AdvEstimatorConfig(name="opd")
        mc.on_policy_distillation = OnPolicyDistillationConfig(
            enabled=True,
            teacher_model_by_agent_name={"teacher": "/ckpt/teacher"},
            default_teacher_alias="teacher",
            non_colocated_teachers={"enabled": True},
        )
        events = []
        teacher_cluster = MagicMock(name="teacher_cluster")
        teacher_group = MagicMock(name="teacher_group")

        def reserve_teachers(*args, **kwargs):
            del args, kwargs
            events.append("reserve_teacher")
            return {"teacher": teacher_cluster}

        original_build_generation = patched_factories["_build_generation"].return_value

        def build_generation(*args, **kwargs):
            del args, kwargs
            events.append("build_generation")
            return original_build_generation

        def create_teachers(*args, **kwargs):
            del args, kwargs
            events.append("create_teacher")
            return {"teacher": teacher_group}, {"teacher": "teacher"}

        patched_factories["_build_generation"].side_effect = build_generation
        monkeypatch.setattr(
            sc_setup_mod.opd_module,
            "reserve_teacher_clusters",
            reserve_teachers,
        )
        monkeypatch.setattr(
            sc_setup_mod.opd_module,
            "create_teacher_worker_groups",
            create_teachers,
        )
        patched_factories["setup_response_data"].return_value = (list(range(8)), None)
        monkeypatch.setattr(
            sc_setup_mod,
            "_spinup_gym",
            lambda **_kwargs: (MagicMock(name="nemo_gym_actor"), 0.0),
        )

        actor_args, timings = setup_single_controller(mc, MagicMock(pad_token_id=17))

        assert events == ["reserve_teacher", "build_generation", "create_teacher"]
        assert actor_args.teacher_worker_groups == {"teacher": teacher_group}
        assert actor_args.alias_to_group_alias == {"teacher": "teacher"}
        teacher_group.setup_data_plane.assert_called_once_with(mc.data_plane)
        assert timings.teacher_reservation_time_s is not None
        assert timings.teacher_model_init_time_s is not None

    @pytest.mark.parametrize(
        ("backend", "megatron_enabled"), [("megatron", True), ("vllm", False)]
    )
    def test_rejects_unsupported_deferred_routes(self, backend, megatron_enabled):
        mc = _make_master_config(backend=backend, megatron_enabled=megatron_enabled)
        mc.token_capture.enabled = True
        mc.token_capture.defer_routed_experts_to_policy = True
        mc.policy["router_replay"] = {"enabled": True}
        with pytest.raises(ValueError, match="defer_routed_experts_to_policy"):
            check_single_controller(mc)

    def test_sglang_generation_requires_non_gym_rollouts(self):
        mc = _make_master_config(backend="sglang")
        check_generation(mc, entrypoint=EntryPoint.SINGLE_CONTROLLER)

        mc.env["should_use_nemo_gym"] = True
        with pytest.raises(
            ValueError, match="sglang generation.*SingleController with NeMo Gym"
        ):
            check_generation(mc, entrypoint=EntryPoint.SINGLE_CONTROLLER)

    @pytest.mark.parametrize("backend", ["vllm", "trtllm"])
    def test_nemo_gym_accepts_top_k_for_supported_backends(self, backend):
        if backend == "trtllm":
            mc = _trtllm_sc_config()
        else:
            mc = _make_master_config(env={"should_use_nemo_gym": True})
        mc.policy["generation"]["top_k"] = 20
        check_generation(mc, entrypoint=EntryPoint.SINGLE_CONTROLLER)

    @pytest.mark.parametrize("top_k", [20, -1])
    def test_megatron_top_k_requires_native_rollouts(self, top_k):
        mc = _make_master_config(backend="megatron", megatron_enabled=True)
        mc.policy["generation"]["top_k"] = top_k
        check_generation(mc, entrypoint=EntryPoint.SINGLE_CONTROLLER)

        mc.env["should_use_nemo_gym"] = True
        with pytest.raises(ValueError, match="policy.generation.top_k"):
            check_generation(mc, entrypoint=EntryPoint.SINGLE_CONTROLLER)

        mc.policy["generation"]["top_k"] = None
        check_generation(mc, entrypoint=EntryPoint.SINGLE_CONTROLLER)

    @pytest.mark.parametrize("section", ["grpo", "ppo"])
    def test_nemo_gym_requires_one_rollout_turn(self, section):
        mc = _make_master_config(megatron_enabled=True)
        if section == "ppo":
            mc = _forest_ppo_config(mc)
        algo = getattr(mc, section)
        algo.max_rollout_turns = 2
        check_other_compatibility(mc, entrypoint=EntryPoint.SINGLE_CONTROLLER)

        mc.env["should_use_nemo_gym"] = True
        with pytest.raises(ValueError, match=rf"{section}\.max_rollout_turns=1"):
            check_other_compatibility(mc, entrypoint=EntryPoint.SINGLE_CONTROLLER)

        algo.max_rollout_turns = 1
        check_other_compatibility(mc, entrypoint=EntryPoint.SINGLE_CONTROLLER)

    def test_streaming_minimum_exceeds_step_size(self):
        mc = _make_master_config()
        mc.async_rl.min_groups_for_streaming_train = mc.grpo.num_prompts_per_step + 1
        with pytest.raises(
            ValueError, match="must be >= async_rl.min_groups_for_streaming_train"
        ):
            check_single_controller_compatibility(mc)

    def test_policy_batch_size_must_match_step_size(self):
        mc = _make_master_config()
        mc.policy["train_global_batch_size"] = 7
        with pytest.raises(
            ValueError, match="must equal policy.train_global_batch_size"
        ):
            check_single_controller_compatibility(mc)

    def test_buffer_must_fit_sampler_window(self):
        mc = _make_master_config()
        mc.async_rl.max_buffered_rollouts = 7
        with pytest.raises(ValueError, match="required capacity"):
            check_single_controller_compatibility(mc)

    def test_colocated_megatron_requires_full_step(self):
        mc = _make_master_config(
            colocated=True, backend="megatron", megatron_enabled=True
        )
        mc.async_rl.min_groups_for_streaming_train = mc.grpo.num_prompts_per_step - 1
        with pytest.raises(ValueError, match="min_groups_for_streaming_train"):
            check_generation_compatibility(mc, entrypoint=EntryPoint.SINGLE_CONTROLLER)

    @pytest.mark.parametrize(
        ("invalid_case", "match"),
        [
            ("megatron_automodel_trainer", "megatron_cfg.enabled"),
            ("megatron_recompute_mismatch", "kv_cache_management_mode"),
            ("megatron_fleet_health", "generation_fleet_health"),
            (
                "megatron_routes_without_capture",
                "router replay requires token_capture.enabled",
            ),
            (
                "deferred_routes_without_capture",
                "defer_routed_experts_to_policy requires",
            ),
            (
                "prefix_writers_without_prefix_recovery",
                "prefix_writers > 1 applies only",
            ),
            (
                "prefix_writers_on_local_data_plane",
                "prefix_writers > 1 applies only.*data_plane.impl='local'",
            ),
            (
                "prompt_group_recovery_without_capture",
                "non-default rollout_recovery policies require",
            ),
            (
                "recovery_override_without_capture",
                "non-default rollout_recovery policies require",
            ),
            (
                "legacy_agent_recovery_override_without_capture",
                "non-default rollout_recovery policies require",
            ),
        ],
    )
    def test_invalid_single_controller_config(
        self,
        invalid_case: str,
        match: str,
    ):
        if invalid_case == "deferred_routes_without_capture":
            mc = _make_master_config()
            mc.token_capture.defer_routed_experts_to_policy = True
        elif invalid_case == "prefix_writers_without_prefix_recovery":
            mc = _make_master_config()
            mc.rollout_recovery.prefix_writers = 2
        elif invalid_case == "prefix_writers_on_local_data_plane":
            mc = _make_master_config(env={"should_use_nemo_gym": True})
            mc.policy["generation"]["vllm_cfg"] = {
                "async_engine": True,
                "expose_http_server": True,
            }
            mc.token_capture.enabled = True
            mc.rollout_recovery.target_level = RecoveryTargetLevel.PREFIX
            mc.rollout_checkpointing = RolloutCheckpointConfig(
                snapshot_attempt_interval_s=1.0
            )
            mc.data_plane["impl"] = "local"
            mc.rollout_recovery.prefix_writers = 2
        elif invalid_case == "megatron_automodel_trainer":
            mc = _make_master_config(
                colocated=False, backend="megatron", megatron_enabled=False
            )
        elif invalid_case == "megatron_recompute_mismatch":
            # The opt-out disagrees with the fixture's default recompute mode.
            mc = _make_master_config(
                colocated=False, backend="megatron", megatron_enabled=True
            )
            mc.async_rl.recompute_kv_cache_after_weight_updates = False
        elif invalid_case == "megatron_fleet_health":
            mc = _make_master_config(
                colocated=False, backend="megatron", megatron_enabled=True
            )
            mc.async_rl.generation_fleet_health.enabled = True
        elif invalid_case == "megatron_routes_without_capture":
            mc = _make_master_config(
                colocated=False, backend="megatron", megatron_enabled=True
            )
            mc.policy["router_replay"] = {"enabled": True}
        elif invalid_case == "prompt_group_recovery_without_capture":
            mc = _make_master_config()
            mc.rollout_recovery.target_level = RecoveryTargetLevel.PROMPT_GROUP
        elif invalid_case == "recovery_override_without_capture":
            mc = _make_master_config()
            mc.rollout_recovery.task_source_target_level_overrides = {
                "genrm": RecoveryTargetLevel.PROMPT_GROUP
            }
        elif invalid_case == "legacy_agent_recovery_override_without_capture":
            mc = _make_master_config()
            mc.rollout_recovery.agent_target_level_overrides = {
                "genrm_agent": RecoveryTargetLevel.PROMPT_GROUP
            }
        else:  # pragma: no cover
            raise AssertionError(f"unknown test case {invalid_case}")

        with pytest.raises(ValueError, match=match):
            check_other_compatibility(mc, entrypoint=EntryPoint.SINGLE_CONTROLLER)
            check_single_controller_compatibility(mc)
            check_generation_compatibility(mc, entrypoint=EntryPoint.SINGLE_CONTROLLER)
            check_generation(mc, entrypoint=EntryPoint.SINGLE_CONTROLLER)

    @pytest.mark.parametrize(
        ("loss_overrides", "match"),
        [
            (
                {"use_importance_sampling_correction": False},
                "use_importance_sampling_correction=true",
            ),
        ],
        ids=["no_is_correction"],
    )
    def test_ready_first_sampler_rejects_incompatible_loss_config(
        self,
        loss_overrides: dict,
        match: str,
    ):
        mc = _make_master_config(
            sampler_cfg=ReadyFirstSamplerConfig(max_staleness_versions=1),
            loss_cfg=ClippedPGLossConfig(**loss_overrides),
        )

        with pytest.raises(ValueError, match=match):
            check_single_controller_compatibility(mc)

    def test_ready_first_sampler_accepts_forced_ratio_for_grpo(self):
        # GRPO takes one optimizer step per RL step, so the ratio is 1 anyway.
        mc = _make_master_config(
            sampler_cfg=ReadyFirstSamplerConfig(max_staleness_versions=1),
            loss_cfg=ClippedPGLossConfig(
                use_importance_sampling_correction=True,
                force_on_policy_ratio=True,
            ),
        )

        check_single_controller_compatibility(mc)

    def test_returns_actor_args(self, patched_factories):
        mc = _make_master_config()
        tokenizer = MagicMock(pad_token_id=0)

        actor_args, _ = setup_single_controller(mc, tokenizer)

        assert isinstance(actor_args, SingleControllerActorArgs)
        assert actor_args.gen_handle is patched_factories["fake_gen"]
        assert actor_args.trainer_handle is patched_factories["fake_policy"]
        assert actor_args.env_handles is patched_factories["env_handles"]
        assert (
            actor_args.dp_client
            is patched_factories["build_data_plane_client"].return_value
        )
        assert actor_args.dataloader is patched_factories["dataloader"]
        assert actor_args.weight_synchronizer is (
            patched_factories["create_weight_synchronizer"].return_value
        )
        # Refit depends on init_communicator running exactly once at setup time.
        actor_args.weight_synchronizer.init_communicator.assert_called_once()
        assert actor_args.advantage_estimator is (
            patched_factories["_create_advantage_estimator"].return_value
        )
        assert actor_args.loss_fn is patched_factories["ClippedPGLossFn"].return_value
        # tq_buffer + rollout_manager are constructed inline (not mocked).
        assert actor_args.tq_buffer is not None
        assert actor_args.rollout_manager is not None
        # rollout_manager binds the same tq_buffer for the writer + sampler.
        assert actor_args.rollout_manager._tq_buffer is actor_args.tq_buffer
        # tq_buffer wires the dp_client + default partition.
        assert actor_args.tq_buffer._dp_client is actor_args.dp_client
        assert actor_args.partition_id == "rollout_data"
        assert actor_args.tq_buffer._partition_id == "rollout_data"
        assert actor_args.tq_buffer._require_routed_experts is False
        assert actor_args.finalizer_actors == []
        actor_args.dp_client.register_partition.assert_called_once()
        warmup = actor_args.dp_client.register_partition.call_args.kwargs
        assert warmup["partition_id"] == "rollout_data"
        assert set(SC_ROLLOUT_SCHEMA_FIELDS) <= set(warmup["fields"])
        assert "teacher_reference_logprobs" in warmup["fields"]
        assert warmup["num_samples"] == 16
        assert warmup["grpo_group_size"] == 2

    def test_reserves_topology_constrained_training_before_builds(
        self, patched_factories
    ):
        mc = _make_master_config(colocated=False)
        mc.cluster = ClusterConfig(num_nodes=2, gpus_per_node=8, segment_size=1)
        mc.policy["generation"]["colocated"]["resources"] = {
            "gpus_per_node": 4,
            "num_nodes": 1,
        }
        train_cluster = patched_factories["_build_clusters"].return_value[0]
        events = []
        train_cluster.get_placement_groups.side_effect = lambda: events.append(
            "reserve_train"
        )
        original_build = patched_factories["_build_generation"].return_value

        def build_generation(*args, **kwargs):
            del args, kwargs
            events.append("build_generation")
            return original_build

        patched_factories["_build_generation"].side_effect = build_generation

        setup_single_controller(mc, MagicMock(pad_token_id=0))

        assert events[0] == "reserve_train"
        train_cluster.get_placement_groups.assert_called_once_with()

    def test_effort_levels_reach_the_rollout_manager(self, patched_factories):
        """env.nemo_gym.effort_levels is resolved into RolloutManager's kwarg.

        Asserted on the constructor rather than on ``_impl``: only the NeMo-Gym impl
        keeps the config, while the native impl absorbs it via ``**kwargs``.
        """
        mc = _make_master_config(
            env={
                "nemo_gym": {
                    "effort_levels": {
                        "low_weight": 1.0,
                        "low_penalty": 2.0,
                        "low_ub": 500,
                        "low_string": "<budget>",
                    }
                }
            }
        )

        with patch.object(sc_setup_mod, "RolloutManager") as mock_rollout_manager:
            setup_single_controller(mc, MagicMock(pad_token_id=0))

        _, call_kwargs = mock_rollout_manager.call_args
        assert call_kwargs["effort_config"] == EffortLevelsConfig(
            low_weight=1.0, low_penalty=2.0, low_ub=500, low_string="<budget>"
        )

    def test_mask_sample_rules_reach_the_rollout_manager(self, patched_factories):
        """env.mask_sample_rules is parsed into RolloutManager's kwarg."""
        mc = _make_master_config(
            env={
                "mask_sample_rules": [
                    {"field": "evaluation_completed", "equals": False}
                ]
            }
        )

        mc.policy["generation"]["model_name"] = "test-model"
        patched_factories["setup_response_data"].return_value = (
            list(range(8)),
            None,
        )

        with (
            patch.object(sc_setup_mod, "should_use_nemo_gym", return_value=True),
            patch.object(
                sc_setup_mod, "build_nemo_gym_actors", return_value=MagicMock()
            ),
            patch.object(sc_setup_mod, "RolloutManager") as mock_rollout_manager,
        ):
            setup_single_controller(mc, MagicMock(pad_token_id=0))

        _, call_kwargs = mock_rollout_manager.call_args
        assert call_kwargs["mask_sample_rules"] == (
            MaskSampleRule(
                name="evaluation_completed",
                field="evaluation_completed",
                equals=False,
            ),
        )

    @pytest.mark.parametrize("policy", ["exclude_infra", "include", "exclude"])
    def test_policy_failure_kinds_reach_both_payload_paths(
        self, policy: str, patched_factories
    ):
        """grpo.masked_reward_policy=exclude_infra hands grpo.policy_failure_kinds
        to the native commit path (TQReplayBuffer) and to token-capture
        finalization (RolloutManager); the other policies hand them None."""
        mc = _make_master_config()
        mc.grpo.masked_reward_policy = policy

        with (
            patch.object(sc_setup_mod, "TQReplayBuffer") as tq_buffer,
            patch.object(sc_setup_mod, "RolloutManager") as rollout_manager,
        ):
            setup_single_controller(mc, MagicMock(pad_token_id=0))

        expected = (
            frozenset(mc.grpo.policy_failure_kinds)
            if policy == "exclude_infra"
            else None
        )
        assert tq_buffer.call_args.kwargs["policy_failure_kinds"] == expected
        assert rollout_manager.call_args.kwargs["policy_failure_kinds"] == expected

    @pytest.mark.parametrize(
        ("wandb_enabled", "table_flag", "expected"),
        [(False, True, False), (True, False, False), (True, True, True)],
    )
    def test_full_result_table_gate_reaches_the_rollout_manager(
        self,
        wandb_enabled: bool,
        table_flag: bool,
        expected: bool,
        patched_factories,
    ):
        mc = _make_master_config()
        mc.logger = LoggerConfig.model_construct(
            wandb_enabled=wandb_enabled,
            wandb=WandbConfig.model_construct(
                log_nemo_gym_full_result_tables=table_flag
            ),
        )

        with patch.object(sc_setup_mod, "RolloutManager") as mock_rollout_manager:
            setup_single_controller(mc, MagicMock(pad_token_id=0))

        _, call_kwargs = mock_rollout_manager.call_args
        assert call_kwargs["log_full_result_tables"] is expected

    @pytest.mark.parametrize(
        "env",
        [
            pytest.param({}, id="no_nemo_gym_section"),
            pytest.param({"nemo_gym": {}}, id="no_effort_levels_key"),
        ],
    )
    def test_rollout_manager_gets_no_effort_config_when_unset(
        self, env: dict, patched_factories
    ):
        """Shaping stays off unless env.nemo_gym.effort_levels is configured."""
        mc = _make_master_config(env=env)

        with patch.object(sc_setup_mod, "RolloutManager") as mock_rollout_manager:
            setup_single_controller(mc, MagicMock(pad_token_id=0))

        _, call_kwargs = mock_rollout_manager.call_args
        assert call_kwargs["effort_config"] is None

    def test_router_replay_requires_routes_in_tq_buffer(self, patched_factories):
        mc = _make_master_config()
        mc.policy["router_replay"] = {"enabled": True}

        actor_args, _ = setup_single_controller(mc, MagicMock(pad_token_id=0))

        assert actor_args.tq_buffer._require_routed_experts is True

    def test_single_source_setup_allows_omitted_multiple_dataloader(
        self, patched_factories: dict[str, Any]
    ) -> None:
        config = _make_master_config()
        config.data.pop("use_multiple_dataloader")

        check_other(config, entrypoint=EntryPoint.SINGLE_CONTROLLER)
        actor_args, _ = setup_single_controller(config, MagicMock(pad_token_id=0))

        loader = patched_factories["StatefulDataLoader"]
        loader.assert_called_once()
        assert loader.call_args.kwargs["batch_size"] == config.grpo.num_prompts_per_step
        assert actor_args.dataloader is patched_factories["dataloader"]

    def test_env_handles_sourced_from_setup_response_data(self, patched_factories):
        """setup_response_data receives master_config.env and supplies env handles."""
        math_env_cfg = {"some": "value"}
        mc = _make_master_config(env={"math": math_env_cfg})
        tokenizer = MagicMock(pad_token_id=0)

        actor_args, _ = setup_single_controller(mc, tokenizer)

        call_args, call_kwargs = patched_factories["setup_response_data"].call_args
        assert call_args[0] is tokenizer
        assert call_kwargs["env_configs"] == {"math": math_env_cfg}
        assert call_kwargs["is_vlm"] is False
        assert actor_args.env_handles is patched_factories["env_handles"]

    def test_vlm_processor_used_for_data_and_environment_setup(self, patched_factories):
        mc = _make_master_config(env={"clevr-cogent": {"some": "value"}})
        tokenizer = MagicMock(pad_token_id=0)
        processor = MagicMock(tokenizer=tokenizer)
        processor.model_input_names = ["input_ids", "pixel_values", "image_grid_thw"]

        actor_args, _ = setup_single_controller(mc, tokenizer, processor=processor)

        call_args, call_kwargs = patched_factories["setup_response_data"].call_args
        assert call_args[0] is processor
        assert call_kwargs["env_configs"] == {"clevr-cogent": {"some": "value"}}
        assert call_kwargs["is_vlm"] is True
        warmup_fields = actor_args.dp_client.register_partition.call_args.kwargs[
            "fields"
        ]
        assert WIRE_MULTIMODAL_FIELDS <= set(warmup_fields)

    def test_weight_sync_factory_args(self, patched_factories):
        """create_weight_synchronizer receives policy / generation / topology."""
        mc = _make_master_config(colocated=False, backend="vllm")
        mc.async_rl.generation_fleet_health.refit_timeout_s = 42.0
        tokenizer = MagicMock(pad_token_id=0)

        setup_single_controller(mc, tokenizer)

        _, factory_kwargs = patched_factories["create_weight_synchronizer"].call_args
        assert factory_kwargs["policy"] is patched_factories["fake_policy"]
        assert factory_kwargs["generation"] is patched_factories["fake_gen"]
        assert factory_kwargs["generation_backend"] == "vllm"
        assert factory_kwargs["colocated"] is False
        assert factory_kwargs["refit_timeout_s"] == 42.0
        assert (
            patched_factories["fake_gen"].weight_synchronizer
            is patched_factories["create_weight_synchronizer"].return_value
        )

    def test_custom_partition_id(self, patched_factories):
        mc = _make_master_config()
        tokenizer = MagicMock(pad_token_id=7)

        actor_args, _ = setup_single_controller(
            mc, tokenizer, partition_id="custom_partition"
        )

        assert actor_args.partition_id == "custom_partition"
        assert actor_args.tq_buffer._partition_id == "custom_partition"
        assert actor_args.tq_buffer._pad_value_dict == {
            "token_ids": 7,
            "input_ids": 7,
        }

    def test_max_num_steps_capped_by_self(self, patched_factories):
        """grpo.max_num_steps stays put when smaller than max_num_epochs * len(dl)."""
        mc = _make_master_config(
            megatron_enabled=False,
            max_num_steps=2,
            max_num_epochs=1,
        )
        # patched dataloader has len() == 4, so the min picks max_num_steps.
        setup_single_controller(mc, MagicMock(pad_token_id=0))

        assert mc.grpo.max_num_steps == 2

    def test_max_num_steps_capped_by_dataloader_epochs(self, patched_factories):
        """grpo.max_num_steps drops to max_num_epochs * len(dataloader) when smaller."""
        mc = _make_master_config(
            megatron_enabled=False,
            max_num_steps=1000,
            max_num_epochs=2,
        )
        # patched dataloader has len() == 4 → 2 * 4 = 8 < 1000.
        setup_single_controller(mc, MagicMock(pad_token_id=0))

        assert mc.grpo.max_num_steps == 8

    def test_megatron_train_iters_capped_by_max_num_steps(self, patched_factories):
        """train_iters = min(max_num_steps, max_num_epochs * len(dataloader))."""
        mc = _make_master_config(
            megatron_enabled=True,
            max_num_steps=2,
            max_num_epochs=1,
        )
        # patched dataloader has len() == 4, so the min picks max_num_steps.
        setup_single_controller(mc, MagicMock(pad_token_id=0))

        assert mc.policy["megatron_cfg"]["train_iters"] == 2

    def test_megatron_train_iters_capped_by_dataloader_epochs(self, patched_factories):
        """train_iters drops to max_num_epochs * len(dataloader) when smaller."""
        mc = _make_master_config(
            megatron_enabled=True,
            max_num_steps=1000,
            max_num_epochs=2,
        )
        # patched dataloader has len() == 4 → 2 * 4 = 8 < 1000.
        setup_single_controller(mc, MagicMock(pad_token_id=0))

        assert mc.policy["megatron_cfg"]["train_iters"] == 8

    def test_megatron_train_iters_with_unbounded_epochs(self, patched_factories):
        """None max_num_epochs leaves max_num_steps as the Megatron limit."""
        mc = _make_master_config(
            megatron_enabled=True,
            max_num_steps=100,
            max_num_epochs=None,
        )
        setup_single_controller(mc, MagicMock(pad_token_id=0))

        assert mc.grpo.max_num_steps == 100
        assert mc.policy["megatron_cfg"]["train_iters"] == 100

    def test_megatron_train_iters_not_set_when_disabled(self, patched_factories):
        mc = _make_master_config(megatron_enabled=False)
        setup_single_controller(mc, MagicMock(pad_token_id=0))

        assert "train_iters" not in mc.policy.get("megatron_cfg", {})

    def test_megatron_train_iters_helper_reads_without_writing(self):
        """The trainer thread reads the config while this runs, so it must not write it."""
        mc = _make_master_config(megatron_enabled=True, max_num_steps=7)
        assert sc_setup_mod._megatron_train_iters(mc) == (7, None)
        assert "train_iters" not in mc.policy["megatron_cfg"]

        mc = _make_master_config(megatron_enabled=False, max_num_steps=7)
        assert sc_setup_mod._megatron_train_iters(mc) == (None, None)

    @staticmethod
    def _gym_vllm_config(**kwargs: Any) -> MasterConfig:
        """NeMo-Gym + vLLM + non-colocated: the path that overlaps the dataset load."""
        mc = _make_master_config(backend="vllm", **kwargs)
        mc.policy["generation"].update(
            {
                "model_name": "test-model",
                "stop_strings": None,
                "stop_token_ids": None,
                "top_k": None,
            }
        )
        return mc

    @staticmethod
    @contextlib.contextmanager
    def _gym_patches(gym_shards: Any = None):
        with (
            patch.object(sc_setup_mod, "should_use_nemo_gym", return_value=True),
            patch.object(
                sc_setup_mod,
                "build_nemo_gym_actors",
                return_value=gym_shards if gym_shards is not None else MagicMock(),
            ),
            patch.object(sc_setup_mod, "validate_dataset_agent_coverage"),
            patch.object(sc_setup_mod, "router_replay_enabled", return_value=False),
        ):
            yield

    def test_gym_vllm_starts_communicator_before_gym_finishes(self, patched_factories):
        """The refit communicator needs only the trainer and generation, so it starts
        when both return, not after Gym: Gym's build waits here for the communicator,
        which a start after Gym could never satisfy."""
        mc = self._gym_vllm_config()
        patched_factories["setup_response_data"].return_value = (list(range(8)), None)
        communicator_started = threading.Event()
        weight_sync = patched_factories["create_weight_synchronizer"].return_value
        weight_sync.init_communicator.side_effect = communicator_started.set

        def _build_gym(*args: Any, **kwargs: Any) -> Any:
            assert communicator_started.wait(timeout=30), (
                "the communicator did not start while Gym was still building"
            )
            return MagicMock(name="nemo_gym_shards")

        with (
            patch.object(sc_setup_mod, "should_use_nemo_gym", return_value=True),
            patch.object(sc_setup_mod, "build_nemo_gym_actors", side_effect=_build_gym),
            patch.object(sc_setup_mod, "validate_dataset_agent_coverage"),
            patch.object(sc_setup_mod, "router_replay_enabled", return_value=False),
        ):
            actor_args, _ = setup_single_controller(mc, MagicMock(pad_token_id=0))

        weight_sync.init_communicator.assert_called_once_with()
        assert actor_args.weight_synchronizer is weight_sync

    def test_gym_vllm_loads_dataset_while_trainer_builds(self, patched_factories):
        """The dataset load waits for the trainer build to start; in the old order
        (load first, then build) it would time out."""
        mc = self._gym_vllm_config()
        trainer_started = threading.Event()
        fake_policy = patched_factories["fake_policy"]

        def _build_trainer(*args: Any, **kwargs: Any) -> tuple[Any, float]:
            trainer_started.set()
            return fake_policy, 0.0

        def _setup_response_data(*args: Any, **kwargs: Any) -> tuple[list[int], None]:
            assert trainer_started.wait(timeout=30), (
                "dataset loaded before the trainer build started"
            )
            return list(range(8)), None

        patched_factories["_build_trainer"].side_effect = _build_trainer
        patched_factories["setup_response_data"].side_effect = _setup_response_data

        # Longer than the load's 30 s wait below: a trainer with no Megatron
        # train_iters must not wait for the dataset at all.
        with (
            self._gym_patches(),
            patch.object(sc_setup_mod, "_TRAINER_BUILD_DATASET_WAIT_S", 60.0),
        ):
            actor_args, _ = setup_single_controller(mc, MagicMock(pad_token_id=0))

        assert actor_args.dataloader is patched_factories["dataloader"]
        assert patched_factories["_build_trainer"].call_count == 1

    def test_native_path_loads_dataset_before_building(self, patched_factories):
        """Outside NeMo-Gym + vLLM + non-colocated, the original order is kept."""
        mc = _make_master_config(megatron_enabled=True)
        trainer_started_before_load: list[bool] = []
        trainer_started = threading.Event()
        fake_policy = patched_factories["fake_policy"]
        fake_return = patched_factories["setup_response_data"].return_value

        def _build_trainer(*args: Any, **kwargs: Any) -> tuple[Any, float]:
            trainer_started.set()
            return fake_policy, 0.0

        def _setup_response_data(*args: Any, **kwargs: Any) -> Any:
            trainer_started_before_load.append(trainer_started.is_set())
            return fake_return

        patched_factories["_build_trainer"].side_effect = _build_trainer
        patched_factories["setup_response_data"].side_effect = _setup_response_data

        setup_single_controller(mc, MagicMock(pad_token_id=0))

        assert trainer_started_before_load == [False]

    def test_gym_vllm_keeps_speculative_trainer_when_clamp_does_not_bind(
        self, patched_factories
    ):
        mc = self._gym_vllm_config(
            megatron_enabled=True, max_num_steps=2, max_num_epochs=1
        )
        patched_factories["setup_response_data"].return_value = (list(range(8)), None)
        train_iters_at_build: list[int] = []
        fake_policy = patched_factories["fake_policy"]

        def _build_trainer(*args: Any, **kwargs: Any) -> tuple[Any, float]:
            train_iters_at_build.append(mc.policy["megatron_cfg"]["train_iters"])
            return fake_policy, 0.0

        patched_factories["_build_trainer"].side_effect = _build_trainer

        with self._gym_patches():
            setup_single_controller(mc, MagicMock(pad_token_id=0))

        # patched dataloader has len() == 4, so 2 steps fit: no rebuild.
        assert train_iters_at_build == [2]
        fake_policy.shutdown.assert_not_called()
        assert mc.policy["megatron_cfg"]["train_iters"] == 2

    def test_gym_vllm_rebuilds_trainer_when_a_slow_load_shows_the_clamp_binds(
        self, patched_factories, capsys
    ):
        """The dataset outlasts the trainer's wait and the data holds fewer steps than
        asked for: the speculative trainer is replaced."""
        mc = self._gym_vllm_config(
            megatron_enabled=True, max_num_steps=1000, max_num_epochs=2
        )
        train_iters_at_build: list[int] = []
        stale_policy = MagicMock(name="stale_policy")
        stale_policy.sharding_annotations.get_axis_size.return_value = 1
        final_policy = patched_factories["fake_policy"]
        policies = iter([stale_policy, final_policy])
        trainer_started = threading.Event()

        def _build_trainer(*args: Any, **kwargs: Any) -> tuple[Any, float]:
            train_iters_at_build.append(mc.policy["megatron_cfg"]["train_iters"])
            trainer_started.set()
            return next(policies), 0.0

        def _setup_response_data(*args: Any, **kwargs: Any) -> tuple[list[int], None]:
            # Slow: not done until the speculative trainer has started.
            assert trainer_started.wait(timeout=30)
            return list(range(8)), None

        patched_factories["_build_trainer"].side_effect = _build_trainer
        patched_factories["setup_response_data"].side_effect = _setup_response_data

        with (
            self._gym_patches(),
            patch.object(sc_setup_mod, "_TRAINER_BUILD_DATASET_WAIT_S", 0.0),
        ):
            setup_single_controller(mc, MagicMock(pad_token_id=0))

        # patched dataloader has len() == 4 → 2 * 4 = 8 < 1000.
        assert train_iters_at_build == [1000, 8]
        stale_policy.shutdown.assert_called_once()
        final_policy.shutdown.assert_not_called()
        assert mc.grpo.max_num_steps == 8
        assert mc.policy["megatron_cfg"]["train_iters"] == 8
        assert "Rebuilding the trainer" in capsys.readouterr().out

    def test_gym_vllm_builds_trainer_once_when_the_dataset_arrives_in_time(
        self, patched_factories, capsys
    ):
        """More steps than the data holds, but the dataset is ready within the
        trainer's wait: the trainer is built once, for the clamped count."""
        mc = self._gym_vllm_config(
            megatron_enabled=True, max_num_steps=1000, max_num_epochs=2
        )
        patched_factories["setup_response_data"].return_value = (list(range(8)), None)
        train_iters_at_build: list[int] = []
        fake_policy = patched_factories["fake_policy"]

        def _build_trainer(*args: Any, **kwargs: Any) -> tuple[Any, float]:
            train_iters_at_build.append(mc.policy["megatron_cfg"]["train_iters"])
            return fake_policy, 0.0

        patched_factories["_build_trainer"].side_effect = _build_trainer

        with self._gym_patches():
            setup_single_controller(mc, MagicMock(pad_token_id=0))

        # patched dataloader has len() == 4 -> 2 * 4 = 8 < 1000.
        assert train_iters_at_build == [8]
        fake_policy.shutdown.assert_not_called()
        assert mc.grpo.max_num_steps == 8
        assert mc.policy["megatron_cfg"]["train_iters"] == 8
        assert "Rebuilding the trainer" not in capsys.readouterr().out

    def test_gym_vllm_dataset_load_failure_shuts_down_gym(self, patched_factories):
        mc = self._gym_vllm_config()
        fake_gym_shards = MagicMock(name="nemo_gym_shards")
        patched_factories["setup_response_data"].side_effect = RuntimeError(
            "bad data path"
        )

        with (
            self._gym_patches(fake_gym_shards),
            pytest.raises(RuntimeError, match="bad data path"),
        ):
            setup_single_controller(mc, MagicMock(pad_token_id=0))

        fake_gym_shards.shutdown.assert_called_once()

    def test_gym_vllm_dataset_load_failure_before_trainer_starts_shuts_down_gym(
        self, patched_factories
    ):
        """The load fails while the Megatron trainer waits for it: the trainer is
        never built, and Gym is still shut down."""
        mc = self._gym_vllm_config(
            megatron_enabled=True, max_num_steps=1000, max_num_epochs=2
        )
        fake_gym_shards = MagicMock(name="nemo_gym_shards")
        patched_factories["setup_response_data"].side_effect = RuntimeError(
            "bad data path"
        )

        with (
            self._gym_patches(fake_gym_shards),
            pytest.raises(RuntimeError, match="bad data path"),
        ):
            setup_single_controller(mc, MagicMock(pad_token_id=0))

        patched_factories["_build_trainer"].assert_not_called()
        fake_gym_shards.shutdown.assert_called_once()

    def test_gym_vllm_resume_builds_trainer_once_with_clamped_train_iters(
        self, tmp_path, patched_factories
    ):
        """A resume restores Megatron's LR scheduler, which asserts that its saved
        horizon equals train_iters, so the trainer is built only with the clamped value."""
        mc = self._gym_vllm_config(
            megatron_enabled=True, max_num_steps=1000, max_num_epochs=2
        )
        patched_factories["setup_response_data"].return_value = (list(range(8)), None)
        checkpoint_path = tmp_path / "step_3"
        checkpoint_path.mkdir()
        checkpointer = MagicMock()
        checkpointer.get_latest_checkpoint_path.return_value = str(checkpoint_path)
        checkpointer.load_training_info.return_value = vars(_save_state())
        # The trainer resumes from this checkpoint's weights and optimizer.
        checkpointer.get_resume_paths.return_value = (
            checkpoint_path / "policy" / "weights",
            checkpoint_path / "policy" / "optimizer",
        )
        train_iters_at_build: list[int] = []
        fake_policy = patched_factories["fake_policy"]

        def _build_trainer(*args: Any, **kwargs: Any) -> tuple[Any, float]:
            train_iters_at_build.append(mc.policy["megatron_cfg"]["train_iters"])
            return fake_policy, 0.0

        patched_factories["_build_trainer"].side_effect = _build_trainer

        with (
            self._gym_patches(),
            patch.object(sc_setup_mod, "CheckpointManager", return_value=checkpointer),
            patch.object(sc_setup_mod, "load_dataloader_state"),
        ):
            setup_single_controller(mc, MagicMock(pad_token_id=0))

        # patched dataloader has len() == 4 → 2 * 4 = 8 < 1000.
        assert train_iters_at_build == [8]
        fake_policy.shutdown.assert_not_called()

    def test_nemo_gym_wires_env_handle(self, patched_factories):
        """When enabled, the NeMo-Gym shard set is spun up and stored."""
        mc = _make_master_config(backend="vllm")
        mc.policy["generation"]["model_name"] = "test-model"
        mc.policy["generation"]["stop_strings"] = None
        mc.policy["generation"]["stop_token_ids"] = None
        mc.policy["generation"]["top_k"] = None
        patched_factories["setup_response_data"].return_value = (
            list(range(8)),
            None,
        )
        fake_gym_shards = MagicMock(name="nemo_gym_shards")

        with (
            patch.object(sc_setup_mod, "should_use_nemo_gym", return_value=True),
            patch.object(
                sc_setup_mod, "build_nemo_gym_actors", return_value=fake_gym_shards
            ) as mock_spinup,
            patch.object(
                sc_setup_mod, "validate_dataset_agent_coverage"
            ) as mock_validate,
            patch.object(sc_setup_mod, "router_replay_enabled", return_value=False),
        ):
            tokenizer = MagicMock(pad_token_id=0)
            processor = MagicMock(tokenizer=tokenizer)
            actor_args, _ = setup_single_controller(mc, tokenizer, processor=processor)

        data_args, data_kwargs = patched_factories["setup_response_data"].call_args
        assert data_args[0] is processor
        assert data_kwargs["env_configs"] is None
        assert data_kwargs["is_vlm"] is True
        mock_spinup.assert_called_once_with(
            mc.env,
            base_urls=patched_factories["fake_gen"].client_base_urls,
            model_name="test-model",
            # Reaches the actor once, at spinup, rather than riding along with every
            # run_rollouts call.
            tokenizer=tokenizer,
            enable_router_replay=False,
            use_fastokens=False,
            turn_checkpointing_enabled=False,
            generation_prefix_cuts_enabled=False,
            # The vLLM server's bearer token, handed to the Gym model server.
            policy_api_key=patched_factories["fake_gen"].http_server_api_key,
            token_capture=None,
            # No Gym state directory without turn or prefix recovery.
            checkpoint_state_root=None,
        )
        mock_validate.assert_called_once_with(
            fake_gym_shards,
            {"training": list(range(8)), "validation": None},
            agent_names={"training": set(), "validation": set()},
        )
        # exclude_infra is the default, so the shards check the policy kind names.
        patched_factories["validate_policy_failure_kinds"].assert_called_once_with(
            fake_gym_shards, frozenset(DEFAULT_POLICY_FAILURE_KINDS)
        )
        assert actor_args.env_handles["nemo_gym"] is fake_gym_shards
        warmup_fields = actor_args.dp_client.register_partition.call_args.kwargs[
            "fields"
        ]
        assert WIRE_MULTIMODAL_FIELDS <= set(warmup_fields)

    def test_multimodal_mopd_requires_media_capture_before_allocation(
        self, patched_factories
    ):
        mc = _make_master_config(
            env={"should_use_nemo_gym": True}, megatron_enabled=True
        )
        mc.grpo.adv_estimator = AdvEstimatorConfig(name="opd")
        mc.on_policy_distillation = OnPolicyDistillationConfig(
            enabled=True,
            teacher_model_by_agent_name={"teacher": "/ckpt/teacher"},
            default_teacher_alias="teacher",
            non_colocated_teachers={"enabled": True},
        )
        with pytest.raises(ValueError, match="multimodal MOPD requires token_capture"):
            setup_single_controller(
                mc, MagicMock(pad_token_id=9), processor=MagicMock()
            )
        patched_factories["_build_clusters"].assert_not_called()

    @pytest.mark.parametrize(
        "override_name",
        [
            "agent_target_level_overrides",
            "task_source_target_level_overrides",
        ],
    )
    def test_nemo_gym_accepts_recovery_overrides_for_materialized_tasks(
        self, patched_factories, override_name: str
    ) -> None:
        mc = _make_master_config(env={"should_use_nemo_gym": True})
        mc.token_capture.enabled = True
        override_key = (
            "weather:train"
            if override_name != "agent_target_level_overrides"
            else "weather_agent"
        )
        getattr(mc.rollout_recovery, override_name)[override_key] = (
            RecoveryTargetLevel.PROMPT_GROUP
        )
        mc.policy["generation"].update(
            model_name="test-model",
            stop_strings=None,
            stop_token_ids=None,
            top_k=None,
            vllm_cfg={"async_engine": True, "expose_http_server": True},
        )
        patched_factories["setup_response_data"].return_value = (
            [
                {
                    "extra_env_info": {
                        "task_id": {"taskset": "weather:train", "task_id": "1"},
                        "task_input": {},
                    }
                }
            ],
            None,
        )
        fake_gym_shards = MagicMock(
            is_sharded=True,
            hosted_routes={"weather_environment"},
            environment_server_routes={"weather:train": "weather_environment"},
        )
        with (
            patch.object(
                sc_setup_mod, "build_nemo_gym_actors", return_value=fake_gym_shards
            ),
            patch.object(
                sc_setup_mod,
                "validate_dataset_agent_coverage",
                side_effect=validate_dataset_agent_coverage,
            ) as mock_validate,
            patch.object(sc_setup_mod, "router_replay_enabled", return_value=False),
            patch(
                "nemo_rl.experience.rollout_reassembler_actor.create_rollout_reassembler_actors",
                return_value=[MagicMock(), MagicMock()],
            ),
        ):
            actor_args, _ = setup_single_controller(mc, MagicMock(pad_token_id=0))

        mock_validate.assert_called_once_with(
            fake_gym_shards,
            {
                "training": patched_factories["setup_response_data"].return_value[0],
                "validation": None,
            },
            # The taskset rows need the running stack's routes, so the scan
            # leaves that split to the check.
            agent_names={"validation": set()},
        )
        assert actor_args.env_handles["nemo_gym"] is fake_gym_shards
        fake_gym_shards.shutdown.assert_not_called()

    @staticmethod
    def _setup_tail_config(patched_factories: dict[str, Any]) -> MasterConfig:
        """NeMo-Gym + vLLM with token capture and advantage workers: all three tail lanes run."""
        mc = _make_master_config(backend="vllm")
        mc.policy["generation"].update(
            {
                "model_name": "test-model",
                "stop_strings": None,
                "stop_token_ids": None,
                "top_k": None,
                "vllm_cfg": {"async_engine": True},
            }
        )
        mc.reward_penalties = RewardPenaltyConfig(
            penalize_duplicated_reasoning=True,
            penalize_empty_final_answer=True,
            penalize_unwanted_tokens=True,
            penalize_malformed_think_tag=False,
            token_ids={"unwanted": [99], "think_open": 12, "think_close": 13},
        )
        mc.token_capture.enabled = True
        mc.env = {"should_use_nemo_gym": True, "nemo_gym": {"effort_levels": None}}
        mc.async_rl.num_advantage_workers = 1
        patched_factories["setup_response_data"].return_value = (list(range(8)), None)
        return mc

    @staticmethod
    @contextlib.contextmanager
    def _setup_tail_patches(
        create_finalizers: Callable[..., Any],
        create_advantage: Callable[..., Any],
        start_early: bool,
    ):
        with (
            patch.object(sc_setup_mod, "should_use_nemo_gym", return_value=True),
            patch.object(
                sc_setup_mod, "build_nemo_gym_actors", return_value=MagicMock()
            ),
            patch.object(sc_setup_mod, "validate_dataset_agent_coverage"),
            patch.object(sc_setup_mod, "router_replay_enabled", return_value=False),
            patch.object(
                sc_setup_mod, "_start_communicator_early", return_value=start_early
            ),
            # The partial test config does not build a real stage config; the lane only needs one.
            patch.object(sc_setup_mod, "AdvantageStageConfig"),
            patch(
                "nemo_rl.experience.rollout_reassembler_actor."
                "create_rollout_reassembler_actors",
                side_effect=create_finalizers,
            ),
            patch(
                "nemo_rl.algorithms.advantage_actor.create_advantage_actors",
                side_effect=create_advantage,
            ),
        ):
            yield

    @pytest.mark.parametrize("start_early", [True, False])
    def test_setup_tail_starts_communicator_and_actor_pools_together(
        self, patched_factories, start_early: bool
    ):
        """The refit communicator and both actor pools share no state, so they run
        together: each waits here for the other two, which a serial order or a
        thread pool too small for all three could never satisfy. Covers the
        communicator started with the builds and the one started in the tail."""
        mc = self._setup_tail_config(patched_factories)
        together = threading.Barrier(3, timeout=10)
        arrived: list[str] = []
        fake_finalizers = [MagicMock(name="finalizer")]
        fake_advantage = [MagicMock(name="advantage")]

        def _meet(lane: str) -> None:
            arrived.append(lane)
            together.wait()

        def _create_finalizers(*args: Any, **kwargs: Any) -> list[Any]:
            _meet("finalizers")
            return fake_finalizers

        def _create_advantage(*args: Any, **kwargs: Any) -> list[Any]:
            _meet("advantage")
            return fake_advantage

        weight_sync = patched_factories["create_weight_synchronizer"].return_value
        weight_sync.init_communicator.side_effect = lambda: _meet("communicator")

        with self._setup_tail_patches(
            _create_finalizers, _create_advantage, start_early
        ):
            try:
                actor_args, _ = setup_single_controller(mc, MagicMock(pad_token_id=9))
            except threading.BrokenBarrierError:
                pytest.fail(f"tail lanes did not run together; arrived: {arrived}")

        weight_sync.init_communicator.assert_called_once_with()
        assert actor_args.weight_synchronizer is weight_sync
        assert actor_args.finalizer_actors == fake_finalizers
        assert actor_args.advantage_actors == fake_advantage

    @pytest.mark.parametrize("start_early", [True, False])
    def test_setup_tail_raises_a_communicator_failure_after_joining_the_pools(
        self, patched_factories, start_early: bool
    ):
        mc = self._setup_tail_config(patched_factories)
        pools_done: list[str] = []

        def _create_finalizers(*args: Any, **kwargs: Any) -> list[Any]:
            pools_done.append("finalizers")
            return [MagicMock()]

        def _create_advantage(*args: Any, **kwargs: Any) -> list[Any]:
            pools_done.append("advantage")
            return [MagicMock()]

        weight_sync = patched_factories["create_weight_synchronizer"].return_value
        weight_sync.init_communicator.side_effect = RuntimeError("rendezvous boom")

        with self._setup_tail_patches(
            _create_finalizers, _create_advantage, start_early
        ):
            with pytest.raises(RuntimeError, match="rendezvous boom"):
                setup_single_controller(mc, MagicMock(pad_token_id=9))

        assert sorted(pools_done) == ["advantage", "finalizers"]

    @pytest.mark.parametrize("start_early", [True, False])
    def test_setup_tail_raises_a_pool_failure_after_joining_the_communicator(
        self, patched_factories, start_early: bool
    ):
        mc = self._setup_tail_config(patched_factories)
        pool_failed = threading.Event()
        communicator_done = threading.Event()

        def _init_communicator() -> None:
            # Still running when the pool fails; setup must wait for it before raising.
            assert pool_failed.wait(timeout=10), "the pool lane never ran"
            communicator_done.set()

        def _create_finalizers(*args: Any, **kwargs: Any) -> list[Any]:
            pool_failed.set()
            raise RuntimeError("pool boom")

        weight_sync = patched_factories["create_weight_synchronizer"].return_value
        weight_sync.init_communicator.side_effect = _init_communicator

        with self._setup_tail_patches(
            _create_finalizers, lambda *a, **k: [MagicMock()], start_early
        ):
            with pytest.raises(RuntimeError, match="pool boom"):
                setup_single_controller(mc, MagicMock(pad_token_id=9))

        assert communicator_done.is_set()

    @pytest.mark.parametrize(
        ("backend", "colocated", "has_teachers", "expected"),
        [
            ("vllm", False, False, True),
            ("vllm", True, False, False),
            ("vllm", False, True, False),
            ("sglang", False, False, False),
            ("megatron", False, False, False),
        ],
    )
    def test_start_communicator_early_only_for_non_colocated_vllm_without_teachers(
        self, backend: str, colocated: bool, has_teachers: bool, expected: bool
    ):
        assert (
            sc_setup_mod._start_communicator_early(
                backend, colocated=colocated, has_teachers=has_teachers
            )
            is expected
        )

    @pytest.mark.parametrize("with_teachers", [False, True])
    def test_teachers_move_the_communicator_from_the_builds_to_the_tail(
        self, patched_factories, capsys, with_teachers: bool
    ):
        """The real predicate decides where the rendezvous runs: OPD teachers keep it
        out of the builds, whose teacher LM-head collectives it must not interleave
        with. Started early, it runs on a daemon thread and is reported apart from
        the tail lanes it does not belong to."""
        mc = self._setup_tail_config(patched_factories)
        teacher_patches: list[Any] = []
        if with_teachers:
            mc.grpo.adv_estimator = AdvEstimatorConfig(name="opd")
            mc.on_policy_distillation = OnPolicyDistillationConfig(
                enabled=True,
                teacher_model_by_agent_name={"teacher": "/ckpt/teacher"},
                default_teacher_alias="teacher",
                non_colocated_teachers={"enabled": True},
            )
            teacher_patches = [
                patch.object(
                    sc_setup_mod.opd_module,
                    "reserve_teacher_clusters",
                    return_value={"teacher": MagicMock()},
                ),
                patch.object(
                    sc_setup_mod.opd_module,
                    "create_teacher_worker_groups",
                    return_value=({"teacher": MagicMock()}, {"teacher": "teacher"}),
                ),
            ]
        communicator_threads: list[threading.Thread] = []
        weight_sync = patched_factories["create_weight_synchronizer"].return_value
        weight_sync.init_communicator.side_effect = lambda: communicator_threads.append(
            threading.current_thread()
        )

        with contextlib.ExitStack() as stack:
            for teacher_patch in teacher_patches:
                stack.enter_context(teacher_patch)
            stack.enter_context(
                patch.object(sc_setup_mod, "should_use_nemo_gym", return_value=True)
            )
            stack.enter_context(
                patch.object(
                    sc_setup_mod, "build_nemo_gym_actors", return_value=MagicMock()
                )
            )
            stack.enter_context(
                patch.object(sc_setup_mod, "validate_dataset_agent_coverage")
            )
            stack.enter_context(
                patch.object(sc_setup_mod, "router_replay_enabled", return_value=False)
            )
            stack.enter_context(patch.object(sc_setup_mod, "AdvantageStageConfig"))
            stack.enter_context(
                patch(
                    "nemo_rl.experience.rollout_reassembler_actor."
                    "create_rollout_reassembler_actors",
                    return_value=[MagicMock()],
                )
            )
            stack.enter_context(
                patch(
                    "nemo_rl.algorithms.advantage_actor.create_advantage_actors",
                    return_value=[MagicMock()],
                )
            )
            setup_single_controller(mc, MagicMock(pad_token_id=9))

        (thread,) = communicator_threads
        tail_line = next(
            line
            for line in capsys.readouterr().out.splitlines()
            if "Setup tail:" in line
        )
        if with_teachers:
            assert thread.name.startswith("setup-tail")
            assert "refit communicator" in tail_line
        else:
            assert thread.name == "refit-communicator"
            assert thread.daemon
            assert "refit communicator" not in tail_line

    def test_start_on_daemon_thread_returns_the_result_or_the_error(self):
        threads: list[threading.Thread] = []

        def _record() -> int:
            threads.append(threading.current_thread())
            return 7

        assert (
            sc_setup_mod._start_on_daemon_thread(_record, name="lane").result(10) == 7
        )
        assert threads[0].daemon and threads[0].name == "lane"

        def _fail() -> None:
            raise RuntimeError("lane boom")

        future = sc_setup_mod._start_on_daemon_thread(_fail, name="lane")
        with pytest.raises(RuntimeError, match="lane boom"):
            future.result(10)

    @pytest.mark.parametrize("think_tag_penalty", [False, True])
    @pytest.mark.parametrize("with_processor", [True, False])
    @pytest.mark.parametrize("with_opd", [True, False])
    @pytest.mark.parametrize("shaping_enabled", [False, True])
    def test_token_capture_always_creates_finalizer_actor_pool(
        self,
        patched_factories,
        with_processor,
        with_opd,
        shaping_enabled,
        think_tag_penalty,
    ):
        # A VLM processor turns media capture on (Omni placeholder processor,
        # Megatron learner); text-only runs get capture_media=False.
        mc = _make_master_config(backend="vllm", megatron_enabled=with_processor)
        mc.policy["generation"].update(
            {
                "model_name": "test-model",
                "stop_strings": None,
                "stop_token_ids": None,
                "top_k": None,
                "vllm_cfg": {"async_engine": True},
            }
        )
        mc.reward_penalties = RewardPenaltyConfig(
            penalize_duplicated_reasoning=True,
            penalize_empty_final_answer=True,
            penalize_unwanted_tokens=True,
            penalize_malformed_think_tag=think_tag_penalty,
            # Explicit think IDs: the mock tokenizer is never asked to encode.
            token_ids={"unwanted": [99], "think_open": 12, "think_close": 13},
        )
        mc.token_capture.enabled = True
        effort = (
            EffortLevelsConfig(
                low_weight=1, low_penalty=2, low_ub=500, low_string="budget"
            )
            if shaping_enabled
            else None
        )
        mc.env = {
            "should_use_nemo_gym": True,
            "nemo_gym": {
                "effort_levels": effort.model_dump() if effort is not None else None
            },
        }
        mc.token_capture.num_reassembler_workers = 3
        if with_opd:
            mc.env["should_use_nemo_gym"] = True
            mc.grpo.adv_estimator = AdvEstimatorConfig(name="opd")
            mc.on_policy_distillation = OnPolicyDistillationConfig(
                enabled=True,
                teacher_model_by_agent_name={"teacher": "/ckpt/teacher"},
                default_teacher_alias="teacher",
                non_colocated_teachers={"enabled": True},
            )
        mc.rollout_recovery.prefix_write_max_rows = 17
        mc.rollout_recovery.prefix_write_max_tokens = 4096
        mc.rollout_recovery.prefix_read_max_rows = 5
        patched_factories["setup_response_data"].return_value = (
            list(range(8)),
            None,
        )
        fake_actors = [MagicMock(name=f"finalizer_{index}") for index in range(3)]
        tokenizer = MagicMock(pad_token_id=9)
        processor = MagicMock(tokenizer=tokenizer) if with_processor else None

        with (
            _patched_gym_token_capture(fake_actors) as (
                mock_spinup,
                mock_create_finalizer_actors,
            ),
            patch.object(sc_setup_mod, "validate_dataset_agent_coverage"),
            patch.object(
                sc_setup_mod.opd_module,
                "reserve_teacher_clusters",
                return_value={"teacher": MagicMock()},
            ),
            patch.object(
                sc_setup_mod.opd_module,
                "create_teacher_worker_groups",
                return_value=({"teacher": MagicMock()}, {"teacher": "teacher"}),
            ),
        ):
            actor_args, _ = setup_single_controller(mc, tokenizer, processor=processor)

        (actor_dp_config, actor_config), actor_kwargs = (
            mock_create_finalizer_actors.call_args
        )
        assert actor_dp_config == mc.data_plane
        assert actor_config.partition_id == "rollout_data"
        assert actor_config.staging_partition == mc.token_capture.staging_partition
        assert actor_config.pad_token_id == 9
        assert actor_config.capture_media is with_processor
        assert actor_config.effort_config == effort
        assert actor_config.forest_penalty_scope is None
        # Only the malformed-think-tag penalty needs a finalizer-side tokenizer.
        if think_tag_penalty:
            assert actor_config.reward_penalty_config.penalize_malformed_think_tag
            assert actor_config.tokenizer_config == mc.policy["tokenizer"]
            assert actor_config.thinking_tags == ("<think>", "</think>")
        else:
            assert actor_config.reward_penalty_config == mc.reward_penalties
            assert actor_config.tokenizer_config is None
            assert actor_config.thinking_tags is None
        assert actor_kwargs == {
            "num_workers": 3,
        }
        assert actor_args.finalizer_actors == fake_actors
        assert actor_args.tq_buffer._per_token_multimodal_fields == ()
        assert not hasattr(actor_args.rollout_manager, "_finalizer")
        partition_calls = actor_args.dp_client.register_partition.call_args_list
        staging_fields = set(partition_calls[1].kwargs["fields"])
        assert WIRE_MULTIMODAL_FIELDS.isdisjoint(staging_fields)
        if with_processor:
            assert WIRE_MULTIMODAL_FIELDS <= set(partition_calls[0].kwargs["fields"])
            # The staging partition carries the media columns the sink writes.
            assert set(MEDIA_STAGING_FIELDS) <= staging_fields
        else:
            assert set(MEDIA_STAGING_FIELDS).isdisjoint(staging_fields)
        assert mc.token_capture.generation_backend == "vllm"
        assert mock_spinup.call_args.kwargs["token_capture"]["generation_backend"] == (
            "vllm"
        )
        # The worker fan-out receives the same capability bit.
        generation, _ = patched_factories["_build_generation"].return_value
        _, setup_kwargs = generation.setup_token_capture.call_args
        assert setup_kwargs["capture_media"] is with_processor
        assert setup_kwargs["media_family"] == ("omni" if with_processor else None)
        # Workers bound a generation cut by Gym's control timeout, counted
        # from when the cut request reaches them.
        assert setup_kwargs["generation_cut_control_timeout_s"] == (
            mc.token_capture.control_timeout_s
        )
        assert setup_kwargs["prefix_write_max_rows"] == 17
        assert setup_kwargs["prefix_write_max_tokens"] == 4096
        assert setup_kwargs["prefix_writers"] == 1
        assert setup_kwargs["prefix_read_max_rows"] == 5
        assert setup_kwargs["invalidate_rewritten_history"] is False

    @pytest.mark.parametrize("with_overrides", [False, True])
    def test_finalizers_stamp_agent_names_only_with_agent_overrides(
        self, patched_factories, with_overrides: bool
    ):
        """grpo.agent_overrides turns on the finalizers' per-row agent tag."""
        mc = _make_master_config(backend="vllm")
        mc.policy["generation"].update(
            {
                "model_name": "test-model",
                "stop_strings": None,
                "stop_token_ids": None,
                "top_k": None,
                "vllm_cfg": {"async_engine": True},
            }
        )
        mc.token_capture.enabled = True
        mc.env = {"should_use_nemo_gym": True, "nemo_gym": {"effort_levels": None}}
        if with_overrides:
            mc.grpo.agent_overrides = {
                "rubric_judge_agent": AgentOverrideConfig(overlong_filtering=True)
            }
        patched_factories["setup_response_data"].return_value = (list(range(8)), None)

        with (
            _patched_gym_token_capture([MagicMock(name="finalizer")]) as (
                _,
                mock_create_finalizer_actors,
            ),
            patch.object(sc_setup_mod, "validate_dataset_agent_coverage"),
        ):
            setup_single_controller(mc, MagicMock(pad_token_id=0))

        (_, actor_config), _ = mock_create_finalizer_actors.call_args
        assert actor_config.stamp_agent_names is with_overrides

    def test_dynamo_token_capture_tells_gym_to_speak_dynamo(self, patched_factories):
        """The same vLLM workers stage the calls; Gym reaches them through the frontend."""
        mc = _make_master_config(backend="vllm")
        mc.policy["generation"].update(
            {
                "model_name": "test-model",
                "stop_strings": None,
                "stop_token_ids": None,
                "top_k": None,
                "dynamo": True,
                "vllm_cfg": {"async_engine": True, "expose_http_server": True},
            }
        )
        mc.token_capture.enabled = True
        mc.env = {"should_use_nemo_gym": True, "nemo_gym": {}}
        patched_factories["setup_response_data"].return_value = (list(range(8)), None)

        with (
            patch.object(sc_setup_mod, "should_use_nemo_gym", return_value=True),
            patch.object(
                sc_setup_mod, "build_nemo_gym_actors", return_value=MagicMock()
            ),
            patch.object(sc_setup_mod, "validate_dataset_agent_coverage"),
            patch.object(sc_setup_mod, "router_replay_enabled", return_value=False),
            patch(
                "nemo_rl.experience.rollout_reassembler_actor.create_rollout_reassembler_actors",
                return_value=[MagicMock()],
            ),
        ):
            setup_single_controller(mc, MagicMock(pad_token_id=9))

        assert mc.token_capture.generation_backend == "dynamo"

    def test_nemo_gym_coverage_failure_shuts_down_shards(self, patched_factories):
        mc = _make_master_config(colocated=False, backend="vllm")
        mc.policy["generation"]["model_name"] = "test-model"
        mc.policy["generation"]["stop_strings"] = None
        mc.policy["generation"]["stop_token_ids"] = None
        mc.policy["generation"]["top_k"] = None
        patched_factories["setup_response_data"].return_value = (
            list(range(8)),
            None,
        )
        fake_gym_shards = MagicMock(name="nemo_gym_shards")

        with (
            patch.object(sc_setup_mod, "should_use_nemo_gym", return_value=True),
            patch.object(
                sc_setup_mod, "build_nemo_gym_actors", return_value=fake_gym_shards
            ),
            patch.object(
                sc_setup_mod,
                "validate_dataset_agent_coverage",
                side_effect=RuntimeError("unhosted agent"),
            ),
            patch.object(sc_setup_mod, "router_replay_enabled", return_value=False),
            pytest.raises(RuntimeError, match="unhosted agent"),
        ):
            setup_single_controller(mc, MagicMock(pad_token_id=0))

        fake_gym_shards.shutdown.assert_called_once_with()

    def test_parallel_setup_failure_shuts_down_completed_gym_shards(
        self, patched_factories
    ):
        mc = _make_master_config(colocated=False, backend="vllm")
        mc.policy["generation"]["model_name"] = "test-model"
        mc.policy["generation"]["stop_strings"] = None
        mc.policy["generation"]["stop_token_ids"] = None
        mc.policy["generation"]["top_k"] = None
        patched_factories["setup_response_data"].return_value = (list(range(8)), None)
        patched_factories["_build_trainer"].side_effect = RuntimeError("trainer failed")
        fake_gym_shards = MagicMock(name="nemo_gym_shards")

        with (
            patch.object(sc_setup_mod, "should_use_nemo_gym", return_value=True),
            patch.object(
                sc_setup_mod, "build_nemo_gym_actors", return_value=fake_gym_shards
            ),
            patch.object(sc_setup_mod, "router_replay_enabled", return_value=False),
            pytest.raises(RuntimeError, match="trainer failed"),
        ):
            setup_single_controller(mc, MagicMock(pad_token_id=0))

        fake_gym_shards.shutdown.assert_called_once_with()

    def test_setup_timing_populated_for_noncolocated_vllm(self, patched_factories):
        """Non-colocated vLLM records every per-phase field."""
        mc = _make_master_config(colocated=False, backend="vllm")

        _, metrics = setup_single_controller(mc, MagicMock(pad_token_id=0))

        for field in (
            "generation_init_time_s",
            "policy_init_time_s",
            "collective_init_time_s",
            "worker_setup_time_s",
            "total_setup_time_s",
            "other_setup_time_s",
        ):
            value = getattr(metrics, field)
            assert value is not None, f"missing {field} on {metrics}"
            assert value >= 0
        # parallel_wall_time_s / parallel_init_enabled are grpo.py-only.
        assert metrics.parallel_wall_time_s is None
        assert metrics.parallel_init_enabled is None
        # Reserve/load split is populated on the gym-on path only.
        assert metrics.generation_init_reserve_time_s is None
        assert metrics.generation_init_load_time_s is None

    def test_setup_timing_backend_agnostic_for_sglang(self, patched_factories):
        """SC uses the backend-agnostic generation_init_time_s regardless of backend."""
        mc = _make_master_config(backend="sglang")

        _, metrics = setup_single_controller(mc, MagicMock(pad_token_id=0))

        assert metrics.generation_init_time_s is not None

    def test_nemo_gym_uses_deferred_vllm_load(self, patched_factories):
        """NeMo-Gym path reserves vLLM ports up-front and finishes the load afterwards."""
        mc = _make_master_config(backend="vllm")
        mc.policy["generation"]["model_name"] = "test-model"
        mc.policy["generation"]["stop_strings"] = None
        mc.policy["generation"]["stop_token_ids"] = None
        mc.policy["generation"]["top_k"] = None
        patched_factories["setup_response_data"].return_value = (list(range(8)), None)

        with (
            patch.object(sc_setup_mod, "should_use_nemo_gym", return_value=True),
            patch.object(
                sc_setup_mod, "build_nemo_gym_actors", return_value=MagicMock()
            ),
            patch.object(sc_setup_mod, "router_replay_enabled", return_value=False),
        ):
            setup_single_controller(mc, MagicMock(pad_token_id=0))

        # _build_generation must be called with defer_model_load=True so the workers
        # only reserve URLs; load_and_start()+finish_generation() run afterwards.
        _, gen_kwargs = patched_factories["_build_generation"].call_args
        assert gen_kwargs.get("defer_model_load") is True
        deferred_vllm = patched_factories["fake_gen"]
        deferred_vllm.load_and_start.assert_called_once_with()
        deferred_vllm.finish_generation.assert_called_once_with()

    def test_nemo_gym_records_timing_metrics(self, patched_factories):
        """NeMo-Gym path records per-phase timings (vllm/policy/gym/worker)."""
        mc = _make_master_config(backend="vllm")
        mc.policy["generation"]["model_name"] = "test-model"
        mc.policy["generation"]["stop_strings"] = None
        mc.policy["generation"]["stop_token_ids"] = None
        mc.policy["generation"]["top_k"] = None
        patched_factories["setup_response_data"].return_value = (list(range(8)), None)

        with (
            patch.object(sc_setup_mod, "should_use_nemo_gym", return_value=True),
            patch.object(
                sc_setup_mod, "build_nemo_gym_actors", return_value=MagicMock()
            ),
            patch.object(sc_setup_mod, "router_replay_enabled", return_value=False),
        ):
            _, metrics = setup_single_controller(mc, MagicMock(pad_token_id=0))

        assert metrics.nemo_gym_init_time_s is not None
        assert metrics.generation_init_time_s is not None
        assert metrics.policy_init_time_s is not None
        assert metrics.worker_setup_time_s is not None
        # parallel_wall_time_s / parallel_init_enabled are grpo.py-only.
        assert metrics.parallel_wall_time_s is None
        assert metrics.parallel_init_enabled is None

    def test_nemo_gym_noncolocated_finishes_deferred_load(self, patched_factories):
        """Non-colocated + gym fans out gym / deferred-load / trainer together."""
        mc = _make_master_config(colocated=False, backend="vllm")
        mc.policy["generation"]["model_name"] = "test-model"
        mc.policy["generation"]["stop_strings"] = None
        mc.policy["generation"]["stop_token_ids"] = None
        mc.policy["generation"]["top_k"] = None
        patched_factories["setup_response_data"].return_value = (list(range(8)), None)

        with (
            patch.object(sc_setup_mod, "should_use_nemo_gym", return_value=True),
            patch.object(
                sc_setup_mod, "build_nemo_gym_actors", return_value=MagicMock()
            ),
            patch.object(sc_setup_mod, "router_replay_enabled", return_value=False),
        ):
            actor_args, metrics = setup_single_controller(mc, MagicMock(pad_token_id=0))

        # _build_generation runs once (URL reservation only); the load is finished
        # by _finish_deferred_generation inside the executor.
        patched_factories["_build_generation"].assert_called_once()
        _, gen_kwargs = patched_factories["_build_generation"].call_args
        assert gen_kwargs.get("defer_model_load") is True
        patched_factories["fake_gen"].load_and_start.assert_called_once_with()
        assert actor_args.gen_handle is patched_factories["fake_gen"]
        assert metrics.nemo_gym_init_time_s is not None
        assert metrics.generation_init_time_s is not None
        assert metrics.policy_init_time_s is not None

    def test_nemo_gym_generation_init_time_includes_reserve_time(
        self, patched_factories
    ):
        """generation_init_time_s folds in the deferred-VllmGeneration reserve time.

        With gym on, _build_generation(defer_model_load=True) does worker-group
        spawn + port bind (no weight load). That elapsed time has to end up in
        generation_init_time_s alongside the deferred-load elapsed; otherwise
        gym-on runs undercount generation setup by the worker-group span. The
        reserve/load split is also exposed for overlap analysis.
        """
        mc = _make_master_config(colocated=False, backend="vllm")
        mc.policy["generation"]["model_name"] = "test-model"
        mc.policy["generation"]["stop_strings"] = None
        mc.policy["generation"]["stop_token_ids"] = None
        mc.policy["generation"]["top_k"] = None
        patched_factories["setup_response_data"].return_value = (list(range(8)), None)
        # Deferred _build_generation returns 3.0s of reserve time; _build_generation
        # is only called once (for reservation), so this is the reserve span.
        patched_factories["_build_generation"].return_value = (
            patched_factories["fake_gen"],
            3.0,
        )

        with (
            patch.object(sc_setup_mod, "should_use_nemo_gym", return_value=True),
            patch.object(
                sc_setup_mod, "build_nemo_gym_actors", return_value=MagicMock()
            ),
            patch.object(sc_setup_mod, "router_replay_enabled", return_value=False),
        ):
            _, metrics = setup_single_controller(mc, MagicMock(pad_token_id=0))

        # gen_load_time (from _finish_deferred_generation, unpatched) is ~0 in
        # the test — the reserve time dominates and must be present.
        assert metrics.generation_init_time_s >= 3.0
        assert metrics.generation_init_reserve_time_s == 3.0
        assert metrics.generation_init_load_time_s is not None

    def _make_gym_megatron_config(self, *, colocated: bool = False) -> MasterConfig:
        mc = _make_master_config(
            colocated=colocated, backend="megatron", megatron_enabled=True
        )
        mc.policy["generation"]["mcore_generation_config"]["expose_http_server"] = True
        mc.policy["generation"]["stop_strings"] = None
        mc.policy["generation"]["stop_token_ids"] = None
        mc.policy["generation"]["top_k"] = None
        return mc

    @pytest.mark.mcore
    @pytest.mark.parametrize("colocated", [True, False])
    @pytest.mark.parametrize(
        ("scenario", "error_match"),
        [
            ("gym", None),
            ("gym_served_mismatch", "different address"),
            ("gym_router_failure", "router boom"),
            ("native", None),
        ],
        ids=["gym", "gym_served_mismatch", "gym_router_failure", "native"],
    )
    def test_megatron_setup(
        self,
        patched_factories,
        scenario: str,
        error_match: str | None,
        colocated: bool,
    ):
        """Megatron generation setup: gym and native legs, colocated or not.

        gym: reserve every frontend URL, spin Gym up on them, build trainer and
        engine in parallel (the engine through _build_generation with the
        reserved ports), run the initial refit while Gym is still waiting --
        the skip-load engine only starts serving then -- cross-check the served
        addresses, reap every port holder.
        gym_served_mismatch: the served-vs-reserved cross-check fires after the
        builds when the engine comes up on a different address.
        gym_router_failure: the holder is created before the executor
        try/finally that normally reaps it; a router-startup failure inside
        that window must not leak the held socket.
        native: expose_http_server=false and no Gym, so nothing reserves a URL,
        no port holder is created, the cross-check is skipped, and the initial
        refit is left to the actor.
        colocated: rank 0 lives with the trainer — the reservation targets the
        shared cluster, the reserved port rides the trainer build, and the
        engine wraps the trainer's policy instead of a dedicated cluster.
        """
        gym = scenario != "native"
        if gym:
            mc = self._make_gym_megatron_config(colocated=colocated)
            patched_factories["setup_response_data"].return_value = (
                list(range(8)),
                None,
            )
        else:
            mc = _make_master_config(
                colocated=colocated, backend="megatron", megatron_enabled=True
            )
        if scenario == "gym_router_failure":
            mc.async_rl.generation_router.enabled = True
        tokenizer = MagicMock(pad_token_id=0)
        reserved_urls = [
            "http://10.0.0.1:5555/v1",
            "http://10.0.0.2:6666/v1",
        ]
        reserved_http_server_ports = {0: 5555, 2: 6666}
        served_urls = (
            ["http://10.0.0.9:7/v1", reserved_urls[1]]
            if scenario == "gym_served_mismatch"
            # The worker-group completion order need not match reservation.
            else list(reversed(reserved_urls))
        )
        port_holders = [
            MagicMock(name="port_holder_rank_0"),
            MagicMock(name="port_holder_rank_2"),
        ]
        fake_gym_actor = MagicMock(name="nemo_gym_actor")
        weight_sync = patched_factories["create_weight_synchronizer"].return_value
        # Run the real _build_generation (MegatronGeneration is mocked below) so its
        # Megatron branch is exercised, while the fixture mock still records the call.
        patched_factories["_build_generation"].side_effect = _REAL_BUILD_GENERATION
        # Gym's spinup only returns once the pre-published endpoint answers, and
        # that endpoint comes up in the initial refit: block it on sync_weights so
        # a setup that consumed the Gym task before refitting would hang here.
        endpoint_up = threading.Event()
        weight_sync.sync_weights.side_effect = lambda **_: endpoint_up.set()

        def _spinup_gym(_env_configs, **_):
            if not endpoint_up.wait(timeout=5):
                raise TimeoutError("Gym was awaited before the initial refit")
            return fake_gym_actor

        # Real (disabled -> None) router startup on every leg but the failure one.
        router_patch = (
            patch.object(
                sc_setup_mod,
                "_maybe_start_generation_router",
                side_effect=RuntimeError("router boom"),
            )
            if scenario == "gym_router_failure"
            else contextlib.nullcontext()
        )

        with (
            patch.object(sc_setup_mod, "should_use_nemo_gym", return_value=gym),
            patch.object(
                sc_setup_mod, "build_nemo_gym_actors", side_effect=_spinup_gym
            ) as mock_spinup,
            patch.object(sc_setup_mod, "router_replay_enabled", return_value=False),
            patch(
                "nemo_rl.models.generation.megatron.MegatronGeneration"
            ) as mock_megatron,
            patch(
                "nemo_rl.models.generation.megatron.megatron_generation_cls"
            ) as mock_megatron_generation_cls,
            patch.object(sc_setup_mod, "ray") as mock_ray,
            router_patch,
        ):
            # The non-colocated build picks its class through the factory.
            mock_megatron_generation_cls.return_value = mock_megatron
            mock_megatron.reserve_http_server_addresses.return_value = (
                reserved_urls,
                reserved_http_server_ports,
                port_holders,
            )
            # Wire the real check through the class mock so the
            # served-vs-reserved legs exercise the genuine logic.
            mock_megatron.verify_served_addresses = (
                MegatronGeneration.verify_served_addresses
            )
            mock_megatron.return_value.dp_openai_server_base_urls = served_urls
            if error_match is None:
                actor_args, metrics = setup_single_controller(mc, tokenizer)
            else:
                with pytest.raises(RuntimeError, match=error_match):
                    setup_single_controller(mc, tokenizer)

        inference_cluster = patched_factories["_build_clusters"].return_value[1]
        assert mc.policy["generation"]["model_name"] == "test-model"
        # Reservation + holder lifecycle exist on the gym legs only; every gym
        # leg — success or either failure — reaps the holder exactly once.
        if gym:
            mock_megatron.reserve_http_server_addresses.assert_called_once_with(
                inference_cluster,
                mc.policy,
            )
            assert [call.args for call in mock_ray.kill.call_args_list] == [
                (port_holder,) for port_holder in port_holders
            ]
        else:
            mock_megatron.reserve_http_server_addresses.assert_not_called()
            mock_ray.kill.assert_not_called()

        if scenario == "gym_router_failure":
            # Failed inside the reservation window: nothing downstream runs.
            mock_spinup.assert_not_called()
            patched_factories["_build_trainer"].assert_not_called()
            patched_factories["_build_generation"].assert_not_called()
            return

        # Construction: colocated builds the trainer first and wraps its
        # policy, with the reserved port riding the trainer build;
        # non-colocated builds the dedicated Megatron policy in parallel via
        # _build_generation, with the weight load skipped and the reserved
        # port adopted by the engine (gym) or absent (native).
        patched_factories["_build_trainer"].assert_called_once()
        _, trainer_kwargs = patched_factories["_build_trainer"].call_args
        assert trainer_kwargs["reserved_http_server_ports"] == (
            reserved_http_server_ports if colocated and gym else None
        )
        if colocated:
            patched_factories["_build_generation"].assert_not_called()
            mock_megatron.assert_called_once_with(
                config=mc.policy,
                tokenizer=tokenizer,
                policy=patched_factories["fake_policy"],
                processor=None,
            )
        else:
            patched_factories["_build_generation"].assert_called_once()
            mock_megatron.assert_called_once_with(
                config=mc.policy,
                tokenizer=tokenizer,
                cluster=inference_cluster,
                reserved_http_server_ports=reserved_http_server_ports if gym else None,
                processor=None,
                skip_weight_load=True,
            )
        # Stood down like every other backend; before the first refit this is a
        # cache clear on the non-colocated Megatron workers.
        mock_megatron.return_value.finish_generation.assert_called_once_with()
        if gym:
            # Gym spins up on the reserved URL, before the served-address
            # cross-check — so the mismatch leg sees it too. The initial refit
            # must happen during that wait because it starts Megatron's server.
            _, spinup_kwargs = mock_spinup.call_args
            assert spinup_kwargs["base_urls"] == reserved_urls
            # The initial refit ran in setup, against the collective brought up
            # there; the served-address check reads the URLs it populated.
            weight_sync.init_communicator.assert_called_once_with()
            weight_sync.sync_weights.assert_called_once_with()
            assert mock_megatron.return_value.weight_synchronizer is weight_sync
        else:
            mock_spinup.assert_not_called()
            # Native: the actor's startup sync performs the initial refit.
            weight_sync.sync_weights.assert_not_called()
        if scenario == "gym_served_mismatch":
            return  # raised at the cross-check; no actor_args/metrics exist

        assert actor_args.gen_handle is mock_megatron.return_value
        assert actor_args.trainer_handle is patched_factories["fake_policy"]
        assert actor_args.weight_synchronizer is weight_sync
        assert metrics.generation_init_time_s is not None
        assert metrics.policy_init_time_s is not None
        assert metrics.collective_init_time_s is not None
        patched_factories["create_weight_synchronizer"].assert_called_once()
        _, factory_kwargs = patched_factories["create_weight_synchronizer"].call_args
        assert factory_kwargs["generation_backend"] == "megatron"
        assert factory_kwargs["colocated"] is colocated
        assert factory_kwargs["inference_cluster"] is inference_cluster
        assert (
            factory_kwargs["refit_timeout_s"]
            == mc.async_rl.generation_fleet_health.refit_timeout_s
        )
        if gym:
            assert actor_args.env_handles["nemo_gym"] is fake_gym_actor
            assert metrics.nemo_gym_init_time_s is not None
            assert metrics.generation_init_reserve_time_s is not None
            assert metrics.weight_sync_time_s is not None
        else:
            # Reserve/load split and setup-time sync exist on the gym-on path only.
            assert metrics.generation_init_reserve_time_s is None
            assert metrics.weight_sync_time_s is None

    def _make_megatron_token_capture_config(self) -> MasterConfig:
        """Gym-on Megatron config with token capture enabled (expose_http_server=true)."""
        mc = self._make_gym_megatron_config()
        mc.token_capture.enabled = True
        return mc

    def test_megatron_token_capture_propagates_backend(self, patched_factories):
        """Megatron token capture derives generation_backend and rides into Gym."""
        mc = self._make_megatron_token_capture_config()
        patched_factories["setup_response_data"].return_value = (
            list(range(8)),
            None,
        )
        fake_gym_actor = MagicMock(name="nemo_gym_actor")
        reserved_urls = ["http://10.0.0.1:5555/v1"]
        port_holders = [MagicMock(name="port_holder_rank_0")]

        with (
            patch.object(sc_setup_mod, "should_use_nemo_gym", return_value=True),
            patch.object(
                sc_setup_mod, "build_nemo_gym_actors", return_value=fake_gym_actor
            ) as mock_spinup,
            patch.object(sc_setup_mod, "validate_dataset_agent_coverage"),
            patch(
                "nemo_rl.models.generation.megatron.MegatronGeneration"
            ) as mock_megatron,
            patch.object(sc_setup_mod, "ray"),
            patch(
                "nemo_rl.experience.rollout_reassembler_actor.create_rollout_reassembler_actors",
                return_value=[MagicMock(name="finalizer_0")],
            ) as mock_create_finalizer_actors,
        ):
            mock_megatron.reserve_http_server_addresses.return_value = (
                reserved_urls,
                {0: 5555},
                port_holders,
            )
            actor_args, _ = setup_single_controller(mc, MagicMock(pad_token_id=0))

        assert mc.token_capture.generation_backend == "megatron"
        assert mock_spinup.call_args.kwargs["token_capture"]["generation_backend"] == (
            "megatron"
        )
        # The Megatron exposed server checks no bearer token, so Gym's model
        # server keeps the placeholder key.
        assert mock_spinup.call_args.kwargs["policy_api_key"] is None
        mock_create_finalizer_actors.assert_called_once()
        assert actor_args.env_handles["nemo_gym"] is fake_gym_actor

    def _run_token_capture_setup(self, mc: MasterConfig) -> dict:
        """Run setup with Gym and Megatron stubbed; return the Gym token_capture."""
        with (
            patch.object(sc_setup_mod, "should_use_nemo_gym", return_value=True),
            patch.object(sc_setup_mod, "build_nemo_gym_actors") as mock_spinup,
            patch.object(sc_setup_mod, "validate_dataset_agent_coverage"),
            patch(
                "nemo_rl.models.generation.megatron.MegatronGeneration"
            ) as mock_megatron,
            patch.object(sc_setup_mod, "ray"),
            patch(
                "nemo_rl.experience.rollout_reassembler_actor.create_rollout_reassembler_actors",
                return_value=[MagicMock(name="finalizer_0")],
            ),
        ):
            mock_megatron.reserve_http_server_addresses.return_value = (
                ["http://10.0.0.1:5555/v1"],
                {0: 5555},
                [MagicMock(name="port_holder_rank_0")],
            )
            setup_single_controller(mc, MagicMock(pad_token_id=0))
        return mock_spinup.call_args.kwargs["token_capture"]

    def test_token_capture_defaults_to_a_fresh_node_local_dir(
        self, patched_factories, monkeypatch
    ):
        """Ledgers stay off the run's log dir, which is on shared storage."""
        monkeypatch.setenv("SLURM_JOB_ID", "4242")
        monkeypatch.setattr("getpass.getuser", lambda: "alice")
        patched_factories["setup_response_data"].return_value = (list(range(8)), None)
        capture_dirs = []
        for _ in range(2):
            mc = self._make_megatron_token_capture_config()
            mc.logger.log_dir = "/lustre/run"
            token_capture = self._run_token_capture_setup(mc)
            capture_dirs.append(Path(token_capture["capture_dir"]))

        for capture_dir in capture_dirs:
            # Per user: the parent outlives the run, and another user's run could not create a directory in it.
            assert capture_dir.parent == Path("/tmp/nemo_rl-alice/token_capture")
            assert capture_dir.name.startswith("4242-")
        # Two runs in one Slurm job may share a node and repeat rollout IDs.
        assert capture_dirs[0] != capture_dirs[1]

    def test_token_capture_default_outside_slurm(self, patched_factories, monkeypatch):
        monkeypatch.delenv("SLURM_JOB_ID", raising=False)
        monkeypatch.setattr("getpass.getuser", lambda: "bob")
        patched_factories["setup_response_data"].return_value = (list(range(8)), None)
        mc = self._make_megatron_token_capture_config()

        token_capture = self._run_token_capture_setup(mc)

        capture_dir = Path(token_capture["capture_dir"])
        assert capture_dir.parent == Path("/tmp/nemo_rl-bob/token_capture")
        assert capture_dir.name.startswith("local-")

    def test_token_capture_default_without_a_user_name(
        self, patched_factories, monkeypatch
    ):
        def no_user_name():
            raise OSError("No username set in the environment")

        monkeypatch.setattr("getpass.getuser", no_user_name)
        monkeypatch.setattr("os.getuid", lambda: 12345)
        patched_factories["setup_response_data"].return_value = (list(range(8)), None)
        mc = self._make_megatron_token_capture_config()

        token_capture = self._run_token_capture_setup(mc)

        capture_dir = Path(token_capture["capture_dir"])
        assert capture_dir.parent == Path("/tmp/nemo_rl-12345/token_capture")

    def test_token_capture_keeps_a_configured_capture_dir(self, patched_factories):
        patched_factories["setup_response_data"].return_value = (list(range(8)), None)
        mc = self._make_megatron_token_capture_config()
        mc.token_capture.capture_dir = "/scratch/my_capture"

        token_capture = self._run_token_capture_setup(mc)

        assert token_capture["capture_dir"] == "/scratch/my_capture"

    def test_megatron_token_capture_requires_exposed_http_server(
        self, patched_factories
    ):
        mc = self._make_megatron_token_capture_config()
        mc.policy["generation"]["mcore_generation_config"]["expose_http_server"] = False

        with (
            patch.object(sc_setup_mod, "should_use_nemo_gym", return_value=True),
            pytest.raises(ValueError, match="expose_http_server=true"),
        ):
            setup_single_controller(mc, MagicMock(pad_token_id=0))

        assert mc.token_capture.generation_backend is None
        patched_factories["setup_response_data"].assert_not_called()
        patched_factories["_build_clusters"].assert_not_called()

    def test_megatron_token_capture_accepts_router_replay(self, patched_factories):
        """MInf router replay (defer_routed_experts_to_policy=false) wires routes end to end."""
        mc = self._make_megatron_token_capture_config()
        # The real router_replay_enabled predicate reads policy.router_replay.enabled.
        mc.policy["router_replay"] = {"enabled": True}
        patched_factories["setup_response_data"].return_value = (
            list(range(8)),
            None,
        )

        with (
            patch.object(sc_setup_mod, "should_use_nemo_gym", return_value=True),
            patch.object(
                sc_setup_mod, "build_nemo_gym_actors", return_value=MagicMock()
            ),
            patch.object(sc_setup_mod, "validate_dataset_agent_coverage"),
            patch(
                "nemo_rl.models.generation.megatron.MegatronGeneration"
            ) as mock_megatron,
            patch.object(sc_setup_mod, "ray"),
            patch(
                "nemo_rl.experience.rollout_reassembler_actor.create_rollout_reassembler_actors",
                return_value=[MagicMock(name="finalizer_0")],
            ) as mock_create_finalizer_actors,
        ):
            mock_megatron.reserve_http_server_addresses.return_value = (
                ["http://10.0.0.1:5555/v1"],
                {0: 5555},
                [MagicMock(name="port_holder_rank_0")],
            )
            actor_args, _ = setup_single_controller(mc, MagicMock(pad_token_id=0))

        # Both the training partition and the staging partition carry routes.
        rollout_call, staging_call = (
            actor_args.dp_client.register_partition.call_args_list
        )
        assert "routed_experts" in rollout_call.kwargs["fields"]
        assert "routed_experts" in staging_call.kwargs["fields"]
        (_, finalizer_config), _ = mock_create_finalizer_actors.call_args
        assert finalizer_config.router_replay_enabled is True
        assert finalizer_config.defer_routed_experts_to_policy is False
        assert actor_args.tq_buffer._require_routed_experts is True

    def test_mask_sample_rules_require_nemo_gym(self):
        mc = _make_master_config(
            env={
                "mask_sample_rules": [
                    {"field": "evaluation_completed", "equals": False}
                ]
            }
        )
        with pytest.raises(ValueError, match="mask_sample_rules"):
            check_other_compatibility(mc, entrypoint=EntryPoint.SINGLE_CONTROLLER)

        mc.env["should_use_nemo_gym"] = True
        check_other_compatibility(mc, entrypoint=EntryPoint.SINGLE_CONTROLLER)

    def test_megatron_fleet_health_rejected_with_clean_backend_error(self):
        """megatron + generation_fleet_health fails naming the backend.

        MegatronGeneration forwards ``worker_group`` to its policy, so
        _maybe_attach_fleet_health survives its shard-count read and reaches
        attach_fleet_health, whose base implementation rejects the backend by
        name -- not an AttributeError on the monitor's constructor args.
        """
        mc = _make_master_config(
            colocated=False, backend="megatron", megatron_enabled=True
        )
        mc.async_rl.generation_fleet_health.enabled = True
        policy = MagicMock(name="policy")
        policy.worker_group.dp_size = 2
        generation = MegatronGeneration(
            config=mc.policy,
            tokenizer=MagicMock(),
            policy=policy,
        )
        assert generation.worker_group is policy.worker_group

        with pytest.raises(
            NotImplementedError,
            match="not supported for the MegatronGeneration generation backend",
        ):
            sc_setup_mod._maybe_attach_fleet_health(generation, mc)


@pytest.mark.parametrize("packing", [False, True])
@pytest.mark.parametrize("logprobs", [False, True])
def test_forest_row_multiple_depends_on_packing(packing: bool, logprobs: bool) -> None:
    mc = _make_master_config(megatron_enabled=True)
    mc.policy.update(
        sequence_packing={"enabled": packing},
        dynamic_batching={"enabled": False},
        train_micro_batch_size=4,
        logprob_batch_size=6,
    )
    assert _forest_consumer_row_multiple(
        mc.policy, dp_size=2, logprobs_required=logprobs
    ) == (2 if packing else (24 if logprobs else 8))
    for invalid_dp in (0, -1, True):
        with pytest.raises(ValueError, match="positive"):
            _forest_consumer_row_multiple(
                mc.policy, dp_size=invalid_dp, logprobs_required=logprobs
            )
    mc.token_capture = TokenCaptureConfig(
        enabled=True, forest=ForestConfig(enabled=True)
    )
    mc.policy["dynamic_batching"]["enabled"] = True
    with pytest.raises(ValueError, match="non-interleaved Megatron"):
        check_single_controller(mc)
    mc.policy["dynamic_batching"]["enabled"] = False
    mc.policy["megatron_cfg"]["virtual_pipeline_model_parallel_size"] = 2
    with pytest.raises(ValueError, match="non-interleaved Megatron"):
        check_single_controller(mc)


@pytest.mark.parametrize("dynamic,group_multiple", [(False, 4), (True, 2)])
def test_automodel_dapo_accepts_aligned_multi_group_dispatches(
    patched_factories: dict[str, Any],
    dynamic: bool,
    group_multiple: int,
) -> None:
    register_omegaconf_resolvers()
    repo_root = Path(__file__).resolve().parents[3]
    raw = load_config(
        repo_root / "examples/configs/grpo_math_1B_automodel_single_controller.yaml"
    )
    raw.grpo.use_dynamic_sampling = True
    raw.grpo.num_generations_per_prompt = 2
    raw.policy.dynamic_batching.enabled = dynamic
    raw.policy.train_micro_batch_size = 2
    raw.policy.logprob_batch_size = 1
    master = MasterConfig.model_validate(OmegaConf.to_container(raw, resolve=True))
    trainer = patched_factories["fake_policy"]
    trainer.cfg = master.policy
    trainer.sharding_annotations.get_axis_size.return_value = 4
    with patch.object(sc_setup_mod, "RolloutManager") as rollout_manager:
        actor_args, _ = setup_single_controller(master, MagicMock(pad_token_id=0))
        assert actor_args.grpo_group_multiple == group_multiple
        trainer.run_all_workers_single_data.assert_any_call("validate_sc_moe_gates")
        assert rollout_manager.call_args.kwargs["filter_zero_variance_groups"]


def test_grpo_setup_rejects_a_chunk_cap_that_cannot_shard_across_policy_dp(
    patched_factories,
) -> None:
    """Setup reaches the guard, which the pure-function tests cannot show.

    The policy DP size is only known once the trainer is built, so the guard
    has to be wired into setup; without this, deleting that call leaves every
    test green.
    """
    mc = _make_master_config(megatron_enabled=True)
    mc.grpo.num_generations_per_prompt = 2
    mc.async_rl.min_groups_for_streaming_train = 1
    # 3 groups x 2 generations is 6 samples, which DP 4 cannot shard.
    mc.async_rl.max_groups_for_streaming_train = 3
    trainer = patched_factories["fake_policy"]
    trainer.cfg = mc.policy
    trainer.sharding_annotations.get_axis_size.return_value = 4
    patched_factories["setup_response_data"].return_value = (list(range(8)), None)

    with (
        patch.object(sc_setup_mod, "should_use_nemo_gym", return_value=True),
        patch.object(sc_setup_mod, "build_nemo_gym_actors", return_value=MagicMock()),
        patch.object(sc_setup_mod.ray, "get", return_value=None),
        pytest.raises(ValueError, match="max_groups_for_streaming_train"),
    ):
        setup_single_controller(mc, MagicMock(pad_token_id=0))


@pytest.mark.parametrize("forest_training", [False, True])
@pytest.mark.parametrize("supported_router", [False, True])
@pytest.mark.parametrize("packing", [False, True])
def test_forest_router_is_validated_before_rollout_manager(
    patched_factories, forest_training: bool, supported_router: bool, packing: bool
) -> None:
    mc = _make_master_config(megatron_enabled=True)
    mc.policy.update(
        sequence_packing={"enabled": packing},
        dynamic_batching={"enabled": False},
        train_micro_batch_size=1,
        logprob_batch_size=1,
    )
    mc.policy["generation"].update(
        model_name="test-model",
        stop_strings=None,
        stop_token_ids=None,
        top_k=None,
        vllm_cfg={"async_engine": True},
    )
    mc.token_capture = TokenCaptureConfig(
        enabled=True,
        forest=ForestConfig(enabled=True)
        if forest_training
        else ForestConfigDisabled(),
    )
    mc.async_rl.rollout_failure.min_step_batch_fraction = 1
    trainer = patched_factories["fake_policy"]
    trainer.cfg = mc.policy
    trainer.sharding_annotations.get_axis_size.return_value = 1
    patched_factories["setup_response_data"].return_value = (list(range(8)), None)
    capability = trainer.worker_group.run_all_workers_single_data.return_value
    events = []

    def check(refs):
        assert refs is capability
        events.append("validate_loaded_model")
        if not supported_router:
            raise ValueError("unsafe router")

    with (
        patch.object(sc_setup_mod, "should_use_nemo_gym", return_value=True),
        patch.object(sc_setup_mod, "build_nemo_gym_actors", return_value=MagicMock()),
        patch.object(sc_setup_mod.ray, "get", side_effect=check),
        patch(
            "nemo_rl.experience.rollout_reassembler_actor.create_rollout_reassembler_actors",
            return_value=[],
        ),
        patch.object(
            sc_setup_mod,
            "RolloutManager",
            side_effect=lambda **kw: events.append("rollout_manager"),
        ),
    ):
        if forest_training and not supported_router:
            with pytest.raises(ValueError, match="unsafe router"):
                setup_single_controller(mc, MagicMock(pad_token_id=0))
            assert events == ["validate_loaded_model"]
        else:
            setup_single_controller(mc, MagicMock(pad_token_id=0))
            assert events == (["validate_loaded_model"] if forest_training else []) + [
                "rollout_manager"
            ]
    if forest_training:
        trainer.worker_group.run_all_workers_single_data.assert_called_once_with(
            "configure_forest_router_padding"
        )
    else:
        trainer.worker_group.run_all_workers_single_data.assert_not_called()


def test_forest_step_row_multiple_follows_consumer_dp(patched_factories) -> None:
    mc = _make_master_config(megatron_enabled=True)
    mc.policy.update(
        sequence_packing={"enabled": True},
        dynamic_batching={"enabled": False},
        train_micro_batch_size=1,
        logprob_batch_size=1,
    )
    mc.policy["generation"].update(
        model_name="test-model",
        stop_strings=None,
        stop_token_ids=None,
        top_k=None,
        vllm_cfg={"async_engine": True},
    )
    mc.token_capture = TokenCaptureConfig(
        enabled=True,
        forest=ForestConfig(
            enabled=True,
            penalty_scope="all_segments",
            owner_failure_scope="row",
            mask_uncontinued_roots=True,
        ),
    )
    mc.async_rl.rollout_failure.min_step_batch_fraction = 1
    trainer = patched_factories["fake_policy"]
    trainer.cfg = mc.policy
    # Packed consumers pad to their data-parallel size.
    trainer.sharding_annotations.get_axis_size.return_value = 4
    patched_factories["setup_response_data"].return_value = (list(range(8)), None)
    with (
        patch.object(sc_setup_mod, "should_use_nemo_gym", return_value=True),
        patch.object(sc_setup_mod, "build_nemo_gym_actors", return_value=MagicMock()),
        patch.object(sc_setup_mod.ray, "get"),
        patch(
            "nemo_rl.experience.rollout_reassembler_actor.create_rollout_reassembler_actors",
            return_value=[],
        ) as create_finalizers,
        patch.object(sc_setup_mod, "RolloutManager"),
    ):
        actor_args, _ = setup_single_controller(mc, MagicMock(pad_token_id=0))
    assert actor_args.forest_step_row_multiple == 4
    finalizer_config = create_finalizers.call_args.args[1]
    assert finalizer_config.forest_penalty_scope == "all_segments"
    assert finalizer_config.owner_failure_scope == "row"
    assert finalizer_config.mask_uncontinued_roots


def test_forest_ppo_validates_policy_and_critic_before_rollout_manager(
    patched_factories,
) -> None:
    mc = _forest_ppo_config(_make_forest_master_config())
    mc.token_capture = TokenCaptureConfig(
        enabled=True, forest=ForestConfig(enabled=True)
    )
    trainer = patched_factories["fake_policy"]
    trainer.cfg = mc.policy
    trainer.sharding_annotations.get_axis_size.return_value = 1
    value = MagicMock(name="value")
    value.cfg = mc.value
    # Critic DP 3 makes the Forest multiple differ from the policy's (1).
    value.sharding_annotations.get_axis_size.return_value = 3
    patched_factories["setup_response_data"].return_value = (list(range(8)), None)
    trainer_check = trainer.worker_group.run_all_workers_single_data.return_value
    value_check = value.worker_group.run_all_workers_single_data.return_value
    events: list[Any] = []

    def rollout_manager(**kwargs):
        events.append("rollout_manager")

    with (
        patch.object(sc_setup_mod, "_build_value", return_value=(value, 0.0)),
        patch.object(sc_setup_mod, "build_nemo_gym_actors", return_value=MagicMock()),
        patch.object(sc_setup_mod.ray, "get", side_effect=events.append),
        patch.object(sc_setup_mod, "router_replay_enabled", return_value=False),
        patch(
            "nemo_rl.experience.rollout_reassembler_actor.create_rollout_reassembler_actors",
            return_value=[],
        ),
        patch.object(sc_setup_mod, "RolloutManager", side_effect=rollout_manager),
    ):
        actor_args, _ = setup_single_controller(mc, MagicMock(pad_token_id=0))
    assert events == [trainer_check, value_check, "rollout_manager"]
    assert actor_args.forest_step_row_multiple == 3
    for consumer in (trainer, value):
        consumer.worker_group.run_all_workers_single_data.assert_called_once_with(
            "configure_forest_router_padding"
        )


class TestAdaptiveLossRestore:
    def test_resume_restores_adaptive_ppo_clip_state(self, tmp_path, patched_factories):
        checkpoint_path = tmp_path / "step_3"
        checkpoint_path.mkdir()
        torch.save({}, checkpoint_path / "train_dataloader.pt")
        save_state = _save_state()
        save_state.cur_adaptive_ppo_clip_k = 0.5
        checkpointer = MagicMock()
        checkpointer.get_latest_checkpoint_path.return_value = str(checkpoint_path)
        checkpointer.load_training_info.return_value = vars(save_state)
        checkpointer.get_resume_paths.return_value = (None, None)
        patched_factories["ClippedPGLossFn"].side_effect = lambda cfg, **kwargs: (
            ClippedPGLossFn(cfg, **kwargs)
        )
        mc = _make_master_config(
            loss_cfg=ClippedPGLossConfig(
                use_importance_sampling_correction=True,
                force_on_policy_ratio=True,
                truncated_importance_sampling_type="adaptive-ppo-clip",
                truncated_importance_sampling_ratio=1.0,
                truncated_importance_sampling_ratio_min=0.5,
            )
        )

        with patch.object(sc_setup_mod, "CheckpointManager", return_value=checkpointer):
            actor_args, _ = setup_single_controller(mc, MagicMock(pad_token_id=0))

        assert actor_args.loss_fn.cur_adaptive_ppo_clip_k == 0.5


@pytest.mark.parametrize(
    ("megatron_enabled", "use_fused", "expected"),
    [(True, True, True), (True, False, False), (False, True, False)],
)
def test_loss_fn_receives_fused_linear_logprobs_flag(
    patched_factories, megatron_enabled, use_fused, expected
):
    """The worker emits per-token logprobs under the flag; the loss must expect them."""
    patched_factories["ClippedPGLossFn"].side_effect = lambda cfg, **kwargs: (
        ClippedPGLossFn(cfg, **kwargs)
    )
    mc = _make_master_config(megatron_enabled=megatron_enabled)
    mc.policy["megatron_cfg"]["use_fused_linear_logprobs"] = use_fused
    mc.policy["generation"].update(top_k=None, top_p=1.0, temperature=1.0)

    actor_args, _ = setup_single_controller(mc, MagicMock(pad_token_id=0))

    assert actor_args.loss_fn.use_fused_linear_logprobs is expected


def _gym_vllm_config(**kwargs: Any) -> MasterConfig:
    # One epoch of the patched 4-batch dataloader; more steps get clamped by the
    # dataset, which rebuilds the trainer.
    kwargs.setdefault("max_num_steps", 4)
    mc = TestSetup._gym_vllm_config(**kwargs)
    mc.policy["model_name"] = "test-model"
    return mc


class _RecordingTransport:
    """Stands in for HttpTransport: records what would cross to the generator's job."""

    in_process = False

    def __init__(self, info: Any) -> None:
        self.info = info
        self.calls: list[tuple[str, dict[str, Any]]] = []

    def call(self, operation: str, inputs: dict[str, Any]) -> Any:
        self.calls.append((operation, inputs))
        return self.info if operation == "describe" else None

    def submit(self, operation: str, inputs: dict[str, Any]) -> Future:
        future: Future = Future()
        future.set_result(self.call(operation, inputs))
        return future

    def close(self) -> None:
        pass


def test_setup_trains_against_a_remote_generator(patched_factories) -> None:
    """policy.generation.remote: connect instead of building, and hand over endpoints."""
    from nemo_rl.components.api import GeneratorAPI, GeneratorInfo, api_capabilities
    from nemo_rl.components.client import ComponentClient
    from nemo_rl.data_plane.interfaces import TQConnection, TQEndpoint

    mc = _gym_vllm_config()
    mc.env["should_use_nemo_gym"] = True
    mc.policy["generation"]["vllm_cfg"].update(
        {"async_engine": True, "expose_http_server": True}
    )
    mc.policy["generation"]["remote"] = {
        "endpoint": "http://gen-a.example.org:9000",
        "run_id": "run-1",
    }
    mc.token_capture.enabled = True
    patched_factories["setup_response_data"].return_value = (list(range(8)), None)
    transport = _RecordingTransport(
        GeneratorInfo(
            backend="vllm",
            model_name="test-model",
            world_size=2,
            capabilities=tuple(api_capabilities(GeneratorAPI)),
            openai_base_urls=("http://gen-a.example.org:8000/v1",),
        )
    )
    remote = ComponentClient(GeneratorAPI, transport)
    endpoint = TQEndpoint(
        role="TransferQueueController",
        server_id="controller",
        host="trainer.example.org",
        ports={"request": 5000},
    )
    connection = TQConnection(
        controller=endpoint, storage_units={}, storage_config={"num_storage_units": 1}
    )

    with (
        TestSetup._gym_patches(),
        patch.object(
            sc_setup_mod, "connect_remote_generator", return_value=remote
        ) as connect,
        patch(
            "nemo_rl.data_plane.adapters.transfer_queue.export_tq_connection",
            return_value=connection,
        ),
        patch.object(sc_setup_mod, "ray"),
        patch(
            "nemo_rl.experience.rollout_reassembler_actor.create_rollout_reassembler_actors",
            return_value=[MagicMock(name="finalizer_0")],
        ),
    ):
        actor_args, _ = setup_single_controller(mc, MagicMock(pad_token_id=0))
        # Read while the patch is active; leaving the block restores the real one.
        gym_kwargs = sc_setup_mod.build_nemo_gym_actors.call_args.kwargs

    # The generator is connected to, never built here, and the cluster holds no
    # inference GPUs.
    connect.assert_called_once_with(mc)
    patched_factories["_build_generation"].assert_not_called()
    assert patched_factories["_build_clusters"].call_args.kwargs == {
        "remote_generation": True
    }
    assert actor_args.gen_handle is remote
    # Gym reaches the generator's own OpenAI servers.
    assert gym_kwargs["base_urls"] == ["http://gen-a.example.org:8000/v1"]
    # Weights still go through a synchronizer, which is not attached to the client.
    weight_sync = patched_factories["create_weight_synchronizer"].return_value
    weight_sync.init_communicator.assert_called_once()
    assert (
        patched_factories["create_weight_synchronizer"].call_args.kwargs["generation"]
        is remote
    )
    # Token capture is sent as JSON, with this deployment's TQ endpoints.
    (capture,) = [
        inputs for op, inputs in transport.calls if op == "start_token_capture"
    ]
    dp_cfg = capture["dp_cfg"]
    assert json.loads(json.dumps(dp_cfg)) == dp_cfg
    assert dp_cfg["connection"]["controller"]["host"] == "trainer.example.org"
    assert dp_cfg["backend"] == mc.data_plane["backend"]
    assert capture["staging_partition"] == mc.token_capture.staging_partition


class TestStartupOverlap:
    """Startup work that setup overlaps with the generation and trainer builds."""

    def test_early_submit_starts_the_trainer_before_the_vllm_reserve(
        self, patched_factories
    ):
        mc = _gym_vllm_config()
        mc.cluster.segment_size = 1
        mc.async_rl.early_trainer_build = True
        patched_factories["setup_response_data"].return_value = (list(range(8)), None)
        trainer_started = threading.Event()
        trainer_started_before_reserve: list[bool] = []

        def build_trainer(*args: Any, **kwargs: Any):
            trainer_started.set()
            return patched_factories["fake_policy"], 0.0

        def build_generation(*args: Any, **kwargs: Any):
            # Blocks the reserve until the trainer starts; times out if it starts later.
            trainer_started_before_reserve.append(trainer_started.wait(timeout=5))
            return patched_factories["fake_gen"], 0.0

        patched_factories["_build_trainer"].side_effect = build_trainer
        patched_factories["_build_generation"].side_effect = build_generation

        with TestSetup._gym_patches():
            actor_args, _ = setup_single_controller(mc, MagicMock(pad_token_id=0))

        assert trainer_started_before_reserve == [True]
        patched_factories["_build_trainer"].assert_called_once()
        train_cluster = patched_factories["_build_clusters"].return_value[0]
        train_cluster.get_placement_groups.assert_called()
        assert actor_args.trainer_handle is patched_factories["fake_policy"]
        assert mc.policy["generation"]["model_name"] == "test-model"

    @staticmethod
    def _build_order(mc: MasterConfig, patched_factories) -> list[str]:
        patched_factories["setup_response_data"].return_value = (list(range(8)), None)
        order: list[str] = []

        def build_trainer(*args: Any, **kwargs: Any):
            order.append("trainer")
            return patched_factories["fake_policy"], 0.0

        def build_generation(*args: Any, **kwargs: Any):
            order.append("reserve")
            return patched_factories["fake_gen"], 0.0

        patched_factories["_build_trainer"].side_effect = build_trainer
        patched_factories["_build_generation"].side_effect = build_generation

        with TestSetup._gym_patches():
            setup_single_controller(mc, MagicMock(pad_token_id=0))
        return order

    def test_no_early_submit_by_default(self, patched_factories):
        mc = _gym_vllm_config()
        mc.cluster.segment_size = 1

        assert self._build_order(mc, patched_factories) == ["reserve", "trainer"]

    def test_no_early_submit_without_a_segment_size(self, patched_factories):
        mc = _gym_vllm_config()
        mc.async_rl.early_trainer_build = True

        assert self._build_order(mc, patched_factories) == ["reserve", "trainer"]

    def test_early_trainer_is_rebuilt_when_the_dataset_clamps_the_steps(
        self, patched_factories
    ):
        mc = _gym_vllm_config(
            megatron_enabled=True, max_num_steps=100, max_num_epochs=1
        )
        mc.cluster.segment_size = 1
        mc.async_rl.early_trainer_build = True
        patched_factories["setup_response_data"].return_value = (list(range(8)), None)

        with TestSetup._gym_patches():
            actor_args, _ = setup_single_controller(mc, MagicMock(pad_token_id=0))

        assert patched_factories["_build_trainer"].call_count == 2
        patched_factories["fake_policy"].shutdown.assert_called_once_with()
        assert mc.policy["megatron_cfg"]["train_iters"] == 4
        assert actor_args.trainer_handle is patched_factories["fake_policy"]

    def test_route_scan_hands_its_names_to_the_check(self, patched_factories):
        mc = _gym_vllm_config()
        patched_factories["setup_response_data"].return_value = (list(range(8)), None)
        fake_gym_shards = MagicMock(name="nemo_gym_shards")
        names = {"training": {"alpha"}, "validation": set()}

        with (
            TestSetup._gym_patches(fake_gym_shards),
            patch.object(
                sc_setup_mod, "collect_dataset_agent_names", return_value=names
            ) as mock_collect,
            patch.object(
                sc_setup_mod, "validate_dataset_agent_coverage"
            ) as mock_validate,
        ):
            setup_single_controller(mc, MagicMock(pad_token_id=0))

        datasets = {"training": list(range(8)), "validation": None}
        mock_collect.assert_called_once_with(datasets)
        mock_validate.assert_called_once_with(
            fake_gym_shards, datasets, agent_names=names
        )

    def test_vllm_generation_config_writes_are_idempotent(self):
        # The early submit applies them before the reserve applies them again.
        mc = _make_master_config(backend="vllm")
        mc.policy["model_name"] = "test-model"
        mc.policy["hf_config_overrides"] = {"rope_theta": 1.0}

        sc_setup_mod._apply_vllm_generation_config(mc)
        keys_after_first = set(mc.policy["generation"])
        sc_setup_mod._apply_vllm_generation_config(mc)

        assert set(mc.policy["generation"]) == keys_after_first
        assert mc.policy["generation"]["model_name"] == "test-model"
        assert mc.policy["generation"]["vllm_kwargs"] == {
            "hf_overrides": {"rope_theta": 1.0}
        }

    @staticmethod
    def _warmup_config() -> MasterConfig:
        mc = _make_master_config(megatron_enabled=True)
        mc.async_rl.trainer_warmup = TrainerWarmupConfig(enabled=True)
        # Read by AdvantageStageConfig, which the warm-up's step fields come from.
        mc.policy["generation"]["top_k"] = None
        mc.policy["generation"]["top_p"] = 1.0
        return mc

    def test_trainer_warmup_starts_once_the_trainer_is_built(
        self, patched_factories, capsys
    ):
        mc = self._warmup_config()
        fake_policy = patched_factories["fake_policy"]
        warmup_started = threading.Event()
        order: list[str] = []

        def start_warmup(*args: Any, **kwargs: Any) -> list[str]:
            warmup_started.set()
            return ["warmup_ref"]

        def build_generation(*args: Any, **kwargs: Any):
            # Generation stays down until the warm-up starts; times out without it.
            order.append(f"generation waited: {warmup_started.wait(timeout=5)}")
            return patched_factories["fake_gen"], 0.0

        real_get = sc_setup_mod.ray.get

        def get(refs: Any, *args: Any, **kwargs: Any) -> Any:
            if refs == ["warmup_ref"]:
                order.append("warmup waited")
                return [{"total_s": 1.0}]
            return real_get(refs, *args, **kwargs)

        fake_policy.start_warmup_first_pass.side_effect = start_warmup
        patched_factories["_build_generation"].side_effect = build_generation
        weight_sync = patched_factories["create_weight_synchronizer"].return_value
        weight_sync.init_communicator.side_effect = lambda: order.append(
            "init_communicator"
        )

        with patch.object(sc_setup_mod.ray, "get", side_effect=get):
            actor_args, _ = setup_single_controller(mc, MagicMock(pad_token_id=0))

        assert order == [
            "generation waited: True",
            "warmup waited",
            "init_communicator",
        ]
        fake_policy.start_warmup_first_pass.assert_called_once_with(
            patched_factories["ClippedPGLossFn"].return_value,
            train_fields=ANY,
            run_logprobs=True,
            seqlens=None,
        )
        assert actor_args.trainer_warmup_kwargs is None
        assert "Trainer warm-up (rank 0)" in capsys.readouterr().out

    def test_generation_up_first_leaves_the_warmup_to_the_controller(
        self, patched_factories
    ):
        mc = self._warmup_config()
        trainer_released = threading.Event()
        real_wait = sc_setup_mod.wait

        def build_trainer(*args: Any, **kwargs: Any):
            # Held until setup has seen generation finish first.
            assert trainer_released.wait(timeout=5)
            return patched_factories["fake_policy"], 0.0

        def wait_then_release(*args: Any, **kwargs: Any):
            done = real_wait(*args, **kwargs)
            trainer_released.set()
            return done

        patched_factories["_build_trainer"].side_effect = build_trainer

        with patch.object(sc_setup_mod, "wait", side_effect=wait_then_release):
            actor_args, _ = setup_single_controller(mc, MagicMock(pad_token_id=0))

        patched_factories["fake_policy"].start_warmup_first_pass.assert_not_called()
        stage_cfg = AdvantageStageConfig.from_master_config(mc)
        assert actor_args.trainer_warmup_kwargs == {
            "train_fields": stage_cfg.train_fields(mc),
            "run_logprobs": True,
            "seqlens": None,
        }


_REAL_QUANT_CONFIG = {"quant_method": "modelopt", "quant_algo": "NVFP4"}


class TestRealQuantSetup:
    """Real-quant vLLM is built after the trainer, from its ModelOpt export config."""

    @staticmethod
    def _real_quant(mc: MasterConfig, fake_policy: Any) -> MasterConfig:
        mc.policy["model_name"] = "test-model"
        mc.policy["quant_cfg"] = "NVFP4_DEFAULT_CFG"
        mc.policy["generation"].update(quant_cfg=None, real_quant=True)
        mc.policy["generation"]["vllm_cfg"].update(
            kv_cache_dtype="auto", load_format="dummy"
        )
        fake_policy.get_real_quantization_config.return_value = dict(_REAL_QUANT_CONFIG)
        return mc

    @staticmethod
    def _record_order(patched_factories) -> list[tuple[str, Any]]:
        order: list[tuple[str, Any]] = []

        def build_trainer(*args: Any, **kwargs: Any):
            order.append(("trainer", None))
            return patched_factories["fake_policy"], 0.0

        def build_generation(*args: Any, **kwargs: Any):
            order.append(("generation", kwargs))
            return patched_factories["fake_gen"], 0.0

        patched_factories["_build_trainer"].side_effect = build_trainer
        patched_factories["_build_generation"].side_effect = build_generation
        return order

    def test_without_gym_vllm_is_built_after_the_trainer_with_its_config(
        self, patched_factories
    ):
        mc = self._real_quant(
            _make_master_config(backend="vllm", megatron_enabled=True),
            patched_factories["fake_policy"],
        )
        order = self._record_order(patched_factories)

        setup_single_controller(mc, MagicMock(pad_token_id=0))

        assert [name for name, _ in order] == ["trainer", "generation"]
        assert order[1][1]["quantization_config"] == _REAL_QUANT_CONFIG

    def test_with_gym_the_vllm_reserve_follows_the_trainer(self, patched_factories):
        mc = self._real_quant(
            _gym_vllm_config(megatron_enabled=True), patched_factories["fake_policy"]
        )
        patched_factories["setup_response_data"].return_value = (list(range(8)), None)
        order = self._record_order(patched_factories)

        with TestSetup._gym_patches():
            actor_args, _ = setup_single_controller(mc, MagicMock(pad_token_id=0))

        assert [name for name, _ in order] == ["trainer", "generation"]
        reserve_kwargs = order[1][1]
        assert reserve_kwargs["defer_model_load"] is True
        assert reserve_kwargs["quantization_config"] == _REAL_QUANT_CONFIG
        patched_factories["fake_gen"].load_and_start.assert_called_once_with()
        assert actor_args.trainer_handle is patched_factories["fake_policy"]

    def test_a_failed_trainer_build_fails_setup_before_vllm(self, patched_factories):
        mc = self._real_quant(
            _gym_vllm_config(megatron_enabled=True), patched_factories["fake_policy"]
        )
        patched_factories["setup_response_data"].return_value = (list(range(8)), None)
        patched_factories["_build_trainer"].side_effect = RuntimeError(
            "trainer build failed"
        )

        with (
            TestSetup._gym_patches(),
            pytest.raises(RuntimeError, match="trainer build failed"),
        ):
            setup_single_controller(mc, MagicMock(pad_token_id=0))

        patched_factories["_build_generation"].assert_not_called()

    def test_a_failed_generation_load_shuts_down_the_started_gym(
        self, patched_factories
    ):
        mc = self._real_quant(
            _gym_vllm_config(megatron_enabled=True), patched_factories["fake_policy"]
        )
        patched_factories["setup_response_data"].return_value = (list(range(8)), None)
        patched_factories["fake_gen"].load_and_start.side_effect = RuntimeError(
            "vLLM load failed"
        )
        gym_shards = MagicMock(name="nemo_gym_shards")

        with (
            TestSetup._gym_patches(gym_shards),
            pytest.raises(RuntimeError, match="vLLM load failed"),
        ):
            setup_single_controller(mc, MagicMock(pad_token_id=0))

        gym_shards.shutdown.assert_called_once()

    @pytest.mark.parametrize("early_trainer_build", [False, True])
    def test_with_gym_the_dataset_loads_before_the_only_trainer_build(
        self, patched_factories, early_trainer_build: bool
    ):
        """Real quant turns off the dataset-load overlap: a clamp found after the
        trainer build would rebuild it, and an early build would build it twice."""
        # 8 steps over the patched 4-batch dataloader, so the clamp binds.
        mc = self._real_quant(
            _gym_vllm_config(megatron_enabled=True, max_num_steps=8),
            patched_factories["fake_policy"],
        )
        mc.async_rl.early_trainer_build = early_trainer_build
        mc.cluster.segment_size = 1
        order: list[str] = []

        def build_trainer(*args: Any, **kwargs: Any):
            order.append("trainer")
            return patched_factories["fake_policy"], 0.0

        def setup_response_data(*args: Any, **kwargs: Any):
            order.append("dataset")
            return list(range(8)), None

        patched_factories["_build_trainer"].side_effect = build_trainer
        patched_factories["setup_response_data"].side_effect = setup_response_data

        with TestSetup._gym_patches():
            setup_single_controller(mc, MagicMock(pad_token_id=0))

        assert order == ["dataset", "trainer"]

    def test_ppo_reads_the_config_from_the_trainer_on_gpu(self, patched_factories):
        """A shared critic offloads the trainer while it builds."""
        mc = self._real_quant(
            _ppo_master_config(megatron_enabled=True),
            patched_factories["fake_policy"],
        )
        order = self._record_order(patched_factories)
        policy = patched_factories["fake_policy"]
        on_gpu = [True]
        policy.offload_to_cpu.side_effect = lambda: on_gpu.__setitem__(0, False)
        policy.prepare_for_training.side_effect = lambda: on_gpu.__setitem__(0, True)

        def get_real_quantization_config() -> dict[str, Any]:
            assert on_gpu[0], "read from an offloaded trainer"
            return dict(_REAL_QUANT_CONFIG)

        policy.get_real_quantization_config.side_effect = get_real_quantization_config

        with (
            patch.object(sc_setup_mod, "_build_value", return_value=(MagicMock(), 0.0)),
            patch.object(
                sc_setup_mod, "resolve_ppo_chunk_alignment", return_value=(1, 0)
            ),
        ):
            setup_single_controller(mc, MagicMock(pad_token_id=0))

        policy.offload_to_cpu.assert_called()
        assert [name for name, _ in order] == ["trainer", "generation"]
        assert order[1][1]["quantization_config"] == _REAL_QUANT_CONFIG

    @staticmethod
    def _vllm_config_with_user_quantization_config(
        user_config: Optional[dict[str, Any]],
    ) -> MasterConfig:
        mc = _make_master_config(backend="vllm")
        mc.policy["model_name"] = "test-model"
        if user_config is not None:
            mc.policy["hf_config_overrides"] = {"quantization_config": user_config}
        return mc

    @pytest.mark.parametrize("user_config", [None, _REAL_QUANT_CONFIG])
    def test_injection_survives_the_policy_override_merge(
        self, user_config: Optional[dict[str, Any]]
    ):
        mc = self._vllm_config_with_user_quantization_config(user_config)

        with patch("nemo_rl.models.generation.vllm.VllmGeneration") as vllm_generation:
            sc_setup_mod._build_generation(
                MagicMock(), mc, quantization_config=dict(_REAL_QUANT_CONFIG)
            )

        hf_overrides = vllm_generation.call_args.kwargs["config"]["vllm_kwargs"][
            "hf_overrides"
        ]
        assert hf_overrides["quantization_config"] == _REAL_QUANT_CONFIG

    def test_a_conflicting_policy_override_is_rejected(self):
        """The merge copies policy hf_config_overrides into vLLM's hf_overrides, so a
        differing user quantization_config must fail rather than be deep-merged into
        the trainer's config."""
        mc = self._vllm_config_with_user_quantization_config({"x": 1})

        with (
            patch("nemo_rl.models.generation.vllm.VllmGeneration") as vllm_generation,
            pytest.raises(ValueError, match="conflicts"),
        ):
            sc_setup_mod._build_generation(
                MagicMock(), mc, quantization_config=dict(_REAL_QUANT_CONFIG)
            )

        vllm_generation.assert_not_called()


class TestTrainerWarmupKwargs:
    """Setup decides once whether the trainer warm-up runs, and prints why not."""

    @staticmethod
    def _master_config(
        *,
        enabled: bool = True,
        megatron: bool = True,
        colocated: bool = False,
        score_centering: bool = False,
        sampler_replay: bool = False,
    ) -> Any:
        return SimpleNamespace(
            policy={
                "megatron_cfg": {"enabled": megatron},
                "generation": {
                    "colocated": {"enabled": colocated},
                    "sampler_replay": {"enabled": sampler_replay},
                },
            },
            loss_fn=SimpleNamespace(score_centering=score_centering),
            async_rl=SimpleNamespace(
                trainer_warmup=TrainerWarmupConfig(enabled=enabled, seqlens=[64])
            ),
        )

    @staticmethod
    def _use_stage(monkeypatch, **overrides: Any) -> None:
        stage_cfg = SimpleNamespace(
            **{
                "is_ppo": False,
                "teacher_logprobs_required": False,
                "policy_logprobs_required": True,
                "algo": SimpleNamespace(max_num_steps=10),
                "train_fields": lambda master_config: ("input_ids", "sample_mask"),
                **overrides,
            }
        )
        monkeypatch.setattr(
            sc_setup_mod.AdvantageStageConfig,
            "from_master_config",
            lambda master_config: stage_cfg,
        )

    def test_off_returns_none_quietly(self, capsys):
        kwargs = sc_setup_mod._trainer_warmup_kwargs(
            self._master_config(enabled=False), current_step=0
        )

        assert kwargs is None
        assert capsys.readouterr().out == ""

    @pytest.mark.parametrize(
        ("config", "stage", "current_step", "reason"),
        [
            ({"megatron": False}, {}, 0, "the trainer is not Megatron"),
            ({"colocated": True}, {}, 0, "generation shares the trainer's GPUs"),
            ({}, {"is_ppo": True}, 0, "PPO steps are not covered"),
            (
                {},
                {"teacher_logprobs_required": True},
                0,
                "on-policy distillation is not covered",
            ),
            ({"score_centering": True}, {}, 0, "score centering is not covered"),
            ({"sampler_replay": True}, {}, 0, "sampler replay is not covered"),
            ({}, {}, 10, "no train step is left"),
        ],
        ids=[
            "not-megatron",
            "colocated",
            "ppo",
            "opd",
            "score-centering",
            "sampler-replay",
            "no-step-left",
        ],
    )
    def test_skipped_where_it_does_not_apply(
        self, monkeypatch, capsys, config, stage, current_step, reason
    ):
        self._use_stage(monkeypatch, **stage)

        kwargs = sc_setup_mod._trainer_warmup_kwargs(
            self._master_config(**config), current_step=current_step
        )

        assert kwargs is None
        assert f"Trainer warm-up skipped: {reason}." in capsys.readouterr().out

    def test_applies_with_the_step_fields_and_seqlens(self, monkeypatch):
        self._use_stage(monkeypatch)

        kwargs = sc_setup_mod._trainer_warmup_kwargs(
            self._master_config(), current_step=0
        )

        assert kwargs == {
            "train_fields": ("input_ids", "sample_mask"),
            "run_logprobs": True,
            "seqlens": [64],
        }


class TestNativeTQRecoverySetup:
    def test_simple_storage_setup_loads_tq_before_creating_controller_client(
        self, tmp_path, patched_factories
    ):
        checkpoint_path = tmp_path / "step_3"
        (checkpoint_path / DATA_PLANE_CHECKPOINT_DIR).mkdir(parents=True)
        (checkpoint_path / REPLAY_BUFFER_METADATA_FILENAME).touch()
        torch.save({}, checkpoint_path / "train_dataloader.pt")
        save_state = _save_state()
        policy = patched_factories["fake_policy"]
        events: list[str] = []
        policy.load_data_plane_checkpoint.side_effect = lambda checkpoint_dir: (
            events.append("load") or _native_tq_metadata()
        )
        patched_factories["build_data_plane_client"].side_effect = (
            lambda *args, **kwargs: (
                events.append("build") or MagicMock(name="dp_client")
            )
        )
        checkpointer = MagicMock()
        checkpointer.get_latest_checkpoint_path.return_value = str(checkpoint_path)
        checkpointer.load_training_info.return_value = vars(save_state)
        checkpointer.get_resume_paths.return_value = (None, None)
        mc = _make_master_config()
        mc.data_plane["backend"] = "simple"

        with patch.object(sc_setup_mod, "CheckpointManager", return_value=checkpointer):
            actor_args, _ = setup_single_controller(mc, MagicMock(pad_token_id=0))

        assert events == ["load", "build"]
        assert actor_args.data_plane_checkpoint_metadata == _native_tq_metadata()
        assert actor_args.rollout_checkpoint_load_metrics["tq_load_seconds"] >= 0

    @pytest.mark.parametrize("save_enabled", [False, True])
    def test_mooncake_setup_defers_restore_and_warmup_decision_to_actor(
        self, tmp_path, patched_factories, save_enabled
    ):
        checkpoint_path = tmp_path / "step_3"
        (checkpoint_path / DATA_PLANE_CHECKPOINT_DIR).mkdir(parents=True)
        (checkpoint_path / REPLAY_BUFFER_METADATA_FILENAME).touch()
        torch.save({}, checkpoint_path / "train_dataloader.pt")
        save_state = _save_state()
        policy = patched_factories["fake_policy"]
        dp_client = MagicMock(name="dp_client")
        events: list[str] = []
        policy.load_data_plane_checkpoint.side_effect = lambda checkpoint_dir: (
            events.append("load") or _native_tq_metadata()
        )
        patched_factories["build_data_plane_client"].side_effect = (
            lambda *args, **kwargs: events.append("build") or dp_client
        )
        checkpointer = MagicMock()
        checkpointer.get_latest_checkpoint_path.return_value = str(checkpoint_path)
        checkpointer.load_training_info.return_value = vars(save_state)
        checkpointer.get_resume_paths.return_value = (None, None)
        mc = _make_master_config()
        mc.data_plane["backend"] = "mooncake_cpu"
        mc.checkpointing.enabled = save_enabled
        mc.checkpointing.save_data_plane = save_enabled

        with patch.object(sc_setup_mod, "CheckpointManager", return_value=checkpointer):
            actor_args, _ = setup_single_controller(mc, MagicMock(pad_token_id=0))

        assert events == ["build"]
        assert (
            patched_factories["_build_trainer"].call_args.kwargs["checkpointing"]
            is True
        )
        policy.load_data_plane_checkpoint.assert_not_called()
        dp_client.register_partition.assert_not_called()
        assert actor_args.last_checkpoint_path == str(checkpoint_path)
        assert not actor_args.restored_from_rollout_snapshot
        assert actor_args.data_plane_checkpoint_metadata is None
        assert "tq_load_seconds" not in actor_args.rollout_checkpoint_load_metrics

    def test_mooncake_periodic_snapshot_path_waits_for_finalizer_clients(
        self, tmp_path, patched_factories
    ):
        trainer_checkpoint = tmp_path / "checkpoints" / "step_3"
        snapshot_path = trainer_checkpoint / "rollout_snapshots" / "snapshot_000007"
        save_state = _save_state()
        checkpointer = MagicMock()
        checkpointer.checkpoint_dir = tmp_path / "checkpoints"
        checkpointer.get_latest_checkpoint_path.return_value = str(trainer_checkpoint)
        checkpointer.load_training_info.return_value = vars(save_state)
        checkpointer.get_resume_paths.return_value = (None, None)
        resolved_snapshot = SimpleNamespace(
            path=snapshot_path,
            manifest=SimpleNamespace(
                current_epoch=2,
                sampler_dispatch_index=7,
                next_nemo_gym_task_index=None,
            ),
        )

        mc = _make_master_config(colocated=False, backend="vllm")
        mc.data_plane["backend"] = "mooncake_cpu"
        mc.checkpointing.checkpoint_dir = str(tmp_path / "checkpoints")
        mc.checkpointing.enabled = True
        mc.checkpointing.save_data_plane = True
        mc.checkpointing.save_period = 1
        mc.policy["generation"].update(
            {
                "model_name": "test-model",
                "stop_strings": None,
                "stop_token_ids": None,
                "top_k": None,
                "vllm_cfg": {"async_engine": True},
            }
        )
        mc.token_capture.enabled = True
        mc.rollout_checkpointing = RolloutCheckpointConfig(
            snapshot_attempt_interval_s=1.0,
            restore_mode="latest",
        )
        patched_factories["setup_response_data"].return_value = (
            list(range(8)),
            None,
        )

        ready_ref = object()
        ready_remote = MagicMock(return_value=ready_ref)
        finalizer = SimpleNamespace(__ray_ready__=SimpleNamespace(remote=ready_remote))
        with (
            patch.object(sc_setup_mod, "CheckpointManager", return_value=checkpointer),
            patch.object(
                sc_setup_mod,
                "resolve_latest_snapshot",
                return_value=resolved_snapshot,
            ) as resolve_latest,
            patch.object(sc_setup_mod, "load_dataloader_state") as load_dataloader,
            patch.object(sc_setup_mod, "should_use_nemo_gym", return_value=True),
            patch.object(
                sc_setup_mod, "build_nemo_gym_actors", return_value=MagicMock()
            ),
            patch(
                "nemo_rl.experience.rollout_reassembler_actor."
                "create_rollout_reassembler_actors",
                return_value=[finalizer],
            ),
            patch.object(sc_setup_mod.ray, "get", return_value=[True]) as ray_get,
        ):
            actor_args, _ = setup_single_controller(
                mc,
                MagicMock(pad_token_id=0),
            )

        resolve_latest.assert_called_once_with(
            trainer_checkpoint,
            expected_train_step=3,
            expected_trainer_version=3,
            expected_bootstrap_fingerprint=None,
        )
        load_dataloader.assert_called_once_with(
            patched_factories["dataloader"],
            str(snapshot_path),
            mc.data,
        )
        ready_remote.assert_called_once_with()
        ray_get.assert_called_once_with([ready_ref])
        patched_factories["fake_policy"].load_data_plane_checkpoint.assert_not_called()
        actor_args.dp_client.register_partition.assert_not_called()
        assert actor_args.last_checkpoint_path == str(snapshot_path)
        assert actor_args.restored_from_rollout_snapshot
        assert actor_args.data_plane_checkpoint_metadata is None
        assert actor_args.save_state.current_epoch == 2
        assert actor_args.save_state.sampler_dispatch_index == 7

    def test_loads_authoritative_tq_checkpoint_when_metadata_file_exists(
        self, tmp_path
    ):
        checkpoint_path = tmp_path / "step_3"
        (checkpoint_path / DATA_PLANE_CHECKPOINT_DIR).mkdir(parents=True)
        (checkpoint_path / REPLAY_BUFFER_METADATA_FILENAME).touch()
        policy = MagicMock()
        metadata = _native_tq_metadata()
        policy.load_data_plane_checkpoint.return_value = metadata
        save_state = _save_state()

        restored = sc_setup_mod._maybe_restore_native_data_plane_checkpoint(
            load_checkpoint=policy.load_data_plane_checkpoint,
            last_checkpoint_path=str(checkpoint_path),
            save_state=save_state,
            partition_id="rollout_data",
            sampler_name="in_order",
            loss_normalization="global_token_mean",
        )

        assert restored == metadata
        policy.load_data_plane_checkpoint.assert_called_once_with(
            checkpoint_path / DATA_PLANE_CHECKPOINT_DIR
        )

    def test_validates_trainer_version_independently_from_train_step(self, tmp_path):
        checkpoint_path = tmp_path / "step_3"
        (checkpoint_path / DATA_PLANE_CHECKPOINT_DIR).mkdir(parents=True)
        (checkpoint_path / REPLAY_BUFFER_METADATA_FILENAME).touch()
        policy = MagicMock()
        metadata = _native_tq_metadata(step=3, trainer_version=7)
        policy.load_data_plane_checkpoint.return_value = metadata

        restored = sc_setup_mod._maybe_restore_native_data_plane_checkpoint(
            load_checkpoint=policy.load_data_plane_checkpoint,
            last_checkpoint_path=str(checkpoint_path),
            save_state=_save_state(trainer_version=7),
            partition_id="rollout_data",
            sampler_name="in_order",
            loss_normalization="global_token_mean",
        )

        assert restored == metadata

    def test_legacy_replay_checkpoint_is_rejected(self, tmp_path):
        checkpoint_path = tmp_path / "step_3"
        checkpoint_path.mkdir()
        (checkpoint_path / LEGACY_REPLAY_BUFFER_FILENAME).touch()
        policy = MagicMock()

        with pytest.raises(RuntimeError, match="legacy replay_buffer.pt"):
            sc_setup_mod._maybe_restore_native_data_plane_checkpoint(
                load_checkpoint=policy.load_data_plane_checkpoint,
                last_checkpoint_path=str(checkpoint_path),
                save_state=_save_state(),
                partition_id="rollout_data",
                sampler_name="in_order",
                loss_normalization="global_token_mean",
            )

        policy.load_data_plane_checkpoint.assert_not_called()

    @pytest.mark.parametrize(
        "field,value,error",
        [
            ("replay_manifest_digest", None, "missing replay_manifest_digest"),
            ("replay_manifest_digest", "", "missing replay_manifest_digest"),
            ("replay_group_count", None, "invalid replay_group_count"),
            ("replay_group_count", -1, "invalid replay_group_count"),
        ],
    )
    def test_rejects_tq_checkpoint_without_a_valid_replay_index(
        self, tmp_path, field, value, error
    ):
        checkpoint_path = tmp_path / "step_3"
        (checkpoint_path / DATA_PLANE_CHECKPOINT_DIR).mkdir(parents=True)
        (checkpoint_path / REPLAY_BUFFER_METADATA_FILENAME).touch()
        metadata = _native_tq_metadata()
        if value is None:
            del metadata[field]
        else:
            metadata[field] = value

        with pytest.raises(ValueError, match=error):
            sc_setup_mod._maybe_restore_native_data_plane_checkpoint(
                load_checkpoint=MagicMock(return_value=metadata),
                last_checkpoint_path=str(checkpoint_path),
                save_state=_save_state(),
                partition_id="rollout_data",
                sampler_name="in_order",
                loss_normalization="global_token_mean",
            )

    def test_checkpoint_without_replay_artifacts_does_not_load_tq(
        self, tmp_path, capsys
    ):
        checkpoint_path = tmp_path / "step_3"
        checkpoint_path.mkdir()
        policy = MagicMock()

        restored = sc_setup_mod._maybe_restore_native_data_plane_checkpoint(
            load_checkpoint=policy.load_data_plane_checkpoint,
            last_checkpoint_path=str(checkpoint_path),
            save_state=_save_state(),
            partition_id="rollout_data",
            sampler_name="in_order",
            loss_normalization="global_token_mean",
        )

        assert restored is None
        policy.load_data_plane_checkpoint.assert_not_called()
        output = capsys.readouterr().out
        assert REPLAY_BUFFER_METADATA_FILENAME in output
        assert "matching TQ checkpoint will not be loaded" in output
        assert "dataloader cursor is still restored" in output
        assert "buffered at checkpoint time will be discarded" in output

    def test_metadata_file_requires_matching_tq_directory(self, tmp_path):
        checkpoint_path = tmp_path / "step_3"
        checkpoint_path.mkdir()
        (checkpoint_path / REPLAY_BUFFER_METADATA_FILENAME).touch()

        with pytest.raises(FileNotFoundError, match="matching native TQ checkpoint"):
            sc_setup_mod._maybe_restore_native_data_plane_checkpoint(
                load_checkpoint=MagicMock(),
                last_checkpoint_path=str(checkpoint_path),
                save_state=_save_state(),
                partition_id="rollout_data",
                sampler_name="in_order",
                loss_normalization="global_token_mean",
            )

    def test_rejects_tq_checkpoint_from_different_training_step(self, tmp_path):
        checkpoint_path = tmp_path / "step_3"
        (checkpoint_path / DATA_PLANE_CHECKPOINT_DIR).mkdir(parents=True)
        (checkpoint_path / REPLAY_BUFFER_METADATA_FILENAME).touch()
        policy = MagicMock()
        policy.load_data_plane_checkpoint.return_value = _native_tq_metadata(step=2)

        with pytest.raises(ValueError, match="does not match the trainer checkpoint"):
            sc_setup_mod._maybe_restore_native_data_plane_checkpoint(
                load_checkpoint=policy.load_data_plane_checkpoint,
                last_checkpoint_path=str(checkpoint_path),
                save_state=_save_state(),
                partition_id="rollout_data",
                sampler_name="in_order",
                loss_normalization="global_token_mean",
            )

    @pytest.mark.parametrize(
        ("saved", "current"),
        [
            # Same teachers, renumbered: every buffered row's teacher_index now
            # names the other checkpoint.
            (["ckpt-a", "ckpt-b"], ["ckpt-b", "ckpt-a"]),
            # A teacher dropped, so index 1 no longer resolves at all.
            (["ckpt-a", "ckpt-b"], ["ckpt-a"]),
            # Written before opd_full tagged rows, resumed into a run that
            # expects tags.
            (None, ["ckpt-a"]),
            # Written with tags, resumed into a run that would ignore them.
            (["ckpt-a"], None),
        ],
    )
    def test_rejects_tq_checkpoint_written_under_another_teacher_set(
        self, tmp_path, saved, current
    ):
        checkpoint_path = tmp_path / "step_3"
        (checkpoint_path / DATA_PLANE_CHECKPOINT_DIR).mkdir(parents=True)
        (checkpoint_path / REPLAY_BUFFER_METADATA_FILENAME).touch()
        metadata = _native_tq_metadata()
        if saved is not None:
            metadata["opd_full_teacher_checkpoints"] = saved
        policy = MagicMock()
        policy.load_data_plane_checkpoint.return_value = metadata

        with pytest.raises(ValueError, match="different opd_full teacher set"):
            sc_setup_mod._maybe_restore_native_data_plane_checkpoint(
                load_checkpoint=policy.load_data_plane_checkpoint,
                last_checkpoint_path=str(checkpoint_path),
                save_state=_save_state(),
                partition_id="rollout_data",
                sampler_name="in_order",
                loss_normalization="global_token_mean",
                opd_full_teacher_checkpoints=current,
            )

    def test_accepts_tq_checkpoint_with_the_same_teacher_numbering(self, tmp_path):
        checkpoint_path = tmp_path / "step_3"
        (checkpoint_path / DATA_PLANE_CHECKPOINT_DIR).mkdir(parents=True)
        (checkpoint_path / REPLAY_BUFFER_METADATA_FILENAME).touch()
        metadata = _native_tq_metadata()
        metadata["opd_full_teacher_checkpoints"] = ["ckpt-a", "ckpt-b"]
        policy = MagicMock()
        policy.load_data_plane_checkpoint.return_value = metadata

        restored = sc_setup_mod._maybe_restore_native_data_plane_checkpoint(
            load_checkpoint=policy.load_data_plane_checkpoint,
            last_checkpoint_path=str(checkpoint_path),
            save_state=_save_state(),
            partition_id="rollout_data",
            sampler_name="in_order",
            loss_normalization="global_token_mean",
            opd_full_teacher_checkpoints=["ckpt-a", "ckpt-b"],
        )

        assert restored == metadata

    @pytest.mark.parametrize(
        ("saved", "current"),
        [
            ("global_token_mean", "sequence_mean"),
            ("sequence_mean", "global_token_mean"),
            # Written before the field existed, so it can only have been one
            # of the two original modes.
            (None, "group_token_mean"),
        ],
    )
    def test_rejects_tq_checkpoint_written_under_another_loss_normalization(
        self, tmp_path, saved, current
    ):
        checkpoint_path = tmp_path / "step_3"
        (checkpoint_path / DATA_PLANE_CHECKPOINT_DIR).mkdir(parents=True)
        (checkpoint_path / REPLAY_BUFFER_METADATA_FILENAME).touch()
        metadata = _native_tq_metadata()
        if saved is not None:
            metadata["loss_normalization"] = saved
        policy = MagicMock()
        policy.load_data_plane_checkpoint.return_value = metadata

        with pytest.raises(ValueError, match="new checkpoint_dir"):
            sc_setup_mod._maybe_restore_native_data_plane_checkpoint(
                load_checkpoint=policy.load_data_plane_checkpoint,
                last_checkpoint_path=str(checkpoint_path),
                save_state=_save_state(),
                partition_id="rollout_data",
                sampler_name="in_order",
                loss_normalization=current,
            )

    @pytest.mark.parametrize(
        ("saved", "current"),
        [
            ("sequence_mean", "sequence_mean"),
            (None, "global_token_mean"),
            (None, "sequence_mean"),
        ],
    )
    def test_accepts_tq_checkpoint_with_a_compatible_loss_normalization(
        self, tmp_path, saved, current
    ):
        checkpoint_path = tmp_path / "step_3"
        (checkpoint_path / DATA_PLANE_CHECKPOINT_DIR).mkdir(parents=True)
        (checkpoint_path / REPLAY_BUFFER_METADATA_FILENAME).touch()
        metadata = _native_tq_metadata()
        if saved is not None:
            metadata["loss_normalization"] = saved
        policy = MagicMock()
        policy.load_data_plane_checkpoint.return_value = metadata

        restored = sc_setup_mod._maybe_restore_native_data_plane_checkpoint(
            load_checkpoint=policy.load_data_plane_checkpoint,
            last_checkpoint_path=str(checkpoint_path),
            save_state=_save_state(),
            partition_id="rollout_data",
            sampler_name="in_order",
            loss_normalization=current,
        )

        assert restored == metadata


# ── Full-vocabulary MOPD (on_policy_distillation.full) ──────────────────────

_FULLVOCAB_RECIPE = (
    "mopd-qwen3-1.7b-3n8g-megatron-pack-single-controller-fullvocab.yaml"
)


def _load_fullvocab_master_config(
    recipe_name: str = _FULLVOCAB_RECIPE,
) -> MasterConfig:
    register_omegaconf_resolvers()
    repo_root = Path(__file__).resolve().parents[3]
    recipe = repo_root / "examples/configs/recipes/llm" / recipe_name
    resolved = OmegaConf.to_container(load_config(recipe), resolve=True)
    assert isinstance(resolved, dict)
    return MasterConfig.model_validate(resolved)


class TestOPDFullValidation:
    """Check full-vocabulary OPD settings before training."""

    @pytest.mark.parametrize("full_vocab", [False, True])
    def test_advantage_stage_config_derives_full_vocab_mode(self, full_vocab):
        config = _load_fullvocab_master_config()
        config.on_policy_distillation.full.enabled = full_vocab
        config.grpo.seq_logprob_error_threshold = 2.0

        stage_config = AdvantageStageConfig.from_master_config(config)

        assert stage_config.opd_full_enabled == full_vocab
        assert stage_config.algo.seq_logprob_error_threshold == 2.0

    @pytest.mark.parametrize(
        ("top_k", "top_p", "expected_warning"),
        [
            (20, 1.0, True),
            (None, 0.95, True),
            (20, 0.95, True),
            (None, 1.0, False),
            (-1, 1.0, False),
            (0, 1.0, False),
        ],
    )
    def test_rollout_filtering_warns_without_changing_config(
        self,
        top_k: int | None,
        top_p: float,
        expected_warning: bool,
        recwarn: pytest.WarningsRecorder,
    ) -> None:
        config = _load_fullvocab_master_config()
        generation_config = config.policy["generation"]
        generation_config.update(top_k=top_k, top_p=top_p)

        _warn_opd_full_config(config)

        assert len(recwarn) == int(expected_warning)
        if expected_warning:
            message = str(recwarn[0].message)
            assert "does not apply top-k/top-p filtering to policy logprobs" in message
            assert "still applied during rollout" in message
        assert (generation_config["top_k"], generation_config["top_p"]) == (
            top_k,
            top_p,
        )

    def test_is_a_no_op_when_full_is_absent(
        self, recwarn: pytest.WarningsRecorder
    ) -> None:
        config = _load_fullvocab_master_config()
        config.on_policy_distillation.full = None
        config.policy["generation"].update(top_k=20, top_p=0.95)
        _warn_opd_full_config(config)
        assert not recwarn

    def test_rejects_fused_linear_logprobs(self):
        """The fused forward bypasses output_layer, so the capture hook never fires."""
        config = _load_fullvocab_master_config()
        config.policy["megatron_cfg"]["use_fused_linear_logprobs"] = True
        with pytest.raises(ValueError, match="use_fused_linear_logprobs"):
            check_incompatible_config(config, entrypoint=EntryPoint.SINGLE_CONTROLLER)

    def test_rejects_fused_packing_loss(self):
        """prepare_packed_loss_input only supports LossInputType.LOGPROB.

        Without this check the run dies inside the first training forward, and
        a real production MOPD config (nemo_gym/nemotron-3-ultra) already sets
        ``fuse_loss: true``.
        """
        config = _load_fullvocab_master_config()
        config.policy["sequence_packing"]["enabled"] = True
        config.policy["sequence_packing"]["fuse_loss"] = True
        with pytest.raises(ValueError, match="fuse_loss"):
            check_policy_compatibility(config, entrypoint=EntryPoint.SINGLE_CONTROLLER)

    def test_allows_more_than_one_teacher_checkpoint(self):
        """Each unique checkpoint gets its own LM-head shard and teacher index.

        Rows carry ``OPD_FULL_TEACHER_INDEX_FIELD`` so the student projects each
        one through its own teacher's shard, so there is no cardinality limit.
        """
        config = _load_fullvocab_master_config()
        config.on_policy_distillation.teacher_model_by_agent_name = {
            "a": "/ckpt/teacher-a",
            "b": "/ckpt/teacher-b",
        }
        check_single_controller_compatibility(config)

        # What makes the second checkpoint legal is the routing column; a run
        # that dropped the cardinality check without arming it would pass this
        # validator and then project every row through one teacher's LM head.
        full_cfg = get_opd_full_config(config)
        assert full_cfg is not None
        assert opd_full_teacher_index_field(full_cfg) == OPD_FULL_TEACHER_INDEX_FIELD

    def test_allows_pipeline_parallel_on_the_hidden_state_path(self):
        """Only the last pipeline stage owns an output_layer -- and runs the loss.

        Both whole-world collectives stay balanced anyway: every stage resolves
        the teacher checkpoint together (Megatron-Bridge's ``read_train_state``),
        and the earlier stages then enter ``dist_checkpointing.load`` with an
        empty sharded state dict instead of a shard request.
        """
        config = _load_fullvocab_master_config()
        config.policy["megatron_cfg"]["pipeline_model_parallel_size"] = 2
        check_single_controller_compatibility(config)

    def test_rejects_a_sampling_temperature_on_the_hidden_state_path(self):
        """Temperature divides the training logits after the capture hook reads them.

        The student would be scaled and the teacher -- reconstructed from
        unscaled hidden states -- would not, silently optimizing a mismatched
        objective that no self-distillation gate can detect.
        """
        config = _load_fullvocab_master_config()
        config.policy["generation"]["temperature"] = 0.7
        with pytest.raises(ValueError, match="temperature != 1.0"):
            check_single_controller_compatibility(config)

    def test_allows_a_sampling_temperature_on_the_logits_path(self):
        """Both sides come from the same divided tensor there, so they agree."""
        config = _load_fullvocab_master_config()
        config.policy["generation"]["temperature"] = 0.7
        assert config.on_policy_distillation.full is not None
        config.on_policy_distillation.full.teacher_payload = "logits"
        check_single_controller_compatibility(config)

    def test_allows_pipeline_parallel_on_the_logits_path(self):
        """The logits payload needs no teacher LM head, so no such collective."""
        config = _load_fullvocab_master_config()
        config.policy["megatron_cfg"]["pipeline_model_parallel_size"] = 2
        assert config.on_policy_distillation.full is not None
        config.on_policy_distillation.full.teacher_payload = "logits"
        check_single_controller_compatibility(config)

    def test_rejects_a_non_megatron_backend(self):
        """Automodel has no vocabulary-parallel logit path for the kernels."""
        config = _load_fullvocab_master_config()
        config.policy["megatron_cfg"]["enabled"] = False
        config.policy["automodel_cfg"] = {
            "enabled": True,
            "tensor_parallel_size": 1,
            "cpu_offload": False,
        }
        with pytest.raises(ValueError, match="on_policy_distillation.enabled"):
            check_single_controller(config)


@pytest.mark.parametrize(
    ("algorithm", "recipe"),
    [
        ("grpo", "examples/configs/grpo_math_1B_megatron_single_controller.yaml"),
        ("ppo", "examples/configs/ppo_math_1B_megatron_single_controller.yaml"),
    ],
)
def test_master_config_reports_the_reward_scaling_field_path(
    algorithm: str, recipe: str
) -> None:
    register_omegaconf_resolvers()
    repo_root = Path(__file__).resolve().parents[3]
    config = OmegaConf.to_container(load_config(repo_root / recipe), resolve=True)
    config[algorithm]["reward_scaling"] = {
        "enabled": True,
        "source_min": 1.0,
        "source_max": 1.0,
    }

    master_config = MasterConfig(**config)
    with pytest.raises(ValueError, match=rf"{algorithm}\.reward_scaling\.source_min"):
        check_incompatible_config(
            master_config, entrypoint=EntryPoint.SINGLE_CONTROLLER
        )


@pytest.mark.parametrize(
    ("algorithm", "recipe"),
    [
        ("grpo", "examples/configs/grpo_math_1B_megatron_single_controller.yaml"),
        ("ppo", "examples/configs/ppo_math_1B_megatron_single_controller.yaml"),
    ],
)
def test_master_config_reports_the_reward_shaping_field_path(
    algorithm: str, recipe: str
) -> None:
    register_omegaconf_resolvers()
    repo_root = Path(__file__).resolve().parents[3]
    config = OmegaConf.to_container(load_config(repo_root / recipe), resolve=True)
    config[algorithm]["reward_shaping"] = {
        "enabled": True,
        "overlong_buffer_length": 512,
        "overlong_buffer_penalty": -1.0,
        "max_response_length": 4096,
    }

    with pytest.raises(ValidationError) as error:
        MasterConfig(**config)

    assert error.value.errors()[0]["loc"] == (
        algorithm,
        "reward_shaping",
        "overlong_buffer_penalty",
    )


def test_accepts_dapo_reward_shaping_on_a_grpo_run() -> None:
    config = _make_master_config()
    config.grpo.reward_shaping = RewardShapingConfig(
        enabled=True,
        overlong_buffer_length=512,
        overlong_buffer_penalty=1,
        max_response_length=4096,
    )

    validate_single_controller_config(config)


class _FakeTeacherGroup:
    def __init__(
        self,
        model_name: str,
        cfg: dict,
        teacher_index: int = 0,
        alias: str = "default_teacher",
    ):
        self.model_name = model_name
        self.cfg = cfg
        # Assigned by create_teacher_worker_groups; the loader keys the
        # student's per-teacher LM-head shards off it.
        self.teacher_index = teacher_index
        self.alias = alias


def _fake_trainer(result: str = "/resolved/teacher") -> Any:
    trainer = MagicMock()
    trainer.worker_group.run_all_workers_single_data.return_value = [result, result]
    return trainer


def test_load_opd_full_teacher_lm_heads_sends_the_teacher_groups_own_config(
    monkeypatch,
):
    """The LM head must be resolved from the teacher, never from the student.

    ``TeacherWorkerGroup`` drops ``pretrained_checkpoint`` from the config it
    copies, so what arrives here already describes the teacher alone; a config
    still carrying that key would resolve the student's checkpoint and distill
    the student into itself with a divergence of exactly zero.
    """
    monkeypatch.setattr(sc_setup_mod, "ray", MagicMock(get=lambda futures: futures))
    teacher_cfg = {"model_name": "Qwen/Qwen3-8B", "megatron_cfg": {"enabled": True}}
    trainer = _fake_trainer()

    sc_setup_mod._load_opd_full_teacher_lm_heads(
        trainer, {"default_teacher": _FakeTeacherGroup("Qwen/Qwen3-8B", teacher_cfg)}
    )

    call = trainer.worker_group.run_all_workers_single_data.call_args
    assert call.args == ("load_opd_full_teacher_lm_head",)
    sent = call.kwargs["teacher_path_config"]
    assert sent["model_name"] == "Qwen/Qwen3-8B"
    assert "pretrained_checkpoint" not in sent


def test_load_opd_full_teacher_lm_heads_loads_one_head_per_unique_teacher(monkeypatch):
    """One RPC per physical teacher, under the index its rows are tagged with.

    Two aliases can dedupe onto one checkpoint (one worker group, one index),
    and re-entering the load collective for it would desynchronize the student
    ranks. Two distinct checkpoints must each land under their own index, or
    every row is projected through whichever head arrived last.
    """
    monkeypatch.setattr(sc_setup_mod, "ray", MagicMock(get=lambda futures: futures))
    trainer = _fake_trainer()
    shared = _FakeTeacherGroup(
        "Qwen/teacher-a", {"model_name": "Qwen/teacher-a"}, teacher_index=0, alias="a"
    )

    sc_setup_mod._load_opd_full_teacher_lm_heads(
        trainer,
        {
            "a": shared,
            # Routing alias onto the same physical group: same index, one load.
            "a_alias": shared,
            "b": _FakeTeacherGroup(
                "Qwen/teacher-b",
                {"model_name": "Qwen/teacher-b"},
                teacher_index=1,
                alias="b",
            ),
        },
    )

    calls = trainer.worker_group.run_all_workers_single_data.call_args_list
    assert [call.args for call in calls] == [
        ("load_opd_full_teacher_lm_head",),
        ("load_opd_full_teacher_lm_head",),
    ]
    assert [call.kwargs["teacher_index"] for call in calls] == [0, 1]
    assert [call.kwargs["teacher_path_config"]["model_name"] for call in calls] == [
        "Qwen/teacher-a",
        "Qwen/teacher-b",
    ]


@pytest.fixture
def forest_config():
    mc = _make_master_config(megatron_enabled=True)
    mc.token_capture = TokenCaptureConfig(
        enabled=True, forest=ForestConfig(enabled=True)
    )
    mc.async_rl.rollout_failure.min_step_batch_fraction = 1
    mc.env = {"should_use_nemo_gym": True}
    mc.policy.update(
        sequence_packing={"enabled": False},
        dynamic_batching={"enabled": False},
        train_micro_batch_size=4,
        logprob_batch_size=6,
    )
    check_single_controller(mc)
    return mc


@pytest.mark.parametrize(
    "path,value,reason",
    [
        ("grpo.invalid_tool_call_advantage", 0.0, "invalid_tool_call_advantage"),
        ("grpo.malformed_thinking_advantage", 0.0, "malformed_thinking_advantage"),
        ("token_capture.defer_routed_experts_to_policy", True, "direct routed-expert"),
        ("policy.megatron_cfg.enabled", False, "non-interleaved Megatron"),
        ("policy.dynamic_batching.enabled", True, "non-interleaved Megatron"),
        (
            "policy.megatron_cfg.virtual_pipeline_model_parallel_size",
            2,
            "non-interleaved Megatron",
        ),
    ],
)
def test_forest_startup_rejects_unsupported_setting(forest_config, path, value, reason):
    _set_config_path(forest_config, path, value)
    with pytest.raises(ValueError, match=reason):
        check_single_controller(forest_config)


def test_forest_requires_token_capture(forest_config):
    forest_config.token_capture.enabled = False
    with pytest.raises(ValueError, match="requires token_capture.enabled"):
        check_single_controller_compatibility(forest_config)


def _set_config_path(mc: MasterConfig | dict, path: str, value: Any) -> None:
    obj = mc
    *parents, key = path.split(".")
    for name in parents:
        obj = obj[name] if isinstance(obj, dict) else getattr(obj, name)
    if isinstance(obj, dict):
        obj[key] = value
    else:
        setattr(obj, key, value)


@pytest.mark.parametrize(
    "path,minimum",
    [
        ("policy.train_micro_batch_size", 1),
        ("policy.logprob_batch_size", 1),
        ("value.train_micro_batch_size", 1),
        ("value.logprob_batch_size", 1),
        ("policy.generation.top_logprobs", 0),
    ],
)
def test_batch_sizes_and_top_logprobs_require_strict_integers(path, minimum):
    register_omegaconf_resolvers()
    repo_root = Path(__file__).resolve().parents[3]
    recipe = repo_root / "examples/configs/ppo_math_1B_megatron_single_controller.yaml"
    config = OmegaConf.to_container(load_config(recipe), resolve=True)
    assert isinstance(config, dict)
    _set_config_path(config, path, minimum)
    MasterConfig.model_validate(config)

    for invalid in (minimum - 1, True, 1.0, 1.5, "1"):
        _set_config_path(config, path, invalid)
        with pytest.raises(ValidationError) as exc:
            MasterConfig.model_validate(config)
        assert [error["loc"] for error in exc.value.errors()] == [
            tuple(path.split("."))
        ]


def test_forest_requires_logprob_batch_size_for_unpacked_logprob_passes(forest_config):
    del forest_config.policy["logprob_batch_size"]
    forest_config.loss_fn.force_on_policy_ratio = False
    with pytest.raises(ValueError, match=r"policy\.logprob_batch_size"):
        check_single_controller_compatibility(forest_config)

    forest_config.policy["sequence_packing"]["enabled"] = True
    check_single_controller_compatibility(forest_config)


@pytest.mark.parametrize("force_on_policy", [False, True])
@pytest.mark.parametrize("threshold", [None, 1.05])
@pytest.mark.parametrize("kl", [0.0, 0.1])
@pytest.mark.parametrize("skip_reference", [False, True])
def test_setup_and_advantage_share_logprob_requirements(
    force_on_policy, threshold, kl, skip_reference
):
    from nemo_rl.algorithms.single_controller_utils.advantage_stage import (
        AdvantageStageConfig,
    )

    mc = _make_master_config()
    mc.policy["generation"].update(top_k=None, top_p=1.0)
    mc.loss_fn.force_on_policy_ratio = force_on_policy
    mc.loss_fn.reference_policy_kl_penalty = kl
    mc.grpo.seq_logprob_error_threshold = threshold
    mc.grpo.skip_reference_policy_logprobs_calculation = skip_reference
    policy_required = not force_on_policy or threshold is not None
    reference_required = kl > 0 and not skip_reference
    assert skip_policy_logprob(mc.loss_fn, mc.grpo) == (not policy_required)
    assert skip_reference_logprob(mc.loss_fn, mc.grpo) == (not reference_required)
    stage = AdvantageStageConfig.from_master_config(mc)
    assert stage.policy_logprobs_required == policy_required
    assert stage.reference_logprobs_required == reference_required


@pytest.mark.parametrize("fraction", [0.5, 0.9, 1.0])
def test_forest_startup_accepts_partial_step_policy(forest_config, fraction):
    forest_config.async_rl.rollout_failure.min_step_batch_fraction = fraction
    check_single_controller_compatibility(forest_config)


@pytest.mark.parametrize("guard", [False, True])
@pytest.mark.parametrize(
    "agent,settings,conflict",
    [
        ("browsecomp_agent", {"keep_rounds": 1, "max_steps": 6}, "keep_rounds"),
        ("browsecomp_agent", {"keep_rounds": 0, "max_steps": 6}, "keep_rounds"),
        ("browsecomp_agent", {"keep_rounds": 1}, "keep_rounds"),
        ("browsecomp_agent", {"keep_rounds": 1, "max_steps": 1}, "keep_rounds"),
        ("browsecomp_agent", {"max_steps": 6}, None),
        (
            "simple_agent_with_compaction",
            {"context_history": {"enabled": True}},
            "context_history.enabled",
        ),
        (
            "simple_agent_with_compaction",
            {"context_history": {"enabled": False}},
            None,
        ),
        (
            "simple_agent_with_compaction",
            {"context_history": {"enabled": True, "policy": {"type": "identity"}}},
            None,
        ),
    ],
)
def test_rewritten_history_guard_rejects_explicit_compaction(
    forest_config, guard, agent, settings, conflict
):
    forest_config.token_capture.forest.invalidate_rewritten_history = guard
    forest_config.policy["generation"]["backend"] = "vllm"
    forest_config.env["nemo_gym"] = {
        "config_paths": ["agent.yaml"],
        "custom_agent": {"responses_api_agents": {agent: settings}},
    }
    if guard and conflict is not None:
        with pytest.raises(
            ValueError, match=f"invalidate_rewritten_history.*{conflict}"
        ):
            check_single_controller_compatibility(forest_config)
    else:
        check_single_controller_compatibility(forest_config)


def test_rewritten_history_defers_sharded_overrides_to_actor_builder(forest_config):
    forest_config.token_capture.forest.invalidate_rewritten_history = True
    forest_config.policy["generation"]["backend"] = "vllm"
    forest_config.env["nemo_gym"] = {
        "agent": {"responses_api_agents": {"browsecomp_agent": {"keep_rounds": 1}}},
        "shards": [
            {
                "name": "tools",
                "config_paths": ["agent.yaml"],
                "inherited_overlays": ["agent"],
                "overrides": {
                    "agent": {
                        "responses_api_agents": {
                            "browsecomp_agent": {"keep_rounds": None}
                        }
                    }
                },
            }
        ],
    }
    check_single_controller_compatibility(forest_config)


@pytest.mark.parametrize("backend", ["vllm", "megatron"])
def test_forest_rewritten_history_invalidation_requires_vllm(forest_config, backend):
    forest_config.token_capture.forest.invalidate_rewritten_history = True
    forest_config.policy["generation"]["backend"] = backend
    if backend == "vllm":
        check_single_controller(forest_config)
        return
    with pytest.raises(ValueError, match="invalidate_rewritten_history.*vLLM"):
        check_single_controller(forest_config)


@pytest.mark.parametrize(
    "penalties",
    [
        {"penalize_unwanted_tokens": True, "token_ids": {"unwanted": [7]}},
        {"penalize_malformed_think_tag": True},
    ],
)
def test_forest_startup_accepts_reward_penalties(forest_config, penalties):
    forest_config.reward_penalties = RewardPenaltyConfig(**penalties)
    check_single_controller_compatibility(forest_config)


def _forest_ppo_config(mc, **adv_estimator):
    # Only fields PPOConfig declares, so GRPO-only fields cannot mask a bug.
    fields = {k: v for k, v in dict(mc.grpo).items() if k in PPOConfig.model_fields}
    mc.ppo = PPOConfig.model_construct(
        async_ppo=None, **(fields | {"adv_estimator": GAEConfig(**adv_estimator)})
    )
    mc.grpo = None
    mc.value = copy.deepcopy(mc.policy)
    mc.value_loss_fn = MseValueLossConfig()
    return mc


def test_forest_startup_accepts_ppo_with_gae(forest_config):
    check_single_controller(_forest_ppo_config(forest_config))


@pytest.mark.parametrize("enabled", [False, True], ids=["neither", "both"])
def test_forest_ppo_requires_one_critic_backend(forest_config, enabled):
    mc = _forest_ppo_config(forest_config)
    mc.value["megatron_cfg"]["enabled"] = enabled
    mc.value["automodel_cfg"] = {"enabled": enabled}
    with pytest.raises(ValueError, match="Exactly one of value.megatron_cfg.enabled"):
        check_incompatible_config(mc, entrypoint=EntryPoint.SINGLE_CONTROLLER)


def test_forest_startup_rejects_split_value_training(forest_config):
    mc = _forest_ppo_config(forest_config)
    mc.ppo.value_training_mode = "split"
    with pytest.raises(ValueError, match="value_training_mode=whole_batch"):
        check_single_controller(mc)


@pytest.mark.parametrize(
    "field", ["max_skipped_prompts", "max_consecutive_dropped_prompts"]
)
def test_forest_startup_accepts_ppo_drop_budget(forest_config, field):
    # The Forest critic trains on the step's actual rows, so a short step fits.
    mc = _forest_ppo_config(forest_config)
    setattr(mc.async_rl.rollout_failure, field, 1)
    check_single_controller(mc)


def test_forest_startup_rejects_unsupported_critic_shape(forest_config):
    mc = _forest_ppo_config(forest_config)
    mc.value["dynamic_batching"] = {"enabled": True}
    with pytest.raises(ValueError, match="non-interleaved Megatron"):
        check_single_controller(mc)


def test_forest_startup_rejects_ppo_without_gae(forest_config):
    with pytest.raises(ValueError, match="ppo.adv_estimator.name"):
        check_single_controller(_forest_ppo_config(forest_config, name="raw_reward"))


@pytest.mark.parametrize(
    "path,value,reason",
    [
        ("ppo.invalid_tool_call_advantage", 0.0, "invalid_tool_call_advantage"),
        ("ppo.malformed_thinking_advantage", 0.0, "malformed_thinking_advantage"),
        ("loss_fn.use_kl_in_reward", True, "loss_fn.use_kl_in_reward"),
        (
            "value.megatron_cfg.virtual_pipeline_model_parallel_size",
            2,
            "non-interleaved Megatron",
        ),
    ],
)
def test_forest_ppo_startup_rejects_unsupported_setting(
    forest_config, path, value, reason
):
    mc = _forest_ppo_config(forest_config)
    _set_config_path(mc, path, value)
    with pytest.raises(ValueError, match=reason):
        check_single_controller(mc)


@pytest.mark.parametrize("value_packing", [False, True])
def test_forest_row_multiple_includes_the_critic(forest_config, value_packing):
    policy_only = forest_execution_row_multiple(
        forest_config, forest_config.grpo, policy_dp=2
    )
    assert policy_only == _forest_consumer_row_multiple(
        forest_config.policy,
        dp_size=2,
        logprobs_required=not (
            skip_policy_logprob(forest_config.loss_fn, forest_config.grpo)
            and skip_reference_logprob(forest_config.loss_fn, forest_config.grpo)
        ),
    )
    mc = _forest_ppo_config(forest_config)
    mc.value = {
        "megatron_cfg": {"enabled": True},
        "dynamic_batching": {"enabled": False},
        "sequence_packing": {"enabled": value_packing},
        "train_micro_batch_size": 5,
    }
    with pytest.raises(ValueError, match="critic DP size"):
        forest_execution_row_multiple(mc, mc.ppo, policy_dp=2)
    # Packed critics need whole DP shards; fixed ones DP x lcm(train, value MBS).
    assert forest_execution_row_multiple(
        mc, mc.ppo, policy_dp=2, value_dp=3
    ) == math.lcm(policy_only, 3 if value_packing else 15)
    mc.value["logprob_batch_size"] = 7
    assert forest_execution_row_multiple(
        mc, mc.ppo, policy_dp=2, value_dp=3
    ) == math.lcm(policy_only, 3 if value_packing else 105)


def test_forest_startup_rejects_mismatched_configured_batch_size(forest_config):
    forest_config.policy["train_global_batch_size"] += 1
    with pytest.raises(ValueError, match="must equal policy.train_global_batch_size"):
        check_single_controller_compatibility(forest_config)


# ── multimodal token capture guards ──────────────────────────────────────────


@pytest.mark.parametrize("with_processor", [False, True])
def test_ordinary_rollout_schema_uses_processor_token_fields(
    patched_factories, with_processor
):
    processor = MagicMock(model_input_names=["input_ids", "mm_token_type_ids"])
    processor.tokenizer.model_input_names = ["input_ids"]
    args, _ = setup_single_controller(
        _make_master_config(megatron_enabled=with_processor),
        MagicMock(pad_token_id=0),
        processor=processor if with_processor else None,
    )
    assert args.tq_buffer._per_token_multimodal_fields == (
        ("media_token_validity_mask", "mm_token_type_ids") if with_processor else ()
    )


def _make_gym_megatron_capture_config() -> MasterConfig:
    mc = _make_master_config(backend="megatron", megatron_enabled=True)
    mc.policy["generation"]["mcore_generation_config"]["expose_http_server"] = True
    mc.policy["generation"]["stop_strings"] = None
    mc.policy["generation"]["stop_token_ids"] = None
    mc.policy["generation"]["top_k"] = None
    mc.logger.log_dir = "/tmp/test-megatron-token-capture-mm"
    mc.token_capture.enabled = True
    return mc


@pytest.mark.parametrize("token_capture", [False, True])
def test_grpo_rejects_multimodal_deduplication(token_capture: bool) -> None:
    mc = _make_gym_megatron_capture_config()
    mc.token_capture.enabled = token_capture
    mc.grpo.deduplicate_multimodal_data = True
    with pytest.raises(
        ValueError, match=r"set grpo\.deduplicate_multimodal_data=false"
    ):
        check_single_controller(mc)


def test_ppo_token_capture_does_not_require_grpo_config() -> None:
    mc = _ppo_master_config(megatron_enabled=True)
    mc.token_capture.enabled = True
    check_single_controller(mc)


@pytest.mark.parametrize("mode", ["single", "multi", "mixed"])
def test_mm_coding_capture_setup_accepts_inherited_visual_base(patched_factories, mode):
    class _ReachedSeedInitialization(Exception):
        pass

    repo_root = Path(__file__).resolve().parents[3]
    recipe = repo_root / f"examples/nemo_gym/mm_coding/mm_coding_{mode}.yaml"
    register_omegaconf_resolvers()
    config = MasterConfig.model_validate(
        OmegaConf.to_container(load_config(recipe), resolve=True)
    )
    with (
        patch.object(sc_setup_mod, "media_capture_family", return_value="omni"),
        patch.object(
            sc_setup_mod, "set_seed", side_effect=_ReachedSeedInitialization
        ) as seed,
        pytest.raises(_ReachedSeedInitialization),
    ):
        setup_single_controller(
            config, MagicMock(pad_token_id=0), processor=MagicMock(name="processor")
        )

    seed.assert_called_once()
    patched_factories["setup_response_data"].assert_not_called()
    patched_factories["_build_clusters"].assert_not_called()


@pytest.mark.parametrize(
    ("processor_name", "message"),
    [
        ("Qwen2VLProcessor", "got Qwen2VLProcessor"),
        ("PixtralProcessor", "no learner yet"),
    ],
    ids=["unknown-processor", "pixtral"],
)
def test_token_capture_media_family_is_picked_by_the_driver(
    patched_factories, processor_name, message
):
    """The driver picks the media family from the processor class. A processor
    without one is rejected by name, and Pixtral until a learner reads its
    captured layout; both before any data or cluster setup."""
    mc = _make_gym_megatron_capture_config()
    processor = type(processor_name, (MagicMock,), {})()

    with (
        patch.object(sc_setup_mod, "should_use_nemo_gym", return_value=True),
        pytest.raises(ValueError, match=message),
    ):
        setup_single_controller(mc, MagicMock(pad_token_id=0), processor=processor)

    patched_factories["setup_response_data"].assert_not_called()
    patched_factories["_build_clusters"].assert_not_called()


@pytest.mark.parametrize("multimodal", [False, True], ids=["text", "multimodal"])
def test_token_capture_megatron_registers_media_columns_only_for_multimodal(
    patched_factories, multimodal
):
    """Only a multimodal Megatron capture run registers the engine-media
    columns on the staging partition and turns media capture on in the
    workers and the finalizer; a text run keeps the base schema."""
    mc = _make_gym_megatron_capture_config()
    patched_factories["setup_response_data"].return_value = (list(range(8)), None)
    fake_gym_actor = MagicMock(name="nemo_gym_actor")
    port_holders = [MagicMock(name="port_holder_rank_0")]

    with (
        patch.object(sc_setup_mod, "should_use_nemo_gym", return_value=True),
        patch.object(sc_setup_mod, "media_capture_family", return_value="omni"),
        patch.object(
            sc_setup_mod, "build_nemo_gym_actors", return_value=fake_gym_actor
        ) as mock_spinup,
        patch.object(sc_setup_mod, "validate_dataset_agent_coverage"),
        patch("nemo_rl.models.generation.megatron.MegatronGeneration") as mock_megatron,
        patch.object(sc_setup_mod, "ray"),
        patch(
            "nemo_rl.experience.rollout_reassembler_actor.create_rollout_reassembler_actors",
            return_value=[MagicMock(name="finalizer_0")],
        ) as mock_finalizers,
    ):
        mock_megatron.reserve_http_server_addresses.return_value = (
            ["http://10.0.0.1:5555/v1"],
            {0: 5555},
            port_holders,
        )
        actor_args, _ = setup_single_controller(
            mc,
            MagicMock(pad_token_id=0),
            processor=MagicMock(name="processor") if multimodal else None,
        )

    assert mock_spinup.call_args.kwargs["token_capture"]["generation_backend"] == (
        "megatron"
    )
    dp_client = patched_factories["build_data_plane_client"].return_value
    staging_calls = [
        call
        for call in dp_client.register_partition.call_args_list
        if call.kwargs.get("partition_id") == mc.token_capture.staging_partition
    ]
    assert len(staging_calls) == 1
    fields = set(staging_calls[0].kwargs["fields"])
    if multimodal:
        assert set(MEDIA_STAGING_FIELDS) <= fields
    else:
        assert set(MEDIA_STAGING_FIELDS).isdisjoint(fields)
    finalizer_config = mock_finalizers.call_args.args[1]
    assert finalizer_config.capture_media is multimodal
    actor_args.gen_handle.setup_token_capture.assert_called_once()
    # Setup calls the generator through its role API, which passes named inputs.
    _, setup_kwargs = actor_args.gen_handle.setup_token_capture.call_args
    assert setup_kwargs["staging_partition"] == mc.token_capture.staging_partition
    assert setup_kwargs["capture_media"] is multimodal
    assert setup_kwargs["media_family"] == ("omni" if multimodal else None)
    assert setup_kwargs["top_logprobs"] == 0
    # What the workers pinned the media column to is what the finalizers get.
    assert (
        finalizer_config.media_columns
        is actor_args.gen_handle.setup_token_capture.return_value
    )


@pytest.mark.mcore
def test_offloaded_payload_exposes_multimodal_capture_fields():
    """Pin the engine payload field the multimodal stager reads with getattr
    defaults and the prefix-stitching keys the Megatron preparer writes."""
    # Deferred import: megatron-core is a heavy, optional dependency.
    from megatron.core.inference import inference_request

    if not hasattr(inference_request, "RequestPayloadStager"):
        pytest.skip(
            "pinned megatron-core predates MInf capture hooks (Megatron-LM #7015)"
        )
    names = {
        field.name
        for field in dataclasses.fields(inference_request.OffloadedRequestPayload)
    }
    assert "media_tensors" in names
    for name in ("PREFIX_MEDIA_COUNT_FIELD", "PREFIX_EXPANDED_TOKEN_COUNT_FIELD"):
        assert hasattr(inference_request, name), name


@pytest.mark.mcore
def test_minf_image_preprocessing_emits_float32_pixels():
    """Pin the premise behind the Megatron stager's pixel cast: MInf's wire
    image path hands the payload stager float32 packed patches whatever the
    model's params dtype, so the stager must cast them to the vision encoder's
    weight dtype (the sink's pinned media column) rather than stage them as is."""
    # Deferred import: megatron-core is a heavy, optional dependency.
    Image = pytest.importorskip("PIL.Image")
    pytest.importorskip("torchvision")
    from megatron.core.inference.config import ImageProcessingConfig
    from megatron.core.inference.text_generation_server.dynamic_text_gen_server.image_preprocessing import (
        preprocess_image,
    )

    # 4x4 RGB with 2x2 patches: dynamic resolution keeps it at a 2x2 patch grid.
    config = ImageProcessingConfig(
        patch_dim=2,
        dynamic_resolution=True,
        pixel_mean=[0.5, 0.5, 0.5],
        pixel_std=[0.5, 0.5, 0.5],
    )
    imgs, imgs_sizes = preprocess_image(Image.new("RGB", (4, 4)), config)

    assert imgs.dtype == torch.float32
    assert tuple(imgs.shape) == (1, 4, 3 * 2 * 2)
    assert imgs_sizes.dtype == torch.int32
    assert imgs_sizes.tolist() == [[4, 4]]


@pytest.mark.parametrize(
    "score_centering", [True, False], ids=["score-centering", "sampler-replay"]
)
def test_sampler_head_scoring_rejects_logits_storage_reuse(score_centering):
    mc = _make_master_config(
        megatron_enabled=True,
        loss_cfg=ClippedPGLossConfig(score_centering=score_centering),
    )
    mc.policy["dynamic_batching"]["enabled"] = False
    mc.policy["sequence_packing"] = {"enabled": True, "fuse_loss": True}
    mc.policy["logprob_chunk_size"] = 128
    mc.policy["megatron_cfg"]["defer_fp32_logits"] = True
    mc.policy["generation"].update(
        top_k=None,
        top_p=1.0,
        sampler_replay=SamplerReplayConfig(enabled=not score_centering),
    )
    check_policy_compatibility(mc, entrypoint=EntryPoint.SINGLE_CONTROLLER)
    mc.policy["megatron_cfg"]["reuse_logits_storage"] = True
    with pytest.raises(
        ValueError, match="original packed logits.*reuse_logits_storage"
    ):
        check_policy_compatibility(mc, entrypoint=EntryPoint.SINGLE_CONTROLLER)


def _fused_linear_logprobs_config() -> MasterConfig:
    mc = _make_master_config(megatron_enabled=True)
    mc.policy["megatron_cfg"].update(
        pipeline_model_parallel_size=1, use_fused_linear_logprobs=True
    )
    mc.policy["sequence_packing"] = {"enabled": False}
    mc.policy["generation"].update(top_k=None, top_p=1.0, temperature=1.0)
    return mc


def test_fused_linear_logprobs_accepts_unpacked_unfiltered_run():
    mc = _fused_linear_logprobs_config()
    check_policy(mc, entrypoint=EntryPoint.SINGLE_CONTROLLER)


@pytest.mark.parametrize(
    "score_centering", [True, False], ids=["score-centering", "sampler-replay"]
)
def test_fused_linear_logprobs_rejects_sampler_head_scoring(score_centering):
    mc = _fused_linear_logprobs_config()
    check_policy_compatibility(mc, entrypoint=EntryPoint.SINGLE_CONTROLLER)
    mc.loss_fn.score_centering = score_centering
    mc.policy["generation"]["sampler_replay"] = SamplerReplayConfig(
        enabled=not score_centering
    )
    with pytest.raises(ValueError, match="use_fused_linear_logprobs"):
        check_policy_compatibility(mc, entrypoint=EntryPoint.SINGLE_CONTROLLER)


def test_fused_linear_logprobs_rejects_sequence_packing():
    mc = _fused_linear_logprobs_config()
    mc.policy["sequence_packing"]["enabled"] = True
    with pytest.raises(ValueError, match="policy.sequence_packing.enabled"):
        check_policy(mc, entrypoint=EntryPoint.SINGLE_CONTROLLER)


@pytest.mark.parametrize(("top_k", "top_p"), [(20, 1.0), (None, 0.9)])
def test_fused_linear_logprobs_rejects_training_time_filtering(top_k, top_p):
    mc = _fused_linear_logprobs_config()
    mc.policy["generation"].update(top_k=top_k, top_p=top_p)
    with pytest.raises(ValueError, match="top-k/top-p filtering"):
        check_policy(mc, entrypoint=EntryPoint.SINGLE_CONTROLLER)


def test_fused_linear_logprobs_rejects_temperature_scaling():
    """Temperature scaling would divide the fused logprobs, not the logits."""
    mc = _fused_linear_logprobs_config()
    mc.policy["generation"].update(temperature=0.7)
    with pytest.raises(ValueError, match="policy.generation.temperature != 1.0"):
        check_policy(mc, entrypoint=EntryPoint.SINGLE_CONTROLLER)


def test_fused_linear_logprobs_guards_skip_non_megatron_policy():
    """The flag only takes effect on the Megatron backend, like legacy GRPO."""
    mc = _fused_linear_logprobs_config()
    mc.policy["megatron_cfg"]["enabled"] = False
    mc.policy["automodel_cfg"] = {
        "enabled": True,
        "tensor_parallel_size": 1,
        "context_parallel_size": 1,
        "cpu_offload": False,
    }
    mc.policy["dynamic_batching"] = {"enabled": False}
    mc.policy["precision"] = "bfloat16"
    mc.policy["generation"].update(top_k=20, temperature=0.7)
    check_policy(mc, entrypoint=EntryPoint.SINGLE_CONTROLLER)


@pytest.mark.parametrize("cap", [None, 2, 8, -1])
@pytest.mark.parametrize("top_logprobs", [0, 4])
def test_token_capture_top_logprobs_reaches_partitions_workers_and_finalizers(
    patched_factories, top_logprobs, cap
):
    from nemo_rl.data_plane.schema import SAMPLER_TOPK_FIELDS

    mc = _make_master_config(
        backend="vllm",
        loss_cfg=ClippedPGLossConfig(score_centering=top_logprobs > 0),
    )
    mc.policy["generation"].update(
        {
            "model_name": "test-model",
            "stop_strings": None,
            "stop_token_ids": None,
            "temperature": 1.0,
            "top_p": 1.0,
            "top_k": None,
            "vllm_cfg": {"async_engine": True},
            "vllm_kwargs": {} if cap is None else {"max_logprobs": cap},
        }
    )
    mc.token_capture.enabled = True
    mc.policy["generation"]["top_logprobs"] = top_logprobs
    mc.env = {"should_use_nemo_gym": True, "nemo_gym": {}}
    patched_factories["setup_response_data"].return_value = (list(range(8)), None)

    with (
        patch.object(sc_setup_mod, "should_use_nemo_gym", return_value=True),
        patch.object(
            sc_setup_mod, "build_nemo_gym_actors", return_value=MagicMock()
        ) as mock_gym,
        patch.object(sc_setup_mod, "validate_dataset_agent_coverage"),
        patch.object(sc_setup_mod, "router_replay_enabled", return_value=False),
        patch(
            "nemo_rl.experience.rollout_reassembler_actor.create_rollout_reassembler_actors",
            return_value=[MagicMock(name="finalizer_0")],
        ) as mock_finalizers,
    ):
        actor_args, _ = setup_single_controller(mc, MagicMock(pad_token_id=9))

    expected_cap = (
        (4 if cap is None or (cap != -1 and cap < 4) else cap) if top_logprobs else cap
    )
    assert mc.policy["generation"]["vllm_kwargs"].get("max_logprobs") == expected_cap
    # Rollout and staging partitions carry the sampler columns only when on.
    partitions = {
        call.kwargs["partition_id"]: set(call.kwargs["fields"])
        for call in actor_args.dp_client.register_partition.call_args_list
    }
    for partition_id in ("rollout_data", mc.token_capture.staging_partition):
        assert (set(SAMPLER_TOPK_FIELDS) <= partitions[partition_id]) is (
            top_logprobs > 0
        )
    generation, _ = patched_factories["_build_generation"].return_value
    assert mock_gym.call_args.kwargs["token_capture"]["top_logprobs"] == top_logprobs
    _, setup_kwargs = generation.setup_token_capture.call_args
    assert setup_kwargs.get("top_logprobs", 0) == top_logprobs
    assert mock_finalizers.call_args.args[1].top_logprobs == top_logprobs


def test_generation_top_logprobs_requires_score_centering_or_replay():
    mc = _make_master_config()
    mc.token_capture.enabled = True
    mc.policy["generation"]["top_logprobs"] = 4
    with pytest.raises(ValueError, match="only read by loss_fn.score_centering"):
        check_generation_compatibility(mc, entrypoint=EntryPoint.SINGLE_CONTROLLER)


# ── simulator (rollout_only): inference-only cluster, no-op trainer and refit ──


class _FakeClusterRecorder:
    """Stand-in for RayVirtualCluster that records its constructor kwargs."""

    constructed: list["_FakeClusterRecorder"] = []

    def __init__(self, **kwargs):
        self.kwargs = kwargs
        _FakeClusterRecorder.constructed.append(self)


@pytest.fixture
def fake_cluster_cls(monkeypatch):
    _FakeClusterRecorder.constructed = []
    monkeypatch.setattr(sc_setup_mod, "RayVirtualCluster", _FakeClusterRecorder)
    return _FakeClusterRecorder


def _inference_only_master_config(
    *, num_nodes: int, gpus_per_node: int, segment_size: int | None = None, tp: int = 1
) -> MasterConfig:
    master_config = _make_master_config(colocated=False)
    master_config.cluster = ClusterConfig(
        num_nodes=num_nodes, gpus_per_node=gpus_per_node, segment_size=segment_size
    )
    master_config.policy["generation"]["colocated"]["resources"] = {
        "gpus_per_node": gpus_per_node,
        "num_nodes": num_nodes,
    }
    master_config.policy["generation"]["vllm_cfg"] = {
        "tensor_parallel_size": tp,
        "pipeline_parallel_size": 1,
    }
    return master_config


def test_build_inference_only_cluster_gives_every_node_to_generation(
    fake_cluster_cls,
):
    master_config = _inference_only_master_config(num_nodes=2, gpus_per_node=8)

    inference_cluster = sc_setup_mod._build_inference_only_cluster(master_config)

    assert len(fake_cluster_cls.constructed) == 1
    assert inference_cluster.kwargs["name"] == "sc_inference_cluster"
    assert inference_cluster.kwargs["bundle_ct_per_node_list"] == [8, 8]
    assert inference_cluster.kwargs["num_gpus_per_node"] == 8
    assert inference_cluster.kwargs["max_colocated_worker_groups"] == 1
    assert inference_cluster.kwargs["segment_size"] is None
    assert inference_cluster.kwargs["node_resource_constraints"] is None


def test_build_inference_only_cluster_pins_multi_node_instances_to_a_domain(
    fake_cluster_cls, monkeypatch
):
    """TP8 over 4-GPU nodes spans two nodes; four nodes make two pinned instances."""
    master_config = _inference_only_master_config(
        num_nodes=4, gpus_per_node=4, segment_size=2, tp=8
    )
    constraints = [{"domain-a": 1.0}] * 4
    node_topology = {f"node{i}": ("domain-a", i) for i in range(5)}
    seen: dict[str, Any] = {}

    def fake_prepare(segment_size, num_nodes, *, topology=None, role="training"):
        seen.update(segment_size=segment_size, num_nodes=num_nodes, role=role)
        return constraints, ["node4"], dict(node_topology)

    monkeypatch.setattr(sc_setup_mod, "prepare_segment_topology", fake_prepare)

    inference_cluster = sc_setup_mod._build_inference_only_cluster(master_config)

    assert seen == {"segment_size": 2, "num_nodes": 4, "role": "inference"}
    assert inference_cluster.kwargs["segment_size"] == 2
    assert inference_cluster.kwargs["node_resource_constraints"] is constraints


def test_build_inference_only_cluster_skips_topology_when_nodes_do_not_divide(
    fake_cluster_cls, monkeypatch, capsys
):
    master_config = _inference_only_master_config(
        num_nodes=3, gpus_per_node=4, segment_size=2, tp=8
    )
    prepare = MagicMock(name="prepare_segment_topology")
    monkeypatch.setattr(sc_setup_mod, "prepare_segment_topology", prepare)

    inference_cluster = sc_setup_mod._build_inference_only_cluster(master_config)

    prepare.assert_not_called()
    assert inference_cluster.kwargs["segment_size"] is None
    assert inference_cluster.kwargs["node_resource_constraints"] is None
    assert "not divisible" in capsys.readouterr().out


def test_build_inference_only_cluster_rejects_colocated_generation(fake_cluster_cls):
    master_config = _make_master_config(colocated=True)
    with pytest.raises(ValueError, match="colocated.enabled=false"):
        sc_setup_mod._build_inference_only_cluster(master_config)
    assert fake_cluster_cls.constructed == []


class TestSimulatorRolloutOnlySetup:
    """setup_single_controller with simulator settings: no trainer, no transport."""

    def _rollout_only_config(self) -> MasterConfig:
        mc = _make_master_config(colocated=False)
        mc.policy["generation"]["colocated"]["resources"] = {
            "gpus_per_node": 8,
            "num_nodes": 2,
        }
        mc.policy["generation"]["vllm_cfg"] = {}
        return mc

    def test_builds_no_op_trainer_and_refit_without_a_training_cluster(
        self, patched_factories, monkeypatch
    ):
        mc = self._rollout_only_config()
        inference_cluster = MagicMock(name="inference_cluster")
        build_inference_only = MagicMock(return_value=inference_cluster)
        monkeypatch.setattr(
            sc_setup_mod, "_build_inference_only_cluster", build_inference_only
        )
        # NoOpTrainer bootstraps TQ through its own module's import of the
        # factory, so it needs the same mock the fixture gave setup.py.
        monkeypatch.setattr(
            sc_simulator_mod,
            "build_data_plane_client",
            patched_factories["build_data_plane_client"],
        )
        settings = SimulatorConfig(train_time_s=30.0, refit_time_s=1.5)

        actor_args, _ = setup_single_controller(
            mc, MagicMock(pad_token_id=0), simulator=settings
        )

        build_inference_only.assert_called_once_with(mc)
        patched_factories["_build_clusters"].assert_not_called()
        patched_factories["_build_trainer"].assert_not_called()
        patched_factories["create_weight_synchronizer"].assert_not_called()
        assert actor_args.train_cluster is None
        assert actor_args.inference_cluster is inference_cluster
        assert actor_args.simulator is settings
        assert isinstance(actor_args.trainer_handle, NoOpTrainer)
        assert isinstance(actor_args.weight_synchronizer, NoOpWeightSynchronizer)
        assert actor_args.weight_synchronizer._refit_time_s == 1.5
        # The engine is handed the no-op transport, as it is handed the real one.
        assert patched_factories["fake_gen"].weight_synchronizer is (
            actor_args.weight_synchronizer
        )
        # The no-op trainer bootstraps TQ where TQPolicy would; the driver connects.
        bootstrap_flags = [
            call.kwargs.get("bootstrap")
            for call in patched_factories["build_data_plane_client"].call_args_list
        ]
        assert bootstrap_flags == [True, False]
        assert actor_args.trainer_handle.dp_client is (
            patched_factories["build_data_plane_client"].return_value
        )

    def test_rejects_checkpointing_before_any_factory_runs(self, patched_factories):
        mc = self._rollout_only_config()
        mc.checkpointing.enabled = True

        with pytest.raises(ValueError, match="checkpointing.enabled=false"):
            setup_single_controller(
                mc, MagicMock(pad_token_id=0), simulator=SimulatorConfig()
            )

        patched_factories["setup_response_data"].assert_not_called()
        patched_factories["_build_clusters"].assert_not_called()
        patched_factories["build_data_plane_client"].assert_not_called()

    def test_rejects_non_vllm_generation_before_any_factory_runs(
        self, patched_factories
    ):
        mc = _make_master_config(colocated=False, backend="sglang")

        with pytest.raises(NotImplementedError, match="vllm"):
            setup_single_controller(
                mc, MagicMock(pad_token_id=0), simulator=SimulatorConfig()
            )

        patched_factories["setup_response_data"].assert_not_called()
        patched_factories["_build_clusters"].assert_not_called()

    def test_does_not_resume_from_a_training_run_checkpoint(
        self, tmp_path, patched_factories, monkeypatch
    ):
        """checkpointing.enabled=false only stops saves: a checkpoint_dir left by a
        training run must not make the simulator resume at that run's step."""
        mc = self._rollout_only_config()
        monkeypatch.setattr(
            sc_setup_mod,
            "_build_inference_only_cluster",
            MagicMock(return_value=MagicMock(name="inference_cluster")),
        )
        monkeypatch.setattr(
            sc_simulator_mod,
            "build_data_plane_client",
            patched_factories["build_data_plane_client"],
        )
        checkpoint_path = tmp_path / "step_40"
        checkpoint_path.mkdir()
        checkpointer = MagicMock()
        checkpointer.checkpoint_dir = tmp_path
        checkpointer.get_latest_checkpoint_path.return_value = str(checkpoint_path)
        # As the real one: training info only for a path, None for None.
        checkpointer.load_training_info.side_effect = lambda path: (
            vars(_save_state(step=40)) if path else None
        )
        checkpointer.get_resume_paths.return_value = (None, None)

        with patch.object(sc_setup_mod, "CheckpointManager", return_value=checkpointer):
            actor_args, _ = setup_single_controller(
                mc, MagicMock(pad_token_id=0), simulator=SimulatorConfig()
            )

        checkpointer.get_latest_checkpoint_path.assert_not_called()
        checkpointer.load_training_info.assert_called_once_with(None)
        assert actor_args.save_state.current_step == 0

    def test_training_run_still_builds_the_real_trainer(self, patched_factories):
        """No simulator settings: the pre-existing wiring is untouched."""
        mc = _make_master_config(colocated=False)

        actor_args, _ = setup_single_controller(mc, MagicMock(pad_token_id=0))

        patched_factories["_build_clusters"].assert_called_once()
        patched_factories["_build_trainer"].assert_called_once()
        patched_factories["create_weight_synchronizer"].assert_called_once()
        assert actor_args.trainer_handle is patched_factories["fake_policy"]
        assert actor_args.simulator is None


@pytest.mark.parametrize("normalization", ["global_token_mean", "group_token_mean"])
def test_partition_warmup_registers_reducer_columns(patched_factories, normalization):
    mc = _make_master_config(
        megatron_enabled=True,
        loss_cfg=ClippedPGLossConfig(normalization=normalization),
    )
    actor_args, _ = setup_single_controller(mc, MagicMock(pad_token_id=0))
    warmup_fields = actor_args.dp_client.register_partition.call_args.kwargs["fields"]
    assert (GROUP_TOKEN_MEAN_WEIGHT in warmup_fields) is (
        normalization == "group_token_mean"
    )


def _trtllm_sc_config():
    mc = _make_master_config(backend="trtllm", env={"should_use_nemo_gym": True})
    mc.policy["model_name"] = "test-model"
    mc.policy["generation"].update(
        {
            "model_name": "test-model",
            "stop_strings": None,
            "stop_token_ids": None,
            "top_k": None,
            "disaggregation": {
                "enabled": True,
                "num_prefill_engines": 1,
                "num_decode_engines": 1,
            },
            "trtllm_cfg": {
                "async_engine": True,
                "expose_http_server": True,
                "max_model_len": 65536,
                "tensor_parallel_size": 4,
                # Role-resolved, as configure_generation_config leaves it.
                "prefill_engine": {"tensor_parallel_size": 2},
                "decode_engine": {"tensor_parallel_size": 4},
            },
        }
    )
    mc.async_rl.generation_fleet_health.refit_timeout_s = None
    return mc


def test_build_generation_passes_trtllm_config():
    mc = _trtllm_sc_config()
    cluster = MagicMock()
    with patch("nemo_rl.models.generation.trtllm.TrtllmGeneration") as constructor:
        generation, _ = _REAL_BUILD_GENERATION(cluster, mc)
    constructor.assert_called_once_with(cluster=cluster, config=mc.policy["generation"])
    generation.finish_generation.assert_called_once_with()
    with pytest.raises(AssertionError, match="defer_model_load"):
        _REAL_BUILD_GENERATION(cluster, mc, defer_model_load=True)


def test_trtllm_max_sequence_length():
    generation_config = _trtllm_sc_config().policy["generation"]
    assert sc_setup_mod._generation_max_seq_len(generation_config) == 65536


def test_trtllm_inference_gpus_per_instance():
    mc = _trtllm_sc_config()
    assert sc_setup_mod._inference_gpus_per_instance(mc) == 6
    mc.policy["generation"]["disaggregation"]["enabled"] = False
    assert sc_setup_mod._inference_gpus_per_instance(mc) == 4


def test_trtllm_pd_gym_builds_generation_once_before_gym(patched_factories):
    """Gym gets the PD frontend URLs the single TRT-LLM build reports."""
    mc = _trtllm_sc_config()
    patched_factories["setup_response_data"].return_value = (list(range(8)), None)
    fake_gen = patched_factories["fake_gen"]
    fake_gen.dp_openai_server_base_urls = ["http://pd1:8000/v1", "http://pd2:8000/v1"]
    events = []

    def build(*args, **kwargs):
        assert not kwargs.get("defer_model_load")
        events.append("generation")
        return fake_gen, 3.0

    def gym(**kwargs):
        assert events == ["generation"]
        assert kwargs["base_urls"] == fake_gen.dp_openai_server_base_urls
        assert kwargs["policy_api_key"] is None
        events.append("gym")
        return MagicMock(name="gym_shards"), 2.0

    patched_factories["_build_generation"].side_effect = build
    with patch.object(sc_setup_mod, "_spinup_gym", side_effect=gym):
        args, timing = setup_single_controller(mc, MagicMock(pad_token_id=0))
    assert events == ["generation", "gym"]
    patched_factories["_build_generation"].assert_called_once()
    fake_gen.load_and_start.assert_not_called()
    assert args.gen_handle is fake_gen
    assert timing.generation_init_time_s == 3.0
    sync_kwargs = patched_factories["create_weight_synchronizer"].call_args.kwargs
    assert sync_kwargs["generation_backend"] == "trtllm"
    assert sync_kwargs["refit_timeout_s"] is None


def test_trtllm_gym_generation_build_overlaps_trainer(patched_factories):
    """TRT-LLM engine startup runs concurrently with trainer init, not before it.

    The generation build blocks until the trainer build has started; a serial
    setup would never start the trainer, so the wait would time out.
    """
    mc = _trtllm_sc_config()
    patched_factories["setup_response_data"].return_value = (list(range(8)), None)
    fake_gen = patched_factories["fake_gen"]
    fake_gen.dp_openai_server_base_urls = ["http://pd1:8000/v1"]
    trainer_started = threading.Event()
    generation_done = threading.Event()

    def build_generation(*args, **kwargs):
        assert trainer_started.wait(timeout=10), "trainer build did not overlap"
        generation_done.set()
        return fake_gen, 3.0

    def build_trainer(*args, **kwargs):
        trainer_started.set()
        return patched_factories["fake_policy"], 0.0

    def gym(**kwargs):
        assert generation_done.is_set()
        return MagicMock(name="gym_shards"), 2.0

    patched_factories["_build_generation"].side_effect = build_generation
    patched_factories["_build_trainer"].side_effect = build_trainer
    with patch.object(sc_setup_mod, "_spinup_gym", side_effect=gym) as spinup:
        args, timing = setup_single_controller(mc, MagicMock(pad_token_id=0))
    spinup.assert_called_once()
    assert args.gen_handle is fake_gen
    assert timing.generation_init_time_s == 3.0
    assert timing.nemo_gym_init_time_s == 2.0


def test_spinup_gym_after_generation_rejects_missing_urls():
    """Gym never starts against a shard that reported no OpenAI server URL."""
    generation = MagicMock(dp_openai_server_base_urls=["http://a:1/v1", None])
    future: Future = Future()
    future.set_result((generation, 1.0))
    with (
        patch.object(sc_setup_mod, "_spinup_gym") as spinup,
        pytest.raises(ValueError, match="expose_http_server"),
    ):
        sc_setup_mod._spinup_gym_after_generation(
            master_config=_trtllm_sc_config(),
            tokenizer=MagicMock(),
            generation_future=future,
        )
    spinup.assert_not_called()


def test_spinup_gym_after_generation_propagates_build_failure():
    """A failed generation build surfaces from the Gym task instead of hanging it."""
    future: Future = Future()
    future.set_exception(RuntimeError("engine failed"))
    with (
        patch.object(sc_setup_mod, "_spinup_gym") as spinup,
        pytest.raises(RuntimeError, match="engine failed"),
    ):
        sc_setup_mod._spinup_gym_after_generation(
            master_config=_trtllm_sc_config(),
            tokenizer=MagicMock(),
            generation_future=future,
        )
    spinup.assert_not_called()


@pytest.mark.parametrize(
    ("option", "expected_match"),
    [
        ("fleet", "generation_fleet_health"),
        ("restart", "generation_fleet_health"),
        ("deadline", "refit_timeout_s"),
        ("capture_without_frontend_tokenize", "PD disagg frontends"),
        ("capture_top_logprobs", "top_logprobs"),
        ("router_replay", "router_replay"),
        ("capture_router_replay", "router_replay"),
        ("router", "generation_router"),
        ("native_pd", "should_use_nemo_gym"),
        ("colocated", "colocated"),
    ],
)
def test_trtllm_unsupported_options_fail_before_resources(option, expected_match):
    mc = _trtllm_sc_config()
    if option == "fleet":
        mc.async_rl.generation_fleet_health.enabled = True
    elif option == "restart":
        mc.async_rl.generation_fleet_health.restart_dead_shards = True
    elif option == "deadline":
        mc.async_rl.generation_fleet_health.refit_timeout_s = 300
    elif option == "capture_without_frontend_tokenize":
        mc.token_capture.enabled = True
    elif option == "capture_top_logprobs":
        mc.token_capture.enabled = True
        mc.policy["generation"]["disaggregation"]["frontend_tokenize"] = True
        mc.policy["generation"]["top_logprobs"] = 4
        mc.loss_fn.score_centering = True
    elif option == "router_replay":
        mc.token_capture.enabled = False
        mc.policy["router_replay"] = {"enabled": True}
    elif option == "capture_router_replay":
        mc.token_capture.enabled = True
        mc.policy["generation"]["disaggregation"]["frontend_tokenize"] = True
        mc.policy["router_replay"] = {"enabled": True}
    elif option == "router":
        mc.async_rl.generation_router.enabled = True
    elif option == "native_pd":
        mc.env["should_use_nemo_gym"] = False
    elif option == "colocated":
        mc.policy["generation"]["colocated"]["enabled"] = True
    with pytest.raises(ValueError, match=expected_match):
        check_generation(mc, entrypoint=EntryPoint.SINGLE_CONTROLLER)


def test_trtllm_gym_allows_omitted_async_and_http_before_gym_setup():
    mc = _trtllm_sc_config()
    mc.policy["generation"]["trtllm_cfg"].pop("async_engine", None)
    mc.policy["generation"]["trtllm_cfg"].pop("expose_http_server", None)
    check_generation_compatibility(mc, entrypoint=EntryPoint.SINGLE_CONTROLLER)


@pytest.mark.parametrize("recompute", [False, True])
def test_trtllm_in_flight_kv_recompute_mismatch(recompute):
    mc = _trtllm_sc_config()
    trtllm = mc.policy["generation"]["trtllm_cfg"]
    trtllm["in_flight_weight_updates"] = True
    trtllm["recompute_kv_cache_after_weight_updates"] = recompute
    mc.async_rl.recompute_kv_cache_after_weight_updates = not recompute
    with pytest.raises(ValueError, match="recompute_kv_cache_after_weight_updates"):
        check_generation_compatibility(mc, entrypoint=EntryPoint.SINGLE_CONTROLLER)

    mc.async_rl.recompute_kv_cache_after_weight_updates = recompute
    check_generation_compatibility(mc, entrypoint=EntryPoint.SINGLE_CONTROLLER)


def test_trtllm_token_capture_is_hosted_by_the_pd_frontends():
    mc = _trtllm_sc_config()
    mc.token_capture.enabled = True
    mc.policy["generation"]["disaggregation"]["frontend_tokenize"] = True

    check_generation(mc, entrypoint=EntryPoint.SINGLE_CONTROLLER)
    # Setup imports no generation backend; load the one under test directly.
    from nemo_rl.models.generation.trtllm import TrtllmGeneration

    trtllm_generation_cls = TrtllmGeneration

    generation = trtllm_generation_cls.__new__(trtllm_generation_cls)
    generation._disagg_actors = []
    with pytest.raises(NotImplementedError, match="PD disagg frontends"):
        generation.setup_token_capture({}, "staging")
    generation._disagg_actors = [MagicMock()]
    with pytest.raises(NotImplementedError, match="text-only"):
        generation.setup_token_capture({}, "staging", capture_media=True)


def test_trtllm_token_capture_rejects_media_before_resources(patched_factories):
    mc = _trtllm_sc_config()
    mc.policy["megatron_cfg"]["enabled"] = True
    mc.grpo.deduplicate_multimodal_data = False
    mc.token_capture.enabled = True
    mc.policy["generation"]["disaggregation"]["frontend_tokenize"] = True

    with (
        patch.object(sc_setup_mod, "media_capture_family", return_value="omni"),
        pytest.raises(NotImplementedError, match="TRT-LLM token capture is text-only"),
    ):
        setup_single_controller(
            mc, MagicMock(pad_token_id=0), processor=MagicMock(name="processor")
        )

    for name in [
        "setup_response_data",
        "_build_clusters",
        "_build_generation",
        "_build_trainer",
    ]:
        patched_factories[name].assert_not_called()


@pytest.mark.parametrize("transport", ["vllm_zmq_sparse", "vllm_s3_sparse"])
def test_sparse_refit_rejects_a_resume(transport):
    """vLLM restarts from model_name, so deltas against the restored trainer
    weights would land on the wrong weights with nothing to correct them."""
    with pytest.raises(ValueError, match="cannot resume from a checkpoint"):
        sc_setup_mod._reject_sparse_refit_resume(
            {"backend": "vllm", "refit_transport": transport}, "/ckpt/step_3"
        )


@pytest.mark.parametrize(
    ("generation_config", "checkpoint_path"),
    [
        ({"backend": "vllm", "refit_transport": "vllm_zmq_sparse"}, None),
        ({"backend": "vllm", "refit_transport": None}, "/ckpt/step_3"),
        ({"backend": "vllm", "refit_transport": "nixl"}, "/ckpt/step_3"),
        ({"backend": "megatron", "refit_transport": "mcore"}, "/ckpt/step_3"),
    ],
)
def test_sparse_refit_resume_check_allows_other_runs(
    generation_config, checkpoint_path
):
    sc_setup_mod._reject_sparse_refit_resume(generation_config, checkpoint_path)


def test_sparse_refit_resume_fails_before_any_cluster_is_built(
    tmp_path, patched_factories
):
    """A sparse-refit resume must stop setup before it reserves GPUs or starts vLLM."""
    mc = _make_master_config(megatron_enabled=True)
    generation = mc.policy["generation"]
    generation["refit_transport"] = "vllm_zmq_sparse"
    generation["vllm_cfg"].update(
        precision="bfloat16",
        kv_cache_dtype="auto",
        async_engine=True,
        expose_http_server=True,
    )
    checkpointer = MagicMock()
    checkpointer.get_latest_checkpoint_path.return_value = str(tmp_path / "step_3")
    checkpointer.load_training_info.return_value = vars(_save_state())
    checkpointer.get_resume_paths.return_value = (None, None)

    with (
        patch.object(sc_setup_mod, "CheckpointManager", return_value=checkpointer),
        pytest.raises(ValueError, match="cannot resume from a checkpoint"),
    ):
        setup_single_controller(mc, MagicMock(pad_token_id=0))

    patched_factories["_build_clusters"].assert_not_called()


def _sc_sparse_refit_recipe(overrides: list[str]) -> dict:
    """The SC delta-weight nightly recipe, resolved with CLI-style overrides."""
    register_omegaconf_resolvers()
    recipe = Path(__file__).resolve().parents[3] / (
        "examples/configs/recipes/llm/"
        "grpo-qwen3-30ba3b-4n8g-megatron-zmq-deltaweight-noncolocated-single-controller.yaml"
    )
    merged = OmegaConf.merge(load_config(recipe), OmegaConf.from_dotlist(overrides))
    return OmegaConf.to_container(merged, resolve=True)


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        # SC runs vLLM's async engine, whose sparse refit routes live on its HTTP
        # server; checked at load time, before any engine starts.
        (["policy.generation.vllm_cfg.expose_http_server=false"], "expose_http_server"),
        # Dynamo turns the async engine on later in setup.
        (
            [
                "policy.generation.vllm_cfg.async_engine=false",
                "policy.generation.vllm_cfg.expose_http_server=false",
                "policy.generation.dynamo=true",
            ],
            "expose_http_server",
        ),
        # An FP8 KV cache (which needs FP8 weights); sparse refit sends no KV scales.
        (
            [
                "policy.generation.vllm_cfg.kv_cache_dtype=fp8",
                "policy.generation.vllm_cfg.precision=fp8",
            ],
            "FP8 KV cache",
        ),
        (["policy.generation.colocated.enabled=true"], "colocated generation"),
    ],
)
def test_sc_sparse_refit_rejects_unsupported_setups_at_load(
    monkeypatch, overrides, message
):
    monkeypatch.setenv("HF_HOME", "/tmp/nemo-rl-test-hf")
    with pytest.raises(ValueError, match=message):
        validate_config(
            _sc_sparse_refit_recipe(overrides),
            entrypoint=EntryPoint.SINGLE_CONTROLLER,
            config_type=MasterConfig,
        )


def test_sc_sparse_refit_allows_gym_to_turn_on_the_http_server(monkeypatch):
    """NeMo-Gym setup turns the HTTP server on itself, so it may be unset at load."""
    monkeypatch.setenv("HF_HOME", "/tmp/nemo-rl-test-hf")
    config = _sc_sparse_refit_recipe(
        [
            "policy.generation.vllm_cfg.expose_http_server=false",
            "env.should_use_nemo_gym=true",
        ]
    )
    validate_config(
        config, entrypoint=EntryPoint.SINGLE_CONTROLLER, config_type=MasterConfig
    )
