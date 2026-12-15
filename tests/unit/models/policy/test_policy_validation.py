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

"""
Unit tests for Policy class validation logic.

This module tests the early validation checks in the Policy class, particularly
the world_size compatibility validation that prevents confusing reshape errors
when the cluster size is insufficient for the specified parallelism configuration.
"""

from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from nemo_rl.models.generation.vllm.config import LEGACY_VLLM_FP32_LM_HEAD_ENV_VAR
from nemo_rl.models.policy import PolicyConfig
from nemo_rl.models.policy.draft_config import (
    Eagle3DraftConfig,
    MegatronDFlashDraftConfig,
    MegatronDSparkDraftConfig,
)
from nemo_rl.models.policy.lm_policy import Policy


def test_shutdown_succeeds_before_worker_group_is_initialized(capsys) -> None:
    policy = Policy.__new__(Policy)

    assert policy.shutdown()
    assert capsys.readouterr().out == ""


def test_enable_refit_prequantize_forwards_names_and_returns_metadata(
    monkeypatch,
) -> None:
    policy = Policy.__new__(Policy)
    futures = [object()]
    updated_info = {
        "model.weight": ((2, 2), "float8_e4m3fn"),
        "model.weight_scale_from_checkpoint": ((2, 1), "uint8"),
    }
    policy.worker_group = MagicMock()
    policy.worker_group.run_all_workers_single_data.return_value = futures
    ray_get = MagicMock(return_value=[updated_info])
    monkeypatch.setattr("nemo_rl.models.policy.lm_policy.ray.get", ray_get)

    result = policy.enable_refit_prequantize(["model.weight"])

    assert result is updated_info
    policy.worker_group.run_all_workers_single_data.assert_called_once_with(
        "enable_refit_prequantize",
        param_names=["model.weight"],
    )
    ray_get.assert_called_once_with(futures)


def create_mock_cluster(world_size: int):
    """Create a mock cluster with the specified world size."""
    cluster = MagicMock()
    cluster.world_size.return_value = world_size

    # Mock get_master_address_and_port method to return valid address and port
    cluster.get_master_address_and_port.return_value = ("127.0.0.1", 29500)

    # Mock get_placement_groups method to return a list of mock placement groups
    mock_pg = MagicMock()
    mock_pg.bundle_count = world_size  # Each placement group has world_size bundles
    cluster.get_placement_groups.return_value = [mock_pg]

    # Mock get_available_address_and_port method
    cluster.get_available_address_and_port.return_value = ("127.0.0.1", 29501)

    return cluster


def create_mock_tokenizer():
    """Create a mock tokenizer."""
    tokenizer = MagicMock()
    tokenizer.pad_token_id = 0
    return tokenizer


def create_automodel_config(
    model_name: str, tp: int, pp: int = 1, cp: int = 1
) -> PolicyConfig:
    """Create an Automodel configuration for testing."""
    return {
        "model_name": model_name,
        "tokenizer": {"name": model_name},
        "generation_batch_size": 1,
        "train_global_batch_size": 4,
        "train_micro_batch_size": 1,
        "learning_rate": 5e-6,
        "logprob_batch_size": 1,
        "precision": "float32",
        "offload_optimizer_for_logprob": False,
        "generation": {
            "backend": "hf",
            "temperature": 1.0,
            "top_p": 1.0,
            "top_k": None,
            "max_new_tokens": 16,
            "stop_token_ids": None,
            "stop_strings": None,
            "colocated": {
                "enabled": True,
                "resources": {
                    "gpus_per_node": None,
                    "num_nodes": None,
                },
            },
        },
        "automodel_cfg": {
            "enabled": True,
            "cpu_offload": False,
            "sequence_parallel": False,
            "activation_checkpointing": False,
            "tensor_parallel_size": tp,
            "context_parallel_size": cp,
            "pipeline_parallel_size": pp,
        },
        "dynamic_batching": {
            "enabled": True,
            "train_mb_tokens": 128,
            "logprob_mb_tokens": 128,
            "sequence_length_round": 4,
        },
        "sequence_packing": {
            "enabled": False,
        },
        "optimizer": {
            "name": "torch.optim.AdamW",
            "lr": 5e-6,
            "weight_decay": 0.01,
            "betas": [0.9, 0.999],
        },
    }


def create_megatron_config(
    model_name: str, tp: int, pp: int = 1, cp: int = 1
) -> PolicyConfig:
    """Create a Megatron configuration for testing."""
    return {
        "model_name": model_name,
        "tokenizer": {"name": model_name},
        "generation_batch_size": 1,
        "train_global_batch_size": 4,
        "train_micro_batch_size": 1,
        "learning_rate": 5e-6,
        "logprob_batch_size": 1,
        "precision": "float32",
        "offload_optimizer_for_logprob": False,
        "generation": {
            "backend": "hf",
            "temperature": 1.0,
            "top_p": 1.0,
            "top_k": None,
            "max_new_tokens": 16,
            "stop_token_ids": None,
            "stop_strings": None,
            "colocated": {
                "enabled": True,
                "resources": {
                    "gpus_per_node": None,
                    "num_nodes": None,
                },
            },
        },
        "megatron_cfg": {
            "enabled": True,
            "tensor_model_parallel_size": tp,
            "pipeline_model_parallel_size": pp,
            "context_parallel_size": cp,
        },
        "dynamic_batching": {
            "enabled": pp == 1,  # Only enable for single pipeline parallel stage
            "train_mb_tokens": 128,
            "logprob_mb_tokens": 128,
            "sequence_length_round": 4,
        },
        "sequence_packing": {
            "enabled": False,
        },
        "optimizer": {
            "name": "torch.optim.AdamW",
            "lr": 5e-6,
            "weight_decay": 0.01,
            "betas": [0.9, 0.999],
        },
    }


def _dflash_config() -> MegatronDFlashDraftConfig:
    return MegatronDFlashDraftConfig(
        enabled=True,
        gamma=5,
        anchors_per_sample=2,
        mask_token_id=151669,
        target_hidden_state_layer_ids=[1, 9, 17, 25, 33],
    )


def _dspark_config() -> MegatronDSparkDraftConfig:
    return MegatronDSparkDraftConfig(
        enabled=True,
        block_size=6,
        anchors_per_sample=2,
        mask_token_id=151669,
        target_hidden_state_layer_ids=[1, 9, 17, 25, 33],
    )


@pytest.mark.parametrize("draft_config", [_dflash_config(), _dspark_config()])
@patch.dict("os.environ", {"TORCH_CUDA_ARCH_LIST": "10.0"})
@patch("nemo_rl.models.policy.lm_policy.RayWorkerGroup")
def test_megatron_packed_policy_accepts_capable_draft_provider(
    mock_ray_worker_group,
    draft_config,
) -> None:
    config = create_megatron_config("test-model", tp=2, cp=2)
    config["dynamic_batching"]["enabled"] = False
    config["sequence_packing"] = {
        "enabled": True,
        "algorithm": "modified_first_fit_decreasing",
    }
    config["make_sequence_length_divisible_by"] = 16
    config["megatron_cfg"]["sequence_parallel"] = True
    config["draft"] = draft_config

    with patch(
        "nemo_rl.models.policy.lm_policy.get_hf_config",
        side_effect=ValueError("unsupported test model"),
    ):
        Policy(
            cluster=create_mock_cluster(world_size=4),
            config=config,
            tokenizer=create_mock_tokenizer(),
        )

    mock_ray_worker_group.assert_called_once()


# EAGLE-3 gained a packed path upstream, so force the capability off to keep
# the provider-capability guard itself under test.
@patch.object(Eagle3DraftConfig, "supports_sequence_packing", False)
@patch("nemo_rl.models.policy.lm_policy.RayWorkerGroup")
def test_megatron_packed_policy_rejects_draft_without_packing_capability(
    mock_ray_worker_group,
) -> None:
    config = create_megatron_config("test-model", tp=2)
    config["dynamic_batching"]["enabled"] = False
    config["sequence_packing"] = {
        "enabled": True,
        "algorithm": "modified_first_fit_decreasing",
    }
    config["make_sequence_length_divisible_by"] = 16
    config["draft"] = Eagle3DraftConfig(enabled=True)

    with pytest.raises(ValueError, match="provider does not support sequence packing"):
        Policy(
            cluster=create_mock_cluster(world_size=2),
            config=config,
            tokenizer=create_mock_tokenizer(),
        )

    mock_ray_worker_group.assert_not_called()


def set_vllm_generation(
    config: PolicyConfig, vllm_cfg_overrides: dict[str, object]
) -> PolicyConfig:
    config["generation"] = {
        "backend": "vllm",
        "temperature": 1.0,
        "top_p": 1.0,
        "top_k": None,
        "max_new_tokens": 16,
        "stop_token_ids": None,
        "stop_strings": None,
        "colocated": {
            "enabled": False,
            "resources": {
                "gpus_per_node": 1,
                "num_nodes": 1,
            },
        },
        "vllm_cfg": {
            "tensor_parallel_size": 1,
            "pipeline_parallel_size": 1,
            "expert_parallel_size": 1,
            "gpu_memory_utilization": 0.6,
            "max_model_len": 128,
            "skip_tokenizer_init": True,
            "async_engine": False,
            "kv_cache_dtype": "auto",
            **vllm_cfg_overrides,
        },
    }
    return config


def construct_policy_with_mocks(config: PolicyConfig) -> Policy:
    with (
        patch.dict("os.environ", {"TORCH_CUDA_ARCH_LIST": "9.0"}),
        patch("nemo_rl.models.policy.lm_policy.RayQueue"),
        patch("nemo_rl.models.policy.lm_policy.RayWorkerBuilder"),
        patch("nemo_rl.models.policy.lm_policy.RayWorkerGroup"),
        patch(
            "nemo_rl.models.policy.lm_policy.get_hf_config",
            return_value=SimpleNamespace(),
        ),
        patch("nemo_rl.models.policy.lm_policy.FLOPTracker.from_config"),
    ):
        return Policy(
            cluster=create_mock_cluster(world_size=1),
            config=config,
            tokenizer=create_mock_tokenizer(),
        )


def test_policy_accepts_matched_vllm_and_megatron_fp32_lm_head():
    config = create_megatron_config("test-model", tp=1)
    config["megatron_cfg"]["fp32_lm_head"] = True
    set_vllm_generation(config, {"fp32_lm_head": True})

    policy = construct_policy_with_mocks(config)

    assert policy.worker_group is not None


@pytest.mark.parametrize(
    ("trainer_fp32", "vllm_fp32"),
    [
        (True, False),
        (False, True),
    ],
)
def test_policy_rejects_mismatched_vllm_and_megatron_fp32_lm_head(
    trainer_fp32, vllm_fp32
):
    config = create_megatron_config("test-model", tp=1)
    config["megatron_cfg"]["fp32_lm_head"] = trainer_fp32
    set_vllm_generation(config, {"fp32_lm_head": vllm_fp32})

    with (
        patch("nemo_rl.models.policy.lm_policy.RayWorkerGroup") as worker_group,
        pytest.raises(ValueError, match="both Megatron training and vLLM generation"),
    ):
        Policy(
            cluster=create_mock_cluster(world_size=1),
            config=config,
            tokenizer=create_mock_tokenizer(),
        )

    worker_group.assert_not_called()


def test_policy_rejects_vllm_fp32_lm_head_with_automodel_trainer():
    config = create_automodel_config("test-model", tp=1)
    set_vllm_generation(config, {"fp32_lm_head": True})

    with (
        patch("nemo_rl.models.policy.lm_policy.RayWorkerGroup") as worker_group,
        pytest.raises(ValueError, match="Automodel has no matching"),
    ):
        Policy(
            cluster=create_mock_cluster(world_size=1),
            config=config,
            tokenizer=create_mock_tokenizer(),
        )

    worker_group.assert_not_called()


def test_policy_accepts_vllm_fp32_lm_head_disabled_with_automodel_trainer():
    config = create_automodel_config("test-model", tp=1)
    set_vllm_generation(config, {})

    policy = construct_policy_with_mocks(config)

    assert policy.worker_group is not None


def test_policy_rejects_legacy_fp32_lm_head_env_var():
    config = create_automodel_config("test-model", tp=1)
    set_vllm_generation(config, {"env_vars": {LEGACY_VLLM_FP32_LM_HEAD_ENV_VAR: "1"}})

    with (
        patch("nemo_rl.models.policy.lm_policy.RayWorkerGroup") as worker_group,
        pytest.raises(ValueError, match="no longer read"),
    ):
        Policy(
            cluster=create_mock_cluster(world_size=1),
            config=config,
            tokenizer=create_mock_tokenizer(),
        )

    worker_group.assert_not_called()


@pytest.mark.parametrize("where", ["hf_config_overrides", "vllm_kwargs"])
def test_policy_rejects_head_dtype_hf_override(where):
    config = create_megatron_config("test-model", tp=1)
    set_vllm_generation(config, {})
    if where == "hf_config_overrides":
        config["hf_config_overrides"] = {"head_dtype": "float32"}
    else:
        config["generation"]["vllm_kwargs"] = {
            "hf_overrides": {"head_dtype": "float32"}
        }

    with (
        patch("nemo_rl.models.policy.lm_policy.RayWorkerGroup") as worker_group,
        pytest.raises(ValueError, match="head_dtype is not supported"),
    ):
        Policy(
            cluster=create_mock_cluster(world_size=1),
            config=config,
            tokenizer=create_mock_tokenizer(),
        )

    worker_group.assert_not_called()


def test_policy_rejects_megatron_fp32_lm_head_with_fused_logprobs():
    config = create_megatron_config("test-model", tp=1)
    config["megatron_cfg"]["fp32_lm_head"] = True
    config["megatron_cfg"]["use_fused_linear_logprobs"] = True
    set_vllm_generation(config, {"fp32_lm_head": True})

    with (
        patch("nemo_rl.models.policy.lm_policy.RayWorkerGroup") as worker_group,
        pytest.raises(ValueError, match="use_fused_linear_logprobs"),
    ):
        Policy(
            cluster=create_mock_cluster(world_size=1),
            config=config,
            tokenizer=create_mock_tokenizer(),
        )

    worker_group.assert_not_called()


def test_validate_fp32_lm_head_rejects_fused_logprobs_without_generation():
    from nemo_rl.models.policy.utils import validate_fp32_lm_head_config

    config = create_megatron_config("test-model", tp=1)
    del config["generation"]
    config["megatron_cfg"]["fp32_lm_head"] = True
    config["megatron_cfg"]["use_fused_linear_logprobs"] = True

    with pytest.raises(ValueError, match="use_fused_linear_logprobs"):
        validate_fp32_lm_head_config(
            config, megatron_enabled=True, automodel_enabled=False
        )


def test_policy_rejects_non_bool_megatron_fp32_lm_head():
    config = create_megatron_config("test-model", tp=1)
    config["megatron_cfg"]["fp32_lm_head"] = "tf32"
    set_vllm_generation(config, {"fp32_lm_head": True})

    with (
        patch("nemo_rl.models.policy.lm_policy.RayWorkerGroup") as worker_group,
        pytest.raises(ValueError, match="true or false"),
    ):
        Policy(
            cluster=create_mock_cluster(world_size=1),
            config=config,
            tokenizer=create_mock_tokenizer(),
        )

    worker_group.assert_not_called()


def test_policy_accepts_megatron_fp32_lm_head_with_megatron_generation():
    config = create_megatron_config("test-model", tp=1)
    config["megatron_cfg"]["fp32_lm_head"] = True
    config["generation"]["backend"] = "megatron"

    policy = construct_policy_with_mocks(config)

    assert policy.worker_group is not None


def test_policy_flops_tracker_uses_hf_config_overrides() -> None:
    cluster = create_mock_cluster(world_size=1)
    tokenizer = create_mock_tokenizer()
    config = create_automodel_config("test/model", tp=1)
    overrides = {"qk_rope_head_dim": 64}
    config["hf_config_overrides"] = overrides
    model_config = MagicMock()

    with (
        patch("nemo_rl.models.policy.lm_policy.RayWorkerGroup"),
        patch(
            "nemo_rl.models.policy.lm_policy.get_hf_config",
            return_value=model_config,
        ) as mock_get_hf_config,
        patch(
            "nemo_rl.models.policy.lm_policy.FLOPTracker.from_config"
        ) as mock_from_config,
    ):
        Policy(cluster=cluster, config=config, tokenizer=tokenizer)

    mock_get_hf_config.assert_called_once_with("test/model", **overrides)
    mock_from_config.assert_called_once_with("test/model", model_config)


@patch("nemo_rl.models.policy.lm_policy.RayWorkerGroup")
def test_nvfp4_pertoken_rejects_automodel_training_backend(
    mock_ray_worker_group,
    tiny_llama_model_path,
):
    config = create_automodel_config(tiny_llama_model_path, tp=1)
    config["generation"]["backend"] = "vllm"
    config["generation"]["nvfp4_pertoken_rollout"] = {"enabled": True}

    with pytest.raises(ValueError, match="requires the Megatron training backend"):
        Policy(
            cluster=create_mock_cluster(world_size=1),
            config=config,
            tokenizer=create_mock_tokenizer(),
        )

    mock_ray_worker_group.assert_not_called()


@pytest.mark.parametrize(
    ("configured_extension_fqn", "explicit_extension_fqn"),
    [
        ("tests.extensions.CustomPolicyWorker", None),
        (None, "tests.extensions.CustomPolicyWorker"),
        (
            "tests.extensions.CustomPolicyWorker",
            "tests.extensions.CustomPolicyWorker",
        ),
    ],
)
def test_policy_selects_worker_extension_from_config_or_constructor(
    configured_extension_fqn: str | None,
    explicit_extension_fqn: str | None,
) -> None:
    config = create_automodel_config("test-model", tp=1)
    if configured_extension_fqn is not None:
        config["worker_extension_cls_fqn"] = configured_extension_fqn
    with (
        patch("nemo_rl.models.policy.lm_policy.get_hf_config"),
        patch("nemo_rl.models.policy.lm_policy.FLOPTracker"),
        patch("nemo_rl.models.policy.lm_policy.RayQueue"),
        patch.dict(
            "nemo_rl.distributed.ray_actor_environment_registry.ACTOR_ENVIRONMENT_REGISTRY",
            {"tests.extensions.CustomPolicyWorker": "python"},
        ),
        patch("nemo_rl.models.policy.lm_policy.RayWorkerBuilder") as worker_builder,
        patch("nemo_rl.models.policy.lm_policy.RayWorkerGroup"),
        pytest.warns(DeprecationWarning, match="constructor|deprecated")
        if explicit_extension_fqn is not None
        else nullcontext(),
    ):
        Policy(
            cluster=create_mock_cluster(world_size=1),
            config=config,
            tokenizer=create_mock_tokenizer(),
            worker_extension_cls_fqn=explicit_extension_fqn,
        )

    assert worker_builder.call_args.args[0] == "tests.extensions.CustomPolicyWorker"
    assert config["worker_extension_cls_fqn"] == "tests.extensions.CustomPolicyWorker"


@pytest.mark.parametrize(
    ("backend", "expected_worker"),
    [
        (
            "automodel",
            "nemo_rl.modelopt.models.policy.workers.automodel_quant_policy_worker.AutomodelQuantPolicyWorker",
        ),
        (
            "megatron",
            "nemo_rl.modelopt.models.policy.workers.megatron_quant_policy_worker.MegatronQuantPolicyWorker",
        ),
    ],
)
@pytest.mark.parametrize("source", ["implicit", "config", "constructor"])
def test_policy_quant_worker_is_selected_from_config(
    backend: str, expected_worker: str, source: str, monkeypatch
) -> None:
    """Legacy recipes and explicit FQNs must launch the same registered worker."""
    monkeypatch.setenv("TORCH_CUDA_ARCH_LIST", "9.0")
    config = (
        create_megatron_config("test-model", tp=1)
        if backend == "megatron"
        else create_automodel_config("test-model", tp=1)
    )

    config["quant_cfg"] = "NVFP4"
    if source == "config":
        config["worker_extension_cls_fqn"] = expected_worker

    with (
        patch("nemo_rl.models.policy.lm_policy.RayQueue"),
        patch("nemo_rl.models.policy.lm_policy.RayWorkerBuilder") as worker_builder,
        patch("nemo_rl.models.policy.lm_policy.RayWorkerGroup"),
        patch("nemo_rl.models.policy.lm_policy.get_hf_config"),
        patch("nemo_rl.models.policy.lm_policy.FLOPTracker"),
        pytest.warns(UserWarning, match="setting it automatically")
        if source == "implicit"
        else pytest.warns(DeprecationWarning, match="deprecated")
        if source == "constructor"
        else nullcontext(),
    ):
        Policy(
            cluster=create_mock_cluster(world_size=1),
            config=config,
            tokenizer=create_mock_tokenizer(),
            worker_extension_cls_fqn=expected_worker
            if source == "constructor"
            else None,
        )

    assert worker_builder.call_args.args[0] == expected_worker
    assert (
        worker_builder.call_args.args[1]["worker_extension_cls_fqn"] == expected_worker
    )
    assert config["worker_extension_cls_fqn"] == expected_worker


_MEGATRON_WORKERS = "nemo_rl.models.policy.workers.megatron_policy_worker."


def _construct_megatron_policy(config: PolicyConfig) -> tuple[MagicMock, MagicMock]:
    """Build a Policy with the Ray side mocked; return the worker builder and group mocks."""
    with (
        patch("nemo_rl.models.policy.lm_policy.get_hf_config"),
        patch("nemo_rl.models.policy.lm_policy.FLOPTracker"),
        patch("nemo_rl.models.policy.lm_policy.RayQueue"),
        patch.dict("os.environ", {"TORCH_CUDA_ARCH_LIST": "9.0"}),
        patch("nemo_rl.models.policy.lm_policy.RayWorkerBuilder") as worker_builder,
        patch("nemo_rl.models.policy.lm_policy.RayWorkerGroup") as worker_group,
    ):
        Policy(
            cluster=create_mock_cluster(world_size=1),
            config=config,
            tokenizer=create_mock_tokenizer(),
        )
    return worker_builder, worker_group


@pytest.mark.parametrize("role", [None, "prefill", "decode"])
def test_every_megatron_engine_role_uses_the_one_policy_worker(
    role: str | None,
) -> None:
    """A prefill or decode engine behind Dynamo is a plain MegatronPolicyWorker.

    Its Dynamo hooks act on ``generation._disaggregation_role`` inside the worker, so
    there is no second actor class (or venv) to pick.
    """
    config = create_megatron_config("test-model", tp=1)
    config["generation"]["backend"] = "megatron"
    if role is not None:
        config["generation"]["_disaggregation_role"] = role

    worker_builder, _ = _construct_megatron_policy(config)

    assert (
        worker_builder.call_args.args[0] == _MEGATRON_WORKERS + "MegatronPolicyWorker"
    )


def test_a_worker_extension_is_kept_for_a_dynamo_engine() -> None:
    """An extension built on MegatronPolicyWorkerImpl keeps the Dynamo hooks."""
    config = create_megatron_config("test-model", tp=1)
    config["generation"]["backend"] = "megatron"
    config["generation"]["_disaggregation_role"] = "decode"

    with (
        patch("nemo_rl.models.policy.lm_policy.get_hf_config"),
        patch("nemo_rl.models.policy.lm_policy.FLOPTracker"),
        patch("nemo_rl.models.policy.lm_policy.RayQueue"),
        patch.dict("os.environ", {"TORCH_CUDA_ARCH_LIST": "9.0"}),
        patch.dict(
            "nemo_rl.distributed.ray_actor_environment_registry.ACTOR_ENVIRONMENT_REGISTRY",
            {"tests.extensions.CustomPolicyWorker": "python"},
        ),
        patch("nemo_rl.models.policy.lm_policy.RayWorkerBuilder") as worker_builder,
        patch("nemo_rl.models.policy.lm_policy.RayWorkerGroup"),
    ):
        Policy(
            cluster=create_mock_cluster(world_size=1),
            config=config,
            tokenizer=create_mock_tokenizer(),
            worker_extension_cls_fqn="tests.extensions.CustomPolicyWorker",
        )

    assert worker_builder.call_args.args[0] == "tests.extensions.CustomPolicyWorker"


@pytest.mark.parametrize(
    ("config_updates", "explicit_extension_fqn", "error_match"),
    [
        (
            {
                "worker_extension_cls_fqn": "tests.extensions.CustomPolicyWorker",
                "quant_cfg": "NVFP4",
            },
            None,
            "quantization requires worker_extension_cls_fqn=.*AutomodelQuantPolicyWorker",
        ),
        (
            {"quant_cfg": "NVFP4"},
            "tests.extensions.CustomPolicyWorker",
            "quantization requires worker_extension_cls_fqn=.*AutomodelQuantPolicyWorker",
        ),
        (
            {"worker_extension_cls_fqn": "tests.extensions.ConfigWorker"},
            "tests.extensions.ArgumentWorker",
            "different values",
        ),
    ],
)
def test_policy_rejects_invalid_worker_extension_config(
    config_updates,
    explicit_extension_fqn,
    error_match,
) -> None:
    config = create_automodel_config("test-model", tp=1)
    config.update(config_updates)

    cluster = create_mock_cluster(world_size=1)
    with (
        patch("nemo_rl.models.policy.lm_policy.RayWorkerBuilder") as worker_builder,
        pytest.raises(ValueError, match=error_match),
    ):
        Policy(
            cluster=cluster,
            config=config,
            tokenizer=create_mock_tokenizer(),
            worker_extension_cls_fqn=explicit_extension_fqn,
        )
    worker_builder.assert_not_called()


@pytest.mark.parametrize("from_config", [False, True])
def test_policy_rejects_unregistered_worker_extension(from_config: bool) -> None:
    extension_fqn = "tests.extensions.UnregisteredPolicyWorker"
    config = create_automodel_config("test-model", tp=1)
    if from_config:
        config["worker_extension_cls_fqn"] = extension_fqn
    cluster = create_mock_cluster(world_size=1)

    with (
        patch("nemo_rl.models.policy.lm_policy.RayWorkerGroup") as worker_group,
        pytest.raises(ValueError, match="No actor environment registered"),
    ):
        Policy(
            cluster=cluster,
            config=config,
            tokenizer=create_mock_tokenizer(),
            worker_extension_cls_fqn=None if from_config else extension_fqn,
        )

    worker_group.assert_not_called()


def test_policy_rejects_unregistered_resolved_worker_without_worker_extension() -> None:
    """The resolved worker is checked even when the config names no extension."""
    config = create_automodel_config("test-model", tp=1)
    cluster = create_mock_cluster(world_size=1)

    with (
        patch(
            "nemo_rl.models.policy.lm_policy.resolve_policy_worker_cls",
            return_value="tests.extensions.UnregisteredPolicyWorker",
        ),
        patch("nemo_rl.models.policy.lm_policy.get_hf_config"),
        patch("nemo_rl.models.policy.lm_policy.FLOPTracker"),
        patch("nemo_rl.models.policy.lm_policy.RayQueue"),
        patch("nemo_rl.models.policy.lm_policy.RayWorkerGroup") as worker_group,
        pytest.raises(ValueError, match="No actor environment registered"),
    ):
        Policy(cluster=cluster, config=config, tokenizer=create_mock_tokenizer())

    assert config.get("worker_extension_cls_fqn") is None
    worker_group.assert_not_called()


@pytest.mark.parametrize(
    "world_size,tp,cp,should_pass,expected_error_type,description",
    [
        # Valid cases - Automodel backend (all cases here use PP=1)
        (8, 8, 1, True, None, "Valid: DP=1, TP=8, PP=1, CP=1"),
        (16, 8, 1, True, None, "Valid: DP=2, TP=8, PP=1, CP=1"),
        (8, 4, 2, True, None, "Valid: DP=1, TP=4, PP=1, CP=2"),
        (16, 4, 2, True, None, "Valid: DP=2, TP=4, PP=1, CP=2"),
        (1, 1, 1, True, None, "Valid: Minimal config DP=1, TP=1, PP=1, CP=1"),
        # Invalid cases - insufficient world_size (DP < 1)
        (4, 8, 1, False, "insufficient", "Invalid: DP=0.5, TP=8, PP=1, CP=1"),
        (2, 8, 1, False, "insufficient", "Invalid: DP=0.25, TP=8, PP=1, CP=1"),
        (4, 4, 2, False, "insufficient", "Invalid: DP=0.5, TP=4, PP=1, CP=2"),
        # Invalid cases - not divisible (DP not integer)
        (10, 4, 2, False, "divisible", "Invalid: DP=1.25, TP=4, PP=1, CP=2"),
        (9, 8, 1, False, "divisible", "Invalid: DP=1.125, TP=8, PP=1, CP=1"),
        (6, 4, 1, False, "divisible", "Invalid: DP=1.5, TP=4, PP=1, CP=1"),
    ],
)
@patch("nemo_rl.models.policy.lm_policy.RayWorkerGroup")
def test_world_size_validation_automodel(
    mock_ray_worker_group,
    tiny_llama_model_path,
    world_size,
    tp,
    cp,
    should_pass,
    expected_error_type,
    description,
):
    """Test world_size validation with Automodel backend.

    Note: all cases here use PP=1.
    Tests the constraint: world_size = DP * PP * CP * TP where DP >= 1 and DP must be integer.
    """
    cluster = create_mock_cluster(world_size)
    tokenizer = create_mock_tokenizer()
    config = create_automodel_config(tiny_llama_model_path, tp, pp=1, cp=cp)

    # Mock RayWorkerGroup to prevent actual worker creation
    mock_worker_group_instance = MagicMock()
    mock_ray_worker_group.return_value = mock_worker_group_instance

    if should_pass:
        # Should succeed without raising an exception
        try:
            policy = Policy(cluster=cluster, config=config, tokenizer=tokenizer)
            # Verify the calculated DP makes sense
            expected_dp = world_size // (1 * cp * tp)  # PP=1
            assert expected_dp >= 1, f"Expected DP should be >= 1, got {expected_dp}"
            # Verify that worker group was created (validation passed)
            mock_ray_worker_group.assert_called_once()
        except Exception as e:
            pytest.fail(f"Expected success for {description}, but got error: {e}")
    else:
        # Should raise ValueError with specific error type
        with pytest.raises(ValueError) as exc_info:
            Policy(cluster=cluster, config=config, tokenizer=tokenizer)

        error_msg = str(exc_info.value)
        if expected_error_type == "insufficient":
            assert "insufficient" in error_msg, (
                f"Expected 'insufficient' error for {description}"
            )
            assert "DP must be ≥ 1" in error_msg, (
                f"Expected DP constraint message for {description}"
            )
        elif expected_error_type == "divisible":
            assert "must be divisible" in error_msg, (
                f"Expected 'divisible' error for {description}"
            )
            assert "not an integer" in error_msg, (
                f"Expected integer constraint message for {description}"
            )
        # For failing cases, worker group should not be created
        mock_ray_worker_group.assert_not_called()


@patch("nemo_rl.models.policy.lm_policy.RayWorkerGroup")
def test_automodel_dp_replicate_size_sets_batching_dp(
    mock_ray_worker_group,
    tiny_llama_model_path,
):
    """Test that dp_replicate_size is separated from the batching DP axis."""
    cluster = create_mock_cluster(world_size=8)
    tokenizer = create_mock_tokenizer()
    config = create_automodel_config(tiny_llama_model_path, tp=1)
    config["automodel_cfg"]["dp_replicate_size"] = 2

    policy = Policy(cluster=cluster, config=config, tokenizer=tokenizer)

    assert policy.sharding_annotations.shape["data_parallel"] == 8
    assert policy.sharding_annotations.get_axis_size("data_parallel") == 8
    mock_ray_worker_group.assert_called_once()


@patch("nemo_rl.models.policy.lm_policy.RayWorkerGroup")
def test_automodel_hsdp_dispatches_distinct_batches(
    mock_ray_worker_group,
    tiny_llama_model_path,
):
    """Test that HSDP (dp_replicate_size > 1) dispatches distinct batches to all replicas.

    The bug was that dp_replicate workers received identical batches.
    By unifying dp_shard and dp_replicate into a single data_parallel axis,
    we ensure data.shard_by_batch_size is called with the FULL DP product,
    and run_all_workers_sharded_data shards across all of them.
    """
    cluster = create_mock_cluster(world_size=8)
    tokenizer = create_mock_tokenizer()
    config = create_automodel_config(tiny_llama_model_path, tp=1)
    config["automodel_cfg"]["dp_replicate_size"] = 2  # HSDP enabled

    policy = Policy(cluster=cluster, config=config, tokenizer=tokenizer)

    # Mock data
    mock_data = MagicMock()
    # Create 8 distinct shards to prove each of the 8 DP workers gets unique data
    mock_lengths = MagicMock()
    mock_lengths.tolist.return_value = [10]
    mock_shards = [
        {"input_lengths": mock_lengths, "id": f"shard_{i}"} for i in range(8)
    ]
    mock_data.shard_by_batch_size.return_value = (mock_shards, None)

    mock_loss_fn = MagicMock()

    # Call train to trigger data dispatch
    policy.train(
        data=mock_data,
        loss_fn=mock_loss_fn,
        gbs=32,
        mbs=4,
    )

    # 1. Assert data was sharded into 8 distinct pieces (the full DP product)
    mock_data.shard_by_batch_size.assert_called_once()
    called_dp_size = mock_data.shard_by_batch_size.call_args[0][0]
    assert called_dp_size == 8, (
        f"Data should be sharded into 8 pieces, got {called_dp_size}"
    )

    # 2. Assert the 8 distinct pieces were sent to the workers sharded across data_parallel
    mock_worker_group = mock_ray_worker_group.return_value
    mock_worker_group.run_all_workers_sharded_data.assert_any_call(
        "train",
        data=mock_shards,  # The 8 distinct shards are passed directly
        in_sharded_axes=["data_parallel"],  # They are sharded across the unified axis
        replicate_on_axes=["context_parallel", "tensor_parallel", "pipeline_parallel"],
        output_is_replicated=[
            "context_parallel",
            "tensor_parallel",
            "pipeline_parallel",
        ],
        common_kwargs={
            "loss_fn": mock_loss_fn,
            "eval_mode": False,
            "gbs": 32,
            "mbs": 4,
            "check_dim_skip_keys": None,
        },
    )


@pytest.mark.parametrize(
    "world_size,tp,pp,cp,should_pass,expected_error_type,description",
    [
        # Valid cases - Megatron backend (supports PP > 1)
        (
            32,
            8,
            4,
            1,
            True,
            None,
            "Valid: DP=1, TP=8, PP=4, CP=1 (original error case fixed)",
        ),
        (64, 8, 4, 1, True, None, "Valid: DP=2, TP=8, PP=4, CP=1"),
        (16, 4, 2, 2, True, None, "Valid: DP=1, TP=4, PP=2, CP=2"),
        # Invalid cases - insufficient world_size (DP < 1)
        (
            8,
            8,
            4,
            1,
            False,
            "insufficient",
            "Invalid: DP=0.25, TP=8, PP=4, CP=1 (original error)",
        ),
        (16, 8, 4, 1, False, "insufficient", "Invalid: DP=0.5, TP=8, PP=4, CP=1"),
        # Invalid cases - not divisible (DP not integer)
        (33, 8, 4, 1, False, "divisible", "Invalid: DP=1.03, TP=8, PP=4, CP=1"),
        (18, 4, 2, 2, False, "divisible", "Invalid: DP=1.125, TP=4, PP=2, CP=2"),
    ],
)
@patch("nemo_rl.models.policy.lm_policy.RayWorkerGroup")
def test_world_size_validation_megatron(
    mock_ray_worker_group,
    tiny_llama_model_path,
    world_size,
    tp,
    pp,
    cp,
    should_pass,
    expected_error_type,
    description,
):
    """Test world_size validation with Megatron backend.

    Megatron backend supports pipeline parallelism (PP > 1).
    Tests the constraint: world_size = DP * PP * CP * TP where DP >= 1 and DP must be integer.
    Note: Expert Parallelism (EP) is handled internally by Megatron-Core, not at the worker level.
    """
    cluster = create_mock_cluster(world_size)
    tokenizer = create_mock_tokenizer()
    config = create_megatron_config(tiny_llama_model_path, tp, pp, cp)

    # Mock RayWorkerGroup to prevent actual worker creation
    mock_worker_group_instance = MagicMock()
    mock_ray_worker_group.return_value = mock_worker_group_instance

    if should_pass:
        # Should succeed without raising an exception
        try:
            policy = Policy(cluster=cluster, config=config, tokenizer=tokenizer)
            # Verify the calculated DP makes sense
            expected_dp = world_size // (pp * cp * tp)
            assert expected_dp >= 1, f"Expected DP should be >= 1, got {expected_dp}"
            # Verify that worker group was created (validation passed)
            mock_ray_worker_group.assert_called_once()
        except Exception as e:
            pytest.fail(f"Expected success for {description}, but got error: {e}")
    else:
        # Should raise ValueError with specific error type
        with pytest.raises(ValueError) as exc_info:
            Policy(cluster=cluster, config=config, tokenizer=tokenizer)

        error_msg = str(exc_info.value)
        if expected_error_type == "insufficient":
            assert "insufficient" in error_msg, (
                f"Expected 'insufficient' error for {description}"
            )
            assert "DP must be ≥ 1" in error_msg, (
                f"Expected DP constraint message for {description}"
            )
        elif expected_error_type == "divisible":
            assert "must be divisible" in error_msg, (
                f"Expected 'divisible' error for {description}"
            )
            assert "not an integer" in error_msg, (
                f"Expected integer constraint message for {description}"
            )
        # For failing cases, worker group should not be created
        mock_ray_worker_group.assert_not_called()
