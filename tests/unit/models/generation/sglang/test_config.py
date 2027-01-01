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

"""CPU-only validation of driver-owned SGLang runtime settings."""

import gc
import os
import sys
import weakref
from copy import deepcopy
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from omegaconf import OmegaConf
from pydantic import ValidationError

from nemo_rl.models.generation.sglang import sglang_generation, sglang_worker
from nemo_rl.models.generation.sglang.config import (
    SGLangFaultToleranceConfig,
    SglangSpecificArgs,
)
from nemo_rl.models.generation.sglang.sglang_generation import SGLangGeneration
from nemo_rl.utils.config import load_config


@pytest.mark.parametrize(
    ("enabled", "temperature", "inherited", "expected"),
    [
        (True, 0.5, "1", "0"),
        (True, 0.5, "TrUe", "0"),
        (True, 0.5, "0", "0"),
        (True, 0.5, None, "0"),
        (True, 1.0, "1", "1"),
        (False, 0.5, "true", "true"),
        (False, 0.5, None, None),
    ],
)
def test_reinforce_k_sglang_worker_logprobs(
    monkeypatch: pytest.MonkeyPatch,
    enabled: bool,
    temperature: float,
    inherited: str | None,
    expected: str | None,
) -> None:
    key = "SGLANG_RETURN_ORIGINAL_LOGPROB"
    if inherited is None:
        monkeypatch.delenv(key, raising=False)
    else:
        monkeypatch.setenv(key, inherited)
    monkeypatch.delenv("NRL_WORKER_ENV_EXCLUDE", raising=False)
    monkeypatch.setattr(
        "nemo_rl.distributed.ray_actor_environment_registry.get_actor_python_env",
        lambda _: sys.executable,
    )
    config = load_config(
        Path(__file__).resolve().parents[5]
        / "examples/configs/grpo_math_1B_sglang.yaml"
    ).policy.generation
    config.temperature = temperature
    config.sglang_cfg.sglang_server_config.num_gpus = 1

    # Capture the final Ray actor options without launching a router or engine.
    cluster = MagicMock(num_gpus_per_node=1, max_colocated_worker_groups=1)
    monkeypatch.setattr(
        sglang_generation, "get_reordered_bundle", lambda _: ([0], [0], None)
    )
    monkeypatch.setattr(
        sglang_generation, "_start_router", lambda _: ("localhost", 3000, None)
    )

    class StopBeforeActorLaunch(Exception):
        pass

    worker = MagicMock()
    worker.options.side_effect = StopBeforeActorLaunch
    monkeypatch.setattr(sglang_generation, "SGLangGenerationWorker", worker)
    with pytest.raises(StopBeforeActorLaunch):
        SGLangGeneration(
            cluster,
            OmegaConf.to_container(config, resolve=True),
            reinforce_k_enabled=enabled,
        )
    runtime_env = worker.options.call_args.kwargs["runtime_env"]
    assert runtime_env["env_vars"].get(key) == expected
    assert os.environ.get(key) == inherited


@pytest.mark.parametrize(
    "setting, expected", [(None, True), (True, True), (False, False)]
)
def test_worker_outlines_cache_default_and_opt_in(monkeypatch, setting, expected):
    config = load_config(
        Path(__file__).resolve().parents[5]
        / "examples/configs/grpo_math_1B_sglang.yaml"
    ).policy.generation
    # Exercise the worker fallback independently of the recipe's default.
    config.sglang_cfg.pop("disable_outlines_disk_cache")
    if setting is not None:
        config.sglang_cfg.disable_outlines_disk_cache = setting
    monkeypatch.setattr(sglang_worker, "_apply_sglang_compat_patches", lambda: None)
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    worker_class = sglang_worker.SGLangGenerationWorker.__ray_metadata__.modified_class
    worker = worker_class(gpus_per_node=1, sglang_cfg=config, rank=0, base_gpu_id=0)

    args = worker._compute_server_args(
        dist_init_addr="127.0.0.1:1500",
        nccl_port=1501,
        host="127.0.0.1",
        port=1502,
    )

    assert args["disable_outlines_disk_cache"] is expected


@pytest.mark.parametrize("backend", [None, "triton"])
def test_worker_forwards_optional_moe_runner_backend(monkeypatch, backend):
    config = load_config(
        Path(__file__).resolve().parents[5]
        / "examples/configs/grpo_math_1B_sglang.yaml"
    ).policy.generation
    if backend is not None:
        config.sglang_cfg.moe_runner_backend = backend
    monkeypatch.setattr(sglang_worker, "_apply_sglang_compat_patches", lambda: None)
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    worker_class = sglang_worker.SGLangGenerationWorker.__ray_metadata__.modified_class
    worker = worker_class(gpus_per_node=1, sglang_cfg=config, rank=0, base_gpu_id=0)

    args = worker._compute_server_args(
        dist_init_addr="127.0.0.1:1500",
        nccl_port=1501,
        host="127.0.0.1",
        port=1502,
    )

    if backend is None:
        assert "moe_runner_backend" not in args
    else:
        assert args["moe_runner_backend"] == backend


def test_fault_tolerance_validates_nested_settings_without_mutation():
    values = {
        "use_fault_tolerance": True,
        "rollout_health_check_interval": 0.5,
        "rollout_health_check_timeout": 2,
        "rollout_health_check_first_wait": 0,
        "rollout_max_restart_attempts": 0,
    }
    config = {"sglang_fault_tolerance_config": values, "model_path": "unrelated/model"}
    original = deepcopy(config)

    actual = SGLangFaultToleranceConfig.model_validate(
        config["sglang_fault_tolerance_config"]
    )

    assert actual.model_dump() == values
    assert config == original


def test_fault_tolerance_accepts_an_already_validated_model():
    config = SGLangFaultToleranceConfig(use_fault_tolerance=True)
    assert SGLangFaultToleranceConfig.model_validate(config) is config


def test_fault_tolerance_block_is_required_without_flat_fields():
    assert "sglang_fault_tolerance_config" in SglangSpecificArgs.__required_keys__
    assert not SGLangFaultToleranceConfig.model_fields.keys() & (
        SglangSpecificArgs.__annotations__.keys()
    )


def test_missing_fault_tolerance_block_fails_before_cluster_allocation(monkeypatch):
    cluster = MagicMock()
    loop_factory = MagicMock()
    monkeypatch.setattr(
        "nemo_rl.models.generation.sglang.sglang_generation.AsyncLoopThread",
        loop_factory,
    )
    with pytest.raises(KeyError, match="sglang_fault_tolerance_config"):
        SGLangGeneration(cluster, {"sglang_cfg": {}})
    cluster._init_placement_groups.assert_not_called()
    loop_factory.assert_not_called()


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("use_fault_tolerance", "true"),
        ("rollout_health_check_interval", 0),
        ("rollout_health_check_interval", -1),
        ("rollout_health_check_interval", True),
        ("rollout_health_check_interval", float("inf")),
        ("rollout_health_check_timeout", 0),
        ("rollout_health_check_timeout", "60"),
        ("rollout_health_check_timeout", float("nan")),
        ("rollout_health_check_first_wait", -1),
        ("rollout_health_check_first_wait", float("inf")),
        ("rollout_max_restart_attempts", -1),
        ("rollout_max_restart_attempts", True),
        ("rollout_max_restart_attempts", 1.5),
    ],
)
def test_fault_tolerance_rejects_invalid_values(key, value):
    with pytest.raises(ValidationError, match=key):
        SGLangFaultToleranceConfig.model_validate({key: value})


def test_invalid_fault_tolerance_fails_before_cluster_allocation(monkeypatch):
    cluster = MagicMock()
    loop_factory = MagicMock()
    monkeypatch.setattr(
        "nemo_rl.models.generation.sglang.sglang_generation.AsyncLoopThread",
        loop_factory,
    )
    with pytest.raises(ValidationError, match="rollout_max_restart_attempts"):
        SGLangGeneration(
            cluster,
            {
                "sglang_cfg": {
                    "sglang_fault_tolerance_config": {
                        "rollout_max_restart_attempts": -1
                    }
                }
            },
        )
    cluster._init_placement_groups.assert_not_called()
    loop_factory.assert_not_called()


@pytest.mark.parametrize("invalid_config", [True, False])
def test_failed_constructor_cleanup_is_repeatable_and_destructor_safe(
    monkeypatch, invalid_config
):
    cluster = MagicMock()

    def fail_placement(**kwargs):
        # A stored exception instance would retain the failed constructor's
        # traceback and keep the generation object alive during gc.collect().
        raise RuntimeError("placement failed")

    cluster._init_placement_groups.side_effect = fail_placement
    loop = MagicMock()
    loop_factory = MagicMock(return_value=loop)
    monkeypatch.setattr(
        "nemo_rl.models.generation.sglang.sglang_generation.AsyncLoopThread",
        loop_factory,
    )
    http_factory = MagicMock()
    monkeypatch.setattr(
        "nemo_rl.models.generation.sglang.sglang_generation.HttpClient",
        http_factory,
    )
    unraisable_errors = []
    monkeypatch.setattr(sys, "unraisablehook", unraisable_errors.append)
    destructor_calls = []
    original_destructor = SGLangGeneration.__del__

    def record_destructor(instance):
        destructor_calls.append(True)
        original_destructor(instance)

    monkeypatch.setattr(SGLangGeneration, "__del__", record_destructor)
    config = {"sglang_cfg": {"sglang_fault_tolerance_config": {}}}
    if invalid_config:
        config["sglang_cfg"]["sglang_fault_tolerance_config"] = {
            "rollout_max_restart_attempts": -1
        }
    expected_error = ValidationError if invalid_config else RuntimeError
    expected_message = (
        "rollout_max_restart_attempts" if invalid_config else "placement failed"
    )
    # Keep the failed instance reachable so cleanup is checked synchronously,
    # then let real garbage collection invoke its actual destructor too.
    generation = object.__new__(SGLangGeneration)
    with pytest.raises(expected_error, match=expected_message):
        generation.__init__(cluster, config)

    assert generation.shutdown()
    assert generation.shutdown()
    http_factory.assert_not_called()
    if invalid_config:
        cluster._init_placement_groups.assert_not_called()
        loop_factory.assert_not_called()
        loop.close.assert_not_called()
    else:
        cluster._init_placement_groups.assert_called_once_with(
            strategy="PACK", use_unified_pg=True
        )
        loop_factory.assert_called_once_with()
        loop.close.assert_called_once_with()

    reference = weakref.ref(generation)
    del generation
    gc.collect()
    assert reference() is None
    assert destructor_calls == [True]
    assert unraisable_errors == []
    if not invalid_config:
        loop.close.assert_called_once_with()
