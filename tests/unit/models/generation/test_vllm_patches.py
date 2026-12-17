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

"""Tests for the vLLM helpers that stay in nemo_rl/models/generation/vllm/patches.py.

NeMo RL's changes to vLLM live in its vLLM plugin and are tested in
tests/unit/nemo_rl_vllm_plugin/. This module covers the rest: the
``VLLM_RAY_EXTRA_ENV_VARS_TO_COPY`` merge is what carries
``RAY_ENABLE_UV_RUN_RUNTIME_ENV`` and every user ``extra_env_vars`` to the Ray
workers. It must add to what the caller set, not replace it, and it is plain
string handling, so it is cheap to pin. ``_apply_vllm_patches`` also registers
vLLM's Flint config with Transformers.
"""

import logging
import os
import sys
import types
from pathlib import Path
from unittest.mock import patch

import pytest
from transformers import CONFIG_MAPPING, AutoConfig

from nemo_rl.models.generation.vllm import patches


@pytest.fixture
def isolated_auto_config(monkeypatch: pytest.MonkeyPatch) -> None:
    # AutoConfig has no unregister API; keep worker registrations local to each test.
    monkeypatch.setattr(CONFIG_MAPPING, "_extra_content", {})


def _install_fake_vllm_modules(monkeypatch):
    vllm_module = types.ModuleType("vllm")
    logger_module = types.ModuleType("vllm.logger")
    logger_module.init_logger = lambda name: logging.getLogger(name)
    vllm_module.logger = logger_module
    monkeypatch.setitem(sys.modules, "vllm", vllm_module)
    monkeypatch.setitem(sys.modules, "vllm.logger", logger_module)
    # External Gym can run vLLM 0.32, whose configs module lacks FlintConfig.
    transformers_utils = types.ModuleType("vllm.transformers_utils")
    transformers_utils.configs = types.ModuleType("vllm.transformers_utils.configs")
    monkeypatch.setitem(sys.modules, "vllm.transformers_utils", transformers_utils)
    monkeypatch.setitem(
        sys.modules, "vllm.transformers_utils.configs", transformers_utils.configs
    )


def _stub_vllm_patches(monkeypatch, captured_extra_env_vars):
    monkeypatch.setattr(
        patches,
        "_forward_env_vars_to_ray_workers",
        lambda extra: captured_extra_env_vars.append(extra),
    )


@pytest.mark.vllm
@pytest.mark.usefixtures("isolated_auto_config")
def test_apply_vllm_patches_registers_flint(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _stub_vllm_patches(monkeypatch, [])
    (tmp_path / "config.json").write_text('{"model_type": "flint", "num_experts": 256}')

    assert "flint" not in CONFIG_MAPPING, (
        "Transformers now supports Flint natively. Remove the Flint registration "
        "from _apply_vllm_patches and delete this test."
    )
    patches._apply_vllm_patches()

    config = AutoConfig.from_pretrained(tmp_path)
    assert config.model_type == "flint"
    assert config.num_experts == 256

    with patch.object(AutoConfig, "register") as register:
        patches._apply_vllm_patches()
        register.assert_not_called()


@pytest.mark.usefixtures("isolated_auto_config")
def test_apply_vllm_patches_forwards_extra_env_vars(monkeypatch):
    _install_fake_vllm_modules(monkeypatch)
    captured_extra_env_vars = []
    _stub_vllm_patches(monkeypatch, captured_extra_env_vars)

    patches._apply_vllm_patches(extra_env_vars=["USER_VAR"])

    assert captured_extra_env_vars == [["USER_VAR"]]


def test_vllm_worker_forwards_extra_env_vars_to_vllm_patches(monkeypatch):
    from nemo_rl.models.generation.vllm import vllm_worker

    patch_calls = []
    monkeypatch.setattr(
        vllm_worker,
        "_apply_vllm_patches",
        lambda *, extra_env_vars: patch_calls.append(extra_env_vars),
    )

    vllm_worker.BaseVllmGenerationWorker(
        {
            "model_name": "model",
            "vllm_kwargs": {},
            "vllm_cfg": {
                "tensor_parallel_size": 1,
                "pipeline_parallel_size": 1,
                "expert_parallel_size": 1,
                "gpu_memory_utilization": 0.6,
                "precision": "bfloat16",
                "env_vars": {"USER_VAR": "value"},
            },
        },
        extra_env_vars=["EXPLICIT_VAR"],
    )

    assert patch_calls == [["EXPLICIT_VAR"]]


@pytest.mark.parametrize(
    "existing,extra,expected",
    [
        (None, None, "RAY_ENABLE_UV_RUN_RUNTIME_ENV"),
        ("", ["MY_VAR"], "MY_VAR,RAY_ENABLE_UV_RUN_RUNTIME_ENV"),
        # A value the caller already set must survive, not be clobbered.
        ("PRESET", ["MY_VAR"], "MY_VAR,PRESET,RAY_ENABLE_UV_RUN_RUNTIME_ENV"),
        # Duplicates collapse and surrounding whitespace is stripped.
        (
            " PRESET , MY_VAR ",
            ["MY_VAR"],
            "MY_VAR,PRESET,RAY_ENABLE_UV_RUN_RUNTIME_ENV",
        ),
    ],
)
def test_ray_extra_env_vars_merge_is_additive(monkeypatch, existing, extra, expected):
    """vLLM 0.25 replaced the ADDITIONAL_ENV_VARS source patch with this hook.

    It must add to whatever the caller already set rather than overwrite it --
    otherwise user ``extra_env_vars`` silently stop reaching the Ray workers.
    """
    if existing is None:
        monkeypatch.delenv("VLLM_RAY_EXTRA_ENV_VARS_TO_COPY", raising=False)
    else:
        monkeypatch.setenv("VLLM_RAY_EXTRA_ENV_VARS_TO_COPY", existing)

    patches._forward_env_vars_to_ray_workers(extra)

    assert os.environ["VLLM_RAY_EXTRA_ENV_VARS_TO_COPY"] == expected
