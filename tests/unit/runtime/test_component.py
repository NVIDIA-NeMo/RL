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
"""Exercise component command boundaries, allocation, and startup validation."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from typing import TYPE_CHECKING
from unittest.mock import Mock

import pytest

from nemo_rl.runtime.component import (
    ComponentAllocation,
    ComponentCommand,
    ComponentFacade,
)
from nemo_rl.runtime.hosts import validate_component_config

if TYPE_CHECKING:
    from nemo_rl.algorithms.single_controller_utils.config import MasterConfig

ROOT = Path(__file__).resolve().parents[3]


def test_allowed_command_preserves_inputs_and_backend_result() -> None:
    payload, result = object(), object()
    generate = Mock(return_value=result)
    facade = ComponentFacade(
        operations={"generate": generate},
        metadata={"role": "generation"},
        cleanup=Mock(),
    )
    assert facade.execute(ComponentCommand("generate", {"data": payload})) is result
    generate.assert_called_once_with(data=payload)
    with pytest.raises(ValueError, match="Unsupported component operation"):
        facade.execute(ComponentCommand("__getattribute__", {"name": "_cleanup"}))
    assert generate.call_count == 1


def test_shutdown_closes_admission_and_runs_cleanup_once() -> None:
    cleanup, train = Mock(), Mock()
    facade = ComponentFacade(
        operations={"train": train}, metadata={"role": "policy"}, cleanup=cleanup
    )
    assert facade.execute(ComponentCommand("status", {}))["ready"]
    facade.execute(ComponentCommand("shutdown", {}))
    facade.execute(ComponentCommand("shutdown", {}))
    assert not facade.execute(ComponentCommand("status", {}))["ready"]
    with pytest.raises(RuntimeError, match="closed"):
        facade.execute(ComponentCommand("train", {}))
    train.assert_not_called()
    cleanup.assert_called_once_with()


def test_backend_and_cleanup_errors_propagate() -> None:
    error = RuntimeError("backend rejected the batch")
    cleanup = Mock(side_effect=OSError("cleanup failed"))
    facade = ComponentFacade(
        operations={"train": Mock(side_effect=error)},
        metadata={},
        cleanup=cleanup,
    )
    with pytest.raises(RuntimeError) as raised:
        facade.execute(ComponentCommand("train", {}))
    assert raised.value is error
    with pytest.raises(OSError, match="cleanup failed"):
        facade.shutdown()
    assert not facade.status()["ready"]
    with pytest.raises(RuntimeError, match="cleanup previously failed"):
        facade.shutdown()
    cleanup.assert_called_once_with()
    with pytest.raises(RuntimeError, match="closed"):
        facade.execute(ComponentCommand("train", {}))


def test_backend_cannot_override_lifecycle_operations() -> None:
    with pytest.raises(ValueError, match="reserved"):
        ComponentFacade(operations={"shutdown": Mock()}, metadata={}, cleanup=Mock())


@pytest.mark.parametrize("nodes,gpus", [(0, 1), (1, 0), (-1, 2)])
def test_component_rejects_empty_allocation(nodes: int, gpus: int) -> None:
    with pytest.raises(ValueError, match="positive"):
        ComponentAllocation(num_nodes=nodes, gpus_per_node=gpus)


@pytest.mark.parametrize("role", ["policy", "generation"])
def test_cli_help_does_not_load_frameworks(role: str) -> None:
    script = """
import importlib.abc
import runpy
import sys
import nemo_rl
class BlockFrameworks(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in {'torch', 'ray', 'transformers', 'megatron', 'vllm'}:
            raise AssertionError(fullname)
sys.meta_path.insert(0, BlockFrameworks())
sys.argv = [sys.argv[1], '--help']
runpy.run_path(sys.argv[0], run_name='__main__')
"""
    result = subprocess.run(
        [sys.executable, "-c", script, str(ROOT / f"examples/run_{role}.py")],
        cwd=ROOT,
        env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    assert f"standalone {role}" in result.stdout


def _config() -> MasterConfig:
    # The full recipe schema is needed only by these configuration checks.
    from nemo_rl.algorithms.single_controller_utils.config import (
        MasterConfig,
        TokenCaptureConfig,
    )
    from nemo_rl.utils.checkpoint import CheckpointingConfig

    return MasterConfig.model_construct(
        policy={
            "generation": {
                "backend": "vllm",
                "colocated": {"enabled": False},
                "vllm_cfg": {"async_engine": False},
            },
            "megatron_cfg": {"enabled": True, "train_iters": 2},
        },
        data_plane={"enabled": True},
        checkpointing=CheckpointingConfig.model_construct(enabled=False),
        token_capture=TokenCaptureConfig.model_construct(enabled=False),
    )


def test_config_rejects_colocation_and_unconnected_lifecycles() -> None:
    config = _config()
    config.policy["generation"]["colocated"]["enabled"] = True
    with pytest.raises(ValueError, match="colocated"):
        validate_component_config(config, role="policy")
    config.policy["generation"]["colocated"]["enabled"] = False
    config.token_capture.enabled = True
    with pytest.raises(ValueError, match="requires async vLLM"):
        validate_component_config(config, role="generation")
    config.token_capture.enabled = False
    config.checkpointing.enabled = True
    with pytest.raises(ValueError, match="coordinated resume"):
        validate_component_config(config, role="policy")


def test_config_requires_resolved_training_budget_and_data_plane() -> None:
    config = _config()
    del config.policy["megatron_cfg"]["train_iters"]
    with pytest.raises(ValueError, match="scheduler budget"):
        validate_component_config(config, role="policy")
    config.policy["megatron_cfg"]["train_iters"] = 2
    config.data_plane["enabled"] = False
    with pytest.raises(ValueError, match="data_plane.enabled"):
        validate_component_config(config, role="policy")


def test_config_rejects_dummy_weights_and_unimplemented_backends() -> None:
    config = _config()
    config.policy["generation"]["vllm_cfg"]["load_format"] = "dummy"
    with pytest.raises(ValueError, match="checkpoint weights"):
        validate_component_config(config, role="generation")
    config.policy["generation"]["backend"] = "sglang"
    with pytest.raises(ValueError, match="vLLM backend"):
        validate_component_config(config, role="generation")


def test_config_rejects_wrong_role_and_policy_backend() -> None:
    config = _config()
    with pytest.raises(ValueError, match="role"):
        validate_component_config(config, role="unregistered")
    config.policy["megatron_cfg"]["enabled"] = False
    with pytest.raises(ValueError, match="Megatron backend"):
        validate_component_config(config, role="policy")


def test_config_rejects_unconnected_streaming_engine() -> None:
    config = _config()
    config.policy["generation"]["vllm_cfg"]["async_engine"] = True
    with pytest.raises(ValueError, match="async_engine=false"):
        validate_component_config(config, role="generation")
    config.policy["generation"]["vllm_cfg"]["async_engine"] = False
    validate_component_config(config, role="generation")


def test_capture_host_requires_a_supported_remote_data_plane() -> None:
    config = _config()
    config.token_capture.enabled = True
    config.policy["generation"]["vllm_cfg"]["async_engine"] = True
    config.data_plane.update(impl="transfer_queue", backend="simple")
    validate_component_config(config, role="generation")
    with pytest.raises(ValueError, match="cross-cluster TQ"):
        validate_component_config(config, role="policy")
    config.data_plane["backend"] = "nixl"
    with pytest.raises(ValueError, match="simple TransferQueue"):
        validate_component_config(config, role="generation")
