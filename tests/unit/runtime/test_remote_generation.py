# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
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
"""Regression checks for the independent generation deployment boundary."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from nemo_rl.runtime import remote_generation
from nemo_rl.runtime.generation_control import generation_control_operations
from nemo_rl.runtime.remote_generation import RemoteGeneration, RemoteGenerationSettings


def test_bootstrap_closes_client_when_deployment_changes(monkeypatch) -> None:
    client = Mock()
    client.bootstrap.return_value.instance_id = "replacement"
    monkeypatch.setattr(
        remote_generation, "HttpGenerationClient", Mock(return_value=client)
    )
    settings = RemoteGenerationSettings("http://peer", "run", 10, None)
    with pytest.raises(ValueError, match="changed after controller bootstrap"):
        remote_generation._open_client(
            settings,
            model_name="model",
            tokenizer_name="tokenizer",
            expected_instance="original",
        )
    client.close.assert_called_once_with()


def test_serialized_adapter_reopens_client_with_original_identity(monkeypatch) -> None:
    generation = RemoteGeneration.__new__(RemoteGeneration)
    generation.settings = RemoteGenerationSettings("http://peer", "run", 10, None)
    generation._info = SimpleNamespace(
        model_name="model", tokenizer_name="tokenizer", instance_id="original"
    )
    generation._client = Mock()
    state = generation.__getstate__()
    assert state["_client"] is None
    assert generation._client is not None
    copy = RemoteGeneration.__new__(RemoteGeneration)
    copy.__dict__.update(state)
    opened = Mock()
    monkeypatch.setattr(remote_generation, "_open_client", opened)
    assert copy._http() is opened.return_value
    assert copy._http() is opened.return_value
    opened.assert_called_once_with(
        generation.settings,
        model_name="model",
        tokenizer_name="tokenizer",
        expected_instance="original",
    )


def test_refit_metadata_round_trip_restores_tensor_shapes_and_dtypes() -> None:
    backend = Mock()
    backend.prepare_refit_info.return_value = ["projection.weight"]
    operations = generation_control_operations(backend, Mock(), Mock())
    generation = RemoteGeneration.__new__(RemoteGeneration)
    generation._call = lambda operation, **inputs: operations[operation](**inputs)
    metadata = {"projection.weight": (torch.Size([2, 4]), torch.bfloat16)}
    assert generation.prepare_refit_info(metadata) == ["projection.weight"]
    backend.prepare_refit_info.assert_called_once_with(metadata)


def test_collective_bridge_returns_only_a_local_policy_future(monkeypatch) -> None:
    generation = RemoteGeneration.__new__(RemoteGeneration)
    generation.settings, generation._info = Mock(), Mock()
    task = Mock()
    monkeypatch.setattr(remote_generation, "_collective_control", task)
    result = generation.init_collective("10.0.0.1", 3456, 2, train_world_size=1)
    assert result == [task.remote.return_value]
    task.remote.assert_called_once_with(
        generation.settings,
        generation._info,
        "init_collective",
        {"ip": "10.0.0.1", "port": 3456, "world_size": 2, "train_world_size": 1},
    )


def test_explicit_ray_head_bypasses_auto_discovery_and_propagates_worker_env(
    monkeypatch,
) -> None:
    from nemo_rl.distributed import virtual_cluster

    initialize = Mock()
    monkeypatch.setattr(virtual_cluster.ray, "init", initialize)
    monkeypatch.setattr(
        virtual_cluster, "driver_env_for_workers", lambda: {"W2_ROLE": "policy"}
    )
    monkeypatch.setattr(
        virtual_cluster, "add_hf_modules_cache_to_pythonpath", lambda env: env
    )
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1")
    assert (
        virtual_cluster._init_ray(address="local", num_cpus=8)
        == virtual_cluster.RAY_CLUSTER_STARTED_LOCAL
    )
    initialize.assert_called_once()
    kwargs = initialize.call_args.kwargs
    assert kwargs["address"] == "local"
    assert kwargs["num_cpus"] == 8
    assert kwargs["resources"] == {"nrl_tag_1": 1}
    assert kwargs["runtime_env"]["env_vars"] == {"W2_ROLE": "policy"}
    initialize.reset_mock()
    with pytest.raises(ValueError, match="new local Ray head"):
        virtual_cluster._init_ray(address="ray-head:6379", num_cpus=8)
    initialize.assert_not_called()
