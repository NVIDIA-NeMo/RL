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
"""Check what a recipe with a generator served by another job may combine."""

from types import SimpleNamespace
from typing import Any

import pytest

from nemo_rl.config.interfaces import EntryPoint
from nemo_rl.config.validation.unsupported_checks.generation import (
    _check_remote_generation,
)


def _config(**changes: Any) -> SimpleNamespace:
    generation = {
        "backend": "vllm",
        "colocated": {
            "enabled": False,
            "resources": {"num_nodes": None, "gpus_per_node": None},
        },
        "vllm_cfg": {},
        "remote": {"endpoint": "http://127.0.0.1:1", "run_id": "run-1"},
    }
    generation.update(changes.pop("generation", {}))
    config = SimpleNamespace(
        policy={"model_name": "m", "generation": generation},
        async_rl=SimpleNamespace(
            generation_fleet_health=SimpleNamespace(enabled=False),
            refit_actor=SimpleNamespace(enabled=False),
        ),
        checkpointing=SimpleNamespace(enabled=False),
        rollout_checkpointing=SimpleNamespace(snapshot_attempt_interval_s=None),
        env={"should_use_nemo_gym": True},
        token_capture=SimpleNamespace(enabled=True),
        data_plane={"backend": "simple"},
        ppo=None,
        on_policy_distillation=None,
    )
    for name, value in changes.items():
        setattr(config, name, value)
    return config


def _check(
    config: SimpleNamespace, entrypoint: EntryPoint = EntryPoint.SINGLE_CONTROLLER
):
    _check_remote_generation(config, entrypoint=entrypoint)


def test_in_process_generation_is_not_checked() -> None:
    config = _config(
        generation={"remote": None, "colocated": {"enabled": True, "resources": {}}}
    )
    for entrypoint in EntryPoint:
        _check(config, entrypoint)


def test_supported_remote_recipe_passes() -> None:
    _check(_config())


@pytest.mark.parametrize(
    "entrypoint",
    [e for e in EntryPoint if e not in (EntryPoint.SINGLE_CONTROLLER, EntryPoint.NONE)],
)
def test_only_the_single_controller_reaches_a_remote_generator(
    entrypoint: EntryPoint,
) -> None:
    """Any other entrypoint would build a local generator and leave this one idle."""
    with pytest.raises(ValueError, match="run_single_controller.py"):
        _check(_config(), entrypoint)


@pytest.mark.parametrize("transport", ["vllm_zmq_sparse", "vllm_s3_sparse"])
def test_a_sparse_delta_refit_is_supported(transport: str) -> None:
    _check(_config(generation={"refit_transport": transport}))


@pytest.mark.parametrize("backend", ["megatron", "sglang"])
def test_backends_whose_refit_needs_the_generator_here_are_refused(
    backend: str,
) -> None:
    with pytest.raises(ValueError, match=f"backend={backend}"):
        _check(_config(generation={"backend": backend}))


@pytest.mark.parametrize("name", ["num_nodes", "gpus_per_node"])
def test_inference_resources_in_this_job_are_refused(name: str) -> None:
    resources = {"num_nodes": None, "gpus_per_node": None, name: 1}
    config = _config(
        generation={"colocated": {"enabled": False, "resources": resources}}
    )
    with pytest.raises(ValueError, match=rf"resources\.{name}.*set them to null"):
        _check(config)


@pytest.mark.parametrize(
    ("changes", "named"),
    [
        (
            {"generation": {"colocated": {"enabled": True, "resources": {}}}},
            "colocated",
        ),
        ({"generation": {"refit_transport": "nccl_reshard"}}, "refit_transport"),
        ({"checkpointing": SimpleNamespace(enabled=True)}, "checkpointing"),
        ({"env": {"should_use_nemo_gym": False}}, "NeMo-Gym"),
        ({"data_plane": {"backend": "mooncake_cpu"}}, "simple TQ"),
        ({"ppo": object()}, "PPO"),
        (
            {"generation": {"vllm_cfg": {"http_server_api_key_required": True}}},
            "key-protected",
        ),
        ({"generation": {"real_quant": True}}, "real_quant"),
    ],
)
def test_features_needing_a_local_generator_are_rejected(
    changes: dict[str, Any], named: str
) -> None:
    with pytest.raises(ValueError, match=named):
        _check(_config(**changes))
