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

"""Tests for checkpoint-engine configuration selection."""

import pytest

from nemo_rl.config import EntryPoint
from nemo_rl.config.validation.outdated_checks import check_outdated_config
from nemo_rl.config.validation.unsupported_checks.cross_section import (
    check_cross_section,
)
from nemo_rl.models.policy.draft_config import Eagle3DraftConfig
from nemo_rl.weight_sync.checkpoint_engine_config import (
    checkpoint_engine_refit_config,
)
from tests.unit.models.generation.config_validation import (
    GenerationTestConfig,
    check_generation,
    check_single_controller_generation,
    check_vllm,
    single_controller_config,
)


@pytest.mark.parametrize(
    "generation_config",
    [{}, {"refit_transport": None}, {"refit_transport": "vllm_zmq_sparse"}],
)
def test_checkpoint_engine_refit_config_returns_none_for_other_transports(
    generation_config,
):
    assert checkpoint_engine_refit_config(generation_config) is None


def test_checkpoint_engine_refit_config_selects_nixl_without_a_refit_cfg():
    generation_config = {"refit_transport": "nixl", "refit_cfg": None}

    config = checkpoint_engine_refit_config(generation_config)
    assert config is not None
    assert config["backend"] == "nixl"
    assert set(config["engine_kwargs"]) == {"nixl"}


def test_checkpoint_engine_refit_config_resolves_custom_backend_scope():
    backend = "package.engine:CustomCheckpointEngine"
    generation_config = {
        "refit_transport": backend,
        "refit_cfg": {
            backend: {
                "update_weights_bucket_memory_ratio": 0.1,
                "release_after_refit": True,
                "custom_option": 7,
            }
        },
    }

    assert checkpoint_engine_refit_config(generation_config) == {
        "backend": backend,
        "update_weights_bucket_memory_ratio": 0.1,
        "engine_kwargs": {backend: {"release_after_refit": True, "custom_option": 7}},
    }


def test_checkpoint_engine_refit_config_rejects_legacy_block():
    with pytest.raises(ValueError, match="checkpoint_engine was replaced"):
        check_outdated_config(
            {
                "policy": {
                    "generation": {
                        "checkpoint_engine": {"enabled": True, "backend": "nixl"}
                    }
                }
            }
        )


def test_checkpoint_engine_refit_config_rejects_unknown_selector():
    with pytest.raises(ValueError, match="Unknown vLLM refit transport"):
        check_vllm({"refit_transport": "nixll", "vllm_cfg": {}})


@pytest.mark.parametrize("transport", ["nixl", "package.engine:CustomCheckpointEngine"])
def test_sglang_checkpoint_engine_transport_validation(transport: str) -> None:
    generation = {
        "backend": "sglang",
        "colocated": {"enabled": False},
        "refit_transport": transport,
        "refit_cfg": {transport: {}},
        "sglang_cfg": {
            "dp_size": 1,
            "pp_size": 1,
            "quantization": {"scheme": "bf16"},
            "sglang_fault_tolerance_config": {},
            "sglang_server_config": {"pause_generation_mode": "retract"},
        },
    }
    check_generation(generation)
    config = single_controller_config({"generation": generation})
    config.async_rl.generation_fleet_health.refit_timeout_s = None
    check_single_controller_generation(config)

    generation["colocated"]["enabled"] = True
    with pytest.raises(ValueError, match="refit_transport"):
        check_generation(generation)


@pytest.mark.parametrize("backend", ["vllm", "sglang"])
def test_checkpoint_engine_requires_matching_plugin_scope(backend: str) -> None:
    generation = {
        "backend": backend,
        "vllm_cfg": {},
        "sglang_cfg": {"quantization": {"scheme": "bf16"}},
        "refit_transport": "package.engine:CustomCheckpointEngine",
    }
    with pytest.raises(ValueError, match="requires .*refit_cfg"):
        check_generation(generation)


@pytest.mark.parametrize("transport", [":Engine", "package.engine:", "a:b:c"])
def test_sglang_rejects_malformed_engine_paths(transport: str) -> None:
    with pytest.raises(ValueError, match="module:ClassName"):
        check_generation(
            {
                "backend": "sglang",
                "sglang_cfg": {"quantization": {"scheme": "bf16"}},
                "refit_transport": transport,
                "refit_cfg": {transport: {}},
            }
        )


@pytest.mark.parametrize("transport", ["vllm_zmq_sparse", "nixll"])
def test_sglang_rejects_other_refit_transports(transport: str) -> None:
    with pytest.raises(ValueError, match="refit_transport"):
        check_generation(
            {
                "backend": "sglang",
                "sglang_cfg": {"quantization": {"scheme": "bf16"}},
                "refit_transport": transport,
            }
        )


@pytest.mark.parametrize(
    ("backend", "transport", "draft_enabled", "supported"),
    [
        ("sglang", "nixl", True, False),
        ("sglang", "package.engine:CustomCheckpointEngine", True, False),
        ("sglang", "nixl", False, True),
        ("sglang", "package.engine:CustomCheckpointEngine", False, True),
        ("sglang", None, True, True),
        ("vllm", "nixl", True, True),
    ],
)
def test_checkpoint_engine_draft_refit_validation(
    backend: str, transport: str | None, draft_enabled: bool, supported: bool
) -> None:
    config = GenerationTestConfig(
        policy={
            "draft": Eagle3DraftConfig(enabled=draft_enabled),
            "generation": {
                "backend": backend,
                "colocated": {"enabled": False},
                "refit_transport": transport,
            },
        }
    )
    if supported:
        check_cross_section(config, entrypoint=EntryPoint.GRPO)
    else:
        with pytest.raises(
            ValueError,
            match=r"policy\.generation\.refit_transport=.*SGLang.*policy\.draft\.enabled=false",
        ):
            check_cross_section(config, entrypoint=EntryPoint.GRPO)
