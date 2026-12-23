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

from nemo_rl.algorithms.grpo import MasterConfig
from nemo_rl.config import EntryPoint
from nemo_rl.config.validation.unsupported_checks.cross_section import (
    check_cross_section,
)
from nemo_rl.config.validation.unsupported_checks.generation import check_generation
from nemo_rl.models.policy.draft_config import Eagle3DraftConfig
from nemo_rl.weight_sync.checkpoint_engine_config import (
    checkpoint_engine_refit_config,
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
        checkpoint_engine_refit_config(
            {"checkpoint_engine": {"enabled": True, "backend": "nixl"}}
        )


def test_checkpoint_engine_refit_config_rejects_unknown_selector():
    with pytest.raises(ValueError, match="Unknown vLLM refit transport"):
        checkpoint_engine_refit_config({"refit_transport": "nixll"})


@pytest.mark.parametrize(
    ("transport", "colocated", "supported"),
    [
        ("nixl", False, True),
        ("package.engine:CustomCheckpointEngine", False, True),
        ("nixl", True, False),
        ("nccl_reshard", False, False),
        ("vllm_zmq_sparse", False, False),
    ],
)
def test_sglang_checkpoint_engine_transport_validation(
    transport: str, colocated: bool, supported: bool
) -> None:
    config = MasterConfig.model_construct(
        policy={
            "generation": {
                "backend": "sglang",
                "colocated": {"enabled": colocated},
                "refit_transport": transport,
            }
        }
    )
    if supported:
        check_generation(config, entrypoint=EntryPoint.GRPO)
    else:
        with pytest.raises(ValueError, match="refit_transport"):
            check_generation(config, entrypoint=EntryPoint.GRPO)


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
    config = MasterConfig.model_construct(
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
