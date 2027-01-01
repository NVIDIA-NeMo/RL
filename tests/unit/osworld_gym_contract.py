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

from __future__ import annotations

import runpy
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pytest

if TYPE_CHECKING:
    from omegaconf import DictConfig

    from nemo_rl.algorithms.grpo import MasterConfig as LegacyGRPOConfig
    from nemo_rl.algorithms.single_controller_utils.config import MasterConfig

REPO_ROOT = Path(__file__).resolve().parents[2]
GYM_ROOT = REPO_ROOT / "3rdparty/Gym-workspace/Gym"
RECIPES = REPO_ROOT / "examples/nemo_gym"
AGENTENV_CONFIG = RECIPES / "osworld_nano_omni_30ba3b_agentenv_same_state.yaml"


def load_legacy_identity_contract(
    task_id: str,
) -> tuple[Callable[..., dict[str, Any]], dict[str, Any]]:
    """Load Gym's stdlib-only resolver and give every legacy field a valid value."""
    trajectory = runpy.run_path(
        str(GYM_ROOT / "responses_api_agents/osworld_agent/trajectory.py")
    )
    fields = {
        *trajectory["_CALLER_IDENTITY_FIELDS"],
        "context_compaction_contract_version",
    }
    values = {
        "context_compaction_contract_version": 2,
        "context_compaction_rollout_id": "stale-legacy-rollout",
        "context_compaction_group_id": "stale-legacy-group",
        "context_compaction_task_id": task_id,
        "context_compaction_rollout_index": 0,
        "context_compaction_attempt_index": 0,
    }
    return trajectory["resolve_trajectory_identity"], {
        field: values[field] for field in sorted(fields)
    }


def load_training_recipe(config_path: Path, overrides: list[str]) -> MasterConfig:
    """Load and validate an OSWorld recipe through the SingleController entrypoint."""
    # Identity-only tests do not need the SingleController training dependencies.
    from nemo_rl.algorithms.single_controller_utils.config import (
        validate_single_controller_config,
    )
    from nemo_rl.algorithms.single_controller_utils.entrypoint_utils import _load_config
    from nemo_rl.utils.config import register_omegaconf_resolvers

    register_omegaconf_resolvers()
    config = _load_config(str(config_path), overrides, simulator=None)
    validate_single_controller_config(config)
    return config


def resolve_gym_config(config: MasterConfig | LegacyGRPOConfig) -> DictConfig:
    """Resolve the training or evaluation profile with Gym's offline parser."""
    # Only cross-repo profile checks need Gym; RL schema tests must still run
    # when the optional Gym package isn't installed.
    from omegaconf import OmegaConf

    gym_config = pytest.importorskip("nemo_gym.config.global_config")
    return gym_config.GlobalConfigDictParser().parse(
        gym_config.GlobalConfigDictParserConfig(
            initial_global_config_dict=OmegaConf.create(
                config.env["nemo_gym"]
                | {
                    "policy_base_url": "http://unused.invalid/v1",
                    "policy_api_key": "test-key",
                    "policy_model_name": config.policy["model_name"],
                }
            ),
            skip_load_from_cli=True,
            skip_load_from_dotenv=True,
            offline=True,
        )
    )


def load_agentenv_recipe(
    config_path: Path, monkeypatch: pytest.MonkeyPatch
) -> tuple[MasterConfig, DictConfig]:
    """Resolve the same training and Gym configs for validation and rollout tests."""
    monkeypatch.setenv("NANO_OMNI_MODEL_NAME", "/models/nemotron-omni")
    monkeypatch.setenv(
        "NANO_OMNI_CHAT_TEMPLATE",
        "/models/nemotron-omni/chat_template.jinja",
    )
    monkeypatch.setenv("OSWORLD_GRPO_TRAIN_DATA", "/data/osworld-train.jsonl")
    monkeypatch.setenv("OSWORLD_CHECKPOINT_DIR", "/checkpoints/osworld-fr")
    monkeypatch.setenv("OSWORLD_CACHE_ROOT", "/cache/osworld")
    monkeypatch.setenv("AGENTENV_URL", "https://agentenv.invalid")
    monkeypatch.setenv("AGENTENV_API_KEY", "test-key")
    monkeypatch.delenv("OSWORLD_HISTORY_LAYOUT", raising=False)
    monkeypatch.delenv("OSWORLD_RLVR_FUNCTIONS_ROOT", raising=False)
    monkeypatch.delenv("OSWORLD_CANONICAL_HARNESS_ROOT", raising=False)
    monkeypatch.delenv("OSWORLD_CANONICAL_AGENT_SHA256", raising=False)
    monkeypatch.delenv("OSWORLD_CANONICAL_FEEDBACK_SHA256", raising=False)

    config = load_training_recipe(config_path, [])
    return config, resolve_gym_config(config)
