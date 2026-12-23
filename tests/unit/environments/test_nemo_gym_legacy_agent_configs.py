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
"""Check shipped RL configs and NemoGym startup for incompatible legacy_agent wiring.

Gym's ``simple_agent`` rejects legacy ``/run`` requests with HTTP 500 whenever
``execute_tools: false`` or ``resources_server`` is unset/null; such agents must
be served through ``single_agent_turn_legacy`` instead of ``legacy_agent``.
"""

import glob
import os
from collections.abc import Mapping
from copy import deepcopy
from pathlib import Path
from typing import Any

import pytest
from omegaconf import OmegaConf
from omegaconf.errors import InterpolationResolutionError

from nemo_rl.environments.nemo_gym import (
    NemoGym,
    validate_nemo_gym_legacy_agent_compatibility,
)
from nemo_rl.environments.nemo_gym_shards import apply_shard_overlay, parse_shard_plan
from nemo_rl.utils.config import (
    load_config_with_inheritance,
    register_omegaconf_resolvers,
)

pytestmark = pytest.mark.nemo_gym

register_omegaconf_resolvers()

REPO_ROOT = Path(__file__).resolve().parents[3]
SHIPPED_CONFIG_PATHS = sorted(
    {
        str(Path(path).resolve())
        for subdir in ("examples", "research")
        for path in glob.glob(str(REPO_ROOT / subdir / "**/*.yaml"), recursive=True)
    }
)


def _check_nemo_gym_config(nemo_gym_config: Mapping[str, Any]) -> list[str]:
    cfg = deepcopy(dict(nemo_gym_config))
    cfg.setdefault("policy_base_url", "http://127.0.0.1:8000/v1")
    cfg.setdefault("policy_api_key", "dummy")
    cfg.setdefault("policy_model_name", "dummy-model")
    cfg.pop("nemo_gym_log_dir", None)
    cfg.pop("uv_venv_dir", None)
    return validate_nemo_gym_legacy_agent_compatibility(cfg)


def _iter_nemo_gym_configs(config_path: str) -> list[tuple[str, Mapping[str, Any]]]:
    """Load an RL YAML config and return ``(label, env.nemo_gym dict)`` variants."""
    raw = load_config_with_inheritance(config_path)
    if not isinstance(raw, Mapping) or "env" not in raw:
        return []
    env_node = raw.get("env")
    if not isinstance(env_node, Mapping) or "nemo_gym" not in env_node:
        return []
    ng_node = env_node.get("nemo_gym")
    if not isinstance(ng_node, Mapping):
        return []
    for rl_only_key in ("uv_venv_dir", "nemo_gym_log_dir"):
        if rl_only_key in ng_node:
            del ng_node[rl_only_key]
    try:
        ng = OmegaConf.to_container(ng_node, resolve=True)
    except InterpolationResolutionError:
        ng = OmegaConf.to_container(ng_node, resolve=False)
    if not isinstance(ng, Mapping):
        return []

    rel = os.path.relpath(config_path, REPO_ROOT)
    plan = parse_shard_plan(ng)
    if plan is not None:
        return [
            (f"{rel}[shard={shard.name}]", apply_shard_overlay(dict(ng), plan, shard))
            for shard in plan.shards
        ]
    if "config_paths" in ng or any(
        isinstance(v, Mapping) and "responses_api_agents" in v for v in ng.values()
    ):
        return [(rel, ng)]
    return []


def test_shipped_configs_no_legacy_agent_for_execute_tools_false_simple_agent(
    monkeypatch,
):
    """Every shipped RL config with env.nemo_gym must not pair legacy_agent with execute_tools=false simple_agent."""
    pytest.importorskip("nemo_gym")
    monkeypatch.setenv("HF_HOME", "/tmp/hf_home")
    # Satisfy Gym's mm_coding_training configs when tests/unit/conftest.py sets MM_CODING_BASE_CONFIG.
    for env_var in (
        "MM_CODING_SANDBOX_IMAGE",
        "MM_CODING_JUDGE_MODEL",
        "MM_CODING_OPENCODE_PATH",
        "MM_CODING_OPENCODE_SHA256",
        "MM_CODING_RG_PATH",
        "MM_CODING_RG_SHA256",
        "MM_CODING_PLUGIN_BUNDLE_PATH",
        "MM_CODING_PLUGIN_BUNDLE_SHA256",
        "MM_CODING_RG_SOURCE",
        "MM_CODING_PLUGIN_BUNDLE_SOURCE",
    ):
        monkeypatch.setenv(env_var, "dummy")

    checked = 0
    all_violations: list[str] = []
    for config_path in SHIPPED_CONFIG_PATHS:
        for label, ng_cfg in _iter_nemo_gym_configs(config_path):
            checked += 1
            for violation in _check_nemo_gym_config(ng_cfg):
                all_violations.append(f"{label}: {violation}")

    assert checked > 0, "Expected at least one shipped RL config with env.nemo_gym"
    assert not all_violations, (
        "Found legacy_agent environment servers targeting simple_agent instances "
        "that reject /run (remove the legacy_agent override so Gym's "
        "single_agent_turn_legacy server is used):\n" + "\n".join(all_violations)
    )


def test_legacy_agent_compatibility_check_flags_and_allows_expected_cases():
    """Verify the check rejects execute_tools=false / missing resources_server and allows valid pairings."""
    pytest.importorskip("nemo_gym")

    swe_config_path = (
        "resources_servers/single_step_tool_use_with_argument_comparison/configs/"
        "swe_pivot_single_step_tool_use_with_argument_comparison.yaml"
    )
    base_cfg: dict[str, Any] = {
        "config_paths": [
            "responses_api_models/vllm_model/configs/vllm_model_for_training.yaml",
            swe_config_path,
        ],
    }
    assert _check_nemo_gym_config(base_cfg) == []

    broken_cfg = deepcopy(base_cfg)
    broken_cfg[
        "swe_pivot_single_step_tool_use_with_argument_comparison_environment_server"
    ] = {
        "environment_servers": {
            "_delete_key": "single_agent_turn_legacy",
            "legacy_agent": {
                "entrypoint": "app.py",
                "agent_server": {
                    "type": "responses_api_agents",
                    "name": "swe_pivot_single_step_tool_use_with_argument_comparison_agent",
                },
            },
        }
    }
    violations = _check_nemo_gym_config(broken_cfg)
    assert len(violations) == 1
    assert "execute_tools=False" in violations[0]

    valid_cfg = deepcopy(broken_cfg)
    valid_cfg["swe_pivot_single_step_tool_use_with_argument_comparison_agent"] = {
        "responses_api_agents": {
            "simple_agent": {
                "execute_tools": True,
            }
        }
    }
    assert _check_nemo_gym_config(valid_cfg) == []

    null_rs_cfg = deepcopy(valid_cfg)
    null_rs_cfg["swe_pivot_single_step_tool_use_with_argument_comparison_agent"][
        "responses_api_agents"
    ]["simple_agent"]["resources_server"] = None
    violations = _check_nemo_gym_config(null_rs_cfg)
    assert len(violations) == 1
    assert "resources_server=None" in violations[0]

    omitted_rs_cfg = deepcopy(valid_cfg)
    omitted_rs_cfg["swe_pivot_single_step_tool_use_with_argument_comparison_agent"][
        "responses_api_agents"
    ]["simple_agent"]["_delete_key"] = "resources_server"
    violations = _check_nemo_gym_config(omitted_rs_cfg)
    assert len(violations) == 1
    assert "resources_server=None" in violations[0]

    for falsy_value in (False, "false", 0):
        interpolated_cfg = deepcopy(valid_cfg)
        interpolated_cfg["tools_enabled"] = falsy_value
        interpolated_cfg[
            "swe_pivot_single_step_tool_use_with_argument_comparison_agent"
        ]["responses_api_agents"]["simple_agent"]["execute_tools"] = "${tools_enabled}"
        violations = _check_nemo_gym_config(interpolated_cfg)
        assert len(violations) == 1
        assert "execute_tools=False" in violations[0]

    # Gym auto-generates a legacy_agent relay for unfronted agents; ensure that
    # generated relay is caught when the agent sets execute_tools=false.
    unfronted_cfg = deepcopy(base_cfg)
    unfronted_cfg[
        "swe_pivot_single_step_tool_use_with_argument_comparison_environment_server"
    ] = {"environment_servers": {"_delete_key": "single_agent_turn_legacy"}}
    violations = _check_nemo_gym_config(unfronted_cfg)
    assert len(violations) == 1
    assert "execute_tools=False" in violations[0]


def test_spinup_rejects_incompatible_legacy_agent_before_starting_gym(monkeypatch):
    """NemoGym._spinup() must fail fast before RunHelper.start() on broken legacy_agent overrides."""
    pytest.importorskip("nemo_gym")
    import nemo_gym.cli as gym_cli

    import nemo_rl.environments.nemo_gym as nemo_gym_mod

    started = False

    class _FailIfStartedRunHelper:
        def start(self, **_kwargs):
            nonlocal started
            started = True

    monkeypatch.setattr(gym_cli, "RunHelper", _FailIfStartedRunHelper)
    monkeypatch.setattr(nemo_gym_mod, "_get_node_ip_local", lambda: "127.0.0.1")
    monkeypatch.setattr(nemo_gym_mod, "_get_free_port_local", lambda *_: 5000)

    cfg = {
        "initial_global_config_dict": {
            "config_paths": [
                "responses_api_models/vllm_model/configs/vllm_model_for_training.yaml",
                (
                    "resources_servers/single_step_tool_use_with_argument_comparison/"
                    "configs/swe_pivot_single_step_tool_use_with_argument_comparison.yaml"
                ),
            ],
            "swe_pivot_single_step_tool_use_with_argument_comparison_environment_server": {
                "environment_servers": {
                    "_delete_key": "single_agent_turn_legacy",
                    "legacy_agent": {
                        "entrypoint": "app.py",
                        "agent_server": {
                            "type": "responses_api_agents",
                            "name": "swe_pivot_single_step_tool_use_with_argument_comparison_agent",
                        },
                    },
                }
            },
        },
        "model_name": "dummy-model",
        "base_urls": ["http://127.0.0.1:8000/v1"],
    }

    with pytest.raises(ValueError, match="execute_tools=False"):
        NemoGym.__ray_metadata__.modified_class(cfg)._spinup()
    assert not started
