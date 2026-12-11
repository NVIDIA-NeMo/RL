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
import asyncio
import importlib.util
import json
import os
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import MagicMock

import pytest
import yaml

from nemo_rl.environments.dapo_math_verifier import compute_score
from nemo_rl.environments.nemo_gym import (
    _BUILTIN_NEMO_GYM_COMPONENT_ROOT,
    _NEMO_GYM_ALLOWED_COMPONENT_ROOTS_ENV,
    _NEMO_GYM_EXTRA_ROOTS_ENV,
    register_builtin_nemo_gym_component_root,
)

_MATH_DAPO_DIR = _BUILTIN_NEMO_GYM_COMPONENT_ROOT / "resources_servers" / "math_dapo"


def _load_math_dapo_app_module():
    pytest.importorskip("nemo_gym.server_runtime")
    app_path = _MATH_DAPO_DIR / "app.py"
    spec = importlib.util.spec_from_file_location("test_math_dapo_app", app_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_register_builtin_component_root_preserves_user_precedence(
    monkeypatch, tmp_path
):
    user_root = tmp_path / "custom_gym_root"
    user_root.mkdir()
    monkeypatch.delenv(_NEMO_GYM_EXTRA_ROOTS_ENV, raising=False)
    monkeypatch.delenv(_NEMO_GYM_ALLOWED_COMPONENT_ROOTS_ENV, raising=False)

    root = register_builtin_nemo_gym_component_root()
    assert root == _BUILTIN_NEMO_GYM_COMPONENT_ROOT.resolve()
    assert os.environ[_NEMO_GYM_EXTRA_ROOTS_ENV] == str(root)
    assert _NEMO_GYM_ALLOWED_COMPONENT_ROOTS_ENV not in os.environ

    # User-supplied roots stay ahead of the bundled root and duplicates are avoided.
    monkeypatch.setenv(_NEMO_GYM_EXTRA_ROOTS_ENV, str(user_root))
    register_builtin_nemo_gym_component_root()
    register_builtin_nemo_gym_component_root()
    extra_roots = os.environ[_NEMO_GYM_EXTRA_ROOTS_ENV].split(os.pathsep)
    assert extra_roots == [str(user_root), str(root)]


def test_register_builtin_component_root_updates_allowed_roots_and_sys_path(
    monkeypatch, tmp_path
):
    allowed_root = tmp_path / "allowed"
    allowed_root.mkdir()
    monkeypatch.delenv(_NEMO_GYM_EXTRA_ROOTS_ENV, raising=False)
    monkeypatch.setenv(_NEMO_GYM_ALLOWED_COMPONENT_ROOTS_ENV, str(allowed_root))

    fake_gym = ModuleType("nemo_gym")
    augment_calls: list[int] = []
    fake_gym._augment_sys_path = lambda: augment_calls.append(1)  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "nemo_gym", fake_gym)

    root = register_builtin_nemo_gym_component_root()
    allowed_roots = os.environ[_NEMO_GYM_ALLOWED_COMPONENT_ROOTS_ENV].split(os.pathsep)
    assert allowed_roots == [str(allowed_root), str(root)]
    assert len(augment_calls) == 1


def test_math_dapo_bundled_config_and_example_data():
    config_path = _MATH_DAPO_DIR / "configs" / "math_dapo.yaml"
    example_path = _MATH_DAPO_DIR / "data" / "example.jsonl"
    req_path = _MATH_DAPO_DIR / "requirements.txt"

    assert config_path.is_file()
    assert example_path.is_file()
    assert req_path.is_file()

    cfg = yaml.safe_load(config_path.read_text())
    assert cfg["math_dapo"]["resources_servers"]["math_dapo"]["entrypoint"] == "app.py"
    agent_cfg = cfg["math_dapo_simple_agent"]["responses_api_agents"]["simple_agent"]
    assert agent_cfg["resources_server"] == {
        "type": "resources_servers",
        "name": "math_dapo",
    }
    env_cfg = cfg["math_dapo_environment_server"]["environment_servers"][
        "single_agent_turn_legacy"
    ]
    assert env_cfg["agent_server"] == {
        "type": "responses_api_agents",
        "name": "math_dapo_simple_agent",
    }

    rows = [json.loads(line) for line in example_path.read_text().splitlines() if line]
    assert len(rows) >= 1
    for row in rows:
        assert "responses_create_params" in row
        assert isinstance(row["expected_answer"], str)
        assert row["agent_ref"] == {
            "type": "responses_api_agents",
            "name": "math_dapo_simple_agent",
        }


@pytest.mark.parametrize(
    ("response", "expected", "expected_reward"),
    [
        ("Some work.\nAnswer: 5", "5", 1.0),
        ("Some work.\nanswer: 5", "5", 1.0),
        ("Some work.\nAnswer: 6", "5", 0.0),
        # Bare \boxed{} without an `Answer:` line must score 0.0 (strict DAPO contract).
        ("Some work.\nThe answer is \\boxed{5}", "5", 0.0),
        ("No final line at all", "5", 0.0),
        ("Answer: 4\nThen I changed my mind.\nAnswer: 5", "5", 1.0),
        # Only the last 300 characters are inspected.
        ("Answer: 5" + " filler" * 60, "5", 0.0),
        ("So the result is\nAnswer: $\\frac{1}{2}$", "\\frac{1}{2}", 1.0),
        ("Answer: 1,000", "1000", 1.0),
        ("<think>reasoning</think>\nAnswer: 34", "34", 1.0),
    ],
)
def test_math_dapo_score_response_matches_native_verifier(
    response: str, expected: str, expected_reward: float
):
    native = compute_score(response, expected)
    assert float(native["score"]) == expected_reward

    app_mod = _load_math_dapo_app_module()
    reward, extracted = app_mod.score_response(response, expected)
    assert reward == float(native["score"])
    assert extracted == native["pred"]


def test_math_dapo_server_verify_and_gym_resolution(monkeypatch):
    app_mod = _load_math_dapo_app_module()
    from nemo_gym.config.global_config import (
        GlobalConfigDictParser,
        resolve_server_dir,
    )
    from nemo_gym.server_runtime import ReverifyMode
    from nemo_gym.server_runtime.base_server import ServerClient

    monkeypatch.delenv(_NEMO_GYM_EXTRA_ROOTS_ENV, raising=False)
    register_builtin_nemo_gym_component_root()

    assert resolve_server_dir(Path("resources_servers/math_dapo")).resolve() == (
        _MATH_DAPO_DIR.resolve()
    )
    _, extra_configs = GlobalConfigDictParser().load_extra_config_paths(
        ["resources_servers/math_dapo/configs/math_dapo.yaml"]
    )
    assert any("math_dapo" in cfg for cfg in extra_configs)

    config = app_mod.MathDapoResourcesServerConfig(
        host="127.0.0.1", port=8080, entrypoint="app.py", name="math_dapo"
    )
    assert config.REVERIFY_MODE == ReverifyMode.STATELESS

    server = app_mod.MathDapoResourcesServer(
        config=config, server_client=MagicMock(spec=ServerClient)
    )
    assert server.checkpoint_mode == "stateless"
    assert server.checkpoint_verify == "replay"

    body = app_mod.MathDapoVerifyRequest(
        responses_create_params={
            "input": [{"role": "user", "content": "What is 2+3?"}]
        },
        question="What is 2+3?",
        expected_answer="5",
        response={
            "id": "resp_1",
            "created_at": 0.0,
            "model": "dummy",
            "object": "response",
            "parallel_tool_calls": False,
            "tool_choice": "none",
            "tools": [],
            "output": [
                {
                    "id": "msg_1",
                    "type": "message",
                    "role": "assistant",
                    "status": "completed",
                    "content": [
                        {
                            "type": "output_text",
                            "text": "2 + 3 = 5\nAnswer: 5",
                            "annotations": [],
                        }
                    ],
                }
            ],
        },
    )
    verified = asyncio.run(server.verify(body))
    assert verified.reward == 1.0
    assert verified.expected_answer == "5"
    assert verified.extracted_answer == "5"

    # Also test plain dict/SimpleNamespace helper robustness for bare \boxed{}.
    fake_body = SimpleNamespace(
        response=SimpleNamespace(
            output=[
                SimpleNamespace(
                    type="message",
                    role="assistant",
                    content=[SimpleNamespace(text="The answer is \\boxed{5}")],
                )
            ]
        )
    )
    assert app_mod._extract_last_assistant_text(fake_body) == "The answer is \\boxed{5}"
