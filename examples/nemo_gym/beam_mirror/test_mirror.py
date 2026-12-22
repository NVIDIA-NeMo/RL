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

"""Offline checks for the frozen split, Gym tool schema and TB2 sessions."""

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
import yaml
from beam_mirror.prepare import SPLIT_PATH, gym_rows, membership
from fastapi.testclient import TestClient
from nemo_gym.client import ServerClient
from nemo_gym.server_runtime import ResourcesSessionLostError
from resources_servers.openenv_exec.app import (
    OpenEnvExecConfig,
    OpenEnvExecServer,
    TaskSeed,
)
from responses_api_agents.simple_agent.app import SimpleAgentRunRequest


def _catalog() -> dict:
    return {
        "tasks": [
            {
                "task_id": task_id,
                "split": split,
                "instruction": f"Fix {task_id}",
                "verifier_files": {"test.sh": "secret"},
            }
            for task_id, split in membership().items()
        ]
    }


def test_frozen_split_and_schema() -> None:
    rows = gym_rows(_catalog())
    assert [len(rows[key]) for key in ("train", "test")] == [53, 14]
    assert "secret" not in json.dumps(rows)
    for row in rows["train"] + rows["test"]:
        request = SimpleAgentRunRequest.model_validate(row)
        assert TaskSeed.model_validate(request.model_dump()).task_id == row["task_id"]
        assert [t["name"] for t in request.responses_create_params.tools] == ["bash"]


@pytest.mark.parametrize("error", ["missing", "duplicate", "split", "excluded"])
def test_invalid_catalog(error: str) -> None:
    catalog = _catalog()
    tasks = catalog["tasks"]
    if error == "missing":
        tasks.pop()
    elif error == "duplicate":
        tasks.append(tasks[0])
    elif error == "split":
        tasks[0]["split"] = "test"
    else:
        tasks[0]["task_id"] = json.loads(SPLIT_PATH.read_text())["excluded"][0]
    with pytest.raises(ValueError):
        gym_rows(catalog)


def _server() -> tuple[OpenEnvExecServer, AsyncMock]:
    gym = yaml.safe_load(Path(__file__).with_name("grpo.yaml").read_text())["env"][
        "nemo_gym"
    ]
    config = gym["mirror_tools"]["resources_servers"]["openenv_exec"]
    config.update(
        env_class="unittest.mock.AsyncMock",
        action_class="types.SimpleNamespace",
        base_url="http://test",
    )
    server = OpenEnvExecServer(
        config=OpenEnvExecConfig(
            host="127.0.0.1", port=8088, name="mirror_tools", **config
        ),
        server_client=MagicMock(spec=ServerClient),
    )
    env = AsyncMock()
    server._env_class = MagicMock(return_value=env)
    return server, env


def _verify_body(row: dict) -> dict:
    return {
        "responses_create_params": row["responses_create_params"],
        "response": {
            "id": "test",
            "output": [],
            "created_at": 0,
            "model": "test",
            "object": "response",
            "parallel_tool_calls": False,
            "tool_choice": "auto",
            "tools": [],
        },
    }


@pytest.mark.parametrize(
    "split,score,status,masked",
    [
        ("train", 1, "graded", False),
        ("test", 0, "graded", False),
        ("test", None, "graded", True),
        ("train", 1, "ungraded", True),
        ("test", 1, "missing_info", True),
        ("train", 0, "timeout", True),
    ],
)
def test_task_routing_and_retained_verdict(
    split: str, score: int | None, status: str, masked: bool
) -> None:
    server, env = _server()
    row = gym_rows(_catalog())[split][-1]
    env.reset.return_value = SimpleNamespace(
        observation=SimpleNamespace(success=True, task_id=row["task_id"]), done=False
    )
    grade = SimpleNamespace(
        observation=SimpleNamespace(
            success=True,
            info=None
            if status == "missing_info"
            else {"evaluation_status": status, "harness": "tests/test.sh"},
        ),
        done=True,
        reward=score,
    )
    env.step.side_effect = [
        SimpleNamespace(
            observation=SimpleNamespace(success=True, output="ok"), done=False
        ),
        SimpleNamespace(
            observation=SimpleNamespace(success=True, output=""), done=False
        ),
        TimeoutError() if status == "timeout" else grade,
    ]
    with TestClient(server.setup_webserver()) as client:
        client.post("/seed_session", json=row).raise_for_status()
        env.reset.assert_awaited_once_with(task_id=row["task_id"])
        for route in ("/bash", "/step"):
            assert (
                client.post(
                    route, json={"command": "pwd", "action_type": "evaluate"}
                ).status_code
                == 422
            )
        assert client.post("/bash", json={"command": "pwd"}).text == "ok"
        assert client.post("/step", json={"command": "true"}).text == "(no output)"
        for _ in range(2):
            response = (
                client.post("/verify", json=_verify_body(row)).raise_for_status().json()
            )
            assert response["mask_sample"] is masked
            assert response["reward"] == (0 if masked else score)
    assert not server._sessions
    env.close.assert_awaited_once()
    assert [a.args[0].action_type for a in env.step.await_args_list] == [
        "exec",
        "exec",
        "evaluate",
    ]


@pytest.mark.parametrize("timeout", [False, True])
def test_failed_seed_closes_session(timeout: bool) -> None:
    server, env = _server()
    if timeout:
        env.reset.side_effect = TimeoutError()
    else:
        env.reset.return_value = SimpleNamespace(
            observation=SimpleNamespace(success=True, task_id="wrong"), done=False
        )
    with pytest.raises(ResourcesSessionLostError):
        asyncio.run(server._initialize_session("id", TaskSeed(task_id="requested")))
    env.close.assert_awaited_once()
    assert not server._sessions


def test_interrupted_command_is_not_replayed_or_graded() -> None:
    server, env = _server()
    row = gym_rows(_catalog())["train"][0]
    env.reset.return_value = SimpleNamespace(
        observation=SimpleNamespace(success=True, task_id=row["task_id"]), done=False
    )
    env.step.side_effect = TimeoutError()
    with TestClient(server.setup_webserver()) as client:
        client.post("/seed_session", json=row).raise_for_status()
        for _ in range(2):
            assert client.post("/bash", json={"command": "pwd"}).is_error
        verdict = (
            client.post("/verify", json=_verify_body(row)).raise_for_status().json()
        )
        assert verdict["mask_sample"]
    env.step.assert_awaited_once()
    env.close.assert_awaited_once()
