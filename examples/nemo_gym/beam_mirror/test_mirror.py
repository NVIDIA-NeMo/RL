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
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest
from beam_mirror.prepare import SPLIT_PATH, gym_rows, membership
from fastapi.testclient import TestClient
from nemo_gym.client import ServerClient
from nemo_gym.core.failure_kinds import SESSION_EXPIRED
from nemo_gym.server_runtime import ResourcesSessionLostError
from omegaconf import OmegaConf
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
        params = request.responses_create_params.tools[0]["parameters"]
        assert params["properties"]["command"]["minLength"] == 1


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
    gym = OmegaConf.load(Path(__file__).with_name("grpo.yaml"))["env"]["nemo_gym"]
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


def _attempt() -> tuple[OpenEnvExecServer, AsyncMock, dict]:
    server, env = _server()
    row = gym_rows(_catalog())["train"][0]
    env.reset.return_value = SimpleNamespace(
        observation=SimpleNamespace(success=True, task_id=row["task_id"]), done=False
    )
    env.step.return_value = SimpleNamespace(
        observation=SimpleNamespace(success=True, output="ok"), done=False
    )
    return server, env, row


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
        SimpleNamespace(
            observation=SimpleNamespace(success=True, output="again"), done=False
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
        assert client.post("/bash", json={"command": "true"}).text == "again"
        # A lost reply can be retried after Gym's default 300-second receipt expires.
        with patch("nemo_gym.server_runtime.base_resources_server.monotonic") as clock:
            for elapsed in (0, 301):
                clock.return_value = elapsed
                response = (
                    client.post("/verify", json=_verify_body(row))
                    .raise_for_status()
                    .json()
                )
                assert response["mask_sample"] is masked
                assert response["reward"] == (0 if masked else score)
    assert not server._sessions
    env.close.assert_awaited_once()
    assert [a.args[0] for a in env.step.await_args_list] == [
        SimpleNamespace(action_type="exec", command="pwd"),
        SimpleNamespace(action_type="exec", command="true"),
        SimpleNamespace(action_type="exec", command="true"),
        SimpleNamespace(action_type="evaluate"),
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


def test_failed_seed_retries_partial_cleanup() -> None:
    server, env, row = _attempt()
    server.config.session_ttl_s = 0.01
    env.reset.side_effect = TimeoutError()
    env.close.side_effect = [
        TimeoutError(),
        ConnectionError(),
        asyncio.CancelledError(),
        None,
    ]

    async def fail_seed() -> None:
        transport = httpx.ASGITransport(app=server.setup_webserver())
        async with httpx.AsyncClient(
            transport=transport, base_url="http://test"
        ) as client:
            response = await client.post("/seed_session", json=row)
            assert response.status_code == 404 and not response.cookies
            session = next(iter(server._sessions.values()))
            assert session.expiry is not None
            await asyncio.wait_for(session.expiry, timeout=5)
            assert not server._sessions

    asyncio.run(fail_seed())
    assert env.close.await_count == 4
    env.step.assert_not_awaited()


def test_failed_reseed_cleanup_preserves_previous_grade() -> None:
    server, env, row = _attempt()
    env.step.return_value = SimpleNamespace(
        observation=SimpleNamespace(
            success=True, info=server.config.required_grade_info
        ),
        done=True,
        reward=1,
    )
    failed = AsyncMock()
    failed.reset.side_effect = TimeoutError()
    allow_cleanup = asyncio.Event()

    async def close_replacement() -> None:
        if not allow_cleanup.is_set():
            raise TimeoutError()

    failed.close.side_effect = close_replacement
    server._env_class.side_effect = [env, failed]

    async def reseed() -> None:
        transport = httpx.ASGITransport(app=server.setup_webserver())
        async with httpx.AsyncClient(
            transport=transport, base_url="http://test"
        ) as client:
            (await client.post("/seed_session", json=row)).raise_for_status()
            first = await client.post("/verify", json=_verify_body(row))
            assert first.raise_for_status().json()["reward"] == 1
            server.config.session_ttl_s = 0.01
            assert (await client.post("/seed_session", json=row)).status_code == 404
            session = next(iter(server._sessions.values()))
            during = await client.post("/verify", json=_verify_body(row))
            verdict = during.raise_for_status().json()
            assert verdict["reward"] == 1 and not verdict["mask_sample"]
            allow_cleanup.set()
            await asyncio.wait_for(session.expiry, timeout=5)
            assert not server._sessions
            retry = await client.post("/verify", json=_verify_body(row))
            saved = retry.raise_for_status().json()
            assert saved["reward"] == 1 and not saved["mask_sample"]

    asyncio.run(reseed())
    assert failed.close.await_count >= 2
    failed.step.assert_not_awaited()
    env.step.assert_awaited_once()


def test_interrupted_command_is_not_replayed_or_graded() -> None:
    server, env, row = _attempt()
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


@pytest.mark.parametrize("fail_first_close", [False, True, "cancelled_child"])
def test_abandoned_session_expires_without_another_request(
    fail_first_close: bool | str,
) -> None:
    server, env, row = _attempt()
    server.config.session_ttl_s = 0.01
    if fail_first_close == "cancelled_child":

        async def close() -> None:
            if env.close.await_count == 1:
                child = asyncio.create_task(asyncio.sleep(0))
                child.cancel()
                await child

        env.close.side_effect = close
    elif fail_first_close:
        env.close.side_effect = [TimeoutError(), None]

    async def abandon() -> None:
        transport = httpx.ASGITransport(app=server.setup_webserver())
        async with httpx.AsyncClient(
            transport=transport, base_url="http://test"
        ) as client:
            (await client.post("/seed_session", json=row)).raise_for_status()
            session_id, session = next(iter(server._sessions.items()))
            await asyncio.wait_for(session.expiry, timeout=5)
            assert not server._sessions
            assert not server.session_release_pending(session_id)
            assert (await client.post("/bash", json={"command": "pwd"})).is_error
            verdict = (
                (await client.post("/verify", json=_verify_body(row)))
                .raise_for_status()
                .json()
            )
            assert verdict["mask_sample"] and verdict["failure_kind"] == SESSION_EXPIRED

    asyncio.run(abandon())
    env.step.assert_not_awaited()
    assert env.close.await_count == (2 if fail_first_close else 1)


def test_shutdown_closes_unverified_attempt_and_cancels_expiry() -> None:
    server, env, row = _attempt()
    with TestClient(server.setup_webserver()) as client:
        client.post("/seed_session", json=row).raise_for_status()
        expiry = next(iter(server._sessions.values())).expiry
    assert expiry.cancelled()
    assert not server._sessions
    env.close.assert_awaited_once()
    env.step.assert_not_awaited()


def test_lost_reply_cannot_replay_or_grade_command() -> None:
    server, env, row = _attempt()
    command = {"command": "echo x >> file"}
    with TestClient(server.setup_webserver()) as client:
        client.post("/seed_session", json=row).raise_for_status()
        reply = client.post("/bash", json=command).raise_for_status()
        # Gym retries a disconnected request with the cookie it sent before the reply.
        stale = {"cookie": reply.request.headers["cookie"]}
        assert client.post("/bash", json=command, headers=stale).is_error
        verdict = client.post("/verify", json=_verify_body(row), headers=stale)
        assert verdict.raise_for_status().json()["mask_sample"]
    env.step.assert_awaited_once()
    env.close.assert_awaited_once()


def test_reseed_rejects_previous_attempt_cookie() -> None:
    server, env, row = _attempt()
    replacement = AsyncMock()
    replacement.reset.return_value = env.reset.return_value
    replacement.step.side_effect = [
        env.step.return_value,
        SimpleNamespace(
            observation=SimpleNamespace(
                success=True,
                info={"evaluation_status": "graded", "harness": "tests/test.sh"},
            ),
            done=True,
            reward=1,
        ),
    ]
    server._env_class.side_effect = [env, replacement]
    command = {"command": "pwd"}

    async def reseed() -> None:
        closing, resume = asyncio.Event(), asyncio.Event()

        async def delay_close() -> None:
            closing.set()
            await resume.wait()

        env.close.side_effect = delay_close
        transport = httpx.ASGITransport(app=server.setup_webserver())
        async with (
            httpx.AsyncClient(transport=transport, base_url="http://test") as old,
            httpx.AsyncClient(transport=transport, base_url="http://test") as current,
        ):
            (await old.post("/seed_session", json=row)).raise_for_status()
            current.cookies.update(old.cookies)
            seed = asyncio.create_task(current.post("/seed_session", json=row))
            await asyncio.wait_for(closing.wait(), timeout=5)
            # Queue verification while the original attempt still holds the lock.
            verify = asyncio.create_task(old.post("/verify", json=_verify_body(row)))
            await asyncio.sleep(0)
            resume.set()
            (await seed).raise_for_status()
            assert (await verify).raise_for_status().json()["mask_sample"]
            assert (await old.post("/bash", json=command)).is_error
            # A delayed seed carrying the older cookie must not close the replacement.
            assert (await old.post("/seed_session", json=row)).status_code == 409
            replacement.close.assert_not_awaited()
            result = await current.post("/bash", json=command)
            assert result.raise_for_status().text == "ok"
            response = await current.post("/verify", json=_verify_body(row))
            verdict = response.raise_for_status().json()
            assert not verdict["mask_sample"] and verdict["reward"] == 1
            retry = await old.post("/verify", json=_verify_body(row))
            assert retry.raise_for_status().json()["mask_sample"]

    asyncio.run(reseed())
    env.step.assert_not_awaited()
    env.close.assert_awaited_once()
    assert [a.args[0].action_type for a in replacement.step.await_args_list] == [
        "exec",
        "evaluate",
    ]
    replacement.close.assert_awaited_once()


def test_cancelled_command_is_not_replayed_or_graded() -> None:
    server, env, row = _attempt()

    async def cancel_in_flight() -> None:
        started = asyncio.Event()

        async def run_command(action: SimpleNamespace) -> None:
            started.set()
            await asyncio.Future()

        env.step.side_effect = run_command
        transport = httpx.ASGITransport(app=server.setup_webserver())
        async with httpx.AsyncClient(
            transport=transport, base_url="http://test"
        ) as client:
            (await client.post("/seed_session", json=row)).raise_for_status()
            command = {"command": "pwd"}
            task = asyncio.create_task(client.post("/bash", json=command))
            await asyncio.wait_for(started.wait(), timeout=5)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            env.step.side_effect = None
            assert (await client.post("/step", json=command)).is_error
            verdict = await client.post("/verify", json=_verify_body(row))
            assert verdict.raise_for_status().json()["mask_sample"]

    asyncio.run(cancel_in_flight())
    env.step.assert_awaited_once()
    env.close.assert_awaited_once()
