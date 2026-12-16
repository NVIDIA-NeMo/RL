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
"""Exercise HTTP admissions, deployment binding and replay with a fake backend."""

import pickle
import threading
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import Mock

import httpx
import pytest
from fastapi.testclient import TestClient

from nemo_rl.runtime.component import ComponentCommand
from nemo_rl.runtime.generation_client import (
    HttpGenerationClient,
    RemoteGenerationError,
)
from nemo_rl.runtime.generation_http import GenerationHTTPServer, GenerationHTTPService
from nemo_rl.runtime.generation_protocol import (
    G_INFO_ADAPTER,
    G_MAX_BATCH_SIZE,
    G_MAX_BODY_BYTES,
    G_PROTOCOL_VERSION,
    GeneratedSample,
    GenerationInfo,
)


def _info() -> GenerationInfo:
    return GenerationInfo(
        protocol_version=G_PROTOCOL_VERSION,
        run_id="run-1",
        instance_id="instance-1",
        model_name="model",
        tokenizer_name="tokenizer",
        config_digest="config-1",
        vocab_size=100,
        pad_token_id=0,
        max_model_len=16,
        max_new_tokens=2,
        max_batch_size=G_MAX_BATCH_SIZE,
    )


def _body() -> dict:
    return {
        "protocol_version": G_PROTOCOL_VERSION,
        "run_id": "run-1",
        "instance_id": "instance-1",
        "request_id": "request-1",
        "prompts": [[1], [2, 3]],
        "greedy": True,
    }


def _samples() -> list[GeneratedSample]:
    return [GeneratedSample(token_ids=[4], logprobs=[-0.25], truncated=False)] * 2


def _service(execute: Mock, stop: Mock | None = None) -> GenerationHTTPService:
    return GenerationHTTPService(
        info=_info(), execute=execute, request_stop=stop or Mock(), api_key="secret"
    )


def _client(service: GenerationHTTPService) -> TestClient:
    return TestClient(service.app, headers={"Authorization": "Bearer secret"})


def test_http_returns_aligned_samples_and_replays_only_identical_requests() -> None:
    execute = Mock(return_value=_samples())
    with _client(_service(execute)) as client:
        first = client.post("/v1/generate", json=_body())
        assert first.status_code == 200
        assert first.json()["samples"][0] == {
            "token_ids": [4],
            "logprobs": [-0.25],
            "truncated": False,
        }
        assert client.post("/v1/generate", json=_body()).json() == first.json()
        changed = {**_body(), "greedy": False}
        assert client.post("/v1/generate", json=changed).status_code == 409
    execute.assert_called_once_with(
        ComponentCommand("generate_tokens", {"prompts": [[1], [2, 3]], "greedy": True})
    )


@pytest.mark.parametrize(
    "change,status",
    [
        ({"instance_id": "old-instance"}, 409),
        ({"run_id": "another-run"}, 409),
        ({"protocol_version": "unknown"}, 422),
        ({"prompts": [[100]]}, 422),
        ({"prompts": [[1] * 15]}, 422),
        ({"prompts": [[-1]]}, 422),
        ({"prompts": [[]]}, 422),
        ({"arbitrary_python": "payload"}, 422),
    ],
)
def test_invalid_network_commands_never_reach_backend(
    change: dict, status: int
) -> None:
    execute = Mock(return_value=_samples())
    with _client(_service(execute)) as client:
        assert (
            client.post("/v1/generate", json={**_body(), **change}).status_code
            == status
        )
    execute.assert_not_called()


def test_authentication_and_json_validation_precede_dispatch() -> None:
    execute = Mock()
    service = _service(execute)
    with TestClient(service.app) as client:
        assert client.post("/v1/generate", json=_body()).status_code == 401
    with _client(service) as client:
        assert client.post("/v1/generate", content=b"x").status_code == 415
        assert (
            client.post(
                "/v1/generate",
                content=b"{",
                headers={"Content-Type": "application/json"},
            ).status_code
            == 422
        )
    execute.assert_not_called()


def test_backend_failure_quarantines_admissions_and_same_id_is_not_reexecuted() -> None:
    execute = Mock(side_effect=TimeoutError("backend call timed out"))
    with _client(_service(execute)) as client:
        result = client.post("/v1/generate", json=_body())
        assert (
            result.status_code == 503
            and result.json()["detail"]["execution"] == "unknown"
        )
        assert client.post("/v1/generate", json=_body()).status_code == 409
        assert (
            client.post(
                "/v1/generate", json={**_body(), "request_id": "new"}
            ).status_code
            == 503
        )
        assert client.get("/v1/health").status_code == 503
    execute.assert_called_once()


def test_health_stays_live_and_concurrent_work_is_rejected() -> None:
    entered, release = threading.Event(), threading.Event()

    def execute(command: ComponentCommand) -> list[GeneratedSample]:
        entered.set()
        assert release.wait(timeout=10)
        return _samples()

    with _client(_service(execute)) as client, ThreadPoolExecutor() as pool:
        pending = pool.submit(client.post, "/v1/generate", json=_body())
        try:
            assert entered.wait(timeout=10)
            assert client.get("/v1/health").status_code == 200
            pending_replay = client.post("/v1/generate", json=_body())
            assert pending_replay.status_code == 409
            assert pending_replay.json()["detail"]["execution"] == "unknown"
            assert (
                client.post(
                    "/v1/generate", json={**_body(), "request_id": "second"}
                ).status_code
                == 409
            )
        finally:
            release.set()
        assert pending.result(timeout=10).status_code == 200


def test_real_http_client_bootstrap_generation_replay_and_shutdown() -> None:
    execute, stop = Mock(return_value=_samples()), Mock()
    server = GenerationHTTPServer(_service(execute, stop), host="127.0.0.1", port=0)
    try:
        server.start()
        with HttpGenerationClient(
            f"http://127.0.0.1:{server.port}", timeout_s=5, api_key="secret"
        ) as client:
            with pytest.raises(ValueError, match="run/model/tokenizer"):
                client.bootstrap(
                    expected_run_id="wrong",
                    expected_model_name="model",
                    expected_tokenizer_name="tokenizer",
                )
            with pytest.raises(RuntimeError, match="bootstrap"):
                client.generate([[1]], greedy=True)
            info = client.bootstrap(
                expected_run_id="run-1",
                expected_model_name="model",
                expected_tokenizer_name="tokenizer",
                expected_config_digest="config-1",
            )
            assert info.instance_id == "instance-1"
            result = client.generate([[1], [2, 3]], greedy=True, request_id="r1")
            assert (
                client.generate([[1], [2, 3]], greedy=True, request_id="r1") == result
            )
            with pytest.raises(RemoteGenerationError) as conflict:
                client.generate([[2], [2, 3]], greedy=True, request_id="r1")
            assert conflict.value.execution == "not_started"
            assert client.shutdown(request_id="stop").state == "stopping"
        execute.assert_called_once()
        stop.assert_called_once()
    finally:
        server.close()


def test_result_capacity_rejects_new_work_but_preserves_completed_replay(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("nemo_rl.runtime.generation_http.G_MAX_REQUESTS", 1)
    execute = Mock(return_value=_samples())
    with _client(_service(execute)) as client:
        first = client.post("/v1/generate", json=_body())
        full = client.post("/v1/generate", json={**_body(), "request_id": "new"})
        assert (
            full.status_code == 503
            and full.json()["detail"]["execution"] == "not_started"
        )
        assert client.post("/v1/generate", json=_body()).json() == first.json()
    execute.assert_called_once()


def test_oversized_body_is_rejected_before_backend() -> None:
    execute = Mock()
    with _client(_service(execute)) as client:
        response = client.post(
            "/v1/generate",
            content=b"x" * (G_MAX_BODY_BYTES + 1),
            headers={"Content-Type": "application/json"},
        )
        assert response.status_code == 413
    execute.assert_not_called()


@pytest.mark.parametrize(
    "fault", ["wrong_correlation", "nonfinite", "html_error", "timeout"]
)
def test_client_rejects_unusable_responses_without_retry(
    monkeypatch: pytest.MonkeyPatch, fault: str
) -> None:
    actual_client = httpx.Client
    calls = []

    def handle(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/info":
            return httpx.Response(
                200, json=G_INFO_ADAPTER.dump_python(_info(), mode="json")
            )
        if request.url.path == "/v1/health":
            return httpx.Response(
                200, json={"ready": True, "instance_id": "instance-1"}
            )
        calls.append(request)
        if fault == "html_error":
            return httpx.Response(502, text="<html>upstream unavailable</html>")
        if fault == "timeout":
            raise httpx.ReadTimeout("response lost", request=request)
        response = {k: v for k, v in _body().items() if k not in ("prompts", "greedy")}
        response["samples"] = [
            {"token_ids": [4], "logprobs": [-0.2], "truncated": False}
        ] * 2
        if fault == "wrong_correlation":
            response["request_id"] = "wrong"
        else:
            return httpx.Response(
                200,
                content=b'{"protocol_version":"nemo-rl-generation-v1","run_id":"run-1","instance_id":"instance-1","request_id":"request-1","samples":[{"token_ids":[4],"logprobs":[NaN],"truncated":false}]}',
            )
        return httpx.Response(200, json=response)

    monkeypatch.setattr(
        httpx,
        "Client",
        lambda **kwargs: actual_client(transport=httpx.MockTransport(handle), **kwargs),
    )
    with HttpGenerationClient("http://example.invalid", timeout_s=1) as client:
        client.bootstrap(
            expected_run_id="run-1",
            expected_model_name="model",
            expected_tokenizer_name="tokenizer",
        )
        with pytest.raises(RemoteGenerationError) as failed:
            client.generate([[1], [2, 3]], greedy=True, request_id="request-1")
        assert failed.value.execution == "unknown"
        assert failed.value.request_id == "request-1"
    assert len(calls) == 1


def test_remote_error_preserves_command_identity_when_serialized() -> None:
    error = RemoteGenerationError("response lost", request_id="r1", execution="unknown")
    restored = pickle.loads(pickle.dumps(error))
    assert str(restored) == str(error)
    assert restored.request_id == "r1" and restored.execution == "unknown"


def _control_body() -> dict:
    return {
        "protocol_version": G_PROTOCOL_VERSION,
        "run_id": "run-1",
        "instance_id": "instance-1",
        "request_id": "control-1",
        "operation": "set_rollout_weight_version",
        "inputs": {"version": 1},
    }


def test_control_replay_and_conflict_preserve_one_backend_execution() -> None:
    execute = Mock(return_value=None)
    with _client(_service(execute)) as client:
        first = client.post("/v1/control", json=_control_body())
        assert first.status_code == 200 and first.json()["result"] is None
        assert client.post("/v1/control", json=_control_body()).json() == first.json()
        changed = {**_control_body(), "inputs": {"version": 2}}
        assert client.post("/v1/control", json=changed).status_code == 409
    execute.assert_called_once_with(
        ComponentCommand("set_rollout_weight_version", {"version": 1})
    )


def test_control_rejects_unknown_operations_before_backend() -> None:
    execute = Mock()
    with _client(_service(execute)) as client:
        for operation in ("shutdown", "__getattribute__", "train"):
            assert (
                client.post(
                    "/v1/control", json={**_control_body(), "operation": operation}
                ).status_code
                == 422
            )
    execute.assert_not_called()


def test_control_failure_quarantines_deployment_without_reexecution() -> None:
    execute = Mock(side_effect=TimeoutError("backend outcome unknown"))
    with _client(_service(execute)) as client:
        assert client.post("/v1/control", json=_control_body()).status_code == 503
        replay = client.post("/v1/control", json=_control_body())
        assert (
            replay.status_code == 409
            and replay.json()["detail"]["execution"] == "unknown"
        )
        assert client.get("/v1/health").status_code == 503
    execute.assert_called_once()


def test_async_control_host_rejects_batch_generation_without_quarantining() -> None:
    execute = Mock(return_value=True)
    service = GenerationHTTPService(
        info=_info(),
        execute=execute,
        request_stop=Mock(),
        api_key="secret",
        batch_enabled=False,
    )
    with _client(service) as client:
        assert client.post("/v1/generate", json=_body()).status_code == 422
        assert client.get("/v1/health").status_code == 200
        assert client.post("/v1/control", json=_control_body()).json()["result"] is True
    execute.assert_called_once()


def test_control_rejects_non_json_backend_results() -> None:
    execute = Mock(return_value=object())
    with _client(_service(execute)) as client:
        assert client.post("/v1/control", json=_control_body()).status_code == 503
        assert client.get("/v1/health").status_code == 503


def test_http_client_control_roundtrip_and_replay() -> None:
    execute = Mock(return_value={"client_base_urls": ["http://worker:8000/v1"]})
    server = GenerationHTTPServer(_service(execute), host="127.0.0.1", port=0)
    server.start()
    try:
        with HttpGenerationClient(
            f"http://127.0.0.1:{server.port}", timeout_s=2, api_key="secret"
        ) as client:
            client.bootstrap(
                expected_run_id="run-1",
                expected_model_name="model",
                expected_tokenizer_name="tokenizer",
            )
            result = client.control("describe", {}, request_id="description")
            assert result == {"client_base_urls": ["http://worker:8000/v1"]}
            assert client.control("describe", {}, request_id="description") == result
        execute.assert_called_once()
    finally:
        server.close()
