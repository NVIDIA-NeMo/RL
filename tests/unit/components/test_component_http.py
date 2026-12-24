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
"""Serve a generator over real HTTP on localhost and call it through a client."""

import contextlib
import math
import pickle
import threading
from collections.abc import Iterator
from typing import Any

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")
pytest.importorskip("uvicorn")

import httpx  # noqa: E402

from nemo_rl.components.api import GeneratorAPI, GeneratorInfo  # noqa: E402
from nemo_rl.components.client import (  # noqa: E402
    ComponentClient,
    UnsupportedCapabilityError,
    UnsupportedOperationError,
)
from nemo_rl.components.group import generator_group  # noqa: E402
from nemo_rl.components.http import (  # noqa: E402
    CLIENT_KEEP_ALIVE_S,
    SERVER_KEEP_ALIVE_S,
    ComponentServer,
    ComponentService,
    HttpTransport,
    RemoteCallError,
)
from nemo_rl.components.local import local_generator  # noqa: E402
from nemo_rl.components.wire import PROTOCOL  # noqa: E402

RUN = "run-1"


class _Generator:
    """A backend implementing GeneratorAPI directly."""

    def __init__(self) -> None:
        self.release = threading.Event()
        self.calls: list[str] = []

    def describe(self) -> GeneratorInfo:
        return GeneratorInfo(
            backend="fake",
            model_name="m",
            world_size=2,
            capabilities=("collective_weights",),
        )

    def prepare_for_generation(self) -> bool:
        self.calls.append("prepare_for_generation")
        return True

    def finish_generation(self) -> bool:
        return True

    def pause_for_weight_update(self, *, clear_cache: bool, timeout_s=None) -> bool:
        raise ValueError("kv cache is gone")

    def shutdown(self) -> bool:
        return True

    def get_metrics(self, kind: str, *, keep_snapshot: bool = False) -> dict:
        if kind == "logger":
            # vLLM's shape: one series per worker, keyed by worker index.
            return {"generation_tokens": {0: [10], 1: [20]}}
        return {"tokens": 3.0, "rate": math.nan, "kept": float(keep_snapshot)}

    def snapshot_metrics(self) -> None:
        raise NotImplementedError("no snapshots here")

    def receive_weights(self, *, refit_timeout_s: float | None = None) -> bool:
        return self.release.wait(10)


@contextlib.contextmanager
def _serve() -> Iterator[tuple[str, _Generator, threading.Event]]:
    backend = _Generator()
    stopped = threading.Event()
    service = ComponentService(
        local_generator(backend),
        role="generator",
        run_id=RUN,
        api_key="secret",
        request_stop=stopped.set,
    )
    server = ComponentServer(service, host="127.0.0.1", port=0)
    server.start()
    try:
        yield f"http://127.0.0.1:{server.port}", backend, stopped
    finally:
        backend.release.set()
        server.close()


@pytest.fixture
def served() -> Iterator[tuple[str, _Generator, threading.Event]]:
    with _serve() as running:
        yield running


def _client(url: str, **kwargs: Any) -> ComponentClient[GeneratorAPI]:
    transport = HttpTransport(
        url,
        role="generator",
        run_id=kwargs.pop("run_id", RUN),
        timeout_s=30,
        api_key=kwargs.pop("api_key", "secret"),
    )
    return ComponentClient(GeneratorAPI, transport)


def test_the_server_keeps_idle_connections_longer_than_the_client() -> None:
    """Equal timers let a call go out on a connection the server is closing."""
    assert SERVER_KEEP_ALIVE_S > CLIENT_KEEP_ALIVE_S
    service = ComponentService(
        local_generator(_Generator()), role="generator", run_id=RUN
    )
    server = ComponentServer(service, host="127.0.0.1", port=0)
    try:
        assert server._server.config.timeout_keep_alive == SERVER_KEEP_ALIVE_S
    finally:
        server.close()


def test_calls_results_and_capability_fallbacks(served) -> None:
    url, backend, _ = served
    client = _client(url)
    assert client.info == backend.describe()
    assert client.api.prepare_for_generation() is True
    metrics = client.api.get_metrics("step", keep_snapshot=True)
    assert metrics["tokens"] == 3.0 and metrics["kept"] == 1.0
    assert math.isnan(metrics["rate"])
    # Undeclared capability: refused by the client, without a request.
    with pytest.raises(UnsupportedCapabilityError):
        client.api.start_token_capture(
            {},
            "staging",
            prefix_write_max_rows=1,
            prefix_write_max_tokens=1,
            prefix_writers=1,
            prefix_read_max_rows=1,
        )
    assert backend.calls == ["prepare_for_generation"]
    client.close()


def test_logger_metrics_keep_their_worker_indices(served) -> None:
    """The controller's telemetry reads these series by integer worker index."""
    url, _, _ = served
    client = _client(url)
    assert client.api.get_metrics("logger") == {"generation_tokens": {0: [10], 1: [20]}}
    client.close()


def test_a_group_of_remote_generators_numbers_their_workers_apart() -> None:
    """The group's per-worker merge runs on what actually crossed HTTP."""
    with _serve() as (url_a, _, _), _serve() as (url_b, _, _):
        group = generator_group([_client(url_a), _client(url_b)])
        assert group.api.get_metrics("logger") == {
            "generation_tokens": {0: [10], 1: [20], 2: [10], 3: [20]}
        }
        group.close()


def test_remote_exceptions_reach_the_caller(served) -> None:
    url, _, _ = served
    client = _client(url)
    with pytest.raises(RemoteCallError, match="kv cache is gone") as raised:
        client.api.pause_for_weight_update(clear_cache=True)
    assert raised.value.error_type == "ValueError"
    assert raised.value.execution == "completed"
    # Handlers that catch NotImplementedError keep working across the network.
    with pytest.raises(NotImplementedError, match="no snapshots"):
        client.api.snapshot_metrics()
    # The server keeps serving after an operation fails.
    assert client.api.prepare_for_generation() is True


def test_calls_run_concurrently(served) -> None:
    url, backend, _ = served
    client = _client(url)
    receiving = client.submit("receive_weights", refit_timeout_s=None)
    # A second call completes while the first is still blocked on the server.
    assert client.api.prepare_for_generation() is True
    assert not receiving.done()
    backend.release.set()
    assert receiving.result(timeout=10) is True


def test_only_api_operations_cross(served) -> None:
    url, _, _ = served
    client = _client(url)
    # Backend internals are not part of the role API, so no client can name them.
    with pytest.raises(UnsupportedOperationError):
        client.api.shard_liveness_ref(0)
    # Refused by the server too, for a caller that bypasses the client.
    identity = client._transport.identity  # type: ignore[attr-defined]
    response = httpx.post(
        f"{url}/v1/call",
        headers={"Authorization": "Bearer secret"},
        json={
            "protocol": PROTOCOL,
            "run_id": RUN,
            "instance_id": identity["instance_id"],
            "request_id": "r1",
            "operation": "shard_liveness_ref",
            "inputs": {"shard_idx": 0},
        },
    )
    assert response.status_code == 404


def test_deployment_identity_and_auth_are_enforced(served) -> None:
    url, _, _ = served
    with pytest.raises(ValueError, match="expected"):
        _client(url, run_id="another-run")
    with pytest.raises(httpx.HTTPStatusError):
        _client(url, api_key=None)
    response = httpx.post(
        f"{url}/v1/call",
        headers={"Authorization": "Bearer secret"},
        json={
            "protocol": PROTOCOL,
            "run_id": RUN,
            "instance_id": "a-restarted-deployment",
            "request_id": "r1",
            "operation": "prepare_for_generation",
            "inputs": {},
        },
    )
    assert response.status_code == 409


def test_shutdown_stops_admissions(served) -> None:
    url, _, stopped = served
    client = _client(url)
    client._transport.shutdown_component()  # type: ignore[attr-defined]
    assert stopped.wait(5)
    with pytest.raises(RemoteCallError, match="HTTP 503"):
        client.api.prepare_for_generation()


def test_a_pickled_client_reconnects_to_the_same_deployment(served) -> None:
    url, _, _ = served
    client = _client(url)
    restored = pickle.loads(pickle.dumps(client))
    assert restored.api.prepare_for_generation() is True
    assert restored.submit("finish_generation").result(timeout=10) is True
