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
"""Check the SingleController side of a generator served by another job."""

import contextlib
import threading
from collections.abc import Iterator
from types import SimpleNamespace
from typing import Any

import pytest

from nemo_rl.components.api import GeneratorInfo
from nemo_rl.components.remote import (
    connect_remote_generator,
    remote_generation_config,
    remote_generator_endpoints,
    validate_remote_generation,
)


def _config(**changes: Any) -> SimpleNamespace:
    generation = {
        "backend": "vllm",
        "colocated": {"enabled": False},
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


def test_in_process_generation_is_not_checked() -> None:
    config = _config(generation={"remote": None, "colocated": {"enabled": True}})
    config.policy["generation"].pop("remote")
    assert remote_generation_config(config) is None
    validate_remote_generation(config)


def test_supported_remote_recipe_passes() -> None:
    validate_remote_generation(_config())


@pytest.mark.parametrize("transport", ["vllm_zmq_sparse", "vllm_s3_sparse"])
def test_a_sparse_delta_refit_is_supported(transport: str) -> None:
    validate_remote_generation(_config(generation={"refit_transport": transport}))


@pytest.mark.parametrize(
    ("changes", "named"),
    [
        ({"generation": {"colocated": {"enabled": True}}}, "colocated"),
        ({"generation": {"refit_transport": "nccl_reshard"}}, "refit_transport"),
        ({"checkpointing": SimpleNamespace(enabled=True)}, "checkpointing"),
        ({"env": {"should_use_nemo_gym": False}}, "NeMo-Gym"),
        ({"data_plane": {"backend": "mooncake_cpu"}}, "simple TQ"),
        ({"ppo": object()}, "PPO"),
        (
            {"generation": {"vllm_cfg": {"http_server_api_key_required": True}}},
            "key-protected",
        ),
    ],
)
def test_features_needing_a_local_generator_are_rejected(
    changes: dict[str, Any], named: str
) -> None:
    with pytest.raises(ValueError, match=named):
        validate_remote_generation(_config(**changes))


class _Served:
    """A generator whose describe() each test can change."""

    def __init__(self) -> None:
        self.info = GeneratorInfo(
            backend="vllm",
            model_name="m",
            capabilities=("collective_weights", "token_capture"),
            openai_base_urls=("http://10.0.0.5:3000/v1",),
            world_size=1,
        )

    def describe(self) -> GeneratorInfo:
        return self.info

    def prepare_for_generation(self) -> bool:
        return True

    def finish_generation(self) -> bool:
        return True

    def invalidate_kv_cache(self) -> bool:
        return True

    def shutdown(self) -> bool:
        return True


@contextlib.contextmanager
def _serving() -> Iterator[tuple[_Served, str, threading.Event]]:
    pytest.importorskip("fastapi")
    from nemo_rl.components.http import ComponentServer, ComponentService
    from nemo_rl.components.local import local_generator

    backend, stopped = _Served(), threading.Event()
    service = ComponentService(
        local_generator(backend),
        role="generator",
        run_id="run-1",
        request_stop=stopped.set,
    )
    server = ComponentServer(service, host="127.0.0.1", port=0)
    server.start()
    try:
        yield backend, f"http://127.0.0.1:{server.port}", stopped
    finally:
        server.close()


@pytest.fixture
def served() -> Iterator[tuple[_Served, str, threading.Event]]:
    with _serving() as serving:
        yield serving


@pytest.fixture
def two_served() -> Iterator[list[tuple[_Served, str]]]:
    import dataclasses

    with _serving() as (a, url_a, _), _serving() as (b, url_b, _):
        b.info = dataclasses.replace(
            b.info, openai_base_urls=("http://10.0.0.6:3000/v1",), world_size=2
        )
        yield [(a, url_a), (b, url_b)]


def _generators_config(*urls: str) -> SimpleNamespace:
    return _config(
        generation={
            "remote": {
                "run_id": "run-1",
                "generators": [{"endpoint": url} for url in urls],
            }
        }
    )


def _remote_config(endpoint: str) -> SimpleNamespace:
    return _config(generation={"remote": {"endpoint": endpoint, "run_id": "run-1"}})


def test_connect_checks_what_the_host_serves(served) -> None:
    backend, url, _ = served
    client = connect_remote_generator(_remote_config(url))
    assert client.info.world_size == 1
    assert client.api.prepare_for_generation() is True
    client.close()


@pytest.mark.parametrize(
    ("info_changes", "problem"),
    [
        ({"backend": "sglang"}, "serves backend 'sglang'"),
        ({"model_name": "other"}, "serves model 'other'"),
        ({"capabilities": ("collective_weights",)}, "token_capture"),
        ({"openai_base_urls": ()}, "no OpenAI-compatible endpoints"),
        ({"world_size": None}, "world size"),
    ],
)
def test_connect_rejects_a_mismatched_host(
    served, info_changes: dict[str, Any], problem: str
) -> None:
    import dataclasses

    backend, url, _ = served
    backend.info = dataclasses.replace(backend.info, **info_changes)
    with pytest.raises(ValueError, match=problem):
        connect_remote_generator(_remote_config(url))


def test_a_sparse_delta_refit_needs_delta_weights(served) -> None:
    """Delta refit sets the receivers up through the API, so the host must offer it."""
    import dataclasses

    backend, url, _ = served
    config = _config(
        generation={
            "remote": {"endpoint": url, "run_id": "run-1"},
            "refit_transport": "vllm_zmq_sparse",
        }
    )
    with pytest.raises(ValueError, match="delta_weights"):
        connect_remote_generator(config)

    backend.info = dataclasses.replace(
        backend.info, capabilities=("delta_weights", "token_capture")
    )
    connect_remote_generator(config).close()


def test_shutting_the_backend_down_stops_its_host(served) -> None:
    _, url, stopped = served
    client = connect_remote_generator(_remote_config(url))
    assert client.api.shutdown() is True
    assert stopped.wait(5)


def test_several_generators_become_one_group(two_served) -> None:
    (_, url_a), (_, url_b) = two_served
    client = connect_remote_generator(_generators_config(url_a, url_b))
    assert client.info.openai_base_urls == (
        "http://10.0.0.5:3000/v1",
        "http://10.0.0.6:3000/v1",
    )
    assert client.info.world_size == 3
    assert client.api.prepare_for_generation() is True
    client.close()


def test_generators_must_serve_distinct_endpoints(two_served) -> None:
    import dataclasses

    (a, url_a), (b, url_b) = two_served
    b.info = dataclasses.replace(b.info, openai_base_urls=a.info.openai_base_urls)
    with pytest.raises(ValueError, match="share an OpenAI endpoint"):
        connect_remote_generator(_generators_config(url_a, url_b))


def test_generators_must_agree_on_what_they_serve(two_served) -> None:
    import dataclasses

    (_, url_a), (b, url_b) = two_served
    b.info = dataclasses.replace(b.info, requires_kv_scale_sync=True)
    with pytest.raises(ValueError, match="requires_kv_scale_sync"):
        connect_remote_generator(_generators_config(url_a, url_b))


def test_each_generator_may_override_the_shared_settings() -> None:
    remote = {
        "run_id": "run-1",
        "timeout_s": 30.0,
        "generators": [
            {"endpoint": "http://a:1"},
            {"endpoint": "http://b:1", "run_id": "run-2"},
        ],
    }
    assert remote_generator_endpoints(remote) == [
        {"run_id": "run-1", "timeout_s": 30.0, "endpoint": "http://a:1"},
        {"run_id": "run-2", "timeout_s": 30.0, "endpoint": "http://b:1"},
    ]


@pytest.mark.parametrize(
    ("remote", "problem"),
    [
        (
            {"run_id": "r", "endpoint": "http://a:1", "generators": []},
            "either endpoint or generators",
        ),
        ({"run_id": "r", "generators": []}, "empty"),
        (
            {"run_id": "r", "generators": [{"endpoint": "http://a:1"}] * 2},
            "repeats an endpoint",
        ),
    ],
)
def test_a_malformed_generator_list_is_refused(
    remote: dict[str, Any], problem: str
) -> None:
    with pytest.raises(ValueError, match=problem):
        remote_generator_endpoints(remote)


class _StartingHost:
    """Stands in for HttpTransport: fails as a host still starting would."""

    def __init__(self, failures: list[BaseException]) -> None:
        self.failures = failures
        self.attempts = 0

    def __call__(self, endpoint: str, **kwargs: Any) -> str:
        self.attempts += 1
        if self.failures:
            raise self.failures.pop(0)
        return f"bound to {endpoint}"


def _http_error(status: int) -> BaseException:
    import httpx

    request = httpx.Request("GET", "http://gen:1/v1/info")
    return httpx.HTTPStatusError(
        "error", request=request, response=httpx.Response(status, request=request)
    )


def _open(monkeypatch, host: _StartingHost, **remote: Any) -> str:
    import nemo_rl.components.http as http
    from nemo_rl.components.remote import _open_transport

    monkeypatch.setattr(http, "HttpTransport", host)
    now = [0.0]

    def sleep(seconds: float) -> None:
        now[0] += seconds

    return _open_transport(
        {"endpoint": "http://gen:1", "run_id": "run-1", **remote},
        sleep=sleep,
        clock=lambda: now[0],
    )


def test_connect_waits_for_a_generator_that_is_still_starting(monkeypatch) -> None:
    httpx = pytest.importorskip("httpx")
    host = _StartingHost([httpx.ConnectError("refused"), _http_error(503)])
    assert _open(monkeypatch, host, wait_for_ready_s=60) == "bound to http://gen:1"
    assert host.attempts == 3


def test_connect_gives_up_after_the_wait(monkeypatch) -> None:
    httpx = pytest.importorskip("httpx")
    host = _StartingHost([httpx.ConnectError("refused")] * 100)
    with pytest.raises(httpx.ConnectError):
        _open(monkeypatch, host, wait_for_ready_s=10)
    # Every 2 s for 10 s, plus the first try.
    assert host.attempts == 6


def test_connect_does_not_wait_by_default(monkeypatch) -> None:
    httpx = pytest.importorskip("httpx")
    host = _StartingHost([httpx.ConnectError("refused")])
    with pytest.raises(httpx.ConnectError):
        _open(monkeypatch, host)
    assert host.attempts == 1


def test_a_refused_token_is_not_retried(monkeypatch) -> None:
    pytest.importorskip("httpx")
    host = _StartingHost([_http_error(401)])
    with pytest.raises(Exception, match="error"):
        _open(monkeypatch, host, wait_for_ready_s=60)
    assert host.attempts == 1
