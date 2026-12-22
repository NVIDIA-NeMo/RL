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

import threading
from collections.abc import Iterator
from types import SimpleNamespace
from typing import Any

import pytest

from nemo_rl.components.api import GeneratorInfo
from nemo_rl.components.remote import (
    connect_remote_generator,
    remote_generation_config,
)


def _remote(**block: Any) -> Any:
    from nemo_rl.models.generation.interfaces import RemoteGenerationConfig

    return RemoteGenerationConfig.model_validate(block)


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


def test_a_null_remote_block_means_generation_in_this_job() -> None:
    config = _config(generation={"remote": None})
    assert remote_generation_config(config) is None


def test_the_block_is_validated_with_its_defaults() -> None:
    remote = remote_generation_config(_config())
    assert remote is not None
    assert (remote.endpoint, remote.run_id) == ("http://127.0.0.1:1", "run-1")
    assert (remote.timeout_s, remote.api_key_env) == (600.0, None)


@pytest.mark.parametrize(
    "block",
    [
        {"endpont": "http://a:1", "run_id": "r"},
        {"endpoint": "http://a:1", "run_id": "r", "timeout": 30},
    ],
)
def test_a_misspelled_setting_is_refused_when_the_recipe_loads(
    block: dict[str, Any],
) -> None:
    with pytest.raises(ValueError, match="Extra inputs are not permitted"):
        _remote(**block)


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


@pytest.fixture
def served() -> Iterator[tuple[_Served, str, threading.Event]]:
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
