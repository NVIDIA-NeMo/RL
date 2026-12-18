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
"""Check that a generator's host builds its engine from the controller's settings."""

import contextlib
import json
import os
import signal
import threading
import time
from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from nemo_rl.components import host
from nemo_rl.components.host import _warn_if_unauthenticated, build_component


class _Stop(Exception):
    """Raised where the host would start building the engine."""


def test_the_host_finishes_the_generation_config_like_the_controller(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from nemo_rl.algorithms import utils as algorithm_utils
    from nemo_rl.algorithms.single_controller_utils import entrypoint_utils, setup
    from nemo_rl.components import registry
    from nemo_rl.environments import nemo_gym

    config = SimpleNamespace(
        policy={"tokenizer": {"name": "m"}}, env={"should_use_nemo_gym": True}
    )
    steps: list[str] = []
    monkeypatch.setattr(entrypoint_utils, "load_recipe", lambda *a, **k: config)
    monkeypatch.setattr(algorithm_utils, "get_tokenizer", lambda cfg: "tokenizer")
    for module, name in [
        (entrypoint_utils, "configure_generation"),
        (nemo_gym, "setup_nemo_gym_config"),
        (setup, "finish_generation_config"),
        (setup, "validate_generation_settings"),
    ]:
        monkeypatch.setattr(module, name, lambda *a, name=name, **k: steps.append(name))

    def stop(role: str, backend: str) -> None:
        raise _Stop

    monkeypatch.setattr(registry, "load_backend", stop)

    with pytest.raises(_Stop), contextlib.ExitStack() as resources:
        build_component(
            "generator",
            "vllm",
            "recipe.yaml",
            [],
            num_nodes=1,
            gpus_per_node=1,
            resources=resources,
        )

    # The order run_single_controller and setup_single_controller use.
    assert steps == [
        "configure_generation",
        "setup_nemo_gym_config",
        "finish_generation_config",
        "validate_generation_settings",
    ]


@pytest.mark.parametrize(
    ("http_host", "api_key", "warns"),
    [
        ("0.0.0.0", None, True),
        ("0.0.0.0", "", True),  # an empty key only asks for "Bearer "
        ("10.0.0.5", None, True),
        ("gen-a.example.org", None, True),
        ("0.0.0.0", "secret", False),
        ("127.0.0.1", None, False),
        ("127.0.0.2", None, False),
        ("::1", None, False),
        ("localhost", None, False),
    ],
)
def test_an_unauthenticated_network_bind_is_warned_about(
    caplog: pytest.LogCaptureFixture, http_host: str, api_key: str | None, warns: bool
) -> None:
    with caplog.at_level("WARNING", logger="nemo_rl.components.host"):
        _warn_if_unauthenticated(http_host, api_key)
    assert ("without an API key" in caplog.text) is warns


@pytest.fixture
def restore_signal_handlers() -> Iterator[None]:
    """main() installs its own SIGTERM/SIGINT handlers in this process."""
    saved = {sig: signal.getsignal(sig) for sig in (signal.SIGTERM, signal.SIGINT)}
    try:
        yield
    finally:
        for sig, handler in saved.items():
            signal.signal(sig, handler)


def _main_args(ready_file: Path) -> list[str]:
    return [
        "--role=generator",
        "--backend=fake",
        "--config=recipe.yaml",
        "--num-nodes=1",
        "--gpus-per-node=1",
        "--run-id=run-1",
        "--http-host=127.0.0.1",
        f"--ready-file={ready_file}",
    ]


class _Backend:
    """A generator backend for main(); counts how often it is shut down."""

    def __init__(self) -> None:
        self.shutdowns = 0

    def describe(self) -> Any:
        from nemo_rl.components.api import GeneratorInfo

        return GeneratorInfo(backend="fake", model_name="m", world_size=1)

    def shutdown(self) -> bool:
        self.shutdowns += 1
        return True


def _served_by(backend: _Backend) -> Any:
    from nemo_rl.components.api import GeneratorAPI
    from nemo_rl.components.client import ComponentClient, LocalTransport

    return host.BuiltComponent(ComponentClient(GeneratorAPI, LocalTransport(backend)))


def _wait_for(path: Path, timeout_s: float = 30) -> None:
    deadline = time.monotonic() + timeout_s
    while not path.exists():
        if time.monotonic() > deadline:
            raise TimeoutError(f"{path} was not written")
        time.sleep(0.05)


@pytest.mark.usefixtures("restore_signal_handlers")
def test_a_stop_during_the_build_aborts_it(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture
) -> None:
    """The build runs for minutes and never checks for a stop, so a signal aborts it."""
    pytest.importorskip("fastapi")
    released: list[str] = []

    def slow_build(*args, resources, **kwargs):
        resources.callback(released.append, "cluster")
        os.kill(os.getpid(), signal.SIGTERM)
        time.sleep(30)  # interrupted by the handler
        raise AssertionError("the build was not aborted")

    monkeypatch.setattr(host, "build_component", slow_build)
    started = time.monotonic()
    with pytest.raises(SystemExit) as exited:
        host.main(_main_args(tmp_path / "ready.json"))

    assert time.monotonic() - started < 10
    assert exited.value.code == 1
    assert released == ["cluster"], "what the build started was released"
    assert not (tmp_path / "ready.json").exists()
    events = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert events == [
        {"event": "component_stopped", "role": "generator", "served": False}
    ]


@pytest.mark.usefixtures("restore_signal_handlers")
def test_a_stop_while_serving_is_graceful(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture
) -> None:
    pytest.importorskip("fastapi")
    pytest.importorskip("uvicorn")
    monkeypatch.setattr(host, "build_component", lambda *a, **k: _served_by(_Backend()))
    ready_file = tmp_path / "ready.json"

    def stop_once_ready() -> None:
        _wait_for(ready_file)
        os.kill(os.getpid(), signal.SIGTERM)

    stopper = threading.Thread(target=stop_once_ready, daemon=True)
    stopper.start()
    host.main(_main_args(ready_file))
    stopper.join()

    assert not ready_file.exists(), "the ready file is removed on the way out"
    events = [
        json.loads(line)["event"] for line in capsys.readouterr().out.splitlines()
    ]
    assert events == ["component_ready", "component_stopped"]


@pytest.mark.usefixtures("restore_signal_handlers")
def test_the_host_serves_the_built_generator_until_it_shuts_down(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture
) -> None:
    """run_component.py's main: ready file, keyed API, and stop on shutdown()."""
    pytest.importorskip("fastapi")
    pytest.importorskip("uvicorn")
    httpx = pytest.importorskip("httpx")
    from nemo_rl.components.api import GeneratorAPI
    from nemo_rl.components.client import ComponentClient
    from nemo_rl.components.http import HttpTransport

    backend = _Backend()
    builds: list[tuple[Any, ...]] = []

    def build(role, backend_name, config_path, overrides, *, resources, **kwargs):
        builds.append((role, backend_name, config_path, overrides))
        built = _served_by(backend)
        # As build_component does: cleanup stops the backend unless shutdown() did.
        resources.callback(
            lambda: None if built.backend_stopped.is_set() else backend.shutdown()
        )
        return built

    monkeypatch.setattr(host, "build_component", build)
    monkeypatch.setenv("COMPONENT_KEY", "secret")
    ready_file = tmp_path / "ready.json"
    seen: dict[str, Any] = {}
    main_returned = threading.Event()

    def call_once_ready() -> None:
        try:
            _wait_for(ready_file)
            seen["descriptor"] = json.loads(ready_file.read_text())
            endpoint = seen["descriptor"]["endpoint"]

            def client(api_key: str | None) -> ComponentClient[GeneratorAPI]:
                transport = HttpTransport(
                    endpoint,
                    role="generator",
                    run_id="run-1",
                    timeout_s=30,
                    api_key=api_key,
                )
                return ComponentClient(GeneratorAPI, transport)

            with pytest.raises(httpx.HTTPStatusError):
                client(None)  # the key from --api-key-env is required
            keyed = client("secret")
            seen["backend"] = keyed.info.backend
            seen["shutdown"] = keyed.api.shutdown()
            if not main_returned.wait(20):
                raise TimeoutError("the host kept serving after shutdown()")
        except BaseException as error:  # noqa: BLE001 - reported by the test
            seen["error"] = error
            os.kill(os.getpid(), signal.SIGTERM)  # do not leave main() waiting

    caller = threading.Thread(target=call_once_ready, daemon=True)
    caller.start()
    host.main([*_main_args(ready_file), "--api-key-env=COMPONENT_KEY", "policy.x=1"])
    main_returned.set()
    caller.join(30)

    assert "error" not in seen, seen.get("error")
    assert builds == [("generator", "fake", "recipe.yaml", ["policy.x=1"])]
    descriptor = seen["descriptor"]
    assert (descriptor["role"], descriptor["run_id"]) == ("generator", "run-1")
    assert descriptor["endpoint"].startswith("http://127.0.0.1:")
    assert (seen["backend"], seen["shutdown"]) == ("fake", True)
    # Stopped once, by the API call; the cleanup does not repeat it.
    assert backend.shutdowns == 1
    assert not ready_file.exists()
    events = [
        json.loads(line)["event"] for line in capsys.readouterr().out.splitlines()
    ]
    assert events == ["component_ready", "component_stopped"]


def test_binding_every_interface_needs_an_advertised_host(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Without --advertise-host the ready file would name 0.0.0.0."""
    monkeypatch.setattr(host, "build_component", _unreachable_build)
    args = [a for a in _main_args(tmp_path / "ready.json") if "--http-host" not in a]
    with pytest.raises(SystemExit) as exited:
        host.main([*args, "--http-host=0.0.0.0"])
    assert exited.value.code == 2  # argparse's usage error


def _unreachable_build(*args: Any, **kwargs: Any) -> Any:
    raise AssertionError("main() must reject the arguments before building")
