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
import http.client
import json
import os
import re
import signal
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from nemo_rl.models.generation.dynamo import managed_runtime
from nemo_rl.models.generation.dynamo.config import DynamoCfg, DynamoFrontendArgs
from nemo_rl.models.generation.dynamo.managed_runtime import (
    ChatProcessorOptions,
    FrontendHost,
    ManagedDynamoRuntime,
    _managed_namespace,
    _service_executable,
    frontend_argv,
    wait_for_engine_registrations,
)

_MODULE = "nemo_rl.models.generation.dynamo.managed_runtime"

FRONTEND_URLS = ["http://10.0.0.2:3000/v1", "http://10.0.0.3:3000/v1"]


def _runtime(serves_chat: bool = False, **frontend_args) -> ManagedDynamoRuntime:
    return ManagedDynamoRuntime(
        dynamo_cfg=DynamoCfg(
            startup_timeout_s=5, frontend_args=DynamoFrontendArgs(**frontend_args)
        ),
        model_name="model",
        frontend_python="/venvs/vllm/bin/python",
        ray_address="10.0.0.1:6379",
        chat_backend="vllm",
        serves_chat=serves_chat,
    )


class _FakeProcess:
    def __init__(self, returncode: int | None = None) -> None:
        self.returncode = returncode
        self.stopped = False

    def poll(self) -> int | None:
        return self.returncode

    def stop(self) -> None:
        self.stopped = True


class _Remote:
    """A fake actor method: ``.remote()`` returns its value, or raises it."""

    def __init__(self, value=None):
        self._value = value

    def remote(self):
        if isinstance(self._value, Exception):
            raise self._value
        return self._value


class _FakeFrontendHost:
    def __init__(self, returncode=None, stop_error=None):
        self.returncode = _Remote(returncode)
        self.stop = _Remote(stop_error)


@pytest.fixture
def fake_ray(monkeypatch):
    """Frontend hosts are plain objects; ``ray.get`` returns what they return."""
    killed = []
    monkeypatch.setattr(
        managed_runtime,
        "ray",
        SimpleNamespace(get=lambda refs: refs, kill=killed.append),
    )
    return killed


class _FakeHttpResponse:
    status = 200

    def __init__(self, payload):
        self._payload = payload

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return None

    def read(self):
        return json.dumps(self._payload).encode()


def _started(
    runtime: ManagedDynamoRuntime, *hosts: _FakeFrontendHost
) -> ManagedDynamoRuntime:
    """``runtime`` as started, with one frontend per host (default: one, alive)."""
    hosts = hosts or (_FakeFrontendHost(),)
    runtime._started = True
    runtime._namespace = "nemo-rl-test"
    runtime._etcd_process = _FakeProcess()
    runtime._nats_process = _FakeProcess()
    runtime._frontend_hosts = list(hosts)
    runtime._frontend_urls = FRONTEND_URLS[: len(hosts)]
    return runtime


def test_dynamo_package_directory_does_not_shadow_stdlib_http() -> None:
    package_dir = (
        Path(__file__).resolve().parents[4]
        / "nemo_rl"
        / "models"
        / "generation"
        / "dynamo"
    )
    result = subprocess.run(
        [sys.executable, "-c", "import http.client"],
        cwd=package_dir,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr


def test_runtime_construction_is_inert_and_namespace_is_driver_owned(
    monkeypatch,
) -> None:
    monkeypatch.setenv("SLURM_JOB_ID", "Job/123.4")
    assert _managed_namespace() == "nemo-rl-job-123-4"
    runtime = _runtime()
    assert runtime._started is False
    assert runtime._etcd_process is None
    with pytest.raises(RuntimeError, match="not been started"):
        _ = runtime.frontend_urls
    with pytest.raises(RuntimeError, match="not been started"):
        _ = runtime.engine_env


def test_managed_service_and_frontend_environments_are_runtime_owned(
    monkeypatch,
) -> None:
    runtime = _runtime()
    runtime._manager_env = {
        "DYN_NAMESPACE": "managed",
        "DYN_DISCOVERY_BACKEND": "etcd",
        "ETCD_ENDPOINTS": "http://managed-etcd:2379",
        "NATS_SERVER": "nats://managed-nats:4222",
    }
    monkeypatch.setenv("DYN_NAMESPACE", "stale")
    monkeypatch.setenv("DYN_STALE_SETTING", "remove-me")
    monkeypatch.setenv("ETCD_STALE_SETTING", "remove-me")
    monkeypatch.setenv("NATS_STALE_SETTING", "remove-me")
    monkeypatch.setenv("NCCL_DEBUG", "INFO")

    service_env = managed_runtime._service_env(runtime._manager_env)
    assert service_env["DYN_NAMESPACE"] == "managed"
    assert service_env["ETCD_ENDPOINTS"] == "http://managed-etcd:2379"
    assert service_env["NATS_SERVER"] == "nats://managed-nats:4222"
    assert "DYN_STALE_SETTING" not in service_env
    assert "ETCD_STALE_SETTING" not in service_env
    assert "NATS_STALE_SETTING" not in service_env
    assert service_env["NCCL_DEBUG"] == "INFO"

    runtime._started = True
    engine_env = runtime.engine_env
    assert engine_env["DYN_NAMESPACE"] == "managed"
    # Each engine serves its own model card, so a frontend on another node can
    # read model files that exist only on the engine's node.
    assert engine_env["DYN_SYSTEM_PORT"] == "0"
    assert "DYN_SYSTEM_PORT" not in service_env


def test_dynamo_services_resolve_from_bin_dir_then_path(monkeypatch, tmp_path) -> None:
    etcd = tmp_path / "etcd"
    etcd.write_text("#!/bin/sh\n")
    etcd.chmod(0o755)
    monkeypatch.setenv("NEMO_RL_DYNAMO_BIN_DIR", str(tmp_path))
    assert _service_executable("etcd") == str(etcd)
    with pytest.raises(FileNotFoundError, match="NEMO_RL_DYNAMO_BIN_DIR"):
        _service_executable("nats-server")

    monkeypatch.delenv("NEMO_RL_DYNAMO_BIN_DIR")
    monkeypatch.setenv("PATH", str(tmp_path))
    assert _service_executable("etcd") == str(etcd)
    with pytest.raises(FileNotFoundError, match="on PATH"):
        _service_executable("nats-server")


def test_stop_process_escalates_its_process_group(monkeypatch) -> None:
    class EscalatingProcess:
        pid = 1234

        def __init__(self):
            self.wait_count = 0

        @staticmethod
        def poll():
            return None

        def wait(self, timeout):
            self.wait_count += 1
            if self.wait_count == 1:
                raise subprocess.TimeoutExpired("dynamo", timeout)
            return 0

    signals = []
    monkeypatch.setattr(
        "nemo_rl.models.generation.dynamo.managed_runtime.os.killpg",
        lambda pid, sig: signals.append((pid, sig)),
    )
    process = EscalatingProcess()
    managed_runtime._stop_process(process, "frontend", timeout_s=0.01)
    assert signals == [(process.pid, signal.SIGTERM), (process.pid, signal.SIGKILL)]


def _exited(pid: int) -> bool:
    try:
        stat = Path(f"/proc/{pid}/stat").read_text()
    except (FileNotFoundError, ProcessLookupError):
        return True
    return stat.rsplit(")", 1)[1].split()[0] == "Z"


def test_a_service_stops_when_the_process_that_started_it_is_sigkilled() -> None:
    # The service prints its own PID (exec keeps it) to the starter's stdout.
    starter_code = (
        "import os, time\n"
        "from nemo_rl.models.generation.dynamo.managed_runtime import _ServiceProcess\n"
        "_ServiceProcess(['sh', '-c', 'echo $$; exec sleep 600'],"
        " env=dict(os.environ), label='sleep')\n"
        "time.sleep(600)\n"
    )
    with subprocess.Popen(
        [sys.executable, "-c", starter_code],
        cwd=Path(__file__).resolve().parents[4],
        stdout=subprocess.PIPE,
        text=True,
    ) as starter:
        assert starter.stdout is not None
        line = starter.stdout.readline()
        assert line, "the starter exited before it started the service"
        service_pid = int(line)
        # SIGKILL runs no shutdown or atexit handler, and the service's own
        # session keeps it out of the starter's process group.
        starter.send_signal(signal.SIGKILL)
    deadline = time.monotonic() + 20
    try:
        while not _exited(service_pid):
            assert time.monotonic() < deadline, "the service outlived its starter"
            time.sleep(0.1)
    finally:
        if not _exited(service_pid):
            os.killpg(service_pid, signal.SIGKILL)


def test_stopping_a_service_also_stops_its_watchdog() -> None:
    service = managed_runtime._ServiceProcess(
        ["sleep", "600"], env=dict(os.environ), label="sleep"
    )
    service.stop()
    assert service.poll() == -signal.SIGTERM
    assert service._watchdog.returncode is not None


def test_shutdown_guards_each_owned_resource_independently(
    monkeypatch, fake_ray
) -> None:
    failing = _FakeFrontendHost(stop_error=RuntimeError("frontend failure"))
    healthy = _FakeFrontendHost()
    runtime = _started(_runtime(), failing, healthy)
    monkeypatch.setattr(runtime, "_log_router_kv_events", lambda: None)
    stopped = []
    runtime._nats_process = SimpleNamespace(stop=lambda: stopped.append("NATS"))
    runtime._etcd_process = SimpleNamespace(stop=lambda: stopped.append("etcd"))
    runtime.shutdown()
    runtime.shutdown()

    # The failing frontend does not keep the others, NATS or etcd running.
    assert fake_ray == [healthy]
    assert stopped == ["NATS", "etcd"]
    assert runtime._frontend_hosts == [] and runtime._frontend_urls == []
    assert runtime._nats_process is None
    assert runtime._etcd_process is None


def test_every_frontend_must_route_to_the_engines_and_serve_the_model(
    monkeypatch, fake_ray
) -> None:
    runtime = _started(_runtime(), _FakeFrontendHost(), _FakeFrontendHost())
    health = {
        "instances": [
            {
                "namespace": "nemo-rl-test",
                "component": "backend",
                "endpoint": "generate",
                "instance_id": f"engine-{idx}",
            }
            for idx in range(2)
        ]
        # Another namespace's engine does not count toward this fleet.
        + [
            {
                "namespace": "other",
                "component": "backend",
                "endpoint": "generate",
                "instance_id": "foreign",
            }
        ]
    }
    responses = iter(
        [
            health,
            {"data": []},
            health,
            {"data": [{"id": "model"}]},
            health,
            {"data": [{"id": "model"}]},
        ]
    )
    urls: list[str] = []

    def fake_urlopen(url, timeout):
        urls.append(url)
        return _FakeHttpResponse(next(responses))

    monkeypatch.setattr(
        "nemo_rl.models.generation.dynamo.managed_runtime.urllib.request.urlopen",
        fake_urlopen,
    )
    monkeypatch.setattr(
        "nemo_rl.models.generation.dynamo.managed_runtime.time.sleep", lambda _: None
    )
    runtime.wait_for_engines(2, check_engines=lambda: None)
    first, second = (url.removesuffix("/v1") for url in FRONTEND_URLS)
    assert urls == [
        f"{first}/health?instances=true",
        f"{first}/v1/models",
    ] * 2 + [f"{second}/health?instances=true", f"{second}/v1/models"]


def _engine_stopped() -> None:
    raise RuntimeError("endpoint of generation shard 0 stopped serving")


@pytest.mark.parametrize(
    "frontend_code, check_engines, error",
    [
        (None, _engine_stopped, "shard 0 stopped serving"),
        (2, lambda: None, "frontend http://10.0.0.2:3000/v1 is not alive .code=2"),
    ],
)
def test_engine_wait_fails_immediately_when_an_engine_or_frontend_stops(
    fake_ray, frontend_code, check_engines, error
) -> None:
    runtime = _started(_runtime(), _FakeFrontendHost(returncode=frontend_code))

    with pytest.raises(RuntimeError, match=error):
        runtime.wait_for_engines(1, check_engines=check_engines)


class _FakeFrontendHostActor:
    """Records where each frontend is placed and what it is started with."""

    def __init__(self):
        self.node_ids: list[str] = []
        self.started: list[dict] = []
        self.captures: list[dict] = []
        self.chat_settings: list[dict] = []

    def options(self, scheduling_strategy):
        self.node_ids.append(scheduling_strategy.node_id)
        return self

    def remote(self):
        def start(**kwargs):
            self.started.append(kwargs)
            return f"http://frontend-{len(self.started)}:3000/v1"

        return SimpleNamespace(
            start=SimpleNamespace(remote=start),
            publish_chat_capture=SimpleNamespace(remote=self.captures.append),
            publish_chat_settings=SimpleNamespace(remote=self.chat_settings.append),
        )


def test_frontends_spread_over_the_nodes_with_the_extra_environment(
    monkeypatch, fake_ray
) -> None:
    hosts = _FakeFrontendHostActor()
    monkeypatch.setattr(managed_runtime, "_FrontendHostActor", hosts)
    runtime = _runtime(
        True,
        num_frontends=3,
        extra_env={"DYN_TCP_LISTEN_BACKLOG": "8192", "POD_NAME": "extra-env-pod"},
    )
    runtime._manager_env = {"DYN_NAMESPACE": "nemo-rl-test"}
    # What the driver sets after init_ray() is only in its own environment.
    monkeypatch.setenv("VLLM_USE_FASTOKENS", "1")
    # An excluded name stays out of the frontends' environment, even from extra_env.
    monkeypatch.setenv("POD_NAME", "driver-pod")
    monkeypatch.setenv("NRL_WORKER_ENV_EXCLUDE", "POD_NAME")

    node_a, node_b = "a" * 56, "b" * 56  # Ray node IDs are hex
    runtime._start_frontends([node_a, node_b])
    runtime._started = True
    runtime.publish_chat_capture(
        dp_cfg={"backend": "simple"},
        staging_partition="staging",
        capture_media=False,
        generation_cut_control_token="secret",
        generation_cut_control_timeout_s=60.0,
    )
    runtime.publish_chat_settings({"nemo_rl_chat": {"engine_args": {}}})

    assert hosts.node_ids == [node_a, node_b, node_a]
    assert runtime.frontend_urls == [f"http://frontend-{i}:3000/v1" for i in (1, 2, 3)]
    for started in hosts.started:
        assert started["env"]["DYN_TCP_LISTEN_BACKLOG"] == "8192"
        assert started["env"]["DYN_NAMESPACE"] == "nemo-rl-test"
        assert started["env"]["VIRTUAL_ENV"] == "/venvs/vllm"
        assert started["env"]["VLLM_USE_FASTOKENS"] == "1"
        assert "POD_NAME" not in started["env"]
        # The open-file limit a frontend had as the driver's child.
        assert started["env"]["DYN_FRONTEND_FD_LIMIT_TARGET"] == "65536"
        # The Ray cluster its chat engine reads token-capture prefixes through.
        assert started["ray_address"] == "10.0.0.1:6379"
        # It starts its render workers at launch.
        assert started["serves_chat"] is True
        # Its chat engine serves the runtime's generation backend.
        assert started["chat_backend"] == "vllm"
    # The two frontends on node_a pick their ports from separate slices.
    assert [started["port_range"] for started in hosts.started] == [
        (1313, 1356),
        (1313, 1356),
        (1356, 1399),
    ]
    # Every frontend's chat engine reads token-capture prefixes, and checks a
    # cut's bearer token, the same way.
    assert hosts.captures == 3 * [
        {
            "data_plane": {"backend": "simple"},
            "staging_partition": "staging",
            "capture_media": False,
            "generation_cut_control_token": "secret",
            "generation_cut_control_timeout_s": 60.0,
        }
    ]

    # Every frontend builds its render workers from the chat settings an engine
    # sends before it loads.
    assert hosts.chat_settings == 3 * [{"nemo_rl_chat": {"engine_args": {}}}]

    for managed in ("DYN_NAMESPACE", managed_runtime.CAPTURE_FILE_ENV):
        clashing = _runtime(extra_env={managed: "mine"})
        clashing._manager_env = {"DYN_NAMESPACE": "nemo-rl-test"}
        with pytest.raises(ValueError, match=rf"\['{managed}'\] is set by both"):
            clashing._start_frontends([node_a])


@pytest.mark.parametrize("serves_chat", [True, False])
def test_frontend_host_launches_nemo_rls_chat_engine_on_a_free_port(
    monkeypatch, tmp_path, serves_chat: bool
) -> None:
    launched = []
    monkeypatch.setattr(
        managed_runtime,
        "_ServiceProcess",
        lambda command, *, env, label: launched.append((command, env))
        or _FakeProcess(),
    )
    monkeypatch.setattr(
        managed_runtime, "_get_free_port_local", lambda low, high, **kwargs: 3000
    )
    monkeypatch.setattr(managed_runtime, "_answers_health", lambda port: True)
    monkeypatch.setattr(managed_runtime, "_get_node_ip_local", lambda: "10.0.0.2")
    monkeypatch.setattr(managed_runtime.tempfile, "tempdir", str(tmp_path))
    monkeypatch.setenv("DYN_STALE_SETTING", "remove-me")
    host = FrontendHost()

    base_url = host.start(
        frontend_python="/venvs/vllm/bin/python",
        namespace="nemo-rl-test",
        dynamo_cfg=DynamoCfg(frontend_args=DynamoFrontendArgs(render_workers=3)),
        env={"DYN_NAMESPACE": "nemo-rl-test"},
        ray_address="10.0.0.1:6379",
        chat_backend="vllm",
        serves_chat=serves_chat,
        port_range=(1313, 1400),
    )
    host.publish_chat_capture({"staging_partition": "staging"})

    assert base_url == "http://10.0.0.2:3000/v1"
    ((command, env),) = launched
    assert command[:3] == ["/venvs/vllm/bin/python", "-m", "dynamo.frontend"]
    assert command[command.index("--http-port") + 1] == "3000"
    # NeMo RL's chat engine serves chat calls, as Dynamo's chat processor.
    assert (
        command[command.index("--dyn-chat-processor") + 1]
        == managed_runtime.CHAT_PROCESSOR
    )
    chat_options = ChatProcessorOptions(
        **json.loads(command[command.index("--dyn-chat-processor-config") + 1])
    )
    assert (
        chat_options.chat_backend,
        chat_options.render_workers,
        chat_options.ray_address,
    ) == ("vllm", 3, "10.0.0.1:6379")
    # NeMo-Gym's checkpoint generation cuts are a route on the same port.
    assert (
        command[command.index("--frontend-route-extension") + 1]
        == managed_runtime.CUT_ROUTES
    )
    assert env["DYN_NAMESPACE"] == "nemo-rl-test"
    assert "DYN_STALE_SETTING" not in env
    assert host.returncode() is None
    # Capture is set up after the engines register; the chat engine and the
    # cut route read it from the file on this node the frontend was told about.
    assert env[managed_runtime.CAPTURE_FILE_ENV] == chat_options.capture_file
    assert managed_runtime.read_chat_capture(chat_options.capture_file) == {
        "staging_partition": "staging"
    }
    # Only a run that serves chat names the file an engine's chat settings
    # arrive in before it loads; the frontend starts its render workers on it.
    assert (chat_options.chat_settings_file is not None) is serves_chat
    if chat_options.chat_settings_file is not None:
        assert (
            managed_runtime.read_chat_settings(chat_options.chat_settings_file) is None
        )
        host.publish_chat_settings({"nemo_rl_chat": {"engine_args": {}}})
        assert managed_runtime.read_chat_settings(chat_options.chat_settings_file) == {
            "nemo_rl_chat": {"engine_args": {}}
        }


def test_a_frontend_that_loses_its_port_is_launched_on_another(
    monkeypatch, tmp_path
) -> None:
    launched: list[_FakeProcess] = []
    excluded: list[set[int]] = []
    ports = iter([1320, 1330])

    def launch(command, *, env, label):
        # Dynamo exits when another process took the port it was told to bind.
        port = command[command.index("--http-port") + 1]
        launched.append(_FakeProcess(returncode=1 if port == "1320" else None))
        return launched[-1]

    def free_port(low, high, *, max_retries, excluded_ports):
        excluded.append(set(excluded_ports))
        return next(ports)

    monkeypatch.setattr(managed_runtime, "_ServiceProcess", launch)
    monkeypatch.setattr(managed_runtime, "_get_free_port_local", free_port)
    monkeypatch.setattr(managed_runtime, "_answers_health", lambda port: port == 1330)
    monkeypatch.setattr(managed_runtime, "_get_node_ip_local", lambda: "10.0.0.2")
    monkeypatch.setattr(managed_runtime.tempfile, "tempdir", str(tmp_path))
    host = FrontendHost()

    base_url = host.start(
        frontend_python="/venvs/vllm/bin/python",
        namespace="nemo-rl-test",
        dynamo_cfg=DynamoCfg(),
        env={},
        ray_address="10.0.0.1:6379",
        chat_backend="vllm",
        serves_chat=False,
        port_range=(1313, 1400),
    )

    assert base_url == "http://10.0.0.2:1330/v1"
    # The second pick leaves out the port the first launch lost.
    assert excluded == [set(), {1320}]
    first, second = launched
    assert first.stopped and not second.stopped
    assert host.returncode() is None


def test_shutdown_logs_the_kv_events_the_router_applied(
    monkeypatch, capsys, fake_ray
) -> None:
    runtime = _started(_runtime())
    metrics = (
        "# HELP dynamo_component_kv_cache_events_applied KV events applied\n"
        'dynamo_component_kv_cache_events_applied{event_type="stored",status="ok",worker_id="1"} 40\n'
        'dynamo_component_kv_cache_events_applied{event_type="stored",status="ok",worker_id="2"} 2\n'
        'dynamo_component_kv_cache_events_applied{event_type="stored",status="parent_block_not_found"} 3\n'
        # Every prefix-cache reset applies one; it says nothing about block events.
        'dynamo_component_kv_cache_events_applied{event_type="cleared",status="ok",worker_id="1"} 5\n'
        'dynamo_component_requests_total{status="ok"} 9\n'
        'dynamo_frontend_queued_requests{model="a"} 4\n'
        'dynamo_frontend_queued_requests{model="b"} 3\n'
        'dynamo_frontend_inflight_requests{model="a"} 9\n'
    )

    class _Metrics(_FakeHttpResponse):
        def read(self):
            return metrics.encode()

    urls = []

    def _urlopen(url, timeout):
        urls.append(url)
        if url.startswith("http://10.0.0.3"):
            raise http.client.IncompleteRead(b"dynamo_frontend_queued")
        return _Metrics(None)

    monkeypatch.setattr("urllib.request.urlopen", _urlopen)

    # Calls waiting in a frontend are in no engine's counts. The second frontend
    # cuts its answer off and is left out.
    assert managed_runtime.frontend_load(FRONTEND_URLS) == {
        "dynamo_frontend_queued_requests": {0: [7.0]},
        "dynamo_frontend_inflight_requests": {0: [9.0]},
    }
    runtime.shutdown()

    assert urls == [
        "http://10.0.0.2:3000/metrics",
        "http://10.0.0.3:3000/metrics",
        "http://10.0.0.2:3000/metrics",
    ]
    assert (
        '[Dynamo] router applied KV events: {"ok": 42.0, "parent_block_not_found": 3.0}'
        in capsys.readouterr().out
    )


def _instance(component: str, instance_id: str, namespace: str = "ns") -> dict:
    return {
        "namespace": namespace,
        "component": component,
        "endpoint": "generate",
        "instance_id": instance_id,
    }


_CHAT_OPTIONS = ChatProcessorOptions(
    chat_backend="megatron",
    render_workers=8,
    ray_address="10.0.0.1:6379",
    capture_file="/tmp/capture.pkl",
    chat_settings_file=None,
)


def _argv(cfg: DynamoCfg) -> list[str]:
    return frontend_argv(
        host="0.0.0.0",
        port=1313,
        namespace="ns",
        dynamo_cfg=cfg,
        chat_options=_CHAT_OPTIONS,
    )


def test_frontend_argv_rejects_repeated_options() -> None:
    cfg = DynamoCfg(
        frontend_args=DynamoFrontendArgs(extra_cli_args=["--kv-overlap-score-weight=2"])
    )
    argv = _argv(cfg)
    assert argv[:4] == ["--http-host", "0.0.0.0", "--http-port", "1313"]
    assert "--router-mode" in argv and argv[-1] == "--kv-overlap-score-weight=2"
    cfg = DynamoCfg(
        frontend_args=DynamoFrontendArgs(extra_cli_args=["--router_mode=kv"])
    )
    with pytest.raises(ValueError, match="--router-mode is set by both"):
        _argv(cfg)
    # Spellings that differ only in "_" vs "-" are the same option.
    cfg = DynamoCfg(
        frontend_args=DynamoFrontendArgs(
            extra_cli_args=[
                "--kv-overlap-score-weight=1",
                "--kv_overlap_score_weight=2",
            ]
        )
    )
    with pytest.raises(ValueError, match="--kv-overlap-score-weight is repeated"):
        _argv(cfg)


def test_wait_counts_every_component_then_the_model(monkeypatch, capsys) -> None:
    """Both roles must register and the model must be routable before success."""
    prefill_only = {"instances": [_instance("prefill", "p0")]}
    both = {
        "instances": [
            _instance("prefill", "p0"),
            _instance("backend", "d0"),
            _instance("backend", "d1"),
            # Another namespace's engine does not count.
            _instance("backend", "x", namespace="other"),
        ]
    }
    responses = iter(
        [
            prefill_only,
            {"data": [{"id": "model"}]},
            both,
            {"data": []},
            both,
            {"data": [{"id": "model"}]},
        ]
    )
    urls: list[str] = []

    def fake_urlopen(url, timeout):
        urls.append(url)
        return _FakeHttpResponse(next(responses))

    monkeypatch.setattr(f"{_MODULE}.urllib.request.urlopen", fake_urlopen)
    monkeypatch.setattr(f"{_MODULE}.time.sleep", lambda _: None)
    probes = []

    wait_for_engine_registrations(
        frontend_urls=["http://127.0.0.1:1313/v1/"],
        namespace="ns",
        expected_components={"prefill": 1, "backend": 2},
        model_name="model",
        timeout_s=5,
        check_alive=lambda: probes.append(True),
    )

    assert (
        urls
        == [
            "http://127.0.0.1:1313/health?instances=true",
            "http://127.0.0.1:1313/v1/models",
        ]
        * 3
    )
    assert len(probes) == 3
    # tests/functional/check_dynamo_overlay.sh greps for this line.
    assert re.search(
        r"\[Dynamo\] frontend .* routes to 3 engine\(s\) ", capsys.readouterr().out
    )


def test_wait_fails_at_once_when_an_engine_died(monkeypatch) -> None:
    def dead():
        raise RuntimeError("Megatron engines died: decode-0")

    monkeypatch.setattr(f"{_MODULE}.time.sleep", lambda _: None)
    with pytest.raises(RuntimeError, match="died: decode-0"):
        wait_for_engine_registrations(
            frontend_urls=["http://127.0.0.1:1313/v1"],
            namespace="ns",
            expected_components={"prefill": 1, "backend": 1},
            model_name="model",
            timeout_s=5,
            check_alive=dead,
        )


def test_wait_checks_every_frontend_in_turn(monkeypatch) -> None:
    """Each frontend has its own router, so each must see the whole fleet."""
    fleet = {"instances": [_instance("prefill", "p0"), _instance("backend", "d0")]}
    seen = {
        "http://10.0.0.2:1313": iter([fleet]),
        # The second frontend's watcher lags: it lists the decode engine late.
        "http://10.0.0.3:1313": iter(
            [{"instances": [_instance("prefill", "p0")]}, fleet]
        ),
    }
    urls: list[str] = []

    def fake_urlopen(url, timeout):
        urls.append(url)
        root = url.split("/health")[0].split("/v1")[0]
        if "/health" in url:
            return _FakeHttpResponse(next(seen[root]))
        return _FakeHttpResponse({"data": [{"id": "model"}]})

    monkeypatch.setattr(f"{_MODULE}.urllib.request.urlopen", fake_urlopen)
    monkeypatch.setattr(f"{_MODULE}.time.sleep", lambda _: None)

    wait_for_engine_registrations(
        frontend_urls=["http://10.0.0.2:1313/v1", "http://10.0.0.3:1313/v1"],
        namespace="ns",
        expected_components={"prefill": 1, "backend": 1},
        model_name="model",
        timeout_s=5,
        check_alive=lambda: None,
    )

    assert [url.split("/")[2] for url in urls if "/health" in url] == [
        "10.0.0.2:1313",
        "10.0.0.3:1313",
        "10.0.0.3:1313",
    ]


def test_wait_times_out_naming_what_is_missing(monkeypatch) -> None:
    health = {"instances": [_instance("prefill", "p0")]}
    monkeypatch.setattr(
        f"{_MODULE}.urllib.request.urlopen",
        lambda url, timeout: _FakeHttpResponse(
            health if "health" in url else {"data": []}
        ),
    )
    monkeypatch.setattr(f"{_MODULE}.time.sleep", lambda _: None)
    clock = iter([0.0, 0.0, 10.0])
    monkeypatch.setattr(f"{_MODULE}.time.monotonic", lambda: next(clock))
    with pytest.raises(
        RuntimeError, match=r"registered=\{'prefill': 1, 'backend': 0\}"
    ):
        wait_for_engine_registrations(
            frontend_urls=["http://127.0.0.1:1313/v1"],
            namespace="ns",
            expected_components={"prefill": 1, "backend": 1},
            model_name="model",
            timeout_s=5,
            check_alive=lambda: None,
        )


@pytest.mark.parametrize(
    ("expected_engines", "components"),
    [
        # vLLM: one count, every engine under the backend component.
        pytest.param(2, {"backend": 2}, id="engine_count"),
        # Megatron prefill/decode: a count per component.
        pytest.param(
            {"prefill": 1, "backend": 1}, {"prefill": 1, "backend": 1}, id="per_role"
        ),
    ],
)
def test_runtime_wait_takes_a_count_or_one_per_component(
    monkeypatch, expected_engines, components
) -> None:
    runtime = _runtime()
    runtime._frontend_urls = ["http://10.0.0.2:1313/v1", "http://10.0.0.3:1313/v1"]
    runtime._namespace = "ns"
    monkeypatch.setattr(runtime, "_assert_services_alive", lambda: None)
    waits = []
    monkeypatch.setattr(
        managed_runtime,
        "wait_for_engine_registrations",
        lambda **kwargs: waits.append(kwargs),
    )
    probes = []

    runtime.wait_for_engines(expected_engines, check_engines=lambda: probes.append(1))

    (wait,) = waits
    wait.pop("check_alive")()
    assert probes == [1]
    assert wait == {
        "frontend_urls": ["http://10.0.0.2:1313/v1", "http://10.0.0.3:1313/v1"],
        "namespace": "ns",
        "expected_components": components,
        "model_name": "model",
        "timeout_s": 5,
    }


def test_runtime_wait_checks_its_own_processes(monkeypatch) -> None:
    runtime = _runtime()
    runtime._frontend_urls = ["http://10.0.0.2:1313/v1"]
    runtime._namespace = "ns"
    # No service process was started: the probe says so before any HTTP call.
    monkeypatch.setattr(
        f"{_MODULE}.urllib.request.urlopen",
        lambda url, timeout: pytest.fail("no HTTP before the liveness probe"),
    )
    with pytest.raises(RuntimeError, match="etcd is not alive"):
        runtime.wait_for_engines({"prefill": 1}, check_engines=lambda: None)
