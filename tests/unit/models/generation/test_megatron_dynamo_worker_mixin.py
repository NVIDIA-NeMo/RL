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
import builtins
import dataclasses
import inspect
import sys
import threading
import types
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch

from nemo_rl.models.generation.megatron import dynamo_worker_mixin, megatron_worker
from nemo_rl.models.generation.megatron.dynamo_worker_mixin import (
    MegatronDynamoGenerationMixin,
    require_megatron_dynamo_integration,
)
from nemo_rl.models.generation.megatron.megatron_worker import MegatronGenerationMixin


@dataclasses.dataclass
class _WorkerConfig:
    """Stands in for Dynamo's ``WorkerConfig`` dataclass."""

    role: str
    model_name: str | None
    configure_logging: bool = True


pytestmark = pytest.mark.mcore


class _Worker(MegatronDynamoGenerationMixin, MegatronGenerationMixin):
    """MegatronPolicyWorkerImpl's generation bases, in the order it composes them."""


def _bare_worker(role, cls=_Worker):
    worker = object.__new__(cls)
    worker.cfg = {"generation": {}}
    if role is not None:
        worker.cfg["generation"]["_disaggregation_role"] = role
    return worker


@pytest.fixture
def engine_modules(monkeypatch):
    """Fake the plain and the Dynamo handoff engine classes the hooks pick between."""
    plain = MagicMock(name="DynamicInferenceEngine")
    handoff = MagicMock(name="DynamoDynamicInferenceEngine")
    monkeypatch.setattr(
        "megatron.core.inference.engines.dynamic_engine.DynamicInferenceEngine", plain
    )
    for name in (
        "megatron.inference",
        "megatron.inference.integrations",
        "megatron.inference.integrations.dynamo",
    ):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    module = types.ModuleType("megatron.inference.integrations.dynamo.dynamic_engine")
    module.DynamoDynamicInferenceEngine = handoff
    monkeypatch.setitem(
        sys.modules, "megatron.inference.integrations.dynamo.dynamic_engine", module
    )
    monkeypatch.setattr(dynamo_worker_mixin, "_get_node_ip_local", lambda: "10.0.0.5")
    return plain, handoff


def test_plain_worker_builds_the_plain_engine(engine_modules):
    plain, handoff = engine_modules
    worker = _bare_worker(role=None, cls=MegatronGenerationMixin)
    controller, context = MagicMock(), MagicMock()

    assert worker._inference_config_overrides() == {}
    assert worker._coordinator_kwargs() == {}
    assert worker._build_dynamic_inference_engine(controller, context) is (
        plain.return_value
    )
    plain.assert_called_once_with(controller, context)
    handoff.assert_not_called()


# Every override of a MegatronGenerationMixin method on the Dynamo mixin. Each
# must fall back to the plain behaviour when the worker has no role, since every
# Megatron worker (training included) carries the mixin. An override added
# without that fallback fails test_every_override_of_the_plain_mixin_is_role_guarded
# until it is listed here and covered by test_no_role_hooks_behave_like_the_plain_worker.
_ROLE_GUARDED = {
    "_init_inference_engine_state",
    "_check_generation_requirements",
    "_inference_config_overrides",
    "_build_dynamic_inference_engine",
    "_coordinator_kwargs",
    "_setup_openai_api_server",
    "setup_token_capture",
}


def test_every_override_of_the_plain_mixin_is_role_guarded():
    overrides = {
        name
        for name, value in vars(MegatronDynamoGenerationMixin).items()
        if callable(value) and hasattr(MegatronGenerationMixin, name)
    }
    assert overrides == _ROLE_GUARDED


def test_no_role_hooks_behave_like_the_plain_worker(engine_modules, monkeypatch):
    """A worker without a role (training, plain inference) gets the plain hooks."""
    plain, handoff = engine_modules
    checks = []
    monkeypatch.setattr(
        dynamo_worker_mixin,
        "require_megatron_dynamo_integration",
        lambda: checks.append("checked"),
    )
    worker = _bare_worker(role=None)
    controller, context = MagicMock(), MagicMock()

    assert worker._disaggregation_role is None
    worker._check_generation_requirements(worker.cfg)
    assert checks == []
    assert worker._inference_config_overrides() == {}
    assert worker._coordinator_kwargs() == {}
    assert worker._build_dynamic_inference_engine(controller, context) is (
        plain.return_value
    )
    handoff.assert_not_called()
    worker._init_inference_engine_state()
    assert not hasattr(worker, "_dynamo_endpoint_future")
    monkeypatch.setattr(
        MegatronGenerationMixin, "_setup_openai_api_server", lambda self: "plain"
    )
    assert worker._setup_openai_api_server() == "plain"
    monkeypatch.setattr(
        MegatronGenerationMixin,
        "setup_token_capture",
        lambda self, dp_cfg, staging_partition, *, capture_media=False: (
            staging_partition,
            capture_media,
        ),
    )
    assert worker.setup_token_capture({}, "staging", capture_media=True) == (
        "staging",
        True,
    )


_NO_GENERATION = {
    "absent": {},
    "null": {"generation": None},
    "empty": {"generation": {}},
    "no_role": {"generation": {"backend": "megatron", "dynamo": False}},
}


@pytest.mark.parametrize("cfg", list(_NO_GENERATION.values()), ids=list(_NO_GENERATION))
def test_a_training_only_worker_has_no_role_and_imports_no_integration(
    engine_modules, monkeypatch, cfg
):
    """SFT/DPO workers carry no generation config: the hooks must not trip on it."""
    plain, handoff = engine_modules
    imported = []
    real_import = builtins.__import__

    def watch(name, *args, **kwargs):
        if name.startswith("megatron.inference"):
            imported.append(name)
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr("builtins.__import__", watch)
    worker = object.__new__(_Worker)
    worker.cfg = dict(cfg)

    assert worker._disaggregation_role is None
    worker._check_generation_requirements(dict(cfg))
    assert worker._inference_config_overrides() == {}
    assert worker._coordinator_kwargs() == {}
    assert worker._build_dynamic_inference_engine(MagicMock(), MagicMock()) is (
        plain.return_value
    )
    handoff.assert_not_called()
    assert imported == []


@pytest.mark.parametrize("role", ["prefill", "decode"])
def test_an_engine_role_runs_the_early_megatron_lm_check(monkeypatch, role):
    checks = []
    monkeypatch.setattr(
        dynamo_worker_mixin,
        "require_megatron_dynamo_integration",
        lambda: checks.append("checked"),
    )
    # The hook reads the constructor's config: self.cfg is not set yet.
    worker = object.__new__(_Worker)
    worker._check_generation_requirements(
        {"generation": {"_disaggregation_role": role}}
    )
    assert checks == ["checked"]


def test_an_unknown_engine_role_is_refused():
    worker = _bare_worker(role="aggregated")
    with pytest.raises(ValueError, match="must be 'prefill' or 'decode'"):
        worker._disaggregation_role
    with pytest.raises(ValueError, match="must be 'prefill' or 'decode'"):
        worker._check_generation_requirements(worker.cfg)


def _policy_worker_module():
    """``megatron_policy_worker``, which needs Megatron-Bridge (CI, not macOS)."""
    pytest.importorskip("megatron.bridge")
    from nemo_rl.models.policy.workers import megatron_policy_worker

    return megatron_policy_worker


def test_the_policy_worker_carries_the_dynamo_hooks_ahead_of_the_plain_ones():
    module = _policy_worker_module()
    mro = module.MegatronPolicyWorkerImpl.__mro__
    assert mro.index(MegatronDynamoGenerationMixin) < mro.index(MegatronGenerationMixin)
    assert not hasattr(module, "MegatronDynamoPolicyWorker")


def test_the_early_check_runs_before_the_worker_loads_anything(monkeypatch):
    """The first thing the constructor does, with the constructor's config."""
    module = _policy_worker_module()

    class Stop(Exception):
        pass

    seen = []

    class ExtensionWorker(module.MegatronPolicyWorkerImpl):
        def _check_generation_requirements(self, config):
            seen.append(config)
            raise Stop

    def must_not_run(*args, **kwargs):
        raise AssertionError("the worker started loading before the check")

    monkeypatch.setattr(module, "maybe_enable_msc", must_not_run)
    config = {"generation": {"_disaggregation_role": "decode"}}
    with pytest.raises(Stop):
        ExtensionWorker(config, None, worker_sharding_annotations=None)
    assert seen == [config]


@pytest.mark.parametrize("role", ["prefill", "decode"])
def test_dynamo_worker_builds_the_handoff_engine(engine_modules, role):
    plain, handoff = engine_modules
    worker = _bare_worker(role=role)
    controller, context = MagicMock(), MagicMock()

    assert worker._disaggregation_role == role
    # The peer role lives in other processes: NIXL carries the handoff and the
    # coordinator must listen on a routable address. The role reaches
    # Megatron-LM, which drops the Mamba prefix cache for decode.
    assert worker._inference_config_overrides() == {
        "kv_transport_backend": "nixl",
        "disaggregation_role": role,
        "reserve_recurrent_state_dummy_slot": True,
    }
    assert worker._coordinator_kwargs() == {"hostname": "10.0.0.5"}

    engine = worker._build_dynamic_inference_engine(controller, context)

    assert engine is handoff.return_value
    handoff.assert_called_once_with(controller, context)
    engine.setup_kv_transfer.assert_called_once_with(
        role=role, require_handoff_claim=True
    )
    plain.assert_not_called()


@pytest.mark.parametrize("role", ["prefill", "decode"])
def test_dummy_slot_override_matches_the_handoff_engine(role):
    """MCore's engine_factory takes this flag from the engine class; the
    override hard-codes it, so check the two still agree."""
    from megatron.inference.integrations.dynamo.dynamic_engine import (
        DynamoDynamicInferenceEngine,
    )

    overrides = _bare_worker(role)._inference_config_overrides()
    assert (
        overrides["reserve_recurrent_state_dummy_slot"]
        == DynamoDynamicInferenceEngine.requires_recurrent_state_dummy_slot
    )


def test_engine_state_reset_clears_the_event_reporter_and_endpoint():
    worker = _bare_worker(role="prefill")
    worker._dynamo_event_reporter = MagicMock()
    worker._dynamo_endpoint_future = MagicMock()
    worker._dynamo_endpoint_metadata = {"event_port": 1}

    worker._init_inference_engine_state()

    assert worker._dynamo_event_reporter is None
    assert worker._dynamo_endpoint_future is None
    assert worker._dynamo_endpoint_metadata is None
    assert worker.dynamic_inference_engine is None
    assert worker.coordinator_addr is None


def test_attach_dynamo_events_needs_a_built_engine():
    worker = _bare_worker(role="prefill")
    worker._init_inference_engine_state()
    worker._inference_engine_initialized = False

    with pytest.raises(RuntimeError, match="engine to be built"):
        worker.attach_dynamo_events(parent_event_address="tcp://10.0.0.5:4001")


# ---------------------------------------------------------------------------
# Rank zero hosts Megatron-LM's Dynamo adapter in-process
# ---------------------------------------------------------------------------


class _LoopThread:
    """A running asyncio loop on a thread, standing in for the worker's inference loop."""

    def __init__(self) -> None:
        self.loop = asyncio.new_event_loop()
        self._thread = threading.Thread(target=self.loop.run_forever, daemon=True)
        self._thread.start()

    def close(self) -> None:
        async def _drain() -> None:
            # Run every cancelled or still-running task to completion, so none is
            # garbage-collected pending (and logged) during a later test.
            tasks = [t for t in asyncio.all_tasks() if t is not asyncio.current_task()]
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)

        asyncio.run_coroutine_threadsafe(_drain(), self.loop).result(timeout=5)
        self.loop.call_soon_threadsafe(self.loop.stop)
        self._thread.join(timeout=5)
        self.loop.close()


@pytest.fixture
def dynamo_endpoint_env(monkeypatch):
    """Fake ai-dynamo and Megatron-LM Dynamo modules, plus a bare rank-zero worker.

    Yields a namespace with the worker, the fakes' call records, and a knob that
    makes the fake ``Worker.run`` return (``finish``) or raise (``fail``).
    """
    records = SimpleNamespace(
        configs=[],
        engines=[],
        workers=[],
        fetched=[],
        run_started=None,
        reporters=[],
    )
    control = SimpleNamespace(finish=None, fail=None)

    class Config:
        def __init__(self, **kwargs):
            self.__dict__.update(kwargs)
            records.configs.append(self)

    class NemoRLMegatronLLMEngine:
        """NeMo RL's subclass of Megatron-LM's adapter, which the worker hosts."""

        def __init__(self, config, registration_model, *, host):
            self.config = config
            self.registration_model = registration_model
            self.host = host
            records.engines.append(self)

        @staticmethod
        def worker_config(config, registration_model=None):
            return _WorkerConfig(config.role, registration_model)

    class Worker:
        def __init__(self, engine, config):
            self.engine = engine
            self.config = config
            records.workers.append(self)

        async def run(self):
            records.run_started = asyncio.get_running_loop()
            while control.finish is None and control.fail is None:
                await asyncio.sleep(0.01)
            if control.fail is not None:
                raise control.fail
            return None

    async def fetch_model(model, ignore_weights=False):
        records.fetched.append((model, ignore_weights))
        return f"/snapshots/{model.replace('/', '--')}"

    class EngineEventReporter:
        def __init__(self, engine, parent_address):
            self.parent_address = parent_address
            self.events = []
            self.started_on = None
            self.stopped = False
            records.reporters.append(self)

        def start(self):
            self.started_on = asyncio.get_running_loop()

        def stop(self):
            self.stopped = True

        def observe(self, kind, payload):
            self.events.append((kind, payload))

    class InferenceEngineEndpoint:
        def __init__(self, address):
            self.address = address

        @classmethod
        def from_engine(cls, address, engine, logical_data_parallel_size):
            assert logical_data_parallel_size == 1
            return cls(address)

        def to_dict(self):
            return {"coordinator_address": self.address}

    def module(name, **attrs):
        mod = types.ModuleType(name)
        mod.__dict__.update(attrs)
        monkeypatch.setitem(sys.modules, name, mod)
        return mod

    module("dynamo")
    module("dynamo.common")
    module("dynamo.common.backend", Worker=Worker)
    module("dynamo.common.model_fetch", fetch_model=fetch_model)
    module("megatron.inference.integrations")
    module("megatron.inference.integrations.dynamo")
    module("megatron.inference.integrations.dynamo.args", Config=Config)
    module(
        "nemo_rl.models.generation.dynamo.megatron.adapter",
        NemoRLMegatronLLMEngine=NemoRLMegatronLLMEngine,
    )
    module(
        "megatron.inference.integrations.dynamo.telemetry",
        EngineEventReporter=EngineEventReporter,
    )
    module(
        "megatron.core.inference.engine_endpoint",
        InferenceEngineEndpoint=InferenceEngineEndpoint,
    )
    ports = iter(range(4000, 4100))

    def free_port(low, high, *, max_retries=None, excluded_ports=()):
        while True:
            port = next(ports)
            if port not in excluded_ports:
                return port

    worker_module = "nemo_rl.models.generation.megatron.dynamo_worker_mixin"
    monkeypatch.setattr(f"{worker_module}._get_node_ip_local", lambda: "10.0.0.5")
    monkeypatch.setattr(f"{worker_module}._get_free_port_local", free_port)
    # start_dynamo_endpoint writes the manager env and DYN_SYSTEM_PORT into
    # os.environ; setenv records each key so teardown restores (or removes) it.
    for key in ("DYN_SYSTEM_PORT", "ETCD_ENDPOINTS", "DYN_NAMESPACE"):
        monkeypatch.setenv(key, "")
        monkeypatch.delenv(key)
    monkeypatch.setattr(torch.distributed, "get_rank", lambda: 0)

    loop_thread = _LoopThread()
    # A rank-zero worker whose engine the first refit already built.
    worker = object.__new__(_Worker)
    worker.rank = 0
    worker.cfg = {"generation": {"_disaggregation_role": "prefill"}}
    worker._inference_engine_initialized = True
    worker._dynamo_endpoint_future = None
    worker._dynamo_endpoint_metadata = None
    worker._dynamo_event_reporter = None
    worker.coordinator_addr = "tcp://10.0.0.5:6000"
    worker.dynamic_inference_engine = MagicMock()
    worker._inference_loop = loop_thread.loop
    yield SimpleNamespace(worker=worker, records=records, control=control)
    if worker._dynamo_endpoint_future is not None:
        worker._dynamo_endpoint_future.cancel()
    loop_thread.close()


def _start(env, role="prefill", **overrides):
    env.worker.cfg["generation"]["_disaggregation_role"] = role
    kwargs = dict(
        namespace="ns",
        manager_env={"ETCD_ENDPOINTS": "http://etcd:2379", "DYN_NAMESPACE": "ns"},
        model_name="Qwen/Qwen3-0.6B",
        served_model_name="Qwen/Qwen3-0.6B",
        endpoint_types=["completions"],
        engine_start_timeout_s=600.0,
        excluded_ports=[4000],
    )
    kwargs.update(overrides)
    return env.worker.start_dynamo_endpoint(**kwargs)


def _wait_until(predicate, timeout=5.0):
    import time

    deadline = time.monotonic() + timeout
    while not predicate():
        assert time.monotonic() < deadline, "timed out"
        time.sleep(0.01)


@pytest.mark.parametrize("role", ["prefill", "decode"])
def test_start_dynamo_endpoint_hosts_the_adapter_on_the_inference_loop(
    dynamo_endpoint_env, role
):
    env = dynamo_endpoint_env
    metadata = _start(env, role=role)

    # Ports skip what earlier engines on the node took; the event address is
    # what every rank's reporter connects to.
    assert metadata["node_ip"] == "10.0.0.5"
    assert metadata["event_port"] == 4001 and metadata["system_port"] == 4002
    assert metadata["parent_event_address"] == "tcp://10.0.0.5:4001"
    import os

    assert os.environ["DYN_SYSTEM_PORT"] == "4002"
    assert os.environ["ETCD_ENDPOINTS"] == "http://etcd:2379"

    # The adapter is Megatron-LM's own, in external mode: it starts no engine.
    _wait_until(lambda: env.records.run_started is not None)
    (config,) = env.records.configs
    assert config.engine_launch_mode == "external"
    assert config.role == role
    assert config.component == ("prefill" if role == "prefill" else "backend")
    assert config.endpoint == "generate" and config.endpoint_types == "completions"
    assert (config.parent_event_host, config.parent_event_port) == ("10.0.0.5", 4001)
    assert config.coordinator_host == "10.0.0.5"
    assert config.engine_start_timeout == 600.0
    assert config.namespace == "ns" and config.discovery_backend == "etcd"
    if role == "decode":
        assert config.handoff_owner == metadata["handoff_owner"]
        assert len(config.handoff_owner) == 32
    else:
        assert config.handoff_owner is None and metadata["handoff_owner"] is None
    # It runs on the inference loop, the loop the engine itself will use.
    assert env.records.run_started is env.worker._inference_loop
    assert not env.worker._dynamo_endpoint_future.done()

    # A repeat start hands back the same endpoint and launches no second adapter.
    assert _start(env, role=role, excluded_ports=[]) == metadata
    assert len(env.records.configs) == 1


@pytest.mark.parametrize(
    ("model_name", "fetched", "registered"),
    [
        # A hub id registers as a metadata-only snapshot, never a second copy.
        pytest.param(
            "Qwen/Qwen3-0.6B",
            [("Qwen/Qwen3-0.6B", True)],
            "/snapshots/Qwen--Qwen3-0.6B",
            id="hub_id",
        ),
        pytest.param("{tmp_path}", [], "{tmp_path}", id="local_path"),
    ],
)
def test_dynamo_endpoint_registers_the_model_with_the_adapter(
    dynamo_endpoint_env, tmp_path, model_name, fetched, registered
):
    env = dynamo_endpoint_env
    local = str(tmp_path.resolve())
    _start(env, model_name=model_name.format(tmp_path=local))
    _wait_until(lambda: env.records.workers)

    assert env.records.fetched == fetched
    (engine,) = env.records.engines
    assert engine.registration_model == registered.format(tmp_path=local)
    # NeMo-Gym's calls are staged on this rank, so the adapter calls back here.
    assert engine.host is env.worker
    (dynamo_worker,) = env.records.workers
    assert dynamo_worker.engine is engine
    # Dynamo leaves NeMo RL's logging alone.
    assert dynamo_worker.config == _WorkerConfig(
        "prefill", engine.registration_model, configure_logging=False
    )


def test_a_failed_endpoint_reports_its_error_and_refuses_a_restart(
    dynamo_endpoint_env,
):
    env = dynamo_endpoint_env
    metadata = _start(env)
    _wait_until(lambda: env.records.run_started is not None)
    assert env.worker.dynamo_endpoint_error() is None
    # A repeat start while it serves hands back the same endpoint.
    assert _start(env, excluded_ports=[]) == metadata

    env.control.fail = ConnectionError("etcd unreachable")
    _wait_until(env.worker._dynamo_endpoint_future.done)

    assert env.worker.dynamo_endpoint_error() == repr(env.control.fail)
    with pytest.raises(RuntimeError, match="etcd unreachable"):
        _start(env, excluded_ports=[])
    assert len(env.records.configs) == 1


def test_an_endpoint_that_returned_reports_exited(dynamo_endpoint_env):
    env = dynamo_endpoint_env
    _start(env)
    env.control.finish = True
    _wait_until(env.worker._dynamo_endpoint_future.done)

    assert env.worker.dynamo_endpoint_error() == "exited"
    with pytest.raises(RuntimeError, match=r"\(exited\)"):
        _start(env, excluded_ports=[])


def test_dynamo_endpoint_and_events_need_a_built_engine(dynamo_endpoint_env):
    env = dynamo_endpoint_env
    env.worker._inference_engine_initialized = False
    match = "needs the inference engine"
    with pytest.raises(RuntimeError, match=match):
        _start(env)
    with pytest.raises(RuntimeError, match=match):
        env.worker.attach_dynamo_events(parent_event_address="tcp://10.0.0.5:4001")
    assert env.records.configs == [] and env.records.reporters == []


def test_attach_dynamo_events_reports_ready_to_the_adapter_once(dynamo_endpoint_env):
    """Once the engine runs, rank zero tells the adapter where its coordinator is."""
    env = dynamo_endpoint_env
    metadata = _start(env)
    address = metadata["parent_event_address"]

    assert env.worker.attach_dynamo_events(parent_event_address=address) is None

    (reporter,) = env.records.reporters
    assert reporter.parent_address == address
    # Started on the inference loop, where the engine fires its callbacks.
    assert reporter.started_on is env.worker._inference_loop
    assert reporter.events == [
        ("ready", {"coordinator_address": "tcp://10.0.0.5:6000"})
    ]
    env.worker.dynamic_inference_engine.set_progress_callback.assert_called_once()
    # A second attach (a later refit, or the controller's copy) changes nothing.
    env.worker.attach_dynamo_events(parent_event_address=address)
    assert len(env.records.reporters) == 1 and len(reporter.events) == 1


def test_dynamo_worker_requires_the_megatron_dynamo_integration(monkeypatch):
    module = "megatron.inference.integrations.dynamo.dynamic_engine"
    monkeypatch.setitem(sys.modules, module, types.ModuleType(module))

    @dataclasses.dataclass
    class RoleInferenceConfig:
        disaggregation_role: str | None = None

    # Stand-in, so the passing half does not depend on the installed Megatron-LM.
    monkeypatch.setattr(
        "megatron.core.inference.config.InferenceConfig", RoleInferenceConfig
    )
    require_megatron_dynamo_integration()

    # None in sys.modules makes the import raise ImportError.
    monkeypatch.setitem(sys.modules, module, None)
    with pytest.raises(RuntimeError, match="megatron.inference.integrations.dynamo"):
        require_megatron_dynamo_integration()


def test_dynamo_worker_requires_an_inference_config_with_the_role(monkeypatch):
    """An older Megatron-LM fails at the early check, not at the first refit."""
    module = "megatron.inference.integrations.dynamo.dynamic_engine"
    monkeypatch.setitem(sys.modules, module, types.ModuleType(module))

    @dataclasses.dataclass
    class OldInferenceConfig:
        kv_transport_backend: str = "nixl"

    monkeypatch.setattr(
        "megatron.core.inference.config.InferenceConfig", OldInferenceConfig
    )
    with pytest.raises(RuntimeError, match="InferenceConfig has disaggregation_role"):
        require_megatron_dynamo_integration()


@pytest.mark.parametrize("role", ["prefill", "decode"])
def test_inference_config_accepts_every_dynamo_override(role):
    """The installed Megatron-LM takes every key the role hooks add."""
    from megatron.core.inference.config import InferenceConfig

    fields = {field.name for field in dataclasses.fields(InferenceConfig)}
    overrides = _bare_worker(role=role)._inference_config_overrides()
    assert set(overrides) <= fields


# ---------------------------------------------------------------------------
# The hooks at their real call sites in MegatronGenerationMixin
# ---------------------------------------------------------------------------


class _Stop(Exception):
    pass


_MCORE_GENERATION_CONFIG = {
    "buffer_size_gb": 1,
    "num_cuda_graphs": 1,
    "block_size_tokens": 16,
    "enable_chunked_prefill": False,
    "use_cuda_graphs_for_non_decode_steps": False,
    "max_tokens": 16,
    "max_model_len": 64,
    "kv_cache_management_mode": "persist",
    "materialize_only_last_token_logits": True,
    "num_speculative_tokens": 0,
    "enable_prefix_caching": False,
    "logprobs_mode": "processed_logprobs",
}

# (worker class, role): the plain mixin, the composite with no role (every
# Megatron worker now), and the composite as a prefill or decode engine.
_HOSTS = [
    pytest.param(MegatronGenerationMixin, None, id="plain_mixin"),
    pytest.param(_Worker, None, id="no_role"),
    pytest.param(_Worker, "prefill", id="prefill"),
    pytest.param(_Worker, "decode", id="decode"),
]


def _engine_ready_worker(monkeypatch, cls, role):
    """A worker whose _initialize_inference_engine runs to InferenceConfig on CPU."""
    monkeypatch.setattr(
        "megatron.core.utils.get_attr_wrapped_model", lambda *_a, **_k: None
    )
    monkeypatch.setattr(
        megatron_worker,
        "MambaInferenceStateConfig",
        SimpleNamespace(from_model=lambda _model: None),
    )
    monkeypatch.setattr(cls, "_gen_model", lambda self: SimpleNamespace(config=None))
    monkeypatch.setattr(cls, "_get_megatron_inference_wrapper_cls", lambda self: None)
    monkeypatch.setattr(
        cls,
        "_inference_model_and_media_parts",
        lambda self, _cls: (
            SimpleNamespace(
                config=SimpleNamespace(
                    params_dtype=torch.bfloat16,
                    inference_flashinfer_mxfp8_token_capacity=None,
                )
            ),
            None,
        ),
    )
    worker = _bare_worker(role, cls=cls)
    worker._inference_engine_initialized = False
    worker._router_replay_enabled = False
    return worker


def _expected_overrides(role):
    if role is None:
        return {}
    return {
        "kv_transport_backend": "nixl",
        "disaggregation_role": role,
        "reserve_recurrent_state_dummy_slot": True,
    }


@pytest.mark.parametrize(("cls", "role"), _HOSTS)
def test_role_overrides_reach_the_inference_config(monkeypatch, cls, role):
    seen = {}

    def record(**kwargs):
        seen.update(kwargs)
        raise _Stop

    monkeypatch.setattr(megatron_worker, "InferenceConfig", record)
    worker = _engine_ready_worker(monkeypatch, cls, role)

    with pytest.raises(_Stop):
        worker._initialize_inference_engine(dict(_MCORE_GENERATION_CONFIG))

    expected = _expected_overrides(role)
    assert {key: seen[key] for key in expected} == expected
    if role is None:
        assert "disaggregation_role" not in seen


@pytest.mark.parametrize(("cls", "role"), _HOSTS)
def test_the_installed_inference_config_takes_the_role_kwargs(monkeypatch, cls, role):
    """The real InferenceConfig is built; the call stops at the context after it."""
    monkeypatch.setattr(
        "megatron.core.inference.contexts.dynamic_context.DynamicInferenceContext",
        lambda *_a, **_k: (_ for _ in ()).throw(_Stop()),
    )
    worker = _engine_ready_worker(monkeypatch, cls, role)
    with pytest.raises(_Stop):
        worker._initialize_inference_engine(dict(_MCORE_GENERATION_CONFIG))


@pytest.mark.parametrize(("cls", "role"), _HOSTS)
def test_engine_build_goes_through_the_role_hook(
    monkeypatch, engine_modules, cls, role
):
    plain, handoff = engine_modules
    monkeypatch.setattr(megatron_worker, "InferenceConfig", lambda **kwargs: kwargs)
    for path, fake in (
        (
            "megatron.core.inference.contexts.dynamic_context.DynamicInferenceContext",
            lambda *_a: SimpleNamespace(max_requests=1),
        ),
        (
            "megatron.core.inference.model_inference_wrappers.gpt.gpt_inference_wrapper.GPTInferenceWrapper",
            lambda *_a: "wrapped",
        ),
        (
            "megatron.core.inference.text_generation_controllers.text_generation_controller.TextGenerationController",
            lambda **_k: "controller",
        ),
    ):
        monkeypatch.setattr(path, fake)
    worker = _engine_ready_worker(monkeypatch, cls, role)
    worker.rank = 0
    worker.megatron_tokenizer = None

    worker._initialize_inference_engine(dict(_MCORE_GENERATION_CONFIG))

    if role is None:
        assert worker.dynamic_inference_engine is plain.return_value
        handoff.assert_not_called()
    else:
        assert worker.dynamic_inference_engine is handoff.return_value
        handoff.return_value.setup_kv_transfer.assert_called_once_with(
            role=role, require_handoff_claim=True
        )
        plain.assert_not_called()


@pytest.mark.parametrize(("cls", "role"), _HOSTS)
def test_coordinator_launch_gets_the_role_kwargs(monkeypatch, cls, role):
    monkeypatch.setattr(dynamo_worker_mixin, "_get_node_ip_local", lambda: "10.0.0.5")
    # Not rank zero, so no inference client is started.
    monkeypatch.setattr(torch.distributed, "get_rank", lambda *a, **k: 1)
    calls = []

    async def start_listening(**kwargs):
        calls.append(kwargs)
        return "tcp://coordinator"

    worker = _bare_worker(role, cls=cls)
    worker.dynamic_inference_engine = SimpleNamespace(
        start_listening_to_data_parallel_coordinator=start_listening
    )

    asyncio.run(worker._start_inference_coordinator())

    expected = {} if role is None else {"hostname": "10.0.0.5"}
    assert calls == [
        {
            "inference_coordinator_port": None,
            "launch_inference_coordinator": True,
            **expected,
        }
    ]


def test_installed_megatron_lm_serves_the_dynamo_worker_hooks():
    """The real Megatron-LM classes the hooks call take the arguments they pass."""
    from megatron.core.inference.engines.dynamic_engine import DynamicInferenceEngine

    require_megatron_dynamo_integration()
    from megatron.inference.integrations.dynamo.dynamic_engine import (
        DynamoDynamicInferenceEngine,
    )

    setup = inspect.signature(DynamoDynamicInferenceEngine.setup_kv_transfer)
    assert {"role", "require_handoff_claim"} <= set(setup.parameters)
    listen = inspect.signature(
        DynamicInferenceEngine.start_listening_to_data_parallel_coordinator
    )
    assert "hostname" in listen.parameters


def test_attach_dynamo_events_retries_until_ready_and_pins_the_address(
    dynamo_endpoint_env,
):
    """A failed "ready" leaves nothing attached; a re-attach elsewhere is refused."""
    env = dynamo_endpoint_env
    address = _start(env)["parent_event_address"]

    # The coordinator is not listening yet, so "ready" cannot be sent.
    env.worker.coordinator_addr = None
    with pytest.raises(RuntimeError, match="not listening"):
        env.worker.attach_dynamo_events(parent_event_address=address)
    assert env.worker._dynamo_event_reporter is None
    assert env.records.reporters[0].stopped

    env.worker.coordinator_addr = "tcp://10.0.0.5:6000"
    env.worker.attach_dynamo_events(parent_event_address=address)
    assert env.worker._dynamo_event_reporter is env.records.reporters[1]
    assert [kind for kind, _ in env.records.reporters[1].events] == ["ready"]

    env.worker.attach_dynamo_events(parent_event_address=address)
    assert len(env.records.reporters) == 2
    with pytest.raises(ValueError, match="tcp://10.0.0.5:9999"):
        env.worker.attach_dynamo_events(parent_event_address="tcp://10.0.0.5:9999")


def test_attach_dynamo_events_on_a_non_leader_rank_sends_no_ready(
    dynamo_endpoint_env, monkeypatch
):
    """Only rank zero reports "ready"; other ranks attach without a coordinator."""
    env = dynamo_endpoint_env
    monkeypatch.setattr(torch.distributed, "get_rank", lambda: 1)
    env.worker.coordinator_addr = None

    env.worker.attach_dynamo_events(parent_event_address="tcp://10.0.0.5:4001")

    (reporter,) = env.records.reporters
    assert reporter.events == []
    assert env.worker._dynamo_event_reporter is reporter


# ---------------------------------------------------------------------------
# NeMo-Gym goes through the frontend; rank zero stages captured calls
# ---------------------------------------------------------------------------


def test_no_engine_serves_http_behind_dynamo():
    # The base class would start Megatron-LM's server on the coordinator.
    assert _bare_worker(role="decode")._setup_openai_api_server() is None


def test_dynamo_chat_spec_is_the_same_on_every_role():
    from nemo_rl.models.generation.dynamo.megatron.chat_backend import (
        megatron_chat_spec,
    )

    generation = {
        "model_name": "Qwen/Qwen3-0.6B",
        "temperature": 1.0,
        "top_p": 1.0,
        "top_k": None,
        "mcore_generation_config": {
            "expose_http_server": True,
            "parsers": [],
            "max_model_len": 4096,
            "tensor_model_parallel_size": 4,
        },
    }
    specs = []
    for role in ("prefill", "decode"):
        worker = _bare_worker(role=role)
        worker.cfg["generation"].update(generation)
        specs.append(worker.dynamo_chat_spec())

    assert specs[0] == specs[1] == megatron_chat_spec(generation)
    assert "_disaggregation_role" not in specs[0]["generation"]
    assert "tensor_model_parallel_size" not in str(specs[0])


def test_stage_dynamo_gym_call_uses_the_capture_stager():
    worker = _bare_worker(role="decode")
    worker._dynamo_gym_stager = None
    with pytest.raises(RuntimeError, match="before token capture was set up"):
        worker.stage_dynamo_gym_call(
            {},
            prompt_token_ids=[1],
            generated_token_ids=[2],
            generated_log_probs=[-0.1],
            policy_epoch=None,
            decode_routes=None,
        )

    stager = MagicMock()
    stager.stage_completed.return_value = {"row": 3}
    worker._dynamo_gym_stager = stager
    routes = object()
    coords = worker.stage_dynamo_gym_call(
        {"mode": "text"},
        prompt_token_ids=[1],
        generated_token_ids=[2],
        generated_log_probs=[-0.1],
        policy_epoch=[[0, 7]],
        decode_routes=routes,
    )

    assert coords == {"row": 3}
    stager.stage_completed.assert_called_once_with(
        {"mode": "text"},
        prompt_token_ids=[1],
        generated_token_ids=[2],
        generated_log_probs=[-0.1],
        policy_epoch=[[0, 7]],
        decode_routes=routes,
    )


def test_discard_dynamo_prefill_routes_goes_to_the_capture_stager():
    worker = _bare_worker(role="decode")
    worker._dynamo_gym_stager = None
    worker.discard_dynamo_prefill_routes("uid-1")  # Capture off: nothing to drop.

    stager = MagicMock()
    worker._dynamo_gym_stager = stager
    worker.discard_dynamo_prefill_routes("uid-1")
    stager.discard_prefill_routes.assert_called_once_with("uid-1")


@pytest.fixture
def capture_env(monkeypatch):
    """A built engine and faked TQ pieces for setup_token_capture."""
    import nemo_rl.data_plane as data_plane
    import nemo_rl.data_plane.tq_token_sink as tq_token_sink
    import nemo_rl.models.generation.megatron.route_fragments as route_fragments
    import nemo_rl.models.generation.megatron.token_capture as token_capture

    clients: list = []
    stagers: list = []
    route_stores: list = []

    def build_client(dp_cfg, **kwargs):
        clients.append((dp_cfg, kwargs))
        return MagicMock(name="dp_client")

    def stager_cls(sink, **kwargs):
        stagers.append((sink, kwargs))
        return MagicMock(name="TQMegatronTokenStager")

    monkeypatch.setattr(data_plane, "build_data_plane_client", build_client)
    monkeypatch.setattr(tq_token_sink, "TQTokenSink", MagicMock(name="TQTokenSink"))
    monkeypatch.setattr(token_capture, "TQMegatronTokenStager", stager_cls)

    def route_store(dp_client, *, staging_partition):
        route_stores.append(staging_partition)
        return SimpleNamespace(partition=staging_partition)

    monkeypatch.setattr(tq_token_sink, "TQStagingStore", route_store)
    monkeypatch.setattr(
        route_fragments,
        "TQPrefillRouteStager",
        lambda store, **kwargs: SimpleNamespace(store=store, **kwargs),
    )
    monkeypatch.setattr(
        route_fragments,
        "TQPrefillRouteSource",
        lambda store: SimpleNamespace(store=store),
    )

    def make(role, *, coordinator=True, router_replay=False):
        worker = _bare_worker(role=role)
        worker._router_replay_enabled = router_replay
        worker._gen_model = lambda: "gen-model"
        worker._init_inference_engine_state()
        # A spec'd engine: an attribute the base class would set is visible.
        engine = types.SimpleNamespace(is_mp_coordinator=coordinator)
        worker.dynamic_inference_engine = engine
        return worker, engine

    return SimpleNamespace(
        make=make, clients=clients, stagers=stagers, route_stores=route_stores
    )


def test_token_capture_attaches_no_engine_hooks_behind_dynamo(capture_env):
    worker, engine = capture_env.make("decode")

    assert worker.setup_token_capture({"dp": 1}, "staging") is None

    # Megatron-LM's engine-side prompt preparer and payload stager stay off:
    # the frontend splices and the adapter stages through stage_dynamo_gym_call.
    assert not hasattr(engine, "prompt_preparer")
    assert not hasattr(engine, "payload_stager")
    assert worker._request_prompt_preparer is None
    assert worker._request_payload_stager is None
    # The decode leader keeps one stager, for stage_dynamo_gym_call only.
    assert len(capture_env.stagers) == 1
    assert worker._dynamo_gym_stager is not None
    assert capture_env.clients == [({"dp": 1}, {"bootstrap": False, "segment_size": 0})]
    assert worker._token_capture_enabled

    # A repeat call builds nothing more.
    worker.setup_token_capture({"dp": 1}, "staging")
    assert len(capture_env.stagers) == 1


@pytest.fixture
def route_dims(monkeypatch):
    import nemo_rl.models.megatron.router_replay as router_replay_module

    monkeypatch.setattr(
        router_replay_module,
        "router_replay_dimensions_for_model",
        lambda model: (4, 2) if model == "gen-model" else None,
    )


@pytest.mark.parametrize("router_replay", [False, True])
def test_the_decode_stager_joins_the_prompt_routes_with_router_replay(
    capture_env, route_dims, router_replay
):
    """With router replay the decode stager takes the prompt's routes from TQ."""
    worker, engine = capture_env.make("decode", router_replay=router_replay)

    worker.setup_token_capture({"dp": 1}, "staging")

    ((_, kwargs),) = capture_env.stagers
    source = kwargs.pop("prefill_routes")
    assert kwargs == {
        "require_routed_experts": router_replay,
        "expected_route_dims": (4, 2) if router_replay else None,
    }
    if router_replay:
        assert source.store.partition == "staging_prefill_routes"
        assert capture_env.route_stores == ["staging_prefill_routes"]
    else:
        assert source is None and capture_env.route_stores == []
    assert not hasattr(engine, "routing_stager")


def test_the_prefill_leader_stages_the_prompt_routes_with_router_replay(
    capture_env, route_dims
):
    """Only the prefill engine records the prompt's routes; its leader stages them."""
    worker, engine = capture_env.make("prefill", router_replay=True)

    worker.setup_token_capture({"dp": 1}, "staging")

    assert engine.routing_stager.store.partition == "staging_prefill_routes"
    assert engine.routing_stager.expected_route_dims == (4, 2)
    # It stages no call, so it builds no call stager.
    assert capture_env.stagers == [] and worker._dynamo_gym_stager is None
    assert len(capture_env.clients) == 1

    # A repeat call builds nothing more.
    worker.setup_token_capture({"dp": 1}, "staging")
    assert len(capture_env.clients) == 1


@pytest.mark.parametrize(
    ("role", "coordinator"),
    [
        pytest.param("prefill", True, id="prefill_leader"),
        pytest.param("prefill", False, id="prefill_follower"),
        pytest.param("decode", False, id="decode_follower"),
    ],
)
def test_only_the_decode_leader_builds_a_stager(capture_env, role, coordinator):
    worker, engine = capture_env.make(role, coordinator=coordinator)

    worker.setup_token_capture({"dp": 1}, "staging")

    # Prefill never stages, so it opens no TQ client; capture is still on, so
    # set_rollout_weight_version stamps its requests.
    assert capture_env.clients == [] and capture_env.stagers == []
    assert worker._dynamo_gym_stager is None
    assert not hasattr(engine, "prompt_preparer")
    assert not hasattr(engine, "payload_stager")
    assert worker._token_capture_enabled


def test_token_capture_behind_dynamo_refuses_media_and_needs_an_engine(capture_env):
    worker, _ = capture_env.make("decode")
    with pytest.raises(NotImplementedError, match="text prompts only"):
        worker.setup_token_capture({}, "staging", capture_media=True)

    worker.dynamic_inference_engine = None
    with pytest.raises(RuntimeError, match="initialized inference engine"):
        worker.setup_token_capture({}, "staging")
    assert capture_env.stagers == []
