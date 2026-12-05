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

"""RolloutHealthMonitor lifecycle + SGLangGeneration monitor wiring.

No sglang extra, no Ray runtime and no GPU: engine actors are replaced by
fakes and the ``ray`` module used by ``fault_tolerance`` is monkeypatched,
so these run in the base (unmarked) unit-test shard.
"""

import sys
import threading
import time
from collections.abc import Callable
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from ray.exceptions import GetTimeoutError, RayActorError

from nemo_rl.models.generation.sglang import (
    fault_tolerance,
    sglang_generation,
    sglang_worker,
)
from nemo_rl.models.generation.sglang.config import SGLangFaultToleranceConfig
from nemo_rl.models.generation.sglang.fault_tolerance import RolloutHealthMonitor
from nemo_rl.models.generation.sglang.router_membership import (
    AdmissionUnknownError,
    RouterMembership,
    RouterMembershipError,
)
from nemo_rl.models.generation.sglang.sglang_generation import (
    RefitCommitError,
    SGLangGeneration,
)
from nemo_rl.models.generation.sglang.utils import ip_port_utils
from tests.unit.models.generation.sglang.test_router_membership import _FakeRouter

CHECK_INTERVAL = 0.01
CHECK_TIMEOUT = 0.5
WAIT_TIMEOUT = 5.0
# ``stop`` joins for ``timeout + interval + 5``; the +5 is a fixed floor, so a
# test that needs the join to expire cannot run faster than this.
STOP_JOIN_TIMEOUT = CHECK_TIMEOUT + CHECK_INTERVAL + 5


# ---------------------------------------------------------------------------
# Fakes
# ---------------------------------------------------------------------------
class _RemoteMethod:
    """Stands in for a Ray actor method: ``.remote()`` returns a thunk."""

    def __init__(self, fn):
        self._fn = fn

    def remote(self, *args, **kwargs):
        return lambda: self._fn(*args, **kwargs)


class _FakeRay:
    def __init__(self):
        self.killed = []
        self.get_timeouts = []

    def get(self, ref, timeout=None):
        self.get_timeouts.append(timeout)
        if isinstance(ref, list):
            return [item() for item in ref]
        return ref()

    def kill(self, actor):
        self.killed.append(actor)


class _FakeEngine:
    def __init__(
        self, health_fn=None, shutdown_fn=None, alive_fn=None, continue_fn=None
    ):
        self.health_check_count = 0
        self.shutdown_count = 0
        self.health_generate = _RemoteMethod(health_fn or self._health_generate)
        self.shutdown = _RemoteMethod(shutdown_fn or self._shutdown)
        self.is_alive = _RemoteMethod(alive_fn or (lambda: True))
        self.continue_generation = _RemoteMethod(continue_fn or (lambda: None))

    def _health_generate(self, timeout=None):
        self.health_check_count += 1
        return True

    def _shutdown(self):
        self.shutdown_count += 1


class _FakeGeneration:
    def __init__(self, engines, nodes_per_engine=1):
        self.all_engines = list(engines)
        self.nodes_per_engine = nodes_per_engine
        self.retired = []

    @property
    def engines(self):
        return self.all_engines[:: self.nodes_per_engine]

    def retire_from_router(self, rollout_engine_id):
        self.retired.append(rollout_engine_id)


class _FakeMembership:
    """Stands in for the RouterMembership actor handle.

    Each ``retire`` raises the next of *retire_errors*, then succeeds.
    """

    def __init__(self, events=None, retire_errors=()):
        self.events = [] if events is None else events
        self._retire_errors = list(retire_errors)
        self.admit = _RemoteMethod(lambda urls: self.events.append(("admit", urls)))
        self.retire = _RemoteMethod(self._retire)
        self.close_admission = _RemoteMethod(
            lambda: self.events.append("close_admission")
        )
        self.retire_all = _RemoteMethod(lambda: self.events.append("retire_all"))

    def _retire(self, url):
        self.events.append(("retire", url))
        if self._retire_errors:
            raise self._retire_errors.pop(0)


class _LocalActor:
    """Calls a local object's methods through ``.remote``, like an actor handle."""

    def __init__(self, obj):
        self._obj = obj

    def __getattr__(self, name):
        return _RemoteMethod(getattr(self._obj, name))


class _RecordingMonitor:
    def __init__(self):
        self.events = []

    def arm_first_wait(self):
        self.events.append("arm_first_wait")

    def pause(self):
        self.events.append("pause")

    def resume(self):
        self.events.append("resume")

    def stop(self):
        self.events.append("stop")

    def check_liveness(self):
        self.events.append("check_liveness")

    def record_restart_attempts(self, dead_indices):
        self.events.append("record_restart_attempts")


def _cfg(
    first_wait=0.0, interval=CHECK_INTERVAL, timeout=CHECK_TIMEOUT, max_restarts=3
) -> SGLangFaultToleranceConfig:
    return SGLangFaultToleranceConfig(
        use_fault_tolerance=True,
        rollout_health_check_interval=interval,
        rollout_health_check_timeout=timeout,
        rollout_health_check_first_wait=first_wait,
        rollout_max_restart_attempts=max_restarts,
    )


def _wait_until(predicate, timeout=WAIT_TIMEOUT):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.01)
    return predicate()


@pytest.fixture
def fake_ray(monkeypatch):
    ray_stub = _FakeRay()
    monkeypatch.setattr(fault_tolerance, "ray", ray_stub)
    monkeypatch.setattr(sglang_generation, "ray", ray_stub)
    return ray_stub


@pytest.fixture
def monitor_factory(fake_ray):
    """Build monitors and guarantee their threads are stopped afterwards."""
    built = []

    def _build(generation, **cfg_kwargs):
        monitor = RolloutHealthMonitor(generation, _cfg(**cfg_kwargs))
        built.append(monitor)
        return monitor

    yield _build
    for monitor in built:
        monitor.stop()


# ---------------------------------------------------------------------------
# RolloutHealthMonitor lifecycle
# ---------------------------------------------------------------------------
def test_start_without_engines_returns_false(monitor_factory):
    monitor = monitor_factory(_FakeGeneration([]))
    assert monitor.start() is False
    assert monitor._thread is None


def test_start_is_idempotent(monitor_factory):
    monitor = monitor_factory(_FakeGeneration([_FakeEngine()]))
    assert monitor.start() is True
    thread = monitor._thread
    assert monitor.start() is True
    assert monitor._thread is thread


def test_monitor_stays_idle_until_resumed(monitor_factory):
    engine = _FakeEngine()
    monitor = monitor_factory(_FakeGeneration([engine]))

    monitor.start()
    assert monitor._pause_event.is_set()
    time.sleep(0.2)
    assert engine.health_check_count == 0

    monitor.resume()
    assert not monitor._pause_event.is_set()
    assert not monitor._stop_event.is_set()
    assert _wait_until(lambda: engine.health_check_count > 0)


def test_pause_stops_further_checks(monitor_factory):
    engine = _FakeEngine()
    monitor = monitor_factory(_FakeGeneration([engine]))

    monitor.start()
    monitor.resume()
    assert _wait_until(lambda: engine.health_check_count > 0)

    monitor.pause()
    assert monitor._pause_event.is_set()
    settled = engine.health_check_count
    time.sleep(0.2)
    assert engine.health_check_count == settled


def test_pause_waits_for_in_flight_check(monitor_factory):
    entered = threading.Event()
    release = threading.Event()

    def _blocking_health(timeout=None):
        entered.set()
        release.wait(WAIT_TIMEOUT)
        return True

    engine = _FakeEngine(health_fn=_blocking_health)
    monitor = monitor_factory(_FakeGeneration([engine]))
    monitor.start()
    monitor.resume()
    assert entered.wait(WAIT_TIMEOUT)

    paused = threading.Event()
    waiter = threading.Thread(target=lambda: (monitor.pause(), paused.set()))
    waiter.start()
    try:
        assert not paused.wait(0.2)
        release.set()
        assert paused.wait(WAIT_TIMEOUT)
    finally:
        release.set()
        waiter.join(WAIT_TIMEOUT)


def test_first_wait_delays_the_initial_checks(monitor_factory):
    engine = _FakeEngine()
    monitor = monitor_factory(_FakeGeneration([engine]), first_wait=2.0)

    monitor.start()
    monitor.resume()
    time.sleep(0.3)
    assert engine.health_check_count == 0
    assert _wait_until(lambda: engine.health_check_count > 0, timeout=10.0)


def test_first_wait_is_not_restarted_by_every_resume(monitor_factory):
    """``resume`` runs once per training step. Re-arming the grace period there
    meant any generation phase shorter than ``first_wait`` left the monitor
    permanently inside it, so an enabled monitor never probed anything.
    """
    engine = _FakeEngine()
    monitor = monitor_factory(_FakeGeneration([engine]), first_wait=0.3)
    monitor.start()

    # Six training steps whose generation phases are all shorter than the
    # grace period, separated by paused (training) gaps.
    for _ in range(6):
        monitor.resume()
        time.sleep(0.1)
        monitor.pause()
        time.sleep(0.1)

    assert engine.health_check_count > 0


def test_first_wait_honors_rearm_during_sleep(
    monitor_factory: Callable[..., RolloutHealthMonitor],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A refit can re-arm and resume before the old first-wait sleep finishes."""
    monitor = monitor_factory(_FakeGeneration([_FakeEngine()]), first_wait=10.0)
    monitor._stop_event = threading.Event()
    monitor._pause_event = threading.Event()
    now = 0.0
    waits = []
    probes = []
    monkeypatch.setattr(fault_tolerance, "time", SimpleNamespace(monotonic=lambda: now))

    def wait(timeout: float) -> bool:
        nonlocal now
        if monitor._stop_event.is_set():
            return True
        waits.append(timeout)
        if len(waits) == 1:
            assert timeout == 10.0
            now = 5.0
            monitor.pause()
            monitor.arm_first_wait()
            assert monitor._first_check_after == 15.0
            monitor.resume()
            now = 10.0
        else:
            assert waits == [10.0, 5.0]
            now += timeout
        return False

    def probe() -> None:
        probes.append(now)
        monitor._stop_event.set()

    monkeypatch.setattr(monitor._stop_event, "wait", wait)
    monkeypatch.setattr(monitor, "_run_health_checks", probe)
    monitor.arm_first_wait()

    monitor._health_monitor_loop()

    assert waits == [10.0, 5.0]
    assert probes == [15.0]
    assert monitor._first_check_after is None


def test_stop_terminates_the_thread(monitor_factory):
    monitor = monitor_factory(_FakeGeneration([_FakeEngine()]))
    monitor.start()
    monitor.resume()
    thread = monitor._thread

    monitor.stop()
    assert monitor._thread is None
    assert monitor._stop_event is None
    assert monitor._pause_event is None
    assert not thread.is_alive()


def test_stop_without_start_is_a_noop(monitor_factory):
    monitor = monitor_factory(_FakeGeneration([_FakeEngine()]))
    monitor.stop()
    assert monitor._thread is None


def test_stop_leaves_events_intact_when_the_join_times_out(monitor_factory):
    """A probe can outlive ``stop``'s join budget: it is bounded at
    ``2 * timeout``, and a failed probe then spends up to another ``timeout``
    in ``_kill_engine``, against a budget of ``timeout + interval + 5``.
    Clearing the events on that path killed the still-running thread with
    ``AttributeError: 'NoneType' object has no attribute 'wait'``.
    """
    entered = threading.Event()
    release = threading.Event()

    def _blocking_health(timeout=None):
        entered.set()
        # Must outlast ``stop``'s join budget, which has a fixed +5s floor.
        release.wait(STOP_JOIN_TIMEOUT + WAIT_TIMEOUT)
        return True

    engine = _FakeEngine(health_fn=_blocking_health)
    monitor = monitor_factory(_FakeGeneration([engine]))
    monitor.start()
    monitor.resume()
    assert entered.wait(WAIT_TIMEOUT)

    died = []
    previous_hook = threading.excepthook
    threading.excepthook = died.append
    try:
        monitor.stop()
        # The join could not reap the thread, so its events must survive.
        assert monitor._thread is not None
        assert monitor._stop_event is not None and monitor._stop_event.is_set()

        release.set()
        assert _wait_until(lambda: not monitor._thread.is_alive())
        assert died == []
    finally:
        release.set()
        threading.excepthook = previous_hook


# ---------------------------------------------------------------------------
# Health checking / engine kill
# ---------------------------------------------------------------------------
def test_health_check_is_bounded_by_a_ray_level_timeout(monitor_factory, fake_ray):
    engine = _FakeEngine()
    monitor = monitor_factory(_FakeGeneration([engine]))

    monitor._check_engine_health(0, engine)

    assert fake_ray.get_timeouts == [pytest.approx(2 * CHECK_TIMEOUT)]


def test_health_check_passes_http_timeout(monitor_factory):
    probe = MagicMock(return_value=True)
    engine = _FakeEngine(health_fn=probe)
    monitor = monitor_factory(_FakeGeneration([engine]))
    monitor._check_engine_health(0, engine)
    probe.assert_called_once_with(timeout=CHECK_TIMEOUT)


def test_unhealthy_engine_is_killed_and_slot_cleared(monitor_factory, fake_ray):
    def _raise(timeout=None):
        raise RuntimeError("engine is down")

    engine = _FakeEngine(health_fn=_raise)
    generation = _FakeGeneration([engine])
    monitor = monitor_factory(generation)

    monitor._check_engine_health(0, engine)

    assert engine.shutdown_count == 1
    assert fake_ray.killed == [engine]
    assert generation.all_engines == [None]


def test_engine_is_killed_even_when_graceful_shutdown_fails(monitor_factory, fake_ray):
    def _raise(*args, **kwargs):
        raise RuntimeError("actor is wedged")

    engine = _FakeEngine(shutdown_fn=_raise)
    generation = _FakeGeneration([engine])
    monitor = monitor_factory(generation)

    monitor._kill_engine(rollout_engine_id=0)

    assert fake_ray.killed == [engine]
    assert generation.all_engines == [None]


def test_kill_engine_clears_every_node_of_a_multi_node_engine(
    monitor_factory, fake_ray
):
    engines = [_FakeEngine() for _ in range(4)]
    generation = _FakeGeneration(engines, nodes_per_engine=2)
    monitor = monitor_factory(generation)

    monitor._kill_engine(rollout_engine_id=1)

    assert generation.all_engines == [engines[0], engines[1], None, None]
    assert fake_ray.killed == [engines[2], engines[3]]


def test_none_engine_is_skipped(monitor_factory, fake_ray):
    monitor = monitor_factory(_FakeGeneration([None]))
    monitor._check_engine_health(0, None)
    assert fake_ray.killed == []


# ---------------------------------------------------------------------------
# SGLangGeneration monitor wiring
# ---------------------------------------------------------------------------
def _make_generation(monitor):
    gen = SGLangGeneration.__new__(SGLangGeneration)
    gen.weight_synchronizer = None
    gen.all_engines = []
    gen.needs_offload = True
    gen.num_gpus_per_engine = 1
    gen.num_gpus_per_node = 1
    gen.gpu_offset = 0
    gen.num_new_engines = 0
    gen.rollout_engine_lock = None
    gen._health_monitor = monitor
    gen._router_actor = None
    gen._membership = None
    gen._unretired = {}
    gen._admission = "after_refit"
    gen._pending_admission = set()
    gen._engine_urls = []
    gen._http_client = None
    gen._async_loop = None
    gen._recover = lambda: None
    return gen


@pytest.fixture
def generation_factory(fake_ray):
    """Build generations that admit through a fake membership.

    Each one is shut down while Ray is still faked, so its finalizer never
    drives the fake handles through the real ``ray`` module.
    """
    built = []

    def _build(monitor=None):
        gen = _make_generation(monitor)
        gen._membership = _FakeMembership()
        built.append(gen)
        return gen

    yield _build
    for gen in built:
        gen.shutdown()


@pytest.mark.parametrize(
    "tags,expected",
    [
        (None, ["resume"]),
        (["kv_cache"], ["resume"]),
        (["weights", "kv_cache"], ["resume"]),
        (["weights"], []),
    ],
)
def test_prepare_for_generation_resumes_only_once_generation_ready(tags, expected):
    monitor = _RecordingMonitor()
    gen = _make_generation(monitor)

    gen.prepare_for_generation(tags=tags)

    assert monitor.events == expected


def test_finish_generation_pauses_monitoring():
    monitor = _RecordingMonitor()
    gen = _make_generation(monitor)

    gen.finish_generation()

    assert monitor.events == ["pause"]


def test_monitoring_survives_a_full_offload_recover_onload_cycle():
    monitor = _RecordingMonitor()
    gen = _make_generation(monitor)

    gen.finish_generation()
    gen.recover_updatable_engines()
    gen.prepare_for_generation(tags=["weights"])
    gen.restore_kv_cache()
    assert monitor.events == ["pause", "pause"]
    gen.commit_refit()

    assert monitor.events == ["pause", "pause", "resume"]


def test_recover_updatable_engines_preserves_unconsumed_count():
    gen = _make_generation(_RecordingMonitor())
    gen.num_new_engines = 2

    assert gen.recover_updatable_engines() is None
    assert gen.num_new_engines == 2
    assert gen.get_updatable_engines() == ([], 2, [], [])


def test_recover_leaves_num_new_engines_alone_when_nothing_died():
    """The common case: a refit runs, no engine died. ``_start_engines``
    rewrites ``num_new_engines`` unconditionally, and that count is the only
    gate on building the trainer-side weight transport, so a no-op recovery
    must not run at all -- otherwise the first refit clears the count and
    every later weight send silently no-ops.
    """
    gen = _make_generation(_RecordingMonitor())
    gen.all_engines = [_FakeEngine(), _FakeEngine()]
    gen.num_new_engines = 4

    def _explode():
        raise AssertionError("_start_engines must not run when nothing died")

    gen._start_engines = _explode

    SGLangGeneration._recover(gen)

    assert gen.num_new_engines == 4


def test_recover_rearms_the_grace_period_for_restarted_engines(generation_factory):
    monitor = _RecordingMonitor()
    gen = generation_factory(monitor)
    gen.all_engines = [None]
    gen._engine_urls = ["http://engine:3001"]
    gen.num_new_engines = 1
    gen.needs_offload = False
    gen._start_engines = lambda: []

    SGLangGeneration._recover(gen)

    assert monitor.events == [
        "check_liveness",
        "record_restart_attempts",
        "arm_first_wait",
    ]


def test_generation_lifecycle_is_a_noop_without_fault_tolerance():
    gen = _make_generation(None)

    gen.prepare_for_generation()
    gen.finish_generation()
    assert gen.shutdown() is True


def test_monitor_uses_config_model_defaults() -> None:
    ft_cfg = SGLangFaultToleranceConfig(use_fault_tolerance=True)
    monitor = RolloutHealthMonitor(_FakeGeneration([_FakeEngine()]), ft_cfg)

    assert monitor._check_interval == ft_cfg.rollout_health_check_interval
    assert monitor.check_timeout == ft_cfg.rollout_health_check_timeout
    assert monitor._check_first_wait == ft_cfg.rollout_health_check_first_wait
    assert monitor._max_restart_attempts == ft_cfg.rollout_max_restart_attempts


@pytest.mark.parametrize("failure", [False, RayActorError(), GetTimeoutError()])
def test_refit_liveness_detects_death_while_monitor_paused(
    monitor_factory, fake_ray, failure
):
    def probe():
        if isinstance(failure, Exception):
            raise failure
        return failure

    dead = _FakeEngine(alive_fn=probe)
    survivor = _FakeEngine()
    generation = _FakeGeneration([dead, survivor])
    monitor = monitor_factory(generation)
    monitor.start()

    monitor.check_liveness()

    assert monitor._pause_event.is_set()
    assert generation.all_engines == [None, survivor]
    assert fake_ray.killed == [dead]
    assert dead.health_check_count == survivor.health_check_count == 0
    assert fake_ray.get_timeouts == [CHECK_TIMEOUT] * 3


def test_refit_liveness_checks_nonzero_nodes_and_kills_entire_group(
    monitor_factory, fake_ray
):
    engines = [_FakeEngine() for _ in range(4)]
    engines[1] = _FakeEngine(alive_fn=lambda: False)
    generation = _FakeGeneration(engines, nodes_per_engine=2)
    monitor = monitor_factory(generation)

    monitor.check_liveness()

    assert generation.all_engines == [None, None, engines[2], engines[3]]
    assert fake_ray.killed == engines[:2]


def test_refit_liveness_keeps_healthy_offloaded_engines(monitor_factory, fake_ray):
    engines = [_FakeEngine(), _FakeEngine()]
    generation = _FakeGeneration(engines)
    monitor = monitor_factory(generation)
    monitor.start()

    monitor.check_liveness()

    assert generation.all_engines == engines
    assert fake_ray.killed == []
    assert fake_ray.get_timeouts == [CHECK_TIMEOUT] * 2
    assert all(engine.health_check_count == 0 for engine in engines)


def test_recover_probes_before_collecting_dead_slots(
    monitor_factory, generation_factory
):
    gen = generation_factory()
    dead = _FakeEngine(alive_fn=lambda: False)
    survivor = _FakeEngine()
    replacement = _FakeEngine()
    gen.all_engines = [dead, survivor]
    gen._engine_urls = ["http://dead:3001", "http://survivor:3002"]
    gen._health_monitor = monitor_factory(gen)
    gen._health_monitor.start()
    gen.needs_offload = False

    def restart():
        assert gen.all_engines == [None, survivor]
        gen.all_engines[0] = replacement
        gen.num_new_engines = 1
        return []

    gen._start_engines = restart
    gen._recover = lambda: SGLangGeneration._recover(gen)
    gen.recover_updatable_engines()
    assert gen.all_engines == [replacement, survivor]
    assert gen.num_new_engines == 1


def test_replacement_weights_are_onloaded_once_after_recovery(generation_factory):
    gen = generation_factory(_RecordingMonitor())
    gen.all_engines = [None]
    gen._engine_urls = ["http://replacement:3003"]
    gen.num_new_engines = 1
    events = []
    replacement = _FakeEngine()
    replacement.release_memory_occupation = _RemoteMethod(
        lambda tags: events.append(("release", tags))
    )
    replacement.resume_memory_occupation = _RemoteMethod(
        lambda tags: events.append(("resume", tags))
    )

    def restart():
        gen.all_engines[0] = replacement
        return []

    gen._start_engines = restart
    SGLangGeneration._recover(gen)
    gen.prepare_for_generation(tags=["weights"])
    gen.restore_kv_cache()
    assert events == [
        ("release", ["weights"]),
        ("release", ["kv_cache"]),
        ("resume", ["weights"]),
        ("resume", ["kv_cache"]),
    ]


def test_restarts_reuse_the_runtime_env_built_at_construction(monkeypatch, fake_ray):
    gen = _make_generation(None)
    # A managed router starts empty, so the start does not read its listing.
    gen._router_actor = SimpleNamespace(stop=_RemoteMethod(lambda: None))
    gen.cluster = SimpleNamespace(max_colocated_worker_groups=1)
    gen.pg = "placement-group"
    gen.pg_reordered_bundle_indices = [0, 1]
    gen.pg_reordered_gpu_ids = [0, 1]
    gen.rank_offset = 0
    gen.sglang_cfg = {}
    gen.all_engines = [None, _FakeEngine()]
    gen._engine_urls = [None, "http://10.0.0.1:3001"]
    gen._serving_port_floor = {}
    # Built as the constructor builds it, from the process that constructed it.
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1")
    monkeypatch.delenv("SGLANG_JIT_DEEPGEMM_PRECOMPILE", raising=False)
    gen._engine_runtime_env = {
        "py_executable": "/venvs/sglang/bin/python",
        "env_vars": {
            "VIRTUAL_ENV": "/venvs/sglang",
            **sglang_generation._engine_env_overrides(),
        },
    }
    # Recovery may run in another process, with another environment.
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "5")
    monkeypatch.setenv("SGLANG_JIT_DEEPGEMM_PRECOMPILE", "true")
    monkeypatch.setattr(
        sglang_generation,
        "make_actor_runtime_env",
        MagicMock(side_effect=AssertionError("the venv was resolved again")),
    )
    monkeypatch.setattr(
        sglang_generation, "PlacementGroupSchedulingStrategy", lambda **kwargs: kwargs
    )
    monkeypatch.setattr(
        sglang_generation,
        "_allocate_rollout_engine_addr_and_ports_normal",
        lambda **kwargs: {
            0: {
                "host": "10.0.0.1",
                "port": 3007,
                "nccl_port": 3000,
                "dist_init_addr": "10.0.0.1:3002",
            }
        },
    )
    actor_options = []

    def _replacement(*args, **kwargs):
        engine = _FakeEngine()
        engine.init = _RemoteMethod(lambda **addr: None)
        return engine

    monkeypatch.setattr(
        sglang_generation,
        "SGLangGenerationWorker",
        SimpleNamespace(
            options=lambda **options: actor_options.append(options)
            or SimpleNamespace(remote=_replacement)
        ),
    )

    assert len(gen._start_engines()) == 1

    runtime_env = actor_options[0]["runtime_env"]
    assert runtime_env["py_executable"] == "/venvs/sglang/bin/python"
    assert runtime_env["env_vars"]["VIRTUAL_ENV"] == "/venvs/sglang"
    assert runtime_env["env_vars"]["NCCL_CUMEM_ENABLE"] == "0"
    assert runtime_env["env_vars"]["CUDA_VISIBLE_DEVICES"] == "0,1"
    assert runtime_env["env_vars"]["SGLANG_JIT_DEEPGEMM_PRECOMPILE"] == "false"
    assert gen._engine_urls == ["http://10.0.0.1:3007", "http://10.0.0.1:3001"]
    gen.shutdown()


@pytest.mark.parametrize("max_restarts", [0, 2])
def test_restart_budget_aborts_before_boot(
    monitor_factory, generation_factory, max_restarts
):
    gen = generation_factory()
    gen.all_engines = [None]
    gen._engine_urls = ["http://engine:3001"]
    gen._health_monitor = monitor_factory(gen, max_restarts=max_restarts)
    gen.needs_offload = False
    gen.num_new_engines = 1
    gen._start_engines = MagicMock(return_value=[])

    for _ in range(max_restarts):
        SGLangGeneration._recover(gen)
    with pytest.raises(RuntimeError, match="exhausted rollout_max_restart_attempts"):
        SGLangGeneration._recover(gen)
    assert gen._start_engines.call_count == max_restarts


def test_restart_budget_counts_logical_engines_and_is_atomic(monitor_factory):
    generation = _FakeGeneration([None] * 4, nodes_per_engine=2)
    monitor = monitor_factory(generation, max_restarts=1)
    monitor.record_restart_attempts([0, 1])
    assert monitor._restart_attempts == [1, 0]
    with pytest.raises(RuntimeError, match="exhausted"):
        monitor.record_restart_attempts([0, 1, 2, 3])
    assert monitor._restart_attempts == [1, 0]
    monitor.record_restart_attempts([2, 3])
    assert monitor._restart_attempts == [1, 1]


@pytest.mark.parametrize("max_restarts", [-1, 1.5, True])
def test_restart_budget_rejects_invalid_values(max_restarts):
    with pytest.raises(ValueError, match="rollout_max_restart_attempts"):
        RolloutHealthMonitor(_FakeGeneration([]), _cfg(max_restarts=max_restarts))


def test_monitor_retires_dead_worker_before_shutdown_and_kill(
    monitor_factory, fake_ray, monkeypatch
):
    events = []
    engine = _FakeEngine(shutdown_fn=lambda: events.append("shutdown"))
    generation = _FakeGeneration([engine])
    monkeypatch.setattr(
        generation, "retire_from_router", lambda i: events.append(("retire", i))
    )
    monkeypatch.setattr(fake_ray, "kill", lambda actor: events.append("kill"))
    monitor = monitor_factory(generation)

    monitor._kill_engine(0)

    assert events == [("retire", 0), "shutdown", "kill"]
    assert generation.all_engines == [None]


def test_router_failure_is_recorded_reaped_and_retried_at_the_next_refit(
    monitor_factory, fake_ray, generation_factory
):
    dead = _FakeEngine()
    survivor = _FakeEngine()
    replacement = _FakeEngine()
    gen = generation_factory()
    gen.all_engines = [dead, survivor]
    gen._engine_urls = ["http://dead:3001", "http://survivor:3002"]
    gen._membership = _FakeMembership(
        retire_errors=[RouterMembershipError("reply lost")]
    )
    gen._health_monitor = monitor_factory(gen)
    gen.needs_offload = False

    def restart():
        gen.all_engines[0] = replacement
        gen._engine_urls[0] = "http://replacement:3003"
        gen.num_new_engines = 1
        return []

    gen._start_engines = restart

    gen._health_monitor._kill_engine(0)

    # The monitor thread cannot raise, so the engine is still reaped.
    assert dead.shutdown_count == 1
    assert fake_ray.killed == [dead]
    assert gen.all_engines == [None, survivor]
    assert gen._unretired == {"http://dead:3001": "reply lost"}
    # The next refit confirms the removal before it boots the replacement,
    # which waits for that refit's commit to join the router.
    SGLangGeneration._recover(gen)
    assert gen._membership.events == [
        ("retire", "http://dead:3001"),
        ("retire", "http://dead:3001"),
    ]
    assert gen._unretired == {}
    assert gen._pending_admission == {0}


def test_a_dead_engine_still_in_the_router_aborts_the_next_refit(
    monitor_factory, fake_ray, generation_factory
):
    gen = generation_factory()
    gen.all_engines = [_FakeEngine(), _FakeEngine()]
    gen._engine_urls = ["http://dead:3001", "http://survivor:3002"]
    gen._membership = _FakeMembership(
        retire_errors=[RouterMembershipError("router unavailable")] * 2
    )
    gen._health_monitor = monitor_factory(gen)
    gen._start_engines = MagicMock(side_effect=AssertionError("must not boot"))

    gen._health_monitor._kill_engine(0)

    with pytest.raises(
        RouterMembershipError, match="http://dead:3001: router unavailable"
    ):
        SGLangGeneration._recover(gen)
    gen._start_engines.assert_not_called()


@pytest.mark.parametrize("admission", ["after_refit", "on_boot"])
def test_recovery_admits_only_the_restarted_engines(
    monitor_factory, generation_factory, admission
):
    gen = generation_factory()
    gen._admission = admission
    gen.all_engines = [_FakeEngine(), _FakeEngine(), None, None]
    gen._engine_urls = [f"http://engine:{port}" for port in (3001, 3002, 3003, 3004)]
    gen.num_gpus_per_engine = 2
    gen.num_gpus_per_node = 1
    gen.needs_offload = False
    gen._health_monitor = monitor_factory(gen)

    def restart():
        gen.all_engines[2:] = [_FakeEngine(), _FakeEngine()]
        gen.num_new_engines = 2
        return []

    gen._start_engines = restart
    SGLangGeneration._recover(gen)

    if admission == "on_boot":
        assert gen._membership.events == [("admit", ["http://engine:3003"])]
        assert gen._pending_admission == set()
    else:
        # The replacement waits for the refit that gives it the current weights.
        assert gen._membership.events == []
        assert gen._pending_admission == {1}


def test_restore_kv_cache_leaves_the_monitor_paused(fake_ray):
    monitor = _RecordingMonitor()
    gen = _make_generation(monitor)
    resumed = []
    engine = _FakeEngine()
    engine.resume_memory_occupation = _RemoteMethod(lambda tags: resumed.append(tags))
    gen.all_engines = [engine]

    gen.restore_kv_cache()

    assert resumed == [["kv_cache"]]
    assert monitor.events == []


def test_commit_resumes_engines_then_admits_then_resumes_the_monitor(
    generation_factory,
):
    events = []
    monitor = _RecordingMonitor()
    monitor.events = events
    gen = generation_factory(monitor)
    gen._membership = _FakeMembership(events)
    gen.all_engines = [
        _FakeEngine(continue_fn=lambda: events.append(("continue", 0))),
        _FakeEngine(continue_fn=lambda: events.append(("continue", 1))),
    ]
    gen._engine_urls = ["http://e0:3001", "http://e1:3002"]
    gen._pending_admission = {1}

    gen.commit_refit()

    assert events == [
        ("continue", 0),
        ("continue", 1),
        ("admit", ["http://e1:3002"]),
        "resume",
    ]
    assert gen._pending_admission == set()


def test_second_continue_failure_is_recorded_raised_and_cleaned_up(
    generation_factory,
):
    monitor = _RecordingMonitor()
    gen = generation_factory(monitor)
    events = gen._membership.events

    def _dead():
        raise RayActorError()

    first = _FakeEngine(continue_fn=lambda: events.append("continue 0"))
    second = _FakeEngine(continue_fn=_dead)
    gen.all_engines = [first, second]
    gen._engine_urls = ["http://e0:3001", "http://e1:3002"]
    gen._pending_admission = {0, 1}

    with pytest.raises(RefitCommitError, match="engine 1 did not resume"):
        gen.commit_refit()

    # The first engine resumed and was admitted; the second stays out.
    assert events == ["continue 0", ("admit", ["http://e0:3001"])]
    assert gen._pending_admission == {1}
    assert monitor.events == []

    # Terminal cleanup retires every receipt, then reaps both engines.
    assert gen.shutdown() is True
    assert events[-2:] == ["close_admission", "retire_all"]
    assert first.shutdown_count == second.shutdown_count == 1


def test_admission_failure_after_commit_is_raised_without_a_retry(
    generation_factory,
):
    monitor = _RecordingMonitor()
    gen = generation_factory(monitor)

    def _lost(urls):
        raise AdmissionUnknownError("reply lost")

    gen._membership.admit = _RemoteMethod(_lost)
    gen.all_engines = [_FakeEngine()]
    gen._engine_urls = ["http://e0:3001"]
    gen._pending_admission = {0}

    with pytest.raises(RefitCommitError, match="reply lost"):
        gen.commit_refit()

    # Not pending any more: a URL is never posted twice.
    assert gen._pending_admission == set()
    assert monitor.events == []


class _HostEngine(_FakeEngine):
    """An engine actor on one host whose server binds its port until it dies."""

    def __init__(self, bound: set[int]):
        super().__init__()
        self._bound = bound
        self._get_current_node_ip = _RemoteMethod(lambda: "10.0.0.1")
        self._get_current_free_port = _RemoteMethod(self._free_port)
        self.init = _RemoteMethod(self._init)
        self.port = None

    def _free_port(self, *, port_range_low, port_range_high, consecutive, start_port):
        port = max(start_port, port_range_low)
        while not self._bound.isdisjoint(range(port, port + consecutive)):
            port += 1
        assert port + consecutive <= port_range_high
        return port

    def _init(self, *, host, port, nccl_port, dist_init_addr):
        self._bound.add(port)
        self.port = port


def _startable_generation(monkeypatch, fake_ray, bound):
    """A one-engine generation whose ``_start_engines`` runs for real.

    The engine actors and their port probes are fakes; the port allocator is
    the real one. ``bound`` holds the host's ports in use.
    """
    gen = _make_generation(None)
    gen.needs_offload = False
    gen.cluster = SimpleNamespace(max_colocated_worker_groups=1)
    gen.pg = "placement-group"
    gen.pg_reordered_bundle_indices = [0]
    gen.pg_reordered_gpu_ids = [0]
    gen.rank_offset = 0
    gen.sglang_cfg = {
        "sglang_cfg": {"dp_size": 1, "sglang_server_config": {"num_gpus_per_engine": 1}}
    }
    gen.all_engines = [None]
    gen._engine_urls = [None]
    gen._serving_port_floor = {}
    gen._engine_runtime_env = {"env_vars": {}}
    monkeypatch.setattr(ip_port_utils, "ray", fake_ray)
    monkeypatch.setattr(
        sglang_generation, "PlacementGroupSchedulingStrategy", lambda **kwargs: kwargs
    )
    monkeypatch.setattr(
        sglang_generation,
        "SGLangGenerationWorker",
        SimpleNamespace(
            options=lambda **options: SimpleNamespace(
                remote=lambda *args, **kwargs: _HostEngine(bound)
            )
        ),
    )
    return gen


def test_recovered_engines_never_reuse_a_url(monkeypatch, fake_ray):
    """A replacement gets a new URL even when the dead engine's port is free again.

    ``RouterMembership`` posts a URL at most once, so a reused URL would stop
    recovery.
    """
    router = _FakeRouter()
    router.install(monkeypatch)
    bound: set[int] = set()
    gen = _startable_generation(monkeypatch, fake_ray, bound)
    gen._membership = _LocalActor(
        RouterMembership("router", 30000, poll_interval_s=0.0)
    )
    fake_ray.get(gen._start_engines())
    gen._admit([0])

    urls = [gen._engine_urls[0]]
    for _ in range(2):
        gen.retire_from_router(0)
        bound.discard(gen.all_engines[0].port)
        gen.all_engines[0] = None
        SGLangGeneration._recover(gen)
        gen.commit_refit()
        urls.append(gen._engine_urls[0])

    assert len(set(urls)) == 3
    assert router.delivered_posts == urls
    assert list(router.registered.values()) == [urls[-1]]
    gen.shutdown()


@pytest.mark.parametrize("external", [True, False])
def test_engines_do_not_serve_on_a_url_an_external_router_lists(
    monkeypatch, fake_ray, external
):
    router = _FakeRouter()
    router.install(monkeypatch)
    # An earlier run on this host died without retiring its server, or another
    # run that shares the router serves there.
    router.leave_entry("http://10.0.0.1:3000")
    gen = _startable_generation(monkeypatch, fake_ray, set())
    gen._membership = _LocalActor(
        RouterMembership("router", 30000, poll_interval_s=0.0)
    )
    if not external:
        gen._router_actor = SimpleNamespace(stop=_RemoteMethod(lambda: None))

    fake_ray.get(gen._start_engines())
    gen.shutdown()

    # Only an external router can list servers from outside this run; a managed
    # one starts empty and is not read.
    port = 3001 if external else 3000
    assert gen._engine_urls == [f"http://10.0.0.1:{port}"]
    # The entry is never removed: it may belong to a live server.
    assert list(router.registered.values()) == ["http://10.0.0.1:3000"]


def test_shutdown_retires_receipts_before_reaping_engines(fake_ray, monkeypatch):
    events = []
    gen = _make_generation(None)
    gen._membership = _FakeMembership(events)
    membership = gen._membership
    gen.all_engines = [_FakeEngine(shutdown_fn=lambda: events.append("shutdown"))]
    monkeypatch.setattr(fake_ray, "kill", lambda actor: events.append(("kill", actor)))

    assert gen.shutdown() is True

    assert events == [
        "close_admission",
        "retire_all",
        "shutdown",
        ("kill", membership),
    ]
    assert gen._membership is None


@pytest.mark.parametrize("parent_alive", [True, False])
def test_server_parent_guard_is_armed_before_launch(monkeypatch, parent_alive):
    events = []
    server_args = object()
    monkeypatch.setitem(
        sys.modules,
        "sglang.srt.entrypoints.http_server",
        SimpleNamespace(launch_server=lambda args: events.append(("launch", args))),
    )
    monkeypatch.setitem(
        sys.modules,
        "sglang.srt.utils",
        SimpleNamespace(kill_itself_when_parent_died=lambda: events.append("guard")),
    )
    monkeypatch.setattr(
        sglang_worker, "os", SimpleNamespace(getppid=lambda: 123 if parent_alive else 1)
    )

    sglang_worker._launch_server_with_parent_guard(server_args, parent_pid=123)

    assert events == (["guard", ("launch", server_args)] if parent_alive else ["guard"])
