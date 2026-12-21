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

import os
import pickle
import sys
import threading
import time
from collections.abc import Callable
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import requests
from ray.exceptions import GetTimeoutError, RayActorError

from nemo_rl.models.generation.sglang import (
    fault_tolerance,
    sglang_generation,
    sglang_worker,
)
from nemo_rl.models.generation.sglang.config import SGLangFaultToleranceConfig
from nemo_rl.models.generation.sglang.fault_tolerance import RolloutHealthMonitor
from nemo_rl.models.generation.sglang.sglang_generation import SGLangGeneration
from nemo_rl.models.generation.sglang.utils import ip_port_utils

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
    def __init__(self, health_fn=None, shutdown_fn=None, alive_fn=None):
        self.health_check_count = 0
        self.shutdown_count = 0
        self.health_generate = _RemoteMethod(health_fn or self._health_generate)
        self.shutdown = _RemoteMethod(shutdown_fn or self._shutdown)
        self.is_alive = _RemoteMethod(alive_fn or (lambda: True))

    def _health_generate(self, timeout=None):
        self.health_check_count += 1
        return True

    def _shutdown(self):
        self.shutdown_count += 1


class _FakeGeneration:
    def __init__(self, engines, nodes_per_engine=1):
        self.all_engines = list(engines)
        self.nodes_per_engine = nodes_per_engine
        self._engine_urls = [None] * len(engines)
        self.router_ip = "127.0.0.1"
        self.router_port = 3000

    @property
    def engines(self):
        return self.all_engines[:: self.nodes_per_engine]


class _RecordingMonitor:
    def __init__(self):
        self.events = []

    def arm_first_wait(self):
        self.events.append("arm_first_wait")

    def start(self) -> bool:
        self.events.append("start")
        return True

    def pause(self):
        self.events.append("pause")

    def resume(self):
        self.events.append("resume")

    def stop(self):
        self.events.append("stop")

    def shutdown_restarted_engines(self) -> None:
        self.events.append("shutdown_restarted_engines")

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


def test_monitor_shuts_down_only_the_engines_its_process_restarted(
    monitor_factory: Callable[..., RolloutHealthMonitor], fake_ray: _FakeRay
) -> None:
    startup, replacement = _FakeEngine(), _FakeEngine()
    generation = _FakeGeneration([startup, replacement])
    monitor = monitor_factory(generation)
    monitor.record_restart_attempts([1])

    monitor.shutdown_restarted_engines()

    assert (startup.shutdown_count, replacement.shutdown_count) == (0, 1)
    assert fake_ray.killed == [replacement]
    assert generation.all_engines == [startup, None]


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
    gen._engine_start_lock = threading.Lock()
    gen._router_actor = None
    gen._http_client = None
    gen._async_loop = None
    gen._recover = lambda: None
    return gen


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
    gen.prepare_for_generation(tags=["kv_cache"])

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

    def _explode(port_cursors, *, register_at_boot: bool):
        raise AssertionError("_start_engines must not run when nothing died")

    gen._start_engines = _explode

    SGLangGeneration._recover(gen)

    assert gen.num_new_engines == 4


def test_recover_rearms_the_grace_period_for_restarted_engines():
    monitor = _RecordingMonitor()
    gen = _make_generation(monitor)
    gen.all_engines = [None]
    gen.num_new_engines = 1
    gen.needs_offload = False
    gen._start_engines = lambda port_cursors, *, register_at_boot: ([], {})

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


def test_fault_tolerance_hooks_start_and_stop_the_monitor(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bound_to: list[SGLangGeneration] = []

    def build_monitor(
        generation: SGLangGeneration, ft_cfg: SGLangFaultToleranceConfig
    ) -> _RecordingMonitor:
        bound_to.append(generation)
        return _RecordingMonitor()

    monkeypatch.setattr(sglang_generation, "RolloutHealthMonitor", build_monitor)
    gen = _make_generation(None)
    ft_block = {"use_fault_tolerance": False}
    gen.sglang_cfg = {"sglang_cfg": {"sglang_fault_tolerance_config": ft_block}}

    gen.start_fault_tolerance()
    gen.stop_fault_tolerance()
    assert bound_to == []
    assert gen._health_monitor is None

    gen = _make_generation(None)
    ft_block["use_fault_tolerance"] = True
    gen.sglang_cfg = {"sglang_cfg": {"sglang_fault_tolerance_config": ft_block}}
    gen.start_fault_tolerance()
    gen.start_fault_tolerance()
    monitor = gen._health_monitor
    assert bound_to == [gen]
    gen.stop_fault_tolerance()
    gen.stop_fault_tolerance()
    with pytest.raises(RuntimeError, match="already stopped"):
        gen.start_fault_tolerance()

    assert monitor.events == ["start", "stop", "shutdown_restarted_engines"]
    assert gen._health_monitor is None
    assert bound_to == [gen]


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


def test_recover_probes_before_collecting_dead_slots(monitor_factory):
    gen = _make_generation(None)
    dead = _FakeEngine(alive_fn=lambda: False)
    survivor = _FakeEngine()
    replacement = _FakeEngine()
    gen.all_engines = [dead, survivor]
    gen._engine_urls = [None, None]
    gen._health_monitor = monitor_factory(gen)
    gen._health_monitor.start()
    gen.needs_offload = False

    def restart(port_cursors, *, register_at_boot: bool):
        assert gen.all_engines == [None, survivor]
        gen.all_engines[0] = replacement
        gen.num_new_engines = 1
        return [], port_cursors

    gen._start_engines = restart
    gen._recover = lambda: SGLangGeneration._recover(gen)
    gen.recover_updatable_engines()
    assert gen.all_engines == [replacement, survivor]
    assert gen.num_new_engines == 1


def test_replacement_weights_are_onloaded_once_after_recovery(monkeypatch, fake_ray):
    monkeypatch.setattr(sglang_generation, "ray", fake_ray)
    gen = _make_generation(_RecordingMonitor())
    gen.all_engines = [None]
    gen.num_new_engines = 1
    events = []
    replacement = _FakeEngine()
    replacement.release_memory_occupation = _RemoteMethod(
        lambda tags: events.append(("release", tags))
    )
    replacement.resume_memory_occupation = _RemoteMethod(
        lambda tags: events.append(("resume", tags))
    )

    def restart(port_cursors, *, register_at_boot: bool):
        gen.all_engines[0] = replacement
        return [], port_cursors

    gen._start_engines = restart
    SGLangGeneration._recover(gen)
    gen.prepare_for_generation(tags=["weights"])
    gen.prepare_for_generation(tags=["kv_cache"])
    assert events == [
        ("release", ["weights"]),
        ("release", ["kv_cache"]),
        ("resume", ["weights"]),
        ("resume", ["kv_cache"]),
    ]


@pytest.mark.parametrize("max_restarts", [0, 2])
def test_restart_budget_aborts_before_boot(monitor_factory, max_restarts):
    gen = _make_generation(None)
    gen.all_engines = [None]
    gen._health_monitor = monitor_factory(gen, max_restarts=max_restarts)
    gen.needs_offload = False
    gen.num_new_engines = 1
    gen._start_engines = MagicMock(return_value=([], {}))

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


def test_monitor_deregisters_dead_worker_before_shutdown_and_kill(
    monitor_factory, fake_ray, monkeypatch
):
    events = []
    engine = _FakeEngine(shutdown_fn=lambda: events.append("shutdown"))
    generation = _FakeGeneration([engine])
    generation._engine_urls = ["http://engine:3001"]
    monitor = monitor_factory(generation)
    listing = MagicMock()
    listing.json.return_value = {
        "workers": [
            {"url": "http://survivor:3002", "id": "keep"},
            {"url": "http://engine:3001", "id": "dead"},
        ]
    }
    get = MagicMock(return_value=listing)
    delete = MagicMock(
        side_effect=lambda *args, **kwargs: events.append("delete") or MagicMock()
    )
    monkeypatch.setattr(fault_tolerance.requests, "get", get)
    monkeypatch.setattr(fault_tolerance.requests, "delete", delete)
    monkeypatch.setattr(fake_ray, "kill", lambda actor: events.append("kill"))

    monitor._kill_engine(0)

    get.assert_called_once_with("http://127.0.0.1:3000/workers", timeout=CHECK_TIMEOUT)
    delete.assert_called_once_with(
        "http://127.0.0.1:3000/workers/dead", timeout=CHECK_TIMEOUT
    )
    assert events == ["delete", "shutdown", "kill"]
    assert generation.all_engines == [None]


def test_router_failure_does_not_prevent_process_cleanup(
    monitor_factory, fake_ray, monkeypatch
):
    engine = _FakeEngine()
    generation = _FakeGeneration([engine])
    generation._engine_urls = ["http://engine:3001"]
    monitor = monitor_factory(generation)
    monkeypatch.setattr(
        fault_tolerance.requests,
        "get",
        MagicMock(side_effect=requests.Timeout("router unavailable")),
    )
    monitor._kill_engine(0)
    assert engine.shutdown_count == 1
    assert fake_ray.killed == [engine]
    assert generation.all_engines == [None]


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


# ---------------------------------------------------------------------------
# Router registration of restarted engines
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("register_at_boot", [True, False])
def test_worker_joins_the_router_at_boot_only_when_asked(
    monkeypatch: pytest.MonkeyPatch, register_at_boot: bool
) -> None:
    worker_class = sglang_worker.SGLangGenerationWorker.__ray_metadata__.modified_class
    worker = object.__new__(worker_class)
    worker._compute_server_args = lambda dist_init_addr, nccl_port, host, port: {
        "node_rank": 0,
        "host": host,
        "port": port,
    }
    worker._launch_server_process = lambda server_args_dict: None
    post = MagicMock()
    listing = MagicMock()
    listing.json.return_value = {"workers": [{"url": "http://10.0.0.2:3001"}]}
    get = MagicMock(return_value=listing)
    monkeypatch.setattr(sglang_worker, "requests", SimpleNamespace(post=post, get=get))

    worker.init(
        dist_init_addr="10.0.0.2:3100",
        port=3001,
        nccl_port=3002,
        host="10.0.0.2",
        router_ip="127.0.0.1",
        router_port=3000,
        register_at_boot=register_at_boot,
    )
    assert post.call_count == get.call_count == int(register_at_boot)

    post.reset_mock()
    get.reset_mock()
    worker.register_with_router()
    post.assert_called_once_with(
        "http://127.0.0.1:3000/workers",
        json={"url": "http://10.0.0.2:3001", "worker_type": "regular"},
        timeout=sglang_worker.ROUTER_LISTING_TIMEOUT_S,
    )
    get.assert_called_once_with(
        "http://127.0.0.1:3000/workers",
        timeout=sglang_worker.ROUTER_LISTING_GET_TIMEOUT_S,
    )


def test_registration_wait_outlasts_the_workers_slowest_registration(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A router that is slow but within the worker's limits must not fail the refit."""
    worker_class = sglang_worker.SGLangGenerationWorker.__ray_metadata__.modified_class
    worker = object.__new__(worker_class)
    worker.node_rank, worker.router_ip, worker.router_port = 0, "127.0.0.1", 3000
    worker.server_base_url = "http://10.0.0.2:3001"
    now = [0.0]
    listed_at = []

    def answer_at_the_limit(timeout: float) -> MagicMock:
        # requests limits the connect and the read separately.
        now[0] += 2 * timeout - 0.01
        return MagicMock()

    def post(url: str, json: dict, timeout: float) -> MagicMock:
        response = answer_at_the_limit(timeout)
        # The router lists the worker just before the listing deadline.
        listed_at.append(now[0] + sglang_worker.ROUTER_LISTING_TIMEOUT_S - 0.6)
        return response

    def get(url: str, timeout: float) -> MagicMock:
        if now[0] < listed_at[0]:
            return MagicMock(**{"json.return_value": {"workers": []}})
        response = answer_at_the_limit(timeout)
        response.json.return_value = {"workers": [{"url": worker.server_base_url}]}
        return response

    def sleep(seconds: float) -> None:
        now[0] += seconds

    monkeypatch.setattr(sglang_worker, "requests", SimpleNamespace(post=post, get=get))
    monkeypatch.setattr(
        sglang_worker, "time", SimpleNamespace(monotonic=lambda: now[0], sleep=sleep)
    )

    worker.register_with_router()

    # Every limit was nearly used up, and the worker still got listed.
    assert now[0] > 3 * sglang_worker.ROUTER_LISTING_TIMEOUT_S
    assert now[0] < sglang_generation._ROUTER_REGISTRATION_TIMEOUT_S


def test_replacements_join_the_router_only_when_registered(
    monkeypatch: pytest.MonkeyPatch, fake_ray: _FakeRay
) -> None:
    monkeypatch.setattr(sglang_generation, "ray", fake_ray)
    monitor = _RecordingMonitor()
    gen = _make_generation(monitor)
    gen.needs_offload = False
    registered = []
    survivor = _FakeEngine()
    survivor.register_with_router = _RemoteMethod(lambda: registered.append("survivor"))
    replacement = _FakeEngine()
    replacement.register_with_router = _RemoteMethod(
        lambda: registered.append("replacement")
    )
    gen.all_engines = [None, survivor]
    boots = []

    # Patched on the class: a closure over ``gen`` stored on ``gen`` would be a
    # reference cycle that keeps this instance alive after the test.
    def restart(
        self: SGLangGeneration, port_cursors: dict[int, int], *, register_at_boot: bool
    ) -> tuple[list, dict[int, int]]:
        boots.append((set(self._unregistered_engine_ids), register_at_boot))
        self.all_engines[0] = replacement
        self.num_new_engines = 1
        return [], port_cursors

    monkeypatch.setattr(SGLangGeneration, "_start_engines", restart)
    SGLangGeneration._recover(gen)
    assert boots == [({0}, False)]
    assert registered == []

    monitor.events.clear()
    gen.register_recovered_engines()
    gen.register_recovered_engines()

    assert registered == ["replacement"]
    assert monitor.events == ["pause", "resume"]
    assert fake_ray.get_timeouts == [sglang_generation._ROUTER_REGISTRATION_TIMEOUT_S]
    assert gen._unregistered_engine_ids == frozenset()


def test_failed_registration_keeps_replacements_pending(
    monkeypatch: pytest.MonkeyPatch, fake_ray: _FakeRay
) -> None:
    monkeypatch.setattr(sglang_generation, "ray", fake_ray)
    monitor = _RecordingMonitor()
    gen = _make_generation(monitor)
    posts = []

    def register_with_router() -> None:
        posts.append("post")
        if len(posts) == 1:
            raise requests.HTTPError("router unavailable")

    gen.all_engines = [_FakeEngine(), _FakeEngine()]
    for engine in gen.all_engines:
        engine.register_with_router = _RemoteMethod(register_with_router)
    gen._unregistered_engine_ids = frozenset({0, 1})

    with pytest.raises(requests.HTTPError, match="router unavailable"):
        gen.register_recovered_engines()
    assert gen._unregistered_engine_ids == {0, 1}
    assert monitor.events == ["pause"]

    gen.register_recovered_engines()
    assert gen._unregistered_engine_ids == frozenset()
    assert monitor.events == ["pause", "pause", "resume"]


def test_registration_skips_a_slot_the_monitor_emptied(
    monkeypatch: pytest.MonkeyPatch, fake_ray: _FakeRay
) -> None:
    monkeypatch.setattr(sglang_generation, "ray", fake_ray)
    monitor = _RecordingMonitor()
    gen = _make_generation(monitor)
    registered = []
    replacement = _FakeEngine()
    replacement.register_with_router = _RemoteMethod(
        lambda: registered.append("replacement")
    )
    # A probe after the KV restore killed replacement 0 before the pause.
    gen.all_engines = [None, replacement]
    gen._unregistered_engine_ids = frozenset({0, 1})

    gen.register_recovered_engines()

    assert registered == ["replacement"]
    assert monitor.events == ["pause", "resume"]
    # Slot 0 is empty again, so the next ``_recover`` restarts and records it.
    assert gen._unregistered_engine_ids == frozenset()


def test_registration_fails_the_refit_when_the_monitor_emptied_every_slot(
    monkeypatch: pytest.MonkeyPatch, fake_ray: _FakeRay
) -> None:
    monkeypatch.setattr(sglang_generation, "ray", fake_ray)
    monitor = _RecordingMonitor()
    gen = _make_generation(monitor)
    # A probe after the KV restore killed the survivor and the replacement.
    gen.all_engines = [None, None]
    gen._unregistered_engine_ids = frozenset({0})

    with pytest.raises(RuntimeError, match="No SGLang engine survived the refit"):
        gen.register_recovered_engines()

    assert fake_ray.get_timeouts == []
    assert gen._unregistered_engine_ids == {0}
    assert monitor.events == ["pause"]


def test_pending_registrations_name_logical_engines(
    monkeypatch: pytest.MonkeyPatch, fake_ray: _FakeRay
) -> None:
    monkeypatch.setattr(sglang_generation, "ray", fake_ray)
    gen = _make_generation(_RecordingMonitor())
    gen.num_gpus_per_engine = 2  # two 1-GPU nodes per engine
    gen.needs_offload = False
    registered = []
    survivor = _FakeEngine()
    survivor.register_with_router = _RemoteMethod(lambda: registered.append("survivor"))
    replacement = _FakeEngine()
    replacement.register_with_router = _RemoteMethod(
        lambda: registered.append("replacement")
    )
    gen.all_engines = [survivor, _FakeEngine(), None, None]

    def restart(
        self: SGLangGeneration, port_cursors: dict[int, int], *, register_at_boot: bool
    ) -> tuple[list, dict[int, int]]:
        self.all_engines[2:] = [replacement, _FakeEngine()]
        self.num_new_engines = 2
        return [], port_cursors

    monkeypatch.setattr(SGLangGeneration, "_start_engines", restart)
    SGLangGeneration._recover(gen)
    assert gen._unregistered_engine_ids == {1}

    gen.register_recovered_engines()
    assert registered == ["replacement"]


def _stub_engine_boot(
    monkeypatch: pytest.MonkeyPatch, fake_ray: _FakeRay, gen: SGLangGeneration
) -> list[bool]:
    """Run the real ``_start_engines`` and port allocator on fake engine actors.

    Every port probe returns its cursor, as if all ports were free: the worst
    case for reuse. Returns the ``register_at_boot`` of each ``init``, in order.
    """
    flags = []

    def boot(*args: object, **kwargs: object) -> _FakeEngine:
        engine = _FakeEngine()
        engine._get_current_node_ip = _RemoteMethod(lambda: "10.0.0.2")
        engine._get_current_free_port = _RemoteMethod(
            lambda **kwargs: kwargs["start_port"]
        )
        engine.init = _RemoteMethod(
            lambda **kwargs: flags.append(kwargs["register_at_boot"])
        )
        return engine

    for module in (sglang_generation, ip_port_utils):
        monkeypatch.setattr(module, "ray", fake_ray)
    monkeypatch.setattr(
        sglang_generation,
        "make_actor_runtime_env",
        MagicMock(
            side_effect=AssertionError("the runtime env is built once, at construction")
        ),
    )
    monkeypatch.setattr(
        sglang_generation, "PlacementGroupSchedulingStrategy", lambda **kwargs: kwargs
    )
    monkeypatch.setattr(
        sglang_generation,
        "SGLangGenerationWorker",
        SimpleNamespace(options=lambda **options: SimpleNamespace(remote=boot)),
    )
    gen.cluster = SimpleNamespace(max_colocated_worker_groups=1)
    gen.num_gpus_per_node = 2
    gen.pg = None
    gen.pg_reordered_bundle_indices = [0, 1]
    gen.pg_reordered_gpu_ids = [0, 1]
    gen.rank_offset = 0
    gen.sglang_cfg = {
        "sglang_cfg": {"dp_size": 1, "sglang_server_config": {"num_gpus_per_engine": 1}}
    }
    gen.router_ip = "127.0.0.1"
    gen.router_port = 3000
    gen.all_engines = [None, None]
    gen._engine_urls = [None, None]
    gen._issued_serving_ports = set()
    gen._engine_runtime_env = {"py_executable": "python", "env_vars": {}}
    return flags


def test_replacements_never_reuse_a_serving_url(
    monkeypatch: pytest.MonkeyPatch, fake_ray: _FakeRay
) -> None:
    gen = _make_generation(None)
    gen.needs_offload = False
    flags = _stub_engine_boot(monkeypatch, fake_ray, gen)

    handles, _ = gen._start_engines({}, register_at_boot=True)
    fake_ray.get(handles)
    issued_urls = list(gen._engine_urls)
    for _ in range(2):
        gen.all_engines[0] = None
        SGLangGeneration._recover(gen)
        assert gen._engine_urls[0] not in issued_urls
        issued_urls.append(gen._engine_urls[0])

    assert flags == [True, True, False, False]
    assert len(gen._issued_serving_ports) == 4


def test_replacements_reuse_the_runtime_env_built_at_construction(
    monkeypatch: pytest.MonkeyPatch, fake_ray: _FakeRay
) -> None:
    gen = _make_generation(None)
    gen.needs_offload = False
    _stub_engine_boot(monkeypatch, fake_ray, gen)
    with monkeypatch.context() as driver:
        # The venv lookup copies this process's environment, raylet included.
        driver.setattr(
            sglang_generation,
            "make_actor_runtime_env",
            lambda _cls: {"env_vars": {"RAY_RAYLET_PID": os.environ["RAY_RAYLET_PID"]}},
        )
        driver.setenv("RAY_RAYLET_PID", "driver")
        driver.setenv("CUDA_VISIBLE_DEVICES", "0,1")
        gen._engine_runtime_env = sglang_generation._build_engine_runtime_env()
    # Recovery runs in the controller actor, whose environment differs.
    monkeypatch.setenv("RAY_RAYLET_PID", "actor")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "2")
    worker = MagicMock(wraps=sglang_generation.SGLangGenerationWorker)
    monkeypatch.setattr(sglang_generation, "SGLangGenerationWorker", worker)

    SGLangGeneration._recover(gen)

    env_vars = [
        options.kwargs["runtime_env"]["env_vars"]
        for options in worker.options.call_args_list
    ]
    assert env_vars == [gen._engine_runtime_env["env_vars"]] * 2
    assert env_vars[0]["RAY_RAYLET_PID"] == "driver"
    assert env_vars[0]["CUDA_VISIBLE_DEVICES"] == "0,1"


def test_stopping_fault_tolerance_during_a_refit_probe_starts_no_engine(
    monkeypatch: pytest.MonkeyPatch,
    fake_ray: _FakeRay,
    monitor_factory: Callable[..., RolloutHealthMonitor],
) -> None:
    """Teardown lands while a cancelled refit's thread is still in the liveness probe."""
    gen = _make_generation(None)
    del gen._recover
    gen.needs_offload = False
    _stub_engine_boot(monkeypatch, fake_ray, gen)
    probing, release = threading.Event(), threading.Event()

    def probe() -> bool:
        probing.set()
        release.wait(WAIT_TIMEOUT)
        return False

    survivor = _FakeEngine()
    gen.all_engines = [_FakeEngine(alive_fn=probe), survivor]
    gen._health_monitor = monitor_factory(gen)
    errors: list[Exception] = []

    def refit() -> None:
        try:
            gen.recover_updatable_engines()
        except Exception as exc:
            errors.append(exc)

    thread = threading.Thread(target=refit)
    thread.start()
    assert probing.wait(WAIT_TIMEOUT)
    gen.stop_fault_tolerance()
    release.set()
    thread.join(WAIT_TIMEOUT)

    assert not thread.is_alive()
    assert gen.all_engines == [None, survivor]
    assert [type(exc) for exc in errors] == [RuntimeError]


def test_stopping_fault_tolerance_during_engine_creation_shuts_that_engine_down(
    monkeypatch: pytest.MonkeyPatch,
    fake_ray: _FakeRay,
    monitor_factory: Callable[..., RolloutHealthMonitor],
) -> None:
    """Teardown lands while a refit thread is still creating a replacement actor."""
    gen = _make_generation(None)
    del gen._recover
    gen.needs_offload = False
    _stub_engine_boot(monkeypatch, fake_ray, gen)
    boot = sglang_generation.SGLangGenerationWorker.options().remote
    creating, release = threading.Event(), threading.Event()
    created: list[_FakeEngine] = []

    def slow_boot(*args: object, **kwargs: object) -> _FakeEngine:
        creating.set()
        release.wait(WAIT_TIMEOUT)
        created.append(boot(*args, **kwargs))
        return created[-1]

    monkeypatch.setattr(
        sglang_generation,
        "SGLangGenerationWorker",
        SimpleNamespace(options=lambda **options: SimpleNamespace(remote=slow_boot)),
    )
    monkeypatch.setattr(
        fault_tolerance.requests,
        "get",
        MagicMock(side_effect=requests.ConnectionError("no router in this test")),
    )
    survivor = _FakeEngine()
    gen.all_engines = [None, survivor]
    gen._health_monitor = monitor_factory(gen)

    thread = threading.Thread(target=gen.recover_updatable_engines)
    thread.start()
    assert creating.wait(WAIT_TIMEOUT)
    stopper = threading.Thread(target=gen.stop_fault_tolerance)
    stopper.start()
    # Without the start lock, stop returns here, before the new engine is stored.
    stopper.join(0.5)
    release.set()
    stopper.join(WAIT_TIMEOUT)
    thread.join(WAIT_TIMEOUT)

    assert not stopper.is_alive() and not thread.is_alive()
    assert gen.all_engines == [None, survivor]
    assert len(created) == 1 and fake_ray.killed == created


def test_a_copy_pickled_after_fault_tolerance_stops_can_restart_engines(
    monkeypatch: pytest.MonkeyPatch, fake_ray: _FakeRay
) -> None:
    """The driver stops fault tolerance before shipping the handle to the controller."""
    gen = _make_generation(None)
    del gen._recover
    gen.needs_offload = False
    _stub_engine_boot(monkeypatch, fake_ray, gen)
    gen.stop_fault_tolerance()

    copy = pickle.loads(pickle.dumps(gen))
    try:
        copy._health_monitor = _RecordingMonitor()
        SGLangGeneration._recover(copy)
        assert all(isinstance(engine, _FakeEngine) for engine in copy.all_engines)
    finally:
        assert copy.shutdown() is True
