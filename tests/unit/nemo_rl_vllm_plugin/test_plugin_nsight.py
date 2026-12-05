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
import logging
import sys
import types
from unittest.mock import patch

import nemo_rl_vllm_plugin
import pytest
from nemo_rl_vllm_plugin.nsight import (
    _WorkerGpuMetricsRay,
    apply_nsys_extra_options,
    build_inner_nsight_config,
    install_inner_worker_nsight,
    set_worker_gpu_metrics_device,
    worker_gpu_metrics_flag,
)
from nemo_rl_vllm_plugin.patching import ORIGINAL_ATTR
from ray.util.scheduling_strategies import PlacementGroupSchedulingStrategy

V2_MODULE = "vllm.v1.executor.ray_executor_v2"
PLUGIN_LOGGER = "nemo_rl_vllm_plugin.nsight"
NSIGHT = "nemo_rl_vllm_plugin.nsight"


class _FakeRay:
    """Records the actor options a vLLM executor passes to ``ray``."""

    def __init__(self):
        self.options = []

    def remote(self, *args):
        recorded = self.options  # RayExecutorV2: ray.remote(cls).options(**options)
        return types.SimpleNamespace(options=lambda **kw: recorded.append(kw))

    def get(self, ref):
        return ref


@pytest.fixture
def fake_v2(monkeypatch):
    """Stub RayExecutorV2 (no GPU/vLLM needed) and enable NeMo-RL nsys profiling.

    The class is created per test and installed under its full module name, so the
    class-level patch never touches the real vLLM executor and nothing leaks.
    """

    class RayExecutorV2:
        def __init__(self, use_nsight=True, world_size=1):
            self.parallel_config = types.SimpleNamespace(
                ray_workers_use_nsight=use_nsight, world_size=world_size
            )

        def _build_runtime_env(self):
            return {"env_vars": {"KEEP": "1"}}

    module = types.ModuleType(V2_MODULE)
    module.RayExecutorV2 = RayExecutorV2
    module.ray = _FakeRay()
    RayExecutorV2.__module__ = V2_MODULE
    monkeypatch.setitem(sys.modules, V2_MODULE, module)
    # The plugin reads VLLM_RAY_PER_WORKER_GPUS from vllm.envs (absent without the vllm extra).
    envs = types.ModuleType("vllm.envs")
    envs.VLLM_RAY_PER_WORKER_GPUS = 1.0
    monkeypatch.setitem(sys.modules, "vllm.envs", envs)
    monkeypatch.setenv("NRL_NSYS_WORKER_PATTERNS", "*vllm*")
    return RayExecutorV2


def test_installs_deferred_capture_config_once(fake_v2, caplog):
    with (
        patch("nemo_rl_vllm_plugin.nsight.NRL_NSYS_PROFILE_STEP_RANGE", "1:3"),
        patch(
            "nemo_rl_vllm_plugin.nsight.NRL_NSYS_EXTRA_OPTIONS",
            {"t": "cuda-sw,nvtx", "cuda-graph-trace": None},
        ),
        caplog.at_level(logging.INFO, logger=PLUGIN_LOGGER),
    ):
        install_inner_worker_nsight()
        patched = fake_v2._build_runtime_env
        install_inner_worker_nsight()  # second load must not re-wrap
        assert fake_v2._build_runtime_env is patched
        # The nsight config is built when the executor builds the runtime_env, so the
        # call must stay inside the patch() block.
        runtime_env = fake_v2()._build_runtime_env()
    assert runtime_env["env_vars"] == {"KEEP": "1"}  # the original runtime_env survives
    nsight = runtime_env["nsight"]
    assert nsight["o"] == "'vllm_tp_worker_1:3_%p'"
    assert nsight["capture-range"] == "cudaProfilerApi"
    assert nsight["capture-range-end"] == "stop"
    assert nsight["wait"] == "primary"
    assert nsight["t"] == "cuda-sw,nvtx"
    assert "cuda-graph-trace" not in nsight
    installs = [r for r in caplog.records if r.name == PLUGIN_LOGGER]
    assert len(installs) == 1, [r.getMessage() for r in installs]


def test_runtime_env_untouched_without_nsight(fake_v2):
    install_inner_worker_nsight()
    assert fake_v2(use_nsight=False)._build_runtime_env() == {"env_vars": {"KEEP": "1"}}


def test_missing_v2_executor_fails_loudly(monkeypatch):
    """No silent fallback: if vLLM moves RayExecutorV2, a profiled run fails at startup."""
    monkeypatch.setenv("NRL_NSYS_WORKER_PATTERNS", "*vllm*")
    monkeypatch.setitem(sys.modules, V2_MODULE, None)  # import now raises ImportError
    with pytest.raises(ImportError):
        install_inner_worker_nsight()


WORKER_GPU_METRICS = {"gpu-metrics-devices": "worker", "cuda-memory-usage": "true"}


def _strategy(bundle_index):
    return PlacementGroupSchedulingStrategy(
        placement_group="pg", placement_group_bundle_index=bundle_index
    )


def test_inner_workers_sample_their_own_gpu(fake_v2, monkeypatch):
    """Each inner worker created with the shared runtime_env samples its bundle's GPU."""
    # Non-colocated TP=2 engine: 2 x 0.5 GPU per inner worker = whole GPUs.
    monkeypatch.setattr(sys.modules["vllm.envs"], "VLLM_RAY_PER_WORKER_GPUS", 0.5)
    module = sys.modules[V2_MODULE]
    fake_ray = module.ray
    with (
        patch("nemo_rl_vllm_plugin.nsight.NRL_NSYS_EXTRA_OPTIONS", WORKER_GPU_METRICS),
        patch(
            "nemo_rl_vllm_plugin.nsight.get_bundle_gpu_id",
            side_effect=lambda pg, bundle: {4: 2, 5: 3}[bundle],
        ),
    ):
        install_inner_worker_nsight()
        runtime_env = fake_v2(world_size=2)._build_runtime_env()
        assert runtime_env["nsight"]["gpu-metrics-devices"] == "worker"
        assert isinstance(module.ray, _WorkerGpuMetricsRay)
        fake_v2(
            world_size=2
        )._build_runtime_env()  # second executor in the same process
        assert not isinstance(module.ray._ray, _WorkerGpuMetricsRay)  # no double wrap
        # RayExecutorV2 creates each inner worker with the one shared runtime_env.
        for bundle in (4, 5):
            module.ray.remote(object).options(
                runtime_env=runtime_env, scheduling_strategy=_strategy(bundle)
            )
    devices = [
        o["runtime_env"]["nsight"]["gpu-metrics-devices"] for o in fake_ray.options
    ]
    assert devices == ["2", "3"]
    assert all(
        o["runtime_env"]["nsight"]["cuda-memory-usage"] == "true"
        for o in fake_ray.options
    )
    # The shared runtime_env keeps the marker; each worker got its own copy.
    assert runtime_env["nsight"]["gpu-metrics-devices"] == "worker"


def test_colocated_inner_workers_do_not_sample(fake_v2, monkeypatch):
    """An engine sharing its GPUs with the training workers leaves the GPUs to them."""
    # Colocated TP=2 engine: 2 x 0.25 GPU per inner worker.
    monkeypatch.setattr(sys.modules["vllm.envs"], "VLLM_RAY_PER_WORKER_GPUS", 0.25)
    module = sys.modules[V2_MODULE]
    fake_ray = module.ray
    with patch("nemo_rl_vllm_plugin.nsight.NRL_NSYS_EXTRA_OPTIONS", WORKER_GPU_METRICS):
        install_inner_worker_nsight()
        nsight = fake_v2(world_size=2)._build_runtime_env()["nsight"]
    assert "gpu-metrics-devices" not in nsight
    assert nsight["cuda-memory-usage"] == "true"
    assert module.ray is fake_ray


def test_inherited_outer_config_gets_worker_gpu_metrics(fake_v2, monkeypatch):
    """Only the outer async worker profiled: inner workers inherit its config (``_nsight``
    in vLLM's ray_runtime_env) and still sample their own GPU."""
    monkeypatch.setattr(sys.modules["vllm.envs"], "VLLM_RAY_PER_WORKER_GPUS", 0.5)
    module = sys.modules[V2_MODULE]
    outer = {"o": "'vllm_async_generation_worker_1:3_%p'", "t": "cuda-sw,nvtx"}
    monkeypatch.setattr(
        fake_v2, "_build_runtime_env", lambda self: {"_nsight": dict(outer)}
    )
    with patch("nemo_rl_vllm_plugin.nsight.NRL_NSYS_EXTRA_OPTIONS", WORKER_GPU_METRICS):
        install_inner_worker_nsight()
        runtime_env = fake_v2(use_nsight=False, world_size=2)._build_runtime_env()
    assert runtime_env == {"nsight": {**outer, "gpu-metrics-devices": "worker"}}
    assert isinstance(module.ray, _WorkerGpuMetricsRay)
    with patch("nemo_rl_vllm_plugin.nsight.NRL_NSYS_EXTRA_OPTIONS", {}):
        # Without the request the inherited config is left as it is.
        assert fake_v2(use_nsight=False, world_size=2)._build_runtime_env() == {
            "_nsight": outer
        }


def test_worker_gpu_metrics_ray_resolves_actor_options_and_delegates():
    """Only marked options are rewritten; unpinned workers do not sample; other calls pass through."""
    fake_ray = _FakeRay()
    wrapped = _WorkerGpuMetricsRay(fake_ray)
    shared = {"nsight": {"t": "cuda", "gpu-metrics-devices": "worker"}}
    with (
        patch("nemo_rl_vllm_plugin.nsight.NRL_NSYS_EXTRA_OPTIONS", WORKER_GPU_METRICS),
        patch("nemo_rl_vllm_plugin.nsight.get_bundle_gpu_id", return_value=1),
    ):
        actor_cls = wrapped.remote(object)
        actor_cls.options(
            num_gpus=0.5, scheduling_strategy=_strategy(1), runtime_env=shared
        )
        # Not pinned to a bundle: the GPU is unknown, so no GPU metrics.
        actor_cls.options(num_gpus=0.5, runtime_env=shared)
        # Options without the marker pass through as they are.
        plain = {"runtime_env": {"nsight": {"t": "cuda"}}}
        actor_cls.options(**plain)
        # Ray's "any bundle" index: not pinned, so the GPU is unknown -> no GPU metrics.
        actor_cls.options(
            num_gpus=0.5, scheduling_strategy=_strategy(-1), runtime_env=shared
        )
    assert fake_ray.options[0]["runtime_env"]["nsight"] == {
        "t": "cuda",
        "gpu-metrics-devices": "1",
    }
    assert fake_ray.options[1]["runtime_env"]["nsight"] == {"t": "cuda"}
    assert fake_ray.options[2] == plain
    assert fake_ray.options[3]["runtime_env"]["nsight"] == {"t": "cuda"}
    assert wrapped.get("ref") == "ref"


@pytest.mark.vllm
def test_real_executor_creates_workers_through_module_ray():
    """The plugin relies on vLLM creating each inner worker through the executor module's
    ``ray`` with the runtime_env from ``_build_runtime_env()`` and a per-worker
    scheduling strategy; fail at the vLLM bump if that changes."""
    import inspect

    from vllm.v1.executor import ray_executor_v2

    source = inspect.getsource(ray_executor_v2.RayExecutorV2._init_executor)
    assert getattr(ray_executor_v2, "ray", None) is not None
    assert "self._build_runtime_env()" in source
    assert "ray.remote(" in source
    assert ".options(" in source
    assert "PlacementGroupSchedulingStrategy(" in source
    assert "placement_group_bundle_index=" in source


@pytest.fixture
def supported_vllm(monkeypatch):
    """Report the supported vLLM version, so register() runs without the vllm extra."""
    monkeypatch.setattr(
        nemo_rl_vllm_plugin,
        "version",
        lambda _: nemo_rl_vllm_plugin.SUPPORTED_VLLM_VERSION,
    )


def test_register_skips_nsight_without_worker_patterns(
    fake_v2, monkeypatch, supported_vllm
):
    monkeypatch.delenv("NRL_NSYS_WORKER_PATTERNS")
    original = fake_v2._build_runtime_env
    nemo_rl_vllm_plugin.register()
    assert fake_v2._build_runtime_env is original


def test_register_installs_nsight(fake_v2, supported_vllm):
    """vLLM calls register() in every process; with profiling on it installs the config."""
    original = fake_v2._build_runtime_env
    nemo_rl_vllm_plugin.register()
    assert getattr(fake_v2._build_runtime_env, ORIGINAL_ATTR) is original


def test_bad_extra_options_fail_when_the_plugin_loads(
    fake_v2, monkeypatch, supported_vllm
):
    """A malformed NRL_NSYS_EXTRA_OPTIONS raises the parser's ValueError (with guidance)
    as soon as register() turns profiling on. vLLM does not catch errors raised inside a
    plugin's function, so every vLLM process fails at startup instead of running
    unprofiled."""
    monkeypatch.setenv("NRL_NSYS_EXTRA_OPTIONS", "not-json")
    # The module parses the variable at import: drop it so register() re-imports it.
    monkeypatch.delitem(sys.modules, NSIGHT)
    with pytest.raises(ValueError, match="Failed to parse NRL_NSYS_EXTRA_OPTIONS"):
        nemo_rl_vllm_plugin.register()


@pytest.mark.vllm
def test_real_ray_executor_v2_matches_stub_contract(monkeypatch):
    """The stub above mirrors private vLLM API; fail at the vLLM bump if it changes."""
    import inspect

    from vllm.v1.executor.ray_executor_v2 import RayExecutorV2

    assert "_build_runtime_env" in RayExecutorV2.__dict__
    assert list(inspect.signature(RayExecutorV2._build_runtime_env).parameters) == [
        "self"
    ]
    # Install on the real class; monkeypatch restores the original method.
    monkeypatch.setattr(
        RayExecutorV2, "_build_runtime_env", RayExecutorV2._build_runtime_env
    )
    original = RayExecutorV2._build_runtime_env
    install_inner_worker_nsight()
    patched = RayExecutorV2._build_runtime_env
    assert getattr(patched, ORIGINAL_ATTR) is original
    install_inner_worker_nsight()  # a second load must not wrap again
    assert RayExecutorV2._build_runtime_env is patched


@pytest.mark.vllm
def test_engine_owns_its_gpus_reads_vllm_setting(monkeypatch):
    """Colocation follows the per-worker GPU request vLLM makes for its inner workers."""
    import vllm.envs
    from nemo_rl_vllm_plugin.nsight import _engine_owns_its_gpus

    vllm.envs.disable_envs_cache()  # read the variable, not a value cached by another test
    monkeypatch.delenv("VLLM_RAY_PER_WORKER_GPUS", raising=False)
    assert _engine_owns_its_gpus(2)  # vLLM's default: 1.0 GPU per inner worker
    monkeypatch.setenv("VLLM_RAY_PER_WORKER_GPUS", "0.25")
    assert not _engine_owns_its_gpus(2)  # 0.25 x 2 < 1: shares its GPUs with training


def test_apply_nsys_extra_options_overrides_and_null_removes():
    """User keys override defaults in place; a None (JSON null) value removes the key."""
    cfg = {"t": "cuda", "cuda-graph-trace": "node"}
    out = apply_nsys_extra_options(
        cfg, {"t": "cuda-sw,nvtx", "cuda-graph-trace": None, "cpuctxsw": "none"}
    )
    assert out is cfg
    assert cfg == {"t": "cuda-sw,nvtx", "cpuctxsw": "none"}


def test_apply_nsys_extra_options_null_for_absent_key_is_noop():
    """Removing a key that is not set is a no-op."""
    cfg = {"t": "cuda"}
    assert apply_nsys_extra_options(cfg, {"cuda-graph-trace": None}) == {"t": "cuda"}


def test_build_inner_nsight_config_exact_defaults():
    """Inner-worker analogue of the outer key-set test: pins the default flags."""
    with (
        patch("nemo_rl_vllm_plugin.nsight.NRL_NSYS_PROFILE_STEP_RANGE", "2:5"),
        patch("nemo_rl_vllm_plugin.nsight.NRL_NSYS_EXTRA_OPTIONS", {}),
    ):
        cfg = build_inner_nsight_config()
    assert cfg == {
        "t": "cuda,cudnn,cublas,nvtx",
        "o": "'vllm_tp_worker_2:5_%p'",
        "stop-on-exit": "true",
        "s": "none",
        "capture-range": "cudaProfilerApi",
        "capture-range-end": "stop",
        "cuda-graph-trace": "node",
        "wait": "primary",
    }


def test_build_inner_nsight_config_applies_extra_options():
    """NRL_NSYS_EXTRA_OPTIONS overrides and null removal reach the inner config."""
    with (
        patch("nemo_rl_vllm_plugin.nsight.NRL_NSYS_PROFILE_STEP_RANGE", "1:2"),
        patch(
            "nemo_rl_vllm_plugin.nsight.NRL_NSYS_EXTRA_OPTIONS",
            {"t": "cuda-sw,nvtx", "cuda-graph-trace": None},
        ),
    ):
        cfg = build_inner_nsight_config()
    assert cfg["t"] == "cuda-sw,nvtx"
    assert "cuda-graph-trace" not in cfg


def test_build_inner_nsight_config_does_not_mutate_module_options():
    """Each call returns a fresh dict and leaves the parsed module options intact."""
    extras = {"t": "cuda-sw,nvtx", "cuda-graph-trace": None}
    with (
        patch("nemo_rl_vllm_plugin.nsight.NRL_NSYS_PROFILE_STEP_RANGE", "1:2"),
        patch("nemo_rl_vllm_plugin.nsight.NRL_NSYS_EXTRA_OPTIONS", extras),
    ):
        first = build_inner_nsight_config()
        second = build_inner_nsight_config()
    assert first == second and first is not second
    assert extras == {"t": "cuda-sw,nvtx", "cuda-graph-trace": None}


@pytest.mark.parametrize("flag", ["gpu-metrics-devices", "gpu-metrics-device"])
def test_worker_gpu_metrics_flag(flag):
    """Only the "worker" value of either flag spelling requests per-worker GPU metrics."""
    with patch("nemo_rl_vllm_plugin.nsight.NRL_NSYS_EXTRA_OPTIONS", {flag: "worker"}):
        assert worker_gpu_metrics_flag() == flag
    with patch("nemo_rl_vllm_plugin.nsight.NRL_NSYS_EXTRA_OPTIONS", {flag: "all"}):
        assert worker_gpu_metrics_flag() is None


def test_apply_nsys_extra_options_leaves_worker_gpu_metrics_unset():
    """ "worker" is resolved per worker at creation; any other value passes through."""
    cfg = apply_nsys_extra_options(
        {}, {"gpu-metrics-devices": "worker", "cuda-memory-usage": "true"}
    )
    assert cfg == {"cuda-memory-usage": "true"}
    cfg = apply_nsys_extra_options({}, {"gpu-metrics-devices": "all"})
    assert cfg == {"gpu-metrics-devices": "all"}


def test_set_worker_gpu_metrics_device():
    """The flag is set to the GPU Ray assigned to the worker's placement-group bundle."""
    pg = object()
    cfg = {"t": "cuda"}
    with (
        patch(
            "nemo_rl_vllm_plugin.nsight.NRL_NSYS_EXTRA_OPTIONS",
            {"gpu-metrics-devices": "worker"},
        ),
        patch(
            "nemo_rl_vllm_plugin.nsight.get_bundle_gpu_id", return_value=3
        ) as get_gpu,
    ):
        set_worker_gpu_metrics_device(cfg, pg, 7)
    get_gpu.assert_called_once_with(pg, 7)
    assert cfg == {"t": "cuda", "gpu-metrics-devices": "3"}


def test_set_worker_gpu_metrics_device_noop_without_request():
    """Without "worker" nothing is probed and the config is unchanged."""
    cfg = {"t": "cuda"}
    with (
        patch("nemo_rl_vllm_plugin.nsight.NRL_NSYS_EXTRA_OPTIONS", {}),
        patch("nemo_rl_vllm_plugin.nsight.get_bundle_gpu_id") as get_gpu,
    ):
        set_worker_gpu_metrics_device(cfg, object(), 0)
    get_gpu.assert_not_called()
    assert cfg == {"t": "cuda"}


@pytest.mark.parametrize("per_worker", [True, False])
def test_build_inner_nsight_config_worker_gpu_metrics_marker(per_worker):
    """The inner config keeps "worker" as a marker only when the executor resolves it."""
    with (
        patch("nemo_rl_vllm_plugin.nsight.NRL_NSYS_PROFILE_STEP_RANGE", "1:2"),
        patch(
            "nemo_rl_vllm_plugin.nsight.NRL_NSYS_EXTRA_OPTIONS",
            {"gpu-metrics-devices": "worker", "cuda-memory-usage": "true"},
        ),
    ):
        cfg = build_inner_nsight_config(gpu_metrics_per_worker=per_worker)
    assert cfg["cuda-memory-usage"] == "true"
    assert cfg.get("gpu-metrics-devices") == ("worker" if per_worker else None)
