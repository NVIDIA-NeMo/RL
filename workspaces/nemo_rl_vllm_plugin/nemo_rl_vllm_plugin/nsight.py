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

"""Deferred-capture nsight config for vLLM's inner workers, and the nsys options it reads.

The plugin runs early in every process vLLM starts, including the spawned EngineCore
process where ``RayExecutorV2`` builds the runtime_env for the inner ``RayWorkerProc``
workers. NeMo RL cannot reach that process with an in-process patch (``spawn`` starts a
fresh interpreter), so without this the inner workers launch with vLLM's stock always-on
nsight config (``worker_process_%p``, no capture-range) that never finalizes under the
teardown SIGKILL.

``install_inner_worker_nsight`` installs a deferred-capture config: tracing is gated by
the ``cudaProfilerStart/Stop`` NeMo RL fires over ``NRL_NSYS_PROFILE_STEP_RANGE``, and
``capture-range-end=stop`` makes nsys write each inner worker's report while the worker
is still running. NeMo RL's own workers (``nemo_rl.utils.nsys``) read the same options
from here, so both sides agree on them.
"""

import functools
import json
import logging
import os
import sys
from typing import Any

from nemo_rl_vllm_plugin import envs
from nemo_rl_vllm_plugin.patching import wrap
from nemo_rl_vllm_plugin.versions import Change

logger = logging.getLogger(__name__)

NRL_NSYS_PROFILE_STEP_RANGE = os.environ.get("NRL_NSYS_PROFILE_STEP_RANGE", "")


def parse_extra_options(raw: str) -> dict[str, Any]:
    """Parse NRL_NSYS_EXTRA_OPTIONS as a JSON object of nsys flag -> value.

    Empty string parses to an empty dict. Invalid JSON or non-object payloads raise
    so misconfiguration surfaces immediately rather than silently being ignored.
    A ``null`` value removes that flag from the built-in defaults
    (see ``apply_nsys_extra_options``).
    """
    if not raw:
        return {}
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError as e:
        raise ValueError(
            f"Failed to parse NRL_NSYS_EXTRA_OPTIONS as JSON: {e}. "
            "Expected a JSON object mapping nsys flag names (without leading --) to "
            'values, e.g. \'{"gpu-metrics-devices": "worker", "cuda-memory-usage": "true"}\'. '
            "See https://github.com/NVIDIA/NeMo-RL/tree/main/docs/nsys-profiling.md for more details."
        ) from e
    if not isinstance(parsed, dict):
        raise ValueError(
            f"NRL_NSYS_EXTRA_OPTIONS must be a JSON object, got {type(parsed).__name__}. "
            "See https://github.com/NVIDIA/NeMo-RL/tree/main/docs/nsys-profiling.md for more details."
        )
    return parsed


NRL_NSYS_EXTRA_OPTIONS: dict[str, Any] = parse_extra_options(
    os.environ.get("NRL_NSYS_EXTRA_OPTIONS", "")
)


# NRL_NSYS_EXTRA_OPTIONS value for the nsys GPU-metrics flag meaning "the GPU this
# worker runs on", e.g. {"gpu-metrics-devices": "worker"}. Only one nsys process can
# sample a GPU's metrics, and profiled workers see every GPU of their node, so one
# value for all workers collides. NeMo-RL resolves "worker" per profiled process.
GPU_METRICS_WORKER = "worker"
# nsys spells the flag --gpu-metrics-devices (--gpu-metrics-device in older releases).
_GPU_METRICS_FLAGS = ("gpu-metrics-devices", "gpu-metrics-device")


def worker_gpu_metrics_flag() -> str | None:
    """Return the GPU-metrics flag set to ``"worker"`` in NRL_NSYS_EXTRA_OPTIONS, if any."""
    for flag in _GPU_METRICS_FLAGS:
        if NRL_NSYS_EXTRA_OPTIONS.get(flag) == GPU_METRICS_WORKER:
            return flag
    return None


@functools.cache
def _gpu_id_probe() -> Any:
    """Ray task returning the GPU id Ray assigned to the current task's bundle."""
    import ray

    @ray.remote(num_gpus=1)
    def get_gpu_id() -> int | str:  # pragma: no cover
        return ray.get_gpu_ids()[0]

    return get_gpu_id


def get_bundle_gpu_id(placement_group: Any, bundle_index: int) -> int | str:
    """Return the GPU id Ray assigned to one placement-group bundle.

    A short task with a small GPU share (so it also fits next to colocated workers)
    scheduled into the bundle. This is the id a worker in that bundle gets from
    ``ray.get_gpu_ids()``.
    """
    import ray
    from ray.util.scheduling_strategies import PlacementGroupSchedulingStrategy

    return ray.get(
        _gpu_id_probe()
        .options(
            num_cpus=0,
            num_gpus=0.01,
            scheduling_strategy=PlacementGroupSchedulingStrategy(
                placement_group=placement_group,
                placement_group_bundle_index=bundle_index,
            ),
        )
        .remote()
    )


def set_worker_gpu_metrics_device(
    nsight_config: dict[str, Any], placement_group: Any, bundle_index: int
) -> None:
    """Point the ``"worker"`` GPU-metrics flag at the GPU of a placement-group bundle.

    That is the GPU Ray assigned to the bundle the worker is scheduled into, i.e. the
    GPU the worker runs on. No-op unless ``"worker"`` was requested.
    """
    flag = worker_gpu_metrics_flag()
    if flag is None:
        return
    nsight_config[flag] = str(get_bundle_gpu_id(placement_group, bundle_index))


def apply_nsys_extra_options(
    nsight_config: dict[str, Any], extra_options: dict[str, Any]
) -> dict[str, Any]:
    """Merge user nsys flags into ``nsight_config`` in place and return it.

    User keys override the built-in defaults; a ``None`` value (JSON ``null``) removes
    the key instead, e.g. ``{"cuda-graph-trace": null}`` drops that default flag.
    A ``"worker"`` GPU-metrics value is not copied; it is set per worker when the
    worker is created (``set_worker_gpu_metrics_device``).
    """
    for key, value in extra_options.items():
        if value is None or (key in _GPU_METRICS_FLAGS and value == GPU_METRICS_WORKER):
            nsight_config.pop(key, None)
        else:
            nsight_config[key] = value
    return nsight_config


def build_inner_nsight_config(gpu_metrics_per_worker: bool = False) -> dict[str, Any]:
    """Deferred-capture nsight config for vLLM's internal TP workers.

    Tracing starts/stops on the cudaProfilerStart/Stop that ``start/stop_gpu_profiling``
    send to every inner worker. ``capture-range-end=stop`` makes nsys write the report at
    the end of the profile range while the worker keeps running; ``wait=primary`` makes
    nsys wait only for the worker process, not for the child processes it spawns.
    With ``gpu_metrics_per_worker``, a ``"worker"`` GPU-metrics request stays in the
    config as a marker that ``_resolve_worker_gpu_metrics`` resolves for each inner
    worker.
    """
    nsight_config: dict[str, Any] = {
        "t": "cuda,cudnn,cublas,nvtx",
        "o": f"'vllm_tp_worker_{NRL_NSYS_PROFILE_STEP_RANGE}_%p'",
        "stop-on-exit": "true",
        "s": "none",
        "capture-range": "cudaProfilerApi",
        "capture-range-end": "stop",
        "cuda-graph-trace": "node",
        "wait": "primary",
    }
    apply_nsys_extra_options(nsight_config, NRL_NSYS_EXTRA_OPTIONS)
    flag = worker_gpu_metrics_flag()
    if gpu_metrics_per_worker and flag is not None:
        nsight_config[flag] = GPU_METRICS_WORKER
    return nsight_config


def _engine_owns_its_gpus(world_size: int) -> bool:
    """Whether a vLLM engine has its GPUs to itself (not colocated with training).

    Reads the per-inner-worker GPU request vLLM itself makes (``VLLM_RAY_PER_WORKER_GPUS``,
    set by NeMo RL in ``vllm_worker._load_model``), so the engine holds whole GPUs unless
    it shares them with colocated training workers.
    """
    from vllm.envs import VLLM_RAY_PER_WORKER_GPUS

    return VLLM_RAY_PER_WORKER_GPUS * world_size >= 1 - 1e-6


def _samples_worker_gpu_metrics(parallel_config: Any) -> bool:
    """Whether the inner workers of this engine sample their own GPU's metrics.

    True when ``{"gpu-metrics-devices": "worker"}`` is requested and the engine is not
    colocated with the training workers (they already sample the shared GPUs).
    """
    return worker_gpu_metrics_flag() is not None and _engine_owns_its_gpus(
        parallel_config.world_size
    )


def build_executor_nsight_config(parallel_config: Any) -> dict[str, Any]:
    """Inner-worker nsight config for vLLM's Ray executor.

    With ``{"gpu-metrics-devices": "worker"}`` in NRL_NSYS_EXTRA_OPTIONS, each inner
    worker samples the GPU it runs on (see ``_samples_worker_gpu_metrics``).
    """
    return build_inner_nsight_config(
        gpu_metrics_per_worker=_samples_worker_gpu_metrics(parallel_config)
    )


def _resolve_worker_gpu_metrics(options: dict[str, Any]) -> dict[str, Any]:
    """Return actor options whose ``"worker"`` GPU-metrics marker names the worker's GPU."""
    from ray.util.scheduling_strategies import PlacementGroupSchedulingStrategy

    flag = worker_gpu_metrics_flag()
    nsight_config = (options.get("runtime_env") or {}).get("nsight")
    if (
        flag is None
        or not isinstance(nsight_config, dict)
        or nsight_config.get(flag) != GPU_METRICS_WORKER
    ):
        return options
    # Copy: the runtime_env is shared by all inner workers of the engine.
    nsight_config = dict(nsight_config)
    strategy = options.get("scheduling_strategy")
    if (
        isinstance(strategy, PlacementGroupSchedulingStrategy)
        and strategy.placement_group_bundle_index >= 0
    ):
        set_worker_gpu_metrics_device(
            nsight_config,
            strategy.placement_group,
            strategy.placement_group_bundle_index,
        )
    else:
        # Not pinned to a bundle, so its GPU is unknown: do not sample.
        del nsight_config[flag]
    return {
        **options,
        "runtime_env": {**options["runtime_env"], "nsight": nsight_config},
    }


class _WorkerGpuMetricsRay:
    """``ray`` as used by a vLLM Ray executor module, resolving per-worker GPU metrics.

    Every actor creation (``ray.remote(cls).options(**options)``, as RayExecutorV2
    creates its inner workers) gets ``_resolve_worker_gpu_metrics`` applied to its
    options. Everything else is passed to ``ray`` unchanged.
    """

    def __init__(self, ray_module: Any):
        self._ray = ray_module

    def __getattr__(self, name: str) -> Any:
        return getattr(self._ray, name)

    def remote(self, *args: Any) -> Any:
        return _ActorClassWithWorkerGpuMetrics(self._ray.remote(*args))


class _ActorClassWithWorkerGpuMetrics:
    def __init__(self, actor_class: Any):
        self._actor_class = actor_class

    def __getattr__(self, name: str) -> Any:
        return getattr(self._actor_class, name)

    def options(self, **kwargs: Any) -> Any:
        return self._actor_class.options(**_resolve_worker_gpu_metrics(kwargs))


def _wrap_build_runtime_env(original: Any, executor_module: str) -> Any:
    def build_runtime_env(self):
        runtime_env = original(self)
        if self.parallel_config.ray_workers_use_nsight:
            # Built here so a bad NRL_NSYS_EXTRA_OPTIONS raises at executor startup.
            runtime_env["nsight"] = build_executor_nsight_config(self.parallel_config)
        elif isinstance(runtime_env.get("_nsight"), dict) and (
            _samples_worker_gpu_metrics(self.parallel_config)
        ):
            # Only the outer async vLLM worker is profiled; inner workers inherit its
            # config through vLLM's ray_runtime_env. Give them their own GPU's metrics.
            runtime_env["nsight"] = {
                **runtime_env.pop("_nsight"),
                str(worker_gpu_metrics_flag()): GPU_METRICS_WORKER,
            }
        else:
            return runtime_env
        if _samples_worker_gpu_metrics(self.parallel_config):
            # The inner workers share this runtime_env: resolve "worker" per actor.
            module = sys.modules[executor_module]
            if not isinstance(module.ray, _WorkerGpuMetricsRay):
                module.ray = _WorkerGpuMetricsRay(module.ray)
        return runtime_env

    return build_runtime_env


def install_inner_worker_nsight() -> None:
    """Install the deferred-capture inner-worker nsight config on RayExecutorV2.

    ``register()`` calls it in every vLLM process when ``NRL_NSYS_WORKER_PATTERNS`` is
    set. No fallback: if a vLLM upgrade moves RayExecutorV2, this raises instead of
    leaving the inner workers silently unprofiled.
    """
    from vllm.v1.executor.ray_executor_v2 import RayExecutorV2

    # The executor creates its inner workers through its own module's ``ray``.
    executor_module = RayExecutorV2.__module__
    if wrap(
        RayExecutorV2,
        "_build_runtime_env",
        lambda original: _wrap_build_runtime_env(original, executor_module),
    ):
        logger.info("Installed NeMo-RL deferred-capture nsight config on RayExecutorV2")


CHANGES = (
    Change(
        "deferred-capture nsight on vLLM's inner workers",
        by_vllm={
            ">=0.33,<0.34": install_inner_worker_nsight,
            ">=0.35,<0.36": install_inner_worker_nsight,
        },
        env=envs.NSYS_WORKER_PATTERNS,
    ),
)
