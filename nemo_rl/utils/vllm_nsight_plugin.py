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

"""Deferred-capture nsight config for vLLM's inner TP workers (run by NeMo RL's vLLM plugin).

NeMo RL's vLLM plugin (``nemo_rl.utils.vllm_plugin.register``) runs *early in every
process vLLM starts* -- including the spawned EngineCore subprocess where
``RayExecutorV2`` builds the runtime_env for the inner ``RayWorkerProc``
workers. NeMo-RL cannot reach that subprocess with an in-process monkey-patch
(``spawn`` = fresh interpreter, pristine vLLM import), so without this the inner
workers launch with vLLM's stock always-on nsight config (``worker_process_%p``,
no capture-range) that never finalizes under the teardown SIGKILL.

This plugin runs inside that subprocess and installs a deferred-capture nsight
config (``build_inner_nsight_config``), so tracing is gated by the
``cudaProfilerStart/Stop`` NeMo-RL fires over ``NRL_NSYS_PROFILE_STEP_RANGE``, and
``capture-range-end=stop`` makes nsys write each inner worker's report while the
worker is still running rather than at teardown. It is a no-op unless
``NRL_NSYS_WORKER_PATTERNS`` is set. ``vllm_worker.py`` checks at engine startup
that vLLM will load it.
"""

import logging
import os
import sys
from typing import Any

logger = logging.getLogger(__name__)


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
    from nemo_rl.utils.nsys import worker_gpu_metrics_flag

    return worker_gpu_metrics_flag() is not None and _engine_owns_its_gpus(
        parallel_config.world_size
    )


def build_executor_nsight_config(parallel_config: Any) -> dict[str, Any]:
    """Inner-worker nsight config for vLLM's Ray executor.

    With ``{"gpu-metrics-devices": "worker"}`` in NRL_NSYS_EXTRA_OPTIONS, each inner
    worker samples the GPU it runs on (see ``_samples_worker_gpu_metrics``).
    """
    from nemo_rl.utils.nsys import build_inner_nsight_config

    return build_inner_nsight_config(
        gpu_metrics_per_worker=_samples_worker_gpu_metrics(parallel_config)
    )


def _resolve_worker_gpu_metrics(options: dict[str, Any]) -> dict[str, Any]:
    """Return actor options whose ``"worker"`` GPU-metrics marker names the worker's GPU."""
    from ray.util.scheduling_strategies import PlacementGroupSchedulingStrategy

    from nemo_rl.utils.nsys import (
        GPU_METRICS_WORKER,
        set_worker_gpu_metrics_device,
        worker_gpu_metrics_flag,
    )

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


def register_nsight_inner_worker_profiling() -> None:
    """Install the inner-worker nsight config on RayExecutorV2.

    ``nemo_rl.utils.vllm_plugin.register`` calls it in every process vLLM starts.
    """
    # Runs in every vLLM process: check the raw env var (the workers' gate) instead of
    # importing nemo_rl.utils.nsys (torch, rich) when profiling is off.
    if not os.environ.get("NRL_NSYS_WORKER_PATTERNS"):
        return

    # No fallback: if a vLLM upgrade moves RayExecutorV2, this raises when profiling
    # is requested instead of leaving the inner workers silently unprofiled.
    from vllm.v1.executor.ray_executor_v2 import RayExecutorV2

    if getattr(RayExecutorV2, "_nrl_nsight_patched", False):
        return

    _orig_build_runtime_env = RayExecutorV2._build_runtime_env

    def _patched_build_runtime_env(self):
        runtime_env = _orig_build_runtime_env(self)
        if self.parallel_config.ray_workers_use_nsight:
            # Built here so a bad NRL_NSYS_EXTRA_OPTIONS raises at executor startup.
            runtime_env["nsight"] = build_executor_nsight_config(self.parallel_config)
        elif isinstance(runtime_env.get("_nsight"), dict) and (
            _samples_worker_gpu_metrics(self.parallel_config)
        ):
            # Only the outer async vLLM worker is profiled; inner workers inherit its
            # config through vLLM's ray_runtime_env. Give them their own GPU's metrics.
            from nemo_rl.utils.nsys import GPU_METRICS_WORKER, worker_gpu_metrics_flag

            runtime_env["nsight"] = {
                **runtime_env.pop("_nsight"),
                str(worker_gpu_metrics_flag()): GPU_METRICS_WORKER,
            }
        else:
            return runtime_env
        if _samples_worker_gpu_metrics(self.parallel_config):
            # The inner workers share this runtime_env: resolve "worker" per actor.
            module = sys.modules[RayExecutorV2.__module__]
            if not isinstance(module.ray, _WorkerGpuMetricsRay):
                module.ray = _WorkerGpuMetricsRay(module.ray)
        return runtime_env

    RayExecutorV2._build_runtime_env = _patched_build_runtime_env
    RayExecutorV2._nrl_nsight_patched = True
    logger.info("Installed NeMo-RL deferred-capture nsight config on RayExecutorV2")
