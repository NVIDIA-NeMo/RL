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
import logging
import os
from typing import TYPE_CHECKING, Any, AsyncGenerator, Literal, Optional, cast

import ray
import torch
from ray.exceptions import RayError
from ray.util.scheduling_strategies import PlacementGroupSchedulingStrategy

from nemo_rl.distributed.batched_data_dict import BatchedDataDict
from nemo_rl.distributed.virtual_cluster import (
    DEFAULT_GENERATION_PORT_RANGE_HIGH,
    DEFAULT_GENERATION_PORT_RANGE_LOW,
    RayVirtualCluster,
    get_reordered_bundle,
)
from nemo_rl.distributed.worker_group_utils import get_nsight_config_if_pattern_matches
from nemo_rl.models.generation.interfaces import (
    GenerationDatumSpec,
    GenerationInterface,
    GenerationOutputSpec,
    reject_unenforceable_refit_deadline,
    verify_right_padding,
)
from nemo_rl.models.generation.sglang.config import (
    SGLangConfig,
    SGLangFaultToleranceConfig,
)
from nemo_rl.models.generation.sglang.fault_tolerance import RolloutHealthMonitor
from nemo_rl.models.generation.sglang.router_membership import (
    RouterMembershipActor,
    RouterMembershipError,
)
from nemo_rl.models.generation.sglang.sglang_router import _start_router
from nemo_rl.models.generation.sglang.sglang_worker import SGLangGenerationWorker
from nemo_rl.models.generation.sglang.utils.async_utils import AsyncLoopThread
from nemo_rl.models.generation.sglang.utils.http_utils import HttpClient
from nemo_rl.models.generation.sglang.utils.ip_port_utils import (
    _allocate_rollout_engine_addr_and_ports_normal,
    _format_v6_uri,
    serving_endpoints,
)
from nemo_rl.models.generation.sglang.utils.ray_utils import (
    NOSET_VISIBLE_DEVICES_ENV_VARS_LIST,
    Lock,
)
from nemo_rl.utils.nsys import wrap_with_nvtx_name
from nemo_rl.utils.venvs import make_actor_runtime_env
from nemo_rl.weight_sync.interfaces import WeightSynchronizer

if TYPE_CHECKING:
    from nemo_rl.algorithms.single_controller_utils.config import MasterConfig

logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("httpcore").setLevel(logging.WARNING)

logger = logging.getLogger(__name__)

# When a booted engine's server joins the router; see ``SGLangGeneration.__init__``.
Admission = Literal["after_refit", "on_boot"]


class RefitCommitError(RuntimeError):
    """A refit committed, but resuming or admitting at least one engine failed.

    Every engine already has the weights, so the transfer is not replayed.
    Every outcome is recorded before this is raised, and
    ``SGLangGeneration.shutdown`` still tries to retire every receipt and reap
    the engines.
    """


class SGLangGeneration(GenerationInterface):
    """The class to run rollout and convert rollout data to training data.

    This class owns the full rollout server topology: the placement group,
    the router subprocess, and every ``SGLangGenerationWorker`` Ray actor.
    The former ``ServerGroup`` dataclass has been folded in so there is a
    single source of truth for engine state.

    TODO: one sglang router(router ip, router port) --> different server group(eg: PD, different tp size, ...; each server group multiple engines/servsers with same settings)
    router + [[p, ..., p] [d, ..., d]] or router + [[tp = 2, ... tp = 2], ..., [tp = 8, ..., tp = 8]]
    """

    # The instance built here owns the engines, router and lock; a copy unpickled in
    # another process does not (see ``__getstate__``). Class default for shutdown().
    _owns_engines: bool = True

    @classmethod
    def validate_settings(cls, master_config: "MasterConfig") -> None:
        """Reject SingleController settings SGLang cannot honor.

        The SingleController pickles this handle into its actor, and the
        RolloutHealthMonitor thread cannot follow it (see ``__getstate__``).
        Fleet health tracks a worker group's shards, which SGLang does not have.
        SGLang workers cannot abort a refit, so a refit deadline is refused too.
        """
        generation_config = cast(SGLangConfig, master_config.policy["generation"])
        fault_tolerance = SGLangFaultToleranceConfig.model_validate(
            generation_config["sglang_cfg"]["sglang_fault_tolerance_config"]
        )
        if fault_tolerance.use_fault_tolerance:
            raise NotImplementedError(
                "SGLang fault tolerance is not supported on the SingleController: "
                "set policy.generation.sglang_cfg.sglang_fault_tolerance_config."
                "use_fault_tolerance to false. Support is tracked in "
                "https://github.com/NVIDIA-NeMo/RL/issues/5354."
            )
        if master_config.async_rl.generation_fleet_health.enabled:
            raise NotImplementedError(
                "async_rl.generation_fleet_health.enabled=true is not supported with "
                "policy.generation.backend='sglang'. Set "
                "async_rl.generation_fleet_health.enabled=false."
            )
        # The SGLang synchronizers never reach the check in
        # ``update_weights_from_collective``, so this is the only one on this path.
        reject_unenforceable_refit_deadline(
            "SGLang", master_config.async_rl.generation_fleet_health.refit_timeout_s
        )

    def __init__(
        self,
        cluster: RayVirtualCluster,
        sglang_cfg: SGLangConfig,
        *,
        admission: Admission,
    ):
        """Start the router, the engines and, with fault tolerance, the health monitor.

        Args:
            cluster: Virtual cluster whose placement group hosts the engines.
            sglang_cfg: SGLang generation config.
            admission: When a booted engine joins the router.
                ``"after_refit"`` admits it only after the refit that gives it
                the trainer's weights; use it whenever a weight synchronizer is
                attached. ``"on_boot"`` admits it at boot, on checkpoint
                weights, for generation without a trainer.
        """
        # __del__ also runs when validation or resource allocation fails.
        # Establish inert cleanup state before either can raise.
        self._health_monitor: RolloutHealthMonitor | None = None
        # Set by ``grpo.setup``; ``refit_policy_generation`` dispatches on it.
        self.weight_synchronizer: WeightSynchronizer | None = None
        self._async_loop: AsyncLoopThread | None = None
        self._http_client: HttpClient | None = None
        self.all_engines: list = []
        self._router_actor: ray.actor.ActorHandle | None = None
        self._membership: ray.actor.ActorHandle | None = None
        # URL -> last error, for dead engines the router may still list;
        # ``_recover`` retries them.
        self._unretired: dict[str, str] = {}
        # Logical engines the next refit commit admits (``after_refit``).
        self._pending_admission: set[int] = set()
        self.rollout_engine_lock: ray.actor.ActorHandle | None = None

        if admission not in ("after_refit", "on_boot"):
            raise ValueError(
                f"admission must be 'after_refit' or 'on_boot', got {admission!r}"
            )
        self._admission: Admission = admission

        fault_tolerance_config = SGLangFaultToleranceConfig.model_validate(
            sglang_cfg["sglang_cfg"]["sglang_fault_tolerance_config"]
        )
        self.cluster = cluster
        self.sglang_cfg = sglang_cfg
        # GenerationInterface consumers (create_weight_synchronizer, the refit
        # transports) read ``cfg``; keep the sglang-specific name as the alias.
        self.cfg = sglang_cfg
        self._async_loop = AsyncLoopThread()

        pgs = cluster._init_placement_groups(
            strategy="PACK",
            use_unified_pg=True,
        )
        self.pg = pgs[0]
        self.pg_reordered_bundle_indices, self.pg_reordered_gpu_ids, _ = (
            get_reordered_bundle(self.pg)
        )
        self._http_client = HttpClient(sglang_cfg)

        # --- Engine topology (formerly ``ServerGroup``) ------------------
        sglang_server_cfg = sglang_cfg["sglang_cfg"]["sglang_server_config"]
        gpus_per_engine = sglang_server_cfg["num_gpus_per_engine"]
        num_gpus_per_node = cluster.num_gpus_per_node
        num_gpu_per_engine_local = min(gpus_per_engine, num_gpus_per_node)
        num_engines = sglang_server_cfg["num_gpus"] // num_gpu_per_engine_local

        self.num_gpus_per_engine: int = gpus_per_engine
        self.num_gpus_per_node: int = num_gpus_per_node
        self.all_engines = [None] * num_engines
        # Keep endpoints outside actors so a dead or wedged actor can still be
        # removed from the router. Entries follow all_engines, including peers.
        self._engine_urls: list[str | None] = [None] * num_engines
        # It will be useful for future features which involve pd disaggregation, mixture sglang config setup
        self.rank_offset: int = 0
        self.gpu_offset: int = 0
        self.needs_offload: bool = sglang_server_cfg["needs_offload"]
        self.model_path: str | None = sglang_cfg["sglang_cfg"]["model_path"]

        # --- Weight-refit / fault-tolerance state ------------------------
        # Number of engines created by the most recent ``_start_engines``
        # call that the refit dispatch has not connected yet.
        self.num_new_engines: int = 0
        # Per node, where the next serving-port search starts. It only moves
        # up, so a replacement never reuses an earlier engine's URL.
        self._serving_port_floor: dict[int, int] = {}
        self.pause_generation_mode: str = sglang_server_cfg["pause_generation_mode"]

        # --- Router bootstrap --------------------------------------------
        # Resolved router endpoint is held only on the instance; we don't
        # mutate the caller's config dict.
        router_ip, router_port, router_actor = _start_router(
            sglang_cfg["sglang_cfg"].get("sglang_router_config") or {}
        )
        self.router_ip: str = router_ip
        self.router_port: int = router_port
        # Only set when ``_start_router`` actually spawned the router (i.e.
        # sglang_router_ip was not already configured). Kept so ``shutdown``
        # can terminate it cleanly.
        self._router_actor = router_actor
        # The only writer to the router; engines never add or remove themselves.
        self._membership = RouterMembershipActor.remote(router_ip, router_port)

        # --- Start engines -----------------------------------------------
        init_handles = self._start_engines()
        if init_handles:
            ray.get(init_handles)
        self._admit_or_defer(list(range(len(self.engines))))

        # Serializes weight-update broadcasts. Acquired per bucket by trainer
        # rank 0 in policy/utils.py; nothing on the generation side takes it.
        self.rollout_engine_lock = Lock.options(num_cpus=0, num_gpus=0).remote()

        if fault_tolerance_config.use_fault_tolerance:
            monitor = RolloutHealthMonitor(self, fault_tolerance_config)
            monitor.start()
            self._health_monitor = monitor

    # ------------------------------------------------------------------
    # Engine topology properties (formerly ``ServerGroup``)
    # ------------------------------------------------------------------
    @property
    def nodes_per_engine(self) -> int:
        return max(1, self.num_gpus_per_engine // self.num_gpus_per_node)

    @property
    def engines(self) -> list:
        """Node-0 engines only (one entry per logical engine)."""
        return self.all_engines[:: self.nodes_per_engine]

    @property
    def rollout_engines(self) -> list:
        """Alias for ``engines`` — node-0 engines across all servers / models."""
        return self.engines

    @property
    def engine_gpu_counts(self) -> list[int]:
        """Per-engine GPU count, parallel to ``engines``."""
        return [self.num_gpus_per_engine for _ in self.engines]

    @property
    def engine_gpu_offsets(self) -> list[int]:
        return [
            self.gpu_offset + j * self.num_gpus_per_engine
            for j in range(len(self.engines))
        ]

    def _start_engines(self) -> list:
        """Create actors for the empty slots, allocate their ports, and fire ``init``.

        Returns:
            The ``init`` ObjectRefs, not waited on.
        """
        num_gpu_per_engine = min(self.num_gpus_per_engine, self.num_gpus_per_node)
        pg = self.pg
        reordered_bundle_indices = self.pg_reordered_bundle_indices
        reordered_gpu_ids = self.pg_reordered_gpu_ids

        # Resolve the SGLang venv ONCE (mirrors the once-per-node RayWorkerBuilder path).
        sglang_runtime_env_base = make_actor_runtime_env(
            "nemo_rl.models.generation.sglang.sglang_worker.SGLangGenerationWorker"
        )
        sglang_runtime_env_base.update(
            get_nsight_config_if_pattern_matches("sglang_generation_worker")
        )

        local_all_engines = []
        for i in range(len(self.all_engines)):
            if self.all_engines[i] is not None:
                continue

            global_rank = self.rank_offset + i
            num_gpus = min(0.2, 1 / self.cluster.max_colocated_worker_groups)
            num_cpus = num_gpus

            gpu_index = self.gpu_offset + i * num_gpu_per_engine
            base_gpu_id = int(reordered_gpu_ids[gpu_index])

            scheduling_strategy = PlacementGroupSchedulingStrategy(
                placement_group=pg,
                placement_group_capture_child_tasks=True,
                placement_group_bundle_index=reordered_bundle_indices[gpu_index],
            )

            env_vars = {name: "1" for name in NOSET_VISIBLE_DEVICES_ENV_VARS_LIST} | {
                key: os.environ.get(key, default_val)
                for key, default_val in {
                    "SGLANG_JIT_DEEPGEMM_PRECOMPILE": "false",
                    "SGL_DISABLE_TP_MEMORY_INBALANCE_CHECK": "true",
                    "SGLANG_DISABLE_TP_MEMORY_INBALANCE_CHECK": "true",
                    "SGLANG_MEMORY_SAVER_CUDA_GRAPH": "true",
                    "SGLANG_BATCH_INVARIANT_OPS_ENABLE_MM_FALLBACK_VARIANT": "true",
                    "SGLANG_ENABLE_HEALTH_ENDPOINT_GENERATION": "false",
                    "SGLANG_ENABLE_STRICT_MEM_CHECK_DURING_IDLE": "false",
                }.items()
            }

            # Trainer and engine must agree on the NCCL transport; sglang's
            # scheduler subprocess defaults to NCCL_CUMEM_ENABLE=0.
            env_vars["NCCL_CUMEM_ENABLE"] = "0"

            # Explicitly pass CUDA_VISIBLE_DEVICES through to the engine actor so
            # all engines see the same global value (Ray would otherwise remap it
            # because we set the NOSET_* flags above).
            global_cvd = os.environ.get("CUDA_VISIBLE_DEVICES", None)
            if global_cvd:
                env_vars["CUDA_VISIBLE_DEVICES"] = global_cvd

            # Resolve the SGLang venv on every node and pin VIRTUAL_ENV /
            # UV_PROJECT_ENVIRONMENT so the actor (and its spawned children)
            # actually run inside the sglang venv instead of inheriting the
            # raylet's base venv (e.g. /opt/nemo_rl_venv inside the container).
            sglang_runtime_env = {
                **sglang_runtime_env_base,
                "env_vars": {**sglang_runtime_env_base["env_vars"], **env_vars},
            }

            actor_options = {
                "num_cpus": num_cpus,
                "num_gpus": num_gpus,
                "scheduling_strategy": scheduling_strategy,
                "runtime_env": sglang_runtime_env,
            }
            init_args = (self.num_gpus_per_node, self.sglang_cfg)
            init_kwargs = {
                "rank": global_rank,
                "base_gpu_id": base_gpu_id,
                "num_gpus_per_engine": self.num_gpus_per_engine,
            }

            # Create worker actor directly — sglang_worker.py uses lazy imports
            # so it's importable in SYSTEM env; the actor runs in sglang env.
            engine = SGLangGenerationWorker.options(**actor_options).remote(
                *init_args, **init_kwargs
            )

            local_all_engines.append((global_rank, engine))
            self.all_engines[i] = engine

        self.num_new_engines = len(local_all_engines)

        if self.num_new_engines == 0:
            return []

        # SGLang engine server/NCCL/dist_init ports come from the reserved
        # generation band (3000-4999 by default), below the ephemeral floor;
        # see the port layout in virtual_cluster.py.
        gen_port_low = self.sglang_cfg.get("port_range_low")
        if gen_port_low is None:
            gen_port_low = DEFAULT_GENERATION_PORT_RANGE_LOW
        gen_port_high = self.sglang_cfg.get("port_range_high")
        if gen_port_high is None:
            gen_port_high = DEFAULT_GENERATION_PORT_RANGE_HIGH
        occupied: set[tuple[str, int]] = set()
        if self._router_actor is None:
            # An external router can list URLs of other runs: never serve on one.
            occupied = serving_endpoints(ray.get(self._membership.listed_urls.remote()))
        addr_and_ports = _allocate_rollout_engine_addr_and_ports_normal(
            gpus_per_node=self.num_gpus_per_node,
            sglang_cfg=self.sglang_cfg,
            local_all_engines=local_all_engines,
            serving_port_floor=self._serving_port_floor,
            occupied=occupied,
            rank_offset=self.rank_offset,
            port_range_low=gen_port_low,
            port_range_high=gen_port_high,
        )

        for rank, _engine in local_all_engines:
            address = addr_and_ports[rank]
            self._engine_urls[rank - self.rank_offset] = (
                f"http://{_format_v6_uri(address['host'])}:{address['port']}"
            )

        init_handles = [
            engine.init.remote(**(addr_and_ports[rank]))
            for rank, engine in local_all_engines
        ]
        return init_handles

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def check_weights(self, action: str):
        """All node-0 engines across all servers / models."""
        return ray.get(
            [
                engine.check_weights.remote(action=action)
                for engine in self.engines
                if engine is not None
            ]
        )

    def _recover(self) -> None:
        """Recover dead engines, overlapping init."""
        if self._health_monitor is not None:
            # The serving probe is paused during training and refit. This
            # actor/process probe also works with weights and KV cache offloaded.
            self._health_monitor.check_liveness()
        for url in list(self._unretired):
            try:
                ray.get(self._membership.retire.remote(url))
            except (RouterMembershipError, RayError) as exc:
                self._unretired[url] = str(exc)
            else:
                del self._unretired[url]
        if self._unretired:
            raise RouterMembershipError(
                "Could not confirm that dead SGLang engines left the router: "
                + "; ".join(f"{url}: {error}" for url, error in self._unretired.items())
            )
        dead_indices = [
            i for i, engine in enumerate(self.all_engines) if engine is None
        ]
        if not dead_indices:
            # ``_start_engines`` rewrites ``num_new_engines`` unconditionally, so
            # calling it with nothing to restart would clear a count the refit
            # dispatch has not consumed yet. That count is what gates ``_connect``
            # in the weight synchronizer, and ``_connect`` is the only place the
            # transport is ever built -- clearing it on the first refit leaves
            # every rank silently no-oping the weight send for the rest of the run.
            return

        if self._health_monitor is not None:
            self._health_monitor.record_restart_attempts(dead_indices)

        handles = self._start_engines()
        if handles:
            ray.get(handles)

        assert self.num_new_engines == len(dead_indices), (
            "num_new_engines does not match dead_indices length"
        )
        self._admit_or_defer(sorted({i // self.nodes_per_engine for i in dead_indices}))

        # Replacement engines are freshly booted and still loading weights, so
        # give them the configured grace period before the monitor probes them.
        if self._health_monitor is not None:
            self._health_monitor.arm_first_wait()

        if self.needs_offload and dead_indices:
            new_engines = [self.all_engines[i] for i in dead_indices]
            ray.get(
                [
                    engine.release_memory_occupation.remote(tags=["weights"])
                    for engine in new_engines
                ]
            )
            ray.get(
                [
                    engine.release_memory_occupation.remote(tags=["kv_cache"])
                    for engine in new_engines
                ]
            )
            # The synchronizer onloads weights after recovery for all engines.
            # Resuming here too would onload a replacement twice.

    def get_updatable_engines(self) -> tuple[list, int, list[int], list[int]]:
        """Return engines eligible for weight updates."""
        return (
            self.engines,
            self.num_new_engines,
            self.engine_gpu_counts,
            self.engine_gpu_offsets,
        )

    def recover_updatable_engines(self) -> None:
        """Restart any dead rollout engines and update ``num_new_engines``."""
        # Resumed by prepare_for_generation; probing earlier races the weight stream.
        self._health_monitor.pause()

        self._recover()

    def _admit_or_defer(self, engine_ids: list[int]) -> None:
        """Admit booted engines now (``on_boot``) or at the next refit commit."""
        if self._admission == "on_boot":
            self._admit(engine_ids)
        else:
            self._pending_admission.update(engine_ids)

    def _admit(self, engine_ids: list[int]) -> None:
        """Admit logical engines' servers to the router through ``RouterMembership``."""
        if not engine_ids:
            return
        urls = [self._engine_urls[i * self.nodes_per_engine] for i in engine_ids]
        ray.get(self._membership.admit.remote(urls))

    def retire_from_router(self, rollout_engine_id: int) -> None:
        """Remove a logical engine's server from the router before it is reaped.

        The health monitor's kill path must reap the engine whatever the router
        does, so a failure is recorded, not raised. ``_recover`` retries the
        retirement at the next refit and raises while it stays unconfirmed;
        ``shutdown`` retries it too.
        """
        url = self._engine_urls[rollout_engine_id * self.nodes_per_engine]
        if url is None:
            return
        try:
            ray.get(self._membership.retire.remote(url))
        except (RouterMembershipError, RayError) as exc:
            logger.warning("Failed to retire %s from the router: %s", url, exc)
            self._unretired[url] = str(exc)

    def clear_updatable_num_new_engines(self):
        # Called by the refit dispatch once it has connected the new engines, so
        # the next refit does not treat them as new again.
        self.num_new_engines = 0

    def pause_generation(self, mode: str) -> None:
        """Pause generation on every node-0 engine.

        Args:
            mode: Pause mode forwarded to every engine.
        """
        engines = [e for e in self.engines if e is not None]
        if not engines:
            return
        ray.get([e.pause_generation.remote(mode=mode) for e in engines])

    def continue_generation(self) -> None:
        """Resume generation on every node-0 engine."""
        engines = [e for e in self.engines if e is not None]
        if not engines:
            return
        ray.get([e.continue_generation.remote() for e in engines])

    def pause_generation_for_refit(
        self, *, clear_cache: bool, timeout_s: Optional[float] = None
    ) -> bool:
        """Acknowledge the pause owned by the SGLang weight synchronizer.

        Both SGLang transports pause and flush KV inside ``sync_weights`` before
        transferring weights. This hook issues no RPC; returning True prevents
        callers from flushing again after the synchronizer resumes generation.
        The synchronizer always clears KV, including when ``clear_cache=False``.
        ``timeout_s`` does not add a deadline to that existing lifecycle.
        """
        del clear_cache, timeout_s
        return True

    def resume_generation_after_refit(
        self, *, timeout_s: Optional[float] = None
    ) -> bool:
        """Acknowledge that the SGLang synchronizer already resumed generation.

        This hook issues no RPC and adds no deadline; ``sync_weights`` owns the
        pause, cache flush, weight transfer, and resume as one lifecycle.
        """
        del timeout_s
        return True

    def begin_weight_update(self) -> None:
        """Open a weight-update session on every node-0 engine."""
        engines = [e for e in self.engines if e is not None]
        if not engines:
            return
        ray.get([e.begin_weight_update.remote() for e in engines])

    def end_weight_update(self) -> None:
        """Close a weight-update session and rebuild quantized kernel layouts."""
        engines = [e for e in self.engines if e is not None]
        if not engines:
            return
        ray.get([e.end_weight_update.remote() for e in engines])

    def shutdown(self) -> bool:
        if not self._owns_engines:
            return self._shutdown_client_copy()

        ok = True
        if self._health_monitor:
            self._health_monitor.stop()

        if self.weight_synchronizer is not None:
            # ``shutdown`` is reachable twice (explicit call + ``__del__``);
            # drop the handle so teardown stays one-shot.
            self.weight_synchronizer.shutdown()
            self.weight_synchronizer = None

        rollout_engine_lock = getattr(self, "rollout_engine_lock", None)
        if rollout_engine_lock is not None:
            try:
                ray.kill(rollout_engine_lock)
            except Exception as e:
                logger.warning(f"Rollout-engine lock terminate failed: {e}")
                ok = False
            del self.rollout_engine_lock

        # Leave the router before the servers stop. This also retries the
        # monitor's failed retirements.
        if self._membership is not None:
            try:
                ray.get(self._membership.close_admission.remote())
                ray.get(self._membership.retire_all.remote())
            except (RouterMembershipError, RayError) as e:
                logger.warning(f"Router retirement failed: {e}")
                ok = False

        engines = [e for e in self.all_engines if e is not None]
        if engines:
            try:
                ray.get([e.shutdown.remote() for e in engines])
            except Exception as e:
                logger.warning(f"Engine shutdown failed: {e}")
                ok = False
            self.all_engines = [None] * len(self.all_engines)

        if self._router_actor is not None:
            try:
                ray.get(self._router_actor.stop.remote())
                ray.kill(self._router_actor)
            except Exception as e:
                logger.warning(f"Router terminate failed: {e}")
                ok = False
            self._router_actor = None

        if self._membership is not None:
            try:
                ray.kill(self._membership)
            except RayError as e:
                logger.warning(f"Router membership terminate failed: {e}")
                ok = False
            self._membership = None

        if self._http_client is not None:
            try:
                if self._async_loop is not None:
                    self._async_loop.run(self._http_client.aclose())
                else:
                    self._http_client.shutdown()
            except Exception as e:
                logger.warning(f"HTTP client shutdown failed: {e}")
                ok = False
            self._http_client = None

        if self._async_loop is not None:
            try:
                self._async_loop.close()
            except Exception as e:
                logger.warning(f"AsyncLoopThread close failed: {e}")
                ok = False
            self._async_loop = None

        return ok

    def __del__(self) -> None:
        self.shutdown()

    def _shutdown_client_copy(self) -> bool:
        """Release only what this process created: the loop and HTTP client.

        The engines, router, router membership, lock and distributed POST
        actors belong to the driver's instance, whose ``shutdown`` terminates
        them.
        """
        ok = True
        if self._http_client is not None:
            try:
                if self._async_loop is not None:
                    self._async_loop.run(self._http_client.aclose_local())
            except Exception as e:
                logger.warning(f"HTTP client shutdown failed: {e}")
                ok = False
            self._http_client = None
        if self._async_loop is not None:
            try:
                self._async_loop.close()
            except Exception as e:
                logger.warning(f"AsyncLoopThread close failed: {e}")
                ok = False
            self._async_loop = None
        return ok

    # ------------------------------------------------------------------
    # Pickling -- the SingleController ships the generation handle into
    # its actor; the copy drives the same engines over fresh local clients.
    # ------------------------------------------------------------------
    def __getstate__(self) -> dict[str, Any]:
        """Drop the driver's event-loop thread; the copy does not own the engines.

        The engine, router, router membership and lock actor handles, the
        placement group and the config pickle as they are. ``HttpClient`` drops its own
        loop-bound ``httpx`` client. The health monitor cannot cross
        processes: its thread would keep restarting engines in this
        process while the copy still holds the dead handles.
        """
        if self._health_monitor is not None:
            raise NotImplementedError(
                "SGLangGeneration cannot be pickled with fault tolerance enabled: "
                "the RolloutHealthMonitor thread and the engines it restarts would "
                "stay in the driver process while the copy drives stale handles. "
                "Set sglang_fault_tolerance_config.use_fault_tolerance to false."
            )
        state = self.__dict__.copy()
        state["_async_loop"] = None
        state["_owns_engines"] = False
        return state

    def __setstate__(self, state: dict[str, Any]) -> None:
        """Restore a client copy with its own event-loop thread."""
        self.__dict__.update(state)
        self._async_loop = AsyncLoopThread()

    def _merge_stop_strings(self, batch_stop_strings) -> list[list[str]]:
        """Merge stop strings from config and batch.

        Args:
            batch_stop_strings: List of stop strings from batch (one per sample)

        Returns:
            List of merged stop strings (one per sample)
        """
        stop_set: set[str] = set()

        # Add stop strings from config
        if self.sglang_cfg.get("stop_strings"):
            stop_set.update(self.sglang_cfg["stop_strings"])

        # Merge stop strings from batch
        merged_stop_strings = []
        for sample_ss in batch_stop_strings:
            sample_stop_set = stop_set.copy()
            if sample_ss:
                if isinstance(sample_ss, str):
                    sample_stop_set.add(sample_ss)
                elif isinstance(sample_ss, list):
                    sample_stop_set.update(sample_ss)

            merged_stop_strings.append(list(sample_stop_set))

        return merged_stop_strings

    def _build_sampling_params(
        self,
        *,
        greedy: bool,
        max_new_tokens: int,
        stop_strings: list[str] | None = None,
    ) -> dict[str, Any]:
        """Build sampling parameters dictionary for SGLang API.

        Args:
            greedy: Whether to use greedy decoding (temperature=0.0)
            max_new_tokens: Max new tokens for this sample (already clamped by caller
                against ``context_length - input_length - 1``).
            stop_strings: Merged stop strings for this sample.

        Returns:
            Dictionary of sampling parameters compatible with SGLang API.
        """
        temperature = 0.0 if greedy else self.sglang_cfg["temperature"]
        top_k_cfg = self.sglang_cfg.get("top_k")
        top_k_val = 1 if greedy else (top_k_cfg if top_k_cfg is not None else -1)

        # Build sampling params dict first, then patch in optional fields so we
        # never reference ``sampling_params`` before it's bound.
        sampling_params: dict[str, Any] = {
            "temperature": temperature,
            "top_p": self.sglang_cfg.get("top_p", 1.0),
            "max_new_tokens": max_new_tokens,
            "no_stop_trim": True,
            "spaces_between_special_tokens": False,
        }

        if top_k_val != -1:
            sampling_params["top_k"] = top_k_val

        stop_token_ids = self.sglang_cfg.get("stop_token_ids")
        if stop_token_ids is not None:
            sampling_params["stop_token_ids"] = stop_token_ids

        if stop_strings is not None and len(stop_strings) > 0:
            sampling_params["stop"] = stop_strings

        return sampling_params

    @wrap_with_nvtx_name("sglang_genertion/generate")
    def generate(
        self, data: BatchedDataDict[GenerationDatumSpec], greedy: bool = False
    ) -> BatchedDataDict[GenerationOutputSpec]:
        """Generate a batch of data using Sglang generation.

        Args:
            data: BatchedDataDict containing input_ids and input_lengths tensors
            greedy: Whether to use greedy decoding instead of sampling

        Returns:
            BatchedDataDict conforming to GenerationOutputSpec:
                - output_ids: input + generated token IDs with proper padding
                - logprobs: Log probabilities for tokens
                - generation_lengths: Lengths of each response
                - unpadded_sequence_lengths: Lengths of each input + generated sequence
        """
        # Handle empty input case
        if len(data["input_ids"]) == 0:
            # Return empty BatchedDataDict with all required fields
            return BatchedDataDict[GenerationOutputSpec](
                {
                    "output_ids": torch.zeros((0, 0), dtype=torch.long),
                    "logprobs": torch.zeros((0, 0), dtype=torch.float),
                    "generation_lengths": torch.zeros(0, dtype=torch.long),
                    "unpadded_sequence_lengths": torch.zeros(0, dtype=torch.long),
                    "truncated": torch.zeros(0, dtype=torch.bool),
                }
            )

        input_ids = data["input_ids"]
        input_lengths = data["input_lengths"]
        batch_stop_strings: list[list[str]] = data.get("stop_strings", [])
        stop_strings = self._merge_stop_strings(batch_stop_strings)

        batch_size = len(input_lengths)
        padded_input_length = input_ids.size(1)
        context_length = self.sglang_cfg["sglang_cfg"]["context_length"]

        # verify inputs have correct padding
        verify_right_padding(data, pad_value=self.sglang_cfg["_pad_token_id"])

        # Build per-sample requests (each sample gets its own sampling params because
        # max_new_tokens is adjusted against the per-sample input length).
        sample_requests: list[tuple[int, dict[str, Any], list[int]]] = []
        skip_results: set[int] = set()
        skip_max_length = 0
        for i in range(batch_size):
            input_length = input_lengths[i].item()
            valid_input_ids = input_ids[i, :input_length].tolist()

            if context_length is not None:
                max_new_tokens = min(
                    self.sglang_cfg["max_new_tokens"],
                    context_length - input_length - 1,
                )
            else:
                max_new_tokens = self.sglang_cfg["max_new_tokens"]
            max_new_tokens = max(0, max_new_tokens)

            if max_new_tokens == 0:
                skip_results.add(i)
                skip_max_length = max(skip_max_length, input_length)
                continue

            sample_sampling_params = self._build_sampling_params(
                greedy=greedy,
                max_new_tokens=max_new_tokens,
                stop_strings=stop_strings[i] if i < len(stop_strings) else None,
            )
            sample_requests.append((i, sample_sampling_params, valid_input_ids))

        # Dispatch concurrently to the SGLang router with bounded concurrency.
        # Max concurrency = per-engine concurrency * number of engines.
        sglang_server_cfg = self.sglang_cfg["sglang_cfg"]["sglang_server_config"]
        max_concurrency = (
            sglang_server_cfg["sglang_server_concurrency"]
            * sglang_server_cfg["num_gpus"]
            // sglang_server_cfg["num_gpus_per_engine"]
        )

        semaphore = asyncio.Semaphore(max_concurrency)

        async def _bounded_generate_one_sample(
            idx: int, sp: dict[str, Any], ids: list[int]
        ):
            async with semaphore:
                return await self.generate_one_sample(sp, ids, idx)

        async def _dispatch_all() -> dict[int, tuple[list[int], list[float], bool]]:
            gathered = await asyncio.gather(
                *(
                    _bounded_generate_one_sample(idx, sp, ids)
                    for idx, sp, ids in sample_requests
                )
            )
            # generate_one_sample returns (index, tokens, logprobs, truncated).
            # Re-key by the original sample index so downstream code can look up
            # results directly without sorting.
            return {
                returned_idx: (new_tokens, new_logprobs, is_truncated)
                for returned_idx, new_tokens, new_logprobs, is_truncated in gathered
            }

        router_results: dict[int, tuple[list[int], list[float], bool]] = (
            self._async_loop.run(_dispatch_all()) if sample_requests else {}
        )

        # Process the outputs - preserve the original input padding structure.
        pad_token_id = self.sglang_cfg["_pad_token_id"]
        output_ids_list: list[torch.Tensor] = []
        logprobs_list: list[torch.Tensor] = []
        generation_lengths_list: list[int] = []
        unpadded_sequence_lengths_list: list[int] = []
        truncated_list: list[bool] = []

        # First pass: compute total_length as the max over all samples of
        # (input_length + generation_length). Skipped samples contribute only
        # their input_length (already tracked in ``skip_max_length``).
        max_length = skip_max_length
        for returned_idx, (returned_tokens, _, _) in router_results.items():
            sample_input_length = input_lengths[returned_idx].item()
            max_length = max(max_length, sample_input_length + len(returned_tokens))
        total_length = max(max_length, padded_input_length)

        # Second pass: materialize the output tensors, using a single set of
        # local variable names (``generation_length`` / ``unpadded_length`` are
        # always Python ints; tensor promotion happens only at the final stack).
        for i in range(batch_size):
            input_length = input_lengths[i].item()
            full_output = torch.full(
                (total_length,), pad_token_id, dtype=input_ids.dtype
            )
            full_logprobs = torch.zeros(total_length, dtype=torch.float32)
            full_output[:input_length] = input_ids[i][:input_length]

            if i in skip_results:
                generation_length = 0
                is_truncated = False
            else:
                new_tokens, new_logprobs, is_truncated = router_results[i]
                generation_length = len(new_tokens)
                if new_tokens:
                    full_output[input_length : input_length + generation_length] = (
                        torch.tensor(new_tokens, dtype=input_ids.dtype)
                    )
                if new_logprobs:
                    full_logprobs[input_length : input_length + len(new_logprobs)] = (
                        torch.tensor(new_logprobs, dtype=torch.float32)
                    )

            unpadded_length = input_length + generation_length
            output_ids_list.append(full_output)
            logprobs_list.append(full_logprobs)
            generation_lengths_list.append(generation_length)
            unpadded_sequence_lengths_list.append(unpadded_length)
            truncated_list.append(bool(is_truncated))

        return_data = BatchedDataDict[GenerationOutputSpec](
            {
                "output_ids": torch.stack(output_ids_list),
                "logprobs": torch.stack(logprobs_list),
                "generation_lengths": torch.tensor(
                    generation_lengths_list, dtype=torch.long
                ),
                "unpadded_sequence_lengths": torch.tensor(
                    unpadded_sequence_lengths_list, dtype=torch.long
                ),
                "truncated": torch.tensor(truncated_list, dtype=torch.bool),
            }
        )

        return return_data

    async def generate_async(
        self,
        data: BatchedDataDict[GenerationDatumSpec],
        greedy: bool = False,
    ) -> AsyncGenerator[tuple[int, BatchedDataDict[GenerationOutputSpec]], None]:
        """Generate a single sample using SGLang, yielding the result when ready.

        Args:
            data: BatchedDataDict with input_ids and input_lengths (batch_size must be 1)
            greedy: Whether to use greedy decoding instead of sampling

        Yields:
            Tuple of (original_index, BatchedDataDict conforming to GenerationOutputSpec)
        """
        # Handle empty input case
        if len(data["input_ids"]) == 0:
            return

        verify_right_padding(data, pad_value=self.sglang_cfg["_pad_token_id"])

        input_ids_batch = data["input_ids"]
        input_lengths_batch = data["input_lengths"]
        batch_size = input_ids_batch.shape[0]

        # Restrict to single-sample batches, matching the vLLM async contract.
        assert batch_size == 1, (
            f"generate_async is restricted to handle only single samples, "
            f"but received batch_size={batch_size}. Please handle batching outside this method."
        )

        sample_idx = 0
        input_length = input_lengths_batch[sample_idx].item()
        original_input_ids_single_row = input_ids_batch[sample_idx]
        device = original_input_ids_single_row.device
        dtype = original_input_ids_single_row.dtype
        pad_token_id = self.sglang_cfg["_pad_token_id"]

        # Clamp max_new_tokens against the per-sample remaining context window,
        # mirroring the logic in ``generate``.
        context_length = self.sglang_cfg["sglang_cfg"].get("context_length")
        if context_length is not None:
            max_new_tokens = min(
                self.sglang_cfg["max_new_tokens"],
                context_length - input_length - 1,
            )
        else:
            max_new_tokens = self.sglang_cfg["max_new_tokens"]
        max_new_tokens = max(0, max_new_tokens)

        # Short-circuit when there is no room left in the context window. Yield
        # a pure-input row (generation_length=0, truncated=False) without
        # touching the SGLang router.
        if max_new_tokens == 0:
            output_ids_single_item_batched = original_input_ids_single_row[
                :input_length
            ].unsqueeze(0)
            logprobs_single_item = torch.zeros(
                (1, input_length), dtype=torch.float32, device=device
            )
            empty_result = BatchedDataDict[GenerationOutputSpec](
                {
                    "output_ids": output_ids_single_item_batched,
                    "logprobs": logprobs_single_item,
                    "generation_lengths": torch.tensor(
                        [0], dtype=torch.long, device=device
                    ),
                    "unpadded_sequence_lengths": torch.tensor(
                        [input_length], dtype=torch.long, device=device
                    ),
                    "truncated": torch.tensor([False], dtype=torch.bool, device=device),
                }
            )
            yield (sample_idx, empty_result)
            return

        # Merge stop strings for this single sample.
        batch_stop_strings: list[list[str]] = data.get("stop_strings", [])
        stop_strings = self._merge_stop_strings(batch_stop_strings)
        per_sample_stop_strings = (
            stop_strings[sample_idx] if sample_idx < len(stop_strings) else None
        )

        sampling_params = self._build_sampling_params(
            greedy=greedy,
            max_new_tokens=max_new_tokens,
            stop_strings=per_sample_stop_strings,
        )

        valid_input_ids = original_input_ids_single_row[:input_length].tolist()

        # batch_size == 1, so no task fan-out / as_completed is needed. Just
        # await the single coroutine directly.
        _, new_tokens, new_logprobs, is_truncated = await self.generate_one_sample(
            sampling_params,
            valid_input_ids,
            sample_idx,
        )

        # Build the single-sample output tensor: [input | generated].
        generation_length = len(new_tokens)
        unpadded_length = input_length + generation_length

        output_ids_single_item = torch.full(
            (unpadded_length,), pad_token_id, dtype=dtype, device=device
        )
        output_ids_single_item[:input_length] = original_input_ids_single_row[
            :input_length
        ]
        # Logprobs: zeros for input tokens, raw floats at generated positions.
        logprobs_single_item = torch.zeros(
            (1, unpadded_length), dtype=torch.float32, device=device
        )

        if new_tokens:
            output_ids_single_item[input_length:unpadded_length] = torch.tensor(
                new_tokens, dtype=dtype, device=device
            )
        if new_logprobs:
            logprobs_single_item[0, input_length : input_length + len(new_logprobs)] = (
                torch.tensor(new_logprobs, dtype=torch.float32, device=device)
            )

        result_batch = BatchedDataDict[GenerationOutputSpec](
            {
                "output_ids": output_ids_single_item.unsqueeze(0),
                "logprobs": logprobs_single_item,
                "generation_lengths": torch.tensor(
                    [generation_length], dtype=torch.long, device=device
                ),
                "unpadded_sequence_lengths": torch.tensor(
                    [unpadded_length], dtype=torch.long, device=device
                ),
                "truncated": torch.tensor(
                    [bool(is_truncated)], dtype=torch.bool, device=device
                ),
            }
        )

        yield (sample_idx, result_batch)

    # ---------------------------------------------------------------------------
    # Compatible with parent class or old interfaces
    # ---------------------------------------------------------------------------
    def init_collective(
        self, ip: str, port: int, world_size: int, *, train_world_size: int
    ) -> list[ray.ObjectRef]:
        return []

    def prepare_refit_info(
        self, state_dict_info: Optional[dict[str, Any]]
    ) -> Optional[list[str]]:
        return None

    def update_weights_via_ipc_zmq(self) -> list[ray.ObjectRef]:
        return []

    def update_weights_from_collective(
        self, refit_timeout_s: Optional[float] = None
    ) -> list[ray.ObjectRef]:
        reject_unenforceable_refit_deadline("SGLang", refit_timeout_s)
        return []

    def _resume_memory(self, tags: list[str] | None) -> None:
        """Re-allocate the memory ``finish_generation`` released, if it did."""
        if not self.needs_offload:
            return
        engines = [e for e in self.engines if e is not None]
        if engines:
            ray.get([e.resume_memory_occupation.remote(tags=tags) for e in engines])

    def prepare_for_generation(self, *args: Any, **kwargs: Any) -> bool:
        """Wake workers up for colocated inference."""
        tags = kwargs.get("tags", None)
        self._resume_memory(tags)
        # The weights-only stage is mid-refit; only kv_cache can serve a probe.
        if self._health_monitor and (tags is None or "kv_cache" in tags):
            self._health_monitor.resume()

    def restore_kv_cache(self) -> None:
        """Re-allocate the KV cache during a refit, before its commit.

        Unlike ``prepare_for_generation(tags=["kv_cache"])`` this leaves the
        health monitor paused: ``commit_refit`` resumes it.
        """
        self._resume_memory(["kv_cache"])

    def commit_refit(self) -> None:
        """Resume serving, admit waiting engines, then resume the health monitor.

        The SGLang weight synchronizer calls this once every engine has the new
        weights and its KV cache. Each engine's resume is awaited on its own, so
        one failure cannot hide another, and a waiting engine is admitted only
        if it resumed.

        Raises:
            RefitCommitError: An engine failed to resume or to join the router.
                The monitor then stays paused.
        """
        live = [(i, e) for i, e in enumerate(self.engines) if e is not None]
        refs = [engine.continue_generation.remote() for _, engine in live]
        failures: list[str] = []
        resumed: set[int] = set()
        for (engine_id, _), ref in zip(live, refs):
            try:
                ray.get(ref)
            except RayError as exc:
                failures.append(f"engine {engine_id} did not resume: {exc}")
            else:
                resumed.add(engine_id)

        admit = sorted(self._pending_admission & resumed)
        # Never posted twice, whatever the outcome (see RouterMembership.admit).
        self._pending_admission -= set(admit)
        if admit:
            try:
                self._admit(admit)
            except (RouterMembershipError, RayError) as exc:
                failures.append(f"admitting engines {admit} failed: {exc}")

        if failures:
            raise RefitCommitError(
                "SGLang refit committed, but: " + "; ".join(failures)
            )
        if self._health_monitor is not None:
            self._health_monitor.resume()

    def finish_generation(self, *args: Any, **kwargs: Any) -> bool:
        """Sleep workers and reset prefix cache."""
        if self._health_monitor:
            self._health_monitor.pause()
        if not self.needs_offload:
            return
        tags = kwargs.get("tags", None)
        engines = [e for e in self.engines if e is not None]
        if not engines:
            return
        ray.get([e.release_memory_occupation.remote(tags=tags) for e in engines])

    def invalidate_kv_cache(self) -> bool:
        """Invalidate KV cache before weight updates (Megatron-style).

        Flushes the cache on every node-0 engine so stale KV entries are
        discarded before new weights land. Returns ``True`` iff every engine
        reports success.
        """
        engines = [e for e in self.engines if e is not None]
        if not engines:
            return True
        try:
            ray.get([e.invalidate_kv_cache.remote() for e in engines])
        except Exception as e:
            logger.error(f"[sglang refit] Error flushing SGLang caches: {e}")
            return False

        logger.info("[sglang refit] All SGLang server caches flushed successfully")
        return True

    # ---------------------------------------------------------------------------
    # Generate one sample helper
    # ---------------------------------------------------------------------------
    async def generate_one_sample(
        self,
        sampling_params,
        input_ids,
        index: int,
    ):
        """Generate using traditional SGLang router with token-based workflow."""
        url = f"http://{self.router_ip}:{self.router_port}/generate"

        # Prepare payload for sglang server
        payload = {
            "sampling_params": sampling_params,
            "return_logprob": True,
            "input_ids": input_ids,
        }

        output = await self._http_client.post(url, payload)

        if "output_token_logprobs" in output["meta_info"]:
            response_tokens = [
                item[1] for item in output["meta_info"]["output_token_logprobs"]
            ]
            response_log_probs = [
                item[0] for item in output["meta_info"]["output_token_logprobs"]
            ]
        else:
            response_tokens, response_log_probs = [], []

        # SGLang reports the termination reason under meta_info.finish_reason.type;
        # "length" means the decoder hit max_new_tokens before EOS.
        finish_reason = output["meta_info"].get("finish_reason") or {}
        response_truncated = finish_reason.get("type") == "length"

        return index, response_tokens, response_log_probs, response_truncated
