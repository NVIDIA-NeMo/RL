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

"""``GenerationInterface`` implementation backed by TRT-LLM.

Non-colocated: separate train / inference GPU sets, NCCL broadcast for
weight sync. Colocated: shares GPUs with the policy and uses sleep/wakeup
to time-multiplex GPU memory between training and inference phases.
"""

import asyncio
import os
from collections import defaultdict
from typing import TYPE_CHECKING, Any, AsyncGenerator, Literal, Optional, Union, cast

import numpy as np
import ray

from nemo_rl.distributed.batched_data_dict import BatchedDataDict, SlicedDataDict
from nemo_rl.distributed.named_sharding import NamedSharding
from nemo_rl.distributed.virtual_cluster import RayVirtualCluster
from nemo_rl.distributed.worker_groups import RayWorkerBuilder, RayWorkerGroup
from nemo_rl.models.generation.disagg_layout import (
    plan_engines,
    resolve_disagg_layout,
)
from nemo_rl.models.generation.interfaces import (
    GenerationDatumSpec,
    GenerationInterface,
    GenerationOutputSpec,
    reject_unenforceable_refit_deadline,
)
from nemo_rl.models.generation.trtllm.config import (
    TrtllmConfig,
    replica_width,
    resolve_disagg_server_config,
    role_engine_config,
    role_tensor_parallel_size,
    validate_trtllm_kv_cache_config,
)

if TYPE_CHECKING:
    from nemo_rl.algorithms.single_controller_utils.config import MasterConfig
    from nemo_rl.data_plane.interfaces import DataPlaneConfig


class TrtllmGeneration(GenerationInterface):
    """TRT-LLM generation backend (requires trtllm_cfg.async_engine=true)."""

    @classmethod
    def validate_settings(cls, master_config: "MasterConfig") -> None:
        """Reject SingleController options TRT-LLM has no backend support for.

        SC drives TRT-LLM as a fixed, non-colocated fleet over the existing
        HTTP (and PD frontend) and collective weight-update paths. Per-shard
        quarantine/restart and the generation router need backend hooks
        TRT-LLM does not implement, and token capture is hosted only by the PD
        frontends, so these fail here, before any worker reserves GPUs, rather
        than at the first refit or rollout.
        """
        generation = cast(TrtllmConfig, master_config.policy["generation"])
        trtllm_cfg = generation["trtllm_cfg"]
        if not trtllm_cfg.get("async_engine"):
            raise ValueError("SC TRT-LLM requires trtllm_cfg.async_engine=true")
        if generation["colocated"]["enabled"]:
            raise ValueError("SC TRT-LLM requires non-colocated generation")
        fleet = master_config.async_rl.generation_fleet_health
        if fleet.enabled or fleet.restart_dead_shards:
            raise NotImplementedError(
                "SC TRT-LLM requires a fixed fleet: disable "
                "async_rl.generation_fleet_health.enabled and restart_dead_shards"
            )
        reject_unenforceable_refit_deadline("SC TRT-LLM", fleet.refit_timeout_s)
        if master_config.token_capture.enabled:
            # Deferred: router_replay imports nemo_rl.models.policy, which
            # imports this package.
            from nemo_rl.models.megatron.router_replay import router_replay_enabled

            disagg = resolve_disagg_layout(generation)
            if not (disagg.enabled and disagg.frontend_tokenize):
                raise NotImplementedError(
                    "SC TRT-LLM token capture is hosted by the PD disagg frontends: "
                    "set policy.generation.disaggregation.enabled=true and "
                    "frontend_tokenize=true"
                )
            if generation.get("top_logprobs"):
                raise NotImplementedError(
                    "SC TRT-LLM token capture does not stage sampler top-k "
                    "log-probs; set policy.generation.top_logprobs=0"
                )
            if router_replay_enabled(master_config.policy):
                raise NotImplementedError(
                    "SC TRT-LLM does not report routed experts; disable "
                    "policy.router_replay"
                )
        if master_config.async_rl.generation_router.enabled:
            raise NotImplementedError(
                "SC TRT-LLM serves NeMo-Gym through its own servers (PD frontends "
                "under disaggregation); disable async_rl.generation_router"
            )
        # Read the raw flag, not should_use_nemo_gym(): that helper asserts on
        # the HTTP-server prerequisites, and this check owns those messages.
        use_nemo_gym = bool(master_config.env.get("should_use_nemo_gym"))
        if resolve_disagg_layout(generation).enabled and not use_nemo_gym:
            raise ValueError(
                "SC TRT-LLM PD disaggregation requires the NeMo-Gym HTTP rollout "
                "path (env.should_use_nemo_gym=true): the direct token path "
                "would bypass the disagg frontends"
            )
        if use_nemo_gym and not trtllm_cfg.get("expose_http_server"):
            raise ValueError("SC NeMo-Gym requires trtllm_cfg.expose_http_server=true")
        if trtllm_cfg.get("in_flight_weight_updates"):
            trtllm_recompute = bool(
                trtllm_cfg.get("recompute_kv_cache_after_weight_updates")
            )
            async_recompute = (
                master_config.async_rl.recompute_kv_cache_after_weight_updates
            )
            if trtllm_recompute != async_recompute:
                raise ValueError(
                    "async_rl.recompute_kv_cache_after_weight_updates="
                    f"{async_recompute} conflicts with "
                    "policy.generation.trtllm_cfg."
                    f"recompute_kv_cache_after_weight_updates={trtllm_recompute} "
                    "when trtllm_cfg.in_flight_weight_updates=true: the two must agree."
                )

    @staticmethod
    def init_cluster_placement_groups(
        cluster: RayVirtualCluster,
        config: TrtllmConfig,
    ) -> None:
        """Pre-initialize placement groups matching TRT-LLM's topology."""
        trtllm_cfg = config["trtllm_cfg"]
        disagg = resolve_disagg_layout(config)
        engine_tp = trtllm_cfg["tensor_parallel_size"]
        if disagg.enabled:
            engine_tp = max(
                role_tensor_parallel_size(config, role)
                for role in ("prefill", "decode")
            )
        pp = trtllm_cfg.get("pipeline_parallel_size", 1)
        assert pp == 1, (
            "TRT-LLM backend does not support pipeline parallelism yet "
            f"(pipeline_parallel_size={pp}, must be 1)."
        )
        # GPUs held by the *widest single engine*. Deliberately not a replica's
        # width: this decides use_unified_pg, which exists so one tied worker
        # group can take bundles across nodes, and the tied group is an engine
        # (_get_tied_worker_bundle_indices slices per engine). A replica is not
        # a scheduling unit -- its engines are independent actor groups talking
        # over HTTP and the KV transceiver, so it may span nodes, and we only
        # soft-pin it for locality. Sizing this by the replica would push
        # node-local layouts (e.g. 4 x TP2 engines on 4-GPU nodes) into a
        # unified PG for nothing.
        widest_engine_gpus = engine_tp * pp
        colocated = bool(config.get("colocated", {}).get("enabled", False))

        # Colocated time-multiplexes the GPUs: engines sleep (dropping the whole
        # KV pool) while the policy trains. Disaggregation cannot survive that --
        # a replica's prefill and decode engines must be resident *at the
        # same time* for the transceiver to hand a prefilled cache over, and the
        # disagg servers hold HTTP connections to engines that would be asleep.
        # Reject the combination instead of hanging on the first request after a
        # sleep.
        assert not (disagg.enabled and colocated), (
            "PD disaggregation requires non-colocated generation: colocated mode "
            "sleeps the engines between rollouts, which drops the KV cache the "
            "transceiver needs. Set colocated.enabled=false or "
            "generation.disaggregation.enabled=false."
        )

        needs_cross_node = widest_engine_gpus > cluster.num_gpus_per_node
        assert not (needs_cross_node and colocated), (
            "TRT-LLM cross-node tensor parallelism is only supported for "
            "non-colocated generation."
        )

        cluster._init_placement_groups(
            strategy=None if colocated else "PACK",
            use_unified_pg=needs_cross_node,
        )

    def __init__(
        self,
        cluster: RayVirtualCluster,
        config: TrtllmConfig,
        name_prefix: str = "trtllm_policy",
        workers_per_node: Optional[Union[int, list[int]]] = None,
    ):
        self.cfg = config
        self.tp_size = self.cfg["trtllm_cfg"]["tensor_parallel_size"]
        # Validated once here rather than per access: every disagg default
        # lives on the schema, so the rest of this class reads attributes
        # instead of re-deriving a default per key.
        self._disagg_cfg = resolve_disagg_layout(config)
        self._disagg_server_cfg = resolve_disagg_server_config(config)

        # Per-engine role and TP width, in engine order -- the single source of
        # truth for how the cluster is sliced. Without disaggregation every
        # engine is identical; under it, each replica contributes its prefill
        # engines followed by its decode engines.
        (
            self._engine_roles,
            self._engine_tps,
            self.num_replicas,
        ) = self._plan_engines(cluster.world_size())
        # DP keeps its general meaning -- the number of independent rollout
        # shards, i.e. replicas. It is deliberately *not* the engine count:
        # under disaggregation a replica is several engines, and overloading
        # "dp" to mean engines is what makes the two concepts collide.
        self.dp_size = self.num_replicas
        self.num_engines = len(self._engine_tps)

        # GPUs held by the widest single engine; see
        # init_cluster_placement_groups for why this is per engine, not per
        # replica.
        self.widest_engine_gpus = max(self._engine_tps)

        assert sum(self._engine_tps) == cluster.world_size(), (
            f"Engine layout needs {sum(self._engine_tps)} GPUs "
            f"({self._engine_tps}) but the cluster has {cluster.world_size()}."
        )

        validate_trtllm_kv_cache_config(self.cfg)

        # MoE: TRT-LLM partitions TP on MoE layers into moe_tp x moe_ep, so the
        # product must equal that engine's TP width. Validate here to fail fast
        # -- the LLM constructor would otherwise raise a less actionable error
        # deep inside the engine. Under disaggregation this is per role, since
        # both TP and the MoE split can differ between prefill and decode.
        if self._disagg_cfg.enabled:
            engine_configs = [
                (f"trtllm_cfg.{role}_engine", role_engine_config(self.cfg, role))
                for role in ("prefill", "decode")
            ]
        else:
            engine_configs = [("trtllm_cfg", self.cfg["trtllm_cfg"])]

        for label, kwargs in engine_configs:
            m_tp = kwargs.get("moe_tensor_parallel_size")
            m_ep = kwargs.get("moe_expert_parallel_size")
            if m_tp is None and m_ep is None:
                continue
            product = (m_tp or 1) * (m_ep or 1)
            engine_tp = int(kwargs["tensor_parallel_size"])
            assert product == engine_tp, (
                f"{label}: moe_tensor_parallel_size ({m_tp}) * "
                f"moe_expert_parallel_size ({m_ep}) = {product} must equal "
                f"tensor_parallel_size ({engine_tp})."
            )

        missing_keys = [k for k in TrtllmConfig.__required_keys__ if k not in self.cfg]
        if "model_name" not in self.cfg:
            missing_keys.append("model_name")
        assert not missing_keys, f"TrtllmConfig missing keys: {missing_keys}"

        # [data_parallel, tensor_parallel] = [replicas, GPUs per replica]. A
        # replica is the unit data is actually parallelised over -- one rollout
        # shard, one URL -- and its GPU span tiles the cluster exactly, so the
        # grid is rectangular by construction with no special case for
        # asymmetric per-role TP. Without disaggregation a replica is a single
        # engine, so this is the usual arange(world).reshape(dp, tp).
        #
        # Under disaggregation the second axis spans a whole replica, not one
        # engine's TP group, so get_axis_size("tensor_parallel") is not any
        # engine's TP width -- read self._engine_tps for that. Nothing
        # dispatches on the axis: per-engine fan-out goes through
        # _run_on_engines, and the two grid-driven worker-group calls sit
        # behind _assert_direct_dispatch_allowed, which disaggregation rejects.
        world_size = sum(self._engine_tps)
        self.sharding_annotations = NamedSharding(
            layout=np.arange(world_size).reshape(self.num_replicas, -1),
            names=["data_parallel", "tensor_parallel"],
        )

        self.colocated_enabled = bool(self.cfg["colocated"]["enabled"])
        self.async_engine = bool(self.cfg["trtllm_cfg"].get("async_engine", False))
        # One disagg server actor and one URL per replica; stay empty unless
        # disaggregation is on. See _start_disagg_servers.
        self._disagg_actors: list[ray.actor.ActorHandle] = []
        self._disagg_server_urls: list[Optional[str]] = []
        # The synchronous TRT-LLM engine path is no longer supported: only the
        # async worker wires up colocated sleep/wakeup, IPC-ZMQ refit, and
        # per-sample streaming. Fail loudly at setup rather than silently
        # running a half-supported path.
        assert self.cfg["trtllm_cfg"].get("async_engine", False), (
            "TRT-LLM backend requires trtllm_cfg.async_engine=true; the "
            "synchronous engine path (async_engine=false) is no longer supported."
        )

        self.init_cluster_placement_groups(cluster, config)

        # Engines differ from one another only under disaggregation, so the
        # explicit bundle list (which fixes engine order) is only required
        # there; a uniform run keeps the original workers_per_node path.
        use_explicit_bundles = self.widest_engine_gpus > 1 or self._disagg_cfg.enabled
        node_bundle_indices = (
            self._get_tied_worker_bundle_indices(cluster)
            if use_explicit_bundles
            else None
        )
        # Global rank of each engine's model owner, in engine order -- the list
        # every per-engine call is dispatched on (see _run_on_engines). The
        # worker group hands bundle_indices (the "you build the AsyncLLM"
        # signal) to each tied group's local rank 0 and assigns ranks in bundle
        # order, so the owners are the prefix sums of the tied group widths.
        # Derived from the very bundle split handed to the worker group so
        # engine fan-out cannot drift from it; the worker group's DP leaders are
        # a strict subset of these (one per replica) and stop coinciding with
        # them under disaggregation, which is why engine fan-out keeps its own
        # list.
        engine_widths = (
            [len(indices) for _, indices in node_bundle_indices]
            if node_bundle_indices is not None
            # No explicit bundles means every engine is one worker of its own.
            else [1] * self.num_engines
        )
        assert engine_widths == self._engine_tps, (
            f"Bundle split gives engine widths {engine_widths} but the engine "
            f"layout expects {self._engine_tps}; every per-engine kwarg would "
            "land on the wrong engine."
        )
        self._engine_owner_indices: list[int] = []
        offset = 0
        for width in engine_widths:
            self._engine_owner_indices.append(offset)
            offset += width

        # Owner of each replica's first engine: the DP leaders the worker group
        # would otherwise derive per engine, which is only right while a replica
        # is a single engine.
        self._replica_owner_indices = self._engine_owner_indices[
            :: self.num_engines // self.num_replicas
        ]

        worker_cls = "nemo_rl.models.generation.trtllm.trtllm_worker_async.TrtllmAsyncGenerationWorker"
        worker_builder = RayWorkerBuilder(
            worker_cls, self._config_with_engine_roles(node_bundle_indices)
        )

        # NCCL_CUMEM_ENABLE=1 is needed for the non-colocated NCCL collective
        # broadcast; colocated shares the policy's NCCL group so don't touch it.
        env_vars: dict[str, str] = {}
        if not self.colocated_enabled:
            env_vars["NCCL_CUMEM_ENABLE"] = "1"

        if node_bundle_indices is not None:
            self.worker_group = RayWorkerGroup(
                cluster,
                worker_builder,
                name_prefix=name_prefix,
                bundle_indices_list=node_bundle_indices,
                sharding_annotations=self.sharding_annotations,
                env_vars=env_vars,
                dp_leader_worker_indices=self._replica_owner_indices,
                nsys_gpu_metrics_on_shared_gpu=False,
            )
        else:
            self.worker_group = RayWorkerGroup(
                cluster,
                worker_builder,
                name_prefix=name_prefix,
                workers_per_node=workers_per_node,
                sharding_annotations=self.sharding_annotations,
                env_vars=env_vars,
                nsys_gpu_metrics_on_shared_gpu=False,
            )

        # post-init on workers (starts HTTP server when expose_http_server=true,
        # finishes async engine setup for the async worker variant).
        post_init_method = "post_init_async"
        futures = self._run_on_engines(
            post_init_method,
        )
        ray.get(futures)

        # Round-robin DP shard used by generate_async for per-sample dispatch.
        self.current_generate_dp_shard_idx = 0

        self.dp_openai_server_base_urls = self._report_dp_openai_server_base_urls()

        self.device_uuids = self._report_device_id()

        # DP is replicas, not engines: only equal when a replica is one engine.
        assert self.dp_size == self.worker_group.dp_size, (
            f"Replica count {self.dp_size} does not match the worker group's DP "
            f"size {self.worker_group.dp_size}."
        )

    # ------------------------------------------------------------------ #
    #  Engine layout
    # ------------------------------------------------------------------ #

    def _plan_engines(self, world_size: int) -> tuple[list[str], list[int], int]:
        """Per-engine ``(role, width)`` and the replica count; see :func:`plan_engines`."""
        disagg = self._disagg_cfg
        prefill_tp = decode_tp = self.tp_size
        if disagg.enabled:
            prefill_tp = role_tensor_parallel_size(self.cfg, "prefill")
            decode_tp = role_tensor_parallel_size(self.cfg, "decode")
        return plan_engines(
            world_size,
            layout=disagg,
            aggregated_width=self.tp_size,
            prefill_width=prefill_tp,
            decode_width=decode_tp,
            backend_cfg_key="trtllm_cfg",
        )

    def _config_with_engine_roles(
        self, node_bundle_indices: Optional[list[tuple[int, list[int]]]]
    ) -> TrtllmConfig:
        """Attach each engine's prefill/decode role to the worker config.

        ``RayWorkerBuilder`` hands every worker the same config, and a worker
        cannot tell its role from its TP width -- both roles may share one. So
        the driver attaches a map keyed by :meth:`_engine_key` and each worker
        looks up its own entry, then reads that role's engine config, which
        :func:`resolve_role_overrides` already resolved.

        The role is per request in TRT-LLM, so an engine does not strictly
        need to know it; it is recorded because the engine's config and its
        cache transceiver are chosen from it.
        """
        if node_bundle_indices is None or not self._disagg_cfg.enabled:
            return self.cfg

        engine_roles: dict[str, dict[str, Any]] = {}
        role_counts: dict[str, int] = {}
        for (pg_idx, bundles), role in zip(
            node_bundle_indices, self._engine_roles, strict=True
        ):
            # Ordinal within the role, so a layout with several engines of one
            # role (num_prefill_engines=2, or more than one replica) can still
            # tell them apart. Only consumers that need a stable per-engine
            # name use it -- the nsys report filename, so far.
            ordinal = role_counts.get(role, 0)
            role_counts[role] = ordinal + 1
            # Every engine gets an entry: the worker treats a missing key as a
            # driver/worker mismatch, so absence must never read as "no role".
            engine_roles[self._engine_key(pg_idx, bundles)] = {
                "role": role,
                "ordinal": ordinal,
            }

        cfg = dict(self.cfg)
        cfg["trtllm_cfg"] = {**self.cfg["trtllm_cfg"], "_engine_roles": engine_roles}
        return cast(TrtllmConfig, cfg)

    @staticmethod
    def _engine_key(pg_idx: int, local_bundle_indices: list[int]) -> str:
        """Stable id for the engine occupying these bundles.

        Both sides of the worker boundary compute this from the same
        ``(pg_idx, local_bundle_indices)`` tuple, so the worker can look up its
        own role without the driver needing per-worker init
        kwargs. Keying on the tuple rather than deriving a global ordinal keeps
        it correct for both the unified-PG and per-node-PG layouts, whose local
        bundle indices mean different things.
        """
        return f"{pg_idx}:" + ",".join(str(i) for i in local_bundle_indices)

    # ------------------------------------------------------------------ #
    #  Placement helpers (simplified from VllmGeneration)
    # ------------------------------------------------------------------ #

    def _get_tied_worker_bundle_indices(
        self,
        cluster: RayVirtualCluster,
    ) -> list[tuple[int, list[int]]]:
        """Calculate bundle indices for tensor-parallel worker groups.

        Handles both unified placement groups (cross-node model parallelism) and
        per-node placement groups (node-local model parallelism). For unified
        PGs, bundles are reordered by physical node before slicing so each TP
        group stays as node-local as possible.

        Bundles are consumed engine by engine following ``self._engine_tps``, so
        engines of differing width (PD disaggregation with asymmetric TP) each
        get exactly their own number of bundles.
        """
        placement_groups = cluster.get_placement_groups()
        if not placement_groups:
            raise ValueError("No placement groups available in the cluster")

        engine_tps = self._engine_tps

        if len(placement_groups) == 1:
            # Single unified PG: TP > GPUs/node, so model parallelism may span
            # nodes. Reorder bundles by physical node so consecutive indices in
            # `flat` belong to the same node — keeps TP siblings co-located
            # when TP <= GPUs/node and only crosses node boundaries when forced.
            unified_pg = placement_groups[0]
            try:
                pg_table = ray.util.placement_group_table(unified_pg)
                bundle_to_node = pg_table["bundles_to_node_id"]
            except Exception as e:
                raise RuntimeError(
                    "Failed to retrieve bundle/node mapping from placement group"
                ) from e

            node_bundles: dict[str, list[int]] = defaultdict(list)
            for bundle_idx, node_id in bundle_to_node.items():
                node_bundles[node_id].append(bundle_idx)
            for bundles in node_bundles.values():
                bundles.sort()

            if not node_bundles:
                raise ValueError("Placement group contains no bundles")

            counts = [len(b) for b in node_bundles.values()]
            assert len(set(counts)) == 1, "All nodes must have identical bundle counts"

            # RayVirtualCluster records the physical-node bundle order when it
            # builds a unified PG. Preserve it so TP replicas occupy contiguous
            # nodes in the topology-aware order selected by the cluster.
            flat = list(cluster._sorted_bundle_indices or [])
            if not flat:
                for nid in sorted(node_bundles):
                    flat.extend(node_bundles[nid])

            if len(flat) < sum(engine_tps):
                raise ValueError(
                    f"Engine layout needs {sum(engine_tps)} bundles but the "
                    f"unified placement group has {len(flat)}."
                )

            tied_groups: list[tuple[int, list[int]]] = []
            cursor = 0
            for tp in engine_tps:
                # The first value is a placement-group index.
                # A unified cluster has exactly one PG (index 0).
                tied_groups.append((0, flat[cursor : cursor + tp]))
                cursor += tp
        else:
            tied_groups = []
            engine_idx = 0
            # Consume placement groups in topology order, not creation order. Ray
            # picks the physical node behind each per-node PG, so consecutive
            # pg_idx values can land in different NVLink domains -- and engines
            # are laid out replica by replica, which would put a replica's
            # prefill and decode engines on opposite sides of the fabric and
            # push its KV handoff onto InfiniBand. Only the *order* changes;
            # every PG is still used exactly once.
            for pg_idx in cluster.get_topology_sorted_pg_indices():
                pg = placement_groups[pg_idx]
                if pg.bundle_count == 0:
                    continue
                cursor = 0
                while engine_idx < len(engine_tps):
                    tp = engine_tps[engine_idx]
                    if cursor + tp > pg.bundle_count:
                        break
                    tied_groups.append((pg_idx, list(range(cursor, cursor + tp))))
                    cursor += tp
                    engine_idx += 1
                if cursor != pg.bundle_count:
                    # Every engine here fits a node (this branch only runs when
                    # it does), but the greedy fill left too little room for the
                    # next one, so it would be split across nodes. An engine is
                    # one tied worker group keyed by a single pg_idx and cannot
                    # be. Stopping early instead would leave these GPUs idle and
                    # silently run fewer engines than the config asks for.
                    free = pg.bundle_count - cursor
                    width = replica_width(self.cfg)
                    if engine_idx < len(engine_tps):
                        why = (
                            f"engine {engine_idx} needs TP{engine_tps[engine_idx]} "
                            f"but only {free} GPU(s) are left on it"
                        )
                    else:
                        why = f"{free} GPU(s) are left over with no engines to place"
                    raise ValueError(
                        f"Engine layout does not tile placement group {pg_idx} "
                        f"({pg.bundle_count} GPUs): {why}. An engine that fits in "
                        f"a node is never split across nodes. Engine widths in "
                        f"order: {engine_tps}. Two layouts always tile: give "
                        f"every role tensor_parallel_size == "
                        f"GPUs per node (one engine per node), or make the replica "
                        f"width ({width}) divide GPUs per node (whole "
                        f"replicas per node). Engines are placed replica by "
                        f"replica to keep each replica's KV handoff local, so "
                        f"some mixed-TP layouts that would fit with a "
                        f"different packing are rejected."
                    )

        if not tied_groups:
            raise ValueError(
                "Unable to allocate any worker groups with the available resources."
            )
        return tied_groups

    # ------------------------------------------------------------------ #
    #  PD disaggregation
    # ------------------------------------------------------------------ #

    def _assert_direct_dispatch_allowed(self) -> None:
        """Reject the direct engine-dispatch path while PD is enabled.

        ``generate`` and ``generate_async`` send requests straight to the DP
        leader engines, bypassing the disagg servers, so the rollout would run
        without disaggregation. PD is only wired for the HTTP / NeMo-Gym path.
        """
        if self._disagg_cfg.enabled:
            raise RuntimeError(
                "PD disaggregation is only wired for the HTTP/NeMo-Gym rollout "
                "path; TrtllmGeneration.generate()/generate_async() dispatch "
                "directly to engines and would silently bypass it. Use the "
                "NeMo-Gym entrypoint, or set "
                "generation.disaggregation.enabled=false."
            )

    def _start_disagg_servers(self) -> list[Optional[str]]:
        """Start one disagg server per replica and return their URLs.

        Every engine already runs its own HTTP server; an address is the only
        thing a disagg server is given about one. This slices the engine list
        into replicas, hands each disagg server its two address pools, and
        collects the single URL it exposes. Those URLs are what NeMo-Gym sees.

        Starting a server is not idempotent, so a second call returns the URLs
        of the servers already running instead of doubling them.
        """
        if self._disagg_server_urls:
            return self._disagg_server_urls

        disagg = self._disagg_cfg
        server = self._disagg_server_cfg
        num_prefill = disagg.num_prefill_engines
        num_decode = disagg.num_decode_engines
        per_replica = num_prefill + num_decode

        assert self.cfg["trtllm_cfg"].get("expose_http_server"), (
            "PD disaggregation requires trtllm_cfg.expose_http_server=true: an "
            "address is the only way the disagg server can reach an engine."
        )

        reported = self._report_engine_addrs()
        missing = [i for i, a in enumerate(reported) if not a]
        assert not missing, f"engines {missing} reported no HTTP address"
        # Rebind after the guard so the element type is non-optional from here
        # down; asserting on a separate list does not narrow `reported` itself.
        addrs: list[dict[str, Any]] = [a for a in reported if a]

        from ray.util.scheduling_strategies import NodeAffinitySchedulingStrategy

        from nemo_rl.models.generation.trtllm.trtllm_disagg_server import (
            DisaggServerActor,
        )

        n_fe = disagg.num_frontend_workers
        assert self.num_replicas * n_fe <= 256, (
            "replicas * num_frontend_workers must fit the snowflake node_id "
            f"space (8 bits): {self.num_replicas} * {n_fe} > 256"
        )
        # Deterministic ports: a restarted frontend re-binds the same port on
        # its pinned node, so the URL Gym holds stays valid across crashes.
        # Keep every port below 9000, the ephemeral floor on some DGX/GB200
        # nodes (virtual_cluster's port table). The offset must carry BOTH indices: several replicas can
        # land on one node (a node holds `gpus_per_node / replica_width`
        # replicas), and with only frontend_idx in it every replica's frontend
        # 0 would ask for the same port -- the losers die inside their daemon
        # thread while /health is answered 200 by the winner bound on 0.0.0.0,
        # so they silently advertise the winner's URL and their engines idle.
        base_port = disagg.frontend_base_port

        self._disagg_actors = []
        futures = []
        for replica_idx in range(self.num_replicas):
            base = replica_idx * per_replica
            serve_args: dict[str, Any] = {
                "ctx_addrs": [
                    (a["host"], a["port"]) for a in addrs[base : base + num_prefill]
                ],
                "gen_addrs": [
                    (a["host"], a["port"])
                    for a in addrs[base + num_prefill : base + per_replica]
                ],
                "ctx_router": server.ctx_router,
                "gen_router": server.gen_router,
                "gen_tokids_ctxbytes": server.gen_tokids_ctxbytes,
                "gen_strip_message_history": server.gen_strip_message_history,
                "frontend_tokenize": disagg.frontend_tokenize,
                "model_name": self.cfg["model_name"],
                "default_chat_template_kwargs": self.cfg["trtllm_cfg"].get(
                    "default_chat_template_kwargs"
                ),
                "chat_template": self.cfg["trtllm_cfg"].get("chat_template"),
            }
            for fe_idx in range(n_fe):
                # Its own CPU-only actor rather than an engine worker's
                # process: this is the request hot path for the whole replica,
                # and sharing a process with an engine would couple the
                # replica's routing latency to that one engine's load.
                # Frontends spread round-robin across the replica's engine
                # nodes; the pin is HARD and restarts are unlimited so a
                # crashed frontend re-serves the same host:port (the
                # constructor starts the server -- Ray never replays method
                # calls on restart).
                pin_node = addrs[base + (fe_idx % per_replica)]["node_id"]
                actor = DisaggServerActor.options(
                    scheduling_strategy=NodeAffinitySchedulingStrategy(
                        node_id=pin_node, soft=False
                    ),
                    name=f"trtllm_disagg_server_{replica_idx}_{fe_idx}",
                    max_restarts=-1,
                    # The server imports tensorrt_llm (OpenAIDisaggServer,
                    # disagg_utils), which only exists in the engine workers'
                    # venv. Without this the actor starts in the driver's
                    # environment and dies with ModuleNotFoundError.
                    runtime_env={"py_executable": self.worker_group.py_executable},
                ).remote(
                    replica_idx,
                    frontend_idx=fe_idx,
                    num_frontends=n_fe,
                    port=base_port + replica_idx * n_fe + fe_idx,
                    serve_args=serve_args,
                )
                self._disagg_actors.append(actor)
                # start() waits for readiness and returns the URL; the server
                # itself was already brought up by the constructor.
                futures.append(actor.start.remote())

        self._disagg_server_urls = ray.get(futures)
        print(
            f"  ✓ PD disaggregation: {self.num_replicas} replica(s) x "
            f"({num_prefill} prefill + {num_decode} decode) engines, "
            f"{n_fe} frontend worker(s) each; "
            f"disagg servers: {self._disagg_server_urls}",
            flush=True,
        )
        return self._disagg_server_urls

    def _run_on_engines(
        self,
        method_name: str,
        per_engine: Optional[dict[str, list[Any]]] = None,
        **common: Any,
    ) -> list[ray.ObjectRef]:
        """Fan out to each engine's model owner, one call per engine.

        Dispatches by :attr:`_engine_owner_indices`, computed once from the
        bundle split. Neither the sharding grid's ``run_rank_0_only_axes`` gate
        nor the worker group's DP-leader list is used: the grid cannot model
        engines of differing width, and the DP leaders are one worker per
        *replica*, which under disaggregation skips every engine but the
        replica's first. This keeps one source of truth for who owns an engine.

        Args:
            per_engine: kwargs whose value is a per-engine list, in engine order.
            **common: kwargs passed unchanged to every engine.
        """
        return self._run_on_engine_subset(
            method_name,
            list(range(len(self._engine_owner_indices))),
            per_engine,
            **common,
        )

    def _report_engine_addrs(self) -> list[Optional[dict[str, Any]]]:
        """Collect ``{host, port, node_id}`` from every engine's HTTP server.

        ``None`` for an engine whose server never started. The node id is what
        lets the replica's disagg server be pinned beside its engines.
        """
        futures = self._run_on_engines(
            "report_http_addr",
        )
        return ray.get(futures)

    def _report_dp_openai_server_base_urls(self) -> list[Optional[str]]:
        """OpenAI-compatible base URLs, grouped by DP shard in shard order.

        A shard's entry point is not always an engine: under disaggregation the
        caller must talk to the replica's disagg server, which routes prefill and
        decode itself. Without disaggregation this is one URL per DP shard.
        With it, each replica (shard) contributes its ``num_frontend_workers``
        (F) disagg servers, so the list has ``num_replicas * F`` entries,
        replica-major -- callers must not index it by shard when F > 1. An
        engine-per-URL list would instead have ``num_engines`` entries, which is
        no longer ``dp_size``.
        """
        if self._disagg_cfg.enabled:
            return self._start_disagg_servers()
        if not self.cfg["trtllm_cfg"].get("expose_http_server"):
            return [cast(Optional[str], None)] * self.dp_size
        futures = self._run_on_engines(
            "report_dp_openai_server_base_url",
        )
        return ray.get(futures)

    def _report_device_id(self) -> list[list[str]]:
        futures = self._run_on_engines(
            "report_device_id_async",
        )
        return ray.get(futures)

    # ------------------------------------------------------------------ #
    #  GenerationInterface
    # ------------------------------------------------------------------ #

    def init_collective(
        self,
        ip: str,
        port: int,
        world_size: int,
        *,
        train_world_size: int,
    ) -> list[ray.ObjectRef]:
        if not self.worker_group or not self.worker_group.workers:
            raise RuntimeError("Worker group not initialised")

        # The caller sizes the group from the cluster config while the ranks
        # below come from the engine layout. If the two disagree the group never
        # fills up and StatelessProcessGroup's TCPStore blocks forever, so check
        # it here rather than debugging a hang at startup.
        inference_world_size = sum(self._engine_tps)
        assert train_world_size + inference_world_size == world_size, (
            f"Collective world_size {world_size} != train {train_world_size} + "
            f"inference {inference_world_size} (engine widths {self._engine_tps})."
        )

        # rank_prefix is each engine's first rank inside the inference half of
        # the group; the engine's own TP ranks follow contiguously. Not a fixed
        # stride -- with asymmetric TP the engines are not equally wide, and a
        # wrong offset would map generation ranks onto the wrong slice of the
        # training-side broadcast, silently loading the wrong weights.
        return self._run_on_engines(
            "init_collective_async",
            per_engine={"rank_prefix": self._engine_owner_indices},
            ip=ip,
            port=port,
            world_size=world_size,
            train_world_size=train_world_size,
        )

    def generate(
        self,
        data: BatchedDataDict[GenerationDatumSpec],
        greedy: bool = False,
    ) -> BatchedDataDict[GenerationOutputSpec]:
        self._assert_direct_dispatch_allowed()
        assert isinstance(data, BatchedDataDict)
        assert "input_ids" in data and "input_lengths" in data

        dp_size = self.dp_size
        sharded_data = cast(
            list[SlicedDataDict],
            data.shard_by_batch_size(
                dp_size,
                allow_uneven_shards=True,
            ),
        )
        future_bundle = self.worker_group.run_all_workers_sharded_data(
            "generate_async",
            data=sharded_data,
            in_sharded_axes=["data_parallel"],
            replicate_on_axes=None,
            output_is_replicated=None,
            common_kwargs={"greedy": greedy},
        )
        results = self.worker_group.get_all_worker_results(future_bundle)

        combined: BatchedDataDict[GenerationOutputSpec] = BatchedDataDict.from_batches(
            results,
            pad_value_dict={"output_ids": self.cfg["_pad_token_id"]},
        )

        required = [
            "output_ids",
            "generation_lengths",
            "unpadded_sequence_lengths",
            "logprobs",
        ]
        missing = [k for k in required if k not in combined]
        if missing:
            raise ValueError(f"Missing generation output keys: {missing}")
        return combined

    async def generate_async(
        self,
        data: BatchedDataDict[GenerationDatumSpec],
        greedy: bool = False,
    ) -> AsyncGenerator[tuple[int, BatchedDataDict[GenerationOutputSpec]], None]:
        """Yield a single-sample generation result.

        Called by run_async_multi_turn_rollout, which dispatches one sample at
        a time per coroutine. The async worker's max_concurrency lets multiple
        in-flight Ray calls share the same AsyncLLM, which batches them
        internally via asyncio.gather.
        """
        self._assert_direct_dispatch_allowed()
        if "input_ids" not in data or "input_lengths" not in data:
            raise AssertionError(
                "input_ids and input_lengths are required in data for generate_async"
            )
        if len(data["input_ids"]) == 0:
            return
        assert data.size == 1, (
            f"generate_async expects single-sample data, got batch_size={data.size}."
        )

        leader_worker_idx = self._engine_owner_indices[
            self.current_generate_dp_shard_idx
        ]
        worker_result_ref = self.worker_group.run_single_worker_single_data(
            method_name="generate_async",
            worker_idx=leader_worker_idx,
            data=data,
            greedy=greedy,
        )
        self.current_generate_dp_shard_idx = (
            self.current_generate_dp_shard_idx + 1
        ) % self.num_engines

        timeout_seconds = float(
            os.environ.get("NRL_TRTLLM_ASYNC_TIMEOUT_SECONDS", "900")
        )
        try:
            result = await asyncio.wait_for(worker_result_ref, timeout=timeout_seconds)
        except asyncio.TimeoutError:
            raise RuntimeError(
                f"TRT-LLM async generation timed out after {timeout_seconds}s. "
                f"Tune with NRL_TRTLLM_ASYNC_TIMEOUT_SECONDS."
            )

        result["gen_leader_worker_idx"] = [int(leader_worker_idx)]
        # Worker.generate_async returns a single-sample BatchedDataDict; idx in
        # the input batch is always 0 (caller already split per-sample).
        yield (0, result)

    def prepare_for_generation(self, *args: Any, **kwargs: Any) -> bool:
        """Wake inference workers up. No-op for non-colocated."""
        if not self.colocated_enabled:
            return True
        try:
            futures = self._run_on_engines(
                "wake_up_async",
                **kwargs,
            )
            results = ray.get(futures)
            return all(r for r in results if r is not None)
        except Exception as e:
            print(f"Error in prepare_for_generation: {e}")
            return False

    def finish_generation(self, *args: Any, **kwargs: Any) -> bool:
        """Sleep workers (colocated) or reset prefix cache (non-colocated)."""
        try:
            if self.colocated_enabled:
                method_name = "sleep_async"
            else:
                method_name = "reset_prefix_cache_async"
            futures = self._run_on_engines(
                method_name,
            )
            results = ray.get(futures)
            return all(r for r in results if r is not None)
        except Exception as e:
            print(f"Error in finish_generation: {e}")
            return False

    # ------------------------------------------------------------------ #
    #  nccl_reshard (shard-to-shard) refit
    # ------------------------------------------------------------------ #
    # The trainer reshards routed experts straight into each engine's EP slots.
    # xferdtensor needs one destination mesh per transfer, so engines are grouped
    # by *layout* (same TP/EP/PP); under disaggregation the prefill and
    # decode engines are two layouts and the bulk pass runs once per layout,
    # each over its own per-PP-stage communicators. The misc packed broadcast
    # still rides the shared model_update_group once.
    def get_nccl_reshard_layouts(self) -> list[dict[str, Any]]:
        """Destination layouts, engines in engine order within each.

        ``rank_prefixes`` are the engines' first ranks inside the layout's
        rollout block (cumulative TP widths), which is where they sit in the
        layout's bulk communicator after that stage's train ranks.
        """
        layouts: dict[str, dict[str, Any]] = {}
        for engine_idx, (role, tp) in enumerate(
            zip(self._engine_roles, self._engine_tps)
        ):
            kwargs: dict[str, Any]
            if self._disagg_cfg.enabled:
                kwargs = role_engine_config(
                    self.cfg, cast(Literal["prefill", "decode"], role)
                )
            else:
                kwargs = cast(dict[str, Any], self.cfg["trtllm_cfg"])
            ep = int(kwargs.get("moe_expert_parallel_size") or 1)
            pp = int(kwargs.get("pipeline_parallel_size") or 1)
            layout = layouts.setdefault(
                role,
                {
                    "role": role,
                    "tp_size": int(tp),
                    "ep_size": ep,
                    # TRT-LLM's expert TP split (moe_tensor_parallel_size)
                    "etp_size": int(tp) // ep,
                    "pp_size": pp,
                    "engine_indices": [],
                    "rank_prefixes": [],
                    "world_size": 0,
                },
            )
            layout["engine_indices"].append(engine_idx)
            layout["rank_prefixes"].append(layout["world_size"])
            layout["world_size"] += int(tp)
        return list(layouts.values())

    def _run_on_engine_subset(
        self,
        method_name: str,
        engine_indices: list[int],
        per_engine: Optional[dict[str, list[Any]]] = None,
        **common: Any,
    ) -> list[ray.ObjectRef]:
        """Fan out to the given engines' model owners, one call per engine.

        Args:
            engine_indices: engines to call, in call order.
            per_engine: kwargs whose value is a list aligned with ``engine_indices``.
            **common: kwargs passed unchanged to every selected engine.
        """
        futures = []
        for position, engine_idx in enumerate(engine_indices):
            worker_idx = self._engine_owner_indices[engine_idx]
            kwargs = dict(common)
            for key, values in (per_engine or {}).items():
                kwargs[key] = values[position]
            futures.append(
                self.worker_group.run_single_worker_single_data(
                    method_name=method_name, worker_idx=worker_idx, **kwargs
                )
            )
        return futures

    def set_refit_membership(self, membership: Any) -> None:
        """Check the refit fleet covers every replica.

        TRT-LLM replicas cannot drop out of a refit today; a membership that
        excludes a shard is rejected rather than silently loading a subset.
        """
        if len(membership.shard_prefixes) != self.dp_size:
            raise RuntimeError(
                f"TRT-LLM refit needs every replica: membership has "
                f"{len(membership.shard_prefixes)} of {self.dp_size} shards"
            )

    def rebuild_collective(
        self, membership: Any, ip: str, port: int
    ) -> list[ray.ObjectRef]:
        """Rebuild model_update_group over the full fleet (see set_refit_membership)."""
        return self.init_collective(
            ip,
            port,
            membership.world_size,
            train_world_size=membership.train_world_size,
        )

    def init_nccl_reshard_comm_group(
        self,
        layout_index: int,
        pp_ips: list[str],
        pp_ports: list[int],
        pp_size: int,
        train_ranks_per_stage: int,
        sub_world_size: int,
    ) -> list[ray.ObjectRef]:
        """Join one layout's per-PP-stage bulk communicators (all its engines)."""
        if not self.worker_group or not self.worker_group.workers:
            raise RuntimeError("Worker group not initialised")
        layout = self.get_nccl_reshard_layouts()[layout_index]
        assert train_ranks_per_stage + layout["world_size"] == sub_world_size, (
            f"reshard group for layout {layout['role']}: sub_world_size {sub_world_size} "
            f"!= train {train_ranks_per_stage} + layout {layout['world_size']}"
        )
        return self._run_on_engine_subset(
            "init_nccl_reshard_comm_group_async",
            layout["engine_indices"],
            per_engine={"rank_prefix": layout["rank_prefixes"]},
            pp_ips=pp_ips,
            pp_ports=pp_ports,
            pp_size=pp_size,
            train_ranks_per_stage=train_ranks_per_stage,
            sub_world_size=sub_world_size,
        )

    def rebuild_nccl_reshard_comm_group(
        self,
        membership: Any,
        pp_ips: list[str],
        pp_ports: list[int],
        pp_size: int,
        train_ranks_per_stage: int,
        sub_world_size: int,
        layout_index: int = 0,
    ) -> list[ray.ObjectRef]:
        self.set_refit_membership(membership)
        return self.init_nccl_reshard_comm_group(
            layout_index,
            pp_ips,
            pp_ports,
            pp_size,
            train_ranks_per_stage,
            sub_world_size,
        )

    def prepare_nccl_reshard_refit_info(self, refit_infos: list[dict]) -> None:
        """One refit plan per layout, in layout order."""
        if not self.worker_group or not self.worker_group.workers:
            raise RuntimeError("Worker group not initialised")
        layouts = self.get_nccl_reshard_layouts()
        if len(refit_infos) != len(layouts):
            raise ValueError(
                f"got {len(refit_infos)} refit plans for {len(layouts)} engine layouts"
            )
        futures = []
        for layout, refit_info in zip(layouts, refit_infos):
            futures.extend(
                self._run_on_engine_subset(
                    "prepare_nccl_reshard_refit_info_async",
                    layout["engine_indices"],
                    refit_info=refit_info,
                )
            )
        ray.get(futures)

    def nccl_reshard_refit(
        self, refit_timeout_s: Optional[float] = None
    ) -> list[ray.ObjectRef]:
        reject_unenforceable_refit_deadline("TensorRT-LLM", refit_timeout_s)
        if not self.worker_group or not self.worker_group.workers:
            raise RuntimeError("Worker group not initialised")
        trtllm_cfg = self.cfg["trtllm_cfg"]
        in_flight = bool(trtllm_cfg.get("in_flight_weight_updates"))
        recompute_kv = in_flight and bool(
            trtllm_cfg.get("recompute_kv_cache_after_weight_updates")
        )
        return self._run_on_engines(
            "nccl_reshard_refit_async",
            refit_timeout_s=refit_timeout_s,
            drain=not in_flight,
            recompute_kv=recompute_kv,
        )

    def prepare_refit_info(
        self, state_dict_info: Optional[dict[str, Any]]
    ) -> Optional[list[str]]:
        if state_dict_info is None:
            return None
        futures = self._run_on_engines(
            "prepare_refit_info_async",
            state_dict_info=state_dict_info,
        )
        ray.get(futures)
        return None

    def start_gpu_profiling(self) -> None:
        """Grpo profiling protocol: start nsys capture on the GPU workers."""
        if not self.worker_group or not self.worker_group.workers:
            return
        futures = self._run_on_engines(
            "start_gpu_profiling_async" if self.async_engine else "start_gpu_profiling",
        )
        ray.get(futures)

    def stop_gpu_profiling(self) -> None:
        """Grpo profiling protocol: stop nsys capture on the GPU workers."""
        if not self.worker_group or not self.worker_group.workers:
            return
        futures = self._run_on_engines(
            "stop_gpu_profiling_async" if self.async_engine else "stop_gpu_profiling",
        )
        ray.get(futures)

    def update_weights_from_collective(
        self, refit_timeout_s: Optional[float] = None
    ) -> list[ray.ObjectRef]:
        reject_unenforceable_refit_deadline("TensorRT-LLM", refit_timeout_s)
        if not self.worker_group or not self.worker_group.workers:
            raise RuntimeError("Worker group not initialised")
        trtllm_cfg = self.cfg["trtllm_cfg"]
        in_flight = bool(trtllm_cfg.get("in_flight_weight_updates"))
        recompute_kv = in_flight and bool(
            trtllm_cfg.get("recompute_kv_cache_after_weight_updates")
        )
        return self._run_on_engines(
            "update_weights_from_collective_async",
            drain=not in_flight,
            recompute_kv=recompute_kv,
        )

    def update_weights_via_ipc_zmq(self) -> list[ray.ObjectRef]:
        """Receive weights via CUDA-IPC + ZMQ (colocated mode)."""
        if not self.worker_group or not self.worker_group.workers:
            raise RuntimeError("Worker group not initialised")
        return self._run_on_engines(
            "update_weights_via_ipc_zmq_async",
        )

    def invalidate_kv_cache(self) -> bool:
        """No-op for TRT-LLM: KV-cache invalidation happens inside the refit path.

        For async RL correctness, KV/prefix-cache invalidation must happen in
        the same engine step boundary as the weight update — otherwise
        in-flight requests forward several decode steps with new weights ×
        old KV, opening a race window.

        TRT-LLM avoids this by performing the invalidation inside the refit
        function itself, under the same ``control_action`` context:
          * ``NcclExtension.update_weights_from_collective`` (NCCL path)
          * ``NcclExtension.update_weights_via_ipc_zmq`` (IPC-ZMQ path)
        """
        trtllm_cfg = self.cfg["trtllm_cfg"]
        if trtllm_cfg.get("in_flight_weight_updates"):
            return bool(trtllm_cfg.get("recompute_kv_cache_after_weight_updates"))
        return True

    def setup_token_capture(
        self,
        dp_cfg: "DataPlaneConfig",
        staging_partition: str,
        *,
        capture_media: bool = False,
        media_family: str | None = None,
        top_logprobs: int = 0,
        generation_prefix_cuts_enabled: bool = False,
        generation_cut_control_token: str | None = None,
        generation_cut_control_timeout_s: float | None = None,
        prefix_write_max_rows: int = 0,
        prefix_write_max_tokens: int = 0,
        prefix_writers: int = 0,
        prefix_read_max_rows: int = 0,
        invalidate_rewritten_history: bool = False,
    ) -> None:
        """Install token capture on every PD disagg frontend.

        The frontends are where Gym's capture admissions enter and finished
        responses leave, so they stage each call's token delta to
        TransferQueue (see :mod:`nemo_rl.models.generation.trtllm.token_capture`).
        Text-only; returns ``None`` (no media column spec).
        """
        if capture_media:
            raise NotImplementedError("TRT-LLM token capture is text-only")
        if top_logprobs:
            raise NotImplementedError(
                "TRT-LLM token capture does not stage sampler top-k log-probs "
                "(policy.generation.top_logprobs)"
            )
        if generation_prefix_cuts_enabled:
            raise NotImplementedError(
                "generation-prefix recovery is not implemented for TRT-LLM inference"
            )
        if not self._disagg_actors:
            raise NotImplementedError(
                "TRT-LLM token capture is hosted by the PD disagg frontends; "
                "enable policy.generation.disaggregation"
            )
        ray.get(
            [
                actor.setup_token_capture.remote(dp_cfg, staging_partition)
                for actor in self._disagg_actors
            ]
        )
        return None

    def set_rollout_weight_version(self, version: int) -> None:
        """Rotate the weight version the frontends stamp on captured calls."""
        ray.get(
            [
                actor.set_rollout_weight_version.remote(version)
                for actor in self._disagg_actors
            ]
        )

    def clear_logger_metrics(self) -> None:
        """No-op: TRT-LLM rollout telemetry is not yet wired up.

        vLLM overrides this (``vllm_generation.py``) to reset AsyncLLM
        iteration stats (rollout throughput, KV-cache utilization, in-flight
        batch counters). TRT-LLM has no equivalent plumbing yet, so this stays
        a no-op rather than inheriting silently — making the gap explicit.

        TODO: fetch AsyncLLM iteration stats from the TRT-LLM workers and
        clear them here, mirroring ``clear_vllm_logger_metrics``.
        """
        return None

    def get_logger_metrics(self) -> dict[str, Any]:
        """Return empty metrics: TRT-LLM rollout telemetry is not yet wired up.

        See :meth:`clear_logger_metrics`. Returning ``{}`` explicitly documents
        that rollout observability metrics (present for vLLM) are absent for
        TRT-LLM runs, rather than letting them silently disappear via the
        inherited no-op default.

        TODO: surface AsyncLLM iteration stats here, mirroring
        ``get_vllm_logger_metrics``.
        """
        return {}

    def shutdown(self) -> bool:
        try:
            # Stop routing before the engines go away, so in-flight requests are
            # not handed to an endpoint that is already tearing down.
            for actor in getattr(self, "_disagg_actors", []):
                try:
                    ray.get(actor.shutdown.remote(), timeout=30)
                except Exception as e:
                    print(f"Error stopping disagg server: {e}")
                ray.kill(actor)
            self._disagg_actors = []
            self._disagg_server_urls = []

            return self.worker_group.shutdown(cleanup_method="shutdown")
        except Exception as e:
            print(f"Error during TRT-LLM shutdown: {e}")
            return False

    def __del__(self) -> None:
        self.shutdown()
