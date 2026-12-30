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
"""TQ-mediated Policy: meta-driven 1-hop counterpart to ``Policy``.

Exposes ``train_microbatches_from_meta`` / ``get_logprobs_from_meta`` /
``get_reference_policy_logprobs_from_meta`` — counterparts of
``Policy.{train, get_logprobs, get_reference_policy_logprobs}``
accepting a ``KVBatchMeta`` instead of a ``BatchedDataDict``. The meta
names per-sample TQ keys minted once at rollout; each
dispatch slices the key list per DP rank via
:func:`nemo_rl.data_plane.preshard.shard_meta_for_dp` (no re-fan-out,
no key minting). Workers fetch their slice from TQ via
``self._fetch(meta)`` and write deltas back via
``self._write_back_result_field(...)``. See
``nemo_rl/data_plane/README.md`` for the full design.
"""

from __future__ import annotations

import logging
import threading
import time
import warnings
from collections import Counter, defaultdict
from contextlib import nullcontext
from dataclasses import replace
from math import lcm
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Optional

import ray
from pydantic import TypeAdapter

from nemo_rl.algorithms.loss.interfaces import LossFunction
from nemo_rl.algorithms.metric_utils import TOTAL_FLOPS_KEY
from nemo_rl.data_plane import (
    KVBatchMeta,
    build_data_plane_client,
    is_metrics_client,
)
from nemo_rl.data_plane.column_io import round_up
from nemo_rl.data_plane.driver_mixin import TQDriverMixin
from nemo_rl.data_plane.interfaces import DataPlaneRuntimeConfig
from nemo_rl.data_plane.observability import reduce_step_snapshots
from nemo_rl.data_plane.preshard import shard_meta_for_dp
from nemo_rl.data_plane.schema import (
    DP_TRAIN_FIELDS,
    GLOBAL_FORWARD_PAD_SEQLEN,
    LP_SEED_FIELDS,
    MICRO_BATCH_INDICES,
    MICRO_BATCH_LENGTHS,
    ROUTE_PASSTHROUGH_FLAG,
    ROUTE_PLAN_TAG,
    SAMPLER_TOPK_FIELDS,
    fields_with_optional_opd_full,
    fields_with_optional_routed_experts,
)
from nemo_rl.distributed.named_sharding import REPLICATED_AXES
from nemo_rl.models.generation.interfaces import sampler_replay_enabled
from nemo_rl.models.policy import DispatchLimit, PolicyConfig
from nemo_rl.models.policy.lm_policy import Policy
from nemo_rl.telemetry.instrumentation import trace_context_kwargs
from nemo_rl.utils.timer import Timer

if TYPE_CHECKING:
    from nemo_rl.distributed.virtual_cluster import RayVirtualCluster

_DISPATCH_LIMITS_ADAPTER = TypeAdapter(dict[str, DispatchLimit])

# ──────────────────────────────────────────────────────────────────────────
# Per-stage aggregators that assemble per-rank worker results into the
# shape each Policy method returns. Used by the TQ-mediated overrides
# below; kept out of ``lm_policy.Policy`` since the legacy in-memory
# path doesn't fan out per-rank and never calls these.
# ──────────────────────────────────────────────────────────────────────────


def _aggregate_train_results(results: list[dict[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {
        "loss": results[0]["global_loss"],
        "grad_norm": results[0]["grad_norm"],
    }
    if "moe_metrics" in results[0]:
        out["moe_metrics"] = results[0]["moe_metrics"]
    if "mtp_metrics" in results[0]:
        out["mtp_metrics"] = results[0]["mtp_metrics"]
    if "draft_grad_norm" in results[0]:
        out["draft_grad_norm"] = results[0]["draft_grad_norm"]
    all_mb_metrics: dict[str, list[Any]] = defaultdict(list)
    for r in results:
        for k, v in r["all_mb_metrics"].items():
            all_mb_metrics[k].extend(v)
    out["all_mb_metrics"] = dict(all_mb_metrics)
    # Only the replica leader ever populates this (see
    # TQWorkerMixin._maybe_assemble_routed_experts), so non-leader entries
    # are always empty and summing every result is safe without an
    # is_replica_leader filter; each DP replica leader covers disjoint data.
    route_fallback_counts: Counter[str] = Counter()
    for r in results:
        route_fallback_counts.update(r.get("route_fallback_counts") or {})
    if route_fallback_counts:
        out["route_fallback_counts"] = dict(route_fallback_counts)
    return out


# Logprob results land in TQ directly via the worker-side
# ``_write_back_result_field`` leader path; the per-rank Ray return is
# always None (see :meth:`TQWorkerMixin.get_logprobs_presharded`). The
# dispatcher only waits for completion — no aggregation needed.


def _dispatch_row_alignment(
    dp_world: int,
    *,
    micro_batch_size: Optional[int],
    sequence_packing_args: Optional[dict[str, Any]],
    dynamic_batching_args: Optional[dict[str, Any]],
) -> int:
    """Minimum row multiple required so every partition remains shard-aligned."""
    if isinstance(dp_world, bool) or not isinstance(dp_world, int) or dp_world <= 0:
        raise ValueError(f"dp_world must be a positive integer, got {dp_world}")
    if sequence_packing_args is not None or dynamic_batching_args is not None:
        return dp_world
    mbs = 1 if micro_batch_size is None else micro_batch_size
    if isinstance(mbs, bool) or not isinstance(mbs, int) or mbs <= 0:
        raise ValueError(f"micro_batch_size must be a positive integer, got {mbs!r}")
    return dp_world * mbs


def _bounded_meta_partitions(
    meta: KVBatchMeta, row_limit: int | None
) -> list[KVBatchMeta]:
    """Split physical rows without changing their keys, order, or ownership."""
    if row_limit is None or meta.size <= row_limit:
        return [meta]
    return [
        meta.slice(start, min(start + row_limit, meta.size))
        for start in range(0, meta.size, row_limit)
    ]


logger = logging.getLogger(__name__)


class TQPolicy(TQDriverMixin, Policy):
    """TQ-mediated counterpart to :class:`Policy`.

    Constructor accepts an additional ``dp_cfg`` (the
    ``master_config["data_plane"]`` dict). Bootstraps the controller on
    the driver and forwards ``setup_data_plane(dp_cfg)`` to every worker
    so they can attach as clients (``bootstrap=False``).

    ``checkpointing`` is an internal bootstrap mode derived from the existing
    checkpoint settings and resume path, not another user-facing switch. For
    Mooncake it enables hard-pinned memory, disables offload, and keeps the
    driver out of the storage topology; workers inherit the controller's mode.

    The partition lifecycle (``register_partition`` / ``clear_samples``) is
    the trainer's responsibility — this class assumes the partition
    named by each meta is open with a
    schema covering ``DP_TRAIN_FIELDS`` (the bulk schema written by the
    rollout actor at first put + driver-/worker-written deltas).
    """

    _open_train_mbs: int | None = None

    def __init__(
        self,
        cluster: RayVirtualCluster,
        config: PolicyConfig,
        *args: Any,
        dp_cfg: DataPlaneRuntimeConfig,
        checkpointing: bool = False,
        storage_unit_node_ids: Optional[list[str]] = None,
        **kwargs: Any,
    ) -> None:
        """Validate supplied row limits before starting workers or the data plane."""
        _DISPATCH_LIMITS_ADAPTER.validate_python(
            {
                key: config[key]
                for key in (
                    "train_max_physical_rows_per_dispatch",
                    "logprob_max_physical_rows_per_dispatch",
                )
                if key in config
            }
        )
        super().__init__(cluster, config, *args, **kwargs)
        # Validate the topology the data plane fan-out (`shard_meta_for_dp`)
        # depends on. Failing here surfaces a clear error at policy
        # construction; the same condition is re-checked inside
        # `shard_meta_for_dp` as a defensive invariant.
        dp_world = self.sharding_annotations.get_axis_size("data_parallel")
        if dp_world <= 0:
            raise ValueError(
                f"TQPolicy requires data_parallel axis size > 0, got {dp_world}. "
                f"Check cluster config (gpus_per_node * num_nodes) vs. "
                f"TP/PP/CP/EP sizes."
            )
        self.dp_client = build_data_plane_client(
            dp_cfg,
            bootstrap=True,
            checkpointing=checkpointing,
            storage_unit_node_ids=storage_unit_node_ids,
        )
        self._router_replay_enabled = bool(
            (self.cfg.get("router_replay") or {}).get("enabled", False)
        )
        # Per-token teacher payload column read by the full-vocabulary MOPD loss,
        # plus (on the hidden-state path) a per-sample teacher-identity column.
        # Resolved by the driver in setup; absent means the feature is off and
        # the columns must stay out of every fetch.
        _opd_full_cfg = self.cfg.get("on_policy_distillation_full")
        self._opd_full_field: Optional[str] = (
            _opd_full_cfg["payload_field"] if _opd_full_cfg else None
        )
        self._opd_full_teacher_index_field: Optional[str] = (
            _opd_full_cfg["teacher_index_field"] if _opd_full_cfg else None
        )
        self._train_step_dispatches = 0
        # The baseline the cluster step metrics are differenced against. Kept
        # per policy rather than in module state so two trainers in one
        # process cannot interleave one baseline; the driver's own baseline
        # stays on the client, which covers a different set of processes.
        self._prev_cluster_snapshot: dict[str, Any] = {}
        # Data-plane clients outside the worker group (e.g. the rollout
        # actor); Ray actor handles exposing ``get_data_plane_snapshot``.
        self._extra_snapshot_sources: list[Any] = []
        self._extra_snapshot_fns: list[Callable[[], list[dict[str, Any]]]] = []

        # Forward to workers (replaces ``Policy.setup_data_plane`` call
        # site in the trainer — TQPolicy bundles bootstrap + worker
        # attach into construction so the trainer just instantiates
        # ``TQPolicy(...)`` and is done).
        ray.get(
            self.worker_group.run_all_workers_single_data(
                "setup_data_plane", cfg=dp_cfg
            )
        )

    # ── lifecycle ──────────────────────────────────────────────────────

    def load_data_plane_checkpoint(self, checkpoint_dir: str | Path) -> dict[str, Any]:
        """Restore TQ through the clean bootstrap client during SC setup."""
        return self.dp_client.load_checkpoint(checkpoint_dir)

    def shutdown(self) -> bool:  # type: ignore[override]
        """Close the TQ client before shutting down the worker group."""
        if hasattr(self, "dp_client"):
            try:
                self.dp_client.close()
            except Exception as e:
                warnings.warn(f"Error closing data-plane client: {e}")
        return super().shutdown()

    def collect_data_plane_snapshots(
        self, driver_client: Any = None
    ) -> list[dict[str, Any]]:
        """This driver's data-plane counters plus every worker rank's.

        The driver sees roughly a sixth of a step's traffic — the rollout
        actor writes the batch and the workers read it back per DP rank,
        both in other processes with their own counters. Aggregating is what
        turns these series from one process's slice into the cluster figure.

        Best effort by design: a rank that cannot answer is dropped rather
        than failing the step, because a metrics fan-out must never be able
        to take training down. Measured at ~2.4 ms and ~1 kB per process.
        """
        snapshots: list[dict[str, Any]] = []
        client = driver_client or getattr(self, "dp_client", None)
        if is_metrics_client(client):
            # reset_step_window: this call is the once-per-step reader, and
            # a max only scopes to a step by being reset by its reader.
            snapshots.append(client.snapshot(reset_step_window=True))
        own = getattr(self, "dp_client", None)
        if own is not client and is_metrics_client(own):
            snapshots.append(own.snapshot(reset_step_window=True))
        # Submitted before the worker fan-out blocks, so the round trips overlap.
        extra_refs = [
            source.get_data_plane_snapshot.remote()
            for source in self._extra_snapshot_sources
        ]
        try:
            # ``Policy.run_all_workers_single_data`` already does the
            # ``ray.get``. Pairing the worker-group call with
            # ``get_all_worker_results`` does not work -- the former returns
            # a list of ObjectRefs and the latter wants a MultiWorkerFuture --
            # and the broad except below swallowed the AttributeError, so
            # only the driver's snapshot was ever returned.
            ranks = self.run_all_workers_single_data("get_data_plane_snapshot")
        except Exception as exc:  # noqa: BLE001 - metrics must never fail a step
            logger.warning("data-plane snapshot fan-out failed: %s", exc)
        else:
            snapshots.extend(s for s in ranks if s)
        try:
            extra = ray.get(extra_refs)
        except Exception as exc:  # noqa: BLE001 - metrics must never fail a step
            logger.warning("data-plane snapshot from extra sources failed: %s", exc)
        else:
            snapshots.extend(s for s in extra if s)
        for fn in self._extra_snapshot_fns:
            try:
                snapshots.extend(fn())
            except Exception as exc:  # noqa: BLE001 - metrics must never fail a step
                logger.warning("data-plane snapshot from %s failed: %s", fn, exc)
        return snapshots

    def add_data_plane_snapshot_fn(
        self, fn: Callable[[], list[dict[str, Any]]]
    ) -> None:
        """Include a group of data-plane clients read through one call."""
        self._extra_snapshot_fns.append(fn)

    def add_data_plane_snapshot_source(self, actor: Any) -> None:
        """Include a non-worker actor's data-plane client in the cluster view."""
        self._extra_snapshot_sources.append(actor)

    def get_data_plane_step_metrics(
        self, step_time_s: float, driver_client: Any = None
    ) -> "tuple[dict[str, float], str] | None":
        """This step's data-plane cost and the scope it covers, or ``None``.

        ``None`` when observability is off, so the caller filters rather than
        repeating the check. The scope is the cluster's -- the driver's
        counters plus every worker rank's -- and falls back to the driver's
        alone when the fan-out reached only one process. Reported one way or
        the other, never both, so there is a single answer to "what did the
        data plane cost" rather than two that disagree by roughly the DP
        degree.

        Only the cluster baseline lives here; the driver's stays on the
        client that owns those counters. The driver reading is taken every
        step, even when the cluster view supersedes it, so that a step which
        falls back after N cluster steps differences against last step rather
        than reporting N steps' accumulated history as one.
        """
        driver_client = driver_client or self.dp_client
        if not is_metrics_client(driver_client):
            return None  # observability disabled -> plain adapter
        collect_started = time.perf_counter()
        snapshots = self.collect_data_plane_snapshots(driver_client)
        # The fan-out is part of what observability costs, and the larger
        # part: omitting it reported a twentieth of the real bill. Charged on
        # the fallback path too, where it is the cost of an attempt that
        # failed.
        collect_ms = (time.perf_counter() - collect_started) * 1e3
        # ``collect_data_plane_snapshots`` puts the driver's snapshot first
        # and closing the step window is what reading it means, so the client
        # is handed that snapshot rather than taking a second one -- a second
        # reset would zero every ``step/by_op/*/max_ms``.
        metrics, scope, self._prev_cluster_snapshot = reduce_step_snapshots(
            driver_client,
            snapshots,
            self._prev_cluster_snapshot,
            step_time_s,
            collect_ms,
        )
        return metrics, scope

    # ── 1-hop entrypoints (KVBatchMeta in, no re-fan-out) ──────────────────

    def _dispatch_args(
        self, *, logprob: bool, micro_batch_size: int | None = None
    ) -> tuple[int, dict[str, Any] | None, dict[str, Any] | None, int | None]:
        """Resolve the sharding inputs and check the cap against the effective batch size."""
        dp_world = self.sharding_annotations.get_axis_size("data_parallel")
        spa, dba = self._packing_args(
            "logprob_mb_tokens" if logprob else "train_mb_tokens"
        )
        # An explicit null disables the logprob bound even with a training cap.
        if logprob and "logprob_max_physical_rows_per_dispatch" in self.cfg:
            row_limit = self.cfg["logprob_max_physical_rows_per_dispatch"]
            config_name = "logprob_max_physical_rows_per_dispatch"
        else:
            row_limit = self.cfg.get("train_max_physical_rows_per_dispatch")
            config_name = "train_max_physical_rows_per_dispatch"
        if logprob and micro_batch_size is None:
            micro_batch_size = self.cfg.get("logprob_batch_size")
        if micro_batch_size is None and (not logprob or row_limit is not None):
            # Match AutoModel's default when the logprob batch size is omitted.
            micro_batch_size = self.cfg["train_micro_batch_size"]
        alignment = _dispatch_row_alignment(
            dp_world,
            micro_batch_size=micro_batch_size,
            sequence_packing_args=spa,
            dynamic_batching_args=dba,
        )
        if row_limit is not None and row_limit % alignment:
            raise ValueError(
                f"{config_name}={row_limit} must be divisible by the dispatch "
                f"alignment {alignment}"
            )
        return dp_world, spa, dba, row_limit

    def validate_dispatch_limits(self, *, train: bool, logprobs: bool) -> None:
        """Check automatic splits for the remaining SingleController stages."""
        if train:
            self._dispatch_args(logprob=False)
        if logprobs:
            self._dispatch_args(logprob=True)

    def _with_route_fields(
        self,
        meta: KVBatchMeta,
        base_fields: tuple[str, ...],
        *,
        task_name: str,
        want_routes: bool,
    ) -> KVBatchMeta:
        """Resolve direct versus deferred route storage for one worker request.

        Delegates to :meth:`TQDriverMixin._isolated_meta` so the narrowed
        meta also gets its per-dispatch forward-pad target minted.
        """
        want = self._router_replay_enabled and want_routes
        plan_presence = [ROUTE_PLAN_TAG in tag for tag in (meta.tags or [])]
        if want and any(plan_presence) and not all(plan_presence):
            raise RuntimeError(
                "router replay does not support mixed direct/deferred route "
                "storage in one worker fetch"
            )
        passthrough = bool(want and plan_presence and all(plan_presence))
        extra_info = dict(meta.extra_info or {})
        if passthrough:
            extra_info[ROUTE_PASSTHROUGH_FLAG] = True
        else:
            extra_info.pop(ROUTE_PASSTHROUGH_FLAG, None)
        return self._isolated_meta(
            replace(meta, extra_info=extra_info),
            fields=fields_with_optional_routed_experts(
                base_fields,
                enabled=want and not passthrough,
            ),
            task_name=task_name,
        )

    def _logprob_dispatch(
        self,
        meta: KVBatchMeta,
        *,
        task_name: str,
        worker_method: str,
        common_kwargs: dict[str, Any],
        stop_event: threading.Event | None,
        include_router_replay: bool = False,
        extra_fields: tuple[str, ...] = (),
    ) -> None:
        """Shared body of get_logprobs_from_meta / get_reference_policy_logprobs_from_meta.

        ``extra_fields`` are fetched beyond ``LP_SEED_FIELDS`` (the captured sampler
        head when prev logprobs replay the sampler's support).

        Logprob workers fetch ``LP_SEED_FIELDS`` plus the multimodal
        columns ``_isolated_meta`` unions in, so prev/ref logprobs see the
        same model inputs as the training forward, which is narrowed through
        the same helper. Narrowing the
        meta's field list still keeps rollout-only payload (``content``)
        in TQ. The same shape is used for both prev_lp
        and ref_lp. Workers compute the per-token tensor and commit it to
        TQ via the leader-rank ``_write_back_result_field``; the Ray
        return is always None, so this dispatcher just waits for
        completion.
        """
        dp_world, spa, dba, row_limit = self._dispatch_args(
            logprob=True, micro_batch_size=common_kwargs.get("micro_batch_size")
        )
        for partition in _bounded_meta_partitions(meta, row_limit):
            if stop_event is not None and stop_event.is_set():
                return
            lp_meta = self._with_route_fields(
                partition,
                LP_SEED_FIELDS + extra_fields,
                task_name=task_name,
                want_routes=include_router_replay,
            )
            metas, _ = shard_meta_for_dp(
                lp_meta,
                dp_world=dp_world,
                batch_size=None,
                sequence_packing_args=spa,
                dynamic_batching_args=dba,
            )
            if stop_event is not None and stop_event.is_set():
                return
            futures = self.worker_group.run_all_workers_sharded_data(
                worker_method,
                meta=metas,
                in_sharded_axes=["data_parallel"],
                replicate_on_axes=list(REPLICATED_AXES),
                output_is_replicated=list(REPLICATED_AXES),
                common_kwargs={**common_kwargs, **trace_context_kwargs()},
            )
            # Finish each partition before materializing the next; per-rank
            # returns are None.
            self.worker_group.get_all_worker_results(futures)

    def get_logprobs_from_meta(
        self,
        meta: KVBatchMeta,
        micro_batch_size: Optional[int] = None,
        *,
        stop_event: threading.Event | None = None,
    ) -> None:
        """Write ``prev_logprobs`` to TQ. A stop event cancels only unsent partitions."""
        generation_cfg = self.cfg.get("generation")
        replay = generation_cfg is not None and sampler_replay_enabled(generation_cfg)
        self._logprob_dispatch(
            meta,
            task_name="prev_lp",
            worker_method="get_logprobs_presharded",
            common_kwargs={"micro_batch_size": micro_batch_size},
            stop_event=stop_event,
            include_router_replay=True,
            # Replay renormalizes prev logprobs over the captured sampler support.
            extra_fields=SAMPLER_TOPK_FIELDS if replay else (),
        )

    def get_reference_policy_logprobs_from_meta(
        self,
        meta: KVBatchMeta,
        micro_batch_size: Optional[int] = None,
        *,
        stop_event: threading.Event | None = None,
    ) -> None:
        """Write ``reference_policy_logprobs`` to TQ, skipping unsent partitions on stop."""
        self._logprob_dispatch(
            meta,
            task_name="ref_lp",
            worker_method="get_reference_policy_logprobs_presharded",
            common_kwargs={"micro_batch_size": micro_batch_size},
            stop_event=stop_event,
        )

    # ── split-API fanout (SC async path) ───────────────────────────────────
    #
    # Consumed directly by :class:`SingleControllerActor` so it can stream
    # microbatches without forcing a full-step optimizer.step on every dispatch.
    #
    # Lifecycle (one step open at a time — workers raise on a second
    # ``begin``, so no step identifier is threaded through the API):
    #   begin_train_step                    — open step; broadcast loss_fn/gbs/mbs
    #   train_microbatches_from_meta (N×)   — DP-sharded fwd/bwd, grads accumulate
    #   pause_train_step_with_offloading — park params/optimizer; keep GPU grads
    #   prepare_for_training              — restore an offloaded step
    #   finish_train_step                   — all_reduce + opt.step + sched.step
    #   abort_train_step                    — drop accumulators, no opt.step

    def begin_train_step(
        self,
        loss_fn: LossFunction,
        gbs: Optional[int] = None,
        mbs: Optional[int] = None,
    ) -> None:
        """Open a logical train step on every worker."""
        self._train_step_dispatches = 0
        batch_size = gbs or self.cfg["train_global_batch_size"]
        micro_batch_size = mbs or self.cfg["train_micro_batch_size"]
        if self.flops_tracker is not None:
            self.flops_tracker.reset()
        # run_all_workers_single_data returns plain ObjectRefs (one per
        # GPU), not a MultiWorkerFuture — consume with ray.get, matching
        # every other single-data fan-out in lm_policy.
        futures = self.worker_group.run_all_workers_single_data(
            "begin_train_step_presharded",
            loss_fn=loss_fn,
            gbs=batch_size,
            mbs=micro_batch_size,
            **trace_context_kwargs(),
        )
        ray.get(futures)
        self._open_train_mbs = micro_batch_size

    def pause_train_step_with_offloading(self) -> None:
        """Pause the step, offloading parameters and optimizer state to CPU.

        Pending gradients stay on GPU while the critic runs. Resume with
        ``prepare_for_training``. Only Megatron DDP supports this lifecycle.
        """
        futures = self.worker_group.run_all_workers_single_data(
            "pause_train_step_with_offloading", **trace_context_kwargs()
        )
        ray.get(futures)

    def train_microbatches_from_meta(
        self,
        meta: KVBatchMeta,
        timer: Optional[Timer] = None,
        train_fields: tuple[str, ...] = DP_TRAIN_FIELDS,
        *,
        stop_event: threading.Event | None = None,
    ) -> None:
        """Dispatch one meta slice (DP-sharded) into an open train step.

        Each partition defined by the row cap fans out to every DP rank.
        The backend iterates its internal (pipeline/packed) microbatches
        within each fanout.

        Routes ``meta`` to DP ranks without a logical-batch sizing
        constraint and runs forward+backward; gradients accumulate in
        ``.grad``. Returns nothing — per-microbatch metrics accumulate in
        the workers' open-step state and surface once via
        :meth:`finish_train_step`.

        Args:
            meta: Data-plane metadata for the samples in this chunk.
            timer: Optional timer for nested policy-training measurements.
            train_fields: Columns produced for this step and fetched by workers.
            stop_event: Stop submitting partitions when the controller cancels the call.
        """
        dp_world, spa, dba, row_limit = self._dispatch_args(
            logprob=False, micro_batch_size=self._open_train_mbs
        )
        for partition in _bounded_meta_partitions(meta, row_limit):
            if stop_event is not None and stop_event.is_set():
                return
            # Each partition is isolated on its own, so packing and the forward
            # padding target come only from the rows this dispatch materializes.
            train_meta = self._with_route_fields(
                partition,
                # Raw fields, not pre-wrapped in fields_with_optional_routed_experts:
                # _with_route_fields applies that wrapper itself, gated on both
                # router replay and route-plan passthrough. The opd_full payload
                # column has no such gate, so it is appended here.
                tuple(
                    fields_with_optional_opd_full(
                        train_fields,
                        field=self._opd_full_field,
                        teacher_index_field=self._opd_full_teacher_index_field,
                    )
                ),
                task_name="train",
                want_routes=True,
            )
            with timer.time("policy_training/shard_meta") if timer else nullcontext():
                dp_metas, _ = shard_meta_for_dp(
                    train_meta,
                    dp_world=dp_world,
                    batch_size=None,
                    sequence_packing_args=spa,
                    dynamic_batching_args=dba,
                )

            self._dispatch_train_microbatches(
                dp_metas, timer=timer, stop_event=stop_event
            )

    def train_placed_microbatches(
        self,
        dp_metas: list[KVBatchMeta],
        timer: Optional[Timer] = None,
    ) -> None:
        """Dispatch one producer-assigned metadata batch per logical DP rank.

        The input order is the logical DP-rank order. Producer field lists
        remain unchanged because an SFT loader can provide a narrower schema
        than the rollout training path. Placed batches are not split, because
        their sharding and packing plan belongs to the producer.
        """
        dp_world = self.sharding_annotations.get_axis_size("data_parallel")
        if len(dp_metas) != dp_world:
            raise ValueError(
                "Placed metadata must contain exactly one batch per DP rank: "
                f"got {len(dp_metas)} batches for dp_world={dp_world}."
            )
        config_name = "train_max_physical_rows_per_dispatch"
        row_limit = self.cfg.get(config_name)
        if row_limit is not None:
            rows = sum(meta.size for meta in dp_metas)
            if rows > row_limit:
                raise ValueError(
                    f"Placed metadata contains {rows} physical rows, exceeding "
                    f"{config_name}={row_limit}. Reduce the producer batch size "
                    "or raise the dispatch limit."
                )
        spa, dba = self._packing_args("train_mb_tokens")
        if dba is not None:
            raise ValueError("Placed metadata does not support dynamic batching.")
        if spa is not None and any(
            MICRO_BATCH_INDICES not in meta.extra_info
            or MICRO_BATCH_LENGTHS not in meta.extra_info
            for meta in dp_metas
        ):
            raise ValueError(
                "Placed packed metadata requires producer microbatch shapes."
            )
        train_metas = [
            replace(meta, task_name="train")
            for meta in self._stamp_placed_pad_seqlen(dp_metas)
        ]
        self._dispatch_train_microbatches(train_metas, timer=timer)

    def _stamp_placed_pad_seqlen(
        self, dp_metas: list[KVBatchMeta]
    ) -> list[KVBatchMeta]:
        """Mint one fresh forward padding target across all placed DP batches.

        Returns new metadata rather than mutating the caller's, and ignores any
        inherited target: reusing one would let it ratchet upward across steps
        and pad every later step to a historical maximum. This mirrors
        ``TQDriverMixin._isolated_meta``, which pops the key for the same reason.
        """
        sequence_lengths = [
            length for meta in dp_metas for length in (meta.sequence_lengths or [])
        ]
        if not sequence_lengths:
            return list(dp_metas)
        _, dynamic_args = self._packing_args("train_mb_tokens")
        sequence_round = (
            int(dynamic_args["sequence_length_round"])
            if dynamic_args is not None
            else 1
        )
        pad_multiple = lcm(
            int(self.cfg["make_sequence_length_divisible_by"]),
            sequence_round,
            *(int(meta.extra_info.get("pad_to_multiple", 1)) for meta in dp_metas),
        )
        target = round_up(max(sequence_lengths), pad_multiple)
        return [
            replace(
                meta,
                extra_info={**meta.extra_info, GLOBAL_FORWARD_PAD_SEQLEN: target},
            )
            for meta in dp_metas
        ]

    def _dispatch_train_microbatches(
        self,
        dp_metas: list[KVBatchMeta],
        *,
        timer: Optional[Timer],
        stop_event: threading.Event | None = None,
    ) -> None:
        """Send prepared per-DP metadata into an open train step."""
        if self.flops_tracker is not None:
            for m in dp_metas:
                self.flops_tracker.track_batch(list(m.sequence_lengths or []))

        with (
            timer.time("policy_training/submit_microbatch_futures")
            if timer
            else nullcontext()
        ):
            if stop_event is not None and stop_event.is_set():
                return
            futures = self.worker_group.run_all_workers_sharded_data(
                "train_microbatch_presharded",
                meta=dp_metas,
                in_sharded_axes=["data_parallel"],
                replicate_on_axes=[
                    "context_parallel",
                    "tensor_parallel",
                    "pipeline_parallel",
                ],
                output_is_replicated=[
                    "context_parallel",
                    "tensor_parallel",
                    "pipeline_parallel",
                ],
                common_kwargs=trace_context_kwargs(),
            )
        # Wait for completion only — workers return None (metrics
        # accumulate in their open-step state until finish_train_step).
        self.worker_group.get_all_worker_results(futures)
        self._train_step_dispatches += 1

    def finish_train_step(self) -> dict[str, Any]:
        """Close an open train step: all_reduce, rescale, optimizer.step.

        Returns aggregated per-rank results and the completed policy dispatch count.
        """
        dispatches = self._train_step_dispatches
        try:
            results = ray.get(
                self.worker_group.run_all_workers_single_data(
                    "finish_train_step_presharded",
                    **trace_context_kwargs(),
                )
            )
        finally:
            self._open_train_mbs = None
            self._train_step_dispatches = 0
        # Filter to DP-replica leaders only. ``run_all_workers_single_data``
        # returns one result per GPU (TP×CP×PP×DP), but TP/CP/non-last-PP
        # twins hold identical copies of their DP shard's metric list.
        # Aggregating without dedup inflates every per-token metric by
        # TP*CP*(1 if PP==1 else PP_last_stage_count). A sharded dispatch
        # gets this for free via ``output_is_replicated``; finish has no
        # data to shard, so we dedupe here.
        leader_results = [r for r in results if r.get("is_replica_leader", True)]
        aggregated_results = _aggregate_train_results(leader_results)
        aggregated_results["policy_train_dispatches"] = dispatches

        if self.flops_tracker is not None:
            aggregated_results[TOTAL_FLOPS_KEY] = self.flops_tracker.total_flops
            aggregated_results["num_ranks"] = self.worker_group.cluster.world_size()

        return aggregated_results

    def abort_train_step(self) -> None:
        """Drop partial step state on every worker. No optimizer.step."""
        try:
            ray.get(
                self.worker_group.run_all_workers_single_data(
                    "abort_train_step_presharded",
                    **trace_context_kwargs(),
                )
            )
        finally:
            self._open_train_mbs = None
            self._train_step_dispatches = 0

        if self.flops_tracker is not None:
            self.flops_tracker.reset()

    def start_warmup_first_pass(
        self,
        loss_fn: LossFunction,
        *,
        train_fields: tuple[str, ...],
        run_logprobs: bool,
        seqlens: Optional[list[int]],
    ) -> list[ray.ObjectRef]:
        """Start ``warmup_first_pass`` on every worker; returns one future per rank.

        Resolve the futures before anything else uses the trainer.
        """
        return self.worker_group.run_all_workers_single_data(
            "warmup_first_pass",
            loss_fn=loss_fn,
            train_fields=train_fields,
            run_logprobs=run_logprobs,
            seqlens=seqlens,
        )

    def warmup_first_pass(
        self,
        loss_fn: LossFunction,
        *,
        train_fields: tuple[str, ...],
        run_logprobs: bool,
        seqlens: Optional[list[int]],
    ) -> dict[str, Any]:
        """Run the synthetic warm-up pass on every worker; returns rank 0's summary.

        Must not overlap a train step.
        """
        futures = self.start_warmup_first_pass(
            loss_fn,
            train_fields=train_fields,
            run_logprobs=run_logprobs,
            seqlens=seqlens,
        )
        return ray.get(futures)[0]
