# Copyright (c) 2025, NVIDIA CORPORATION.  All rights reserved.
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
"""TransferQueue awareness for policy workers, isolated from the base class.

Mix into a worker class to add per-rank TQ-mediated entrypoints
(:meth:`train_presharded`, :meth:`get_logprobs_presharded`,
:meth:`get_reference_policy_logprobs_presharded`, and the frozen-teacher
variant) without touching
``BasePolicyWorker``. Subclasses that don't need TQ keep their bare
inheritance and stay zero-cost.

Subclasses must implement :meth:`_get_replica_group` (returns the
NCCL group of TP×CP×PP siblings within this DP rank, or ``None`` for
TP=CP=PP=1) and inherit ``train`` / ``get_logprobs`` /
``get_reference_policy_logprobs`` from the worker base.
"""

from __future__ import annotations

import logging
import os
import time
from collections import Counter
from typing import TYPE_CHECKING, Any, Literal, Optional, cast

import numpy as np
import torch

from nemo_rl.algorithms.loss.interfaces import SEQ_LOGPROB_KEEP_MASK_KEY
from nemo_rl.data.multimodal_utils import PER_TOKEN_MULTIMODAL_FIELDS, PackedTensor
from nemo_rl.data_plane.adapters.tq_mooncake_checkpoint import run_checkpoint_command
from nemo_rl.data_plane.codec import pad_batch
from nemo_rl.data_plane.column_io import fetch_columns
from nemo_rl.data_plane.interfaces import LocalDataPlaneConfig, gdr_enabled
from nemo_rl.data_plane.observability import is_metrics_client
from nemo_rl.data_plane.privilege_prefix import (
    policy_view_meta,
    prepend_privilege_prefix,
    values_to_policy_layout,
)
from nemo_rl.data_plane.schema import (
    ELEM_COUNTS_PER_GB,
    GLOBAL_FORWARD_PAD_SEQLEN,
    INPUT_IDS,
    MICRO_BATCH_INDICES,
    MICRO_BATCH_LENGTHS,
    MICROBATCH_PADDED_FIELDS,
    PPO_VALUE_FIELDS,
    ROUTE_PASSTHROUGH_FLAG,
    ROUTE_PLAN_TAG,
    ROUTED_EXPERTS_ENCODING_FIELD,
    ROUTED_EXPERTS_FIELD,
    ROUTED_EXTRAS_METADATA_FIELD,
    SAMPLE_MASK,
    Layout,
)
from nemo_rl.distributed.batched_data_dict import BatchedDataDict, SequencePackingArgs
from nemo_rl.experience.route_assembly import (
    RouteFragment,
    RouteLayout,
    execute_route_plan,
)
from nemo_rl.telemetry.instrumentation import accepts_trace_context
from nemo_rl.utils.nsys import wrap_with_nvtx_name
from nemo_rl.utils.r3_trace import trace_tq_fetch_payload

if TYPE_CHECKING:
    from nemo_rl.data_plane import KVBatchMeta
    from nemo_rl.data_plane.interfaces import (
        DataPlaneClient,
        DataPlaneRuntimeConfig,
    )

FetchPolicy = Literal["auto", "independent", "leader_broadcast"]

_ROUTE_BLOB = "_route_fragment_blob"
_ROUTE_INDEX = "_route_fragment_index"
_PACKED_WIRE_BROADCAST_CHUNK_BYTES = 256 * 1024 * 1024

# Per-token columns a privileged-value prefix shifts along with input_ids.
_PRIVILEGE_SHIFT_FIELDS = tuple(sorted(PER_TOKEN_MULTIMODAL_FIELDS))


def _pack_route_fragments(
    plans: list[Any], fragments_by_row: list[dict[str, RouteFragment]]
) -> tuple[torch.Tensor, np.ndarray]:
    """Flatten the fragments each row's plan uses into one byte blob.

    Returns the ``uint8`` blob (each fragment once, 8-byte aligned so it can be
    viewed back in place) and a per-row object array of
    ``(key, offset, nbytes, dtype, shape, encoding, extras_metadata_json)``.
    """
    offsets: dict[str, int] = {}
    parts: list[torch.Tensor] = []
    index = np.empty(len(plans), dtype=object)
    nbytes = 0
    for row, (plan, fragments) in enumerate(zip(plans, fragments_by_row)):
        entries = []
        for key in dict.fromkeys(span.staging_key for span in plan.spans):
            if key not in fragments:
                continue
            fragment = fragments[key]
            routes = fragment.routes.detach().cpu().contiguous()
            raw = routes.view(-1).view(torch.uint8)
            if key not in offsets:
                pad = -nbytes % 8
                parts += [torch.zeros(pad, dtype=torch.uint8), raw]
                offsets[key] = nbytes + pad
                nbytes = offsets[key] + raw.numel()
            entries.append(
                (
                    key,
                    offsets[key],
                    raw.numel(),
                    routes.dtype,
                    tuple(routes.shape),
                    fragment.encoding,
                    fragment.extras_metadata_json,
                )
            )
        index[row] = entries
    blob = torch.cat(parts) if parts else torch.empty(0, dtype=torch.uint8)
    return blob, index


def _unpack_route_fragments(
    blob: torch.Tensor, index: np.ndarray
) -> list[dict[str, RouteFragment]]:
    """Inverse of :func:`_pack_route_fragments`; fragments are views of ``blob``."""
    return [
        {
            key: RouteFragment(
                routes=blob[offset : offset + size].view(dtype).view(shape),
                encoding=encoding,
                extras_metadata_json=extras,
            )
            for key, offset, size, dtype, shape, encoding, extras in entries
        }
        for entries in index
    ]


def _broadcast_packed_wire(
    source: Optional[torch.Tensor],
    *,
    total_elements: int,
    dtype: torch.dtype,
    src_device: str,
    bcast_device: Any,
    is_leader: bool,
    src: int,
    group: Any,
    chunk_bytes: int = _PACKED_WIRE_BROADCAST_CHUNK_BYTES,
) -> Optional[torch.Tensor]:
    """Stream a packed column through bounded collective-device buffers."""
    if total_elements < 0:
        raise ValueError(f"total_elements must be non-negative, got {total_elements}")
    if chunk_bytes <= 0:
        raise ValueError(f"chunk_bytes must be positive, got {chunk_bytes}")

    collective_device = torch.device(bcast_device)
    element_size = torch.empty((), dtype=dtype).element_size()
    chunk_elements = max(1, chunk_bytes // element_size)

    if is_leader:
        if source is None:
            raise ValueError("packed-wire leader must provide a source tensor")
        if source.numel() != total_elements:
            raise ValueError(
                "packed-wire source size does not match descriptor: "
                f"{source.numel()} != {total_elements}"
            )
        if not source.is_contiguous():
            raise ValueError("packed-wire source tensor must be contiguous")
        payload = source
    else:
        # The descriptor contains the leader's device ordinal. Reconstruct
        # accelerator payloads on this rank's device, not the leader's.
        device_type = torch.device(src_device).type
        device = (
            collective_device
            if device_type == collective_device.type
            else torch.device(device_type)
        )
        payload = torch.empty(total_elements, dtype=dtype, device=device)

    # CPU TQ payload over NCCL: reuse one small device buffer for the entire
    # column. Same-device payloads can broadcast slices directly.
    staging = None
    if total_elements and payload.device != collective_device:
        staging = torch.empty(
            min(total_elements, chunk_elements), dtype=dtype, device=collective_device
        )

    for start in range(0, total_elements, chunk_elements):
        chunk = payload[start : start + chunk_elements]
        wire = chunk if staging is None else staging[: chunk.numel()]
        if staging is not None and is_leader:
            wire.copy_(chunk)
        collective_wire = wire.view(torch.uint8) if dtype == torch.int16 else wire
        torch.distributed.broadcast(collective_wire, src=src, group=group)
        if staging is not None and not is_leader:
            chunk.copy_(wire)

    return None if is_leader else payload


def _broadcast_batched_data_dict(
    data: Optional[BatchedDataDict[Any]],
    *,
    is_leader: bool,
    src: int,
    group: Any,
) -> BatchedDataDict[Any]:
    """Broadcast a BatchedDataDict from ``src`` to all ranks in ``group``.

    Two-phase to avoid pickling tensor payloads on the hot path: a small
    descriptor (per-key dtype/shape) ships via ``broadcast_object_list``
    first, then each tensor's data ships via ``broadcast`` on its
    transport device. The leader supplies ``data``; non-leaders pass
    ``None`` and get an empty BatchedDataDict filled in-place.

    Int16 payloads use byte views because Gloo and NCCL do not support that
    collective dtype. This preserves the original storage without widening.
    """
    # NCCL groups can only broadcast CUDA tensors; pick the broadcast
    # device from the group backend so CPU TQ outputs are moved to GPU
    # before NCCL broadcast.
    backend = torch.distributed.get_backend(group)
    bcast_device: Any = torch.cuda.current_device() if backend == "nccl" else "cpu"

    # Leader-only: keep physical segments uncoalesced until their broadcast
    # turn so only one packed payload is staged on the GPU at a time.
    packed_segments: dict[str, list[torch.Tensor]] = {}
    leader_error: Exception | None = None

    if is_leader:
        try:
            assert data is not None, "leader must provide non-None data"
            descriptor: list[Any] = []
            for k, v in data.items():
                if isinstance(v, torch.Tensor) and v.is_nested:
                    descriptor.append(
                        (
                            k,
                            "nested",
                            str(v.dtype),
                            tuple(v.values().shape),
                            v.offsets().cpu(),
                            str(v.device),
                        )
                    )
                elif isinstance(v, torch.Tensor):
                    descriptor.append(
                        (k, "tensor", str(v.dtype), tuple(v.shape), str(v.device))
                    )
                elif isinstance(v, PackedTensor):
                    header, shapes, dtype, source_device, packed_segments[k] = (
                        v.broadcast_parts()
                    )
                    descriptor.append(
                        (k, "packed_tensor", header, shapes, dtype, source_device)
                    )
                elif (
                    v is None
                    or isinstance(v, (str, int, float, bool))
                    or (isinstance(v, np.ndarray) and v.dtype == object)
                ):
                    # Scalars and object arrays are what the raw branch is for:
                    # small, and cheap to pickle into the object list.
                    descriptor.append((k, "raw", v))
                else:
                    raise TypeError(
                        f"Field {k!r}: unexpected broadcast type "
                        f"{type(v).__name__}. "
                        "The replica-group broadcast carries torch.Tensor, "
                        "PackedTensor, np.ndarray[object] and scalars; a bulk "
                        "wrapper must get its own branch rather than being pickled."
                    )
        except Exception as error:
            # Every rank must enter the first collective, even when the source
            # cannot describe its batch. Otherwise the peers wait indefinitely.
            leader_error = error
            payload: list[Any] = [("error", type(error).__name__, str(error))]
        else:
            payload = [("ok", descriptor)]
    else:
        payload = [None]

    torch.distributed.broadcast_object_list(payload, src=src, group=group)
    status, *contents = payload[0]
    if status == "error":
        if leader_error is not None:
            raise leader_error
        error_type, error_message = contents
        raise RuntimeError(
            f"Broadcast source rank {src} failed while describing its batch "
            f"({error_type}): {error_message}"
        )

    assert status == "ok"
    descriptor = contents[0]

    # pyrefly: ignore  # bad-assignment
    out: BatchedDataDict[Any] = data if is_leader else BatchedDataDict()
    for entry in descriptor:
        key = entry[0]
        kind = entry[1]
        if kind == "tensor":
            dtype_str, shape, src_device = entry[2], entry[3], entry[4]
            dtype = getattr(torch, dtype_str.split(".")[-1])
            if is_leader:
                # Send logical order without replacing the leader's original view.
                tensor = (
                    out[key]
                    .to(
                        device=bcast_device,
                        memory_format=torch.contiguous_format,
                    )
                    .contiguous()
                )
            else:
                tensor = torch.empty(shape, dtype=dtype, device=bcast_device)
            # Flatten first so scalars also support dtype reinterpretation.
            wire = (
                tensor.reshape(-1).view(torch.uint8) if dtype == torch.int16 else tensor
            )
            torch.distributed.broadcast(wire, src=src, group=group)
            del wire
            if not is_leader:
                if torch.device(src_device).type != torch.device(bcast_device).type:
                    tensor = tensor.to(src_device)
                out[key] = tensor
            del tensor
        elif kind == "nested":
            dtype_str, shape, offsets, src_device = entry[2:]
            if is_leader:
                values = out[key].values().to(bcast_device)
            else:
                dtype = getattr(torch, dtype_str.split(".")[-1])
                values = torch.empty(shape, dtype=dtype, device=bcast_device)
            if values.numel():
                wire = (
                    values.view(torch.uint8) if values.dtype == torch.int16 else values
                )
                torch.distributed.broadcast(wire, src=src, group=group)
                del wire
            if not is_leader:
                if torch.device(src_device).type != torch.device(bcast_device).type:
                    values = values.to(src_device)
                out[key] = torch.nested.nested_tensor_from_jagged(
                    values, offsets.to(values.device)
                )
            del values
        elif kind == "packed_tensor":
            header, shapes, dtype_str, source_device = entry[2:]
            dtype = getattr(torch, dtype_str.split(".")[-1])
            numel = sum(
                torch.Size(shape).numel() for shape in shapes if shape is not None
            )
            if is_leader:
                segments = packed_segments.pop(key)
                source = (
                    torch.cat([segment.contiguous().view(-1) for segment in segments])
                    if segments
                    else torch.empty(
                        0,
                        dtype=dtype,
                        device=torch.device(source_device),
                    )
                )
            else:
                source = None
            tensor = _broadcast_packed_wire(
                source,
                total_elements=numel,
                dtype=dtype,
                src_device=source_device,
                bcast_device=bcast_device,
                is_leader=is_leader,
                src=src,
                group=group,
            )
            if not is_leader:
                assert tensor is not None
                out[key] = header.rebuild_from_broadcast_parts(shapes, tensor)
            del source
            del tensor
        else:
            if not is_leader:
                out[key] = entry[2]
    return out


def _materialize_fetched(
    td: Any,
    *,
    local_batch: bool,
    layout: Layout,
    pad_value_dict: dict[str, int | float] | None,
    pad_to_seqlen: int,
    tags: list[dict[str, Any]] | None = None,
) -> BatchedDataDict[Any]:
    """Materialize a fetched TensorDict with the reader that matches the writer.

    ``materialize`` and ``materialize_local`` are not interchangeable. The
    local adapter stores each non-tensor column as one ``NonTensorData`` with
    ``batch_size=(N,)``, and ``materialize`` reads a ``NonTensorData`` as a
    single row, so calling it on a local batch collapses N rows into 1 without
    raising. Both readers are picked from the same ``local_batch`` flag, so
    this only guards against a future edit that changes one of the two
    branches; it costs the TQ path one ``isinstance`` per column.
    """
    from tensordict import NonTensorData

    from nemo_rl.data_plane import materialize
    from nemo_rl.data_plane.adapters.local import materialize_local

    if not local_batch:
        batched = [
            str(key)
            for key in td.keys(include_nested=False)
            if isinstance(td.get(key), NonTensorData)
        ]
        if batched:
            raise TypeError(
                f"materialize() cannot read process-local columns {sorted(batched)}: "
                "each holds a whole column in one NonTensorData and would collapse "
                "to a single row. This batch needs materialize_local()."
            )
    if local_batch:
        return materialize_local(
            td,
            layout=layout,
            pad_value_dict=pad_value_dict,
            pad_to_seqlen=pad_to_seqlen,
        )
    return materialize(
        td,
        layout=layout,
        pad_value_dict=pad_value_dict,
        pad_to_seqlen=pad_to_seqlen,
        tags=tags,
    )


def _scatter_token_rows(
    rows: list[torch.Tensor],
    row_index: torch.Tensor,
    *,
    seq_shape: tuple[int, int],
    name: str,
) -> torch.Tensor:
    """Place per-row next-token values back in batch order.

    Each row holds next-token values ``[L - 1]`` for a row the worker saw with
    width ``L``, and ``rows[i]`` belongs to batch row ``row_index[i]``. The result
    uses the ``get_logprobs`` layout: ``[B, S]`` with a zero at position 0 and
    zeros past each row's width.
    """
    indices = row_index.tolist()
    if len(rows) != len(indices) or len(indices) != seq_shape[0]:
        raise RuntimeError(
            f"train returned {len(rows)} {name} rows for "
            f"{len(indices)} sharded rows of a {seq_shape[0]}-row batch"
        )
    values = torch.zeros(seq_shape, dtype=torch.float32)
    for index, row in zip(indices, rows):
        values[index, 1 : 1 + row.numel()] = row
    return values


class TQWorkerMixin:
    """Adds TransferQueue per-rank fetch/write-back to a policy worker.

    The driver-side ``TQPolicy`` fans out per-rank ``KVBatchMeta``;
    each worker calls ``self._fetch(meta, ...)`` to pull its slice from
    TQ and runs the existing per-rank method body.
    """

    _dp_client: Optional[DataPlaneClient] = None
    _route_fallback_counts: Counter[str] = Counter()

    def setup_data_plane(self, cfg: DataPlaneRuntimeConfig) -> None:
        """Create this worker process's configured data-plane client.

        Called once by the driver after worker construction. Idempotent.
        """
        # Models that insert media before CP input selection
        # (``model_slices_context_parallel_inputs``) need the caller to hand
        # them full, unsliced THD rows. That is what they get: ``_fetch``
        # leader-fetches one DP slice and NCCL-broadcasts it across the
        # replica group, which is TP x CP x PP siblings of a single DP rank,
        # so every CP sibling sees identical full rows and the model applies
        # its own post-embedding slice. ``train_presharded`` and both logprob
        # entrypoints then delegate to the same ``train`` / ``get_logprobs``
        # that carry the flag into ``models/megatron/data.py``.
        #
        # ``train_microbatch_presharded`` lands in ``_train_microbatch_body``,
        # which applies the same media-token validity mask and model packing/CP
        # capability flags as the regular training path.
        if self._dp_client is not None:
            return
        self._route_fallback_counts = Counter()
        from nemo_rl.data_plane import build_data_plane_client

        # ``LocalDataPlaneConfig`` is the process-local plane: no TQ, no
        # mooncake, so no GDR to order against a CUDA context.
        if (
            not isinstance(cfg, LocalDataPlaneConfig)
            and gdr_enabled(cfg)
            and not torch.cuda.is_initialized()
        ):
            raise RuntimeError(
                "CUDA must be initialized before attaching TransferQueue with GDR"
            )

        # bootstrap=False — the driver already created the named
        # controller actor; this process attaches as a client.
        self._dp_client = build_data_plane_client(cfg, bootstrap=False)

    def mooncake_checkpoint(self, body: dict[str, Any]) -> dict[str, Any] | None:
        """Run an owner-local checkpoint command; return metadata, never payloads."""
        return run_checkpoint_command(body)

    def _require_dp_client(self) -> DataPlaneClient:
        if self._dp_client is None:
            raise RuntimeError(
                "Data-plane client not initialised on worker. The driver "
                "must call setup_data_plane(cfg) before invoking any "
                "*_presharded entrypoint."
            )
        return self._dp_client

    def _get_replica_group(self) -> Optional[Any]:
        """NCCL group of TP×CP×PP siblings within this DP rank.

        ``None`` means "no siblings" (TP=CP=PP=1). Subclasses must
        override using their parallelism state (Automodel ``device_mesh``,
        Megatron ``parallel_state``). Returning ``None`` makes
        :meth:`_fetch` use independent fetch; returning a group makes
        it use leader-fetch + NCCL broadcast.
        """
        return None

    def _routed_experts_layout(self) -> RouteLayout:
        """Return the model-owned route layout (MoE layer numbers, total layers, top-k)."""
        raise NotImplementedError(
            "the router-replay policy worker must provide the route layout"
        )

    def _pad_value_dict(self) -> dict[str, Any]:
        """Per-field pad value used by :func:`materialize` to detile the jagged wire format.

        Token-id fields use the tokenizer pad id.
        """
        pad_id = getattr(getattr(self, "tokenizer", None), "pad_token_id", None)
        if pad_id is None:
            return {}
        return {"input_ids": pad_id, "prompt_ids_for_adv": pad_id}

    def _forward_pad_seqlen(self, meta: "KVBatchMeta") -> int:
        """Cross-DP forward pad target, minted by :meth:`TQPolicy._stamp_pad_seqlen`."""
        return int((meta.extra_info or {}).get(GLOBAL_FORWARD_PAD_SEQLEN, 0))

    def get_data_plane_snapshot(self) -> "dict[str, Any] | None":
        """This rank's data-plane counters, for cluster-wide aggregation.

        Returns ``None`` when observability is off or no client exists, so
        the driver can filter rather than special-case. The payload is
        counters only (about 1 kB), not tensors.

        Closes this rank's step window (``step_wall_ms``, ``step_max_ms``) as
        it reads, since the driver calls this once per step. Neither a sum
        the cluster reduces with a max nor a max itself can be differenced
        out of a cumulative counter, so without the reset the cluster's
        per-step figures would latch at the worst call ever seen.
        """
        if not is_metrics_client(self._dp_client):
            return None
        return self._dp_client.snapshot(reset_step_window=True)

    def _fetch(
        self,
        meta: "KVBatchMeta",
        *,
        layout: Layout = "padded",
        fetch_policy: FetchPolicy = "auto",
        preprocess: Optional[Any] = None,
        dp_aligned_seq_len: bool = True,
    ) -> BatchedDataDict[Any]:
        """Fetch this rank's slice from TQ and return a BatchedDataDict.

        Args:
            meta: Per-rank ``KVBatchMeta`` from :func:`shard_meta_for_dp`.
                Forward-pass pad target is read from
                ``meta.extra_info[GLOBAL_FORWARD_PAD_SEQLEN]`` minted by
                :meth:`TQPolicy._stamp_pad_seqlen`.
            layout: Materialization layout (``"padded"`` or ``"jagged"``).
            fetch_policy: ``"auto"`` uses leader-fetch + NCCL broadcast when
                :meth:`_get_replica_group` returns a group, else independent
                fetch (cheapest for TP=CP=PP=1). ``"independent"`` forces
                every sibling to fetch. ``"leader_broadcast"`` forces the
                broadcast path and asserts a replica group exists.
            preprocess: Optional ``(worker, td) -> td`` applied between
                materialize and return.
            dp_aligned_seq_len: When True (default), right-pad the seq
                dim for the forward pass. Disabled in tests that want
                to observe per-rank local-pad behavior.

        Returns:
            ``BatchedDataDict`` of this rank's slice.
        """
        if fetch_policy not in {"auto", "independent", "leader_broadcast"}:
            raise ValueError(f"unknown fetch_policy: {fetch_policy!r}")

        from nemo_rl.data_plane.adapters.local import is_local_batch_meta

        pad_value_dict = self._pad_value_dict()
        replica_group = (
            self._get_replica_group()
            if fetch_policy in {"auto", "leader_broadcast"}
            else None
        )
        if fetch_policy == "leader_broadcast" and replica_group is None:
            raise RuntimeError(
                "_fetch(fetch_policy='leader_broadcast') requires a "
                "replica group, but _get_replica_group() returned None."
            )

        pad_to_seqlen = self._forward_pad_seqlen(meta) if dp_aligned_seq_len else 0
        local_batch = is_local_batch_meta(meta)

        if replica_group is not None and replica_group.size() > 1:
            is_leader = self._is_replica_leader()
            leader = torch.distributed.get_global_rank(replica_group, 0)
            # Ship route fragments (~valid tokens) instead of the padded table
            # and let every rank assemble locally; see _pack_route_fragments.
            route_passthrough = bool(
                (meta.extra_info or {}).get(ROUTE_PASSTHROUGH_FLAG)
            )
            ship_fragments = (
                route_passthrough
                and os.environ.get("NRL_ROUTE_BCAST", "fragments") != "dense"
            )
            plans = self._route_plans(meta) if ship_fragments else []
            wire_layout = (
                "padded" if route_passthrough and not ship_fragments else "jagged"
            )
            if is_leader:
                dp_client = self._require_dp_client()
                if local_batch:
                    td = dp_client.get_data(
                        meta,
                        select_fields=list(meta.fields),  # type: ignore[no-matching-overload]
                    )
                else:
                    td = fetch_columns(dp_client, meta, meta.fields)
                data = _materialize_fetched(
                    td,
                    local_batch=local_batch,
                    layout=wire_layout,
                    pad_value_dict=pad_value_dict,
                    pad_to_seqlen=pad_to_seqlen,
                    tags=meta.tags,
                )
                if ship_fragments:
                    fragments_by_row, _, _ = self._route_fragments_by_row(plans)
                    data[_ROUTE_BLOB], data[_ROUTE_INDEX] = _pack_route_fragments(
                        plans, fragments_by_row
                    )
                else:
                    data = self._maybe_assemble_routed_experts(meta, data)
            else:
                data = None
            data = _broadcast_batched_data_dict(
                data,
                is_leader=is_leader,
                src=leader,
                group=replica_group,
            )
            if wire_layout != layout:
                data = pad_batch(
                    data, pad_value_dict, pad_to_seqlen, skip=MICROBATCH_PADDED_FIELDS
                )
            if ship_fragments:
                fragments_by_row = _unpack_route_fragments(
                    data.pop(_ROUTE_BLOB), data.pop(_ROUTE_INDEX)
                )
                data = self._assemble_routed_experts(
                    meta, data, plans, fragments_by_row, record_fallbacks=is_leader
                )
            trace_tq_fetch_payload(
                stage=meta.task_name or "unknown",
                keys=meta.sample_ids,
                data=data,
            )
            if preprocess is not None:
                data = preprocess(self, data)
            return data

        dp_client = self._require_dp_client()
        if local_batch:
            td = dp_client.get_data(
                meta,
                select_fields=list(meta.fields),  # type: ignore[no-matching-overload]
            )
        else:
            td = fetch_columns(dp_client, meta, meta.fields)
        data = _materialize_fetched(
            td,
            local_batch=local_batch,
            layout=layout,
            pad_value_dict=pad_value_dict,
            pad_to_seqlen=pad_to_seqlen,
            tags=meta.tags,
        )
        data = self._maybe_assemble_routed_experts(meta, data)
        trace_tq_fetch_payload(
            stage=meta.task_name or "unknown",
            keys=meta.sample_ids,
            data=data,
        )
        if preprocess is not None:
            data = preprocess(self, data)
        return data

    def _fetch_route_fragments(
        self,
        *,
        keys: list[str],
        partition_id: str,
    ) -> dict[str, RouteFragment]:
        """Fetch a unique key set in one request and preserve request identity."""
        if not keys:
            return {}
        rows = self._require_dp_client().get_samples(
            sample_ids=keys,
            partition_id=partition_id,
            select_fields=[
                ROUTED_EXPERTS_FIELD,
                ROUTED_EXPERTS_ENCODING_FIELD,
                ROUTED_EXTRAS_METADATA_FIELD,
            ],
        )
        n_rows = int(rows.batch_size[0]) if len(rows.batch_size) else 0
        if n_rows != len(keys):
            raise KeyError(f"requested {len(keys)} route rows, got {n_rows}")
        route_column = rows.get(ROUTED_EXPERTS_FIELD)
        encoding_column = rows.get(ROUTED_EXPERTS_ENCODING_FIELD)
        metadata_column = rows.get(ROUTED_EXTRAS_METADATA_FIELD)
        if route_column is None or encoding_column is None or metadata_column is None:
            raise KeyError("deferred route row is missing integrity metadata")
        return {
            key: RouteFragment(
                routes=route_column[index],
                encoding=int(encoding_column[index].reshape(-1)[0].item()),
                extras_metadata_json=bytes(
                    int(value) for value in metadata_column[index].reshape(-1).tolist()
                ),
            )
            for index, key in enumerate(keys)
        }

    def _route_fragments_by_row(
        self,
        decoded: list[Any],
    ) -> tuple[list[dict[str, RouteFragment]], int, float]:
        """Use one normal-path batch read; isolate error retries per rollout."""
        partitions = {plan.staging_partition for plan in decoded}
        if len(partitions) != 1:
            raise RuntimeError(
                f"deferred route plans use mixed staging partitions: {partitions}"
            )
        partition_id = next(iter(partitions))
        keys = list(
            dict.fromkeys(
                span.staging_key
                for plan in decoded
                for span in plan.spans
                if span.staged_route_len > 0
            )
        )
        fetch_start = time.perf_counter()
        try:
            fragments = self._fetch_route_fragments(
                keys=keys,
                partition_id=partition_id,
            )
        except Exception as batch_error:  # noqa: BLE001 - isolate fallback by rollout
            logging.getLogger(__name__).warning(
                "deferred route batch fetch failed; isolating by rollout: %s",
                batch_error,
            )
            per_row: list[dict[str, RouteFragment]] = []
            for plan in decoded:
                row_keys = list(
                    dict.fromkeys(
                        span.staging_key
                        for span in plan.spans
                        if span.staged_route_len > 0
                    )
                )
                try:
                    per_row.append(
                        self._fetch_route_fragments(
                            keys=row_keys,
                            partition_id=partition_id,
                        )
                    )
                except Exception:  # noqa: BLE001 - this rollout becomes sentinel
                    per_row.append({})
            return (
                per_row,
                len(keys),
                (time.perf_counter() - fetch_start) * 1000.0,
            )
        return (
            [fragments for _ in decoded],
            len(keys),
            (time.perf_counter() - fetch_start) * 1000.0,
        )

    def _maybe_assemble_routed_experts(
        self,
        meta: "KVBatchMeta",
        data: BatchedDataDict[Any],
    ) -> BatchedDataDict[Any]:
        """Materialize deferred routes at the policy worker consumption boundary."""
        if not (meta.extra_info or {}).get(ROUTE_PASSTHROUGH_FLAG):
            return data
        plans = self._route_plans(meta)
        fragments_by_row, _, _ = self._route_fragments_by_row(plans)
        return self._assemble_routed_experts(
            meta, data, plans, fragments_by_row, record_fallbacks=True
        )

    def _route_plans(self, meta: "KVBatchMeta") -> list[Any]:
        from nemo_rl.experience.route_plan import decode_route_plan

        tags = meta.tags or []
        if len(tags) != len(meta.sample_ids):
            raise RuntimeError(
                "deferred route tags must align with sample_ids: "
                f"{len(tags)} tags for {len(meta.sample_ids)} rows"
            )
        for index, tag in enumerate(tags):
            if ROUTE_PLAN_TAG not in tag:
                raise RuntimeError(
                    f"deferred route plan missing for row {meta.sample_ids[index]!r}"
                )
        return [decode_route_plan(tag[ROUTE_PLAN_TAG]) for tag in tags]

    def _assemble_routed_experts(
        self,
        meta: "KVBatchMeta",
        data: BatchedDataDict[Any],
        plans: list[Any],
        fragments_by_row: list[dict[str, RouteFragment]],
        *,
        record_fallbacks: bool,
    ) -> BatchedDataDict[Any]:
        """Build the padded routes table from already-fetched fragments."""
        from nemo_rl.models.generation.interfaces import (
            ROUTED_EXPERTS_MISSING_ROUTE_SENTINEL,
        )

        # The worker supplies the real model layout — the authoritative shape
        # check, and what lets a full-layer vLLM fragment be reduced to the
        # MoE columns a hybrid model trains.
        layout = self._routed_experts_layout()
        num_moe_layers, top_k = layout.dims
        input_lengths = data["input_lengths"].reshape(-1).cpu().long()
        offsets = torch.nn.functional.pad(input_lengths.cumsum(0), (1, 0))
        values = torch.full(
            (int(offsets[-1]), num_moe_layers, top_k),
            ROUTED_EXPERTS_MISSING_ROUTE_SENTINEL,
            dtype=torch.int16,
        )
        request_fallbacks: Counter[str] = Counter()
        for row_index, (plan, fragments) in enumerate(zip(plans, fragments_by_row)):
            canonical_len = int(input_lengths[row_index])
            tensor, reason = execute_route_plan(
                plan,
                fragments,
                layout=layout,
                canonical_len=canonical_len,
            )
            if tensor is None:
                # The row stays all-sentinel: the model falls back to its own
                # router for exactly these positions (counted, not fatal).
                request_fallbacks[reason or "unknown"] += 1
            else:
                start = int(offsets[row_index])
                values[start : start + canonical_len] = tensor

        if record_fallbacks:
            self._route_fallback_counts.update(request_fallbacks)
            if request_fallbacks:
                logging.getLogger(__name__).warning(
                    "deferred route fallback for %d/%d rollouts: %s",
                    sum(request_fallbacks.values()),
                    len(plans),
                    dict(request_fallbacks),
                )
        data[ROUTED_EXPERTS_FIELD] = torch.nested.nested_tensor_from_jagged(
            values, offsets
        )
        return data

    def _apply_packing_prep(self, data: BatchedDataDict[Any]) -> BatchedDataDict[Any]:
        """Re-derive ``micro_batch_indices`` / ``micro_batch_lengths`` on the local slice.

        Uses ``shard_by_batch_size(shards=1, ...)``. The legacy DP path computes those
        as a side effect of the DP-shard call; the TQ presharded path receives a
        per-rank slice without them set, so we recompute here using ``self.cfg``.
        """
        return self._apply_packing_prep_with_order(data)[0]

    def _apply_packing_prep_with_order(
        self, data: BatchedDataDict[Any]
    ) -> tuple[BatchedDataDict[Any], Optional[list[int]]]:
        """Like :meth:`_apply_packing_prep`, also returning the row permutation.

        Packing and dynamic batching reorder rows; the second value maps each new
        row to its index in ``data`` (None when rows keep their order).
        """
        cfg = getattr(self, "cfg", None)
        if not isinstance(cfg, dict):
            return data, None
        seqpack = cfg.get("sequence_packing", {}) or {}
        dynbatch = cfg.get("dynamic_batching", {}) or {}

        if seqpack.get("enabled", False):
            spa: SequencePackingArgs = {
                "algorithm": seqpack["algorithm"],
                "input_key": "input_ids",
                "input_lengths_key": "input_lengths",
                "sequence_length_pad_multiple": cfg[
                    "make_sequence_length_divisible_by"
                ],
                "max_tokens_per_microbatch": seqpack["train_mb_tokens"],
            }
            microbatch_order = seqpack.get("microbatch_order")
            if microbatch_order is not None:
                spa["microbatch_order"] = microbatch_order
            packed, order = data.shard_by_batch_size(
                shards=1,
                batch_size=None,
                sequence_packing_args=spa,
            )
            return packed[0], cast(list[int], order)

        if dynbatch.get("enabled", False):
            dba = {
                "input_key": "input_ids",
                "input_lengths_key": "input_lengths",
                "sequence_length_round": dynbatch["sequence_length_round"],
                "max_tokens_per_microbatch": dynbatch["train_mb_tokens"],
            }
            sharded, order = data.shard_by_batch_size(
                shards=1,
                batch_size=None,
                # pyrefly: ignore  # bad-argument-type
                dynamic_batching_args=dba,
            )
            return sharded[0], cast(list[int], order)

        return data, None

    def _attach_or_repack_pack_metadata(
        self,
        data: BatchedDataDict[Any],
        meta: "KVBatchMeta",
    ) -> BatchedDataDict[Any]:
        """Trust driver-supplied packing metadata or re-derive locally.

        When the driver pre-balanced packing across DP ranks it ships
        ``micro_batch_indices`` / ``micro_batch_lengths`` (and optionally
        ``elem_counts_per_gb``) in ``meta.extra_info``. Locally
        re-packing produces variable bin counts across DP groups and
        desyncs Megatron's per-microbatch collectives — trust the driver
        when it provided the metadata.
        """
        return self._attach_or_repack_with_order(data, meta)[0]

    def _attach_or_repack_with_order(
        self,
        data: BatchedDataDict[Any],
        meta: "KVBatchMeta",
    ) -> tuple[BatchedDataDict[Any], Optional[list[int]]]:
        """:meth:`_attach_or_repack_pack_metadata` plus the local row permutation."""
        extra = meta.extra_info or {}
        if MICRO_BATCH_INDICES in extra and MICRO_BATCH_LENGTHS in extra:
            data.micro_batch_indices = extra[MICRO_BATCH_INDICES]
            data.micro_batch_lengths = extra[MICRO_BATCH_LENGTHS]
            if ELEM_COUNTS_PER_GB in extra:
                data.elem_counts_per_gb = extra[ELEM_COUNTS_PER_GB]
            return data, None
        return self._apply_packing_prep_with_order(data)

    def _local_coords(self) -> dict[str, int]:
        """This worker's (axis -> local-rank) mapping.

        Subclasses MUST override: Automodel reads ``device_mesh``,
        Megatron reads ``parallel_state``. There's no honest default —
        a missing impl would silently make every rank a writeback
        leader and re-create the ``-601 ILLEGAL_CLIENT`` duplicate-write
        bug.
        """
        raise NotImplementedError(
            f"{type(self).__name__} must implement _local_coords() to gate TQ writeback. "
            "Return (axis -> local rank) from the worker's parallelism state."
        )

    def _is_replica_leader(self) -> bool:
        """True iff this rank should perform per-DP-rank-unique side-effects.

        Examples include TQ write-back. Shares the same predicate the
        driver uses to gate dispatch (:meth:`NamedSharding.is_axis_zero`)
        — fed by per-worker :meth:`_local_coords` instead of
        ``NamedSharding.get_worker_coords``; same answer either way.
        """
        from nemo_rl.distributed.named_sharding import REPLICATED_AXES, NamedSharding

        return NamedSharding.is_axis_zero(self._local_coords(), REPLICATED_AXES)

    def _is_stage_local_writer(self) -> bool:
        """True iff this rank is the TP/CP-zero rank of its own pipeline stage.

        Unlike :meth:`_is_replica_leader` this does not pin the pipeline stage,
        so it selects one rank per stage rather than one per DP rank. Callers
        must therefore only write outputs that exist on a single stage; see
        :meth:`_write_back_stage_local`.
        """
        from nemo_rl.distributed.named_sharding import NamedSharding

        return NamedSharding.is_axis_zero(
            self._local_coords(), ("tensor_parallel", "context_parallel")
        )

    def _write_back_stage_local(
        self,
        meta: "KVBatchMeta",
        fields: dict[str, torch.Tensor],
    ) -> None:
        """Write fields produced on exactly one pipeline stage.

        The ordinary :meth:`_write_back` writes from the replica leader, which
        sits on stage 0. Outputs that only the last stage holds -- notably the
        full-vocabulary MOPD teacher payload -- would then have to be broadcast
        backwards just to be written, which for a per-token payload means moving
        gigabytes across the pipeline group for nothing. This writes from the
        stage that already owns the data instead.

        Single-writer safety comes from the caller: it must pass fields that are
        absent (``None``) on every other stage, so exactly one stage reaches this
        and :meth:`_is_stage_local_writer` picks one rank within it.

        Args:
            meta: Per-rank ``KVBatchMeta`` for this slice.
            fields: Map of field name to tensor to write back.
        """
        if not self._is_stage_local_writer() or not fields:
            return
        from nemo_rl.data_plane.column_io import write_columns

        write_columns(self._require_dp_client(), meta, fields)

    def _write_back(
        self,
        meta: "KVBatchMeta",
        fields: dict[str, torch.Tensor],
    ) -> None:
        """Leader-only ``put_samples(meta.sample_ids, fields=...)``.

        Per-token fields are jagged-packed via :func:`pack_per_token_field`
        so they land with the same row lengths as the initial put;
        without this a worker write-back (rectangular ``[N, S]``) would
        mismatch the jagged ``input_ids`` on the next read.

        Args:
            meta: Per-rank ``KVBatchMeta`` for this slice.
            fields: Map of field name to tensor to write back.
        """
        if not self._is_replica_leader() or not fields:
            return
        from nemo_rl.data_plane.column_io import write_columns

        write_columns(self._require_dp_client(), meta, fields)

    def _write_back_result_field(
        self,
        meta: "KVBatchMeta",
        result: Any,
        *,
        result_key: str,
        tq_field: str,
        keep_on_gpu: bool = False,
    ) -> None:
        """Single chokepoint for ``*_presharded`` write-backs.

        ``result`` is checked via the ``Mapping`` ABC because
        ``BatchedDataDict`` is a ``UserDict`` (not ``dict``).

        Args:
            meta: Per-rank ``KVBatchMeta`` for this slice.
            result: Worker output containing ``result_key``.
            result_key: Key into ``result`` for the tensor to write back.
            tq_field: Field name on the TQ side.
            keep_on_gpu: Write the tensor from its own device instead of
                copying it to CPU first.
        """
        if not self._is_replica_leader():
            return
        if self._dp_client is None:
            return
        from collections.abc import Mapping

        if not isinstance(result, Mapping) or result_key not in result:
            raise RuntimeError(
                f"_write_back_result_field: result type {type(result).__name__} "
                f"missing key {result_key!r}; cannot write back."
            )
        val = result[result_key]
        if not isinstance(val, torch.Tensor):
            raise TypeError(
                f"_write_back_result_field: result[{result_key!r}] is "
                f"{type(val).__name__}, expected torch.Tensor."
            )
        if val.shape[0] != len(meta.sample_ids):
            raise ValueError(
                f"_write_back_result_field: shape mismatch — "
                f"result[{result_key!r}] has batch dim {val.shape[0]} "
                f"but meta.sample_ids has {len(meta.sample_ids)}."
            )
        val = val.detach() if keep_on_gpu else val.detach().to("cpu")
        self._write_back(meta, {tq_field: val})

    @accepts_trace_context
    @wrap_with_nvtx_name("policy_worker/train_presharded")
    def train_presharded(
        self,
        meta: "KVBatchMeta",
        loss_fn: Any,
        eval_mode: bool = False,
        gbs: Optional[int] = None,
        mbs: Optional[int] = None,
        privilege_prefixes: Optional[dict[str, torch.Tensor]] = None,
    ) -> dict[str, Any]:
        """Per-rank training entrypoint. Fetch → packing prep → delegate.

        ``privilege_prefixes`` (privileged value only) switches the fetched
        rows to the critic layout: ``meta`` carries critic lengths, and the
        per-token targets and multimodal columns are shifted past each row's
        reference-block prefix. The result then reports the prefix tokens this
        rank spliced in as ``privilege_prefix_tokens``.
        """
        data = self._fetch(meta)
        prefix_tokens: Optional[int] = None
        if privilege_prefixes is not None:
            policy_tokens = int(data["input_lengths"].sum())
            data = prepend_privilege_prefix(
                data,
                meta,
                privilege_prefixes,
                shift_fields=tuple(
                    f for f in _PRIVILEGE_SHIFT_FIELDS + PPO_VALUE_FIELDS if f in data
                ),
            )
            prefix_tokens = int(data["input_lengths"].sum()) - policy_tokens
        data = self._attach_or_repack_pack_metadata(data, meta)
        result = self.train(  # type: ignore[attr-defined]
            data,
            loss_fn=loss_fn,
            eval_mode=eval_mode,
            gbs=gbs,
            mbs=mbs,
        )
        if prefix_tokens is not None:
            result["all_mb_metrics"]["privilege_prefix_tokens"] = [prefix_tokens]
        return result

    @accepts_trace_context
    @wrap_with_nvtx_name("policy_worker/get_logprobs_presharded")
    def get_logprobs_presharded(
        self,
        meta: "KVBatchMeta",
        micro_batch_size: Optional[int] = None,
    ) -> None:
        """Per-rank logprob entrypoint. Fetch → packing prep → run → write back.

        Returns ``None`` — the per-token tensor is committed to TQ via
        :meth:`_write_back_result_field` under ``prev_logprobs``;
        Callers fetch it through :meth:`TQPolicy.read_from_dataplane` —
        skipping the Ray plasma roundtrip on the (B, S) tensor.
        ``del result`` drops the local reference before returning so the
        worker doesn't carry the tensor into the next dispatch.
        """
        data = self._fetch(meta)
        data = self._attach_or_repack_pack_metadata(data, meta)
        result: BatchedDataDict[Any] = self.get_logprobs(  # type: ignore[attr-defined]
            data=data,
            micro_batch_size=micro_batch_size,
        )
        self._write_back_result_field(
            meta,
            result,
            result_key="logprobs",
            tq_field="prev_logprobs",
        )
        del result

    @accepts_trace_context
    @wrap_with_nvtx_name("policy_worker/get_reference_policy_logprobs_presharded")
    def get_reference_policy_logprobs_presharded(
        self,
        meta: "KVBatchMeta",
        micro_batch_size: Optional[int] = None,
    ) -> None:
        """Per-rank reference-policy logprob entrypoint.

        See :meth:`get_logprobs_presharded` for the contract. Tensor
        lives in TQ under ``reference_policy_logprobs``.
        """
        data = self._fetch(meta)
        data = self._attach_or_repack_pack_metadata(data, meta)
        result: BatchedDataDict[Any] = self.get_reference_policy_logprobs(  # type: ignore[attr-defined]
            data=data,
            micro_batch_size=micro_batch_size,
        )
        self._write_back_result_field(
            meta,
            result,
            result_key="reference_logprobs",
            tq_field="reference_policy_logprobs",
        )
        del result

    @accepts_trace_context
    @wrap_with_nvtx_name("policy_worker/get_teacher_logprobs_presharded")
    def get_teacher_logprobs_presharded(
        self,
        meta: "KVBatchMeta",
        micro_batch_size: Optional[int] = None,
        opd_full_payload: Optional[str] = None,
        opd_full_payload_dtype: Optional[str] = None,
        keep_outputs_on_gpu: bool = False,
        opd_full_payload_field: Optional[str] = None,
        opd_full_teacher_index: Optional[int] = None,
        opd_full_teacher_index_field: Optional[str] = None,
    ) -> None:
        """Per-rank frozen-teacher logprob entrypoint for SingleController MOPD.

        Args:
            meta: Per-rank ``KVBatchMeta`` for this DP shard.
            micro_batch_size: Overrides the configured logprob batch size.
            opd_full_payload: When set (``"hidden_states"`` or ``"logits"``), also
                emit the full-vocabulary teacher payload from the same forward.
            opd_full_payload_dtype: Torch dtype name for that payload.
            keep_outputs_on_gpu: Keep everything this call writes (logprobs
                and any full-vocabulary payload) on this rank's GPU until the
                data-plane PUT instead of copying it to CPU. The driver sets it
                only on a GDR data plane (``gdr_keep_teacher_payload_on_gpu``).
            opd_full_payload_field: Data-plane column the payload is written to.
            opd_full_teacher_index: This teacher group's stable index (see
                ``create_teacher_worker_groups``), tagged onto every row this
                call writes so the student can select the matching LM head.
            opd_full_teacher_index_field: Data-plane column the index is
                written to; ``None`` when the run doesn't need per-sample
                teacher routing (logits payload, or opd_full off).

        Raises:
            ValueError: If a payload is requested without a target column, or
                if a teacher-index column is requested without an index.
            RuntimeError: If batching metadata was not planned driver-side.
        """
        data = self._fetch(meta)
        cfg = getattr(self, "cfg", {})
        batching_enabled = bool(
            cfg.get("sequence_packing", {}).get("enabled", False)
            or cfg.get("dynamic_batching", {}).get("enabled", False)
        )
        extra = meta.extra_info or {}
        if batching_enabled and not (
            MICRO_BATCH_INDICES in extra and MICRO_BATCH_LENGTHS in extra
        ):
            raise RuntimeError(
                "SingleController teacher batching requires driver-provided global "
                "micro_batch_indices and micro_batch_lengths; local worker planning "
                "can desynchronize data-parallel collectives."
            )
        data = self._attach_or_repack_pack_metadata(data, meta)
        if opd_full_payload is None:
            result: BatchedDataDict[Any] = self.get_logprobs(  # type: ignore[attr-defined]
                data=data,
                micro_batch_size=micro_batch_size,
                keep_on_gpu=keep_outputs_on_gpu,
            )
        else:
            if opd_full_payload_field is None:
                raise ValueError(
                    "opd_full_payload requires opd_full_payload_field naming the "
                    "data-plane column to write the teacher payload to."
                )
            if opd_full_payload_dtype is None:
                raise ValueError(
                    "opd_full_payload requires opd_full_payload_dtype; it is "
                    "resolved by the driver from OnPolicyDistillationFullConfig, "
                    "which owns the default."
                )
            if (
                opd_full_teacher_index_field is not None
                and opd_full_teacher_index is None
            ):
                raise ValueError(
                    "opd_full_teacher_index_field requires opd_full_teacher_index "
                    "naming which teacher this group is. Defaulting it would tag "
                    "every row as teacher 0 -- a valid index, so the student "
                    "would silently project these rows through the wrong LM head."
                )
            result = self.get_logprobs_with_full_payload(  # type: ignore[attr-defined]
                data=data,
                payload=opd_full_payload,
                payload_dtype=opd_full_payload_dtype,
                micro_batch_size=micro_batch_size,
                keep_on_gpu=keep_outputs_on_gpu,
            )
            # None off the last pipeline stage, which is what keeps this to a
            # single writer: the payload never leaves the stage that produced it.
            teacher_full_payload = result.get("teacher_full_payload")
            if teacher_full_payload is not None:
                # On GPU when keep_outputs_on_gpu is set: the GDR PUT copies it
                # straight into TQ's staging buffer, and TQ synchronizes this
                # device before it reads.
                stage_local_fields = {
                    opd_full_payload_field: teacher_full_payload.detach()
                }
                if opd_full_teacher_index_field is not None:
                    # Guarded above: a column without an index already raised,
                    # on every rank, before the forward ran.
                    assert opd_full_teacher_index is not None
                    # Every row in this call comes from the same physical
                    # teacher (one TeacherWorkerGroup per checkpoint), so the
                    # index is a constant broadcast across the batch dim.
                    stage_local_fields[opd_full_teacher_index_field] = torch.full(
                        (teacher_full_payload.shape[0],),
                        int(opd_full_teacher_index),
                        dtype=torch.int64,
                        device=teacher_full_payload.device,
                    )
                self._write_back_stage_local(meta, stage_local_fields)
            del teacher_full_payload
        self._write_back_result_field(
            meta,
            result,
            result_key="logprobs",
            tq_field="teacher_reference_logprobs",
            keep_on_gpu=keep_outputs_on_gpu,
        )
        del result

    @accepts_trace_context
    @wrap_with_nvtx_name("value_worker/get_values_presharded")
    def get_values_presharded(
        self,
        meta: "KVBatchMeta",
        micro_batch_size: Optional[int] = None,
        privilege_prefixes: Optional[dict[str, torch.Tensor]] = None,
    ) -> None:
        """Per-rank value-forward entrypoint. Fetch → packing prep → run → write back.

        Same contract as get_logprobs_presharded, and only the value workers
        mix it in: only the PPO critic implements get_values.

        With ``privilege_prefixes`` (privileged value), ``meta`` carries
        critic lengths: each row is prefixed with its reference block before the
        forward, and the values are sliced back onto the policy's token positions
        so ``values`` stays in the policy layout for GAE.
        """
        data = self._fetch(meta)
        write_meta = meta
        policy_lengths: Optional[torch.Tensor] = None
        if privilege_prefixes is not None:
            policy_lengths = data["input_lengths"].clone()
            data = prepend_privilege_prefix(
                data,
                meta,
                privilege_prefixes,
                shift_fields=tuple(f for f in _PRIVILEGE_SHIFT_FIELDS if f in data),
            )
            write_meta = policy_view_meta(meta)
        data = self._attach_or_repack_pack_metadata(data, meta)
        result: BatchedDataDict[Any] = self.get_values(  # type: ignore[attr-defined]
            data=data,
            micro_batch_size=micro_batch_size,
        )
        if policy_lengths is not None:
            result["values"] = values_to_policy_layout(
                result["values"], meta, policy_lengths
            )
        self._write_back_result_field(
            write_meta,
            result,
            result_key="values",
            tq_field="values",
        )
        del result

    # ── split-API entrypoints (SC async path) ──────────────────────────────
    #
    # The split path lets SingleController drive forward/backward per
    # microbatch (or per pipeline-batch on Megatron) without stepping the
    # optimizer until a full logical batch has accumulated. Backend
    # methods (``begin_train_step``, ``train_microbatch``,
    # ``finish_train_step``, ``abort_train_step``) own the train-step
    # state machine; this mixin just gates them on TQ-presharded data.

    @accepts_trace_context
    @wrap_with_nvtx_name("policy_worker/begin_train_step_presharded")
    def begin_train_step_presharded(
        self,
        loss_fn: Any,
        gbs: Optional[int] = None,
        mbs: Optional[int] = None,
    ) -> None:
        """Open a logical train step. No fetch — pure lifecycle.

        The backend stores ``loss_fn`` / ``gbs`` / ``mbs``, clears
        gradients, and initialises accumulators for ``local_valid_seqs``
        / ``local_valid_toks`` and any per-microbatch metrics. Only one
        step can be open at a time — the backend raises on a second
        ``begin`` — so no step identifier is needed. Optimizer state is
        untouched here.
        """
        self.begin_train_step(  # type: ignore[attr-defined]
            loss_fn=loss_fn,
            gbs=gbs,
            mbs=mbs,
        )

    @accepts_trace_context
    @wrap_with_nvtx_name("policy_worker/train_microbatch_presharded")
    def train_microbatch_presharded(
        self,
        meta: "KVBatchMeta",
    ) -> None:
        """Per-rank microbatch entrypoint. Fetch → packing prep → forward+backward.

        Gradients accumulate into ``.grad`` across calls; no
        ``optimizer.step`` here. Returns nothing — per-microbatch metrics
        accumulate in the backend's open-step state and surface once via
        ``finish_train_step_presharded``.
        """
        data = self._fetch(meta)
        data, row_order = self._attach_or_repack_with_order(data, meta)
        row_outputs = self.train_microbatch(  # type: ignore[attr-defined]
            data=data,
        )
        if row_outputs:
            self._write_back_row_outputs(meta, data, row_outputs, row_order)

    def _write_back_row_outputs(
        self,
        meta: "KVBatchMeta",
        data: BatchedDataDict[Any],
        row_outputs: dict[str, Any],
        row_order: Optional[list[int]],
    ) -> None:
        """Write the loss's per-row outputs back to their columns in one call.

        The keep mask updates ``sample_mask``; every other output goes to the
        column of the same name: per-token rows (tensors) as ``[B, S]`` in the
        ``get_logprobs`` layout, per-sample rows (floats) as ``[B]``.
        ``row_outputs`` follow ``data`` rows; ``row_order`` maps them back to
        ``meta.sample_ids``.
        """
        fields: dict[str, torch.Tensor] = {}
        keep_mask = row_outputs.get(SEQ_LOGPROB_KEEP_MASK_KEY)
        if keep_mask is not None:
            fields[SAMPLE_MASK] = self._in_loss_sample_mask(
                meta, data, keep_mask, row_order
            )
        for name in sorted(row_outputs.keys() - {SEQ_LOGPROB_KEEP_MASK_KEY}):
            rows = row_outputs[name]
            row_index = torch.tensor(
                row_order if row_order is not None else range(len(rows)),
                dtype=torch.long,
            )
            if len(rows) != len(row_index) or len(row_index) != len(meta.sample_ids):
                raise RuntimeError(
                    f"train returned {len(rows)} {name} rows for "
                    f"{len(row_index)} sharded rows of {len(meta.sample_ids)} sample ids"
                )
            if rows and isinstance(rows[0], torch.Tensor):
                width = data[INPUT_IDS].shape[1]
                # A microbatch may be padded wider than the batch; those tail
                # positions are padding, not tokens of the row.
                fields[name] = _scatter_token_rows(
                    [row[: width - 1] for row in rows],
                    row_index,
                    seq_shape=(len(meta.sample_ids), width),
                    name=name,
                )
            else:
                values = torch.empty(len(meta.sample_ids), dtype=torch.float32)
                values[row_index] = torch.tensor(rows, dtype=torch.float32)
                fields[name] = values
        self._write_back(meta, fields)

    @staticmethod
    def _in_loss_sample_mask(
        meta: "KVBatchMeta",
        data: BatchedDataDict[Any],
        keep_mask: list[float],
        row_order: Optional[list[int]],
    ) -> torch.Tensor:
        """Return ``sample_mask`` with the in-loss filter's rejections, in ``meta`` order.

        Later consumers of the batch, such as the PPO critic, then see the rows the
        separate policy-logprob pass would have kept.
        """
        sample_mask = data[SAMPLE_MASK].detach().cpu()
        if len(keep_mask) != sample_mask.shape[0] or sample_mask.shape[0] != len(
            meta.sample_ids
        ):
            raise RuntimeError(
                f"in-loss keep mask has {len(keep_mask)} rows for a batch of "
                f"{sample_mask.shape[0]} rows and {len(meta.sample_ids)} sample ids"
            )
        kept = sample_mask * torch.tensor(keep_mask, dtype=sample_mask.dtype)
        if row_order is not None:
            in_meta_order = torch.empty_like(kept)
            in_meta_order[torch.tensor(row_order, dtype=torch.long)] = kept
            kept = in_meta_order
        return kept

    @accepts_trace_context
    @wrap_with_nvtx_name("policy_worker/finish_train_step_presharded")
    def finish_train_step_presharded(self) -> dict[str, Any]:
        """Close a logical train step. No fetch — pure lifecycle.

        Backend all-reduces accumulated ``local_valid_seqs/toks``,
        rescales gradients to the final global normalization, runs grad
        clip, steps the optimizer + scheduler, then zeros gradients.
        Returns the aggregated step result (``loss``, ``grad_norm``,
        ``all_mb_metrics``, …).

        Tags the result with ``is_replica_leader`` so the driver-side
        aggregator can dedupe TP/CP/non-last-PP-stage twins that hold
        identical copies of this DP shard's metrics. Without it the
        driver's ``run_all_workers_single_data`` returns one dict per
        GPU and the metric list ends up TP×CP×PP times too long, which
        inflates every per-token aggregate (gen_kl_error, probs_ratio,
        etc.) by that same factor.

        Also pops this step's deferred-route fallback counts (only the
        replica leader ever populates them, same as the metrics above) so
        they report a per-step rate instead of accumulating silently for
        the worker's lifetime.
        """
        result = self.finish_train_step()  # type: ignore[attr-defined]
        result["is_replica_leader"] = bool(self._is_replica_leader())
        result["route_fallback_counts"] = dict(self._route_fallback_counts)
        self._route_fallback_counts = Counter()
        return result

    @accepts_trace_context
    @wrap_with_nvtx_name("policy_worker/abort_train_step_presharded")
    def abort_train_step_presharded(self) -> None:
        """Discard partial train-step state without stepping the optimizer.

        Used when SC decides the logical batch will not complete (e.g.
        weight-sync triggered mid-step). Backend drops accumulators and
        zeros gradients.
        """
        self.abort_train_step()  # type: ignore[attr-defined]
