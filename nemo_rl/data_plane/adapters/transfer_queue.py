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
"""Adapter wiring :class:`DataPlaneClient` onto the ``transfer_queue`` package.

Pure plumbing — it owns the TQ controller / client handle and translates
:class:`KVBatchMeta` ↔ TQ's own ``BatchMeta`` / ``KVBatchMeta``. No
business logic. Backend init is lifted from
``rl-arena/arena/backends.py``; the call shapes are lifted from
``rl-arena/arena/dataplane_client.py``.
"""

from __future__ import annotations

import contextlib
import copy
import ctypes
import functools
import glob
import importlib
import ipaddress
import json
import logging
import os
import resource
import socket
import threading
import time
import types
import warnings
import weakref
from collections.abc import Callable
from importlib import resources
from pathlib import Path
from typing import Any, Literal, cast

import psutil
import ray
import torch

# Loading this loads mooncake, which snapshots MC_* on the way in. Configure the
# engine before this import — see nemo_rl.data_plane.adapters.transfer_queue_env.
import transfer_queue as tq
from pydantic import TypeAdapter
from tensordict import TensorDict

from nemo_rl.data_plane.adapters import mooncake_ssd_offload
from nemo_rl.data_plane.adapters.tq_controller_patch import configure_controller_patch
from nemo_rl.data_plane.adapters.transfer_queue_env import rdma_rails
from nemo_rl.data_plane.checkpoint import CheckpointCapture
from nemo_rl.data_plane.codec import timed_codec
from nemo_rl.data_plane.interfaces import (
    DataPlaneClient,
    DataPlaneConfig,
    KVBatchMeta,
    TQConnection,
    TQEndpoint,
    backend_config,
    data_plane_supports_checkpointing,
    gdr_enabled,
    storage_unit_placement,
)
from nemo_rl.data_plane.local_disk import note_ssd_dir_fallback_once
from nemo_rl.data_plane.schema import MICROBATCH_PADDED_FIELDS
from nemo_rl.distributed.virtual_cluster import _reserve_data_plane_ports

LOGGER = logging.getLogger(__name__)

# ──────────────────────────────────────────────────────────────────────────
# Backend init — lifted from rl-arena/arena/backends.py.
# ──────────────────────────────────────────────────────────────────────────


def _get_local_node_ip() -> str:
    """Return THIS process's host IP, not the cluster head's.

    Each Ray actor process must use its own node's IP so Mooncake's
    announce address (``MC_TCP_BIND_ADDRESS`` → ``desc.ip_or_host_name``
    in ``transfer_engine_impl.cpp``) is routable cross-node.
    Non-routable addresses are rejected:

    * Link-local (169.254/16, fe80::/10) — ``gethostbyname`` can
      resolve to APIPA on hosts where ``avahi-autoipd`` is active.
    * Loopback (127.0.0.0/8, ::1) — hosts whose ``/etc/hosts`` maps
      the hostname to 127.0.0.1 would otherwise announce an
      unroutable address to Mooncake peers, causing cross-node
      ``connection refused``.
    """
    try:
        ip = socket.gethostbyname(socket.gethostname())
        addr = ipaddress.ip_address(ip)
        if addr.is_link_local or addr.is_loopback:
            return ""
        return ip
    except Exception:
        return ""


def rdma_devices() -> str:
    """Return this host's RDMA devices as mooncake's comma-separated list.

    ``MC_MOONCAKE_DEVICE`` wins and is passed through verbatim (one device or
    a list). Otherwise every rail is offered: the NICs are split across NUMA
    domains, so naming only one device makes the other domain's ranks cross
    the socket on every transfer.

    Offering every rail is only safe because
    ``MC_ENABLE_DEST_DEVICE_AFFINITY`` pins each transfer's peer rail to the
    local one by name, so a cross-rail pair is never formed — see
    :mod:`nemo_rl.data_plane.adapters.transfer_queue_env`. Without it, on a
    fabric where each rail is its own subnet, a cross-rail draw has no route and
    dies with "transport retry counter exceeded".

    Device choice is ``transfer_queue_env.rdma_rails``: IB over RoCE, never
    mixed, and without the management interface's RDMA function.

    Also the skip predicate for the mooncake tests — ``mooncake_cpu`` is
    RDMA-only, so they cannot run without a device.
    """
    override = os.environ.get("MC_MOONCAKE_DEVICE", "")
    if override:
        return override
    # sysfs lists devices the kernel knows about; libibverbs can only open the
    # ones exposed as /dev/infiniband/uverbs*. Containers routinely have the
    # former without the latter, where mooncake fails with "No available RNIC"
    # well after setup has begun — so treat a missing verbs node as no device.
    if not glob.glob("/dev/infiniband/uverbs*"):
        return ""
    # No space after the comma: mooncake splits on "," only.
    return ",".join(rdma_rails())


def _mooncake_transport_config() -> dict:
    # mooncake_cpu exists for the zero-copy RDMA MooncakeStore path (TQ v0.1.8),
    # so RDMA is the only transport it runs: there is no TCP fallback, and a
    # host without an RDMA device fails here rather than quietly degrading.
    # Runs on the driver only, so it assumes homogeneous nodes — the device it
    # finds is broadcast to every client.
    devices = rdma_devices()
    if not devices:
        raise RuntimeError(
            "data_plane.backend='mooncake_cpu' requires RDMA, but no usable "
            "device was found: only devices under /sys/class/infiniband whose "
            "port 1 reports ACTIVE are usable, since mooncake's RDMA transport uses "
            "port 1 by default (MC_IB_PORT). Check that /dev/infiniband/uverbs* exists (a container does "
            "not inherit it from the host even though it does see "
            "/sys/class/infiniband) — name a device with "
            "MC_MOONCAKE_DEVICE=<dev>, or use data_plane.backend='simple'."
        )
    return {"protocol": "rdma", "device_name": devices}


# A slot is held for exactly one transfer, so waiting minutes for one means
# this process runs more concurrent transfers than the pool has slots — not
# that a transfer is slow. Fail with that diagnosis rather than block forever.
_STAGING_SLOT_TIMEOUT_S = 600.0


def _memlock_limit() -> str:
    """Return this process's RLIMIT_MEMLOCK soft limit, for error messages."""
    soft, _ = resource.getrlimit(resource.RLIMIT_MEMLOCK)
    return "unlimited" if soft == resource.RLIM_INFINITY else f"{soft} bytes"


def _register_checked(store: Any, ptr: int, nbytes: int) -> None:
    """``store.register_buffer`` with its status actually checked.

    Mooncake returns a status int here, and TQ drops it at every call site
    (``mooncake_client.py``'s ``_register_all_buffers``). A registration that
    fails is then invisible: the transfer into that unmapped region comes
    back as the generic ``TRANSFER_FAIL`` (-800), which carries no root
    cause, and burns its three retries against the same unmapped memory.
    Registration pins pages with ``ibv_reg_mr`` once per RDMA rail, so it is
    exactly the call that a memlock rlimit or a missing ``IPC_LOCK`` breaks.

    ``None`` counts as success — the binding's return type has varied across
    mooncake wheels, so only an explicit non-zero status is a failure.
    """
    status = store.register_buffer(ptr, nbytes)
    if status is not None and status != 0:
        raise RuntimeError(
            f"mooncake register_buffer(0x{ptr:x}, {nbytes} bytes) failed with "
            f"status {status}. Registration pins the pages with ibv_reg_mr "
            f"once per rail (devices={rdma_devices() or 'none'}), so it needs "
            f"IPC_LOCK and a high memlock rlimit — RLIMIT_MEMLOCK is "
            f"{_memlock_limit()} here. Lower data_plane.mooncake_cpu.global_segment_size / local_buffer_size if the limit is the bound."
        )


class _NativeStagingPool:
    """Staging buffers leased from ``mooncake.store.BufferPool``.

    The pool registers its regions once and leases slices, so acquire and
    release never enter the kernel. It carves slots out of the client's local
    buffer (``local_buffer_size``).

    The call sites want a torch ``uint8`` tensor — they slice it, ``view`` it
    to the payload dtype and read ``data_ptr()``. Build that over
    ``lease.ptr`` through ``ctypes``, not over ``lease.buffer``: wrapping the
    buffer-protocol object exports a view that outlives this frame (the
    caller still holds the yielded tensor when ``__exit__`` runs), and the
    lease then refuses to release with "cannot release buffer while exported
    views exist". A ``ctypes`` array built ``from_address`` carries no such
    export — the same construction :mod:`tq_mooncake_checkpoint` uses to read
    pinned allocations.

    ``block_on_exhaustion`` with ``default_timeout`` reproduces the bounded
    wait: a slot held for exactly one transfer means a long wait diagnoses
    over-concurrency, not a slow transfer.

    A payload bigger than the whole pool (``budget``) cannot be leased at all,
    so it gets its own registration for this one transfer instead.
    """

    def __init__(self, pool: Any, store: Any, budget: int) -> None:
        self._pool = pool
        self._store = store
        self._budget = budget

    @contextlib.contextmanager
    def buffer(self, nbytes: int):
        if nbytes > self._budget:
            # Bigger than the whole pool: register this one transfer.
            tmp = torch.empty(nbytes, dtype=torch.uint8)
            _register_checked(self._store, tmp.data_ptr(), tmp.nbytes)
            try:
                yield tmp
            finally:
                self._store.unregister_buffer(tmp.data_ptr())
            return
        try:
            # BufferPool.buffer() acquires here, not at __enter__, so its
            # timeout and capacity errors are raised by this call.
            lease = self._pool.buffer(nbytes)
        except RuntimeError as e:
            raise RuntimeError(
                f"mooncake staging pool could not lease {nbytes} bytes: {e}. "
                "A timeout means more overlapping put/get calls in this process "
                "than the pool has slots; raise "
                "data_plane.mooncake_cpu.local_buffer_size / staging_buffer_size, "
                "or set reuse_registered_buffers=false."
            ) from e
        with lease:
            allocation = (ctypes.c_ubyte * nbytes).from_address(lease.ptr)
            yield torch.frombuffer(allocation, dtype=torch.uint8)


class _StagingPoolRegistry:
    """Owns each client's staging pool, keyed weakly so it dies with the client.

    Weak keys because the registry is reachable from the patched class for the
    process lifetime; a strong table would pin every client's registered
    buffers for that long.
    """

    def __init__(self, n_slots: int, max_bytes: int) -> None:
        self._n_slots = n_slots
        self._max_bytes = max_bytes
        self._lock = threading.Lock()
        self._pools: weakref.WeakKeyDictionary[Any, _NativeStagingPool] = (
            weakref.WeakKeyDictionary()
        )

    def _build(self, client: Any) -> _NativeStagingPool:
        # Deferred: mooncake.store is a compiled extension, absent without the wheel.
        from mooncake.store import BufferPool  # pyrefly: ignore[missing-import]

        pool_bytes = self._n_slots * self._max_bytes
        if client.local_buffer_size < pool_bytes:
            raise ValueError(
                f"data_plane.mooncake_cpu.local_buffer_size "
                f"({client.local_buffer_size}) must be >= {self._n_slots} x "
                f"staging_buffer_size ({pool_bytes}): the staging pool is carved "
                "out of it. Or set reuse_registered_buffers=false."
            )
        return _NativeStagingPool(
            BufferPool(
                client._store,
                max_bytes=pool_bytes,
                block_on_exhaustion=True,
                default_timeout=_STAGING_SLOT_TIMEOUT_S,
            ),
            client._store,
            # BufferPool's ceiling, max(max_bytes, local buffer), checked above.
            client.local_buffer_size,
        )

    def pool_for(self, client: Any) -> _NativeStagingPool:
        """Return ``client``'s pool, building it at most once across threads.

        Locked because ``put``/``get`` drive the thread workers from a
        ``ThreadPoolExecutor``, so two of them reach a cold client at once
        whenever a call splits into more than one ``BATCH_SIZE_LIMIT`` batch.
        Unsynchronized, the loser's pool is dropped on the floor and its buffers
        are freed while still registered — see :func:`_register_checked` for why
        that surfaces as a bare ``TRANSFER_FAIL``. The lock is taken on every
        lookup rather than double-checked: it is uncontended after the first
        transfer, and nanoseconds against a millisecond RDMA transfer is not
        worth reasoning about visibility.
        """
        with self._lock:
            pool = self._pools.get(client)
            if pool is None:
                pool = self._pools[client] = self._build(client)
            return pool


def _tq_shape_drift_error(
    missing: str, consequence: str, target: str, *, opt_out: bool = False
) -> RuntimeError:
    """Build the error shared by the monkey-patch shape guards below.

    All three guards fire for the same reason — the pinned ``transfer_queue``
    revision no longer has the internals a patch depends on — so they share
    this message shape rather than each hand-rolling it.
    """
    remedy = f"re-point the patch at the new {target}"
    if opt_out:
        remedy += (
            ", or set data_plane.mooncake_cpu.reuse_registered_buffers=false "
            "to run on upstream's per-call registration deliberately"
        )
    return RuntimeError(
        f"transfer_queue's {missing}, so {consequence}. The TQ pin in "
        f"pyproject.toml has moved: {remedy}."
    )


def _patch_mooncake_register_check() -> None:
    """Make a failed RDMA registration fail at the registration.

    Upstream's ``_register_all_buffers`` ignores ``register_buffer``'s
    status, so every worker that uses it — including the two bytes workers
    :func:`_patch_mooncake_staging_buffers` leaves alone — transfers into
    memory the NIC may never have mapped and reports only ``TRANSFER_FAIL``
    (-800). Applied for every ``mooncake_cpu`` client, independent of
    ``reuse_registered_buffers``, so the check survives disabling the pool.

    Raises if ``_register_all_buffers`` is missing, rather than returning
    early: this check has no ``reuse_registered_buffers``-style opt-out, so
    silently skipping it would put a failed registration back to surfacing
    only as a bare ``TRANSFER_FAIL``, which is exactly the diagnosability
    this patch exists to add.
    """
    try:
        from transfer_queue.storage.clients import mooncake_client as _mc
    except ImportError:
        return

    cls = getattr(_mc, "MooncakeStoreClient", None)
    if cls is None or getattr(cls, "_nrl_register_checked", False):
        return
    if not hasattr(cls, "_register_all_buffers"):
        raise _tq_shape_drift_error(
            "MooncakeStoreClient no longer has _register_all_buffers",
            "a failed RDMA registration would go back to surfacing only as "
            "a bare TRANSFER_FAIL (-800) with no root cause",
            "call site",
        )

    def _register_all_buffers(self, ptrs, sizes):  # type: ignore[no-untyped-def]
        for ptr, size in zip(ptrs, sizes, strict=True):
            _register_checked(self._store, ptr, size)

    cls._register_all_buffers = _register_all_buffers
    cls._nrl_register_checked = True


def _assert_tq_stores_scalar_rows_0d() -> None:
    """Confirm a dense 1-D field really is stored as 0-d rows.

    :func:`_patch_scalar_field_schema` rewrites the reported sample shape to
    ``()`` on that premise, and nothing reshapes the payload to compensate
    any more. If a TQ revision started storing 1-D fields as ``(1,)`` rows
    instead — fixing the same bug from the other side — the rewrite would
    turn a correct schema into a wrong one, and the symptom would be
    corrupt reads rather than an import error.

    So ask TQ directly rather than trusting the pin.

    Raises rather than skipping when the storage module is gone: the caller
    reached here only after importing ``transfer_queue.metadata``, so "TQ isn't
    installed" is no longer a live explanation — a missing module means the
    layout moved, which is exactly what this guard exists to catch.
    """
    try:
        from transfer_queue.storage.managers.base import KVStorageManager
    except ImportError as e:
        raise _tq_shape_drift_error(
            "storage.managers.base is no longer importable",
            "the dense-1-D storage layout the scalar schema patch assumes "
            "cannot be verified, and a wrong assumption corrupts reads",
            "probe",
        ) from e

    generate = getattr(KVStorageManager, "_generate_values", None)
    if generate is None:
        raise _tq_shape_drift_error(
            "KVStorageManager no longer has _generate_values",
            "the dense-1-D storage layout the scalar schema patch assumes "
            "cannot be verified, and a wrong assumption corrupts reads",
            "probe",
        )

    probe = TensorDict({"_nrl_probe": torch.zeros(2)}, batch_size=[2])
    rows = generate(probe)
    if len(rows) != 2 or any(getattr(r, "ndim", None) != 0 for r in rows):
        shapes = [tuple(getattr(r, "shape", ())) for r in rows]
        raise _tq_shape_drift_error(
            "a dense 1-D field no longer stores as 0-d rows "
            f"(probe yielded {len(rows)} rows with shapes {shapes})",
            "rewriting the reported sample shape to () would now disagree "
            "with the stored rows and corrupt scalar columns",
            "patch (it may simply be unnecessary — check whether upstream "
            "fixed extract_field_schema)",
        )


def _patch_scalar_field_schema() -> None:
    """Report the true ``()`` sample shape for dense 1-D fields.

    Upstream ``transfer_queue.metadata.extract_field_schema`` rebinds a
    *local* for 1-D inputs::

        if len(value.shape) == 1:
            value = value.unsqueeze(-1)     # local only
        first_item = value[0]               # -> shape (1,)

    but the value that reaches storage is the original ``(N,)`` tensor,
    which ``KVStorageManager._generate_values`` iterates into ``N`` **0-d**
    rows. So the schema claims a per-sample shape of ``(1,)`` while the
    stored rows are ``()``.

    Only the KV path notices. ``BatchMeta.get_shapes`` repeats the uniform
    ``shape`` per sample for non-nested fields, and ``KVStorageManager``
    hands that list to the client, which reshapes raw bytes with it — so
    a scalar column reconstructs as ``(1,)`` rows and
    ``_merge_tensors_to_tensordict`` then re-nests it instead of taking
    its ``all(dim() == 0) -> torch.stack`` branch. ``SimpleStorage``
    fetches stored objects by ``(index, field)`` and never consults the
    schema, which is why the symptom is ``mooncake_cpu``-only.

    Byte counts are unaffected either way (``prod(()) == prod((1,)) == 1``);
    this is a reshape/dtype-of-container bug, not a sizing one.

    Applied on every backend so one partition's schema cannot disagree with
    itself across processes. There is no payload-side fallback, so the
    premise is verified against TQ itself before the patch is installed —
    see :func:`_assert_tq_stores_scalar_rows_0d`.
    """
    try:
        from transfer_queue import metadata as _md
    except ImportError:
        return
    if getattr(_md, "_nrl_scalar_schema_patched", False):
        return

    orig = getattr(_md, "extract_field_schema", None)
    if orig is None:
        raise _tq_shape_drift_error(
            "metadata module no longer exposes extract_field_schema",
            "dense 1-D fields would keep reporting a (1,) sample shape and "
            "reconstruct as nested (1,) rows on the KV path",
            "function",
        )

    _assert_tq_stores_scalar_rows_0d()

    # Bound to a fresh name after the ``None`` check: a type checker does not
    # carry narrowing of ``orig`` into the closure below, since a closure can
    # run after its captured names change.
    upstream = orig

    def extract_field_schema(data):  # type: ignore[no-untyped-def]
        schema = upstream(data)
        for name in data.keys():
            value = data.get(name)
            if (
                isinstance(value, torch.Tensor)
                and not value.is_nested
                and value.dim() == 1
                and str(name) in schema
            ):
                # ``_generate_values`` iterates this into 0-d rows; say so.
                schema[str(name)]["shape"] = torch.Size([])
        return schema

    # Both storage managers bound the name at import time
    # (``from transfer_queue.metadata import extract_field_schema``), so
    # rebinding only the defining module would leave them on the original.
    _md.extract_field_schema = extract_field_schema
    for mod_path in (
        "transfer_queue.storage.managers.base",
        "transfer_queue.storage.managers.simple_storage_manager",
    ):
        try:
            mod = importlib.import_module(mod_path)
        except ImportError:
            continue
        if hasattr(mod, "extract_field_schema"):
            mod.extract_field_schema = extract_field_schema
    _md._nrl_scalar_schema_patched = True


# Installed at import, not from the constructor: a process can unpickle a client
# without ever running __init__, so import is the earliest point that covers
# every user of this module.
_patch_scalar_field_schema()


def _with_cached_cpu_count(psutil_module: Any) -> types.SimpleNamespace:
    """``psutil_module`` with ``cpu_count`` cached per argument.

    Every other attribute is the module's own, so TQ code that uses more of
    ``psutil`` keeps working.
    """
    return types.SimpleNamespace(
        **{
            **vars(psutil_module),
            "cpu_count": functools.lru_cache(maxsize=None)(psutil_module.cpu_count),
        }
    )


def _patch_physical_core_count() -> None:
    """Count the host's physical cores once per process, not on every TQ put/get.

    Upstream ``limit_pytorch_auto_parallel_threads`` wraps every client
    ``async_put`` / ``async_get_data`` and calls
    ``psutil.cpu_count(logical=False)`` each time. On Linux that globs
    ``/sys/devices/system/cpu`` and opens a topology file per CPU, and every
    one of those accesses releases the GIL. In a process whose GIL is held by
    a busy thread, such as a vLLM worker's engine loop, each access waits to
    get it back: the count took 0.2–8 s per call there instead of ~1.5 ms,
    and was most of the time of every TQ write the worker made.

    The physical core count cannot change while a process runs, so the module's
    ``psutil`` is swapped for one whose ``cpu_count`` is cached. TQ's own
    controller and storage-unit actors never import this module and keep
    counting per call.

    ``tests/unit/data_plane/test_tq_core_count_patch.py`` drives TQ's context
    manager, so a TQ pin that stops counting through this module fails there.
    """
    try:
        from transfer_queue.utils import common as _common
    except ImportError:
        return
    if getattr(_common, "_nrl_core_count_cached", False):
        return
    # pyrefly: ignore[bad-assignment]  the namespace stands in for the module on purpose
    _common.psutil = _with_cached_cpu_count(psutil)
    _common._nrl_core_count_cached = True


# At import for the same reason as _patch_scalar_field_schema.
_patch_physical_core_count()


def _patch_mooncake_staging_buffers(max_bytes: int) -> None:
    """Reuse RDMA-registered host buffers for mooncake tensor GETs and PUTs.

    Upstream's thread workers allocate a fresh destination per call and
    register/unregister it on the critical path. Pinning pages for DMA costs
    several times the wire time for the same bytes, and because the buffers
    are freed each call the pointers are always new, so nothing can be
    cached. This keeps a small pool of registered buffers alive instead.

    Monkey-patched because TransferQueue is pinned by git SHA in
    ``pyproject.toml``. Raises if the internals it drives are not shaped as
    expected, rather than returning early: a silent return would leave
    ``reuse_registered_buffers: true`` reading as on while the pool is
    never built, with no symptom besides lost throughput.
    """
    try:
        from transfer_queue.storage.clients import mooncake_client as _mc
        from transfer_queue.utils.mooncake_utils import _aligned_offsets, split_by_bytes
        from transfer_queue.utils.tensor_utils import get_nbytes
    except ImportError:
        return

    cls = getattr(_mc, "MooncakeStoreClient", None)
    if cls is None or getattr(cls, "_nrl_staging_patched", False):
        return
    if not all(
        hasattr(cls, a)
        for a in (
            "_get_tensors_thread_worker",
            "_batch_get_into_with_retry",
            "_put_tensors_thread_worker",
            "_batch_upsert_with_retry",
        )
    ):
        raise _tq_shape_drift_error(
            "MooncakeStoreClient no longer has the methods the staging pool patches",
            "reuse_registered_buffers cannot be honoured and every transfer "
            "would silently re-register its buffers",
            "call sites",
            opt_out=True,
        )

    _n_slots_raw = getattr(_mc, "MAX_BATCH_WORKER_THREADS", None)
    if not isinstance(_n_slots_raw, int):
        raise _tq_shape_drift_error(
            "mooncake_client module no longer exposes MAX_BATCH_WORKER_THREADS "
            "as an int",
            "the staging pool cannot be sized and reuse_registered_buffers "
            "cannot be honoured",
            "constant",
            opt_out=True,
        )
    n_slots: int = _n_slots_raw
    registry = _StagingPoolRegistry(n_slots, max_bytes)

    def _get_tensors_thread_worker(
        self, batch_keys, batch_shapes, batch_dtypes, indexes
    ):  # type: ignore[no-untyped-def]
        pool = registry.pool_for(self)
        batch_nbytes = get_nbytes(batch_dtypes, batch_shapes)
        tensors: list[Any] = [None] * len(batch_keys)
        # Split the payload to fit a bounded buffer rather than sizing the
        # buffer to the payload — this is what keeps the pool footprint fixed.
        for idxs in split_by_bytes(batch_nbytes, max_bytes):
            g_keys = [batch_keys[i] for i in idxs]
            g_nbytes = [batch_nbytes[i] for i in idxs]
            offsets, total = _aligned_offsets(g_nbytes)
            with pool.buffer(total) as buf:
                base = buf.data_ptr()
                self._batch_get_into_with_retry(
                    g_keys, [base + off for off in offsets], g_nbytes
                )
                # Clone: the buffer is reused by the next group and next call.
                for pos, off, nb in zip(idxs, offsets, g_nbytes, strict=True):
                    tensors[pos] = (
                        buf[off : off + nb]
                        .view(batch_dtypes[pos])
                        .reshape(tuple(batch_shapes[pos]))
                        .clone()
                    )
        return tensors, indexes

    def _put_tensors_thread_worker(self, batch_keys, batch_tensors):  # type: ignore[no-untyped-def]
        """PUT direction of the GET patch: stage into the pooled buffer, then transfer."""
        pool = registry.pool_for(self)
        contiguous = [t.contiguous() for t in batch_tensors]
        nbytes = [t.nbytes for t in contiguous]
        for idxs in split_by_bytes(nbytes, max_bytes):
            g_nbytes = [nbytes[i] for i in idxs]
            offsets, total = _aligned_offsets(g_nbytes)
            with pool.buffer(total) as buf:
                base = buf.data_ptr()
                for i, off, nb in zip(idxs, offsets, g_nbytes, strict=True):
                    # reshape(-1) before view(uint8): view() resizes the last
                    # dim and raises on the 0-d scalars real payloads carry.
                    buf[off : off + nb].copy_(
                        contiguous[i].reshape(-1).view(torch.uint8)
                    )
                self._batch_upsert_with_retry(
                    [batch_keys[i] for i in idxs],
                    [base + off for off in offsets],
                    g_nbytes,
                )

    cls._get_tensors_thread_worker = _get_tensors_thread_worker
    cls._put_tensors_thread_worker = _put_tensors_thread_worker
    cls._nrl_staging_patched = True


class _MooncakeMasterArgv:
    """Stand-in for the mooncake bootstrap module's ``subprocess`` reference.

    Overrides ``Popen``, and only for ``mooncake_master``'s argv; everything
    else the bootstrap reaches for (``STDOUT``, the offload client's launch)
    delegates to the real module untouched.
    """

    def __init__(
        self, wrapped: Any, metrics_port: int, extra_args: tuple[str, ...] = ()
    ) -> None:
        self._wrapped = wrapped
        self.metrics_port = metrics_port
        self.extra_args = extra_args
        self.master_launched = False

    def __getattr__(self, name: str) -> Any:
        return getattr(self._wrapped, name)

    def Popen(self, args: Any, *rest: Any, **kwargs: Any) -> Any:
        """Append ``--metrics_port`` (and ``extra_args``) to the master's argv."""
        if (
            isinstance(args, (list, tuple))
            and args
            and os.path.basename(str(args[0])) == "mooncake_master"
        ):
            args = [*args, f"--metrics_port={self.metrics_port}", *self.extra_args]
            self.master_launched = True
        return self._wrapped.Popen(args, *rest, **kwargs)


_METRICS_PORT_DRIFT_CONSEQUENCE = (
    "the --metrics_port TQ omits cannot be applied, leaving mooncake_master's "
    "metrics server on its 9003 default inside this node's ephemeral range"
)


def _patch_mooncake_master_metrics_port(
    port: int, extra_args: tuple[str, ...] = ()
) -> None:
    """Move mooncake_master's metrics server onto a reserved *port*.

    Also appends ``extra_args``: master flags TQ does not expose, such as the
    SSD offload flags from :func:`mooncake_ssd_offload.master_args`.

    ``MasterAdminServer::Start`` binds the metrics socket before it consults
    ``enable_metric_reporting``, and the master exits non-zero if that bind
    fails, so the ``metrics_port`` gflag default (9003) is a port the job
    depends on whether or not anything scrapes it — and it sits inside the
    ephemeral range these nodes hand out as source ports. TQ forwards no
    ``--metrics_port``, nor a ``--config_path`` file that could carry one, so
    without this the metrics server is the one data-plane port that cannot
    move into ray.sub's band and the master can still lose a startup race it
    has no reason to be in.

    TQ does build the master's argv in this process, though: ``tq.init`` ->
    ``_maybe_create_tq_storage`` -> ``initialize_mooncake_storage`` all run on
    the driver, so appending the flag to the ``subprocess.Popen`` the bootstrap
    calls is enough. gflags takes the last occurrence of a repeated flag, so
    this stays correct if a future TQ revision starts passing its own.

    The provider registry holds a ``functools.wraps`` wrapper closed over the
    original bootstrap function, so rebinding the module attribute alone would
    never be called — the same trap ``extract_field_schema`` has. Re-registering
    is also where the drift check lives: if the bootstrap ever launches the
    master by some other route the flag stops landing silently, putting the
    metrics server back on 9003, so the bootstrap is required to have gone
    through the wrapped ``Popen``.
    """
    # Imported here, not at module top, so a TQ that has moved these
    # submodules reports the drift below instead of failing this file's import.
    try:
        from transfer_queue.storage.bootstrap import mooncake_bootstrap as _bs
        from transfer_queue.storage.bootstrap.provider import StorageBootstrapProvider
    except ImportError as e:
        raise _tq_shape_drift_error(
            "storage.bootstrap is no longer importable",
            _METRICS_PORT_DRIFT_CONSEQUENCE,
            "import",
        ) from e

    installed = getattr(_bs, "subprocess", None)
    if isinstance(installed, _MooncakeMasterArgv):
        # The installed proxy is its own idempotence marker, rather than a
        # separate _nrl_*_patched flag like the sibling patches use: it is the
        # object that lets a re-init in the same process keep one wrapper and
        # repoint it to the port this call reserved.
        installed.metrics_port = port
        installed.extra_args = extra_args
        return
    if installed is None:
        raise _tq_shape_drift_error(
            "the mooncake bootstrap no longer launches the master via subprocess",
            _METRICS_PORT_DRIFT_CONSEQUENCE,
            "launch site",
        )

    bootstrap = StorageBootstrapProvider.get_provider("MooncakeStore")
    if bootstrap is None:
        raise _tq_shape_drift_error(
            "MooncakeStore is no longer a registered bootstrap provider",
            _METRICS_PORT_DRIFT_CONSEQUENCE,
            "registry key",
        )
    # Rebound under a typed name because the None check above does not narrow
    # ``get_provider``'s ``Callable | None`` inside the closure that calls it.
    registered_bootstrap: Callable[..., Any] = bootstrap

    argv = _MooncakeMasterArgv(installed, port, extra_args)

    def _bootstrap_with_metrics_port(conf: Any) -> Any:
        argv.master_launched = False
        result = registered_bootstrap(conf)
        if not argv.master_launched:
            raise _tq_shape_drift_error(
                "the mooncake bootstrap ran without launching mooncake_master "
                "through its subprocess.Popen",
                _METRICS_PORT_DRIFT_CONSEQUENCE,
                "launch site",
            )
        return result

    # pyrefly: ignore[bad-assignment]  the proxy stands in for the module on purpose
    _bs.subprocess = argv
    # Upstream's own decorator, so the entry is stored exactly as TQ stores it.
    StorageBootstrapProvider.register_provider("MooncakeStore")(
        _bootstrap_with_metrics_port
    )


def export_tq_connection() -> TQConnection:
    """Export the running SimpleStorage endpoints, without Ray actor handles.

    Called in the deployment that owns TQ; a client in another Ray cluster attaches
    with the result (see ``DataPlaneConfig["connection"]``).
    """
    from omegaconf import OmegaConf

    controller = ray.get_actor("TransferQueueController", namespace="transfer_queue")
    conf = ray.get(controller.get_config.remote())
    if conf is None:
        raise RuntimeError("TransferQueue has not published its connection settings")
    if conf.backend.storage_backend != "SimpleStorage":
        raise NotImplementedError(
            "Cross-cluster TQ attachment currently supports simple storage"
        )

    from nemo_rl.distributed.advertise import advertised_host

    def endpoint(info: Any) -> TQEndpoint:
        # Another cluster reaches these through the advertised host (see
        # NEMO_RL_ADVERTISE_HOSTS); this cluster keeps using the bound address.
        return TQEndpoint(
            role=info.role.value,
            server_id=info.id,
            host=advertised_host(info.ip),
            ports=dict(info.ports),
        )

    storage = conf.backend.SimpleStorage
    settings = OmegaConf.to_container(
        OmegaConf.masked_copy(storage, [key for key in storage if key != "zmq_info"]),
        resolve=True,
    )
    return TQConnection(
        controller=endpoint(conf.controller.zmq_info),
        storage_units={name: endpoint(info) for name, info in storage.zmq_info.items()},
        storage_config=cast(dict[str, Any], settings),
    )


def _connect_remote(connection: TQConnection) -> None:
    """Point TQ's ZeroMQ client at exported endpoints, without Ray actor lookup."""
    from omegaconf import OmegaConf
    from transfer_queue import interface as tq_interface
    from transfer_queue.utils.enum_utils import Role
    from transfer_queue.utils.zmq_utils import ZMQServerInfo

    def server_info(endpoint: TQEndpoint) -> Any:
        return ZMQServerInfo(
            role=Role(endpoint.role),
            id=endpoint.server_id,
            ip=endpoint.host,
            ports=endpoint.ports,
        )

    controller = server_info(connection.controller)
    existing = tq_interface._TQ_CLIENT
    if existing is not None:
        if existing._controller.to_dict() != controller.to_dict():
            raise RuntimeError(
                "This process is already attached to another TQ deployment"
            )
        return
    if not connection.storage_units:
        raise ValueError("Cross-cluster TQ attachment requires storage-unit endpoints")
    conf = OmegaConf.create(
        {
            "controller": {"zmq_info": controller},
            "backend": {
                "storage_backend": "SimpleStorage",
                "SimpleStorage": {
                    **connection.storage_config,
                    "zmq_info": {
                        name: server_info(info)
                        for name, info in connection.storage_units.items()
                    },
                },
            },
        },
        flags={"allow_objects": True},
    )
    tq_interface._maybe_create_tq_client(conf)


def _connect_existing() -> None:
    """Worker-process path: connect this process's client to the Ray cluster.

    Connects to the already-running named controller actor. Mirrors
    rl-arena/arena/dataplane_client.py's `tq.init()` (no args) call.
    """
    tq.init()


def _connect_existing_with_segment_size(segment_size: int) -> None:
    """:func:`_connect_existing`, owning ``segment_size`` bytes of Mooncake memory.

    Replaces the controller's MooncakeStore ``global_segment_size`` for this
    process only. ``tq.init()`` ignores any config once a controller exists,
    so the client is attached from a copy of the controller's config.
    """
    from transfer_queue import interface as tq_interface

    controller = ray.get_actor("TransferQueueController", namespace="transfer_queue")
    conf = None
    while conf is None:  # the controller publishes its config once bootstrapped
        conf = ray.get(controller.get_config.remote())
        if conf is None:
            time.sleep(1)
    conf = copy.deepcopy(conf)  # leave the controller's published config untouched
    conf.backend.MooncakeStore.global_segment_size = segment_size
    tq_interface._maybe_create_tq_client(conf)


def _call_on_cuda_device(
    device: torch.device, method: Callable[..., Any], *args: Any, **kwargs: Any
) -> Any:
    with torch.cuda.device(device):
        return method(*args, **kwargs)


def _bind_mooncake_cuda_device() -> None:
    """Keep GDR staging and transfers on this worker's GPU instead of GPU 0.

    CUDA's current device is per thread. TQ runs PUT on an executor thread and
    GET on its own event-loop thread, and both start on GPU 0, so a worker that
    sees every GPU on its node would allocate its GDR staging buffer, synchronize
    and receive GET tensors on GPU 0 rather than on the GPU it set.
    """
    storage_client = tq.get_client().storage_manager.storage_client
    if not hasattr(storage_client, "_gdr_staging"):
        raise _tq_shape_drift_error(
            "storage client no longer has a _gdr_staging attribute",
            "GDR transfers cannot be bound to this worker's GPU",
            "GDR staging attribute",
        )
    if storage_client._gdr_staging is None:
        return
    # TQ's client is a process singleton: a later adapter in this process must
    # not retarget the binding or the staging buffer it may already own.
    if (
        isinstance(storage_client.put, functools.partial)
        and storage_client.put.func is _call_on_cuda_device
    ):
        return
    device = torch.device("cuda", torch.cuda.current_device())
    for name in ("put", "get"):
        setattr(
            storage_client,
            name,
            functools.partial(
                _call_on_cuda_device, device, getattr(storage_client, name)
            ),
        )


_STORAGE_UNITS_SC_ONLY = (
    "data_plane.mooncake_cpu.storage_unit_segment_size > 0 and "
    "data_plane.simple.storage_unit_placement are only supported by the "
    "SingleController entrypoint, which starts and places the storage units."
)


def _pin_simple_storage_units(node_ids: list[str]) -> None:
    """Make TQ's SimpleStorage bootstrap start unit ``i`` on ``node_ids[i]``.

    TQ (pin 05d4cc3377) round-robins units over the alive Ray nodes through
    ``get_node_round_robin_scheduling_strategies``. Only that placement is
    swapped here, for this process; TQ's own provider still builds the units
    (config, run ID, SSD offload), so it cannot drift from the pin.
    """
    from ray.util.scheduling_strategies import NodeAffinitySchedulingStrategy
    from transfer_queue.storage.bootstrap import simple_storage_bootstrap

    if not hasattr(
        simple_storage_bootstrap, "get_node_round_robin_scheduling_strategies"
    ):
        raise _tq_shape_drift_error(
            "simple_storage_bootstrap no longer has "
            "get_node_round_robin_scheduling_strategies",
            "SimpleStorage units could not be pinned to the planned nodes",
            "placement hook",
        )

    def pinned_strategies(
        num_actors: int, required_node_resource: str | None = None
    ) -> list[NodeAffinitySchedulingStrategy]:
        if len(node_ids) != num_actors:
            raise ValueError(
                f"{len(node_ids)} node IDs for {num_actors} SimpleStorage units"
            )
        return [
            NodeAffinitySchedulingStrategy(node_id, soft=False) for node_id in node_ids
        ]

    simple_storage_bootstrap.get_node_round_robin_scheduling_strategies = (
        pinned_strategies
    )


def _nixl_storage_node_ids(
    placement: list[Literal["train", "inference"]] | Literal["all"],
) -> list[str]:
    """Ray node IDs for a NIXL storage_unit_placement.

    ``all``: every alive GPU node; else the union of the named clusters
    (``train`` / ``inference``).
    """
    from ray.util.placement_group import placement_group_table

    from nemo_rl.data_plane.adapters.tq_nixl import alive_node_ids

    if placement == "all":
        return alive_node_ids("GPU")
    prefixes = {
        "train": ("sc_train_cluster", "sc_policy_cluster"),
        "inference": ("sc_inference_cluster", "sc_policy_cluster"),
    }
    wanted = tuple(p for name in placement for p in prefixes[name])
    return sorted(
        {
            node_id
            for pg in placement_group_table().values()
            if pg["name"].startswith(wanted) and pg["state"] == "CREATED"
            for node_id in pg["bundles_to_node_id"].values()
        }
    )


def _init_tq(
    cfg: DataPlaneConfig,
    *,
    checkpointing: bool = False,
    storage_unit_node_ids: list[str] | None = None,
) -> None:
    """Driver-process path: bootstrap the TQ controller for the chosen backend.

    ``storage_unit_node_ids`` is the storage-unit plan (one Ray node ID per
    unit) from :func:`~nemo_rl.data_plane.mooncake_storage_unit.plan_storage_unit_nodes`.
    Only the SingleController makes one; storage-unit settings without it fail
    here rather than run with no memory owner (mooncake) or silently unpinned
    (simple).
    """
    from omegaconf import OmegaConf

    base = OmegaConf.load(str(resources.files("transfer_queue") / "config.yaml"))

    backend = cfg["backend"]
    if storage_unit_node_ids is None and storage_unit_placement(cfg) is not None:
        raise ValueError(_STORAGE_UNITS_SC_ONLY)

    # polling_mode=True: controller returns empty BatchMeta instead of raising
    # TimeoutError when no samples are ready yet. The client-side blocking
    # loop in `claim_meta` drives the retry cadence.
    controller_overlay = {"controller": {"polling_mode": True}}

    if backend == "simple":
        # Resolved here, not above: MooncakeStore has no unit count and no
        # sample cap — it sizes from global_segment_size/local_buffer_size —
        # so both keys are SimpleStorage-only and reading them at the top
        # implied otherwise.
        simple_cfg = backend_config(cfg)
        overlay = {
            **controller_overlay,
            "backend": {
                "storage_backend": "SimpleStorage",
                "SimpleStorage": {
                    "total_storage_size": simple_cfg.storage_capacity,
                    "num_data_storage_units": simple_cfg.num_storage_units,
                    # TQ round-robins units (num_cpus=1, hard node affinity)
                    # over every alive Ray node. A node that offers no CPU,
                    # e.g. a head started with --num-cpus=0, could never
                    # start one, so only nodes that advertise CPU qualify.
                    # Ignored when units are pinned to planned nodes below.
                    "required_node_resource": "CPU",
                },
            },
        }
        if simple_cfg.async_checkpoint:
            # Load the SimpleStorage-only hook only when it is requested.
            from nemo_rl.data_plane.adapters.tq_simple_checkpoint import (
                configure_simple_checkpoint,
            )

            configure_simple_checkpoint()
        if storage_unit_node_ids is not None:
            _pin_simple_storage_units(storage_unit_node_ids)
        ssd = simple_cfg.ssd_offload
        if ssd.enabled:
            # TQ raises on an empty path: send the resolved folder.
            overlay["backend"]["SimpleStorage"]["ssd_offload"] = {
                **ssd.model_dump(),
                "path": ssd.dir(),
            }
    elif backend == "mooncake_cpu":
        # The mooncake-transfer-engine wheel ships `mooncake_master` at
        # <site-packages>/mooncake/, NOT on $PATH. TQ's
        # subprocess.Popen(["mooncake_master", ...]) fails with
        # FileNotFoundError unless we put the package dir on PATH first.
        import mooncake  # type: ignore[import-not-found]

        # TQ's mooncake_client masks any underlying ImportError as
        # "Please install via pip install mooncake-transfer-engine".
        # Force the real cause (e.g. ``libcudart.so.X: cannot open
        # shared object file``) to surface by importing here.
        import mooncake.store  # type: ignore[import-not-found]  # noqa: F401

        _moon_pkg = os.path.dirname(mooncake.__file__)
        _master = os.path.join(_moon_pkg, "mooncake_master")
        try:
            os.chmod(_master, 0o755)
        except OSError as e:
            if not os.access(_master, os.X_OK):
                raise RuntimeError(
                    f"Failed to make {_master} executable: {e}. "
                    f"Mooncake bootstrap requires this binary."
                ) from e
        _existing_path = os.environ.get("PATH", "")
        if _moon_pkg not in _existing_path.split(os.pathsep):
            os.environ["PATH"] = _moon_pkg + os.pathsep + _existing_path
        # Per-process MC_TCP_BIND_ADDRESS already set by
        # TQDataPlaneClient.__init__; the scalar schema patch is installed
        # at module import. _init_tq only needs local_ip below for the
        # metadata/master server URLs (driver-bound).
        local_ip = _get_local_node_ip()
        if not local_ip:
            raise RuntimeError(
                "Mooncake backend requires a local node IP; "
                "_get_local_node_ip() returned empty."
            )
        # All three of the master's listening ports come from one band below
        # the ephemeral floor. The metrics port reaches the master through a
        # patched argv rather than the config below, because TQ forwards no
        # --metrics_port — see _patch_mooncake_master_metrics_port.
        # Sizes are per client process and RDMA-pinned — see MooncakeCpuConfig
        # in nemo_rl/data_plane/interfaces.py for the per-node arithmetic.
        mooncake_cfg = backend_config(cfg)
        metadata_port, master_port, metrics_port = _reserve_data_plane_ports(3)
        _patch_mooncake_master_metrics_port(
            metrics_port, mooncake_ssd_offload.master_args(mooncake_cfg)
        )
        metrics_url = f"http://{local_ip}:{metrics_port}/metrics"
        if mooncake_cfg.ssd_offload.enabled:
            if mooncake_cfg.ssd_offload.path is None:
                note_ssd_dir_fallback_once(LOGGER)
            # Stop the run if Mooncake ever deletes an SSD copy for space.
            mooncake_ssd_offload.watch_master_disk_evictions(
                metrics_url, mooncake_cfg.ssd_offload.dir()
            )
        overlay = {
            **controller_overlay,
            "backend": {
                "storage_backend": "MooncakeStore",
                "MooncakeStore": {
                    # With storage units on, every client mounts 0; only the
                    # units override it (see mooncake_storage_unit.py).
                    "global_segment_size": mooncake_cfg.owned_segment_size(None),
                    "local_buffer_size": int(mooncake_cfg.local_buffer_size),
                    # _init_tq runs on the driver only — driver IS the
                    # head, so local_ip here is also the head's IP that
                    # mooncake_master + the metadata server bind to.
                    "metadata_server": f"{local_ip}:{metadata_port}",
                    "master_server_address": f"{local_ip}:{master_port}",
                    # Read by the single controller every step
                    # (mooncake_ssd_offload.step_metrics) from whichever process
                    # it runs in; every client gets this block from the controller.
                    "metrics_url": metrics_url,
                    # Runtime mode derived from the existing trainer settings,
                    # not a second user-facing checkpoint switch.
                    "checkpoint": {"enabled": checkpointing},
                    **_mooncake_transport_config(),
                    "use_gdr": bool(mooncake_cfg.use_gdr),
                    "gdr_staging_buffer_mb": int(mooncake_cfg.gdr_staging_buffer_mb),
                },
            },
        }
        if checkpointing or mooncake_cfg.ssd_offload.enabled:
            # Set before any client attaches. SSD offload needs evictable
            # replicas (checkpoints then copy through native GET); otherwise a
            # checkpoint reads hard-pinned memory in place. TQ's own offload
            # client stays off: see mooncake_ssd_offload. Other jobs keep TQ's
            # storage defaults.
            overlay["backend"]["MooncakeStore"].update(
                hard_pin=not mooncake_cfg.ssd_offload.enabled,
                offload={"enabled": False},
            )
    elif backend == "nixl":
        # The NIXL data plane's TransferQueue backend (adapters/tq_nixl.py): CPU NixlStorageUnit actors own
        # pinned-DRAM slabs, every other process is a client doing one-sided
        # NIXL RDMA. Importing the plug-in registers "NixlStore" with TQ's
        # manager / client / bootstrap registries; the bootstrap provider
        # starts the units and the BlobDirectory inside tq.init.
        import nemo_rl.data_plane.adapters.tq_nixl  # noqa: F401

        nixl_cfg = backend_config(cfg)
        if nixl_cfg.ssd.enabled and nixl_cfg.ssd.path is None:
            note_ssd_dir_fallback_once(LOGGER)
        if nixl_cfg.async_checkpoint:
            # As configure_simple_checkpoint(), minus the unit patch: NixlStorageUnit
            # has the capture methods built in.
            from nemo_rl.data_plane.adapters.tq_controller_checkpoint import (
                configure_controller_checkpoint,
            )

            configure_controller_checkpoint()
        block = nixl_cfg.model_dump()
        placement = block.pop("storage_unit_placement")
        if not block.get("node_ids"):
            block["node_ids"] = _nixl_storage_node_ids(placement)
            if not block["node_ids"]:
                raise RuntimeError(f"no nodes for storage_unit_placement={placement!r}")
        overlay = {
            **controller_overlay,
            "backend": {"storage_backend": "NixlStore", "NixlStore": block},
        }
    else:
        raise ValueError(f"unknown TQ backend: {backend!r}")

    conf = OmegaConf.merge(base, overlay)
    metrics_port = cfg.get("metrics_port")
    if metrics_port is not None:
        OmegaConf.update(conf, "metrics", {"enabled": True, "port": metrics_port})

    configure_controller_patch()
    # pyrefly: ignore  # bad-argument-type
    tq.init(conf=conf)


# ──────────────────────────────────────────────────────────────────────────
# Adapter-level enforcement that nothing but tensors crosses the bus.
# ──────────────────────────────────────────────────────────────────────────


def _assert_no_key_loss(src_dict: dict, new_td: TensorDict, fn: str) -> None:
    """Guard against silent leaf drops through TensorDict constructor rebuild.

    tensordict's constructor has historically dropped NonTensorStack /
    NonTensorData leaves when built from a plain dict. Compare the
    source dict's keys against the rebuilt TD's top-level keys.
    """
    new_keys = set(new_td.keys())
    if set(src_dict.keys()) != new_keys:
        dropped = sorted(set(src_dict.keys()) - new_keys)
        raise RuntimeError(
            f"{fn} lost leaves through TensorDict rebuild: dropped={dropped}."
        )


def _from_wire(td: TensorDict) -> TensorDict:
    """Densify uniform nested tensors coming back from TQ.

    Both storage managers reconstruct every non-scalar field as a nested
    tensor, including fields whose rows all share a shape. Densify those so
    regular batched inputs retain their dense representation; truly ragged
    fields stay nested.

    Per-sample scalar columns need no handling here: with
    :func:`_patch_scalar_field_schema` applied they are stored and reported
    as 0-d rows, which ``_merge_tensors_to_tensordict`` stacks into a dense
    ``(N,)`` column before it ever reaches this function.

    Packed multimodal fields are excluded: their rows are per-sample media,
    not a padded sequence, and "all rows share a shape" is a data-dependent
    accident (every sample happening to carry one image). Stacking them
    discards the row boundaries that ``PackedTensor.from_wire`` needs, and
    the dense value then fails the ``is_nested`` check in
    ``codec.materialize`` and reaches ``get_multimodal_dict`` unreassembled.
    ``codec.materialize`` applies the same exclusion.

    Fields padded per microbatch also stay nested, even for a single row.
    The worker intentionally skips their batch-wide padding; densifying
    them here would expose a short dense sequence to Megatron's batch
    validation before microbatch padding can run.
    """
    # NonTensorData / NonTensorStack leaves are only visible via td.keys(),
    # not keys(leaves_only=True) -- iterating the latter would silently drop
    # them from the rebuilt dict.
    # Deferred: ``multimodal_utils`` pulls PIL, requests and a few hundred
    # transformers submodules, and this adapter is imported by every process
    # that constructs a TQ client. ``codec.materialize`` defers the same import
    # for the same reason.
    from nemo_rl.data.multimodal_utils import PACKED_MULTIMODAL_FIELDS

    with timed_codec("unpack"):
        new_dict: dict[str, Any] = {}
        changed = False
        for k in td.keys():
            v = td.get(k)
            field_name = str(k)
            if (
                isinstance(v, torch.Tensor)
                and v.is_nested
                and field_name not in PACKED_MULTIMODAL_FIELDS
                and field_name not in MICROBATCH_PADDED_FIELDS
            ):
                rows = list(v.unbind())
                if rows and all(row.shape == rows[0].shape for row in rows[1:]):
                    v = torch.stack(rows)
                    changed = True
            new_dict[field_name] = v
        if not changed:
            # The traversal still ran; only the rebuild was skipped.
            return td
        new_td = TensorDict(new_dict, batch_size=td.batch_size)
        _assert_no_key_loss(new_dict, new_td, "_from_wire")
        return new_td


class TQDataPlaneClient(DataPlaneClient):
    """Adapter façade — maps NeMo-RL calls onto TransferQueue's public API."""

    # Class-level so ``put_samples`` stays readable on an instance built
    # without ``__init__`` — ``object.__new__`` in tests, or a process that
    # unpickles a client without running the constructor.
    _gdr_requested: bool = False
    _gdr_put_confirmed: bool = False

    def __init__(
        self,
        cfg: DataPlaneConfig,
        *,
        bootstrap: bool = True,
        checkpointing: bool = False,
        segment_size: int | None = None,
        storage_unit_node_ids: list[str] | None = None,
    ) -> None:
        """Construct a TQ-backed client.

        Args:
            cfg: data-plane config (backend selection, poll cadence, …).
            bootstrap: True (driver) bootstraps the TQ controller using
                ``cfg``. False (worker) connects this process to an
                already-running named controller actor in the Ray
                cluster — ``cfg`` is then only consulted for client-side
                knobs (poll interval).
            checkpointing: Whether the caller will save or restore data-plane
                state. Used only at bootstrap; workers inherit the mode from TQ.
            segment_size: Mooncake memory this worker process owns, in place of
                the controller's ``global_segment_size``; ``None`` keeps it.
            storage_unit_node_ids: Bootstrap only: the storage-unit plan, one
                Ray node ID per unit (see :func:`_init_tq`).
        """
        # Ray serializes this driver-built client into the SingleController
        # actor; retain the config so process-local hooks can be reinstalled.
        self._cfg = cfg

        # mooncake_cpu setup must run BEFORE _init_tq / _connect_existing
        # — once tq.init/connect runs, Mooncake's engine.so reads the
        # env vars and they can't be changed. MC_TCP_BIND_ADDRESS is
        # needed in EVERY process that builds a TQ client (driver,
        # every MegatronPolicyWorker rank): Mooncake
        # engine.so writes it into desc.ip_or_host_name, the address peers
        # receive from the metadata service. Without it, getifaddrs()[0]
        # picks usb0 (169.254.x APIPA) and peers fail to connect.
        # The cluster-wide MC_* knobs are NOT among them; they are set
        # once on the driver, before this module is importable — see
        # nemo_rl.data_plane.adapters.transfer_queue_env.
        if cfg["backend"] == "mooncake_cpu":
            local_ip = _get_local_node_ip()
            if local_ip:
                # Force-assign per-process: Ray actors inherit env vars
                # from the driver, so a setdefault on the worker would
                # be a no-op and the actor would announce the driver's
                # IP — peers fail with "connection refused".
                os.environ["MC_TCP_BIND_ADDRESS"] = local_ip
            # Do not add MC_* setup here — mooncake snapshotted its config when
            # this module imported, so a write now is silently ignored.
            # Both must run before the first get, in every process with a TQ
            # client. The registration check is unconditional: it also covers
            # the two bytes workers the staging patch leaves untouched, which
            # is where an unchecked registration surfaces as TRANSFER_FAIL.
            _patch_mooncake_register_check()
            # Opt-out flag, defaulted on MooncakeCpuConfig rather than here:
            # an absent mooncake_cpu block means "this backend's defaults",
            # so the pool is on unless a config deliberately turns it off.
            mooncake_cfg = backend_config(cfg)
            if mooncake_cfg.reuse_registered_buffers:
                _patch_mooncake_staging_buffers(mooncake_cfg.staging_buffer_size)
            # Install before attaching; TQ's controller supplies the resolved
            # checkpoint mode to each process-local storage manager.
            from nemo_rl.data_plane.adapters.tq_mooncake_checkpoint import (
                install_tq_mooncake_checkpoint_plugin,
            )

            install_tq_mooncake_checkpoint_plugin()
            # Before the store is set up; a no-op unless this process owns memory.
            mooncake_ssd_offload.install(mooncake_cfg, segment_size)

        if cfg["backend"] == "nixl":
            # Workers attach with tq.init() and need TQ's registries to know
            # "NixlStore" before the client's storage manager is built.
            import nemo_rl.data_plane.adapters.tq_nixl  # noqa: F401

        self._backend = cfg["backend"]
        self._supports_checkpointing = data_plane_supports_checkpointing(cfg)
        self._gdr_requested = gdr_enabled(cfg)
        self._gdr_put_confirmed = False

        connection = cfg.get("connection")
        if connection is not None:
            if bootstrap or cfg["backend"] != "simple" or checkpointing:
                raise ValueError(
                    "A TQ connection handoff requires bootstrap=False, "
                    "backend=simple and checkpointing disabled"
                )
            _connect_remote(TypeAdapter(TQConnection).validate_python(connection))
        elif bootstrap:
            _init_tq(
                cfg,
                checkpointing=checkpointing,
                storage_unit_node_ids=storage_unit_node_ids,
            )
        elif segment_size is None or self._backend != "mooncake_cpu":
            # Only mooncake_cpu processes own a segment; other backends attach
            # with the controller's conf unchanged.
            _connect_existing()
        else:
            _connect_existing_with_segment_size(segment_size)
        if self._gdr_requested and torch.cuda.is_initialized():
            _bind_mooncake_cuda_device()
        if cfg["backend"] == "mooncake_cpu":
            # TQ has built this process's store by now; a no-op unless it owns memory.
            mooncake_ssd_offload.require_offloading_store()
        self._poll_interval_s = cfg["claim_meta_poll_interval_s"]
        self._closed = False
        # TQ restore is non-transactional and requires a globally clean system.
        # This process-local guard catches incorrect ordering through this
        # adapter; setup must still ensure no other client has touched TQ.
        self._data_operations_started = False
        # Fields whose schema this process has already warmed, per partition.
        # The controller's field map is append-only, so each field only needs
        # warming once for the lifetime of this client.
        self._warmed_fields: dict[str, set[str]] = {}

    def __getstate__(self) -> dict[str, Any]:
        """Serialize the config needed to rebuild a process-local TQ client."""
        return {"cfg": self._cfg}

    def __setstate__(self, state: dict[str, Any]) -> None:
        """Rebuild process-local TQ state after Ray deserialization."""
        cfg = state.get("cfg")
        if cfg is None:
            raise RuntimeError(
                "Cannot deserialize TQDataPlaneClient without its data-plane config"
            )
        self.__init__(cast(DataPlaneConfig, cfg), bootstrap=False)

    @staticmethod
    def _read_complete_checkpoint_metadata(
        checkpoint_dir: str | Path,
    ) -> dict[str, Any]:
        """Read TQ metadata and require a complete storage payload."""
        metadata_path = Path(checkpoint_dir) / "metadata.json"
        with metadata_path.open() as metadata_file:
            checkpoint_metadata = json.load(metadata_file)
        if not isinstance(checkpoint_metadata, dict):
            raise ValueError("TQ checkpoint metadata must be a dictionary")
        if checkpoint_metadata.get("storage_saved") is not True:
            raise RuntimeError(
                "TQ checkpoint is incomplete: metadata.json storage_saved must be true"
            )
        return checkpoint_metadata

    def _require_checkpointing_support(self) -> None:
        """Reject backends that cannot round-trip all data-plane state."""
        if not self._supports_checkpointing:
            raise NotImplementedError(
                "TQ checkpointing is not supported for "
                f"data_plane.backend={self._backend!r}: the backend cannot "
                "persist and restore all storage rows."
            )

    def _mark_data_operation_started(self) -> None:
        """Make a later checkpoint load fail instead of mixing TQ states."""
        self._data_operations_started = True

    def _require_clean_for_load(self) -> None:
        """Reject restore after this client has performed a data operation."""
        if self._data_operations_started:
            raise RuntimeError(
                "load_checkpoint requires a clean TQ client before any "
                "register, claim, get, list, put, clear, or consumption operation"
            )

    # ── (A) task-mediated ───────────────────────────────────────────────

    def register_partition(
        self,
        partition_id: str,
        fields: list[str],
        num_samples: int,
        consumer_tasks: list[str],
        grpo_group_size: int | None = None,
        enums: dict[str, list[str]] | None = None,
    ) -> None:
        # Pre-populate ``Partition.field_name_mapping`` with the full
        # field schema by doing a single synchronous placeholder put on
        # the driver before any worker producer/consumer is live for
        # this partition.
        #
        # Why: TQ's controller registers new field names lazily inside
        # ``update_production_status`` (controller.py:538) without a lock,
        # while ``kv_retrieve_meta`` (controller.py:1645) iterates the
        # same dict — interleaved threads raise ``RuntimeError: dictionary
        # changed size during iteration`` and kill the controller's
        # ProcessRequestThread (no try/except around the while-loop).
        # Registering everything from a single driver thread before any
        # client request races with a put removes the trigger entirely.
        #
        # Only new field names need warming: the controller's
        # ``field_name_mapping`` is append-only (never deleted, and our
        # ``clear_samples`` zeroes rows without popping the partition).
        already = self._warmed_fields.setdefault(partition_id, set())
        fields = [f for f in fields if f not in already]
        if not fields:
            return
        self._mark_data_operation_started()
        # Restored or shared partitions already have typed columns. A float
        # placeholder would conflict with their live integer or boolean rows.
        schema_key = (
            f"__schema__:{partition_id}:{os.getpid()}:{id(self)}:{time.time_ns()}"
        )
        # The client rejects an empty key list. A missing unique key yields
        # no rows while preserving the controller's registered field schema.
        existing = tq.get_client().kv_retrieve_meta(
            keys=[schema_key], partition_id=partition_id, create=False
        )
        already.update(existing.field_schema)
        fields = [f for f in fields if f not in already]
        if not fields:
            return
        # Use a unique KV key instead of ``client.put``'s default row id
        # (``0@field`` at the Mooncake storage layer). Mooncake does not
        # support upsert, so repeated schema warmups can collide with
        # stale metadata from a previous registration.
        dummy_td = TensorDict(
            {f: torch.zeros(1) for f in fields},
            batch_size=[1],
        )
        tq.kv_batch_put(
            keys=[schema_key],
            partition_id=partition_id,
            fields=dummy_td,
            tags=[{}],
        )
        tq.kv_clear(keys=[schema_key], partition_id=partition_id)
        # Only mark warmed once the write actually landed — otherwise a
        # failed put (mooncake's own retries already exhausted) poisons the
        # cache and a future retry of this call would wrongly skip warmup.
        already.update(fields)

    def claim_meta(
        self,
        partition_id: str,
        task_name: str,
        required_fields: list[str],
        batch_size: int,
        dp_rank: int | None = None,
        blocking: bool = True,
        timeout_s: float = 60.0,
    ) -> KVBatchMeta:
        self._mark_data_operation_started()
        client = tq.get_client()
        deadline = time.time() + max(0.0, timeout_s)
        sampling_config: dict[str, Any] = {}
        if dp_rank is not None:
            sampling_config["dp_rank"] = dp_rank

        while True:
            tq_meta = client.get_meta(
                data_fields=list(required_fields),
                batch_size=int(batch_size),
                partition_id=partition_id,
                task_name=task_name,
                mode="fetch",
                sampling_config=sampling_config,
            )
            if getattr(tq_meta, "size", 0) > 0:
                break
            if not blocking:
                return KVBatchMeta(
                    partition_id=partition_id,
                    task_name=task_name,
                    sample_ids=[],
                    fields=list(required_fields),
                )
            if time.time() >= deadline:
                raise TimeoutError(
                    f"claim_meta(partition={partition_id}, task={task_name}) "
                    f"timed out after {timeout_s}s"
                )
            time.sleep(self._poll_interval_s)

        keys: list[str] = client.kv_retrieve_keys(
            global_indexes=list(tq_meta.global_indexes),
            partition_id=partition_id,
        )

        # Propagate per-key tags. ``sequence_lengths`` is lifted out of
        # the ``input_lengths`` tag if present (kept as a typed list
        # because shard_meta_for_dp reads it directly), but the rest
        # of the tag dict travels through unchanged so consumers can
        # filter on it without fetching data.
        tags = list(tq_meta.custom_meta) if tq_meta.custom_meta else [{} for _ in keys]
        seqlens: list[int] | None = None
        if tags and any("input_lengths" in t for t in tags):
            seqlens = [int(t.get("input_lengths", 0)) for t in tags]

        return KVBatchMeta(
            partition_id=partition_id,
            task_name=task_name,
            sample_ids=keys,
            fields=list(required_fields),
            sequence_lengths=seqlens,
            tags=tags if tags else None,
        )

    def get_data(
        self,
        meta: KVBatchMeta,
        select_fields: list[str] | None = None,
    ) -> TensorDict:
        fields = select_fields if select_fields is not None else meta.fields
        if fields is None:
            raise ValueError(
                "get_data requires either select_fields or meta.fields; "
                "silently fetching all fields is forbidden."
            )
        return self.get_samples(meta.sample_ids, meta.partition_id, list(fields))

    def check_consumption_status(
        self, partition_id: str, task_names: list[str]
    ) -> bool:
        self._mark_data_operation_started()
        client = tq.get_client()
        for t in task_names:
            if not client.check_consumption_status(
                task_name=t, partition_id=partition_id
            ):
                return False
        return True

    # ── (B) direct-by-key ──────────────────────────────────────────────

    def put_samples(
        self,
        sample_ids: list[str],
        partition_id: str,
        fields: TensorDict | None = None,
        tags: list[dict[str, Any]] | None = None,
    ) -> KVBatchMeta:
        if not sample_ids:
            return KVBatchMeta(
                partition_id=partition_id, task_name=None, sample_ids=[], fields=None
            )
        user_tags = (
            [{} for _ in sample_ids] if tags is None else [dict(tag) for tag in tags]
        )
        wire_fields: TensorDict | None = None
        field_names: list[str] | None = None
        if fields is not None:
            # No ``.contiguous()``: under tensordict==0.12.2 it strips
            # non-tensor leaves (NonTensorStack stored as LinkedList) to empty
            # TDs. TQ's encoder forces ``.contiguous()`` per tensor leaf
            # itself, so the call here was redundant for tensors and
            # destructive for non-tensors.
            detached_fields = cast(
                TensorDict,
                fields.detach(),  # type: ignore[missing-argument]
            )
            wire_fields = detached_fields
            field_names = [str(key) for key in detached_fields.keys()]

        confirm_gdr_put = bool(
            self._gdr_requested
            and not self._gdr_put_confirmed
            and torch.cuda.is_initialized()
            and wire_fields is not None
            and any(
                isinstance(wire_fields.get(key), torch.Tensor)
                for key in wire_fields.keys()
            )
        )
        if confirm_gdr_put:
            # Checked before the put, not after: TQ fixes GDR eligibility when
            # the client attaches, so this is decidable up front — and once
            # `kv_batch_put` returns, the rows are already durable and the
            # controller has been notified, so raising then would strand them.
            tq_client = tq.get_client()
            storage_manager = getattr(tq_client, "storage_manager", None)
            storage_client = getattr(storage_manager, "storage_client", None)
            gdr_staging = getattr(storage_client, "_gdr_staging", None)
            if not getattr(storage_client, "use_gdr", False) or gdr_staging is None:
                raise RuntimeError(
                    "GDR was requested for a CUDA-initialized TransferQueue "
                    "client, but TransferQueue selected CPU RDMA for tensor PUTs"
                )

        self._mark_data_operation_started()
        # TQ's wire vocabulary is `keys=` — translation point.
        tq.kv_batch_put(
            keys=list(sample_ids),
            partition_id=partition_id,
            fields=wire_fields,
            tags=user_tags,
        )
        if confirm_gdr_put:
            LOGGER.info(
                "TransferQueue GDR tensor PUT active (partition=%s)", partition_id
            )
            self._gdr_put_confirmed = True

        return KVBatchMeta(
            partition_id=partition_id,
            task_name=None,
            sample_ids=list(sample_ids),
            fields=field_names,
            tags=user_tags if user_tags else None,
        )

    def get_samples(
        self,
        sample_ids: list[str],
        partition_id: str,
        select_fields: list[str],
    ) -> TensorDict:
        if not sample_ids:
            return TensorDict({}, batch_size=(0,))
        self._mark_data_operation_started()
        td = tq.kv_batch_get(
            keys=list(sample_ids),
            partition_id=partition_id,
            select_fields=select_fields,
        )
        missing = [name for name in select_fields if name not in td.keys()]
        if missing:
            raise KeyError(
                f"TransferQueue returned no {missing} column(s) for a fetch of "
                f"{len(sample_ids)} keys on partition {partition_id!r}: at least "
                "one requested key never produced them, and TQ narrows a batch "
                "fetch to the fields shared by every key instead of failing"
            )
        return _from_wire(td)

    def list_sample_ids(self, partition_id: str) -> list[str]:
        """List TQ keys in ``partition_id`` without fetching payloads or tags."""
        self._mark_data_operation_started()
        controller = ray.get_actor(
            "TransferQueueController", namespace="transfer_queue"
        )
        return list(ray.get(controller.nrl_list_keys.remote(partition_id)))

    def clear_samples(self, sample_ids: list[str] | None, partition_id: str) -> None:
        cleared_via_none = sample_ids is None
        if sample_ids is None:
            self._mark_data_operation_started()
            # No local state — ask TQ's controller for the current key
            # set in this partition. ``kv_list`` errors propagate; we
            # don't want a network blip to silently turn into "cleared
            # nothing".
            listing = tq.kv_list(partition_id=partition_id)
            sample_ids = list(listing.get(partition_id, {}).keys())
        if not sample_ids:
            if cleared_via_none:
                warnings.warn(
                    f"clear_samples(sample_ids=None, partition_id={partition_id!r}) "
                    "found nothing to clear — TQ's kv_list returned no keys for "
                    "this partition. The partition may already be empty, never "
                    "have been written to, or be unknown to the controller. "
                    "Callers that hold a ``KVBatchMeta`` should pass its "
                    "``sample_ids`` explicitly for a deterministic clear.",
                    RuntimeWarning,
                    stacklevel=2,
                )
            return
        self._mark_data_operation_started()
        # TQ's wire vocabulary is `keys=` — translation point.
        tq.kv_clear(keys=list(sample_ids), partition_id=partition_id)

    # ── (C) lifecycle ──────────────────────────────────────────────────

    def capture_checkpoint(
        self,
        checkpoint_dir: str | Path,
        *,
        metadata: dict[str, Any] | None = None,
    ) -> CheckpointCapture | None:
        if self._backend not in ("simple", "nixl"):
            return None
        cfg = backend_config(self._cfg)
        if not cfg.async_checkpoint:
            return None
        self._require_checkpointing_support()
        _connect_existing()
        # Only the inputs differ: simple finds units by rank, nixl by directory.
        if self._backend == "simple":
            # The capture implementation depends on pinned SimpleStorage internals.
            from nemo_rl.data_plane.adapters.tq_simple_checkpoint import (
                capture_simple_checkpoint,
            )

            return capture_simple_checkpoint(
                checkpoint_dir,
                num_storage_units=cfg.num_storage_units,
                metadata=metadata,
                timeout_s=cfg.checkpoint_io_timeout_s,
            )
        from nemo_rl.data_plane.adapters.tq_nixl_checkpoint import (
            capture_nixl_checkpoint,
        )

        return capture_nixl_checkpoint(
            tq.get_client(),
            checkpoint_dir,
            metadata=metadata,
            timeout_s=cfg.checkpoint_io_timeout_s,
        )

    def save_checkpoint(
        self,
        checkpoint_dir: str | Path,
        *,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        """Save TQ controller metadata and storage data."""
        self._require_checkpointing_support()
        _connect_existing()
        tq.save_checkpoint(checkpoint_dir, metadata=metadata)
        self._read_complete_checkpoint_metadata(checkpoint_dir)

    def load_checkpoint(self, checkpoint_dir: str | Path) -> dict[str, Any]:
        """Restore TQ state after initialization and before data operations.

        The local lifecycle guard cannot observe operations issued by another
        TQ client, so the recovery coordinator must also guarantee globally
        clean setup ordering.
        """
        self._require_checkpointing_support()
        self._require_clean_for_load()
        # Validate the adapter-owned metadata before starting TQ's
        # non-transactional storage/controller restore.
        checkpoint_metadata = self._read_complete_checkpoint_metadata(checkpoint_dir)
        user_metadata = checkpoint_metadata.get("user_metadata", {})
        if not isinstance(user_metadata, dict):
            raise ValueError("TQ checkpoint user_metadata must be a dictionary")
        _connect_existing()
        # A failed TQ load may have partially modified distributed storage, so
        # this client is no longer safe for a retry even when an error escapes.
        self._mark_data_operation_started()
        tq.load_checkpoint(checkpoint_dir)
        return dict(user_metadata)

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            tq.close()
        except Exception:
            pass
        # This process's store is closed, so its offload files are unreachable.
        mooncake_ssd_offload.remove_dir()
