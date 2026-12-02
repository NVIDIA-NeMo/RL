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
"""NeMo-RL's two-phase compatibility layer for TQ 0.1.11 SimpleStorage.

Only storage dictionaries are copied during capture, not their tensor payloads.
The audited StorageUnitData API replaces/removes values; it never modifies a
stored value in place or exposes it to another in-process caller. Strong
references therefore preserve the cut across subsequent PUT/CLEAR operations.
The shared lock excludes the actor's ZMQ mutation thread while copying indexes.

Async persistence runs on the Ray actor thread, concurrently with the ZMQ worker.
Both save paths bound contiguous CPU tensor storage views and write TQ's ordinary
checkpoint layout. No tensor payload travels via Ray. Async SSD/hybrid snapshots
are unsupported; ordinary SSD/hybrid saves delegate to TQ unchanged. Re-audit
this contract when updating TQ; do not silently use another implementation.
"""

from __future__ import annotations

import copy
import logging
import pickle
import threading
import time
import uuid
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import ray
import torch
import transfer_queue.interface as interface
from transfer_queue.storage.bootstrap import simple_storage_bootstrap as bootstrap
from transfer_queue.storage.simple_storage import StorageUnitData
from transfer_queue.utils.zmq_utils import ZMQMessage, ZMQRequestType

from nemo_rl.data_plane.adapters.tq_checkpoint_base import (
    RayCheckpointCapture,
    checked_metadata,
    release_on_failure,
    remaining,
    wait_all,
    write_json,
)
from nemo_rl.data_plane.adapters.tq_controller_checkpoint import (
    configure_controller_checkpoint,
    controller_actor,
)
from nemo_rl.data_plane.adapters.tq_controller_patch import assert_stock_tq_version

LOGGER = logging.getLogger(__name__)


def _compact_checkpoint_value(value: Any) -> Any:
    """Bound a contiguous CPU row's storage without copying its tensor data.

    Pickling a tensor includes its whole storage. Independent row-sized storage
    views avoid serializing the other rows of a dense batch for every row.
    """
    if (
        type(value) is not torch.Tensor
        or value.layout != torch.strided
        or value.device.type != "cpu"
        or value.is_nested
        or value.is_quantized
        or not value.is_contiguous()
    ):
        return value
    storage = value.untyped_storage()
    size = value.numel() * value.element_size()
    if storage.nbytes() == size:
        return value
    offset = value.storage_offset() * value.element_size()
    compact = copy.copy(value)
    with torch.no_grad():
        compact.set_(storage[offset : offset + size], 0, value.size(), value.stride())
    return compact


def _compact_checkpoint_fields(
    fields: Mapping[str, Mapping[int, Any]],
) -> dict[str, dict[int, Any]]:
    return {
        name: {key: _compact_checkpoint_value(value) for key, value in values.items()}
        for name, values in fields.items()
    }


class CompactStorageCheckpointMixin:
    """Compact ordinary in-memory SAVE payloads; preserve the native protocol."""

    def _handle_save_checkpoint(self, data_parts: Any) -> ZMQMessage:
        if type(self.storage_data) is not StorageUnitData:
            return super()._handle_save_checkpoint(data_parts)
        path = data_parts.body["path"]
        try:
            storage = self.storage_data
            state = {
                "storage_unit_id": self.storage_unit_id,
                "storage_unit_size": storage.storage_size,
                "field_data": _compact_checkpoint_fields(storage.field_data),
                "active_keys": storage._active_keys,
            }
            with open(path, "wb") as output:
                pickle.dump(state, output, protocol=pickle.HIGHEST_PROTOCOL)
            body: dict[str, Any] = {"success": True}
        except Exception as error:
            # SAVE failures must reply over ZMQ, as in the pinned TQ handler.
            LOGGER.exception("Storage checkpoint failed for %s", self.storage_unit_id)
            body = {"success": False, "message": str(error)}
        return ZMQMessage.create(
            request_type=ZMQRequestType.SAVE_STORAGE_CHECKPOINT_RESPONSE,
            sender_id=self.storage_unit_id,
            body=body,
        )


class SnapshotStorageMixin(CompactStorageCheckpointMixin):
    """Added before the pinned storage actor base; ZMQ and Ray share one lock."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        # Must exist before the base constructor starts its worker thread.
        self._snapshot_lock = threading.RLock()
        self._snapshot_views: dict[str, dict[str, Any]] = {}
        super().__init__(*args, **kwargs)

    def _handle_put(self, data_parts: Any) -> Any:
        with self._snapshot_lock:
            return super()._handle_put(data_parts)

    def _handle_clear(self, data_parts: Any) -> Any:
        with self._snapshot_lock:
            return super()._handle_clear(data_parts)

    def _handle_load_checkpoint(self, data_parts: Any) -> Any:
        with self._snapshot_lock:
            if self._snapshot_views:
                raise RuntimeError("Cannot restore while a snapshot is retained")
            return super()._handle_load_checkpoint(data_parts)

    def nrl_capture_snapshot(self, token: str) -> str:
        """Capture on this actor; return only its native storage ID."""
        started = time.monotonic()
        with self._snapshot_lock:
            if self._snapshot_views:
                raise RuntimeError("Only one SimpleStorage snapshot may be retained")
            storage = self.storage_data
            if type(storage) is not StorageUnitData:
                raise TypeError("Async snapshots require in-memory StorageUnitData")
            self._snapshot_views[token] = {
                "storage_unit_id": self.storage_unit_id,
                "storage_unit_size": storage.storage_size,
                "field_data": {
                    name: dict(values) for name, values in storage.field_data.items()
                },
                "active_keys": set(storage._active_keys),
            }
        LOGGER.info(
            "simple_snapshot captured unit=%s seconds=%.6f",
            self.storage_unit_id,
            time.monotonic() - started,
        )
        return self.storage_unit_id

    def nrl_persist_snapshot(self, token: str, path: str) -> int:
        """Serialize retained values, without locking live PUT/CLEAR traffic."""
        with self._snapshot_lock:
            state = self._snapshot_views[token]
        started = time.monotonic()
        state = {
            **state,
            "field_data": _compact_checkpoint_fields(state["field_data"]),
        }
        with open(path, "xb") as output:
            pickle.dump(state, output, protocol=pickle.HIGHEST_PROTOCOL)
        size = Path(path).stat().st_size
        LOGGER.info(
            "simple_snapshot persisted unit=%s seconds=%.6f bytes=%d",
            self.storage_unit_id,
            time.monotonic() - started,
            size,
        )
        return size

    def nrl_release_snapshot(self, token: str) -> None:
        """Idempotent; ordered behind persistence RPCs on this Ray actor."""
        with self._snapshot_lock:
            state = self._snapshot_views.pop(token, None)
        # Reclaim retained-but-cleared tensor storage outside the mutation lock.
        del state


def configure_simple_storage_compaction() -> None:
    """Install bounded-storage persistence before SimpleStorage actors start."""
    assert_stock_tq_version()
    actor_class = bootstrap.SimpleStorageUnit
    base = actor_class.__ray_metadata__.modified_class
    if issubclass(base, CompactStorageCheckpointMixin):
        return

    class CompactStorageUnit(CompactStorageCheckpointMixin, base):  # pragma: no cover
        pass

    bootstrap.SimpleStorageUnit = ray.remote(**actor_class._default_options)(
        CompactStorageUnit
    )


def configure_simple_checkpoint() -> None:
    """Patch bootstrap before tq.init; do not modify an already running actor."""
    configure_simple_storage_compaction()
    configure_controller_checkpoint()
    actor_class = bootstrap.SimpleStorageUnit
    base = actor_class.__ray_metadata__.modified_class
    if issubclass(base, SnapshotStorageMixin):
        return

    class SnapshotStorageUnit(SnapshotStorageMixin, base):  # pragma: no cover
        pass

    bootstrap.SimpleStorageUnit = ray.remote(**actor_class._default_options)(
        SnapshotStorageUnit
    )


@dataclass
class SimpleCheckpointCapture(RayCheckpointCapture):
    """Own one captured view on each shard until publication or abort."""

    units: list[Any]
    unit_ids: list[str]  # the native manager's order: a unit's index is its position

    def _submit_unit_persists(self) -> Iterator[Any]:
        for position, (unit, unit_id) in enumerate(
            zip(self.units, self.unit_ids, strict=True)
        ):
            path = (
                self.checkpoint_dir / "simple_storage" / f"su_{position}_{unit_id}.pkl"
            )
            yield unit.nrl_persist_snapshot.remote(self.token, str(path))

    def _publish(self, controller_result: int, unit_results: list[int]) -> None:
        write_json(
            self.checkpoint_dir / "simple_storage" / "storage_unit_info.json",
            [
                {"position": position, "storage_unit_id": unit_id}
                for position, unit_id in enumerate(self.unit_ids)
            ],
        )
        LOGGER.info(
            # The base writes metadata.json after this hook, so this is not yet "done".
            "simple_snapshot shards written total_bytes=%d controller_bytes=%d",
            controller_result + sum(unit_results),
            controller_result,
        )

    def _release_methods(self) -> list[Any]:
        return [unit.nrl_release_snapshot for unit in self.units]


def capture_simple_checkpoint(
    checkpoint_dir: str | Path,
    *,
    num_storage_units: int,
    metadata: dict[str, Any] | None,
    timeout_s: float,
) -> SimpleCheckpointCapture:
    """Detach controller and retain shards while the mutation cut is held.

    The native manager's ID order, not Ray actor lookup order, determines shard
    positions. Native restore maps those positions to its newly allocated IDs.
    """
    capture_started = time.monotonic()
    assert_stock_tq_version()
    directory = Path(checkpoint_dir).resolve()
    # Fail before modifying disk or retaining data on invalid user metadata.
    captured_metadata = checked_metadata(metadata)
    units = [
        ray.get_actor(f"TransferQueueStorageUnit#{rank}")
        for rank in range(num_storage_units)
    ]
    client = interface._maybe_create_tq_client()
    expected_ids = list(client.storage_manager.storage_unit_infos)
    if len(expected_ids) != num_storage_units:
        raise RuntimeError("SimpleStorage shard count differs from checkpoint config")
    # The checkpoint path must be new; never overwrite a durable snapshot.
    directory.mkdir(parents=True, exist_ok=False)
    (directory / "simple_storage").mkdir()
    capture = SimpleCheckpointCapture(
        checkpoint_dir=directory,
        token=uuid.uuid4().hex,
        controller=controller_actor(),
        units=units,
        unit_ids=expected_ids,
        metadata=captured_metadata,
        timeout_s=timeout_s,
    )
    setup_finished = time.monotonic()
    # The caller holds its mutation barrier, so a frozen actor must not stall it.
    deadline = setup_finished + timeout_s
    with release_on_failure(capture, "SimpleStorage"):
        wait_all(
            [capture.controller.nrl_capture_snapshot.remote(capture.token)],
            timeout_s=timeout_s,
        )
        controller_finished = time.monotonic()
        refs = []
        try:
            for unit in units:
                refs.append(unit.nrl_capture_snapshot.remote(capture.token))
        finally:
            unit_ids = wait_all(refs, timeout_s=remaining(deadline))
        storage_finished = time.monotonic()
        if len(set(unit_ids)) != len(units) or set(unit_ids) != set(expected_ids):
            raise RuntimeError("Captured SimpleStorage units differ from TQ manager")
        by_id = dict(zip(unit_ids, units, strict=True))
        capture.units = [by_id[unit_id] for unit_id in expected_ids]
        LOGGER.info(
            "simple_snapshot capture_summary token=%s units=%d "
            "setup_s=%.6f controller_capture_rpc_s=%.6f storage_capture_rpc_s=%.6f "
            "validate_s=%.6f total_s=%.6f",
            capture.token,
            len(units),
            setup_finished - capture_started,
            controller_finished - setup_finished,
            storage_finished - controller_finished,
            time.monotonic() - storage_finished,
            time.monotonic() - capture_started,
        )
        return capture
