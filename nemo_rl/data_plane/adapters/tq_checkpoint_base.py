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
"""Lifecycle shared by the Ray-backed two-phase captures (SimpleStorage, nixl).

Both backends capture the controller through ``tq_controller_checkpoint`` and
then hold one view per storage actor. They differ only in what a storage actor
holds, how it persists, and which files describe the result. This module owns
the rest: the single-attempt ``persist``, the idempotent ``release``, the
rollback of a failed capture, and the completion marker that is written last.
A backend subclasses ``RayCheckpointCapture`` and fills in three hooks.
"""

from __future__ import annotations

import contextlib
import copy
import json
import os
import threading
import time
from abc import abstractmethod
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import ray

from nemo_rl.data_plane.checkpoint import CheckpointCapture, CheckpointReleaseError


def wait_all(
    refs: list[Any], *, timeout_s: float | None = None, raise_errors: bool = True
) -> list[Any]:
    """Observe every RPC within one budget; timeout never cancels remote work."""
    deadline = None if timeout_s is None else time.monotonic() + timeout_s
    results = []
    first_error: Exception | None = None
    first_timeout: Exception | None = None
    for ref in refs:
        try:
            if deadline is None:
                results.append(ray.get(ref))
            else:
                results.append(
                    ray.get(ref, timeout=max(0.0, deadline - time.monotonic()))
                )
        except ray.exceptions.GetTimeoutError as error:
            if first_timeout is None:
                first_timeout = error
        except Exception as error:
            if first_error is None:
                first_error = error
    if first_timeout is not None:
        raise TimeoutError(
            "TQ checkpoint RPC wait timed out; remote writes may still be running. "
            "Retry release() before deleting the checkpoint directory or capturing again."
        ) from first_timeout
    if first_error is not None and raise_errors:
        raise first_error
    return results


def checked_metadata(metadata: dict[str, Any] | None) -> dict[str, Any]:
    """Copy the user metadata and prove it is JSON, before disk or actors are touched."""
    captured = copy.deepcopy(metadata) if metadata is not None else {}
    json.dumps(captured)
    return captured


def write_json(path: Path, obj: Any) -> None:
    """Write through a temporary file so a reader never sees half a file."""
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w") as f:
        json.dump(obj, f)
    os.replace(tmp, path)


@contextlib.contextmanager
def release_on_failure(capture: CheckpointCapture, backend: str) -> Iterator[None]:
    """Release a capture that failed part way; if that fails too, stop checkpointing."""
    try:
        yield
    except BaseException:
        try:
            capture.release()
        except Exception as error:
            raise CheckpointReleaseError(
                f"Cannot confirm release of {backend} capture {capture.token}; "
                "storage actors may still retain it, so stop checkpointing"
            ) from error
        raise


@dataclass
class RayCheckpointCapture(CheckpointCapture):
    """One captured view on the controller and on each storage actor."""

    checkpoint_dir: Path
    token: str
    controller: Any  # holds the controller bytes (see tq_controller_checkpoint)
    metadata: dict[str, Any]
    timeout_s: float
    _persist_started: bool = field(default=False, init=False, repr=False)
    _released: bool = field(default=False, init=False, repr=False)
    _persist_refs: list[Any] = field(default_factory=list, init=False, repr=False)
    _operation_lock: threading.Lock = field(
        default_factory=threading.Lock, init=False, repr=False
    )

    # ------------------------------------------------------------ backend hooks
    @abstractmethod
    def _submit_unit_persists(self) -> Iterator[Any]:
        """Start the write of every storage actor's view; yield each ref at once."""

    @abstractmethod
    def _publish(self, controller_result: Any, unit_results: list[Any]) -> None:
        """Write the files that describe the shards, before the completion marker."""

    @abstractmethod
    def _release_methods(self) -> list[Any]:
        """The storage actors' release RPCs; each takes the token."""

    # ---------------------------------------------------------------- lifecycle
    @contextlib.contextmanager
    def _operation(self) -> Iterator[float]:
        deadline = time.monotonic() + self.timeout_s
        if not self._operation_lock.acquire(timeout=self.timeout_s):
            raise TimeoutError(
                "A checkpoint persist/release operation is still running"
            )
        try:
            yield deadline
        finally:
            self._operation_lock.release()

    def _remaining(self, deadline: float) -> float:
        return max(0.0, deadline - time.monotonic())

    def persist(self, *, extra_metadata: Mapping[str, Any] | None = None) -> None:
        with self._operation() as deadline:
            if self._released:
                raise RuntimeError("Cannot persist a released checkpoint capture")
            if self._persist_started:
                raise RuntimeError(
                    "persist() is single-attempt: release the capture, discard the "
                    "checkpoint directory and capture again"
                )
            extra = dict(extra_metadata or {})
            repeated = sorted(extra.keys() & self.metadata.keys())
            if repeated:
                raise ValueError(f"extra_metadata repeats captured keys: {repeated!r}")
            metadata = {**self.metadata, **extra}
            # Fail before any write on metadata the marker could not record.
            json.dumps(metadata)
            self._persist_started = True
            refs = self._persist_refs
            try:
                refs.append(
                    self.controller.nrl_persist_snapshot.remote(
                        self.token, str(self.checkpoint_dir / "controller_state.pkl")
                    )
                )
                for ref in self._submit_unit_persists():
                    refs.append(ref)
            finally:
                # Partial submission still leaves owned writes to settle or release.
                # Unpack after this block: with no ref submitted, unpacking here
                # would raise ValueError and hide the submission error.
                values = wait_all(refs, timeout_s=self._remaining(deadline))
            controller_result, *unit_results = values
            self._publish(controller_result, unit_results)
            # The completion marker is last: it must never outlive an unfinished write.
            write_json(
                self.checkpoint_dir / "metadata.json",
                {"storage_saved": True, "user_metadata": metadata},
            )

    def release(self) -> None:
        with self._operation() as deadline:
            if self._released:
                return
            # Completed write failures were reported by persist; views can retire.
            # A wait expiry is different: those RPCs must finish before release.
            wait_all(
                self._persist_refs,
                timeout_s=self._remaining(deadline),
                raise_errors=False,
            )
            refs = []
            first_error: Exception | None = None
            for method in [
                self.controller.nrl_release_snapshot,
                *self._release_methods(),
            ]:
                try:
                    refs.append(method.remote(self.token))
                except Exception as error:  # noqa: BLE001 - re-raised below
                    first_error = first_error or error
            try:
                wait_all(refs, timeout_s=self._remaining(deadline))
            except Exception as error:  # noqa: BLE001 - re-raised below
                first_error = first_error or error
            if first_error is not None:
                raise first_error
            self._released = True
            self._persist_refs.clear()
