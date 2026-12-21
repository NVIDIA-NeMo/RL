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

"""Coordinate disk refits across a fixed external Dynamo vLLM deployment."""

from dataclasses import dataclass
from typing import Any
from urllib.parse import urlsplit

import requests

_DISK_REFIT_ROUTES = frozenset(
    {
        "pause_generation",
        "update_weights_from_disk",
        "get_weight_version",
        "resume_generation",
    }
)


@dataclass(frozen=True)
class _Worker:
    instance_id: int
    system_url: str


class ExternalDynamoWorkers:
    """Keep rollout admission closed until every worker confirms a disk refit."""

    def __init__(
        self,
        *,
        discovery_url: str,
        namespace: str,
        model: str,
        worker_count: int,
        timeout_s: float,
    ) -> None:
        self._discovery_url = discovery_url.rstrip("/") + "/v1/rl/workers"
        self._namespace = namespace
        self._model = model
        self._worker_count = worker_count
        self._timeout_s = timeout_s
        self._workers: tuple[_Worker, ...] = ()
        self._paused = False
        self._verified_version: str | None = None
        self.active_version: str | None = None

    def _request(
        self, url: str, *, payload: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        try:
            response = requests.request(
                "GET" if payload is None else "POST",
                url,
                json=payload,
                timeout=self._timeout_s,
                allow_redirects=False,
            )
            response.raise_for_status()
            if response.status_code != 200:
                raise RuntimeError(f"Unexpected HTTP {response.status_code} from {url}")
            body = response.json()
        except requests.RequestException as error:
            raise RuntimeError(f"Dynamo request to {url} failed: {error}") from error
        if not isinstance(body, dict):
            raise RuntimeError(f"Dynamo returned a non-object response from {url}")
        return body

    def _discover(self) -> tuple[_Worker, ...]:
        body = self._request(self._discovery_url)
        workers = body.get("workers")
        if body.get("protocol_version") != 1 or not isinstance(workers, list):
            raise RuntimeError("Expected Dynamo worker discovery protocol version 1")
        found = []
        for worker in workers:
            if not isinstance(worker, dict) or worker.get("error"):
                raise RuntimeError(
                    "Dynamo did not report capabilities for every worker"
                )
            if worker.get("model") != self._model:
                continue
            if worker.get("namespace") != self._namespace:
                raise RuntimeError(
                    f"Dynamo model {self._model!r} spans multiple namespaces"
                )
            instance_id = worker.get("instance_id")
            system_url = worker.get("system_url")
            routes = worker.get("routes")
            if type(instance_id) is not int or not isinstance(system_url, str):
                raise RuntimeError(
                    "Dynamo worker did not advertise its identity and system URL"
                )
            parsed = urlsplit(system_url)
            if (
                parsed.scheme not in ("http", "https")
                or not parsed.hostname
                or parsed.username is not None
                or parsed.query
                or parsed.fragment
            ):
                raise RuntimeError(
                    "Dynamo worker advertised an invalid HTTP system URL"
                )
            if not isinstance(routes, list) or not all(
                route in routes for route in _DISK_REFIT_ROUTES
            ):
                raise RuntimeError(
                    f"Dynamo worker {instance_id} lacks the disk refit routes"
                )
            found.append(_Worker(instance_id, system_url.rstrip("/")))
        if (
            len(found) != self._worker_count
            or len({worker.instance_id for worker in found}) != self._worker_count
            or len({worker.system_url for worker in found}) != self._worker_count
        ):
            raise RuntimeError(
                f"Expected {self._worker_count} distinct Dynamo workers for "
                f"{self._model!r} in {self._namespace!r}, got {len(found)}"
            )
        return tuple(sorted(found, key=lambda worker: worker.instance_id))

    def _check_membership(self) -> None:
        if self._discover() != self._workers:
            raise RuntimeError(
                "External Dynamo worker membership changed during training"
            )

    def _call(self, worker: _Worker, route: str, **payload: Any) -> dict[str, Any]:
        body = self._request(f"{worker.system_url}/engine/{route}", payload=payload)
        if body.get("status") != "ok":
            raise RuntimeError(
                f"Dynamo {route} failed on worker {worker.instance_id}: {body.get('message', body)}"
            )
        return body

    def contains(self, instance_id: int | None) -> bool:
        """Whether the serving process belongs to the verified pool."""
        return any(worker.instance_id == instance_id for worker in self._workers)

    def connect(self) -> None:
        """Record the worker identities for the lifetime of this training run."""
        self._workers = self._discover()

    def pause(self) -> None:
        """Close rollout admission and drain every worker before changing weights."""
        self.active_version = None
        self._paused = False
        self._verified_version = None
        self._check_membership()
        for worker in self._workers:
            self._call(worker, "pause_generation", mode="wait", clear_cache=True)
        self._paused = True

    def load_checkpoint(self, path: str, *, version: str) -> None:
        """Apply and verify one immutable checkpoint while the fleet is paused."""
        if not self._paused:
            raise RuntimeError("External Dynamo workers must be paused before refit")
        self._verified_version = None
        self._check_membership()
        for worker in self._workers:
            reply = self._call(
                worker,
                "update_weights_from_disk",
                model_path=path,
                weight_version=version,
            )
            if reply.get("version") != version:
                raise RuntimeError(
                    f"Dynamo worker {worker.instance_id} did not apply {version!r}"
                )
        for worker in self._workers:
            reply = self._call(worker, "get_weight_version")
            if (
                reply.get("version") != version
                or reply.get("version_declared") is not True
            ):
                raise RuntimeError(
                    f"Dynamo worker {worker.instance_id} did not verify {version!r}"
                )
        self._verified_version = version

    def resume(self) -> None:
        """Resume serving only after a successful fleet-wide refit."""
        version = self._verified_version
        if version is None:
            raise RuntimeError("No verified external Dynamo refit to resume")
        self._verified_version = None
        self._paused = False
        self._check_membership()
        for worker in self._workers:
            self._call(worker, "resume_generation")
        self._check_membership()
        self.active_version = version
