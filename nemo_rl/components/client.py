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
"""A thin client that carries role-API calls over a swappable transport.

The client validates the operation name and arguments against the role API,
then hands ``(operation, inputs)`` to its transport. It never retries and
holds no backend logic.
"""

from __future__ import annotations

import copy
import threading
from collections.abc import Callable, Mapping
from concurrent.futures import Future
from functools import partial
from typing import Any, Generic, Protocol, TypeVar, cast

from nemo_rl.components.api import RAISE, ApiOperation, api_operations

API = TypeVar("API")


class UnsupportedOperationError(TypeError):
    """The role API does not declare the requested operation.

    Deliberately not an ``AttributeError``: ``getattr(client.api, name, default)``
    must fail loudly instead of silently falling back for an undeclared name.
    """


class LocalOnlyOperationError(RuntimeError):
    """A local-only operation was invoked through a network transport."""


class UnsupportedCapabilityError(NotImplementedError):
    """The backend does not implement an optional operation that has no fallback.

    A ``NotImplementedError``, as the ``GenerationInterface`` defaults raise, so
    existing handlers treat an unsupported operation the same way.
    """


class Transport(Protocol):
    """Moves one named operation and its keyword inputs to a component."""

    @property
    def in_process(self) -> bool:
        """Whether calls run in the caller's process, so live objects may pass."""
        ...

    def call(self, operation: str, inputs: dict[str, Any]) -> Any:
        """Run the operation and return its result or raise its error."""
        ...

    def submit(self, operation: str, inputs: dict[str, Any]) -> Future[Any]:
        """Start the operation and return a future for its result."""
        ...

    def close(self) -> None:
        """Release transport resources; the component keeps running."""
        ...


class LocalTransport:
    """Pass calls straight through to a backend object in this process.

    The backend object is the one the controller held before clients existed
    (for example ``TQPolicy``), which in turn reaches its workers through Ray.
    """

    in_process = True

    def __init__(
        self,
        target: Any,
        *,
        shims: Mapping[str, Callable[..., Any]] | None = None,
    ) -> None:
        """Wrap ``target``.

        Args:
            target: The in-process backend object.
            shims: Operations implemented on behalf of a backend class that
                predates them, called as ``shim(target, **inputs)``. Every other
                operation calls the backend's own method.
        """
        self.target = target
        self._shims = dict(shims or {})

    def call(self, operation: str, inputs: dict[str, Any]) -> Any:
        shim = self._shims.get(operation)
        if shim is not None:
            return shim(self.target, **inputs)
        return getattr(self.target, operation)(**inputs)

    def submit(self, operation: str, inputs: dict[str, Any]) -> Future[Any]:
        """Run the operation on its own daemon thread.

        Daemon, not a pool worker: Python joins pool threads at exit, so a call
        blocked forever (a weight broadcast whose other side died, with no refit
        deadline) would keep the driver from exiting after it reported the error.
        """
        future: Future[Any] = Future()

        def run() -> None:
            try:
                future.set_result(self.call(operation, inputs))
            except BaseException as error:  # noqa: BLE001 - goes to the future
                future.set_exception(error)

        threading.Thread(target=run, name=f"component-{operation}", daemon=True).start()
        return future

    def close(self) -> None:
        """Nothing to release: each call runs on its own short-lived thread."""


class ComponentClient(Generic[API]):
    """Invoke one role API on one component through a transport.

    ``client.api`` is a typed view whose methods mirror the role API, so
    controller code reads ``trainer.api.finish_train_step()`` regardless of
    where the trainer runs.
    """

    def __init__(self, api: type[API], transport: Transport) -> None:
        self._api_type = api
        self._operations = api_operations(api)
        if "describe" not in self._operations:
            raise TypeError(f"{api.__name__} must declare describe()")
        self._transport = transport
        self._info: Any = None
        self.api = cast(API, _ApiView(self))

    def __getstate__(self) -> dict[str, Any]:
        # Ships into the SingleController actor; derived state is rebuilt there.
        return {"api": self._api_type, "transport": self._transport}

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.__init__(state["api"], state["transport"])

    @property
    def operations(self) -> Mapping[str, ApiOperation]:
        """The operations this client accepts."""
        return self._operations

    @property
    def in_process(self) -> bool:
        """Whether the backend object lives in this process (see :meth:`local`)."""
        return isinstance(self._transport, LocalTransport)

    @property
    def info(self) -> Any:
        """The component's ``describe()`` result, read once and cached."""
        if self._info is None:
            self._info = self._transport.call("describe", {})
        return self._info

    def call(self, operation: str, /, *args: Any, **kwargs: Any) -> Any:
        """Run an operation and wait for its result."""
        spec, inputs = self._prepare(operation, args, kwargs)
        if not self._implemented(spec):
            return self._fallback(spec)
        return self._transport.call(operation, inputs)

    def submit(self, operation: str, /, *args: Any, **kwargs: Any) -> Future[Any]:
        """Start an operation; await the returned future for its result."""
        spec, inputs = self._prepare(operation, args, kwargs)
        if not self._implemented(spec):
            future: Future[Any] = Future()
            try:
                future.set_result(self._fallback(spec))
            except UnsupportedCapabilityError as error:
                future.set_exception(error)
            return future
        return self._transport.submit(operation, inputs)

    def local(self) -> Any:
        """Return the in-process backend object for features not yet in the API.

        Callers use this only for deployments that keep the component in the
        controller's process; it raises for any network transport.
        """
        if not isinstance(self._transport, LocalTransport):
            raise LocalOnlyOperationError(
                f"{self._api_type.__name__} backend is not in this process"
            )
        return self._transport.target

    def close(self) -> None:
        """Release the client's transport; the component keeps running."""
        self._transport.close()

    def _prepare(
        self, operation: str, args: tuple[Any, ...], kwargs: dict[str, Any]
    ) -> tuple[ApiOperation, dict[str, Any]]:
        spec = self._operations.get(operation)
        if spec is None:
            raise UnsupportedOperationError(
                f"{self._api_type.__name__} has no operation {operation!r}"
            )
        if spec.local_only is not None and not self._transport.in_process:
            raise LocalOnlyOperationError(
                f"{self._api_type.__name__}.{operation} is local-only: {spec.local_only}"
            )
        return spec, spec.bind(args, kwargs)

    def _implemented(self, spec: ApiOperation) -> bool:
        return spec.capability is None or self.info.supports(spec.capability)

    def _fallback(self, spec: ApiOperation) -> Any:
        if spec.fallback is RAISE:
            raise UnsupportedCapabilityError(
                f"{self.info.backend} {self._api_type.__name__} lacks capability "
                f"{spec.capability!r} required by {spec.name}"
            )
        # A fresh copy, so callers cannot mutate the declared fallback.
        return copy.deepcopy(spec.fallback)


class _ApiView:
    """Attribute-style access to a client's operations."""

    def __init__(self, client: ComponentClient[Any]) -> None:
        self._client = client

    def __getattr__(self, name: str) -> Any:
        if name.startswith("_"):
            # Keep Python's protocols (pickle, copy, hasattr on dunders) intact.
            raise AttributeError(name)
        if name not in self._client.operations:
            raise UnsupportedOperationError(
                f"{self._client._api_type.__name__} has no operation {name!r}"
            )
        return partial(self._client.call, name)


def client_for(view: Any) -> ComponentClient[Any] | None:
    """Return the client behind ``client.api``, or None for any other object."""
    return view._client if isinstance(view, _ApiView) else None
