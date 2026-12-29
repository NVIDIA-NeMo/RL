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
"""Check that clients validate calls and pass them through their transport."""

import pickle
import threading
from concurrent.futures import Future
from typing import Any, Protocol

import pytest

from nemo_rl.components.api import ComponentInfo, local_only, optional
from nemo_rl.components.client import (
    ComponentClient,
    LocalOnlyOperationError,
    LocalTransport,
    UnsupportedCapabilityError,
    UnsupportedOperationError,
    client_for,
)


class ExampleAPI(Protocol):
    def describe(self) -> ComponentInfo: ...
    def train(self, meta: Any, train_fields: tuple[str, ...] = ...) -> None: ...
    def prepare(self, **kwargs: Any) -> bool: ...
    def result(self) -> dict[str, Any]: ...
    @local_only("takes a callable")
    def add_hook(self, fn: Any) -> None: ...
    @optional("stats", fallback={})
    def stats(self) -> dict[str, Any]: ...
    @optional("capture")
    def capture(self) -> None: ...


class Backend:
    """Stands in for TQPolicy; records each call it receives."""

    def __init__(self, capabilities: tuple[str, ...] = ()) -> None:
        self.capabilities = capabilities
        self.calls: list[tuple[str, dict[str, Any]]] = []

    def describe(self) -> ComponentInfo:
        self.calls.append(("describe", {}))
        return ComponentInfo(
            backend="example", model_name="m", capabilities=self.capabilities
        )

    def train(self, meta: Any, train_fields: tuple[str, ...] = ("input_ids",)) -> None:
        self.calls.append(("train", {"meta": meta, "train_fields": train_fields}))

    def prepare(self, **kwargs: Any) -> bool:
        self.calls.append(("prepare", kwargs))
        return True

    def result(self) -> dict[str, Any]:
        thread = threading.current_thread()
        return {"thread": thread.name, "daemon": thread.daemon}

    def add_hook(self, fn: Any) -> None:
        self.calls.append(("add_hook", {"fn": fn}))

    def stats(self) -> dict[str, Any]:
        self.calls.append(("stats", {}))
        return {"tokens": 3}

    def capture(self) -> None:
        self.calls.append(("capture", {}))

    def internal(self) -> None:
        raise AssertionError("not part of ExampleAPI")


class NetworkTransport:
    """A transport that cannot carry live objects."""

    in_process = False

    def __init__(self) -> None:
        self.sent: list[tuple[str, dict[str, Any]]] = []

    def call(self, operation: str, inputs: dict[str, Any]) -> Any:
        self.sent.append((operation, inputs))
        if operation == "describe":
            return ComponentInfo(backend="remote", model_name="m")
        return None

    def submit(self, operation: str, inputs: dict[str, Any]) -> Future[Any]:
        future: Future[Any] = Future()
        future.set_result(self.call(operation, inputs))
        return future

    def close(self) -> None:
        pass


def _local_client(
    capabilities: tuple[str, ...] = (),
) -> tuple[ComponentClient[ExampleAPI], Backend]:
    backend = Backend(capabilities)
    return ComponentClient(ExampleAPI, LocalTransport(backend)), backend


def test_api_view_passes_calls_through_with_backend_defaults() -> None:
    client, backend = _local_client()
    client.api.train("meta")
    client.api.train("meta", train_fields=("tokens",))
    assert client.api.prepare(tags=["weights"]) is True
    assert backend.calls == [
        ("train", {"meta": "meta", "train_fields": ("input_ids",)}),
        ("train", {"meta": "meta", "train_fields": ("tokens",)}),
        ("prepare", {"tags": ["weights"]}),
    ]


def test_supported_capabilities_reach_the_backend() -> None:
    client, backend = _local_client(("stats", "capture"))
    assert client.api.stats() == {"tokens": 3}
    client.api.capture()
    assert backend.calls == [("describe", {}), ("stats", {}), ("capture", {})]


def test_unsupported_capabilities_use_the_declared_fallback() -> None:
    client, backend = _local_client()
    first = client.api.stats()
    assert first == {}
    first["mutated"] = True
    assert client.api.stats() == {}  # each caller gets a fresh fallback
    with pytest.raises(UnsupportedCapabilityError, match="'capture'"):
        client.api.capture()
    assert client.submit("stats").result(timeout=5) == {}
    with pytest.raises(UnsupportedCapabilityError):
        client.submit("capture").result(timeout=5)
    # describe() is read once; no optional call reached the backend.
    assert backend.calls == [("describe", {})]


def test_fallback_calls_still_check_arguments() -> None:
    client, _ = _local_client()
    with pytest.raises(TypeError):
        client.api.stats("extra")


def test_undeclared_operations_fail_loudly() -> None:
    client, _ = _local_client()
    with pytest.raises(UnsupportedOperationError):
        client.api.internal()
    with pytest.raises(UnsupportedOperationError):
        client.call("internal")
    # getattr defaults must not hide a missing operation.
    with pytest.raises(UnsupportedOperationError):
        getattr(client.api, "requires_kv_scale_sync", False)
    assert not hasattr(client.api, "__wrapped__")


def test_arguments_are_checked_before_reaching_the_backend() -> None:
    client, backend = _local_client()
    with pytest.raises(TypeError):
        client.api.train()
    with pytest.raises(TypeError):
        client.api.result("extra")
    assert backend.calls == []


def test_role_apis_must_declare_describe() -> None:
    class NoDescribe(Protocol):
        def ping(self) -> bool: ...

    with pytest.raises(TypeError, match="describe"):
        ComponentClient(NoDescribe, LocalTransport(Backend()))


def test_submit_runs_off_the_calling_thread() -> None:
    client, _ = _local_client()
    result = client.submit("result").result(timeout=5)
    assert result["thread"] == "component-result"
    # A call blocked forever must not keep the interpreter from exiting.
    assert result["daemon"] is True
    client.close()


def test_submit_delivers_a_backend_error_through_the_future() -> None:
    class Failing(Backend):
        def result(self) -> dict[str, Any]:
            raise RuntimeError("broadcast aborted")

    client = ComponentClient(ExampleAPI, LocalTransport(Failing()))
    with pytest.raises(RuntimeError, match="broadcast aborted"):
        client.submit("result").result(timeout=5)


def test_local_only_operations_need_an_in_process_transport() -> None:
    client, backend = _local_client()
    client.api.add_hook(print)
    assert backend.calls == [("add_hook", {"fn": print})]
    assert client.local() is backend

    transport = NetworkTransport()
    remote: ComponentClient[ExampleAPI] = ComponentClient(ExampleAPI, transport)
    with pytest.raises(LocalOnlyOperationError, match="takes a callable"):
        remote.api.add_hook(print)
    with pytest.raises(LocalOnlyOperationError):
        remote.local()
    remote.api.train("meta")
    assert remote.info.backend == "remote"
    assert transport.sent == [("train", {"meta": "meta"}), ("describe", {})]


def test_client_survives_pickling_with_its_backend() -> None:
    client, _ = _local_client(("stats",))
    client.submit("result").result(timeout=5)  # start the executor first
    assert client.info.supports("stats")
    restored = pickle.loads(pickle.dumps(client))
    restored.api.train("meta")
    assert restored.api.stats() == {"tokens": 3}
    # The restored client reads describe() again in its new process.
    assert restored.local().calls[-3:] == [
        ("train", {"meta": "meta", "train_fields": ("input_ids",)}),
        ("describe", {}),
        ("stats", {}),
    ]
    assert restored.submit("result").result(timeout=5)
    client.close()
    restored.close()


def test_unsupported_capability_is_a_not_implemented_error() -> None:
    # Existing handlers catch NotImplementedError from GenerationInterface defaults.
    client, _ = _local_client()
    with pytest.raises(NotImplementedError):
        client.api.capture()


def test_shims_serve_operations_a_class_predates() -> None:
    class Legacy:
        def stats(self) -> dict[str, Any]:
            return {"legacy": 1}

    def derive(target: Any) -> ComponentInfo:
        assert isinstance(target, Legacy)
        return ComponentInfo(backend="legacy", model_name="m", capabilities=("stats",))

    client = ComponentClient(
        ExampleAPI, LocalTransport(Legacy(), shims={"describe": derive})
    )
    assert client.info.backend == "legacy"
    assert client.api.stats() == {"legacy": 1}


def test_client_for_maps_an_api_view_back_to_its_client() -> None:
    client, backend = _local_client()
    assert client_for(client.api) is client
    assert client_for(backend) is None
    assert client.in_process
    assert not ComponentClient(ExampleAPI, NetworkTransport()).in_process
