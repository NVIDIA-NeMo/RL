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
"""Local commands and lifecycle for a single framework component."""

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class ComponentCommand:
    """One local operation and its keyword arguments."""

    operation: str
    inputs: dict[str, Any]


@dataclass(frozen=True)
class ComponentAllocation:
    """The resources assigned to this component, independent of its peers."""

    num_nodes: int
    gpus_per_node: int

    def __post_init__(self) -> None:
        if self.num_nodes < 1 or self.gpus_per_node < 1:
            raise ValueError("Component node and GPU counts must be positive")


class ComponentFacade:
    """Dispatch explicit local operations and own their resource cleanup.

    Commands can carry native tensors and loss functions inside the component's
    Ray cluster. A network transport needs its own validated wire schemas.
    """

    def __init__(
        self,
        *,
        operations: Mapping[str, Callable[..., Any]],
        metadata: Mapping[str, Any],
        cleanup: Callable[[], None],
    ) -> None:
        if {"status", "shutdown"} & operations.keys():
            raise ValueError("status and shutdown are reserved lifecycle operations")
        self._operations = dict(operations)
        self._metadata = dict(metadata)
        self._cleanup = cleanup
        self._closed = False
        self._shutdown_complete = False

    def execute(self, command: ComponentCommand) -> Any:
        """Execute an allowed operation, propagating the backend's result/error."""
        if command.operation == "status":
            return self.status(**command.inputs)
        if command.operation == "shutdown":
            return self.shutdown(**command.inputs)
        if self._closed:
            raise RuntimeError("Component is closed")
        if command.operation not in self._operations:
            raise ValueError(f"Unsupported component operation: {command.operation!r}")
        return self._operations[command.operation](**command.inputs)

    def status(self) -> dict[str, Any]:
        """Return component identity and whether it still accepts operations."""
        return {
            **self._metadata,
            "ready": not self._closed,
            "operations": sorted([*self._operations, "status", "shutdown"]),
        }

    def shutdown(self) -> None:
        """Stop accepting work and release owned resources once."""
        if self._closed:
            if not self._shutdown_complete:
                raise RuntimeError("Component cleanup previously failed")
            return
        self._closed = True
        self._cleanup()
        self._shutdown_complete = True
