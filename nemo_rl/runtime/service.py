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
"""A component-owned Ray service and its cluster-local client."""

from typing import Any

import ray

from nemo_rl.algorithms.single_controller_utils.config import MasterConfig
from nemo_rl.runtime.component import ComponentAllocation, ComponentCommand
from nemo_rl.runtime.hosts import build_component


@ray.remote(num_cpus=1, num_gpus=0, max_restarts=0, max_task_retries=0)
class ComponentActor:  # pragma: no cover
    """Construct and execute one backend in its own driver interpreter."""

    def __init__(
        self, role: str, config: MasterConfig, allocation: ComponentAllocation
    ) -> None:
        self._facade = build_component(role, config, allocation)

    def execute(self, command: ComponentCommand) -> Any:
        """Run one local operation at a time."""
        return self._facade.execute(command)


class RayComponentClient:
    """Call a named component actor in the caller's current Ray cluster."""

    def __init__(self, actor: Any) -> None:
        self._actor = actor

    @classmethod
    def connect(cls, *, name: str, namespace: str) -> "RayComponentClient":
        """Attach to an existing local service without constructing a backend."""
        return cls(ray.get_actor(name, namespace=namespace))

    def call(self, command: ComponentCommand, *, timeout_s: float | None = None) -> Any:
        """Return the backend result, propagating remote failures and timeouts."""
        return ray.get(self.submit(command), timeout=timeout_s)

    def submit(self, command: ComponentCommand) -> ray.ObjectRef:
        """Submit a local call; its ObjectRef stays in this Ray cluster."""
        return self._actor.execute.remote(command)
