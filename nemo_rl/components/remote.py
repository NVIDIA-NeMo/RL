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
"""Connect the SingleController to a generator served by another job.

Set ``policy.generation.remote`` (see ``RemoteGenerationConfig``) and start the
generator with ``examples/run_component.py --role generator`` in its own job.
The controller then reserves no inference GPUs and reaches the generator only
through its ``GeneratorAPI`` client; rollouts reach it through NeMo-Gym, rollout
data through the trainer-owned TQ and weights through NCCL.
"""

from __future__ import annotations

import os
from typing import TYPE_CHECKING, Any

from nemo_rl.components.api import GeneratorAPI
from nemo_rl.components.client import ComponentClient

if TYPE_CHECKING:
    from nemo_rl.models.generation.interfaces import RemoteGenerationConfig


def remote_generation_config(config: Any) -> RemoteGenerationConfig | None:
    """The recipe's ``policy.generation.remote`` block, or None for in-process.

    Validated here as well, for a recipe that skipped it (built in code, as tests do).
    """
    remote = (config.policy.get("generation") or {}).get("remote")
    if remote is None:
        return None
    # Lazily: the components package stays free of the generation package's imports.
    from nemo_rl.models.generation.interfaces import RemoteGenerationConfig

    return RemoteGenerationConfig.model_validate(remote)


def connect_remote_generator(config: Any) -> ComponentClient[GeneratorAPI]:
    """Open the client for the recipe's remote generator and check what it serves."""
    from nemo_rl.components.http import HttpTransport

    remote = remote_generation_config(config)
    if remote is None:
        raise ValueError("The recipe has no policy.generation.remote block")
    transport = HttpTransport(
        remote.endpoint,
        role="generator",
        run_id=remote.run_id,
        timeout_s=remote.timeout_s,
        api_key=os.environ[remote.api_key_env] if remote.api_key_env else None,
    )
    client: ComponentClient[GeneratorAPI] = ComponentClient(GeneratorAPI, transport)
    info = client.info
    generation = config.policy["generation"]
    # A sparse (delta) refit sets the receivers up through the generator's API; the
    # collective one joins its weight group.
    from nemo_rl.config.constants import VLLM_SPARSE_REFIT_TRANSPORTS

    sparse = generation.get("refit_transport") in VLLM_SPARSE_REFIT_TRANSPORTS
    required = {"delta_weights" if sparse else "collective_weights"}
    if config.token_capture.enabled:
        required.add("token_capture")
    problems = []
    if info.backend != generation["backend"]:
        problems.append(
            f"serves backend {info.backend!r}, recipe expects {generation['backend']!r}"
        )
    if info.model_name != config.policy["model_name"]:
        problems.append(
            f"serves model {info.model_name!r}, recipe trains "
            f"{config.policy['model_name']!r}"
        )
    if missing := sorted(required - set(info.capabilities)):
        problems.append(f"lacks capabilities {missing}")
    if not info.openai_base_urls or not all(info.openai_base_urls):
        problems.append("exposes no OpenAI-compatible endpoints for NeMo-Gym")
    if info.world_size is None:
        problems.append("does not report its weight-update world size")
    if problems:
        client.close()
        raise ValueError(f"Generator at {remote.endpoint}: " + "; ".join(problems))
    return client
