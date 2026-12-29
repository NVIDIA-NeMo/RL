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
data through the trainer-owned TQ and weights through NCCL or a delta transport.

``remote.generators`` lists several such generators, each in its own job; the
controller then drives them through one group client
(:mod:`nemo_rl.components.group`).
"""

from __future__ import annotations

import os
import time
from typing import TYPE_CHECKING, Any, cast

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
    """Open the client for the recipe's remote generator(s) and check what they serve.

    Several generators are checked one by one, then joined into one group
    client; their OpenAI endpoints must all differ.
    """
    remote = remote_generation_config(config)
    if remote is None:
        raise ValueError("The recipe has no policy.generation.remote block")
    entries = remote.targets()
    members: list[ComponentClient[GeneratorAPI]] = []
    try:
        for entry in entries:
            members.append(_connect_one(config, entry))
        if len(members) == 1:
            return members[0]
        from nemo_rl.components.group import generator_group

        urls = [url for member in members for url in member.info.openai_base_urls]
        if len(set(urls)) != len(urls):
            raise ValueError(f"Generators share an OpenAI endpoint: {urls}")
        group = generator_group(
            members, labels=[f"generator at {entry.endpoint}" for entry in entries]
        )
        group.info  # Shared facts must agree before anything starts.
        return group
    except BaseException:
        for member in members:
            member.close()
        raise


def _open_transport(
    remote: RemoteGenerationConfig,
    *,
    sleep: Any = time.sleep,
    clock: Any = time.monotonic,
) -> Any:
    """Bind to the generator host, waiting up to ``wait_for_ready_s`` for it to answer.

    A host still starting refuses connections (or answers 5xx); those are retried.
    A host that answers but serves something else, or refuses the token, is not.
    """
    import httpx

    from nemo_rl.components.http import HttpTransport

    # One generator's block (RemoteGenerationConfig.targets), so it names an endpoint.
    endpoint = cast(str, remote.endpoint)
    wait_s = remote.wait_for_ready_s
    deadline = clock() + wait_s
    announced = None
    while True:
        try:
            return HttpTransport(
                endpoint,
                role="generator",
                run_id=remote.run_id,
                timeout_s=remote.timeout_s,
                api_key=os.environ[remote.api_key_env] if remote.api_key_env else None,
            )
        except httpx.UnsupportedProtocol:
            # An endpoint without http:// never starts answering; fail at once.
            raise
        except (httpx.TransportError, httpx.HTTPStatusError) as error:
            retryable = not isinstance(error, httpx.HTTPStatusError) or (
                error.response.status_code >= 500
            )
            if not retryable or clock() >= deadline:
                raise
            if announced is None or clock() - announced >= 30:
                announced = clock()
                print(
                    f"Waiting for the generator at {endpoint} "
                    f"({type(error).__name__}); up to {wait_s:.0f}s in total",
                    flush=True,
                )
            sleep(2.0)


def _connect_one(
    config: Any, remote: RemoteGenerationConfig
) -> ComponentClient[GeneratorAPI]:
    transport = _open_transport(remote)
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
