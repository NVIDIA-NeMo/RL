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
from typing import Any

from nemo_rl.components.api import GeneratorAPI
from nemo_rl.components.client import ComponentClient

DEFAULT_TIMEOUT_S = 600.0


def remote_generation_config(config: Any) -> dict[str, Any] | None:
    """The recipe's ``policy.generation.remote`` block, or None for in-process."""
    return (config.policy.get("generation") or {}).get("remote")


def validate_remote_generation(config: Any) -> None:
    """Reject, before any GPU is reserved, what a remote generator cannot do yet.

    Each rejected feature still needs the generator object in the controller's
    process (or is untested across jobs).
    """
    if remote_generation_config(config) is None:
        return
    # Lazily: the components package stays free of the config package's imports.
    from nemo_rl.config.constants import VLLM_SPARSE_REFIT_TRANSPORTS

    generation = config.policy["generation"]
    vllm_cfg = generation.get("vllm_cfg") or {}
    unsupported = {
        "generation.colocated.enabled": generation["colocated"]["enabled"],
        "refit_transport other than collective or sparse delta": generation.get(
            "refit_transport"
        )
        not in (None, *VLLM_SPARSE_REFIT_TRANSPORTS),
        "async_rl.generation_fleet_health": (
            config.async_rl.generation_fleet_health.enabled
        ),
        "async_rl.refit_actor": config.async_rl.refit_actor.enabled,
        "checkpointing": config.checkpointing.enabled,
        "rollout snapshots": (
            config.rollout_checkpointing.snapshot_attempt_interval_s is not None
        ),
        "rollouts without NeMo-Gym": not config.env.get("should_use_nemo_gym"),
        "token capture with a data plane other than simple TQ": (
            config.token_capture.enabled and config.data_plane["backend"] != "simple"
        ),
        "VLM generation": bool(config.policy.get("is_vlm")),
        "PPO": config.ppo is not None,
        "on-policy distillation": config.on_policy_distillation is not None,
        "a key-protected generation HTTP server": bool(
            vllm_cfg.get("http_server_api_key_required")
        ),
    }
    rejected = [name for name, present in unsupported.items() if present]
    if rejected:
        raise ValueError(
            "policy.generation.remote does not support yet: " + ", ".join(rejected)
        )


def remote_generator_endpoints(remote: dict[str, Any]) -> list[dict[str, Any]]:
    """Each generator of a ``remote`` block, with the block's shared settings.

    A block names either one ``endpoint`` or a ``generators`` list whose entries
    may override ``run_id``, ``timeout_s`` and ``api_key_env``.
    """
    shared = {key: value for key, value in remote.items() if key != "generators"}
    if "generators" not in remote:
        return [shared]
    if "endpoint" in remote:
        raise ValueError(
            "policy.generation.remote takes either endpoint or generators, not both"
        )
    generators = [{**shared, **entry} for entry in remote["generators"]]
    if not generators:
        raise ValueError("policy.generation.remote.generators is empty")
    endpoints = [entry["endpoint"].rstrip("/") for entry in generators]
    if len(set(endpoints)) != len(endpoints):
        raise ValueError(
            f"policy.generation.remote.generators repeats an endpoint: {endpoints}"
        )
    return generators


def connect_remote_generator(config: Any) -> ComponentClient[GeneratorAPI]:
    """Open the client for the recipe's remote generator(s) and check what they serve.

    Several generators are checked one by one, then joined into one group
    client; their OpenAI endpoints must all differ.
    """
    remote = remote_generation_config(config)
    if remote is None:
        raise ValueError("The recipe has no policy.generation.remote block")
    entries = remote_generator_endpoints(remote)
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
            members, labels=[f"generator at {entry['endpoint']}" for entry in entries]
        )
        group.info  # Shared facts must agree before anything starts.
        return group
    except BaseException:
        for member in members:
            member.close()
        raise


def _open_transport(
    remote: dict[str, Any], *, sleep: Any = time.sleep, clock: Any = time.monotonic
) -> Any:
    """Bind to the generator host, waiting up to ``wait_for_ready_s`` for it to answer.

    A host still starting refuses connections (or answers 5xx); those are retried.
    A host that answers but serves something else, or refuses the token, is not.
    """
    import httpx

    from nemo_rl.components.http import HttpTransport

    api_key_env = remote.get("api_key_env")
    wait_s = float(remote.get("wait_for_ready_s", 0.0))
    deadline = clock() + wait_s
    announced = None
    while True:
        try:
            return HttpTransport(
                remote["endpoint"],
                role="generator",
                run_id=remote["run_id"],
                timeout_s=float(remote.get("timeout_s", DEFAULT_TIMEOUT_S)),
                api_key=os.environ[api_key_env] if api_key_env else None,
            )
        except (httpx.TransportError, httpx.HTTPStatusError) as error:
            retryable = not isinstance(error, httpx.HTTPStatusError) or (
                error.response.status_code >= 500
            )
            if not retryable or clock() >= deadline:
                raise
            if announced is None or clock() - announced >= 30:
                announced = clock()
                print(
                    f"Waiting for the generator at {remote['endpoint']} "
                    f"({type(error).__name__}); up to {wait_s:.0f}s in total",
                    flush=True,
                )
            sleep(2.0)


def _connect_one(config: Any, remote: dict[str, Any]) -> ComponentClient[GeneratorAPI]:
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
        raise ValueError(f"Generator at {remote['endpoint']}: " + "; ".join(problems))
    return client
