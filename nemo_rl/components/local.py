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
"""In-process clients for the existing trainer and generation classes.

``TQPolicy`` and the ``GenerationInterface`` backends predate the role APIs.
They implement most operations under the API's names; the rest are shims built
on what those classes already expose:

* ``describe()``, from their configuration and the ``GENERATOR_CAPABILITIES`` /
  ``TRAINER_CAPABILITIES`` tuple each declares;
* the blocking collective weight operations (``join_weight_group``,
  ``send_weights``, ``receive_weights``), from their Ray-future methods.

A backend that defines an operation itself is called directly.

An object that declares no capabilities, such as a test double or the
simulator's stand-in trainer, keeps receiving every optional call, exactly as
before clients existed.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from functools import partial
from typing import Any

from nemo_rl.components.api import (
    GeneratorAPI,
    GeneratorInfo,
    TrainerAPI,
    TrainerInfo,
    api_capabilities,
)
from nemo_rl.components.client import ComponentClient, LocalTransport, client_for


def _capabilities(backend: Any, attribute: str, api: type) -> tuple[str, ...]:
    # GenerationInterface makes GENERATOR_CAPABILITIES abstract, so every generation backend
    # declares it. Only objects outside those class trees (test doubles, NoOpTrainer) reach
    # the fallback.
    declared = getattr(type(backend), attribute, None)
    if isinstance(declared, tuple):
        return declared
    return tuple(api_capabilities(api))


def _fact(backend: Any, name: str) -> bool:
    # Methods on the generation classes, properties on some; absent means False.
    value = getattr(backend, name, False)
    return bool(value() if callable(value) else value)


def _config(backend: Any) -> Mapping[str, Any]:
    config = getattr(backend, "cfg", None)
    return config if isinstance(config, Mapping) else {}


def describe_generation(
    generation: Any, *, world_size: int | None = None
) -> GeneratorInfo:
    """Derive ``describe()`` for a ``GenerationInterface`` backend.

    Args:
        generation: The backend object.
        world_size: Ranks in a weight update, for backends that do not report it
            (vLLM leaves it to the size of the cluster it was built on).
    """
    config = _config(generation)
    urls = getattr(generation, "client_base_urls", None)
    if urls is None:
        urls = getattr(generation, "dp_openai_server_base_urls", None) or []
    reported = getattr(generation, "get_inference_world_size", None)
    reported = reported() if callable(reported) else None
    return GeneratorInfo(
        backend=str(config.get("backend", type(generation).__name__)),
        model_name=str(config.get("model_name", "")),
        capabilities=_capabilities(generation, "GENERATOR_CAPABILITIES", GeneratorAPI),
        openai_base_urls=tuple(urls),
        world_size=reported if reported is not None else world_size,
        requires_kv_scale_sync=_fact(generation, "requires_kv_scale_sync"),
        blocks_training=_fact(generation, "blocks_training"),
        wake_carries_weight_updates=_fact(generation, "wake_carries_weight_updates"),
    )


def describe_trainer(trainer: Any) -> TrainerInfo:
    """Derive ``describe()`` for a ``TQPolicy``-style trainer."""
    config = _config(trainer)
    if (config.get("megatron_cfg") or {}).get("enabled"):
        backend = "megatron"
    elif (config.get("automodel_cfg") or {}).get("enabled"):
        backend = "automodel"
    else:
        backend = type(trainer).__name__
    return TrainerInfo(
        backend=backend,
        model_name=str(config.get("model_name", "")),
        capabilities=_capabilities(trainer, "TRAINER_CAPABILITIES", TrainerAPI),
    )


def generator_shims() -> dict[str, Callable[..., Any]]:
    """Operations derived for ``GenerationInterface`` backends, by name."""
    # Weight transport code is loaded only when a backend client is built.
    from nemo_rl.weight_sync import collective_weight_synchronizer as collective

    return {
        "describe": describe_generation,
        "join_weight_group": collective.join_generation_group,
        "receive_weights": collective.receive_collective_weights,
    }


def trainer_shims() -> dict[str, Callable[..., Any]]:
    """Operations derived for ``TQPolicy``-style trainers, by name."""
    from nemo_rl.weight_sync import collective_weight_synchronizer as collective

    return {
        "describe": describe_trainer,
        "join_weight_group": collective.join_trainer_group,
        "send_weights": collective.send_collective_weights,
    }


def _missing(backend: Any, shims: dict[str, Callable[..., Any]]) -> dict[str, Any]:
    # Only operations the backend's class does not define itself.
    return {
        name: shim
        for name, shim in shims.items()
        if not callable(getattr(type(backend), name, None))
    }


def local_generator(
    generation: Any, *, world_size: int | None = None
) -> ComponentClient[GeneratorAPI]:
    """Wrap an in-process generation backend in a ``GeneratorAPI`` client.

    Args:
        generation: The backend object.
        world_size: Reported by ``describe()`` when the backend itself does not.
    """
    shims = generator_shims()
    if world_size is not None:
        shims["describe"] = partial(describe_generation, world_size=world_size)
    shims = _missing(generation, shims)
    return ComponentClient(GeneratorAPI, LocalTransport(generation, shims=shims))


def local_trainer(trainer: Any) -> ComponentClient[TrainerAPI]:
    """Wrap an in-process trainer in a ``TrainerAPI`` client."""
    shims = _missing(trainer, trainer_shims())
    return ComponentClient(TrainerAPI, LocalTransport(trainer, shims=shims))


def generator_client(handle: Any) -> ComponentClient[GeneratorAPI]:
    """A ``GeneratorAPI`` client for a backend object, an API view or a client."""
    if isinstance(handle, ComponentClient):
        return handle
    return client_for(handle) or local_generator(handle)


def trainer_client(handle: Any) -> ComponentClient[TrainerAPI]:
    """A ``TrainerAPI`` client for a backend object, an API view or a client."""
    if isinstance(handle, ComponentClient):
        return handle
    return client_for(handle) or local_trainer(handle)


def generator_api(handle: Any) -> Any:
    """The controller's ``GeneratorAPI`` view of a backend or an existing client."""
    return None if handle is None else generator_client(handle).api


def trainer_api(handle: Any) -> Any:
    """The controller's ``TrainerAPI`` view of a backend or an existing client."""
    return None if handle is None else trainer_client(handle).api


def generator_info(generator: Any) -> GeneratorInfo:
    """``describe()`` of a ``GeneratorAPI`` view, or of a bare backend object."""
    client = client_for(generator)
    return client.info if client is not None else describe_generation(generator)


def local_backend(handle: Any, *, required: bool = True) -> Any:
    """The in-process object behind an API view, for features not yet in the API.

    A bare object (not behind a client) is returned unchanged. For a component
    in another process this raises, or returns None when ``required`` is False.
    """
    client = client_for(handle)
    if client is None:
        return handle
    if not required and not client.in_process:
        return None
    return client.local()
