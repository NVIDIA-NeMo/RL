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
Operations they do not define are shims built on what they already expose, and
call those methods in the order the controller used to:

* ``describe()``, from their configuration and the ``GENERATOR_CAPABILITIES`` /
  ``TRAINER_CAPABILITIES`` tuple each declares;
* the weight-update bracket, token-capture start and metrics of ``GeneratorAPI``;
* ``compute_logprobs`` of ``TrainerAPI``;
* the blocking collective weight operations (``join_weight_group``,
  ``send_weights``, ``receive_weights``), from their Ray-future methods.

A backend that defines an operation itself is called directly.

An object that declares no capabilities, such as a test double or the
simulator's stand-in trainer, keeps receiving every optional call, exactly as
before clients existed.
"""

from __future__ import annotations

import dataclasses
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
    sender = getattr(generation, "get_collective_sender_spec", None)
    sender = sender() if callable(sender) else None
    capabilities = _capabilities(generation, "GENERATOR_CAPABILITIES", GeneratorAPI)
    if isinstance(getattr(type(generation), "GENERATOR_CAPABILITIES", None), tuple):
        # Lazily: the components package stays free of the config package's imports.
        from nemo_rl.config.constants import VLLM_SPARSE_REFIT_TRANSPORTS

        if config.get("refit_transport") not in VLLM_SPARSE_REFIT_TRANSPORTS:
            # Delta receivers exist only when this backend's own recipe set a sparse
            # transport, so a generator serving another recipe must not claim them.
            capabilities = tuple(
                name for name in capabilities if name != "delta_weights"
            )
    return GeneratorInfo(
        backend=str(config.get("backend", type(generation).__name__)),
        model_name=str(config.get("model_name", "")),
        capabilities=capabilities,
        openai_base_urls=tuple(urls),
        world_size=reported if reported is not None else world_size,
        requires_kv_scale_sync=_fact(generation, "requires_kv_scale_sync"),
        blocks_training=_fact(generation, "blocks_training"),
        wake_carries_weight_updates=_fact(generation, "wake_carries_weight_updates"),
        collective_sender=(
            dataclasses.asdict(sender)
            if dataclasses.is_dataclass(sender) and not isinstance(sender, type)
            else None
        ),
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


def pause_for_weight_update(
    generation: Any, *, clear_cache: bool, timeout_s: float | None = None
) -> Any:
    """GeneratorAPI.pause_for_weight_update over pause_generation_for_refit."""
    return generation.pause_generation_for_refit(
        clear_cache=clear_cache, timeout_s=timeout_s
    )


def resume_after_weight_update(
    generation: Any,
    *,
    paused: bool,
    clear_cache: bool,
    read_progress: bool,
    version: int | None,
    timeout_s: float | None = None,
) -> dict[str, Any]:
    """GeneratorAPI.resume_after_weight_update over the refit lifecycle methods."""
    result: dict[str, Any] = {
        "progress": None,
        "progress_error": None,
        "resumed": False,
        "kv_cache_invalidated": None,
    }
    if paused and read_progress:
        try:
            result["progress"] = generation.captured_call_progress(timeout_s=timeout_s)
        except Exception as error:  # noqa: BLE001 - reported; batch age falls back
            result["progress_error"] = type(error).__name__
    result["resumed"] = bool(
        generation.resume_generation_after_refit(timeout_s=timeout_s)
    )
    if paused and not result["resumed"]:
        return result
    if clear_cache and not paused:
        result["kv_cache_invalidated"] = bool(generation.invalidate_kv_cache())
        if not result["kv_cache_invalidated"]:
            return result
    if version is not None:
        generation.set_rollout_weight_version(version)
    return result


def snapshot_metrics(generation: Any) -> None:
    """GeneratorAPI.snapshot_metrics over snapshot_step_metrics."""
    generation.snapshot_step_metrics()


def get_metrics(
    generation: Any, kind: str, *, keep_snapshot: bool = False
) -> dict[str, Any]:
    """GeneratorAPI.get_metrics over the per-family metric methods."""
    if kind == "step":
        return generation.get_step_metrics(keep_snapshot=keep_snapshot)
    if kind == "logger":
        return generation.drain_latest_logger_metrics()
    if kind == "prefix_counts":
        return generation.get_generation_prefix_counts()
    raise ValueError(f"Unknown generation metrics kind {kind!r}")


def start_token_capture(
    generation: Any,
    dp_cfg: Any,
    staging_partition: str,
    *,
    weight_version: int = 0,
    **options: Any,
) -> Any:
    """GeneratorAPI.start_token_capture over setup_token_capture.

    ``dp_cfg`` arrives in its JSON form, also in-process, so every backend gets a
    typed DataPlaneConfig however the controller reached it.
    """
    # Deferred: the data-plane package imports torch, which this package keeps out.
    from pydantic import TypeAdapter

    from nemo_rl.data_plane.interfaces import DataPlaneConfig

    media_columns = generation.setup_token_capture(
        dp_cfg=TypeAdapter(DataPlaneConfig).validate_python(dp_cfg),
        staging_partition=staging_partition,
        **options,
    )
    generation.set_rollout_weight_version(weight_version)
    return media_columns


def compute_logprobs(
    trainer: Any,
    meta: Any,
    *,
    reference: bool = False,
    micro_batch_size: int | None = None,
) -> None:
    """TrainerAPI.compute_logprobs over the policy and reference logprob methods."""
    method = (
        trainer.get_reference_policy_logprobs_from_meta
        if reference
        else trainer.get_logprobs_from_meta
    )
    if micro_batch_size is None:
        method(meta)
    else:
        method(meta, micro_batch_size=micro_batch_size)


def generator_shims() -> dict[str, Callable[..., Any]]:
    """Operations derived for ``GenerationInterface`` backends, by name."""
    # Weight transport code is loaded only when a backend client is built.
    from nemo_rl.weight_sync import collective_weight_synchronizer as collective

    return {
        "describe": describe_generation,
        "pause_for_weight_update": pause_for_weight_update,
        "resume_after_weight_update": resume_after_weight_update,
        "snapshot_metrics": snapshot_metrics,
        "get_metrics": get_metrics,
        "start_token_capture": start_token_capture,
        "join_weight_group": collective.join_generation_group,
        "receive_weights": collective.receive_collective_weights,
    }


def trainer_shims() -> dict[str, Callable[..., Any]]:
    """Operations derived for ``TQPolicy``-style trainers, by name."""
    from nemo_rl.weight_sync import collective_weight_synchronizer as collective

    return {
        "describe": describe_trainer,
        "compute_logprobs": compute_logprobs,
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
