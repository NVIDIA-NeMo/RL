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
"""The operations the SingleController may invoke on each component role.

``TrainerAPI`` and ``GeneratorAPI`` list every operation the controller calls,
under the names ``TQPolicy`` and ``GenerationInterface`` already use.

* **Core** operations must be implemented by every backend of the role.
* **Optional** operations belong to a named capability. A backend lists the
  capabilities it supports in ``describe()``; for one it does not support, the
  client returns the operation's declared fallback, or raises
  :class:`~nemo_rl.components.client.UnsupportedCapabilityError` when the
  operation has no meaningful fallback.
* **Local-only** operations still pass live Python objects (loss functions,
  callables, Ray handles, tensors) and work only through an in-process client.
"""

from __future__ import annotations

import inspect
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Literal, Protocol, TypeVar

if TYPE_CHECKING:
    from nemo_rl.data_plane.interfaces import KVBatchMeta

Role = Literal["trainer", "generator"]

_F = TypeVar("_F", bound=Callable[..., Any])
_LOCAL_ONLY_ATTR = "__nemo_rl_local_only__"
_OPTIONAL_ATTR = "__nemo_rl_optional__"


class _Raise:
    def __repr__(self) -> str:
        return "RAISE"


# Fallback marker: an unsupported call raises instead of returning a value.
RAISE: Any = _Raise()


def local_only(reason: str) -> Callable[[_F], _F]:
    """Mark an API operation that only an in-process client can carry."""

    def mark(function: _F) -> _F:
        setattr(function, _LOCAL_ONLY_ATTR, reason)
        return function

    return mark


def optional(capability: str, *, fallback: Any = RAISE) -> Callable[[_F], _F]:
    """Mark an API operation that only backends with ``capability`` implement.

    Args:
        capability: Name a backend lists in ``describe().capabilities``.
        fallback: Result the client returns, without calling the backend, when
            the backend lacks the capability; ``RAISE`` makes that call an error.
    """

    def mark(function: _F) -> _F:
        setattr(function, _OPTIONAL_ATTR, (capability, fallback))
        return function

    return mark


@dataclass(frozen=True)
class ApiOperation:
    """One callable operation of a role API."""

    name: str
    signature: inspect.Signature
    # Why the operation cannot cross a network boundary yet; None when it can.
    local_only: str | None
    # Capability a backend must declare to implement it; None for core operations.
    capability: str | None
    fallback: Any

    def bind(self, args: tuple[Any, ...], kwargs: dict[str, Any]) -> dict[str, Any]:
        """Name the caller's arguments; defaults stay with the implementation."""
        bound = self.signature.bind(*args, **kwargs)
        inputs: dict[str, Any] = {}
        for name, value in bound.arguments.items():
            if self.signature.parameters[name].kind is inspect.Parameter.VAR_KEYWORD:
                inputs.update(value)
            else:
                inputs[name] = value
        return inputs


def api_operations(api: type) -> Mapping[str, ApiOperation]:
    """Return the public operations a role API declares, keyed by name."""
    operations: dict[str, ApiOperation] = {}
    for name, member in vars(api).items():
        if name.startswith("_") or not inspect.isfunction(member):
            continue
        signature = inspect.signature(member)
        parameters = list(signature.parameters.values())[1:]  # drop self
        if any(p.kind is inspect.Parameter.VAR_POSITIONAL for p in parameters):
            # Positional varargs have no names to carry across a transport.
            raise TypeError(f"{api.__name__}.{name} must not declare *args")
        capability, fallback = getattr(member, _OPTIONAL_ATTR, (None, RAISE))
        operations[name] = ApiOperation(
            name=name,
            signature=signature.replace(parameters=parameters),
            local_only=getattr(member, _LOCAL_ONLY_ATTR, None),
            capability=capability,
            fallback=fallback,
        )
    return MappingProxyType(operations)


def api_capabilities(api: type) -> Mapping[str, frozenset[str]]:
    """Return each optional capability of a role API with its operations."""
    capabilities: dict[str, set[str]] = {}
    for name, op in api_operations(api).items():
        if op.capability is not None:
            capabilities.setdefault(op.capability, set()).add(name)
    return MappingProxyType({k: frozenset(v) for k, v in capabilities.items()})


@dataclass(frozen=True)
class ComponentInfo:
    """What every component reports about itself; plain JSON values only."""

    backend: str
    model_name: str
    # Optional capabilities of the role API this backend implements.
    capabilities: tuple[str, ...] = ()

    def supports(self, capability: str) -> bool:
        """Whether the backend implements an optional capability."""
        return capability in self.capabilities


@dataclass(frozen=True)
class GeneratorInfo(ComponentInfo):
    """What a generator reports about itself."""

    tokenizer_name: str | None = None
    # OpenAI-compatible base URL per serving engine; NeMo-Gym sends rollouts here.
    # None for an engine that does not expose an HTTP server.
    openai_base_urls: tuple[str | None, ...] = ()
    # Generation ranks that take part in a weight update; None if not reported.
    world_size: int | None = None
    # The trainer computes FP8 KV-cache scales and sends them with each update.
    requires_kv_scale_sync: bool = False
    # Generation and training share GPUs, so they cannot run at the same time.
    blocks_training: bool = False
    # Waking the generator for rollouts also applies pending weight updates.
    wake_carries_weight_updates: bool = False


@dataclass(frozen=True)
class TrainerInfo(ComponentInfo):
    """What a trainer reports about itself."""

    # Training ranks that take part in a weight update; None if not reported.
    world_size: int | None = None


class GeneratorAPI(Protocol):
    """Operations the SingleController invokes on a generation backend.

    Core: ``describe``, ``prepare_for_generation``, ``finish_generation``,
    ``invalidate_kv_cache`` and ``shutdown``. Everything else is optional.
    """

    def describe(self) -> GeneratorInfo: ...

    def prepare_for_generation(self) -> bool:
        """Make the engines ready to serve; dedicated engines may already be."""
        ...

    def finish_generation(self) -> bool:
        """End a generation phase, releasing shared resources if any."""
        ...

    def invalidate_kv_cache(self) -> bool:
        """Return True only if stale KV state can no longer be reused."""
        ...

    def shutdown(self) -> bool: ...

    @optional("token_capture")
    def setup_token_capture(
        self,
        dp_cfg: dict[str, Any],
        staging_partition: str,
        *,
        capture_media: bool = ...,
        media_family: str | None = ...,
        top_logprobs: int = ...,
        generation_prefix_cuts_enabled: bool = ...,
        generation_cut_control_token: str | None = ...,
        generation_cut_control_timeout_s: float | None = ...,
        prefix_write_max_rows: int,
        prefix_write_max_tokens: int,
        prefix_writers: int,
        prefix_read_max_rows: int,
        invalidate_rewritten_history: bool = ...,
    ) -> Any:
        """Write each served call's tokens and logprobs into the trainer's data plane."""
        ...

    @optional("token_capture")
    def set_rollout_weight_version(self, version: int) -> None:
        """Stamp subsequently captured calls with the served weight version."""
        ...

    @optional("capture_progress", fallback=[])
    def captured_call_progress(
        self, *, timeout_s: float | None = ...
    ) -> list[dict[str, Any]]:
        """Report tokens each running captured call generated per weight version."""
        ...

    @optional("prefix_cuts")
    def get_generation_prefix_counts(self) -> dict[str, int]: ...

    @optional("refit_pause", fallback=False)
    def pause_generation_for_refit(
        self, *, clear_cache: bool, timeout_s: float | None = ...
    ) -> bool:
        """Hold in-flight requests during a weight update; False if not paused."""
        ...

    @optional("refit_pause", fallback=False)
    def resume_generation_after_refit(
        self, *, timeout_s: float | None = ...
    ) -> bool: ...

    @optional("step_metrics", fallback=None)
    def snapshot_step_metrics(self) -> None: ...

    @optional("step_metrics", fallback={})
    def get_step_metrics(self, *, keep_snapshot: bool = ...) -> dict[str, float]: ...

    @optional("logger_metrics", fallback={})
    def drain_latest_logger_metrics(self) -> dict[str, Any]: ...

    @optional("fleet_health")
    @local_only("returns a Ray ObjectRef")
    def shard_liveness_ref(self, shard_idx: int) -> Any:
        """Probe whether one serving shard is alive."""
        ...

    # Receiver half of a collective (NCCL broadcast) weight update. The trainer's
    # send_weights and this receive_weights run concurrently; neither side calls
    # the other.
    @optional("collective_weights")
    def get_collective_sender_spec(self) -> Any:
        """Packing the trainer must use when broadcasting to this generator."""
        ...

    @optional("collective_weights")
    def prepare_refit_info(
        self, state_dict_info: dict[str, Any] | None
    ) -> list[str] | None:
        """Install the trainer's tensor layout; return names to pre-quantize."""
        ...

    @optional("collective_weights")
    def join_weight_group(
        self, ip: str, port: int, world_size: int, *, train_world_size: int
    ) -> bool:
        """Join the trainer's weight-update communicator after its ranks."""
        ...

    @optional("collective_weights")
    def receive_weights(self, *, refit_timeout_s: float | None = ...) -> bool:
        """Receive one full weight broadcast; True when every rank applied it."""
        ...


class TrainerAPI(Protocol):
    """Operations the SingleController invokes on a policy trainer.

    Optional: ``collective_weights`` (sender half of an NCCL weight update),
    ``memory_phases`` (moving state on and off the GPU when the trainer shares
    devices) and ``fp8_kv_scales``. Everything else is core.
    """

    def describe(self) -> TrainerInfo: ...

    def shutdown(self) -> bool: ...

    # One optimizer step over data-plane rows addressed by metadata.
    @local_only("loss_fn is a live object; a network trainer needs a loss config")
    def begin_train_step(
        self, loss_fn: Any, gbs: int | None = ..., mbs: int | None = ...
    ) -> None: ...
    def train_microbatches_from_meta(
        self, meta: KVBatchMeta, train_fields: tuple[str, ...] = ...
    ) -> None: ...
    def finish_train_step(self) -> dict[str, Any]: ...
    def abort_train_step(self) -> None: ...
    @local_only("loss_fn is a live object; a network trainer needs a loss config")
    def warmup_first_pass(
        self,
        loss_fn: Any,
        *,
        train_fields: tuple[str, ...],
        run_logprobs: bool,
        seqlens: list[int] | None,
    ) -> dict[str, Any]: ...

    # Log probabilities are written back to the data plane.
    def get_logprobs_from_meta(
        self, meta: KVBatchMeta, micro_batch_size: int | None = ...
    ) -> None: ...
    def get_reference_policy_logprobs_from_meta(
        self, meta: KVBatchMeta, micro_batch_size: int | None = ...
    ) -> None: ...

    def sync_params_before_refit(self) -> None:
        """Materialize the latest parameters on every rank before a weight update."""
        ...

    # Sender half of a collective (NCCL broadcast) weight update.
    @optional("collective_weights")
    def prepare_refit_info(self) -> dict[str, Any] | None:
        """Describe the tensors a weight update will carry."""
        ...

    @optional("collective_weights")
    def enable_refit_prequantize(self, param_names: list[str]) -> dict[str, Any] | None:
        """Quantize the named tensors before sending; return the updated layout."""
        ...

    @optional("collective_weights")
    def join_weight_group(
        self,
        ip: str,
        port: int,
        world_size: int,
        *,
        train_world_size: int,
        nccl_peer: str = ...,
    ) -> bool:
        """Create the weight-update communicator as its first ranks."""
        ...

    @optional("collective_weights")
    def send_weights(
        self,
        *,
        kv_scales: dict[str, float] | None = ...,
        refit_timeout_s: float | None = ...,
        buffer_size_bytes: int | None = ...,
        num_buffers: int | None = ...,
        use_legacy_packing: bool = ...,
    ) -> bool:
        """Broadcast the current weights once; True when every rank sent them."""
        ...

    # Checkpoints.
    def save_checkpoint(
        self,
        weights_path: str,
        optimizer_path: str | None = ...,
        tokenizer_path: str | None = ...,
        *,
        is_final_checkpoint: bool,
    ) -> None: ...
    def poll_async_save(self) -> bool: ...
    def finalize_async_save(self) -> None: ...

    # Data-plane hooks and reads.
    @local_only("registers a controller-side callable")
    def add_data_plane_snapshot_fn(
        self, fn: Callable[[], list[dict[str, Any]]]
    ) -> None: ...
    @local_only("registers a Ray actor handle")
    def add_data_plane_snapshot_source(self, actor: Any) -> None: ...
    @local_only("takes the controller's live data-plane client")
    def get_data_plane_step_metrics(
        self, step_time_s: float, driver_client: Any = ...
    ) -> tuple[dict[str, float], str] | None: ...
    @local_only("returns materialized tensors")
    def read_from_dataplane(
        self, meta: KVBatchMeta, *, select_fields: list[str]
    ) -> Any: ...

    # Moving state on and off the GPU; a no-op for a trainer with its own GPUs.
    @optional("memory_phases", fallback=None)
    def prepare_for_training(self) -> None: ...
    @optional("memory_phases", fallback=None)
    def prepare_for_lp_inference(self, keep_train_buffers: bool = ...) -> None: ...
    @optional("memory_phases", fallback=None)
    def finish_inference(self) -> None: ...
    @optional("memory_phases", fallback=None)
    def offload_to_cpu(self) -> None: ...
    @optional("memory_phases", fallback=None)
    def offload_before_refit(self) -> None: ...
    @optional("memory_phases", fallback=None)
    def offload_after_refit(self) -> None: ...
    # No fallback: skipping it would leave the GPU memory a critic expects to use.
    @optional("memory_phases")
    def pause_train_step_with_offloading(self) -> None: ...

    @optional("fp8_kv_scales")
    @local_only("takes and returns tensor batches")
    def calibrate_qkv_fp8_scales(
        self,
        data: Any,
        micro_batch_size: int | None = ...,
        percentile: float = ...,
        margin: float = ...,
        include_q: bool = ...,
    ) -> dict[str, Any]: ...


ROLE_APIS: Mapping[Role, type] = MappingProxyType(
    {"trainer": TrainerAPI, "generator": GeneratorAPI}
)
