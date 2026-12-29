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

``TrainerAPI`` and ``GeneratorAPI`` list the operations the controller calls,
named by intent. Existing backend classes get any operation they do not define
from shims over their current methods (:mod:`nemo_rl.components.local`).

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
    # Packing the trainer must use for collective weight updates to this
    # generator (CollectiveSenderSpec fields); None uses the defaults.
    collective_sender: dict[str, Any] | None = None


@dataclass(frozen=True)
class TrainerInfo(ComponentInfo):
    """What a trainer reports about itself."""

    # Training ranks that take part in a weight update; None if not reported.
    world_size: int | None = None


class GeneratorAPI(Protocol):
    """Operations the SingleController invokes on a generation backend.

    Core: ``describe``, the generation phase (``prepare_for_generation`` /
    ``finish_generation``), the weight-update bracket
    (``pause_for_weight_update`` / ``resume_after_weight_update``), metrics and
    ``shutdown``. Optional: ``token_capture`` and the receiver halves of
    ``collective_weights`` and ``delta_weights``.
    """

    def describe(self) -> GeneratorInfo: ...

    def prepare_for_generation(self) -> bool:
        """Make the engines ready to serve; dedicated engines may already be."""
        ...

    def finish_generation(self) -> bool:
        """End a generation phase, releasing shared resources if any."""
        ...

    def pause_for_weight_update(
        self, *, clear_cache: bool, timeout_s: float | None = ...
    ) -> bool:
        """Hold in-flight requests for a weight update; False if not paused.

        With ``clear_cache`` a paused backend also drops reusable KV state so held
        requests recompute it on the new weights.
        """
        ...

    def resume_after_weight_update(
        self,
        *,
        paused: bool,
        clear_cache: bool,
        read_progress: bool,
        version: int | None,
        timeout_s: float | None = ...,
    ) -> dict[str, Any]:
        """Finish a weight update, in this order, stopping at the first failure.

        1. If ``paused`` and ``read_progress``: read how far each running captured
           call got on the old weights (an error is reported, not raised).
        2. Resume generation.
        3. If ``clear_cache`` and not ``paused``: invalidate active KV state.
        4. If ``version`` is given: stamp later captured calls with it.

        Returns:
            ``{"progress": list | None, "progress_error": str | None,
            "resumed": bool, "kv_cache_invalidated": bool | None}``.
        """
        ...

    def snapshot_metrics(self) -> None:
        """Start a step-metrics window."""
        ...

    def get_metrics(
        self,
        kind: Literal["step", "logger", "prefix_counts"],
        *,
        keep_snapshot: bool = ...,
    ) -> dict[str, Any]:
        """Read one metrics family; ``keep_snapshot`` applies to "step"."""
        ...

    def shutdown(self) -> bool: ...

    @optional("token_capture")
    def start_token_capture(
        self,
        dp_cfg: dict[str, Any],
        staging_partition: str,
        *,
        weight_version: int = ...,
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
        """Write each served call's tokens into the trainer's data plane.

        Calls are stamped with ``weight_version`` until ``resume_after_weight_update``
        changes it. Returns the media column spec, or None for text capture.
        """
        ...

    # Receiver half of a collective (NCCL broadcast) weight update. The sender's
    # packing requirements are in describe().collective_sender.
    @optional("collective_weights")
    def prepare_refit_info(
        self, state_dict_info: dict[str, Any] | None
    ) -> list[str] | None:
        """Install the trainer's tensor layout; return names to pre-quantize."""
        ...

    @optional("collective_weights")
    def join_weight_group(
        self,
        ip: str,
        port: int,
        world_size: int,
        *,
        train_world_size: int,
        rank_offset: int | None = ...,
    ) -> bool:
        """Join the trainer's weight-update communicator after its ranks.

        ``rank_offset`` is how many generation ranks of other generators come
        before this one's in the communicator; None when this is the only one.
        """
        ...

    @optional("collective_weights")
    def receive_weights(self, *, refit_timeout_s: float | None = ...) -> bool:
        """Receive one full weight broadcast; True when every rank applied it."""
        ...

    # Receiver half of a delta (sparse) weight update: the trainer sends only the
    # changed bits, over ZeroMQ or S3, to receivers served by the engines' HTTP
    # servers, then drives them over HTTP. These set the receivers up.
    @optional("delta_weights")
    def start_delta_receivers(self, transport: str) -> dict[str, list[Any]]:
        """Get the receivers ready for a delta transport ("zmq" or "s3").

        Returns:
            ``{"receiver_urls": [...], "relay_addresses": [...], "relay_groups":
            [[...], ...]}``: each receiver's HTTP base URL; for ZeroMQ each relay,
            and the same relays grouped by generator (one list for one generator,
            one per member for a group). A generator's relays forward payloads
            only among themselves, so the trainer sends to one relay per group.
            For S3 there are no relays and no groups.
        """
        ...

    @optional("delta_weights")
    def prepare_delta_update(self) -> bool:
        """Get the engines ready to be patched in place; False if they could not be."""
        ...

    @optional("delta_weights", fallback=None)
    def stop_delta_receivers(self) -> None:
        """Stop what ``start_delta_receivers`` started."""
        ...


class TrainerAPI(Protocol):
    """Operations the SingleController invokes on a policy trainer.

    Optional: ``collective_weights`` (sender half of an NCCL weight update) and
    ``memory_phases`` (moving state on and off the GPU when the trainer shares
    devices). Everything else is core. Data-plane hooks that pass live objects
    are not part of the API; an in-process controller reaches them on the
    backend object itself.
    """

    def describe(self) -> TrainerInfo:
        """Report the backend, model name and optional capabilities."""
        ...

    def shutdown(self) -> bool:
        """Stop every rank and release its resources; True when all stopped cleanly."""
        ...

    # One optimizer step over data-plane rows addressed by metadata:
    # begin_train_step, then train_microbatches_from_meta once per chunk of rows, then
    # finish_train_step (or abort_train_step to drop the step).
    @local_only("loss_fn is a live object; a network trainer needs a loss config")
    def begin_train_step(
        self, loss_fn: Any, gbs: int | None = ..., mbs: int | None = ...
    ) -> None:
        """Open a train step on every rank; None sizes come from the trainer config."""
        ...

    def train_microbatches_from_meta(
        self, meta: KVBatchMeta, train_fields: tuple[str, ...] = ...
    ) -> None:
        """Run forward and backward on these rows; gradients add up until the step ends."""
        ...

    def finish_train_step(self) -> dict[str, Any]:
        """Reduce gradients, step the optimizer and return the step's training metrics."""
        ...

    def abort_train_step(self) -> None:
        """Drop the open step's partial gradients without an optimizer step."""
        ...

    @local_only("loss_fn is a live object; a network trainer needs a loss config")
    def warmup_first_pass(
        self,
        loss_fn: Any,
        *,
        train_fields: tuple[str, ...],
        run_logprobs: bool,
        seqlens: list[int] | None,
    ) -> dict[str, Any]:
        """Run the synthetic warm-up pass and return rank 0's summary.

        Must not overlap a train step.
        """
        ...

    def compute_logprobs(
        self,
        meta: KVBatchMeta,
        *,
        reference: bool = ...,
        micro_batch_size: int | None = ...,
    ) -> None:
        """Write the policy's (or the reference model's) logprobs to the data plane."""
        ...

    def sync_params_before_refit(self) -> None:
        """Materialize the latest parameters on every rank before a weight update."""
        ...

    # Checkpoints.
    def save_checkpoint(
        self,
        weights_path: str,
        optimizer_path: str | None = ...,
        tokenizer_path: str | None = ...,
        *,
        is_final_checkpoint: bool,
    ) -> None:
        """Write the weights, and the optimizer and tokenizer state when given a path.

        With an async save this returns once the write has started; call
        ``finalize_async_save`` (or wait for ``poll_async_save``) before treating the
        checkpoint as complete.
        """
        ...

    def poll_async_save(self) -> bool:
        """True once no async checkpoint write is pending; does not wait."""
        ...

    def finalize_async_save(self) -> None:
        """Block until the async checkpoint write finishes; a no-op without async save."""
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

    # Moving state on and off the GPU; a no-op for a trainer with its own GPUs.
    @optional("memory_phases", fallback=None)
    def prepare_for_training(self) -> None:
        """Load the model and optimizer state onto the GPU for training."""
        ...

    @optional("memory_phases", fallback=None)
    def prepare_for_lp_inference(self, keep_train_buffers: bool = ...) -> None:
        """Switch to eval mode for logprobs.

        ``keep_train_buffers`` keeps the gradients of an open train step on the GPU.
        """
        ...

    @optional("memory_phases", fallback=None)
    def finish_inference(self) -> None:
        """Move the model parameters to the CPU after a logprob pass."""
        ...

    @optional("memory_phases", fallback=None)
    def offload_to_cpu(self) -> None:
        """Free the GPU: move as much training state as possible to the CPU."""
        ...

    @optional("memory_phases", fallback=None)
    def offload_before_refit(self) -> None:
        """Move optimizer state and buffers to the CPU before a weight update; weights stay."""
        ...

    @optional("memory_phases", fallback=None)
    def offload_after_refit(self) -> None:
        """After a weight update, move as much as possible, weights included, to the CPU."""
        ...

    # No fallback: skipping it would leave the GPU memory a critic expects to use.
    @optional("memory_phases")
    def pause_train_step_with_offloading(self) -> None:
        """Move parameters and optimizer state to the CPU in an open step; gradients stay.

        Resume with ``prepare_for_training``.
        """
        ...


ROLE_APIS: Mapping[Role, type] = MappingProxyType(
    {"trainer": TrainerAPI, "generator": GeneratorAPI}
)
