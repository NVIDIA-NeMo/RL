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

"""Changes to vLLM objects that live in NeMo RL's generation actor.

Not applied by ``register()``: NeMo RL calls them on the engine it built. Each public
function picks the code for the installed vLLM from its ``Change``.
"""

import asyncio
import contextlib
import functools
import os
import sys
import threading
import time
import weakref
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from typing import Any

from nemo_rl_vllm_plugin.versions import Change, implementation


def install_output_loop_yield(llm: Any, *, reader_budget_s: float) -> None:
    """Make ``llm``'s output loops yield to other tasks on the event loop.

    See ``_install_output_loop_yield_v0_33`` for what it changes.

    Raises:
        ValueError: If ``reader_budget_s`` is not positive.
        UnsupportedVllmError: The change has no range for the installed vLLM.
    """
    if reader_budget_s <= 0:
        raise ValueError(f"reader_budget_s must be positive, got {reader_budget_s}")
    install = implementation(OUTPUT_LOOP_YIELD)
    if install is not None:
        install(llm, reader_budget_s=reader_budget_s)


def install_packed_capture(
    processor: Any,
    is_captured: Callable[[], bool],
    *,
    history_factory: Callable[..., Any],
) -> "PackedCaptureLogprobs | None":
    """Store captured logprob histories packed, on ``processor`` (vLLM's OutputProcessor).

    Returns:
        The installed hook; call ``close()`` to remove it. None if the installed vLLM
        needs no change.

    Raises:
        UnsupportedVllmError: The change has no range for the installed vLLM.
    """
    install = implementation(PACKED_CAPTURE)
    if install is None:
        return None
    return install(processor, is_captured, history_factory=history_factory)


def install_progress_reads(
    processor: Any,
    is_captured: Callable[[str], bool],
    *,
    progress_factory: Callable[..., Any],
) -> "ProgressReads | None":
    """Let another thread read captured requests' progress from ``processor``.

    ``processor`` is vLLM's OutputProcessor; ``is_captured(request_id)`` says whether
    a request's state is kept after it finishes; ``progress_factory`` builds what
    ``ProgressReads.read_request`` returns, from keyword arguments ``token_ids``,
    ``logprobs``, ``finish_reason``, ``stop_reason`` and ``route_pieces``.

    Returns:
        The installed reads. None if the installed vLLM needs no change.

    Raises:
        UnsupportedVllmError: The change has no range for the installed vLLM.
        RuntimeError: See ``ProgressReads``.
    """
    install = implementation(PROGRESS_READS)
    if install is None:
        return None
    return install(processor, is_captured, progress_factory=progress_factory)


def _install_output_loop_yield_v0_33(llm: Any, *, reader_budget_s: float) -> None:
    """Make ``llm``'s output loops yield to other tasks on the event loop.

    AsyncLLM runs two loops on the generation actor's event loop: the socket
    reader (``AsyncMPClient``) that receives EngineCore outputs, and
    ``output_handler`` (``AsyncLLM``) that does the per-token work. Under a
    generation backlog each finds its next message already waiting, and awaiting
    a done future does not yield, so either can hold the loop for minutes and
    starve refit and other Ray calls to the actor.

    ``output_handler`` now yields once per engine step, and the reader once it
    has run for ``reader_budget_s`` without waiting. Yielding the reader on every
    message instead starves it against ``output_handler`` and moves the backlog
    into the socket. This bounds how long control calls wait behind generation;
    it does not make the per-token work cheaper.

    Args:
        llm: The ``vllm.v1.engine.async_llm.AsyncLLM`` whose output loops to patch.
        reader_budget_s: How long the socket reader may run without yielding.

    Raises:
        RuntimeError: If the installed vLLM does not have the internals this patches.
    """
    try:
        from vllm.v1.engine.core_client import AsyncMPClient

        original_get = AsyncMPClient.get_output_async
        socket = llm.engine_core.resources.output_socket
        original_recv = socket.recv_multipart
    except (ImportError, AttributeError) as e:
        raise RuntimeError(
            "output-loop yielding is enabled (vllm_cfg.output_loop_yield_budget_ms) but "
            "the installed vLLM does not have the AsyncMPClient output-loop internals it "
            "patches; disable it or update install_output_loop_yield in "
            "nemo_rl_vllm_plugin/actor.py for this vLLM version"
        ) from e

    # output_handler: yield once per engine step. Patched on the class once per process.
    if not getattr(AsyncMPClient, "_nrl_output_loop_yield", False):

        async def get_output_async(self):
            outputs = await original_get(self)
            await asyncio.sleep(0)
            return outputs

        AsyncMPClient.get_output_async = get_output_async
        AsyncMPClient._nrl_output_loop_yield = True

    # Reader: yield after reader_budget_s of work; patch this socket instance only.
    state = {"since": time.monotonic()}

    async def recv_multipart(*args, **kwargs):
        # A done future means a message was waiting; awaiting it does not yield.
        future = original_recv(*args, **kwargs)
        if not future.done():
            # This receive waits, so the loop gets its turn; restart the budget.
            frames = await future
            state["since"] = time.monotonic()
            return frames
        frames = await future
        if time.monotonic() - state["since"] >= reader_budget_s:
            await asyncio.sleep(0)
            state["since"] = time.monotonic()
        return frames

    socket.recv_multipart = recv_multipart


def forward_env_vars_to_ray_workers(extra_env_vars: list[str] | None) -> None:
    """Forward extra env vars to vLLM's Ray workers, before the engine starts.

    Uses vLLM's additive ``VLLM_RAY_EXTRA_ENV_VARS_TO_COPY``, keeping what the caller
    already set. ``NCCL_*``, ``HF_*`` and ``HUGGING_FACE_*`` vars are already copied by
    vLLM's default prefix list. The workers' interpreter needs no help: RayExecutorV2
    creates them with a ``runtime_env`` that omits ``py_executable``, so they inherit
    the parent actor's.
    """
    env_vars_to_copy = ["RAY_ENABLE_UV_RUN_RUNTIME_ENV", *(extra_env_vars or [])]
    existing = os.environ.get("VLLM_RAY_EXTRA_ENV_VARS_TO_COPY", "")
    merged = {
        var.strip() for var in (*existing.split(","), *env_vars_to_copy) if var.strip()
    }
    os.environ["VLLM_RAY_EXTRA_ENV_VARS_TO_COPY"] = ",".join(sorted(merged))


def register_flint_config() -> None:
    """Register vLLM's Flint config with Transformers' ``AutoConfig``, before the engine.

    NeMo RL reads the model's config with ``AutoConfig`` before vLLM registers Flint.
    Does nothing once Transformers knows Flint, or when this vLLM has no Flint config
    (external Gym pools can run older vLLM images). Remove when the vLLM environment
    uses Transformers >= 5.21.0 (huggingface/transformers#49824).
    """
    from transformers import CONFIG_MAPPING, AutoConfig

    if "flint" in CONFIG_MAPPING:
        return
    from vllm.transformers_utils import configs

    if hasattr(configs, "FlintConfig"):
        AutoConfig.register("flint", configs.FlintConfig)


class PackedCaptureLogprobs:
    """Install packed histories for captured FINAL_ONLY requests, with or without top-k.

    Replaces private OutputProcessor/LogprobsProcessor state, checked on vLLM 0.33.
    """

    def __init__(
        self,
        processor: Any,
        is_captured: Callable[[], bool],
        *,
        history_factory: Callable[..., Any],
    ) -> None:
        # vLLM is optional outside the generation worker's environment.
        from vllm.logprobs import FlatLogprobs, Logprob
        from vllm.sampling_params import RequestOutputKind

        self._processor = processor
        self._original = processor.add_request
        self._closed = False

        @functools.wraps(self._original)
        def add_request(request: Any, *args: Any, **kwargs: Any) -> Any:
            result = self._original(request, *args, **kwargs)
            if not is_captured():
                return result
            state = processor.request_states[request.request_id]
            lp = state.logprobs_processor
            if (
                lp is None
                or not isinstance(lp.logprobs, FlatLogprobs)
                # -1 asks for every vocabulary entry; packing keeps fixed-width rows.
                or lp.num_logprobs < 0
                or lp.num_prompt_logprobs is not None
                or state.output_kind != RequestOutputKind.FINAL_ONLY
            ):
                return result
            if len(lp.logprobs):
                raise RuntimeError("Install packed capture before the first token")
            lp.logprobs = history_factory(Logprob, width=lp.num_logprobs + 1)
            self._pack_sample_updates(lp)
            return result

        self._wrapper = add_request
        processor.add_request = add_request

    @staticmethod
    def _pack_sample_updates(lp: Any) -> None:
        """Make ``lp`` append each step's sampled logprobs to its packed history."""
        history = lp.logprobs
        reference = weakref.ref(lp)

        def update(lists: Any) -> None:
            current = reference()
            if current is None:
                raise RuntimeError("Captured logprob processor was released")
            _append_sample_logprobs(current, history, lists)

        lp._update_sample_logprobs = update

    def close(self) -> None:
        if not self._closed and self._processor.add_request is self._wrapper:
            self._processor.add_request = self._original
        self._closed = True


def _append_sample_logprobs(lp: Any, history: Any, lists: Any) -> None:
    token_ids, values, ranks, _ = lists
    width = history.width
    before = len(history)
    # vLLM pads every row to the step's widest top-k; native vLLM keeps the sampled
    # token and this request's own top-k, the first columns.
    history.append_arrays(token_ids[:, :width], values[:, :width], ranks)
    lp.cumulative_logprob = history.cumulative_after(
        lp.cumulative_logprob, start=before
    )


class PackedCaptureLogprobsV0_35(PackedCaptureLogprobs):
    """``PackedCaptureLogprobs`` for vLLM 0.35, whose LogprobsProcessor has slots.

    A method cannot be set on one slotted instance, so the processor's class is swapped
    in place for a subclass that overrides ``_update_sample_logprobs``. The subclass adds
    no slots, so the object keeps its layout and identity.
    """

    @staticmethod
    def _pack_sample_updates(lp: Any) -> None:
        lp.__class__ = _packed_logprobs_processor(type(lp))


@functools.cache
def _packed_logprobs_processor(base: type) -> type:
    """A subclass of ``base`` whose sample update appends to its packed history."""

    def _update_sample_logprobs(self: Any, logprobs_lists: Any) -> None:
        _append_sample_logprobs(self, self.logprobs, logprobs_lists)

    return type(
        f"Packed{base.__name__}",
        (base,),
        {"__slots__": (), "_update_sample_logprobs": _update_sample_logprobs},
    )


@dataclass(frozen=True)
class _FinishedRequest:
    """A finished request's state, kept until its consumer has the final output."""

    request_state: Any
    finish_reason: str | None
    stop_reason: str | int | None


class ProgressReads:
    """Read captured requests' progress from vLLM's request state on another thread.

    Queuing each read onto the engine loop waited behind everything else on it
    (router-replay route reads measured 52 ms median, 588 ms p95 and 40 s worst
    that way, against 1-4 ms read directly). Instead, each
    ``OutputProcessor.process_outputs`` call runs under ``_lock``, so a read
    under the same lock sees each call between output chunks (up to
    ``VLLM_V1_OUTPUT_PROC_CHUNK_SIZE`` requests; different calls may be one
    decode step apart) and waits for at most one chunk. ``_finish_request``
    keeps a finished request's state until its consumer has the final output,
    so a request vLLM just finished is still read whole.

    Reads private OutputProcessor and RequestState fields, checked on vLLM 0.33 and 0.35.

    Raises:
        RuntimeError: The interpreter is not GIL-enabled CPython, the processor
            lacks the hooks, or another reader already wraps it.
    """

    def __init__(
        self,
        processor: Any,
        is_captured: Callable[[str], bool],
        *,
        progress_factory: Callable[..., Any],
    ) -> None:
        if not (sys.implementation.name == "cpython" and sys._is_gil_enabled()):
            raise RuntimeError(
                "generation-prefix cuts read vLLM's request state from another "
                "thread, which needs GIL-enabled CPython"
            )
        try:
            process_outputs = processor.process_outputs
            finish_request = processor._finish_request
        except AttributeError as e:
            raise RuntimeError(
                "generation-prefix cuts wrap vLLM's OutputProcessor.process_outputs "
                "and _finish_request, which the installed vLLM does not have; "
                "update nemo_rl_vllm_plugin.actor.ProgressReads"
            ) from e
        # Marked on the processor: a second wrap would read under a lock vLLM
        # no longer takes.
        if getattr(processor, "_nrl_progress_reads", False):
            raise RuntimeError(
                "another reader already wraps this vLLM OutputProcessor for "
                "generation-progress reads"
            )
        self._processor = processor
        self._progress_factory = progress_factory
        # Reentrant: vLLM's finish hook runs inside the process_outputs call
        # that holds it.
        self._lock = threading.RLock()
        # Finished captured requests whose consumers have not yet taken the
        # final output, by engine request ID.
        self._finished_requests: dict[str, _FinishedRequest | None] = {}

        def locked_process_outputs(*args: Any, **kwargs: Any) -> Any:
            with self._lock:
                return process_outputs(*args, **kwargs)

        def retaining_finish_request(req_state: Any) -> Any:
            with self._lock:
                request_id = req_state.external_req_id
                if is_captured(request_id):
                    # vLLM queued the final output just before this hook.
                    output = getattr(req_state.queue, "output", None)
                    choices = getattr(output, "outputs", None) or ()
                    finished = (
                        _FinishedRequest(
                            req_state,
                            getattr(choices[0], "finish_reason", None),
                            getattr(choices[0], "stop_reason", None),
                        )
                        if len(choices) == 1
                        else None
                    )
                    # A second engine request under one ID cannot be read.
                    self._finished_requests[request_id] = (
                        None if request_id in self._finished_requests else finished
                    )
                return finish_request(req_state)

        processor.process_outputs = locked_process_outputs
        processor._finish_request = retaining_finish_request
        processor._nrl_progress_reads = True

    def forget(self, request_id: str) -> None:
        """Drop a finished request once its consumer has taken the final output."""
        with self._lock:
            self._finished_requests.pop(request_id, None)

    @contextlib.contextmanager
    def held(self, timeout_s: float | None) -> Iterator[None]:
        """Hold the output lock, so vLLM is between output chunks; then read requests.

        Raises:
            TimeoutError: vLLM held the lock past ``timeout_s`` (None waits forever).
        """
        if not self._lock.acquire(
            timeout=-1 if timeout_s is None else max(0.0, timeout_s)
        ):
            raise TimeoutError("vLLM held its output lock past the cut's deadline")
        try:
            yield
        finally:
            self._lock.release()

    def read_request(
        self, request_id: str, start: int, *, routes: bool = False
    ) -> Any | None:
        """One request's generated tokens past ``start``; call inside ``held()``.

        Returns:
            ``progress_factory(...)``, or None if the request cannot be read whole
            (unknown, split across engine requests, or not yet detokenizing).
        """
        processor = self._processor
        if request_id in self._finished_requests:
            finished = self._finished_requests[request_id]
            if finished is None:
                return None
            request_state = finished.request_state
            finish_reason, stop_reason = finished.finish_reason, finished.stop_reason
        else:
            internal_ids = processor.external_req_ids.get(request_id)
            if not internal_ids or len(internal_ids) != 1:
                return None
            request_state = processor.request_states.get(internal_ids[0])
            if request_state is None:
                return None
            finish_reason = stop_reason = None
        if request_state.detokenizer is None:
            return None
        logprobs_processor = request_state.logprobs_processor
        # A shallow copy: vLLM appends route pieces but never rewrites one.
        route_pieces = request_state.routed_experts_chunks if routes else None
        return self._progress_factory(
            token_ids=list(request_state.detokenizer.output_token_ids[start:]),
            logprobs=None
            if logprobs_processor is None
            else logprobs_processor.logprobs,
            finish_reason=finish_reason,
            stop_reason=stop_reason,
            route_pieces=None if route_pieces is None else list(route_pieces),
        )


OUTPUT_LOOP_YIELD = Change(
    "yield in AsyncLLM's output loops",
    # vLLM 0.35's output loops make the same calls.
    by_vllm={
        ">=0.33,<0.34": _install_output_loop_yield_v0_33,
        ">=0.35,<0.36": _install_output_loop_yield_v0_33,
    },
    at_startup=False,
)
PACKED_CAPTURE = Change(
    "packed captured logprob histories",
    by_vllm={
        ">=0.33,<0.34": PackedCaptureLogprobs,
        ">=0.35,<0.36": PackedCaptureLogprobsV0_35,
    },
    at_startup=False,
)
PROGRESS_READS = Change(
    "progress reads under the OutputProcessor lock",
    # vLLM 0.35's OutputProcessor and RequestState keep the fields these reads use.
    by_vllm={">=0.33,<0.34": ProgressReads, ">=0.35,<0.36": ProgressReads},
    at_startup=False,
)
CHANGES = (OUTPUT_LOOP_YIELD, PACKED_CAPTURE, PROGRESS_READS)
