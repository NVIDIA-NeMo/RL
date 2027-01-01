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

"""NeMo RL's chat engine inside Dynamo's frontend, for NeMo-Gym's calls.

Dynamo's frontend hands every chat call to this engine (``chat_engine_factory``)
instead of its Rust preprocessor, so NeMo-Gym's calls are rendered, spliced and
parsed by the same code as the generation backend's native server:

1. the call's :class:`~nemo_rl.models.generation.gym_call.GymCallExtras` and
   its sampling are checked (:meth:`ChatBackend.checked_sampling`);
2. a render-pool worker renders it (:mod:`render_pool`);
3. here, the prompt is prepared as natively
   (:func:`~nemo_rl.models.generation.gym_prompt.prepare_prompt`: the
   token-capture prefix read from TQ, the splice and the backend's clamp);
4. the final token ids go through Dynamo's KV router to one engine, whose
   adapter runs the capture and generation (``vllm.adapter.DynamoVllmAdapter``,
   ``megatron.adapter.NemoRLMegatronLLMEngine``);
5. a render-pool worker builds the reply with the backend's own parsers.

What differs per backend (the render worker, the sampling check, the clamp,
how errors are answered, the engine's sampling options) is a
:class:`ChatBackend`, loaded by name from the backend's ``dynamo/<backend>/``
package, so this module imports no generation backend.

The engine publishes its chat settings at registration
(``EngineConfig.runtime_data``), so this engine renders exactly as it would.
For a run that serves chat the driver also sends them before the engines load,
and the render workers are built from them meanwhile (:class:`ChatEngineFactory`).
"""

from __future__ import annotations

import asyncio
import importlib
import json
import logging
import string
import threading
import time
import uuid
from collections.abc import Callable, Coroutine, Mapping
from typing import Any, AsyncGenerator, Optional, Protocol, TypedDict

from dynamo.llm import PythonAsyncEngine
from dynamo.llm.exceptions import HttpError, InvalidArgument, RoutedEngineError

from nemo_rl.models.generation.dynamo.engine_adapter import weight_free_model_path
from nemo_rl.models.generation.dynamo.managed_runtime import (
    RUNTIME_DATA_KEY,
    ChatProcessorOptions,
    read_chat_capture,
    read_chat_settings,
)
from nemo_rl.models.generation.dynamo.render_pool import (
    RenderedCall,
    RenderPool,
    RestoredReply,
)
from nemo_rl.models.generation.gym_call import (
    GYM_RESULT_NVEXT_KEY,
    GymCallExtras,
    GymCallResult,
    GymRequestFields,
)
from nemo_rl.models.generation.gym_prompt import PreparedPrompt

LOGGER = logging.getLogger(__name__)

# The annotation the adapter serves NeMo-Gym calls by; the ForwardedCall rides
# in extra_args under CALL_KEY.
GYM_CALL_ANNOTATION = "nemo_gym:rollout"
CALL_KEY = "nemo_rl"


class ForwardedMedia(TypedDict):
    """A media call's request, which the engine renders again to process its media."""

    # The chat request the frontend rendered, messages included.
    body: dict[str, Any]
    # The frontend's template ids, which the engine's render must match.
    template_token_ids: list[int]
    # The key vLLM gets for each media item in place of the engine's own hash
    # of it, by modality (router_media_key).
    mm_hashes: dict[str, list[str]]


class ForwardedCall(TypedDict):
    """What the chat engine sends the adapter in ``extra_args[CALL_KEY]``.

    The call's ``PreparedPrompt.to_json()`` and what the engine needs that the
    native worker has in process: the rendered request, its media, and what
    vLLM's chat serving hands the engine besides the prompt.
    """

    prepared_prompt: dict[str, Any]
    # The rendered chat request, without messages.
    request: dict[str, Any]
    # None for a text call, which sends its prompt once: as the final token ids.
    multimodal: Optional[ForwardedMedia]
    reasoning_ended: Optional[bool]
    reasoning_parser_kwargs: Optional[dict[str, Any]]


class GymCallRefusal(TypedDict):
    """A call the engine refused before it ran, with the native status."""

    status: int
    message: str
    # Whether Gym is told the capture call was refused (a native 400).
    acknowledge: bool


class GymEngineReply(TypedDict, total=False):
    """The adapter's ``engine_data`` for a Gym call: an output, or a refusal."""

    # A served call: the completion the reply is built from, and its
    # GymCallResult as JSON.
    output: dict[str, Any]
    result: dict[str, Any]
    # Only for a call resumed from a checkpoint cut.
    restored: RestoredReply
    refusal: GymCallRefusal


# Fields of Dynamo's chat request that are not OpenAI request fields
# (chat_template_args is renamed to chat_template_kwargs).
_DYNAMO_ONLY_FIELDS = {"nvext", "chat_template_args", "unsupported_fields"}

# The package each backend's ChatBackend lives in, by the backend name the
# frontend is launched with (ChatProcessorOptions.chat_backend).
_CHAT_BACKEND_MODULES = {
    "vllm": "nemo_rl.models.generation.dynamo.vllm.chat_backend",
    "megatron": "nemo_rl.models.generation.dynamo.megatron.chat_backend",
}


class CallRefusal(Protocol):
    """How a backend answers a call that failed before its reply."""

    @property
    def status(self) -> int: ...

    @property
    def message(self) -> str: ...

    # Whether Gym is told its capture call was refused before it was staged.
    @property
    def acknowledge(self) -> bool: ...


class ChatBackend(Protocol):
    """What the chat engine needs from one generation backend.

    Each method runs in the frontend process, which has the engines' own
    environment; anything that imports the backend's libraries is deferred to
    the call, so loading the backend imports none of them.
    """

    # "module:Class" of the render-pool worker (a render_pool.RenderWorker).
    renderer: str
    # Modules a call imports, imported in a thread while the render workers
    # start so the first call does not wait for them.
    warm_modules: tuple[str, ...]

    def serves_chat(self, generation: Mapping[str, Any]) -> bool:
        """Whether ``policy.generation`` serves NeMo-Gym's chat calls."""
        ...

    def checked_sampling(
        self,
        body: dict[str, Any],
        *,
        on_policy: bool,
        generation: Mapping[str, Any],
    ) -> dict[str, Any]:
        """The sampling fields to serve ``body`` with; raises for one it refuses.

        ``on_policy`` is False for a call Gym marks as an untrained caller's,
        which keeps its own sampling.
        """
        ...

    async def prepare_prompt(
        self,
        rendered: RenderedCall,
        *,
        resolve_prefix: Callable[[Any], list[int]],
        render_info: Mapping[str, Any],
        measure_only: bool,
    ) -> PreparedPrompt:
        """:func:`~nemo_rl.models.generation.gym_prompt.prepare_prompt` with the backend's clamp.

        ``render_info`` is the render workers' ``RenderWorker.info()``: the
        turn-end ids the splice cuts by, the context length, and whatever else
        the backend's own steps read (Megatron: the BOS id).
        """
        ...

    def error_reply(self, error: Exception) -> Optional[CallRefusal]:
        """How to answer a call that raised ``error``; None for a server error."""
        ...

    def engine_options(
        self, body: dict[str, Any], rendered: RenderedCall
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """The engine request's ``sampling_options`` and ``output_options``."""
        ...


def load_chat_backend(name: str) -> ChatBackend:
    """The :class:`ChatBackend` of the generation backend ``name``."""
    if name not in _CHAT_BACKEND_MODULES:
        raise ValueError(
            f"NeMo RL's Dynamo chat engine serves {sorted(_CHAT_BACKEND_MODULES)}; "
            f"got backend {name!r}"
        )
    return importlib.import_module(_CHAT_BACKEND_MODULES[name]).CHAT_BACKEND


def _refusal_error(
    context: Any,
    extras: GymCallExtras,
    *,
    status: int,
    message: str,
    acknowledge: bool,
) -> Exception:
    """The error that answers a refused call as the native server does.

    A 400 carries ``message``. Dynamo answers any other status with the status's
    standard text and only logs ``message``. With ``acknowledge``, Gym is told
    its capture call was refused before it ran, in the native route's header.
    """
    # Native's /tokenize never acknowledges a measure call.
    if acknowledge and extras.ng_capture is not None and not extras.ng_measure:
        # Deferred: Gym is installed wherever a call carries ng_capture.
        from nemo_gym.token_id_capture.protocols import CAPTURE_REFUSAL_HEADER

        if not context.set_response_header(
            CAPTURE_REFUSAL_HEADER, extras.ng_capture["model_call_id"]
        ):
            LOGGER.warning(
                "The frontend could not carry %s for a refused capture call",
                CAPTURE_REFUSAL_HEADER,
            )
    if status == 400:
        return InvalidArgument(message)
    return HttpError(status, message)


# Free-form JSON the client wrote (a tool's parameters, a response_format
# schema, processor and media kwargs) keeps its nulls, as natively: a schema's
# `"default": null` is rendered into the prompt.
_CLIENT_JSON_KEYS = frozenset(
    {"parameters", "schema", "mm_processor_kwargs", "media_io_kwargs"}
)


def media_router_id(mm_hash: str) -> Optional[int]:
    """The ID Dynamo's router knows a media item by; None for an item without one.

    The first 16 hex digits of the hash vLLM's processor gave the item, a whole
    hex digest of 64 or 128 digits. Any other string is a caller's own ID for
    the item and has none: cut to 16 digits, two could become one key in vLLM.
    """
    if len(mm_hash) in (64, 128) and all(d in string.hexdigits for d in mm_hash):
        return int(mm_hash[:16], 16)
    return None


def router_media_key(mm_hash: str) -> str:
    """``mm_hash`` in the one form Dynamo reads a media ID from on a KV event.

    The ID's 16 hex digits and 48 zeros, as Dynamo marks a forwarded media hash
    (``mark_mm_hash_for_extra_key`` in Rust; ``mark_forwarded_mm_hashes_for_routing``
    in ``dynamo/vllm/multimodal_utils/request_processor.py``).
    vLLM puts an item's hash on the events of the blocks the item is in, so the
    engine gives vLLM this, made from the frontend's hash, in place of its own:
    a hash covers the model's path, which the two need not spell alike. An item
    without an ID keeps its hash.
    """
    media_id = media_router_id(mm_hash)
    return mm_hash if media_id is None else f"{media_id:016x}" + "0" * 48


def _media_routing_info(
    rendered: RenderedCall, plan: PreparedPrompt, *, kv_block_size: int
) -> Optional[dict[str, Any]]:
    """What Dynamo's router hashes a media call's prefix from; None without media IDs.

    The router matches prefixes by token ID, and media of one size renders to
    the same placeholder IDs whatever it shows. So each block of the prompt
    also names the media items in it, which is how the router hashes the block
    of an engine's KV event that carries those items' IDs.
    """
    # Deferred: utils imports vLLM.
    from nemo_rl.models.generation.vllm.utils import remap_multimodal_placeholders

    try:
        features = remap_multimodal_placeholders(
            template_token_ids=rendered.template_token_ids,
            final_token_ids=plan.prompt_token_ids,
            mm_placeholders=rendered.media_features,
            splice=plan.splice,
        )
    except ValueError:
        # The engine moves the same ranges and fails the call with the reason.
        return None
    # Only whole blocks are hashed.
    blocks: list[Optional[dict[str, Any]]] = [None] * (
        len(plan.prompt_token_ids) // kv_block_size
    )
    for feature in (f for modality in features.values() for f in modality):
        media_id = media_router_id(feature.mm_hash)
        if media_id is None:
            continue
        # As vLLM keys a block, for items on separate ranges: by every item
        # whose placeholder range reaches into it, a repeated item named twice.
        first = feature.offset // kv_block_size
        last = (feature.offset + feature.length - 1) // kv_block_size
        for index in range(first, min(last + 1, len(blocks))):
            block = blocks[index] = blocks[index] or {"mm_objects": []}
            block["mm_objects"].append({"mm_hash": media_id, "offsets": []})
    if not any(blocks):
        return None
    return {
        "routing_token_ids": plan.prompt_token_ids,
        "block_mm_infos": blocks,
        "expanded_prompt_len": len(plan.prompt_token_ids),
    }


def _drop_none(value: Any) -> Any:
    """Drop the Nones Dynamo adds for unset struct fields, which vLLM rejects.

    An image part's unset ``detail`` arrives as None, for example.
    """
    if isinstance(value, dict):
        return {
            k: v if k in _CLIENT_JSON_KEYS else _drop_none(v)
            for k, v in value.items()
            if v is not None
        }
    if isinstance(value, list):
        return [_drop_none(v) for v in value]
    return value


class _CaptureSource:
    """The read-only TQ client the token-capture prefix is read with.

    Built on the first captured call, from what ``setup_token_capture`` wrote
    for the frontend: capture starts after the engines register.
    """

    def __init__(self, options: ChatProcessorOptions) -> None:
        self._options = options
        self._prefix_cache: Any = None
        # Calls run resolve_prefix on several threads at once; connect once.
        self._connect_lock = threading.Lock()

    def resolve_prefix(self, serving_admission: Any) -> list[int]:
        """The admission's prefix, read from TQ (blocking; run off the loop)."""
        started = time.monotonic()
        from nemo_rl.data_plane.tq_token_sink import resolve_admission_prefix

        if self._prefix_cache is None:
            with self._connect_lock:
                if self._prefix_cache is None:
                    self._prefix_cache = self._connect()
                    LOGGER.info(
                        "The first token-capture prefix read imported and "
                        "connected to TQ in %.1fs",
                        time.monotonic() - started,
                    )
        return resolve_admission_prefix(serving_admission, self._prefix_cache)

    def _connect(self) -> Any:
        import ray

        from nemo_rl.data_plane import build_data_plane_client
        from nemo_rl.data_plane.tq_token_sink import ChainPrefixCache, TQTokenSource

        capture = read_chat_capture(self._options.capture_file)
        if capture is None:
            raise RuntimeError(
                "a token-capture call reached the Dynamo frontend before token "
                "capture was set up for it"
            )
        if not ray.is_initialized():
            ray.init(address=self._options.ray_address, log_to_driver=False)
        client = build_data_plane_client(
            capture["data_plane"], bootstrap=False, segment_size=0
        )
        cache = ChainPrefixCache()
        cache.install(
            TQTokenSource(
                client,
                staging_partition=capture["staging_partition"],
                capture_media=capture["capture_media"],
            )
        )
        return cache


def _log_failed_start(task: asyncio.Task[None]) -> None:
    """Log why the chat engine's start failed; the first call fails the same way."""
    if not task.cancelled() and task.exception() is not None:
        LOGGER.error(
            "NeMo RL's chat engine could not start its render workers",
            exc_info=task.exception(),
        )


async def _start_chat_workers(pool: RenderPool, backend: ChatBackend) -> None:
    """Do what the first chat call would otherwise wait for.

    The render workers start, and the steps a call runs are imported (they
    import the backend's libraries) in a thread, so the frontend's event loop
    keeps serving. A call that arrives first waits for the workers, as without
    this.
    """
    await asyncio.gather(
        pool.start(),
        *(
            asyncio.to_thread(importlib.import_module, module)
            for module in backend.warm_modules
        ),
    )


class _StepTimes:
    """How long each step of a chat call took, for the first call's log line."""

    def __init__(self) -> None:
        self._last = time.monotonic()
        self._seconds: dict[str, float] = {}

    def mark(self, step: str) -> None:
        now = time.monotonic()
        self._seconds[step] = now - self._last
        self._last = now

    def __str__(self) -> str:
        return ", ".join(f"{step} {took:.1f}s" for step, took in self._seconds.items())


class NemoRLChatEngine:
    """Serves NeMo-Gym's chat calls for one model's engines."""

    def __init__(
        self,
        *,
        pool: RenderPool,
        routed_engine: Any,
        spec: dict[str, Any],
        kv_block_size: int,
        capture: _CaptureSource,
        backend: ChatBackend,
    ):
        self._pool = pool
        self._routed_engine = routed_engine
        self._generation = spec["generation"]
        # The size of the blocks the router hashes a request in.
        self._kv_block_size = kv_block_size
        self._capture = capture
        self._backend = backend
        # The first call, and the first one served, each log once: what the
        # frontend's start-up cost NeMo-Gym's first step.
        self._first_call = True
        self._first_served_call = True

    async def generate(
        self, request: dict[str, Any], context: Any = None
    ) -> AsyncGenerator[dict[str, Any], None]:
        extras = GymCallExtras.from_annotations(
            (request.get("nvext") or {}).get("annotations") or ()
        )
        if extras is None:
            raise InvalidArgument(
                "NeMo RL's Dynamo frontend serves NeMo-Gym's calls (the "
                "nemo_rl:gym: annotation) on chat; NeMo RL's own rollouts use "
                "/v1/completions."
            )
        try:
            chunk = await self._serve(request, extras, context)
        except (HttpError, InvalidArgument, RoutedEngineError):
            raise
        except Exception as error:
            # The steps before the engine refuse a call with these, as
            # natively; the frontend holds no capture state to fail.
            failure = self._backend.error_reply(error)
            if failure is None:
                raise
            raise _refusal_error(
                context,
                extras,
                status=failure.status,
                message=failure.message,
                acknowledge=failure.acknowledge,
            ) from error
        yield chunk

    async def _serve(
        self, request: dict[str, Any], extras: GymCallExtras, context: Any
    ) -> dict[str, Any]:
        # Deferred: interfaces imports torch.
        from nemo_rl.experience.interfaces import NEMO_GYM_MODEL_SAMPLING_NULL

        body = _drop_none(
            {k: v for k, v in request.items() if k not in _DYNAMO_ONLY_FIELDS}
        )
        if request.get("chat_template_args"):
            body["chat_template_kwargs"] = request["chat_template_args"]
        # Gym marks an untrained caller's call, such as an LLM judge's, which keeps its own sampling.
        body.update(
            self._backend.checked_sampling(
                body,
                on_policy=extras.ng_sampling != NEMO_GYM_MODEL_SAMPLING_NULL,
                generation=self._generation,
            )
        )
        request_fields: set[str] = set(GymRequestFields.model_fields)
        body.update(extras.model_dump(include=request_fields))
        if extras.priority is not None:
            # The adapter hands the rendered request's priority to vLLM.
            body["priority"] = extras.priority
        first_call, self._first_call = self._first_call, False
        steps = _StepTimes()
        info = await self._pool.info()
        steps.mark("render workers")
        if first_call:
            LOGGER.info("The first chat call waited for the %s", steps)
        rendered = await self._pool.render(body, measure=extras.ng_measure)
        steps.mark("render")
        plan = await self._backend.prepare_prompt(
            rendered,
            resolve_prefix=self._capture.resolve_prefix,
            render_info=info,
            measure_only=extras.ng_measure,
        )
        steps.mark("prefix and splice")
        if extras.ng_measure:
            return self._chunk(
                request,
                GymCallResult(
                    prompt_token_count=len(plan.prompt_token_ids),
                    ng_context_measured=True,
                ),
                message={"role": "assistant", "content": ""},
                finish_reason="stop",
            )
        media: Optional[ForwardedMedia] = None
        if rendered.has_media:
            media = ForwardedMedia(
                body=body,
                template_token_ids=rendered.template_token_ids,
                mm_hashes={
                    modality: [router_media_key(item.mm_hash) for item in items]
                    for modality, items in rendered.media_features.items()
                },
            )
        wire: ForwardedCall = {
            "prepared_prompt": plan.to_json(),
            "request": rendered.request,
            "multimodal": media,
            "reasoning_ended": rendered.reasoning_ended,
            "reasoning_parser_kwargs": rendered.reasoning_parser_kwargs,
        }
        sampling_options, output_options = self._backend.engine_options(body, rendered)
        preprocessed = {
            "model": request["model"],
            "token_ids": plan.prompt_token_ids,
            "stop_conditions": {"max_tokens": plan.max_tokens},
            "sampling_options": sampling_options,
            "output_options": output_options,
            "eos_token_ids": [],
            "annotations": [GYM_CALL_ANNOTATION],
            "extra_args": {CALL_KEY: wire},
        }
        if media is not None:
            routing_info = _media_routing_info(
                rendered, plan, kv_block_size=self._kv_block_size
            )
            if routing_info is not None:
                preprocessed["mm_routing_info"] = routing_info
        engine_data = await self._call_engine(preprocessed, context)
        steps.mark("engine")
        if (refusal := engine_data.get("refusal")) is not None:
            # The engine refused the call before it ran, with the native status.
            raise _refusal_error(
                context,
                extras,
                status=refusal["status"],
                message=refusal["message"],
                acknowledge=refusal["acknowledge"],
            )
        result = GymCallResult.model_validate(engine_data["result"])
        reply_request = rendered.request
        if result.ng_commit_coords is not None:
            # A captured call's logprobs were staged with it; as natively, its
            # reply carries none.
            reply_request = {**reply_request, "logprobs": False, "top_logprobs": None}
        response = await self._pool.respond(
            reply_request,
            plan.prompt_token_ids,
            engine_data["output"],
            engine_data.get("restored"),
        )
        steps.mark("reply")
        if self._first_served_call:
            self._first_served_call = False
            LOGGER.info("The first chat call served took: %s", steps)
        (choice,) = response["choices"]
        return self._chunk(
            request,
            result,
            message=choice["message"],
            finish_reason=choice["finish_reason"],
            logprobs=choice.get("logprobs"),
            usage=response.get("usage"),
        )

    async def _call_engine(
        self, preprocessed: dict[str, Any], context: Any
    ) -> GymEngineReply:
        engine_data: Optional[GymEngineReply] = None
        stream = await self._routed_engine.generate(preprocessed, context=context)
        try:
            async for item in stream:
                data = item.data()
                if data and data.get("engine_data"):
                    engine_data = data["engine_data"]
        except RoutedEngineError:
            # An engine that is gone or overloaded: the status its error maps to.
            raise
        except (ValueError, InvalidArgument) as error:
            # Dynamo would answer either with 400, but the engine sends every status
            # it means as a refusal: this is an engine failure, 500 as natively.
            raise HttpError(500, str(error)) from error
        if engine_data is None:
            raise HttpError(500, "the engine returned no result for this call")
        return engine_data

    @staticmethod
    def _chunk(
        request: dict[str, Any],
        result: GymCallResult,
        *,
        message: dict[str, Any],
        finish_reason: str,
        logprobs: Optional[dict[str, Any]] = None,
        usage: Optional[dict[str, Any]] = None,
    ) -> dict[str, Any]:
        """The OpenAI chunk Dynamo's frontend aggregates into the reply."""
        delta: dict[str, Any] = {
            "role": "assistant",
            "content": message.get("content"),
        }
        # vLLM names it "reasoning"; Dynamo's OpenAI types "reasoning_content".
        reasoning = message.get("reasoning", message.get("reasoning_content"))
        if reasoning is not None:
            delta["reasoning_content"] = reasoning
        if message.get("tool_calls"):
            delta["tool_calls"] = [
                {**tool_call, "index": index}
                for index, tool_call in enumerate(message["tool_calls"])
            ]
        chunk: dict[str, Any] = {
            "id": f"chatcmpl-{uuid.uuid4().hex}",
            "object": "chat.completion.chunk",
            "created": int(time.time()),
            "model": request["model"],
            "choices": [
                {
                    "index": 0,
                    "delta": delta,
                    "finish_reason": finish_reason,
                    "logprobs": logprobs,
                }
            ],
            "nvext": {GYM_RESULT_NVEXT_KEY: result.model_dump(exclude_none=True)},
        }
        if usage is not None:
            chunk["usage"] = usage
        return chunk


class ChatEngineFactory:
    """Dynamo's ``chat_engine_factory``: one chat engine per model's engines.

    The render workers are built from an engine's chat settings, which reach
    the frontend when the engine registers. For a run that serves chat the
    driver also hands over the settings one engine sends before it loads
    (``read_chat_settings``): :meth:`start_render_workers` starts the workers
    at launch and builds them from those, and registration keeps them when the
    engines register the same ``policy.generation``.
    """

    def __init__(self, options: ChatProcessorOptions) -> None:
        """Serve the chat calls of the generation backend ``options`` names."""
        self._options = options
        self._backend = load_chat_backend(options.chat_backend)
        self._capture = _CaptureSource(options)
        # The workers started at launch and the settings they were built from
        # (None until those arrive), until a registration takes them.
        self._early_pool: Optional[RenderPool] = None
        self._early_spec: Optional[dict[str, Any]] = None
        # Held here: the event loop keeps only a weak reference to its tasks.
        self._tasks: list[asyncio.Task[None]] = []

    def start_render_workers(self, chat_settings_file: str) -> None:
        """Start the render workers before any engine registers.

        Call it on the frontend's loop, in a run that serves chat. The workers
        are built from the settings the driver writes to ``chat_settings_file``.
        """
        self._early_pool = self._new_pool(start=True)
        self._run(self._build_early_pool(self._early_pool, chat_settings_file))

    def _run(self, work: Coroutine[Any, Any, None]) -> None:
        task = asyncio.get_running_loop().create_task(work)
        task.add_done_callback(_log_failed_start)
        self._tasks.append(task)

    def _new_pool(self, *, start: bool) -> RenderPool:
        pool = RenderPool(
            workers=self._options.render_workers, renderer=self._backend.renderer
        )
        if start:
            self._run(_start_chat_workers(pool, self._backend))
        return pool

    async def _build_early_pool(
        self, pool: RenderPool, chat_settings_file: str
    ) -> None:
        """Build ``pool`` from the settings an engine sends before it loads."""
        launched = time.monotonic()
        while (runtime_data := read_chat_settings(chat_settings_file)) is None:
            if self._early_pool is not pool:
                return
            await asyncio.sleep(0.2)
        spec = runtime_data[RUNTIME_DATA_KEY]
        # The model's config and tokenizer files; registration brings Dynamo's copy.
        model_dir = await weight_free_model_path(spec["generation"]["model_name"])
        if self._early_pool is not pool:
            # The engines registered meanwhile, and their settings built it.
            return
        self._early_spec = spec
        pool.build(spec, model_dir)
        LOGGER.info(
            "Building the render workers from the chat settings an engine sent "
            "%.1fs after the frontend launched, before it loaded",
            time.monotonic() - launched,
        )

    def _take_early_pool(
        self, spec: dict[str, Any], model_dir: str
    ) -> Optional[RenderPool]:
        """The workers started at launch, built for ``spec``; None without them.

        Workers built from settings sent early are kept when the engines
        register the same ``generation`` (``policy.generation``), which every
        engine derives its engine args from. The engine args are not compared:
        vLLM fills in more of them while it builds the engine (scheduler
        limits, resolved model paths), and no render uses those.
        """
        pool, self._early_pool = self._early_pool, None
        early_spec, self._early_spec = self._early_spec, None
        if pool is None:
            return None
        if early_spec is None:
            # No settings came before registration: the workers have imported
            # the backend's libraries and build now.
            pool.build(spec, model_dir)
            return pool
        early, registered = early_spec["generation"], spec["generation"]
        changed = sorted(
            key
            for key in early.keys() | registered.keys()
            if early.get(key) != registered.get(key)
        )
        if changed:
            LOGGER.warning(
                "The engines registered policy.generation settings other than "
                "the ones one sent before it loaded (%s); restarting the render "
                "workers",
                ", ".join(changed),
            )
            pool.shutdown()
            return None
        LOGGER.info(
            "The engines registered the settings the render workers were built "
            "from; keeping the workers"
        )
        return pool

    async def chat_engine_factory(
        self, instance_id: Any, mdc: Any, routed_engine: Any
    ) -> PythonAsyncEngine:
        del instance_id
        runtime_data = (mdc.runtime_config() or {}).get("runtime_data") or {}
        spec = runtime_data.get(RUNTIME_DATA_KEY)
        if spec is None:
            raise RuntimeError(
                f"model {mdc.name()!r} registered without NeMo RL's chat settings "
                f"(runtime_data[{RUNTIME_DATA_KEY!r}]); only NeMo RL's engines are "
                "served by this frontend"
            )
        pool = self._take_early_pool(spec, mdc.local_dir())
        if pool is None:
            # NeMo-Gym's calls need the backend's chat server switch. Without it
            # no chat call comes, so nothing starts.
            pool = self._new_pool(start=self._backend.serves_chat(spec["generation"]))
            pool.build(spec, mdc.local_dir())
        engine = NemoRLChatEngine(
            pool=pool,
            routed_engine=routed_engine,
            spec=spec,
            # The block size the engines registered for their KV events.
            kv_block_size=json.loads(mdc.to_json_str())["kv_cache_block_size"],
            capture=self._capture,
            backend=self._backend,
        )
        return PythonAsyncEngine(engine.generate, asyncio.get_running_loop())


def provider(config: Any, options: dict[str, Any]) -> Any:
    """Dynamo's custom chat processor provider: NeMo RL's ``chat_engine_factory``.

    The frontend calls it once, on its event loop, with its own configuration and
    the ``--dyn-chat-processor-config`` the managed runtime launched it with.
    """
    del config
    chat_options = ChatProcessorOptions(**options)
    factory = ChatEngineFactory(chat_options)
    if chat_options.chat_settings_file is not None:
        factory.start_render_workers(chat_options.chat_settings_file)
    return factory.chat_engine_factory
