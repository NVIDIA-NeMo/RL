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

"""Render and answer NeMo-Gym chat calls in worker processes of Dynamo's frontend.

Rendering (template, tokenizer, the checkpoint's HF processor) and building the
reply (detokenized text through vLLM's reasoning and tool parsers) are
CPU-bound Python; on the frontend's one event loop they would serialize every
call in flight. Each worker process builds the same vLLM objects NeMo RL's
native chat server uses, from the engine's own engine args, and runs:

- ``render``: the native server's render step (``_render_chat_call``: the
  render, the historical-prefix verification and the capture decision);
- ``respond``: vLLM's own non-streaming response builder over the engine's
  output, so the reply is the one the native server builds.

Jobs queue FIFO in the pool; nothing renders on the event loop.

A worker imports vLLM before it has the settings it is built from, so the
frontend can start the workers at launch, before any engine has registered.
"""

from __future__ import annotations

import asyncio
import importlib
import json
import logging
import multiprocessing
import os
import shutil
import tempfile
import threading
import time
import uuid
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from dataclasses import dataclass
from typing import Any, Callable, Optional, TypedDict

LOGGER = logging.getLogger(__name__)

# Set in each worker process by _init_worker.
_WORKER: Optional["_Worker"] = None


class RestoredReply(TypedDict):
    """What the engine resumed a call from, after a checkpoint cut it.

    The engine swaps the frontend's prompt for the saved rows and generates
    only the rest, so the reply needs these to read as the whole call's.
    """

    # The prompt the engine ran: the capture prefix, then the saved rows.
    prompt_token_ids: list[int]
    # The saved rows' generated tokens, which the reply's text and usage count.
    token_ids: list[int]
    # The saved prefix's finish, when it had already ended the call:
    # ``_RestoredPrefixTerminal``'s fields without the prompt.
    terminal: Optional[dict[str, Any]]


@dataclass(frozen=True)
class MediaFeature:
    """One media item of a call.

    The hash vLLM's processor gave it, and the range of its placeholder tokens
    in a prompt.
    """

    mm_hash: str
    offset: int
    length: int


def _media_features(engine_prompt: dict[str, Any]) -> dict[str, list[MediaFeature]]:
    """A rendered prompt's media items, without the tensors vLLM keeps on them."""
    hashes = engine_prompt.get("mm_hashes") or {}
    return {
        modality: [
            MediaFeature(
                mm_hash=mm_hash, offset=placeholder.offset, length=placeholder.length
            )
            for mm_hash, placeholder in zip(hashes[modality], ranges, strict=True)
        ]
        for modality, ranges in (engine_prompt.get("mm_placeholders") or {}).items()
    }


@dataclass(frozen=True)
class RenderedCall:
    """What the frontend needs from a render to plan, route and serve a call.

    A :class:`~nemo_rl.models.generation.vllm.prompt_and_capture.RenderedPrompt`.
    """

    template_token_ids: list[int]
    # The render up to the last assistant turn, when a prefix will be spliced.
    history_token_ids: Optional[list[int]]
    # The request's own prefix (Gym's echo) after the capture decision.
    required_prefix_token_ids: Optional[list[int]]
    # Capture admissions: what is stored, and how the prompt is served.
    admission: Any
    serving_admission: Any
    verify_retained_media: bool
    rewritten_history: bool
    # Whether the call has media, which the engine then processes itself.
    has_media: bool
    # Its media items by modality, placed in the template's ids; the chat
    # engine tells the router which blocks of the prompt hold them.
    media_features: dict[str, list[MediaFeature]]
    # The chat request as rendered (parsers may adjust it), without messages:
    # the engine builds its SamplingParams from it, as the native server does.
    request: dict[str, Any]
    # The output-token budget the request asked for, before the clamp.
    request_max_tokens: Optional[int]
    # What vLLM's chat serving hands the engine besides the prompt.
    reasoning_ended: Optional[bool]
    reasoning_parser_kwargs: Optional[dict[str, Any]]


def _import_vllm() -> None:
    """Import everything a worker builds and serves with."""
    import vllm.platforms

    # A frontend host may have no accelerator; vLLM only renders here, as in
    # Dynamo's own frontend. vLLM's explicit CPU target selects its CPU
    # platform. An accelerator host keeps its own, which validates the
    # engine's args (quantization, for one) as the engine does.
    if vllm.platforms.resolve_current_platform_cls_qualname().endswith(
        ".UnspecifiedPlatform"
    ):
        os.environ["VLLM_TARGET_DEVICE"] = "cpu"
    # The chat server imports the rest of vLLM that a worker uses.
    importlib.import_module("nemo_rl.models.generation.vllm.chat_server")


class _Worker:
    """The vLLM objects one worker process renders and responds with."""

    def __init__(self, spec: dict[str, Any], model_dir: str):
        started = time.monotonic()
        _import_vllm()

        from types import SimpleNamespace

        from vllm.config import CacheConfig, LoadConfig, VllmConfig
        from vllm.engine.arg_utils import AsyncEngineArgs
        from vllm.entrypoints.openai.models.protocol import BaseModelPath
        from vllm.entrypoints.openai.models.serving import OpenAIServingModels
        from vllm.renderers.registry import renderer_from_config
        from vllm.v1.engine.input_processor import InputProcessor

        from nemo_rl.models.generation.openai_server_utils import (
            thinking_marker_ids,
            turn_end_token_ids,
        )
        from nemo_rl.models.generation.vllm import chat_server
        from nemo_rl.models.generation.vllm.utils import model_stop_token_ids
        from nemo_rl.models.generation.vllm.video_utils import (
            register_vllm_video_loader,
        )

        cfg = spec["generation"]
        chat_server.register_parser_plugins(cfg)
        # Decodes videos with the engine's loader, so both lay them out alike.
        register_vllm_video_loader(cfg)
        # The engine's own args, with the weight-free snapshot Dynamo fetched.
        # Sleep mode is the engine's memory management, and vLLM's CPU platform
        # refuses it.
        args = AsyncEngineArgs(
            **{
                **spec["engine_args"],
                "model": model_dir,
                "tokenizer": model_dir,
                "enable_sleep_mode": False,
            }
        )
        self.model_config = args.create_model_config()
        vllm_config = VllmConfig(
            model_config=self.model_config,
            load_config=LoadConfig(load_format="dummy"),
            cache_config=CacheConfig(),
        )
        renderer = renderer_from_config(vllm_config)
        self.tokenizer = renderer.tokenizer
        serving_chat_kwargs, renderer_kwargs = chat_server.serving_chat_settings(cfg)
        self.online_renderer = chat_server.FrontendRenderer(
            model_config=self.model_config, renderer=renderer, **renderer_kwargs
        )
        # As vLLM's API server does at startup: compiles the chat template and
        # warms the multimodal processor, so the first render does neither.
        self.online_renderer.warmup()
        # vLLM's chat serving builds replies only here; it never generates.
        engine_client = SimpleNamespace(
            model_config=self.model_config,
            renderer=renderer,
            vllm_config=vllm_config,
            input_processor=InputProcessor(vllm_config),
            io_processor=None,
            errored=False,
        )
        models = OpenAIServingModels(
            engine_client=engine_client,
            base_model_paths=[
                BaseModelPath(
                    name=self.model_config.served_model_name, model_path=model_dir
                )
            ],
            lora_modules=None,
        )
        self.serving_chat = chat_server.FrontendServingChat(
            **{
                **serving_chat_kwargs,
                "engine_client": engine_client,
                "models": models,
                "online_renderer": self.online_renderer,
                "return_tokens_as_token_ids": True,
            }
        )
        self.loop = asyncio.new_event_loop()
        # Every id a turn can end on: the splice in the frontend cuts by them.
        self.thinking_markers = thinking_marker_ids(self.tokenizer)
        self.turn_end_token_ids = sorted(
            turn_end_token_ids(
                model_stop_token_ids(self.model_config, cfg), self.tokenizer
            )
        )
        self.build_seconds = time.monotonic() - started

    def _parser(self, chat: Any) -> Any:
        parser_cls = self.serving_chat.parser_cls
        if parser_cls is None:
            return None
        return parser_cls(
            self.tokenizer,
            chat.tools,
            chat_template_kwargs=self.serving_chat._effective_chat_template_kwargs(
                chat
            ),
            model_config=self.model_config,
        )

    def render(self, body: dict[str, Any], *, measure: bool = False) -> RenderedCall:
        from nemo_rl.models.generation.vllm.chat_server import (
            NeMoRLChatCompletionRequest,
            NeMoRLMeasureChatRequest,
        )
        from nemo_rl.models.generation.vllm.prompt_and_capture import set_max_tokens

        request_cls = (
            NeMoRLMeasureChatRequest if measure else NeMoRLChatCompletionRequest
        )
        chat = request_cls.model_validate(body)
        admission = None
        if chat.ng_capture is not None:
            # Deferred: only captured calls need it, and capture already imports nemo_gym.
            from nemo_gym.token_id_capture.staging.records import CaptureAdmission

            admission = CaptureAdmission.model_validate(chat.ng_capture)
        rendered = self.loop.run_until_complete(
            self.online_renderer.render_for_frontend(chat, admission=admission)
        )
        # The serving reads these back from the request; restore the budget
        # the render lowered for vLLM's pre-tokenization length check.
        if rendered.request_max_tokens is not None:
            set_max_tokens(chat, rendered.request_max_tokens)
        parser = self._parser(chat)
        reasoning_parser_kwargs = None
        if parser is not None and parser.reasoning_parser is not None:
            reasoning_parser_kwargs = {
                "chat_template_kwargs": self.serving_chat._engine_chat_template_kwargs(
                    self.serving_chat._effective_chat_template_kwargs(chat)
                )
            }
        return RenderedCall(
            template_token_ids=list(rendered.engine_prompt["prompt_token_ids"]),
            history_token_ids=rendered.history_token_ids,
            required_prefix_token_ids=rendered.required_prefix_token_ids,
            admission=rendered.admission,
            serving_admission=rendered.serving_admission,
            verify_retained_media=rendered.verify_retained_media,
            rewritten_history=rendered.rewritten_history,
            has_media=bool(rendered.engine_prompt.get("mm_kwargs")),
            media_features=_media_features(rendered.engine_prompt),
            request=chat.model_dump(mode="json", exclude={"messages"}),
            request_max_tokens=rendered.request_max_tokens,
            reasoning_ended=rendered.reasoning_ended,
            reasoning_parser_kwargs=reasoning_parser_kwargs,
        )

    def respond(
        self,
        request: dict[str, Any],
        prompt_token_ids: list[int],
        output: dict[str, Any],
        restored: Optional[RestoredReply] = None,
    ) -> dict[str, Any]:
        from vllm.entrypoints.generate.base.protocol import RequestResponseMetadata
        from vllm.entrypoints.openai.chat_completion.protocol import (
            ChatCompletionResponse,
        )
        from vllm.logprobs import Logprob
        from vllm.outputs import CompletionOutput, RequestOutput

        from nemo_rl.models.generation.prefix_recovery.restore import (
            _RestoredPrefixTerminal,
        )
        from nemo_rl.models.generation.vllm.chat_server import (
            chat_request_from_render,
        )

        chat = chat_request_from_render(request)
        if restored is not None:
            # The engine resumed this call from the tokens a checkpoint cut
            # saved: it ran this prompt and generated only the rest. The
            # serving chat's reply fixes read these fields, as natively.
            prompt_token_ids = restored["prompt_token_ids"]
            chat._restored_prompt_token_ids = tuple(prompt_token_ids)
            chat._restored_generation_token_ids = tuple(restored["token_ids"])
            # The engine lowered its own copy's min_tokens, never this one.
            chat._original_min_tokens = chat.min_tokens
            if restored["terminal"] is not None:
                chat._restored_prefix_terminal = _RestoredPrefixTerminal(
                    prompt_token_ids=tuple(prompt_token_ids), **restored["terminal"]
                )
        logprobs = None
        if output.get("logprobs") is not None:
            logprobs = [
                {
                    int(token_id): Logprob(
                        logprob=entry[0], rank=entry[1], decoded_token=entry[2]
                    )
                    for token_id, entry in position.items()
                }
                for position in output["logprobs"]
            ]
        request_output = RequestOutput(
            request_id=f"chatcmpl-{uuid.uuid4().hex}",
            prompt=None,
            prompt_token_ids=prompt_token_ids,
            prompt_logprobs=None,
            outputs=[
                CompletionOutput(
                    index=0,
                    text=output["text"],
                    token_ids=output["token_ids"],
                    cumulative_logprob=None,
                    logprobs=logprobs,
                    finish_reason=output["finish_reason"],
                    stop_reason=output.get("stop_reason"),
                )
            ],
            finished=True,
        )

        async def results():
            yield request_output

        response = self.loop.run_until_complete(
            self.serving_chat.chat_completion_full_generator(
                chat,
                results(),
                request_output.request_id,
                request["model"],
                [],
                self.tokenizer,
                RequestResponseMetadata(request_id=request_output.request_id),
                parser=self._parser(chat),
            )
        )
        if not isinstance(response, ChatCompletionResponse):
            raise ValueError(f"vLLM could not build the reply: {response}")
        return response.model_dump(mode="json", exclude_none=True)


def _wait_for_settings(path: str) -> tuple[dict[str, Any], str]:
    """The settings :meth:`RenderPool.build` writes, once it has."""
    frontend = multiprocessing.parent_process()
    while not os.path.exists(path):
        # None will come once the pool is shut down or the frontend is gone.
        if not os.path.isdir(os.path.dirname(path)) or (
            frontend is not None and not frontend.is_alive()
        ):
            raise SystemExit("the render pool went away before it had settings")
        time.sleep(0.1)
    with open(path) as settings_file:
        settings = json.load(settings_file)
    return settings["spec"], settings["model_dir"]


def _exit_with_the_frontend() -> None:
    """End this worker once the frontend that started it is gone.

    A worker waiting for a job never sees the frontend die, because the workers
    hold the write end of the job queue themselves. A frontend that is killed
    outright (Ray kills a dead actor's frontend with SIGKILL, which reaches only
    its main process) would otherwise leave every worker running.
    """
    frontend = multiprocessing.parent_process()
    if frontend is None:
        return

    def wait() -> None:
        frontend.join()
        os._exit(1)

    threading.Thread(target=wait, name="nrl-frontend-watch", daemon=True).start()


def _init_worker(settings_path: str) -> None:
    global _WORKER
    _exit_with_the_frontend()
    # Before the wait, so that only the build is left once the settings arrive.
    _import_vllm()
    _WORKER = _Worker(*_wait_for_settings(settings_path))


def _render(body: dict[str, Any], measure: bool) -> RenderedCall:
    assert _WORKER is not None
    return _WORKER.render(body, measure=measure)


def _respond(
    request: dict[str, Any],
    prompt_token_ids: list[int],
    output: dict[str, Any],
    restored: Optional[RestoredReply],
) -> dict[str, Any]:
    assert _WORKER is not None
    return _WORKER.respond(request, prompt_token_ids, output, restored)


def _info() -> dict[str, Any]:
    assert _WORKER is not None
    return {
        "turn_end_token_ids": _WORKER.turn_end_token_ids,
        "thinking_markers": _WORKER.thinking_markers,
        "max_model_len": _WORKER.model_config.max_model_len,
        "build_seconds": _WORKER.build_seconds,
    }


class RenderPool:
    """``workers`` processes that render and answer chat calls, FIFO.

    A worker imports vLLM, then waits for the settings :meth:`build` gives the
    pool, so :meth:`start` can come first. :meth:`start` starts them all;
    without it the executor starts one for each job submitted while none is
    idle, so the first calls wait for them.
    """

    def __init__(self, *, workers: int):
        self._workers = workers
        # Where build() writes the settings; a restarted pool's workers read
        # them here too.
        self._settings_dir = tempfile.mkdtemp(prefix="nemorl_render_pool_")
        self._settings_path = os.path.join(self._settings_dir, "settings.json")
        self._built_at: Optional[float] = None
        self._executor = self._start()
        self._info: Optional[dict[str, Any]] = None

    def build(self, spec: dict[str, Any], model_dir: str) -> None:
        """Give the workers what they are built from.

        ``spec`` is the engine's chat settings (``chat_runtime_data``), and
        ``model_dir`` a local directory with the model's config and tokenizer
        files.
        """
        if self._built_at is not None:
            raise RuntimeError("the render pool already has its settings")
        with tempfile.NamedTemporaryFile(
            "w", dir=self._settings_dir, delete=False
        ) as settings_file:
            json.dump({"spec": spec, "model_dir": model_dir}, settings_file)
        # Renamed into place, so a worker never reads a partial file.
        os.replace(settings_file.name, self._settings_path)
        self._built_at = time.monotonic()

    def _start(self) -> ProcessPoolExecutor:
        return ProcessPoolExecutor(
            max_workers=self._workers,
            # Fork would copy the frontend's Rust runtime and event loop.
            mp_context=multiprocessing.get_context("spawn"),
            initializer=_init_worker,
            initargs=(self._settings_path,),
        )

    async def _submit(self, fn: Callable[..., Any], *args: Any) -> Any:
        executor = self._executor
        try:
            return await asyncio.wrap_future(executor.submit(fn, *args))
        except BrokenProcessPool as error:
            if self._info is None:
                # No worker ever served a job: most often _init_worker failed (a
                # config error, which a restart cannot fix), so do not restart.
                raise RuntimeError(
                    "the render pool's workers died before serving a call; see "
                    "this log for an 'Exception in initializer' traceback or a "
                    "kill (e.g. OOM)"
                ) from error
            if self._executor is executor:
                # A worker died (e.g. OOM-killed). The calls in flight fail;
                # later calls get a fresh pool instead of this broken one.
                LOGGER.error("A render-pool worker died; restarting the pool")
                executor.shutdown(wait=False, cancel_futures=True)
                self._executor = self._start()
            raise

    async def start(self) -> None:
        """Start every worker now: one job each, submitted while none is idle.

        Returns when the first is ready, which takes :meth:`build`'s settings.
        """
        started = time.monotonic()
        infos = await asyncio.gather(
            *(self._submit(_info) for _ in range(self._workers))
        )
        self._info = infos[0]
        ready = time.monotonic()
        assert self._built_at is not None
        LOGGER.info(
            "The render pool's first of %d workers is ready %.1fs after they "
            "started and %.1fs after their settings arrived; it took %.1fs to "
            "build",
            self._workers,
            ready - started,
            ready - self._built_at,
            self._info["build_seconds"],
        )

    async def info(self) -> dict[str, Any]:
        """The model's turn-end ids and context length, from a started worker."""
        if self._info is None:
            self._info = await self._submit(_info)
        return self._info

    async def render(
        self, body: dict[str, Any], *, measure: bool = False
    ) -> RenderedCall:
        """Render a call; a measure call is counted past the context, as natively."""
        return await self._submit(_render, body, measure)

    async def respond(
        self,
        request: dict[str, Any],
        prompt_token_ids: list[int],
        output: dict[str, Any],
        restored: Optional[RestoredReply] = None,
    ) -> dict[str, Any]:
        """Build the reply; ``restored`` is the engine's ``RestoredReply``, if any."""
        return await self._submit(_respond, request, prompt_token_ids, output, restored)

    def shutdown(self) -> None:
        self._executor.shutdown(wait=False, cancel_futures=True)
        shutil.rmtree(self._settings_dir, ignore_errors=True)
