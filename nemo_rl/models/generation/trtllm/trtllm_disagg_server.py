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
"""One replica's disaggregation front-end, backed by TRT-LLM's ``OpenAIDisaggServer``.

Started like :mod:`trtllm_http_server`: a uvicorn app in a daemon thread,
returning the URL NeMo-Gym talks to. NeMo RL hands it the two address pools and
the router policies; everything below that -- engine choice per leg, the KV
handshake -- is the disagg server's.
"""

import json
import logging
import threading
import time
from typing import Any, Optional

import ray

from nemo_rl.models.generation.openai_server_utils import thinking_marker_ids
from nemo_rl.models.generation.trtllm.token_capture import (
    TokenCaptureMiddleware,
    TrtllmCaptureHost,
)

logger = logging.getLogger(__name__)

__all__ = [
    "DisaggServerActor",
    "DisaggServerActorImpl",
    "attach_rollout_fields",
    "build_config",
    "generation_token_ids",
    "start_server",
    "wait_ready",
]


def build_config(
    ctx_addrs: list[tuple[str, int]],
    gen_addrs: list[tuple[str, int]],
    *,
    node_id: int,
    ctx_router: str,
    gen_router: str,
    gen_tokids_ctxbytes: bool = False,
    gen_strip_message_history: bool = False,
) -> Any:
    """Assemble the ``DisaggServerConfig`` for one replica.

    Args:
        ctx_addrs / gen_addrs: ``(hostname, port)`` of every engine in this
            replica. An address is the only thing the disagg server is given
            about an engine.
        node_id: Must be distinct per replica. TRT-LLM's default is
            ``uuid.getnode() % 256``, documented as assuming a single disagg
            server per machine, and we run one per replica.
        ctx_router: Stateful, so a trajectory's turns keep reaching the
            prefill engine holding its prefix.
        gen_router: Stateless, so placement stays local to this replica and no
            coordinator process is needed.
    """
    from tensorrt_llm.llmapi.disagg_utils import (
        CtxGenServerConfig,
        DisaggServerConfig,
        RouterConfig,
    )

    server_configs = [
        CtxGenServerConfig(type="ctx", hostname=host, port=port)
        for host, port in ctx_addrs
    ] + [
        CtxGenServerConfig(type="gen", hostname=host, port=port)
        for host, port in gen_addrs
    ]

    config = DisaggServerConfig(
        server_configs=server_configs,
        ctx_router_config=RouterConfig(type=ctx_router),
        gen_router_config=RouterConfig(type=gen_router),
        node_id=node_id,
    )
    # Post-construction assignment, same as TRT-LLM's own YAML parser
    # (llmapi/disagg_utils.py extract_disagg_cfg): thins the decode leg so the
    # relay stops re-serializing a 30k-int id array and the full history.
    config.gen_tokids_ctxbytes = gen_tokids_ctxbytes
    config.gen_strip_message_history = gen_strip_message_history
    return config


# Request fields clients send for vLLM that TRT-LLM's ChatCompletionRequest
# does not declare. Its models are extra="forbid", so leaving them in means a
# 422/400 on every request. `required_prefix_token_ids` is the vLLM server's
# prefix-override extension (used by the MLPerf warmup); the TRT-LLM engine
# adapter derives the on-policy prefix from the assistant messages instead and
# ignores the top-level field, so dropping it here keeps both paths identical.
#
# `parallel_tool_calls` is not a vLLM extension but an OpenAI-standard
# chat-completions field; TRT-LLM's ChatCompletionRequest declares `tools` and
# `tool_choice` and stops there. It reaches us because a tool-use dataset can
# carry it in responses_create_params, which Gym's vllm_model proxy forwards
# verbatim into the chat-completions body. TRT-LLM has no knob for it either
# way, so dropping it leaves the engine's native behavior unchanged.
_GYM_ONLY_REQUEST_FIELDS = (
    "return_tokens_as_token_ids",
    "return_token_ids",
    "required_prefix_token_ids",
    "parallel_tool_calls",
)

# Prefix vLLM uses when asked to report tokens as ids, which NeMo-Gym parses.
_TOKEN_ID_PREFIX = "token_id:"

# Paths whose bodies are validated against TRT-LLM's extra="forbid" models.
_ADAPTED_PATHS = frozenset({"/v1/chat/completions", "/v1/completions"})


def generation_token_ids(choice: dict[str, Any]) -> Optional[list[int]]:
    """Generated token ids, from whichever declared field carries them.

    ``ChatCompletionResponseChoice.token_ids`` is declared since TRT-LLM
    ``f94eeb37`` and is the live path. On builds without it they ride in
    ``logprobs.content[].token`` using vLLM's ``token_id:N`` encoding, which is
    a declared string field and therefore survives the hop.
    """
    if choice.get("token_ids"):
        return list(choice["token_ids"])

    content = (choice.get("logprobs") or {}).get("content") or []
    ids = []
    for entry in content:
        token = entry.get("token") or ""
        if not token.startswith(_TOKEN_ID_PREFIX):
            return None
        ids.append(int(token[len(_TOKEN_ID_PREFIX) :]))
    return ids or None


def attach_rollout_fields(payload: dict[str, Any]) -> dict[str, Any]:
    """Re-attach, in place, the fields NeMo-Gym reads off ``choices[].message``.

    The counterpart of the aggregated path's ``msg_dict`` assignment in
    :mod:`trtllm_http_server`: there the engine answers Gym directly and writes
    the fields onto the message, here the engine had to route them through
    declared response fields to survive the disagg server's ``extra="forbid"``
    re-validation, so they are moved back. The two must agree field for field --
    a message missing ``generation_token_ids`` is skipped outright by
    ``nemo_gym.py``, silently dropping that turn's training data -- which is why
    this lives at module level with no ``tensorrt_llm`` import in its way.
    """
    choices = payload.get("choices") or []
    if not choices:
        return payload

    choice = choices[0]
    message = choice.get("message")
    if not isinstance(message, dict):
        return payload

    if payload.get("prompt_token_ids") is not None:
        message["prompt_token_ids"] = payload["prompt_token_ids"]

    token_ids = generation_token_ids(choice)
    if token_ids is not None:
        message["generation_token_ids"] = token_ids

    content = (choice.get("logprobs") or {}).get("content")
    if content:
        message["generation_log_probs"] = [entry.get("logprob") for entry in content]

    return payload


class _DropGymOnlyRequestFields:
    """ASGI middleware stripping the vLLM-only fields from request bodies.

    Deliberately raw ASGI rather than a Starlette ``BaseHTTPMiddleware``: that
    class passes the downstream app its own captured receive channel, so
    reassigning ``request._receive`` never reaches FastAPI's validation and the
    request is rejected anyway. Replacing ``receive`` here is what the route
    actually reads.
    """

    def __init__(self, app: Any, tokenize_fn: Any = None) -> None:
        self.app = app
        # Phase-2 frontend tokenize: async callable(payload) -> b64 ids or
        # None. Runs here because this middleware already pays the
        # loads/dumps round trip for every body.
        self._tokenize_fn = tokenize_fn

    async def __call__(self, scope: Any, receive: Any, send: Any) -> None:
        if scope.get("type") != "http" or scope.get("path") not in _ADAPTED_PATHS:
            await self.app(scope, receive, send)
            return

        chunks: list[bytes] = []
        while True:
            message = await receive()
            if message["type"] == "http.disconnect":
                return
            chunks.append(message.get("body", b""))
            if not message.get("more_body", False):
                break
        body = b"".join(chunks)

        try:
            payload = json.loads(body)
        except ValueError:
            payload = None

        mutated = False
        if isinstance(payload, dict) and any(
            field in payload for field in _GYM_ONLY_REQUEST_FIELDS
        ):
            for field in _GYM_ONLY_REQUEST_FIELDS:
                payload.pop(field, None)
            mutated = True
        if (
            self._tokenize_fn is not None
            and isinstance(payload, dict)
            and payload.get("messages")
            and "prompt_token_ids_b64" not in payload
            and "prompt_token_ids" not in payload
            and payload.get("disaggregated_params") is None
        ):
            # Inbound gym request (the engine-facing legs carry
            # disaggregated_params and never traverse this app). Attach the
            # rendered+spliced prompt ids so the ctx adapter skips its
            # chat-template work entirely; prompt_token_ids_b64 is a declared
            # request field end-to-end.
            try:
                b64 = await self._tokenize_fn(payload)
            except Exception:  # noqa: BLE001 - fall back to adapter-side tokenize
                logger.exception(
                    "frontend tokenize failed; falling back to adapter-side"
                )
                b64 = None
            if b64 is not None:
                payload["prompt_token_ids_b64"] = b64
                mutated = True
        if mutated:
            body = json.dumps(payload).encode()
        # Content-Length must follow the body when it changed; a stale value
        # makes any proxy in front of this server truncate or hang.
        headers = [
            (name, value)
            for name, value in scope["headers"]
            if name.lower() != b"content-length" or not mutated
        ]
        if mutated:
            headers.append((b"content-length", str(len(body)).encode()))
        scope = {**scope, "headers": headers}

        delivered = False

        async def _receive() -> dict[str, Any]:
            nonlocal delivered
            if delivered:
                return {"type": "http.disconnect"}
            delivered = True
            return {"type": "http.request", "body": body, "more_body": False}

        await self.app(scope, _receive, send)


def _build_adaptor_class() -> type:
    """Build ``OpenAIDisaggServerAdaptor`` lazily.

    Deferred so importing this module does not require tensorrt_llm.
    """
    import aiohttp
    from fastapi import HTTPException, Request, Response
    from fastapi.responses import JSONResponse
    from tensorrt_llm.serve.openai_disagg_server import OpenAIDisaggServer
    from tensorrt_llm.serve.openai_protocol import (
        ChatCompletionRequest,
        UCompletionRequest,
    )

    from nemo_rl.models.generation.trtllm.trtllm_http_server import (
        _chat_completion_request_cls,
    )

    chat_request_cls = _chat_completion_request_cls()

    class OpenAIDisaggServerAdaptor(OpenAIDisaggServer):
        """``OpenAIDisaggServer`` speaking NeMo-Gym's dialect at both edges.

        The disagg server validates strictly in both directions -- requests into
        ``ChatCompletionRequest``, engine responses into
        ``ChatCompletionResponse``, both ``extra="forbid"``. NeMo-Gym, which was
        written against vLLM, sends one request field TRT-LLM does not declare
        and reads rollout fields that are not part of the OpenAI schema. This
        subclass reconciles the two without touching either side:

        * inbound -- drop the vLLM-only request fields before FastAPI validates
        * outbound -- re-attach the rollout fields Gym reads off the message

        Note the outbound translation only moves fields that already survived
        the engine -> disagg-server hop. It cannot rescue a field the engine
        emitted that ``ChatCompletionResponse`` does not declare; those have to
        travel in a declared field (see ``generation_token_ids``).
        """

        def __init__(self, *args: Any, **kwargs: Any) -> None:
            self._tokenize_fn = kwargs.pop("tokenize_fn", None)
            self._capture_host = kwargs.pop("capture_host", None)
            super().__init__(*args, **kwargs)
            self._uvicorn: Any = None
            self._install_request_adaptor()

        async def __call__(self, host: str, port: int, sockets: Any = None) -> None:
            """Serve, keeping a handle on uvicorn so shutdown can stop it.

            The base class builds its ``uvicorn.Server`` as a local, so there is
            nothing to signal ``should_exit`` on otherwise.
            """
            import uvicorn

            config = uvicorn.Config(
                self.app, host=host, port=port, log_level="info", timeout_keep_alive=10
            )
            self._uvicorn = uvicorn.Server(config)
            await self._uvicorn.serve(sockets=sockets)

        def request_shutdown(self) -> None:
            if self._uvicorn is not None:
                self._uvicorn.should_exit = True

        # -------------------------------------------------------------- #
        #  Inbound
        # -------------------------------------------------------------- #

        def _install_request_adaptor(self) -> None:
            # Pure ASGI, not @app.middleware("http"): BaseHTTPMiddleware hands
            # the downstream app the receive channel it captured itself, so
            # rewriting request._receive there is invisible to FastAPI's
            # validation and every request still fails with extra_forbidden.
            # Wrapping receive at the ASGI layer is what actually replaces the
            # body the route sees.
            self.app.add_middleware(
                _DropGymOnlyRequestFields, tokenize_fn=self._tokenize_fn
            )
            # Added last, so outermost: capture pins the prompt ids before the
            # middleware above would render them.
            if self._capture_host is not None:
                self.app.add_middleware(
                    TokenCaptureMiddleware,
                    host=self._capture_host,
                    tokenize_fn=self._tokenize_fn,
                )

        # -------------------------------------------------------------- #
        #  Errors
        # -------------------------------------------------------------- #

        def _handle_exception(self, exception: BaseException) -> None:
            """Pass a downstream 4xx through with the engine's error text intact.

            The base already re-raises an engine 4xx with its status, but it
            replaces the text: ``_upstream_error_message`` only unwraps
            ``{"error": {"message": ...}}`` or ``{"message": ...}``, and
            ``trtllm_http_server`` rejects with ``{"error": "<text>"}``. That
            text is how Gym recognizes the ``context length exceeded`` guard,
            so without this override the same rejection is classified as
            overflow on the aggregated path but not under disaggregation, and
            Gym's masking statistics stop being comparable between the two.
            """
            if (
                isinstance(exception, aiohttp.ClientResponseError)
                and 400 <= exception.status < 500
            ):
                self._perf_metrics_collector.http_exceptions.inc()
                raise HTTPException(
                    status_code=exception.status, detail=exception.message
                )
            super()._handle_exception(exception)

        # -------------------------------------------------------------- #
        #  Outbound
        # -------------------------------------------------------------- #

        def _wrap_entry_point(
            self, entry_point: Any, request_type: type = UCompletionRequest
        ) -> Any:
            if request_type is ChatCompletionRequest:
                request_type = chat_request_cls
            inner = super()._wrap_entry_point(entry_point, request_type)

            async def wrapper(req: request_type, raw_req: Request) -> Response:  # type: ignore[valid-type]
                response = await inner(req, raw_req)
                if req.stream or not isinstance(response, JSONResponse):
                    return response
                # The translation itself is module-level and tensorrt_llm-free
                # so it can be unit-tested against the exact payload
                # trtllm_http_server emits; only the JSONResponse re-wrap
                # belongs to this subclass.
                return JSONResponse(
                    content=attach_rollout_fields(json.loads(bytes(response.body))),
                    status_code=response.status_code,
                )

            return wrapper

    return OpenAIDisaggServerAdaptor


def _build_frontend_tokenizer(
    model_name: str,
    server_template_kwargs: dict[str, Any],
    chat_template: Optional[str] = None,
) -> Any:
    """Async ``payload -> b64 prompt ids`` using the adapters' exact pipeline.

    Loads the tokenizer and HF config the same way the engine adapters do
    (``AutoTokenizer/AutoConfig.from_pretrained(model_name,
    trust_remote_code=True)``) and renders through the shared
    ``build_spliced_prompt_ids`` -- the ids must be bit-identical to what the
    ctx adapter would compute, since a divergence silently trains on
    off-policy tokens (the adapter shadow-validates a sample under
    NRL_TRTLLM_TOKENIZE_SHADOW_RATE).
    """
    import base64

    import numpy as np
    from transformers import AutoConfig, AutoTokenizer, GenerationConfig

    from nemo_rl.models.generation.trtllm.trtllm_http_server import (
        build_spliced_prompt_ids,
        normalize_chat_inputs,
        resolve_eos_token_ids,
    )

    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    model_config = AutoConfig.from_pretrained(model_name, trust_remote_code=True)
    # Same turn-ending set the engine adapter splices with.
    try:
        generation_eos = GenerationConfig.from_pretrained(model_name).eos_token_id
    except OSError:
        generation_eos = None
    eos_token_ids = resolve_eos_token_ids(tokenizer, None, generation_eos)
    thinking_markers = thinking_marker_ids(tokenizer)

    async def _tokenize(
        payload: dict[str, Any], *, required_prefix_ids: Optional[list[int]] = None
    ) -> str:
        # The ctx adapter renders these ids verbatim, so normalize exactly as
        # it would have before rendering: tools reach the template as
        # {"type": "function", "function": ...}, not in Gym's key order.
        messages, tools = normalize_chat_inputs(
            payload.get("messages") or [], payload.get("tools")
        )
        per_request = payload.get("chat_template_kwargs") or {}
        effective = {**server_template_kwargs, **per_request}
        ids = await build_spliced_prompt_ids(
            messages,
            tools,
            tokenizer,
            model_config,
            effective,
            eos_token_ids,
            chat_template=chat_template,
            required_prefix_ids=required_prefix_ids,
            thinking_markers=thinking_markers,
        )
        return base64.b64encode(np.asarray(ids, dtype=np.int32).tobytes()).decode()

    return _tokenize


def start_server(
    config: Any,
    host: str = "0.0.0.0",
    port: int = 0,
    req_timeout_secs: int = 1800,
    tokenize_fn: Any = None,
    capture_host: Optional[TrtllmCaptureHost] = None,
) -> "tuple[threading.Thread, str, Any]":
    """Start the disagg server in a daemon thread and return (thread, base_url, server).

    ``capture_host`` installs token capture around the chat route; it needs
    ``tokenize_fn``, which renders the exact prompt the capture admits.
    """
    if capture_host is not None and tokenize_fn is None:
        raise ValueError("token capture on the disagg frontend requires tokenize_fn")
    import asyncio

    from nemo_rl.distributed.virtual_cluster import (
        _get_free_port_local,
        _get_node_ip_local,
    )

    if port == 0:
        port = _get_free_port_local()

    node_ip = _get_node_ip_local()
    base_url = f"http://{node_ip}:{port}/v1"

    # OpenAIDisaggServer.register_routes() builds a prometheus
    # MultiProcessCollector, which raises unless PROMETHEUS_MULTIPROC_DIR points
    # at a real directory. TRT-LLM's own entrypoint calls this helper first
    # (tensorrt_llm/commands/serve.py); we construct the server directly, so we
    # have to. It keeps the TemporaryDirectory alive in a module global, which
    # is also what stops it from being collected while the server runs.
    from tensorrt_llm._utils import set_prometheus_multiproc_dir

    set_prometheus_multiproc_dir()

    # coordinator_url=None: this server owns its routing state in-process.
    # Replicas are disjoint so there is nothing to coordinate across them, and
    # a stateless generation router places locally anyway.
    server = _build_adaptor_class()(
        config,
        req_timeout_secs=req_timeout_secs,
        coordinator_url=None,
        tokenize_fn=tokenize_fn,
        capture_host=capture_host,
    )

    def _run() -> None:
        # OpenAIDisaggServer.__call__ is a coroutine that runs uvicorn, so the
        # thread needs its own event loop. Frontend-saturation mitigations
        # mirror TRT-LLM's own serve entrypoint: uvloop when available, and
        # optionally GC off (tekit measured negligible growth over 200k
        # requests; the periodic gen-2 collections otherwise stall the whole
        # relay loop).
        import os

        try:
            import uvloop

            asyncio.set_event_loop_policy(uvloop.EventLoopPolicy())
        except ImportError:
            pass
        if os.environ.get("TRTLLM_DISAGG_SERVER_DISABLE_GC", "0") == "1":
            import gc

            gc.disable()
        asyncio.run(server(host, port))

    thread = threading.Thread(target=_run, daemon=True)
    thread.start()

    logger.info("TRT-LLM disagg server starting on %s", base_url)

    return thread, base_url, server


class _DisaggCaptureState:
    """Persists token-capture setup and weight version across frontend restarts."""

    def __init__(self) -> None:
        self._capture_setup: Optional[tuple[Any, str]] = None
        self._weight_version: Optional[int] = None

    def set_capture(self, dp_cfg: Any, staging_partition: str) -> None:
        self._capture_setup = (dp_cfg, staging_partition)

    def set_weight_version(self, version: int) -> None:
        self._weight_version = version

    def snapshot(self) -> tuple[Optional[tuple[Any, str]], Optional[int]]:
        return self._capture_setup, self._weight_version


@ray.remote(num_cpus=0, num_gpus=0)  # pragma: no cover
class DisaggCaptureStateActor(_DisaggCaptureState):
    """Ray actor holding frontend token-capture state across actor restarts."""

    pass


class DisaggServerActorImpl:
    """Hosts one replica's disagg server.

    Its own process rather than an engine worker's: this is the request hot path
    for the whole replica, and sharing a process with an engine would couple the
    replica's routing latency to that one engine's load -- two uvicorn loops plus
    the engine's generate thread pool contending for a single GIL. It holds no
    GPUs, so the isolation is cheap.

    Held separately from the ``@ray.remote``-wrapped :class:`DisaggServerActor`
    so it can be exercised without Ray.
    """

    def __init__(
        self,
        replica_idx: int,
        frontend_idx: int = 0,
        num_frontends: int = 1,
        port: int = 0,
        serve_args: Optional[dict[str, Any]] = None,
        capture_state: Any = None,
    ) -> None:
        self._replica_idx = replica_idx
        self._frontend_idx = frontend_idx
        self._num_frontends = num_frontends
        self._port = port
        self._thread: Optional[threading.Thread] = None
        self._server = None
        self._base_url: Optional[str] = None
        # Present only with frontend_tokenize, which renders the prompts it admits.
        self._capture: Optional[TrtllmCaptureHost] = None
        self._capture_state = capture_state
        # Serving from the constructor is what makes crash recovery work: Ray
        # re-runs __init__ on actor restart but never replays method calls, so
        # with a hard node pin and a deterministic port the restarted frontend
        # comes back at the SAME URL and Gym's sticky clients recover after
        # their 5xx retries. The empty router trie is a one-time cache-miss.
        if serve_args is not None:
            self._start_serving(**serve_args)

    def _read_capture_state(self) -> tuple[Optional[tuple[Any, str]], Optional[int]]:
        state = getattr(self, "_capture_state", None)
        if state is None:
            return None, None
        if hasattr(state.snapshot, "remote"):
            return ray.get(state.snapshot.remote())
        return state.snapshot()

    def _write_capture_setup(self, dp_cfg: Any, staging_partition: str) -> None:
        state = getattr(self, "_capture_state", None)
        if state is None:
            return
        if hasattr(state.set_capture, "remote"):
            ray.get(state.set_capture.remote(dp_cfg, staging_partition))
        else:
            state.set_capture(dp_cfg, staging_partition)

    def _write_weight_version(self, version: int) -> None:
        state = getattr(self, "_capture_state", None)
        if state is None:
            return
        if hasattr(state.set_weight_version, "remote"):
            ray.get(state.set_weight_version.remote(version))
        else:
            state.set_weight_version(version)

    def _start_serving(
        self,
        ctx_addrs: list[tuple[str, int]],
        gen_addrs: list[tuple[str, int]],
        *,
        ctx_router: str,
        gen_router: str,
        gen_tokids_ctxbytes: bool = False,
        gen_strip_message_history: bool = False,
        frontend_tokenize: bool = False,
        model_name: Optional[str] = None,
        default_chat_template_kwargs: Optional[dict[str, Any]] = None,
        chat_template: Optional[str] = None,
    ) -> None:
        # node_id keys the snowflake request-id mint (process_id is hardwired
        # to 0 without a coordinator, and time.monotonic() shares an origin
        # across processes on one node) -- distinct node_id per frontend is
        # what keeps ctx_request_ids disjoint. It also namespaces the router's
        # implicit conversation-id counter.
        config = build_config(
            ctx_addrs,
            gen_addrs,
            node_id=self._replica_idx * self._num_frontends + self._frontend_idx,
            ctx_router=ctx_router,
            gen_router=gen_router,
            gen_tokids_ctxbytes=gen_tokids_ctxbytes,
            gen_strip_message_history=gen_strip_message_history,
        )
        tokenize_fn = None
        if frontend_tokenize:
            assert model_name, "frontend_tokenize requires the model name"
            tokenize_fn = _build_frontend_tokenizer(
                model_name, default_chat_template_kwargs or {}, chat_template
            )
            self._capture = TrtllmCaptureHost()
            capture_setup, weight_version = self._read_capture_state()
            if capture_setup is not None:
                dp_cfg, staging_partition = capture_setup
                self._capture.setup(dp_cfg, staging_partition)
                if weight_version is not None:
                    self._capture.set_rollout_weight_version(weight_version)
        self._thread, self._base_url, self._server = start_server(
            config, port=self._port, tokenize_fn=tokenize_fn, capture_host=self._capture
        )

    def setup_token_capture(self, dp_cfg: Any, staging_partition: str) -> None:
        """Install token capture on this frontend's chat route.

        Args:
            dp_cfg: Data-plane config for the frontend's TransferQueue client.
            staging_partition: Partition that captured calls are staged in.
        """
        if self._capture is None:
            raise RuntimeError(
                "TRT-LLM token capture requires "
                "policy.generation.disaggregation.frontend_tokenize=true"
            )
        self._capture.setup(dp_cfg, staging_partition)
        self._write_capture_setup(dp_cfg, staging_partition)

    def set_rollout_weight_version(self, version: int) -> None:
        """Stamp calls this frontend admits from now on with ``version``."""
        if self._capture is None or not self._capture.installed:
            raise RuntimeError("token capture is not set up on this frontend")
        self._capture.set_rollout_weight_version(version)
        self._write_weight_version(version)

    def start(self) -> str:
        """Wait for the server to answer and return the URL NeMo-Gym will talk to.

        Serving is the constructor's job, not this method's -- that is what
        makes Ray actor restart replay it. A second entry point that could also
        start would be a silently *less* configured one (no frontend_tokenize,
        no model name, hardcoded routers), so the invariant is asserted instead
        of being papered over with a fallback.
        """
        assert self._base_url is not None, (
            "DisaggServerActorImpl must be constructed with serve_args; the "
            "constructor is what starts serving so Ray actor restart replays it."
        )
        wait_ready(self._base_url)
        # wait_ready cannot distinguish "my server is up" from "a server is up
        # on this host:port". uvicorn's bind failure calls sys.exit(1), which
        # only unwinds the daemon thread, so without this a port collision is
        # answered 200 by the winner and this replica advertises a URL it does
        # not own while its engines sit idle.
        assert self._thread is not None and self._thread.is_alive(), (
            f"disagg frontend {self._frontend_idx} for replica "
            f"{self._replica_idx} died while coming up at {self._base_url} "
            "(most likely its port was already bound on this node)"
        )

        logger.info(
            "disagg frontend %d/%d for replica %d ready at %s",
            self._frontend_idx,
            self._num_frontends,
            self._replica_idx,
            self._base_url,
        )
        return self._base_url

    def base_url(self) -> Optional[str]:
        return self._base_url

    def shutdown(self) -> bool:
        if self._server is not None:
            self._server.request_shutdown()
        self._server = None
        self._thread = None
        self._base_url = None
        return True


def wait_ready(base_url: str, timeout_s: float = 300.0) -> None:
    """Block until the disagg server answers /health.

    It reaches out to every engine in its pools on startup, so readiness lags
    the thread start by more than a socket bind.
    """
    import requests

    health = base_url.rsplit("/v1", 1)[0] + "/health"
    deadline = time.monotonic() + timeout_s
    while True:
        try:
            if requests.get(health, timeout=5).status_code == 200:
                return
        except Exception:
            pass
        if time.monotonic() > deadline:
            raise TimeoutError(
                f"disagg server at {base_url} did not become ready within {timeout_s}s"
            )
        time.sleep(0.5)


# No CPU reservation: a deferred load starts the frontends after NeMo-Gym has claimed
# its CPUs, and a node-pinned actor that finds none left would wait forever.
@ray.remote(num_cpus=0, num_gpus=0)  # pragma: no cover
class DisaggServerActor(DisaggServerActorImpl):
    """Ray actor wrapper around :class:`DisaggServerActorImpl`."""

    pass
