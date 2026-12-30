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

"""Chat-template kwargs must reach every consumer that renders a conversation.

The async HTTP server builds three objects that each render chat messages:
OnlineRenderer, OpenAIServingChat and ServingTokenization. They do not share
one copy -- the chat serving builds its reasoning parser from its own, and the
tokenize path passes its own into preprocess_chat -- so a value handed to only
one makes /tokenize render differently from /v1/chat/completions on the same
conversation.

These tests drive the real _setup_vllm_openai_api_server against a fake vLLM
module tree, inspect consumer configuration, and exercise captured raw responses.
"""

import asyncio
import sys
import threading
import types
from collections.abc import AsyncIterator
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import pytest
import torch
from pydantic import BaseModel, ConfigDict

from nemo_rl.data.captured_media import capture_processed_media
from nemo_rl.models.generation import vllm as vllm_generation_pkg
from nemo_rl.models.generation.prefix_recovery import NoPrefixRecovery
from nemo_rl.models.generation.prefix_recovery.recovery import _ResolvedGenerationCut
from nemo_rl.models.generation.vllm import utils as vllm_utils
from nemo_rl.models.generation.vllm.vllm_worker_async import (
    VllmAsyncGenerationWorkerImpl,
    _AsyncLLMHTTPClient,
)

# The server subclasses each of these (NeMoRLOnlineRenderer, and so on), so the
# recording list is bound explicitly rather than looked up through the instance.
# A class attribute would be shadowed by the subclass and the construction would
# be recorded somewhere the assertions never look.
_BUILT: dict[str, list] = {"renderer": [], "chat": [], "tokenize": []}
_CHAT_SERVER = "nemo_rl.models.generation.vllm.chat_server"
_PROMPT_AND_CAPTURE = "nemo_rl.models.generation.vllm.prompt_and_capture"


def _recorder(slot: str):
    class _Stub:
        def __init__(self, **kwargs):
            self.kwargs = kwargs
            _BUILT[slot].append(self)

    return _Stub


_OnlineRenderer = _recorder("renderer")


class _OpenAIServingChat(_recorder("chat")):
    async def chat_completion_full_generator(
        self,
        request,
        result_generator,
        request_id=None,
        model_name=None,
        conversation=None,
        tokenizer=None,
        request_metadata=None,
        parser=None,
        mm_token_counts=None,
    ):
        """vLLM 0.29's parameters, which setup checks; tests patch the body."""
        raise NotImplementedError


_ServingTokenization = _recorder("tokenize")


class _FakeApp:
    """Minimal FastAPI stand-in: the server only registers routes on it."""

    def __init__(self):
        self.routes = []

    def _register(self, path):
        def decorator(fn):
            self.routes.append((path, fn))
            return fn

        return decorator

    def post(self, path, **_kwargs):
        return self._register(path)

    def exception_handler(self, _error_type):
        return lambda fn: fn

    def get(self, path, **_kwargs):
        return self._register(path)


def _install_fake_vllm(monkeypatch):
    """Stub exactly the vLLM surface _setup_vllm_openai_api_server imports."""
    # chat_server imports vLLM at module level: drop the cached copy (and the
    # package attribute an earlier import set) so the server is built against
    # these fakes; monkeypatch restores both afterwards.
    for module_name, attribute in (
        (_CHAT_SERVER, "chat_server"),
        (_PROMPT_AND_CAPTURE, "prompt_and_capture"),
    ):
        monkeypatch.setitem(sys.modules, module_name, None)
        del sys.modules[module_name]
        monkeypatch.delattr(vllm_generation_pkg, attribute, raising=False)
    for name in (
        "vllm",
        "vllm.entrypoints",
        "vllm.entrypoints.openai",
        "vllm.entrypoints.openai.chat_completion",
        "vllm.entrypoints.openai.engine",
        "vllm.entrypoints.openai.models",
        "vllm.entrypoints.serve",
        "vllm.entrypoints.serve.engine",
        "vllm.entrypoints.serve.exception_handling",
        "vllm.entrypoints.serve.tokenize",
        "vllm.entrypoints.serve.utils",
        "vllm.reasoning",
        "vllm.renderers",
        "vllm.tool_parsers",
        "vllm.v1",
        "vllm.v1.engine",
    ):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))

    def module(name, **attrs):
        mod = types.ModuleType(name)
        for key, value in attrs.items():
            setattr(mod, key, value)
        monkeypatch.setitem(sys.modules, name, mod)

    def placeholder(name):
        return type(name, (), {})

    module(
        "vllm.renderers.chat_utils.chat_template",
        load_chat_template=MagicMock(return_value=None),
    )
    module(
        "vllm.entrypoints.openai.chat_completion.protocol",
        # A pydantic model that keeps unknown fields, as vLLM's request models are.
        ChatCompletionRequest=type(
            "ChatCompletionRequest",
            (BaseModel,),
            {
                "model_config": ConfigDict(extra="allow"),
                # What vLLM's rule for reasoning_ended reads off a request.
                "__annotations__": {"include_reasoning": bool},
                "include_reasoning": True,
                "_grammar_from_parser": False,
            },
        ),
        ChatCompletionResponse=placeholder("ChatCompletionResponse"),
    )
    module(
        "vllm.entrypoints.openai.chat_completion.serving",
        OpenAIServingChat=_OpenAIServingChat,
    )
    # vLLM 0.29 moved the engine protocol out of the openai package
    # (vllm-project/vllm#54492); NeMo-RL imports ErrorResponse from the new
    # location, the old one is kept for the openai-side consumers.
    module(
        "vllm.entrypoints.openai.engine.protocol",
        ErrorResponse=placeholder("ErrorResponse"),
    )
    module(
        "vllm.entrypoints.serve.engine.protocol",
        ErrorResponse=placeholder("ErrorResponse"),
    )
    module(
        "vllm.entrypoints.openai.models.protocol",
        BaseModelPath=lambda **kwargs: kwargs,
    )
    module(
        "vllm.entrypoints.openai.models.serving",
        OpenAIServingModels=MagicMock(),
    )
    module(
        "vllm.entrypoints.serve.tokenize.protocol",
        TokenizeChatRequest=placeholder("TokenizeChatRequest"),
        TokenizeCompletionRequest=placeholder("TokenizeCompletionRequest"),
        TokenizeResponse=placeholder("TokenizeResponse"),
    )
    module(
        "vllm.entrypoints.serve.tokenize.serving",
        ServingTokenization=_ServingTokenization,
    )
    module(
        "vllm.entrypoints.serve.utils.api_utils",
        with_cancellation=lambda handler: handler,
    )
    module("vllm.renderers.online_renderer", OnlineRenderer=_OnlineRenderer)
    module("vllm.renderers.hf", HfRenderer=placeholder("HfRenderer"))

    class ValidationError(ValueError):
        def __init__(self, message, **kwargs):
            super().__init__(message)

    module(
        "vllm.exceptions",
        VLLMValidationError=ValidationError,
        VLLMClientError=placeholder("VLLMClientError"),
        GracefulHTTPError=placeholder("GracefulHTTPError"),
    )
    module(
        "vllm.entrypoints.serve.exception_handling.error_response",
        create_error_response=MagicMock(),
    )
    module(
        "vllm.sampling_params",
        StructuredOutputsParams=placeholder("StructuredOutputsParams"),
    )
    module(
        "vllm.reasoning.abs_reasoning_parsers",
        ReasoningParserManager=type(
            "ReasoningParserManager", (), {"import_reasoning_parser": MagicMock()}
        ),
    )
    module(
        "vllm.tool_parsers.abstract_tool_parser",
        ToolParserManager=type(
            "ToolParserManager", (), {"import_tool_parser": MagicMock()}
        ),
    )
    module("vllm.v1.engine.async_llm", logger=MagicMock())

    for built in _BUILT.values():
        built.clear()


class _AdmittedRequests:
    """The capture registry's membership test, over requests admitted by ID."""

    def __init__(self, admitted: dict) -> None:
        self._admitted = admitted

    def __contains__(self, request) -> bool:
        return id(request) in self._admitted

    def get(self, request):
        return self._admitted.get(id(request))


def _build_server(
    monkeypatch, serving_chat_kwargs, *, capture_requests=(), app=None, tokenizer=None
):
    """Run the real server setup and hand back the three consumer stubs."""
    _install_fake_vllm(monkeypatch)

    worker = VllmAsyncGenerationWorkerImpl.__new__(VllmAsyncGenerationWorkerImpl)
    worker.cfg = {
        "temperature": 1.0,
        "top_p": 1.0,
        "vllm_cfg": {"http_server_serving_chat_kwargs": serving_chat_kwargs},
    }
    worker.llm = MagicMock(model_config="model-config", renderer="renderer")
    worker._http_engine_client = MagicMock(
        model_config="http-model-config", renderer=SimpleNamespace(tokenizer=tokenizer)
    )
    worker.llm_async_engine_args = MagicMock()
    worker.llm_async_engine_args.create_model_config.return_value = MagicMock(
        served_model_name="served-model", model="model-path"
    )
    worker._capture_registry = _AdmittedRequests(
        {id(request): None for request in capture_requests}
    )
    # Its hooks do nothing, as a worker without generation-prefix cuts.
    worker._prefix_recovery = NoPrefixRecovery()
    worker.routed_experts_dtype = torch.int16

    worker._setup_vllm_openai_api_server(app if app is not None else _FakeApp())
    assert _BUILT["chat"][0].kwargs["engine_client"] is worker._http_engine_client
    return _BUILT["renderer"], _BUILT["chat"], _BUILT["tokenize"]


def _serving_chat_without_capture_state(monkeypatch: Any) -> Any:
    """The real serving chat class, with no call admitted to capture."""
    _, chats, _ = _build_server(monkeypatch, {})
    serving = chats[0]
    serving.renderer = types.SimpleNamespace(tokenizer=None)
    monkeypatch.setattr(
        VllmAsyncGenerationWorkerImpl,
        "_return_routed_experts_enabled",
        lambda _self: False,
    )
    return serving


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "admitted,marker,stream,token_ids,default_token_ids,logprobs,bypass,invalid_raw",
    [
        (True, True, False, True, False, True, True, False),
        (True, True, False, None, True, True, True, False),
        (False, True, False, True, False, True, False, False),
        (False, False, False, True, False, True, False, False),
        (True, True, True, True, False, True, False, False),
        (True, True, False, False, True, True, False, False),
        (True, True, False, True, False, False, False, False),
        (True, True, False, True, False, True, True, True),
    ],
    ids=[
        "captured-raw",
        "server-default-token-ids",
        "unadmitted-marker",
        "ordinary",
        "streaming",
        "no-raw-arrays",
        "no-logprobs",
        "invalid-raw-logprobs",
    ],
)
async def test_captured_chat_logprobs_bypass(
    monkeypatch: Any,
    admitted: bool,
    marker: bool,
    stream: bool,
    token_ids: bool | None,
    default_token_ids: bool,
    logprobs: bool,
    bypass: bool,
    invalid_raw: bool,
) -> None:
    """Drive the real serving MRO and retain engine-native arrays unchanged."""
    monkeypatch.setattr(
        VllmAsyncGenerationWorkerImpl,
        "_return_routed_experts_enabled",
        lambda _self: False,
    )
    request = types.SimpleNamespace(
        ng_capture={} if marker else None,
        stream=stream,
        logprobs=logprobs,
        top_logprobs=0,
        # NeMoRLChatCompletionRequest's defaults for a call with no restored prefix.
        _restored_generation_token_ids=(),
        _restored_prompt_token_ids=(),
        _restored_prefix_terminal=None,
        return_tokens_as_token_ids=token_ids,
    )
    _, chats, _ = _build_server(
        monkeypatch, {}, capture_requests=[request] if admitted else []
    )
    serving = chats[0]
    serving.return_tokens_as_token_ids = default_token_ids
    serving.renderer = types.SimpleNamespace(tokenizer=None)
    original_request_fields = vars(request).copy()
    ordinary_logprobs = object()
    builder = MagicMock(return_value=ordinary_logprobs)
    monkeypatch.setattr(
        _OpenAIServingChat, "_create_chat_logprobs", builder, raising=False
    )

    async def format_response(
        self: Any,
        upstream_request: Any,
        results: AsyncIterator[Any],
        *args: Any,
        **kwargs: Any,
    ) -> Any:
        assert upstream_request is request
        async for output in results:
            final_output = output
        response_type = sys.modules[
            "vllm.entrypoints.openai.chat_completion.protocol"
        ].ChatCompletionResponse
        response = response_type()
        response.usage = None
        response.choices = [
            types.SimpleNamespace(
                index=0,
                message=types.SimpleNamespace(),
                logprobs=self._create_chat_logprobs(
                    token_ids=final_output.outputs[0].token_ids,
                    top_logprobs=final_output.outputs[0].logprobs,
                )
                if upstream_request.logprobs
                else None,
            )
        ]
        return response

    monkeypatch.setattr(
        _OpenAIServingChat,
        "chat_completion_full_generator",
        format_response,
        raising=False,
    )

    async def results() -> AsyncIterator[Any]:
        for token, probability in [(7, -0.5)]:
            yield types.SimpleNamespace(
                prompt_token_ids=[1, 2],
                outputs=[
                    types.SimpleNamespace(
                        index=0,
                        token_ids=[token],
                        logprobs=[
                            {}
                            if invalid_raw
                            else {token: types.SimpleNamespace(logprob=probability)}
                        ],
                        text="tail",
                        finish_reason="stop",
                        stop_reason=None,
                    )
                ],
            )

    if invalid_raw:
        with pytest.raises(RuntimeError, match="did not include the selected token"):
            await serving.chat_completion_full_generator(request, results())
        assert builder.call_count == 0
        return

    response = await serving.chat_completion_full_generator(request, results())
    choice = response.choices[0]
    assert (choice.logprobs is None) == (bypass or not logprobs)
    assert builder.call_count == (0 if bypass or not logprobs else 1)
    assert vars(request) == original_request_fields
    if logprobs and (token_ids if token_ids is not None else default_token_ids):
        assert choice.message.prompt_token_ids == [1, 2]
        assert choice.message.generation_token_ids == [7]
        assert choice.message.generation_log_probs == [-0.5]


@pytest.mark.asyncio
async def test_resumed_call_reports_usage_as_the_uninterrupted_call(monkeypatch):
    """The restored prefix the engine served as prompt is counted as completion.

    vLLM's parser sees the restored tokens before the tail, and the corrected
    usage reaches request_metadata, both bound by name.
    """
    serving = _serving_chat_without_capture_state(monkeypatch)
    serving.return_tokens_as_token_ids = False
    request = types.SimpleNamespace(
        ng_capture=None,
        stream=False,
        logprobs=False,
        top_logprobs=0,
        # Prompt [1, 2, 3]; the call resumed from generated prefix [4, 5].
        _restored_generation_token_ids=(4, 5),
        _restored_prompt_token_ids=(),
        _restored_prefix_terminal=None,
        return_tokens_as_token_ids=False,
    )

    class Parser:
        name = "hermes"

        def __init__(self) -> None:
            self.seen_token_ids: list[int] = []

        def parse(
            self, model_output, request, *, enable_auto_tools, model_output_token_ids
        ):
            self.seen_token_ids = list(model_output_token_ids)
            return model_output

    parser = Parser()
    request_metadata = types.SimpleNamespace(final_usage_info=None)

    async def format_response(self, upstream_request, results, *args, **kwargs):
        async for _ in results:
            pass
        # As vLLM's full generator does: parse the tail, read other attributes.
        wrapped = kwargs["parser"]
        wrapped.parse(
            "tail",
            upstream_request,
            enable_auto_tools=True,
            model_output_token_ids=[6, 7],
        )
        assert wrapped.name == "hermes"
        response = sys.modules[
            "vllm.entrypoints.openai.chat_completion.protocol"
        ].ChatCompletionResponse()
        response.choices = [types.SimpleNamespace(index=0, message=None, logprobs=None)]
        response.prompt_token_ids = [1, 2, 3, 4, 5]
        # vLLM's count: the prefix as prompt, the two-token tail as completion.
        response.usage = types.SimpleNamespace(
            prompt_tokens=5,
            completion_tokens=2,
            total_tokens=7,
            prompt_tokens_details=None,
        )
        return response

    monkeypatch.setattr(
        _OpenAIServingChat,
        "chat_completion_full_generator",
        format_response,
        raising=False,
    )

    async def results() -> AsyncIterator[Any]:
        yield types.SimpleNamespace(
            prompt_token_ids=[1, 2, 3, 4, 5],
            outputs=[
                types.SimpleNamespace(
                    index=0,
                    token_ids=[6, 7],
                    logprobs=None,
                    text="tail",
                    finish_reason="stop",
                    stop_reason=None,
                )
            ],
        )

    response = await serving.chat_completion_full_generator(
        request, results(), request_metadata=request_metadata, parser=parser
    )

    assert parser.seen_token_ids == [4, 5, 6, 7]
    assert request_metadata.final_usage_info is response.usage
    usage = response.usage
    assert (usage.prompt_tokens, usage.completion_tokens, usage.total_tokens) == (
        3,
        4,
        7,
    )
    assert response.prompt_token_ids == [1, 2, 3]


@pytest.mark.parametrize(
    "serving_chat_kwargs",
    [
        {"default_chat_template_kwargs": {"enable_thinking": False}},
        {"chat_template_kwargs": {"enable_thinking": False}},
    ],
    ids=["native-name", "legacy-name"],
)
def test_both_spellings_reach_all_three_consumers(monkeypatch, serving_chat_kwargs):
    renderer, serving_chat, tokenization = _build_server(
        monkeypatch, dict(serving_chat_kwargs)
    )

    expected = {"enable_thinking": False}
    assert renderer[0].kwargs["default_chat_template_kwargs"] == expected
    assert serving_chat[0].kwargs["default_chat_template_kwargs"] == expected
    assert tokenization[0].kwargs["default_chat_template_kwargs"] == expected


def test_legacy_spelling_does_not_survive_into_serving_chat(monkeypatch):
    """The legacy key must be renamed, not merely read.

    The kwargs bag is splatted into OpenAIServingChat, which rejects an
    argument it does not declare, so leaving chat_template_kwargs behind is a
    TypeError at construction.
    """
    _, serving_chat, _ = _build_server(
        monkeypatch, {"chat_template_kwargs": {"enable_thinking": False}}
    )

    assert "chat_template_kwargs" not in serving_chat[0].kwargs


def test_native_spelling_wins_and_legacy_is_dropped(monkeypatch):
    """Both spellings present: native wins, legacy is removed.

    Reading these as ``pop(native) or pop(legacy)`` short-circuits on a truthy
    native value and leaves the legacy key in the bag.
    """
    _, serving_chat, _ = _build_server(
        monkeypatch,
        {
            "default_chat_template_kwargs": {"enable_thinking": True},
            "chat_template_kwargs": {"enable_thinking": False},
        },
    )

    chat_kwargs = serving_chat[0].kwargs
    assert chat_kwargs["default_chat_template_kwargs"] == {"enable_thinking": True}
    assert "chat_template_kwargs" not in chat_kwargs


def test_absent_kwargs_render_as_empty_dict(monkeypatch):
    """Neither spelling given: consumers get {} rather than None.

    preprocess_chat splats this, so None raises instead of letting the template
    apply its own defaults.
    """
    renderer, _, tokenization = _build_server(monkeypatch, {})

    assert renderer[0].kwargs["default_chat_template_kwargs"] == {}
    assert tokenization[0].kwargs["default_chat_template_kwargs"] == {}


@pytest.mark.vllm
def test_capture_bypasses_upstream_route_encoding_without_changing_plain_requests(
    monkeypatch,
):
    """Run the installed vLLM response generator with interleaved requests."""
    # Optional runtime: the existing scaffold replaces server initialization,
    # but this regression must execute vLLM's real superclass conversion.
    serving = pytest.importorskip("vllm.entrypoints.openai.chat_completion.serving")
    from vllm.entrypoints.openai.chat_completion.protocol import (
        ChatCompletionRequest,
        ChatCompletionResponse,
    )
    from vllm.outputs import CompletionOutput, RequestOutput

    class ServingWithoutEngine(serving.OpenAIServingChat):
        def __init__(self, **kwargs):
            self.kwargs = kwargs
            _BUILT["chat"].append(self)
            self.response_role = "assistant"
            self.return_tokens_as_token_ids = True
            self.parser_cls = None
            self.enable_auto_tools = False
            self._include_reasoning_tokens_details = False
            self.enable_prompt_tokens_details = False
            self.enable_per_request_metrics = False
            self.enable_log_outputs = False
            self.system_fingerprint = None

    real_install = _install_fake_vllm

    def install_with_real_response_type(monkeypatch):
        real_install(monkeypatch)
        monkeypatch.setattr(
            sys.modules["vllm.entrypoints.openai.chat_completion.protocol"],
            "ChatCompletionResponse",
            ChatCompletionResponse,
        )

    monkeypatch.setattr(
        sys.modules[__name__], "_OpenAIServingChat", ServingWithoutEngine
    )
    monkeypatch.setattr(
        sys.modules[__name__], "_install_fake_vllm", install_with_real_response_type
    )
    upstream_encode = MagicMock(wraps=serving.numpy2base64)
    rl_encode = MagicMock(wraps=vllm_utils.encode_routed_experts)
    monkeypatch.setattr(serving, "numpy2base64", upstream_encode)
    monkeypatch.setattr(vllm_utils, "encode_routed_experts", rl_encode)

    requests = [
        ChatCompletionRequest(
            model="model", messages=[{"role": "user", "content": "x"}], logprobs=False
        )
        for _ in range(2)
    ]
    for request in requests:
        # NeMoRLChatCompletionRequest's defaults for a call with no restored prefix.
        request._restored_generation_token_ids = ()
        request._restored_prompt_token_ids = ()
        request._restored_prefix_terminal = None
    _, chats, _ = _build_server(monkeypatch, {}, capture_requests=[requests[0]])
    chat = chats[0]
    chat.renderer = types.SimpleNamespace(tokenizer=None)
    results = []
    for request_index in range(2):
        per_request = []
        for step in range(2):
            routes = torch.tensor(
                [[[request_index * 10 + step, request_index * 10 + step + 1]]],
                dtype=torch.int16,
            ).numpy()
            output = CompletionOutput(
                index=0,
                text="answer",
                token_ids=[22],
                cumulative_logprob=None,
                logprobs=None,
                routed_experts=routes,
                finish_reason="stop",
            )
            per_request.append(
                RequestOutput(
                    request_id=str(request_index),
                    prompt="x",
                    prompt_token_ids=[10],
                    prompt_logprobs=None,
                    outputs=[output],
                    finished=True,
                )
            )
        results.append(per_request)

    async def respond(index):
        async def generate():
            for result in results[index]:
                await asyncio.sleep(0)
                yield result

        return await chat.chat_completion_full_generator(
            requests[index],
            generate(),
            str(index),
            "model",
            [],
            None,
            types.SimpleNamespace(),
        )

    async def respond_both():
        return await asyncio.gather(respond(0), respond(1))

    capture_response, plain_response = asyncio.run(respond_both())

    # Both upstream's numpy codec and RL's envelope codec run only for the
    # plain request, even though capture is installed on the shared worker.
    upstream_encode.assert_called_once()
    assert upstream_encode.call_args.args[0] is results[1][-1].outputs[0].routed_experts
    rl_encode.assert_called_once()
    assert capture_response.choices[0].routed_experts is None
    native = capture_response.choices[0].message.routed_experts
    torch.testing.assert_close(
        native, torch.tensor([[[1, 2]], [[-1, -1]]], dtype=torch.int16)
    )
    assert isinstance(plain_response.choices[0].routed_experts, str)
    assert isinstance(plain_response.choices[0].message.routed_experts, str)
    # The wrapper must not clear the engine's originals or copy their buffers.
    for request_index, per_request in enumerate(results):
        for step, result in enumerate(per_request):
            assert result.outputs[0].routed_experts.tolist() == [
                [[request_index * 10 + step, request_index * 10 + step + 1]]
            ]


@pytest.mark.parametrize(
    "capture_media,prefix,expected_turn",
    [
        (False, [10, 77, 31, 2], [10, 77, 31, 2]),
        (True, [10, 77, 31, 2], [10, 77, 31, 2]),
        (False, [], [10, 31, 2]),
        pytest.param(True, [10, 77, 80], [10, 77, 80, 31, 2], id="thinking-cutoff"),
    ],
)
def test_prefix_splice_remaps_image_once(
    monkeypatch, capture_media, prefix, expected_turn
):
    """Captured and ordinary requests must use the same final image positions."""

    @dataclass(frozen=True)
    class Span:
        offset: int
        length: int
        is_embed: object = None

    template_tokens = [10, 31, 2, 11, 18, 18, 12]
    image_offset = len(expected_turn) + 1
    prompt = {
        "prompt_token_ids": template_tokens,
        "mm_placeholders": {"image": [Span(4, 2)]},
        "mm_kwargs": {
            "image": [
                SimpleNamespace(
                    get_data=lambda: {
                        # One 1x2 image, patch-packed with patch size 1.
                        "pixel_values_flat": torch.zeros(2, 3),
                        "imgs_sizes": torch.tensor([1, 2]),
                        "num_tokens_per_image": 2,
                    }
                )
            ]
        },
    }
    captured = []
    admission = (
        SimpleNamespace(
            mode="token_in",
            prev_len=len(prefix),
            request_replay=None,
            generation_cut=None,
        )
        if capture_media
        else None
    )

    async def preprocess(self, *, messages, **kwargs):
        rendered = (
            deepcopy(prompt)
            if len(messages) == 2
            else {
                "prompt_token_ids": [10, 31, 2],
            }
        )
        return (None, [rendered])

    def capture(
        self, engine_prompt, *, admission, splice=None, verify_retained_media=False
    ):
        assert not verify_retained_media
        if not capture_media:
            return None
        media = capture_processed_media(
            engine_prompt,
            prev_len=admission.prev_len,
            splice=splice,
            patch_size=1,
        )
        captured.append(media)
        return media

    monkeypatch.setattr(_OnlineRenderer, "preprocess_chat", preprocess, raising=False)
    monkeypatch.setattr(
        VllmAsyncGenerationWorkerImpl, "_capture_media", capture_media, raising=False
    )
    monkeypatch.setattr(
        VllmAsyncGenerationWorkerImpl,
        "_capture_admission",
        lambda self, request: admission,
    )
    monkeypatch.setattr(
        VllmAsyncGenerationWorkerImpl,
        "_resolve_admission_prefix",
        lambda self, admission: prefix,
    )
    monkeypatch.setattr(
        VllmAsyncGenerationWorkerImpl, "_capture_request_media", capture
    )
    monkeypatch.setattr(
        VllmAsyncGenerationWorkerImpl, "_begin_request_capture", MagicMock()
    )
    tokenizer = SimpleNamespace(
        eos_token_id=2,
        get_added_vocab=MagicMock(
            return_value={
                "<|im_start|>": 10,
                "<think>": 77,
                "</think>": 31,
                "<|im_end|>": 2,
            }
        ),
    )
    renderers, _, _ = _build_server(monkeypatch, {}, tokenizer=tokenizer)
    renderer = renderers[0]
    renderer.renderer = SimpleNamespace(tokenizer=tokenizer)
    renderer.model_config = SimpleNamespace(max_model_len=64)
    request = SimpleNamespace(required_prefix_token_ids=prefix)
    request.model_copy = lambda **kwargs: request
    result = asyncio.run(
        renderer.preprocess_chat(
            request,
            [{"role": "assistant"}, {"role": "tool"}],
            None,
            None,
            {},
        )
    )

    engine_prompt = result[1][0]
    tokenizer.get_added_vocab.assert_called_once_with()
    assert engine_prompt["prompt_token_ids"] == [*expected_turn, 11, 18, 18, 12]
    assert engine_prompt["mm_placeholders"]["image"][0].offset == (image_offset)
    if capture_media:
        assert captured[0].items[0].placeholder_offset == image_offset


@pytest.mark.parametrize("capture_media", [False, True])
def test_admission_prefix_and_media_run_on_the_capture_read_pool(
    monkeypatch, capture_media
):
    """The prefix read uses the read pool; the media step does too unless media capture is off."""
    threads = {}
    admission = SimpleNamespace(
        mode="token_in", prev_len=3, request_replay=None, generation_cut=None
    )

    async def preprocess(self, *, messages, **kwargs):
        return None, [{"prompt_token_ids": [10, 31, 2, 11]}]

    def resolve_prefix(self, admission):
        threads["prefix"] = threading.current_thread().name
        return [10, 31, 2]

    def capture(self, engine_prompt, **kwargs):
        threads["media"] = threading.current_thread().name
        return None

    read_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="nrl-capture-read")
    monkeypatch.setattr(_OnlineRenderer, "preprocess_chat", preprocess, raising=False)
    monkeypatch.setattr(
        VllmAsyncGenerationWorkerImpl, "_capture_media", capture_media, raising=False
    )
    monkeypatch.setattr(
        VllmAsyncGenerationWorkerImpl, "_capture_read_executor", read_pool
    )
    monkeypatch.setattr(
        VllmAsyncGenerationWorkerImpl, "_capture_admission", lambda self, r: admission
    )
    monkeypatch.setattr(
        VllmAsyncGenerationWorkerImpl, "_resolve_admission_prefix", resolve_prefix
    )
    monkeypatch.setattr(
        VllmAsyncGenerationWorkerImpl, "_capture_request_media", capture
    )
    monkeypatch.setattr(
        VllmAsyncGenerationWorkerImpl, "_begin_request_capture", MagicMock()
    )
    renderers, _, _ = _build_server(monkeypatch, {})
    renderer = renderers[0]
    renderer.renderer = SimpleNamespace(tokenizer=SimpleNamespace(eos_token_id=2))
    renderer.model_config = SimpleNamespace(max_model_len=64)
    request = SimpleNamespace(required_prefix_token_ids=None)
    request.model_copy = lambda **kwargs: request
    try:
        asyncio.run(
            renderer.preprocess_chat(
                request, [{"role": "assistant"}, {"role": "tool"}], None, None, {}
            )
        )
    finally:
        read_pool.shutdown()

    assert threads["prefix"].startswith("nrl-capture-read")
    if capture_media:
        assert threads["media"].startswith("nrl-capture-read")
    else:
        # Inline on the event loop: no thread hop when only the prompt is checked.
        assert threads["media"] == threading.current_thread().name


@pytest.mark.parametrize("overflows", [False, True])
@pytest.mark.parametrize("failure_stage", ["capture", "remap"])
def test_prefix_overflow_precedes_media_validation(
    monkeypatch, overflows, failure_stage
):
    """An overflowing exact prefix must retain the normal context-length error."""
    app = _FakeApp()

    async def preprocess(self, *, messages, **kwargs):
        prompt = {"prompt_token_ids": [10, 31, 2]}
        if len(messages) == 2:
            prompt = {
                "prompt_token_ids": [10, 31, 2, 11, 18, 18, 12],
                "mm_placeholders": {"image": [SimpleNamespace(offset=4, length=2)]},
            }
        return None, [prompt]

    monkeypatch.setattr(_OnlineRenderer, "preprocess_chat", preprocess, raising=False)
    monkeypatch.setattr(
        VllmAsyncGenerationWorkerImpl, "_capture_media", False, raising=False
    )
    monkeypatch.setattr(
        VllmAsyncGenerationWorkerImpl,
        "_capture_admission",
        lambda self, request: SimpleNamespace(
            mode="text", request_replay=None, generation_cut=None
        ),
    )
    monkeypatch.setattr(
        VllmAsyncGenerationWorkerImpl, "_begin_request_capture", MagicMock()
    )
    capture = MagicMock(
        side_effect=ValueError("retiled media") if failure_stage == "capture" else None,
        return_value=None,
    )
    remap = MagicMock(side_effect=ValueError("retiled media"))
    monkeypatch.setattr(
        VllmAsyncGenerationWorkerImpl, "_capture_request_media", capture
    )
    renderers, _, _ = _build_server(monkeypatch, {}, app=app)
    # The server module was just imported against the fakes; patch that copy.
    monkeypatch.setattr(
        sys.modules[_PROMPT_AND_CAPTURE], "remap_multimodal_placeholders", remap
    )
    renderer = renderers[0]
    renderer.renderer = SimpleNamespace(tokenizer=SimpleNamespace(eos_token_id=2))
    renderer.model_config = SimpleNamespace(max_model_len=8 if overflows else 16)
    endpoint = next(fn for path, fn in app.routes if path == "/v1/chat/completions")
    request = endpoint.__annotations__["request"].model_construct(
        messages=[],
        required_prefix_token_ids=[10, 77, 31, 2],
        max_tokens=4,
        max_completion_tokens=None,
    )
    message = "maximum context length" if overflows else "retiled media"

    with pytest.raises(ValueError, match=message):
        asyncio.run(
            renderer.preprocess_chat(
                request, [{"role": "assistant"}, {"role": "tool"}], None, None, {}
            )
        )

    if overflows:
        capture.assert_not_called()
        remap.assert_not_called()
    else:
        capture.assert_called_once()
        assert remap.call_count == (failure_stage == "remap")


@pytest.mark.parametrize(
    ("prefix_tokens", "max_tokens", "min_tokens", "terminal"),
    [
        # Two of six tokens restored: the tail may decode four, and owes two more.
        (2, 4, 2, None),
        # The restored prefix already used the whole budget: decode one token
        # the response drops, with no minimum.
        (6, 1, 0, "output_limit"),
    ],
)
def test_restored_call_reaches_the_engine_with_the_remaining_budget(
    monkeypatch, prefix_tokens, max_tokens, min_tokens, terminal
):
    """The engine sees the durable prefix as prompt and only what is left to decode.

    The restored routes and sampler top-k reach the call's capture, and a
    finished prefix answers with its restored routes: native and Dynamo both
    restore through start_capture.
    """
    app = _FakeApp()
    conversation = [10, 31, 2]
    # The cut's rows: the generated tokens, with one non-generated token that
    # a resumed call must not count as its own output.
    delta = [40 + i for i in range(prefix_tokens)] + [99]
    mask = [1.0] * prefix_tokens + [0.0]
    # One route row per saved token: 1 layer, top-2.
    routes = torch.arange(2 * len(delta), dtype=torch.int16).reshape(-1, 1, 2)
    sampler_topk = (
        torch.zeros(prefix_tokens, 4, dtype=torch.long),
        torch.zeros(prefix_tokens, 4),
    )
    admission = SimpleNamespace(
        mode="token_in",
        request_replay=None,
        capture_key="r0",
        model_call_id="c1",
        prev_len=len(conversation),
        generation_cut=SimpleNamespace(
            prefix_token_count=prefix_tokens,
            effective_output_limit=6,
            terminal_finish_reason=None,
            terminal_stop_reason=None,
        ),
    )

    async def preprocess(self, *, messages, **kwargs):
        return None, [{"prompt_token_ids": conversation + [11]}]

    monkeypatch.setattr(_OnlineRenderer, "preprocess_chat", preprocess, raising=False)
    monkeypatch.setattr(
        VllmAsyncGenerationWorkerImpl, "_capture_media", False, raising=False
    )
    monkeypatch.setattr(
        VllmAsyncGenerationWorkerImpl, "_capture_admission", lambda self, r: admission
    )
    monkeypatch.setattr(
        VllmAsyncGenerationWorkerImpl,
        "_resolve_admission_prefix",
        lambda self, admission: list(conversation),
    )

    async def resolve_restore(self, admission, prefix):
        return admission, _ResolvedGenerationCut(
            snapshot=SimpleNamespace(token_ids_delta=delta, token_mask_delta=mask),
            routed_experts=routes,
            sampler_topk=sampler_topk,
        )

    monkeypatch.setattr(NoPrefixRecovery, "resolve_restore", resolve_restore)
    begin = MagicMock()
    monkeypatch.setattr(VllmAsyncGenerationWorkerImpl, "_begin_request_capture", begin)
    renderers, _, _ = _build_server(monkeypatch, {}, app=app)
    renderer = renderers[0]
    renderer.renderer = SimpleNamespace(tokenizer=SimpleNamespace(eos_token_id=2))
    renderer.model_config = SimpleNamespace(max_model_len=64)
    endpoint = next(fn for path, fn in app.routes if path == "/v1/chat/completions")
    request = endpoint.__annotations__["request"].model_construct(
        messages=[], max_tokens=6, max_completion_tokens=None, min_tokens=4
    )

    # vLLM may rebuild the prompt before it reaches the engine client.
    built = []
    monkeypatch.setattr(
        "nemo_rl.models.generation.vllm.vllm_worker_async."
        "_build_restored_prefix_terminal_output",
        lambda request_id, finished: built.append(finished) or "finished output",
    )

    class EngineThatMustNotDecode:
        model_config = renderer = input_processor = vllm_config = None

        def generate(self, *args, **kwargs):
            raise AssertionError("a finished restored call reached the engine")

    async def prepare_then_generate():
        # One task, as on the server: the chat is prepared, then submitted.
        _, (engine_prompt,) = await renderer.preprocess_chat(
            request, [{"role": "assistant"}, {"role": "tool"}], None, None, {}
        )
        if terminal is None:
            return engine_prompt, None
        client = _AsyncLLMHTTPClient(
            EngineThatMustNotDecode(), MagicMock(), flat_logprobs=False
        )
        outputs = [
            output
            async for output in client._generate(
                {"prompt_token_ids": list(engine_prompt["prompt_token_ids"])},
                None,
                "chatcmpl-1",
                {},
            )
        ]
        return engine_prompt, outputs

    engine_prompt, outputs = asyncio.run(prepare_then_generate())

    assert engine_prompt["prompt_token_ids"] == conversation + delta
    assert (request.max_tokens, request.min_tokens) == (max_tokens, min_tokens)
    assert request._original_min_tokens == 4
    assert begin.call_args.kwargs["resumed_generation_token_ids"] == delta[:-1]
    assert begin.call_args.kwargs["generation_cut_routed_experts"] is routes
    assert begin.call_args.kwargs["generation_cut_sampler_topk"] is sampler_topk
    if terminal is not None:
        # Answered from the saved prefix, without decoding a token.
        assert outputs == ["finished output"]
        assert [finished.reason for finished in built] == [terminal]
        # The engine never ran, so the answer carries the saved routes: the
        # turn before the delta and the final token have none.
        terminal_routes = built[0].routed_experts
        assert terminal_routes.shape[0] == len(conversation) + len(delta)
        assert torch.equal(terminal_routes[len(conversation) : -1], routes[:-1])
        assert (terminal_routes[: len(conversation)] < 0).all()
        assert (terminal_routes[-1] < 0).all()


def test_setup_refuses_a_full_generator_without_the_restored_call_arguments():
    from nemo_rl.models.generation.prefix_recovery.restore import (
        _full_generator_signature,
    )

    async def renamed(self, request, result_generator, request_metadata, parsers=None):
        pass

    with pytest.raises(RuntimeError, match=r"no \['parser'\] parameter"):
        _full_generator_signature(renamed)


@pytest.mark.nemo_gym
@pytest.mark.parametrize("rewrite_history", [False, True])
@pytest.mark.parametrize(
    "render_only,bridge", [(False, False), (False, True), (True, False)]
)
def test_system_suffix_checks_rendered_prefix_before_capture(
    monkeypatch: pytest.MonkeyPatch,
    rewrite_history: bool,
    render_only: bool,
    bridge: bool,
) -> None:
    """A harmless history rewrite must root without rejecting the instruction."""
    from nemo_gym.token_id_capture.replay import replay_context, summarize_replay
    from nemo_gym.token_id_capture.staging.records import CaptureAdmission

    history = [
        {"role": "user", "content": "task"},
        {"role": "assistant", "content": "answer"},
    ]
    messages = history + [{"role": "system", "content": "budget"}]
    full_tokens = (
        [10, 88, 31, 2, 99, 2, 7] if rewrite_history else [10, 31, 2, 99, 2, 7]
    )
    admission = CaptureAdmission(
        capture_key="attempt",
        model_call_id="next",
        mode="candidate",
        parent_call_id="previous",
        prev_len=4,
        required_prefix_token_ids=[10, 77, 31, 2],
        parent_chain_hash="a" * 64,
        requires_empty_tool_content_equivalence=False,
        candidate_replay=summarize_replay(
            replay_context(history, render_digest="b" * 64)
        ),
        request_replay=replay_context(messages, render_digest="b" * 64),
    )
    renders = []

    async def preprocess(self, *, messages, **kwargs):
        renders.append(len(messages))
        ids = full_tokens if len(messages) == 3 else [10, 31, 2]
        return messages, [
            {
                "prompt_token_ids": list(ids),
                "prompt": " ".join(message["content"] for message in messages),
            }
        ]

    monkeypatch.setattr(_OnlineRenderer, "preprocess_chat", preprocess, raising=False)
    monkeypatch.setattr(
        VllmAsyncGenerationWorkerImpl, "_capture_media", False, raising=False
    )
    monkeypatch.setattr(
        VllmAsyncGenerationWorkerImpl,
        "_capture_admission",
        lambda self, request: admission,
    )
    resolve = MagicMock(return_value=[10, 77, 31, 2])
    monkeypatch.setattr(
        VllmAsyncGenerationWorkerImpl, "_resolve_admission_prefix", resolve
    )
    begin = MagicMock()
    monkeypatch.setattr(VllmAsyncGenerationWorkerImpl, "_begin_request_capture", begin)
    renderers, _, _ = _build_server(monkeypatch, {})
    renderer = renderers[0]
    renderer._host.cfg["vllm_cfg"]["tito_interface"] = bridge
    renderer.renderer = SimpleNamespace(tokenizer=SimpleNamespace(eos_token_id=2))
    renderer.model_config = SimpleNamespace(max_model_len=64)
    request = SimpleNamespace(required_prefix_token_ids=None)
    request.model_copy = lambda **kwargs: request
    if render_only:
        rendered = asyncio.run(
            renderer._render_chat_call(request, messages, {}, admission=admission)
        )
        assert rendered.template_token_ids == full_tokens
        assert rendered.admission.mode == ("text" if rewrite_history else "token_in")
        assert (rendered.serving_admission is None) == rewrite_history
        resolve.assert_not_called()
    else:
        result = asyncio.run(
            renderer.preprocess_chat(request, messages, None, None, {})
        )
        expected = full_tokens if rewrite_history else [10, 77, 31, 2, 99, 2, 7]
        assert result[1][0]["prompt_token_ids"] == expected
        assert begin.call_args.kwargs["admission"].mode == (
            "text" if rewrite_history else "token_in"
        )
        assert resolve.call_count == int(not rewrite_history)
        assert begin.call_args.kwargs["rewritten_history"] == rewrite_history
    assert renders == [3, 3, 2]
    if bridge and rewrite_history:
        from typing import get_args

        from nemo_gym.models.token_capture.staging.records import RootReason

        from nemo_rl.models.generation.tito import TitoRootRejected

        assert "worker_rooted" in get_args(RootReason)
        renderer._host.cfg["vllm_cfg"]["tito_reject_root_reasons"] = ["worker_rooted"]
        begin.reset_mock()
        with pytest.raises(TitoRootRejected, match="worker_rooted"):
            asyncio.run(renderer.preprocess_chat(request, messages, None, None, {}))
        resolve.assert_not_called()
        begin.assert_not_called()


@pytest.mark.nemo_gym
@pytest.mark.parametrize("content_parts", [False, True])
@pytest.mark.parametrize("assistant_tool_call", [False, True])
@pytest.mark.parametrize("capture_mode", ["candidate", "token_in"])
@pytest.mark.parametrize("template_behavior", ["preserve", "hoist", "drop", "no_text"])
def test_late_system_message_reproduction(
    monkeypatch: pytest.MonkeyPatch,
    content_parts: bool,
    assistant_tool_call: bool,
    capture_mode: str,
    template_behavior: str,
) -> None:
    """Reject template-incompatible instructions before any TQ read or capture."""
    from nemo_gym.token_id_capture.replay import replay_context, summarize_replay
    from nemo_gym.token_id_capture.staging.records import CaptureAdmission

    from nemo_rl.models.generation.capture_context import SystemMessageReordered

    assistant = {"role": "assistant", "content": "answer"}
    if assistant_tool_call:
        assistant = {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "tool-1",
                    "type": "function",
                    "function": {"name": "read_file", "arguments": "{}"},
                }
            ],
        }
    history = [{"role": "user", "content": "task"}, assistant]
    messages = history + [
        {
            "role": "system",
            "content": [{"type": "text", "text": "budget"}]
            if content_parts
            else "budget",
        }
    ]
    captured = [10, 77, 31, 2]
    rendered_history = [10, 31, 2]
    full_tokens = {
        "preserve": [10, 31, 2, 99, 2, 7],
        "hoist": [99, 2, 10, 31, 2, 7],
        "drop": [10, 31, 2, 7],
        "no_text": [10, 31, 2, 99, 2, 7],
    }[template_behavior]
    admission = CaptureAdmission(
        capture_key="attempt",
        model_call_id="next",
        mode=capture_mode,
        parent_call_id="previous",
        prev_len=len(captured),
        required_prefix_token_ids=captured,
        parent_chain_hash="a" * 64,
        requires_empty_tool_content_equivalence=False
        if capture_mode == "candidate"
        else None,
        candidate_replay=summarize_replay(
            replay_context(history, render_digest="b" * 64)
        )
        if capture_mode == "candidate"
        else None,
        request_replay=replay_context(messages, render_digest="b" * 64)
        if capture_mode == "candidate"
        else None,
    )

    async def preprocess(self, *, messages, **kwargs):
        ids = full_tokens if len(messages) == 3 else rendered_history
        texts = []
        for message in messages:
            content = message.get("content") or ""
            text = (
                " ".join(part["text"] for part in content)
                if isinstance(content, list)
                else content
            )
            if message["role"] == "system":
                if template_behavior == "drop":
                    continue
                if template_behavior == "hoist":
                    texts.insert(0, text)
                    continue
            texts.append(text)
        prompt = {"prompt_token_ids": list(ids)}
        if template_behavior != "no_text":
            prompt["prompt"] = " ".join(texts)
        return messages, [prompt]

    monkeypatch.setattr(_OnlineRenderer, "preprocess_chat", preprocess, raising=False)
    monkeypatch.setattr(
        VllmAsyncGenerationWorkerImpl, "_capture_media", False, raising=False
    )
    monkeypatch.setattr(
        VllmAsyncGenerationWorkerImpl,
        "_capture_admission",
        lambda self, request: admission,
    )
    resolve = MagicMock(return_value=captured)
    monkeypatch.setattr(
        VllmAsyncGenerationWorkerImpl, "_resolve_admission_prefix", resolve
    )
    begin = MagicMock()
    monkeypatch.setattr(VllmAsyncGenerationWorkerImpl, "_begin_request_capture", begin)
    renderers, _, _ = _build_server(monkeypatch, {})
    renderer = renderers[0]
    renderer.renderer = SimpleNamespace(tokenizer=SimpleNamespace(eos_token_id=2))
    renderer.model_config = SimpleNamespace(max_model_len=64)
    request = SimpleNamespace(required_prefix_token_ids=None)
    request.model_copy = lambda **kwargs: request

    original = deepcopy(messages)
    if template_behavior != "preserve":
        with pytest.raises(SystemMessageReordered) as exc:
            asyncio.run(renderer.preprocess_chat(request, messages, None, None, {}))
        abort = MagicMock(return_value=True)
        failure = asyncio.run(
            sys.modules[_PROMPT_AND_CAPTURE].abort_capture(
                SimpleNamespace(_abort_request_capture=abort), request, exc.value
            )
        )
        abort.assert_called_once_with(
            request, reason="system_message_reordered", blocking=False
        )
        assert failure.status == 400
        assert failure.param == "messages"
        assert failure.code == failure.abort_reason == "system_message_reordered"
        assert not failure.acknowledge
        resolve.assert_not_called()
        begin.assert_not_called()
    else:
        result = asyncio.run(
            renderer.preprocess_chat(request, messages, None, None, {})
        )
        assert result[1][0]["prompt_token_ids"] == captured + [99, 2, 7]
        assert begin.call_args.kwargs["admission"].mode == "token_in"
        resolve.assert_called_once()
    assert messages == original


@pytest.mark.parametrize("anchor_role", [None, "user", "tool"])
@pytest.mark.parametrize(
    "probe_behavior", ["preserve", "no_text", "reverse", "duplicate"]
)
def test_system_suffix_probe_is_text_only_and_preserves_assistant(
    monkeypatch: pytest.MonkeyPatch, anchor_role: str | None, probe_behavior: str
) -> None:
    from nemo_rl.models.generation.capture_context import SystemMessageReordered

    assistant = {
        "role": "assistant",
        "content": [{"type": "text", "text": "<think>reason</think>answer"}],
        "tool_calls": [
            {
                "id": "tool-1",
                "type": "function",
                "function": {"name": "read", "arguments": "{}"},
            }
        ],
    }
    messages = (
        []
        if anchor_role is None
        else [
            {
                "role": anchor_role,
                "content": [
                    {"type": "text", "text": "observation"},
                    {"type": "image_url", "image_url": {"url": "must-not-fetch"}},
                ],
            }
        ]
    ) + [
        assistant,
        {"role": "system", "content": "budget"},
        {"role": "system", "content": [{"type": "text", "text": "deadline"}]},
    ]
    original = deepcopy(messages)
    seen = []

    async def preprocess(self, *, request, messages, **kwargs):
        seen.append(messages)
        assert kwargs == {"default_template_kwargs": {"enable_thinking": False}}
        assert messages[-3] == assistant
        assert all(
            part["type"] == "text"
            for message in messages
            if isinstance(message.get("content"), list)
            for part in message["content"]
        )
        text = " ".join(
            " ".join(part["text"] for part in message["content"])
            if isinstance(message.get("content"), list)
            else message.get("content", "")
            for message in messages
        )
        if probe_behavior == "reverse":
            text = " ".join(text.split()[::-1])
        elif probe_behavior == "duplicate":
            text += " " + text
        return messages, [{} if probe_behavior == "no_text" else {"prompt": text}]

    monkeypatch.setattr(_OnlineRenderer, "preprocess_chat", preprocess, raising=False)
    renderers, _, _ = _build_server(monkeypatch, {})
    request = SimpleNamespace(model_copy=lambda: SimpleNamespace())
    coroutine = renderers[0]._check_system_suffix(
        request, messages, {"default_template_kwargs": {"enable_thinking": False}}
    )
    if probe_behavior == "preserve":
        asyncio.run(coroutine)
    else:
        with pytest.raises(SystemMessageReordered):
            asyncio.run(coroutine)
    assert len(seen) == 1
    assert messages == original


@pytest.mark.parametrize(
    "messages",
    [
        [{"role": "system", "content": "initial"}, {"role": "user", "content": "task"}],
        [
            {"role": "user", "content": "task"},
            {"role": "assistant", "content": "answer"},
            {"role": "user", "content": "observation"},
        ],
    ],
)
def test_no_system_suffix_needs_no_probe(
    monkeypatch: pytest.MonkeyPatch, messages: list[dict[str, Any]]
) -> None:
    async def must_not_render(*args, **kwargs):
        raise AssertionError("ordinary messages must not trigger a diagnostic render")

    monkeypatch.setattr(
        _OnlineRenderer, "preprocess_chat", must_not_render, raising=False
    )
    renderers, _, _ = _build_server(monkeypatch, {})
    asyncio.run(renderers[0]._check_system_suffix(SimpleNamespace(), messages, {}))


def test_uncaptured_late_system_message_does_not_probe(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen = []

    async def preprocess(self, *, request, messages, **kwargs):
        seen.append(messages)
        return messages, [{"prompt_token_ids": [10, 2, 99, 2]}]

    monkeypatch.setattr(_OnlineRenderer, "preprocess_chat", preprocess, raising=False)
    renderers, _, _ = _build_server(monkeypatch, {})
    messages = [
        {"role": "assistant", "content": "answer"},
        {"role": "system", "content": "budget"},
    ]
    asyncio.run(
        renderers[0]._render_chat_call(SimpleNamespace(), messages, {}, admission=None)
    )
    assert seen == [messages]
