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
"""NeMo RL's chat engine in Dynamo's frontend, over a fake render pool and router.

The render pool's own workers are covered by ``test_dynamo_render_pool.py``;
here they are replaced by what they return, so each test checks what the
engine does between the render and the reply.
"""

import ast
import asyncio
import importlib.util
import json
from collections.abc import Sequence
from pathlib import Path
from types import SimpleNamespace

import pytest

pytestmark = pytest.mark.vllm
pytest.importorskip("dynamo._core")
pytest.importorskip("vllm")

from dynamo._core import _convert_preprocessed_request  # noqa: E402
from dynamo.llm.exceptions import (  # noqa: E402
    HttpError,
    InvalidArgument,
    RoutedEngineError,
)

from nemo_rl.models.generation.dynamo.managed_runtime import (  # noqa: E402
    ChatProcessorOptions,
)
from nemo_rl.models.generation.dynamo.vllm import chat_engine  # noqa: E402
from nemo_rl.models.generation.dynamo.vllm.render_pool import (  # noqa: E402
    MediaFeature,
    RenderedCall,
)
from nemo_rl.models.generation.gym_call import (  # noqa: E402
    GYM_EXTRAS_ANNOTATION_PREFIX,
    GymCallResult,
)
from nemo_rl.models.generation.openai_server_utils import ThinkTagIds  # noqa: E402

EOS = 2
MAX_MODEL_LEN = 16
# The size of the blocks the engines' KV events are hashed in.
KV_BLOCK = 2
GENERATION = {
    "temperature": 0.7,
    "top_p": 0.9,
    "top_k": None,
    "val_temperature": 0.0,
    "val_top_p": 1.0,
    "val_top_k": None,
    "stop_token_ids": [EOS],
    "vllm_cfg": {},
}
# Turn 2: the model's own turn 1 replaces the template's re-render of it.
PREFIX = [1, 5, 6, EOS]
HISTORY = [1, 7, EOS]
TEMPLATE = [*HISTORY, 3, 4]
SPLICED = [*PREFIX, 3, 4]
TOKEN_IN = {"mode": "token_in", "capture_key": "rollout-1", "model_call_id": "c2"}


def _admission(fields: dict) -> SimpleNamespace:
    """A parsed capture admission, as the render pool returns it."""
    return SimpleNamespace(**fields, model_dump=lambda mode="python": dict(fields))


def _rendered(**fields) -> RenderedCall:
    """What a render-pool worker returns for a call."""
    return RenderedCall(
        **{
            "template_token_ids": [1, 3, 4],
            "history_token_ids": None,
            "required_prefix_token_ids": None,
            "admission": None,
            "serving_admission": None,
            "verify_retained_media": False,
            "rewritten_history": False,
            "has_media": False,
            "media_features": {},
            "request": {"model": "model", "max_tokens": None},
            "request_max_tokens": None,
            "reasoning_ended": None,
            "reasoning_parser_kwargs": None,
            **fields,
        }
    )


class _Pool:
    def __init__(self, rendered: RenderedCall, reply: dict | None = None) -> None:
        self.rendered = rendered
        self.reply = reply or {
            "choices": [
                {
                    "message": {"role": "assistant", "content": "ok"},
                    "finish_reason": "stop",
                }
            ]
        }
        self.bodies: list[dict] = []
        self.responded: list[tuple] = []
        self.error: Exception | None = None

    async def info(self) -> dict:
        return {
            "turn_end_token_ids": [EOS],
            "thinking_markers": ThinkTagIds(open=71, close=72, turn_end=EOS),
            "max_model_len": MAX_MODEL_LEN,
        }

    async def render(self, body: dict, *, measure: bool = False) -> RenderedCall:
        self.bodies.append(body)
        if self.error is not None:
            raise self.error
        return self.rendered

    async def respond(self, request, prompt_token_ids, output, restored=None) -> dict:
        self.responded.append((request, prompt_token_ids, output))
        return self.reply


class _Item:
    """One annotated response from Dynamo's router."""

    def __init__(self, data) -> None:
        self._data = data

    def data(self):
        return self._data


class _Router:
    def __init__(self, engine_data=None, error=None) -> None:
        self.engine_data = engine_data or {
            "output": {"text": "ok", "token_ids": [10], "finish_reason": "stop"},
            "result": {"prompt_token_ids": [1, 3, 4], "generation_token_ids": [10]},
        }
        self.error = error
        self.requests: list[dict] = []

    async def generate(self, request, context=None):
        self.requests.append(request)

        async def stream():
            if isinstance(self.error, Exception):
                raise self.error
            if self.error is not None:
                # An engine error Dynamo did not classify reaches us as a ValueError.
                raise ValueError(self.error)
            yield _Item({"token_ids": [10], "engine_data": self.engine_data})

        return stream()


class _Context:
    """Dynamo's request context: keeps the response headers the engine sets."""

    def __init__(self) -> None:
        self.response_headers: dict[str, str] = {}

    def set_response_header(self, name: str, value: str) -> bool:
        self.response_headers[name] = value
        return True


class _Capture:
    """The TQ prefix source: returns the staged prefix for a token_in admission."""

    def __init__(self) -> None:
        self.resolved: list[dict] = []

    def resolve_prefix(self, serving_admission) -> list[int]:
        self.resolved.append(serving_admission.model_dump(mode="json"))
        return PREFIX


def _call(extras: dict | None = None, **fields) -> dict:
    """A chat call as Dynamo's frontend hands it over: unset fields are None."""
    nvext = None
    if extras is not None:
        nvext = {"annotations": [GYM_EXTRAS_ANNOTATION_PREFIX + json.dumps(extras)]}
    return {
        "model": "model",
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "look"},
                    {"type": "image_url", "image_url": {"url": "u", "detail": None}},
                ],
            }
        ],
        "temperature": 0.7,
        "top_p": 0.9,
        "top_k": None,
        "n": None,
        "min_p": None,
        "presence_penalty": None,
        "logit_bias": None,
        "max_tokens": 20,
        "chat_template_args": None,
        "unsupported_fields": None,
        "nvext": nvext,
        **fields,
    }


def _options(chat_settings_file: str | None = None) -> dict:
    """The chat processor config Dynamo hands the provider, as parsed JSON."""
    return ChatProcessorOptions(
        render_workers=3,
        ray_address="10.0.0.1:6379",
        capture_file="/chat/capture.pkl",
        chat_settings_file=chat_settings_file,
    )._asdict()


def _serve(pool, router, request, capture=None, context=None) -> list[dict]:
    engine = chat_engine.NemoRLChatEngine(
        pool=pool,
        routed_engine=router,
        spec={"generation": GENERATION},
        kv_block_size=KV_BLOCK,
        capture=capture or _Capture(),
    )

    async def run():
        return [
            chunk async for chunk in engine.generate(request, context or _Context())
        ]

    return asyncio.run(run())


def test_a_gym_call_is_rendered_spliced_and_routed_with_its_capture_plan() -> None:
    pool = _Pool(
        _rendered(
            template_token_ids=TEMPLATE,
            history_token_ids=HISTORY,
            required_prefix_token_ids=PREFIX,
            request={"model": "model", "max_tokens": 20, "max_completion_tokens": None},
            request_max_tokens=20,
            reasoning_ended=False,
        ),
        reply={
            "choices": [
                {
                    "message": {
                        "role": "assistant",
                        "content": None,
                        "reasoning": "thinking",
                        "tool_calls": [
                            {
                                "id": "call-0",
                                "type": "function",
                                "function": {"name": "f", "arguments": "{}"},
                            }
                        ],
                    },
                    "finish_reason": "tool_calls",
                }
            ],
            "usage": {"prompt_tokens": 6, "completion_tokens": 1, "total_tokens": 7},
        },
    )
    router = _Router()

    (chunk,) = _serve(
        pool,
        router,
        _call(
            {"required_prefix_token_ids": PREFIX},
            chat_template_args={"enable_thinking": True},
            stop_token_ids=[7],
        ),
    )

    # The worker renders the call without Dynamo's None fields, with the
    # profile's exact sampling and Gym's extras as the native request fields.
    (body,) = pool.bodies
    # A vLLM token-level field the frontend passes through is rendered as sent.
    assert body["stop_token_ids"] == [7]
    assert body["messages"][0]["content"][1] == {
        "type": "image_url",
        "image_url": {"url": "u"},
    }
    assert {"n", "logit_bias", "nvext", "chat_template_args"}.isdisjoint(body)
    assert body["chat_template_kwargs"] == {"enable_thinking": True}
    assert (body["temperature"], body["top_p"], body["top_k"]) == (0.7, 0.9, -1)
    assert (body["min_p"], body["repetition_penalty"]) == (0.0, 1.0)
    assert (body["ng_capture"], body["required_prefix_token_ids"]) == (None, PREFIX)
    # The router gets the spliced prompt, the budget clamped to the context,
    # and the plan the engine's adapter serves the call by.
    (routed,) = router.requests
    assert routed["token_ids"] == SPLICED
    assert routed["stop_conditions"] == {"max_tokens": MAX_MODEL_LEN - len(SPLICED)}
    assert routed["annotations"] == [chat_engine.GYM_CALL_ANNOTATION]
    wire = routed["extra_args"][chat_engine.CALL_KEY]
    plan = wire["prepared_prompt"]
    # The request as rendered; the engine sets the plan's clamped budget.
    assert wire["request"] == {
        "model": "model",
        "max_tokens": 20,
        "max_completion_tokens": None,
    }
    assert plan["max_tokens"] == MAX_MODEL_LEN - len(SPLICED)
    assert (plan["splice"], plan["prefix_len"]) == (
        # Each side is cut at its turn end: PREFIX[:3] + TEMPLATE[2:].
        [3, 2],
        len(PREFIX),
    )
    # A text call sends its prompt once: the template's ids ride only with media.
    assert "template_token_ids" not in plan
    assert wire["resumed_template_token_ids"] is None
    assert (plan["admission"], wire["multimodal"], wire["reasoning_ended"]) == (
        None,
        None,
        False,
    )
    # The reply is vLLM's, built from the engine's output, with the result in nvext.
    ((_, prompt_token_ids, output),) = pool.responded
    assert (prompt_token_ids, output) == (SPLICED, router.engine_data["output"])
    (choice,) = chunk["choices"]
    assert choice["delta"]["reasoning_content"] == "thinking"
    assert choice["delta"]["tool_calls"][0]["index"] == 0
    assert choice["finish_reason"] == "tool_calls"
    assert chunk["nvext"] == {"nemo_rl": router.engine_data["result"]}
    assert chunk["usage"]["prompt_tokens"] == 6


@pytest.mark.parametrize("priority", [None, 0, -2])
def test_gyms_turn_priority_is_rendered_as_the_requests_priority(priority) -> None:
    pool = _Pool(_rendered())
    # The frontend refuses a top-level priority, so Gym's rides in the annotation.
    extras = {} if priority is None else {"priority": priority}

    _serve(pool, _Router(), _call(extras))

    (body,) = pool.bodies
    assert body.get("priority") == priority


def test_a_media_call_forwards_the_request_it_rendered() -> None:
    pool, router = _Pool(_rendered(has_media=True)), _Router()

    _serve(pool, router, _call({}))

    # The engine renders this body again and must get these template ids.
    (body,) = pool.bodies
    (routed,) = router.requests
    assert routed["extra_args"][chat_engine.CALL_KEY]["multimodal"] == {
        "body": body,
        "template_token_ids": [1, 3, 4],
        "mm_hashes": {},
    }


@pytest.mark.parametrize("rewritten_history", [False, True])
def test_a_root_forwards_rewritten_history(rewritten_history: bool) -> None:
    pool = _Pool(_rendered(rewritten_history=rewritten_history))
    router = _Router()
    _serve(pool, router, _call({}), _Capture())
    (routed,) = router.requests
    plan = routed["extra_args"][chat_engine.CALL_KEY]["prepared_prompt"]
    assert plan["rewritten_history"] is rewritten_history


# Images as the render pool reports them, by vLLM's hash.
CAT, DOG, BIRD = "0a" * 32, "0b" * 32, "0c" * 32
CAT_ID, DOG_ID, BIRD_ID = (int(mm_hash[:16], 16) for mm_hash in (CAT, DOG, BIRD))


def _dynamos_media_marker():
    # Read from source: dynamo.vllm.multimodal_utils imports Dynamo's vLLM integration.
    package = Path(importlib.util.find_spec("dynamo.vllm").origin).parent
    tree = ast.parse((package / "multimodal_utils/request_processor.py").read_text())
    (function,) = [
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef)
        and node.name == "mark_forwarded_mm_hashes_for_routing"
    ]
    namespace: dict = {}
    code = compile(ast.Module([function], []), "request_processor.py", "exec")
    exec(code, {"Sequence": Sequence}, namespace)
    return namespace["mark_forwarded_mm_hashes_for_routing"]


@pytest.mark.parametrize(
    "mm_hash,media_id",
    [
        (CAT, CAT_ID),
        # vLLM 0.35 tags the digest of an item's content...
        ("content:" + CAT, CAT_ID),
        # ...and a caller's own ID, which the router does not know, even a hex one.
        ("uuid:" + CAT, None),
        ("0123456789abcdef-photo", None),
    ],
)
def test_the_router_reads_a_media_id_from_vllms_hash(mm_hash, media_id) -> None:
    assert chat_engine.media_router_id(mm_hash) == media_id


def _named(*media_ids: int) -> dict:
    """A block of the prompt, as the router is told it holds these images."""
    return {"mm_objects": [{"mm_hash": i, "offsets": []} for i in media_ids]}


def test_a_media_call_tells_the_router_which_blocks_hold_which_image() -> None:
    # Images of one size render to the same placeholder ids (9).
    template = [1, *[9] * 12]
    # A caller's own id for an image is not one the router knows it by, even
    # one that starts with 16 hex digits.
    own_id = "0123456789abcdef-photo"
    images = [
        MediaFeature(own_id, offset=1, length=2),
        # Ends on the last id of a block.
        MediaFeature(CAT, offset=3, length=5),
        MediaFeature(DOG, offset=8, length=1),
        # Reaches the 13th id, which is in no whole block.
        MediaFeature(BIRD, offset=9, length=4),
    ]
    pool = _Pool(
        _rendered(
            template_token_ids=template,
            has_media=True,
            media_features={"image": images},
        )
    )
    router = _Router()

    _serve(pool, router, _call({}))

    (routed,) = router.requests
    routing_info = {
        # The prompt's own ids, in whole blocks of two.
        "routing_token_ids": template,
        "block_mm_infos": [
            None,
            _named(CAT_ID),
            _named(CAT_ID),
            _named(CAT_ID),
            _named(DOG_ID, BIRD_ID),
            _named(BIRD_ID),
        ],
        "expanded_prompt_len": len(template),
    }
    assert routed["mm_routing_info"] == routing_info
    assert routed["token_ids"] == template
    # Dynamo's own conversion of the request drops a key it does not know.
    for fast_path in (False, True):
        converted = _convert_preprocessed_request(routed, fast_path)
        assert converted["mm_routing_info"] == routing_info
    # The engine gives vLLM these keys, which carry the same IDs, marked as
    # Dynamo's own code marks them.
    media = routed["extra_args"][chat_engine.CALL_KEY]["multimodal"]
    assert media["mm_hashes"] == {
        "image": [own_id, *_dynamos_media_marker()([CAT, DOG, BIRD])]
    }


@pytest.mark.parametrize(
    "offset,block_mm_infos",
    [
        # After the splice point the image moves with the template's tail.
        (len(HISTORY), [None, None, _named(CAT_ID)]),
        # A range the final prompt does not have: the engine fails this call.
        (1, None),
    ],
)
def test_a_spliced_media_call_tells_the_router_its_image_in_the_final_prompt(
    offset, block_mm_infos
) -> None:
    pool = _Pool(
        _rendered(
            template_token_ids=TEMPLATE,
            history_token_ids=HISTORY,
            admission=_admission(TOKEN_IN),
            serving_admission=_admission(TOKEN_IN),
            has_media=True,
            media_features={"image": [MediaFeature(CAT, offset=offset, length=1)]},
        )
    )
    router = _Router()

    _serve(pool, router, _call({"ng_capture": TOKEN_IN}), _Capture())

    (routed,) = router.requests
    assert routed["token_ids"] == SPLICED
    assert (routed.get("mm_routing_info") or {}).get("block_mm_infos") == (
        block_mm_infos
    )


def test_remote_renderer_preserves_thinking_close_and_budget() -> None:
    prefix = [70, 42, 71, 80]
    history = [70, 42, 71, 88, 72, EOS, 198]
    pool = _Pool(
        _rendered(
            template_token_ids=history + [70, 83],
            history_token_ids=history,
            required_prefix_token_ids=prefix,
            request={"model": "model", "max_tokens": 20, "max_completion_tokens": None},
            request_max_tokens=20,
        )
    )
    router = _Router()
    _serve(pool, router, _call({"required_prefix_token_ids": prefix}))
    (routed,) = router.requests
    assert routed["token_ids"] == prefix + [72, EOS, 198, 70, 83]
    assert routed["stop_conditions"] == {"max_tokens": MAX_MODEL_LEN - 9}
    assert routed["extra_args"][chat_engine.CALL_KEY]["prepared_prompt"]["splice"] == [
        4,
        4,
    ]


def test_a_token_in_call_splices_the_prefix_staged_in_tq() -> None:
    pool = _Pool(
        _rendered(
            template_token_ids=TEMPLATE,
            history_token_ids=HISTORY,
            admission=_admission(TOKEN_IN),
            serving_admission=_admission(TOKEN_IN),
        )
    )
    router = _Router()
    capture = _Capture()

    _serve(pool, router, _call({"ng_capture": TOKEN_IN}), capture)

    assert pool.bodies[0]["ng_capture"] == TOKEN_IN
    assert capture.resolved == [TOKEN_IN]
    (routed,) = router.requests
    assert routed["token_ids"] == SPLICED
    plan = routed["extra_args"][chat_engine.CALL_KEY]["prepared_prompt"]
    assert (plan["admission"], plan["serving_admission"], plan["prefix_len"]) == (
        TOKEN_IN,
        TOKEN_IN,
        len(PREFIX),
    )


def test_a_spliced_resumed_call_forwards_template_token_ids() -> None:
    resumed_admission = {**TOKEN_IN, "generation_cut": {"prefix_token_count": 2}}
    pool = _Pool(
        _rendered(
            template_token_ids=TEMPLATE,
            history_token_ids=HISTORY,
            admission=_admission(resumed_admission),
            serving_admission=_admission(resumed_admission),
        )
    )
    router = _Router()

    _serve(pool, router, _call({"ng_capture": resumed_admission}), _Capture())

    (routed,) = router.requests
    assert (
        routed["extra_args"][chat_engine.CALL_KEY]["resumed_template_token_ids"]
        == TEMPLATE
    )


def test_a_measure_call_returns_the_prompt_length_without_generating() -> None:
    pool = _Pool(
        _rendered(
            template_token_ids=TEMPLATE,
            history_token_ids=HISTORY,
            required_prefix_token_ids=PREFIX,
        )
    )
    router = _Router()

    (chunk,) = _serve(
        pool,
        router,
        _call({"required_prefix_token_ids": PREFIX, "ng_measure": True}),
    )

    # The length of the prompt the call would run, as spliced.
    assert chunk["nvext"] == {
        "nemo_rl": GymCallResult(
            prompt_token_count=len(SPLICED), ng_context_measured=True
        ).model_dump(exclude_none=True)
    }
    assert (router.requests, pool.responded) == ([], [])


@pytest.mark.parametrize(
    ("request_fields", "rendered", "error"),
    [
        ({"extras": None}, {}, "nemo_rl:gym: annotation"),
        ({"temperature": 0.5}, {}, "matches neither"),
        ({"presence_penalty": 0.5}, {}, "presence_penalty=0.5"),
        ({"n": 2}, {}, "n=1"),
        ({"stream": True}, {}, "stream=true"),
        # The echoed prefix, spliced in, leaves no room for output.
        (
            {},
            {
                "template_token_ids": TEMPLATE,
                "history_token_ids": HISTORY,
                "required_prefix_token_ids": [1, *range(20, 20 + MAX_MODEL_LEN), EOS],
            },
            "maximum context length",
        ),
    ],
)
def test_gym_calls_nemo_rl_cannot_serve_are_refused_with_a_400(
    request_fields, rendered, error
) -> None:
    pool = _Pool(_rendered(**rendered))
    router = _Router()
    request_fields = {"extras": {}, **request_fields}

    # Dynamo answers InvalidArgument with HTTP 400 and its message.
    with pytest.raises(InvalidArgument, match=error):
        _serve(pool, router, _call(**request_fields))

    assert router.requests == []


def test_an_untrained_callers_call_keeps_its_own_sampling() -> None:
    """Gym marks a call from an agent NeMo RL does not train, such as an LLM
    judge, with ``ng_sampling: null``; unmarked, the same call is refused above."""
    pool = _Pool(_rendered())
    router = _Router()

    _serve(pool, router, _call({"ng_sampling": "null"}, temperature=0.5))

    assert pool.bodies[0]["temperature"] == 0.5
    assert len(router.requests) == 1


@pytest.mark.nemo_gym
@pytest.mark.parametrize("captured", [True, False])
@pytest.mark.parametrize("refused_by", ["render", "clamp", "engine"])
def test_a_call_refused_before_it_runs_acknowledges_its_capture_to_gym(
    captured, refused_by
) -> None:
    from nemo_gym.token_id_capture.protocols import CAPTURE_REFUSAL_HEADER
    from vllm.exceptions import VLLMValidationError

    pool = _Pool(_rendered())
    router = _Router()
    if refused_by == "render":
        pool.error = VLLMValidationError("maximum context length is 16 tokens")
    elif refused_by == "clamp":
        # The prompt alone fills the context.
        pool.rendered = _rendered(template_token_ids=list(range(MAX_MODEL_LEN)))
    else:
        router.engine_data = {
            "refusal": {
                "status": 400,
                "message": "maximum context length is 16 tokens",
                "acknowledge": True,
            }
        }
    extras = {"ng_capture": TOKEN_IN} if captured else {}
    context = _Context()

    with pytest.raises(InvalidArgument, match="maximum context length"):
        _serve(pool, router, _call(extras), context=context)

    # Gym reads the acknowledgement off the header, as from the native server.
    assert context.response_headers == (
        {CAPTURE_REFUSAL_HEADER: TOKEN_IN["model_call_id"]} if captured else {}
    )


@pytest.mark.parametrize(
    ("router", "status", "message"),
    [
        (
            _Router(error="BackendInvalidArgument: RuntimeError: engine died"),
            500,
            "engine died",
        ),
        # From Dynamo 1.7, the engine adapter's InvalidArgument (a RuntimeError it
        # wrapped, e.g. non-finite log-probs) is raised as itself, not a ValueError.
        (
            _Router(error=InvalidArgument("RuntimeError: non-finite log-prob (nan)")),
            500,
            "non-finite log-prob",
        ),
        # Refused before it ran, with the status the native server answers.
        (
            _Router(
                engine_data={
                    "refusal": {
                        "status": 503,
                        "message": "queue full",
                        "acknowledge": False,
                    }
                }
            ),
            503,
            "queue full",
        ),
    ],
    ids=["error", "engine-invalid-argument", "refusal"],
)
def test_an_engine_that_does_not_serve_the_call_fails_it(router, status, message):
    with pytest.raises(HttpError, match=message) as failed:
        _serve(_Pool(_rendered()), router, _call({}))

    assert failed.value.code == status


def test_an_engine_error_dynamo_classified_keeps_its_status() -> None:
    router = _Router(error=RoutedEngineError("worker gone"))

    # Raised as it came: the frontend answers with the status the error maps to.
    with pytest.raises(RoutedEngineError, match="worker gone"):
        _serve(_Pool(_rendered()), router, _call({}))


def test_only_nemo_rls_engines_are_served() -> None:
    model = SimpleNamespace(
        runtime_config=lambda: {"runtime_data": {}},
        name=lambda: "other-model",
        local_dir=lambda: "/snapshots/other",
    )

    async def build():
        return await chat_engine.provider(None, _options())(0, model, _Router())

    with pytest.raises(RuntimeError, match="without NeMo RL's chat settings"):
        asyncio.run(build())


@pytest.mark.parametrize("exposes_chat", [True, False])
def test_render_workers_start_at_registration_only_where_chat_is_served(
    monkeypatch, exposes_chat: bool
) -> None:
    started: list[int] = []

    class _StartedPool:
        def __init__(self, *, workers: int) -> None:
            self._workers = workers

        def build(self, spec: dict, model_dir: str) -> None:
            pass

        async def start(self) -> None:
            started.append(self._workers)

    monkeypatch.setattr(chat_engine, "RenderPool", _StartedPool)
    # NeMo-Gym needs the flag, and the native worker starts its server on it.
    generation = {**GENERATION, "vllm_cfg": {"expose_http_server": exposes_chat}}
    spec = {"engine_args": {}, "generation": generation}
    model = SimpleNamespace(
        runtime_config=lambda: {"runtime_data": {chat_engine.RUNTIME_DATA_KEY: spec}},
        name=lambda: "model",
        local_dir=lambda: "/snapshots/model",
        to_json_str=lambda: json.dumps({"kv_cache_block_size": KV_BLOCK}),
    )

    async def register() -> None:
        # No chat settings file: the run serves no chat, so launch starts none.
        await chat_engine.provider(None, _options())(0, model, _Router())
        # The start runs in the background; registration never waits for it.
        await asyncio.gather(*(asyncio.all_tasks() - {asyncio.current_task()}))

    asyncio.run(register())

    assert started == ([3] if exposes_chat else [])


@pytest.mark.parametrize(
    "sent_early, kept, built_from",
    [
        # The engine registers the policy.generation it sent before it loaded.
        ("the same generation", True, "/snapshots/early"),
        ("another generation", False, "/snapshots/registered"),
        # Nothing came before registration: the waiting workers build then.
        (None, True, "/snapshots/registered"),
    ],
)
def test_registration_keeps_render_workers_built_from_the_same_settings(
    monkeypatch, tmp_path, sent_early, kept: bool, built_from: str
) -> None:
    pools: list = []

    class _Pool:
        def __init__(self, *, workers: int) -> None:
            self.built: list[tuple[dict, str]] = []
            self.shut_down = False
            pools.append(self)

        def build(self, spec: dict, model_dir: str) -> None:
            self.built.append((spec, model_dir))

        async def start(self) -> None:
            pass

        def shutdown(self) -> None:
            self.shut_down = True

    async def early_model_dir(model: str) -> str:
        return "/snapshots/early"

    monkeypatch.setattr(chat_engine, "RenderPool", _Pool)
    monkeypatch.setattr(chat_engine, "weight_free_model_path", early_model_dir)
    settings_file = tmp_path / "chat_settings.json"
    generation = {
        **GENERATION,
        "model_name": "model",
        "vllm_cfg": {"expose_http_server": True},
    }
    spec = {"engine_args": {}, "generation": generation}
    if sent_early is not None:
        early = {
            # vLLM fills in more engine args while it builds the engine.
            "engine_args": {"max_num_seqs": None},
            "generation": {
                **generation,
                "top_p": 0.9 if sent_early == "the same generation" else 0.5,
            },
        }
        settings_file.write_text(json.dumps({chat_engine.RUNTIME_DATA_KEY: early}))
    model = SimpleNamespace(
        runtime_config=lambda: {"runtime_data": {chat_engine.RUNTIME_DATA_KEY: spec}},
        name=lambda: "model",
        local_dir=lambda: "/snapshots/registered",
        to_json_str=lambda: json.dumps({"kv_cache_block_size": KV_BLOCK}),
    )

    async def launch_then_register() -> None:
        # Dynamo calls the provider at launch, on the frontend's loop.
        chat_engine_factory = chat_engine.provider(None, _options(str(settings_file)))
        while sent_early is not None and not pools[0].built:
            await asyncio.sleep(0.01)
        await chat_engine_factory(0, model, _Router())

    asyncio.run(launch_then_register())

    assert pools[0].shut_down is not kept
    assert len(pools) == (1 if kept else 2)
    ((built_spec, model_dir),) = pools[-1].built
    assert (built_spec["generation"], model_dir) == (generation, built_from)
