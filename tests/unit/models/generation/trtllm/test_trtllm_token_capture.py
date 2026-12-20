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
"""Token capture hosted by the TRT-LLM PD disagg frontend."""

import asyncio
import base64
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest

from nemo_rl.models.generation.trtllm.token_capture import (
    TokenCaptureMiddleware,
    TrtllmCaptureHost,
)

pytestmark = pytest.mark.trtllm


@pytest.fixture(autouse=True)
def _ensure_nemo_gym_for_test(monkeypatch):
    try:
        import nemo_gym  # noqa: F401
    except ImportError:
        gym_root = (
            Path(__file__).resolve().parents[5] / "3rdparty" / "Gym-workspace" / "Gym"
        )
        if not (gym_root / "nemo_gym").is_dir():
            pytest.skip(f"NeMo-Gym source not found at {gym_root}")
        monkeypatch.syspath_prepend(str(gym_root))


def _wire_fields() -> tuple[str, str, str]:
    from nemo_gym.token_id_capture import (
        NG_CAPTURE_FIELD,
        NG_COMMIT_COORDS_FIELD,
    )
    from nemo_gym.token_id_capture.protocols import CAPTURE_REFUSAL_HEADER

    return NG_CAPTURE_FIELD, NG_COMMIT_COORDS_FIELD, CAPTURE_REFUSAL_HEADER


def _b64(ids: list[int]) -> str:
    return base64.b64encode(np.asarray(ids, dtype=np.int32).tobytes()).decode()


def _request(**extra) -> dict:
    return {
        "model": "m",
        "messages": [{"role": "user", "content": "hi"}],
        "logprobs": True,
        **extra,
    }


def _response(prompt_ids: list[int]) -> dict:
    return {
        "choices": [
            {
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": "ok",
                    "prompt_token_ids": prompt_ids,
                    "generation_token_ids": [7, 8],
                    "generation_log_probs": [-0.1, -0.2],
                },
                "token_ids": [7, 8],
                "logprobs": {"content": []},
            }
        ],
        "prompt_token_ids": prompt_ids,
    }


class _App:
    """Downstream ASGI app: records the body and answers with a fixed response."""

    def __init__(self, status: int = 200, payload: dict | None = None):
        self.status = status
        self.payload = payload or {}
        self.body = None

    async def __call__(self, scope, receive, send):
        message = await receive()
        self.body = json.loads(message["body"])
        body = json.dumps(self.payload).encode()
        await send(
            {
                "type": "http.response.start",
                "status": self.status,
                "headers": [(b"content-length", str(len(body)).encode())],
            }
        )
        await send({"type": "http.response.body", "body": body})


def _drive(middleware, payload: dict) -> tuple[int, dict, dict]:
    body = json.dumps(payload).encode()
    sent = []

    async def receive():
        return {"type": "http.request", "body": body, "more_body": False}

    async def send(message):
        sent.append(message)

    scope = {
        "type": "http",
        "path": "/v1/chat/completions",
        "headers": [(b"content-length", str(len(body)).encode())],
    }
    asyncio.run(middleware(scope, receive, send))
    start, out = sent
    headers = dict(start["headers"])
    assert int(headers[b"content-length"]) == len(out["body"])
    return start["status"], headers, json.loads(out["body"])


class _FakeCapture:
    """Stands in for Gym's RolloutTokenCapture."""

    def __init__(self):
        self.began = []
        self.completed = []
        self.failed = []

    def begin_call(self, admission, *, prefix_token_ids=None):
        call = SimpleNamespace(admission=admission, prefix=prefix_token_ids)
        self.began.append(call)
        return call

    def complete_call_from_response(self, call, response):
        self.completed.append(dict(response))
        return SimpleNamespace(model_dump=lambda mode: {"disposition": "staged"})

    def fail_call(self, call, *, reason):
        self.failed.append(reason)
        return SimpleNamespace(
            model_dump=lambda mode: {"disposition": "capture_failed"}
        )


def _installed_host() -> tuple[TrtllmCaptureHost, _FakeCapture]:
    host = TrtllmCaptureHost()
    capture = _FakeCapture()
    host.install_token_capture(capture)
    host._chain_prefix = MagicMock()
    return host, capture


def _tokenize_to(ids: list[int]):
    seen = []

    async def tokenize(payload, *, required_prefix_ids=None):
        seen.append(required_prefix_ids)
        return _b64(ids)

    return tokenize, seen


_PARENT_CHAIN_HASH = "a" * 64


def _text_admission() -> dict:
    return {"capture_key": "r0", "model_call_id": "c1", "mode": "text"}


def test_uninstalled_capture_passes_requests_through_untouched():
    ng_capture_field, _, _ = _wire_fields()
    app = _App(payload={"ok": True})
    tokenize, seen = _tokenize_to([1])
    middleware = TokenCaptureMiddleware(
        app, host=TrtllmCaptureHost(), tokenize_fn=tokenize
    )

    status, _, out = _drive(middleware, _request(**{ng_capture_field: {"x": 1}}))

    # Strict request validation downstream rejects the field: capture is never
    # silently skipped on a frontend that has none installed.
    assert app.body[ng_capture_field] == {"x": 1}
    assert (status, out, seen) == (200, {"ok": True}, [])


def test_captured_call_pins_the_prompt_and_answers_with_coords():
    ng_capture_field, ng_commit_coords_field, _ = _wire_fields()
    host, capture = _installed_host()
    app = _App(payload=_response([1, 2, 3]))
    tokenize, seen = _tokenize_to([1, 2, 3])
    middleware = TokenCaptureMiddleware(app, host=host, tokenize_fn=tokenize)
    request = _request(
        **{ng_capture_field: _text_admission(), "required_prefix_token_ids": [9]}
    )

    status, _, out = _drive(middleware, request)

    assert status == 200
    # A text root renders with no splice, whatever the inline override says.
    assert seen == [[]]
    assert ng_capture_field not in app.body
    assert "required_prefix_token_ids" not in app.body
    assert app.body["prompt_token_ids_b64"] == _b64([1, 2, 3])
    assert capture.completed[0]["prompt_token_ids"] == [1, 2, 3]
    assert out[ng_commit_coords_field] == {"disposition": "staged"}
    assert "prompt_token_ids" not in out
    [choice] = out["choices"]
    assert "logprobs" not in choice and "token_ids" not in choice
    assert set(choice["message"]) == {"role", "content"}


def test_an_engine_prompt_other_than_the_captured_one_poisons_the_call():
    ng_capture_field, ng_commit_coords_field, _ = _wire_fields()
    host, capture = _installed_host()
    app = _App(payload=_response([1, 2, 4]))
    tokenize, _ = _tokenize_to([1, 2, 3])
    middleware = TokenCaptureMiddleware(app, host=host, tokenize_fn=tokenize)

    _, _, out = _drive(middleware, _request(**{ng_capture_field: _text_admission()}))

    assert capture.completed == []
    assert capture.failed == ["engine prompt differs from the captured prompt"]
    assert out[ng_commit_coords_field] == {"disposition": "capture_failed"}


def test_a_context_length_refusal_fails_the_call_and_is_acknowledged():
    ng_capture_field, _, capture_refusal_header = _wire_fields()
    host, capture = _installed_host()
    app = _App(status=400, payload={"detail": "context length exceeded: 9 > 8"})
    tokenize, _ = _tokenize_to([1])
    middleware = TokenCaptureMiddleware(app, host=host, tokenize_fn=tokenize)

    status, headers, _ = _drive(
        middleware, _request(**{ng_capture_field: _text_admission()})
    )

    assert status == 400
    assert capture.failed == ["context_length"]
    assert headers[capture_refusal_header.encode()] == b"c1"


def test_an_engine_error_fails_the_call_without_a_refusal_header():
    ng_capture_field, _, capture_refusal_header = _wire_fields()
    host, capture = _installed_host()
    app = _App(status=500, payload={"detail": "boom"})
    tokenize, _ = _tokenize_to([1])
    middleware = TokenCaptureMiddleware(app, host=host, tokenize_fn=tokenize)

    status, headers, _ = _drive(
        middleware, _request(**{ng_capture_field: _text_admission()})
    )

    assert status == 500
    assert capture.failed == ["engine_error"]
    assert capture_refusal_header.encode() not in headers


def test_a_token_in_call_splices_the_resolved_prefix():
    ng_capture_field, _, _ = _wire_fields()
    host, capture = _installed_host()
    app = _App(payload=_response([5, 6, 1]))
    tokenize, seen = _tokenize_to([5, 6, 1])
    middleware = TokenCaptureMiddleware(app, host=host, tokenize_fn=tokenize)
    admission = {
        "capture_key": "r0",
        "model_call_id": "c2",
        "mode": "token_in",
        "parent_call_id": "c1",
        "prev_len": 2,
        "parent_chain_hash": _PARENT_CHAIN_HASH,
        "required_prefix_token_ids": [5, 6],
    }

    _drive(middleware, _request(**{ng_capture_field: admission}))

    assert seen == [[5, 6]]
    assert capture.began[0].prefix == [5, 6]


def test_token_in_call_resolves_staged_prefix_via_chain_prefix():
    from nemo_rl.data_plane.tq_token_sink import StagedPrefix

    ng_capture_field, _, _ = _wire_fields()
    host, capture = _installed_host()
    host._chain_prefix.fetch_chains.return_value = StagedPrefix(expanded=[5, 6])
    app = _App(payload=_response([5, 6, 1]))
    tokenize, seen = _tokenize_to([5, 6, 1])
    middleware = TokenCaptureMiddleware(app, host=host, tokenize_fn=tokenize)
    admission = {
        "capture_key": "r0",
        "model_call_id": "c2",
        "mode": "token_in",
        "parent_call_id": "c1",
        "prev_len": 2,
        "parent_chain_hash": _PARENT_CHAIN_HASH,
        "staging_chain": ["r0/c1"],
    }

    status, _, _ = _drive(middleware, _request(**{ng_capture_field: admission}))

    assert status == 200
    host._chain_prefix.fetch_chains.assert_called_once_with(["r0/c1"])
    assert seen == [[5, 6]]
    assert capture.began[0].prefix == [5, 6]


def _candidate_admission(
    history: list[dict],
    messages: list[dict],
    *,
    requires_empty_tool_content_equivalence: bool,
) -> dict:
    from nemo_gym.token_id_capture.replay import replay_context, summarize_replay
    from nemo_gym.token_id_capture.staging.records import CaptureAdmission

    return CaptureAdmission(
        capture_key="r0",
        model_call_id="c2",
        mode="candidate",
        requires_empty_tool_content_equivalence=requires_empty_tool_content_equivalence,
        parent_call_id="c1",
        prev_len=2,
        parent_chain_hash=_PARENT_CHAIN_HASH,
        required_prefix_token_ids=[5, 6],
        candidate_replay=summarize_replay(
            replay_context(history, render_digest="b" * 64)
        ),
        request_replay=replay_context(messages, render_digest="b" * 64),
    ).model_dump(mode="json")


def test_candidate_admission_promotes_to_token_in():
    ng_capture_field, _, _ = _wire_fields()
    host, capture = _installed_host()
    app = _App(payload=_response([5, 6, 1]))
    tokenize, seen = _tokenize_to([5, 6, 1])
    middleware = TokenCaptureMiddleware(app, host=host, tokenize_fn=tokenize)

    history = [
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "ok"},
    ]
    messages = history + [{"role": "user", "content": "next"}]
    admission = _candidate_admission(
        history, messages, requires_empty_tool_content_equivalence=False
    )

    status, _, _ = _drive(
        middleware, _request(messages=messages, **{ng_capture_field: admission})
    )

    assert status == 200
    assert seen == [[5, 6]]
    assert capture.began[0].admission.mode == "token_in"
    assert capture.began[0].admission.parent_call_id == "c1"
    assert capture.began[0].prefix == [5, 6]


def test_candidate_admission_demotes_when_empty_tool_content_equivalence_required():
    ng_capture_field, _, _ = _wire_fields()
    host, capture = _installed_host()
    app = _App(payload=_response([1, 2, 3]))
    tokenize, seen = _tokenize_to([1, 2, 3])
    middleware = TokenCaptureMiddleware(app, host=host, tokenize_fn=tokenize)

    history = [
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "ok"},
    ]
    messages = history + [{"role": "user", "content": "next"}]
    admission = _candidate_admission(
        history, messages, requires_empty_tool_content_equivalence=True
    )

    status, _, _ = _drive(
        middleware, _request(messages=messages, **{ng_capture_field: admission})
    )

    assert status == 200
    assert seen == [[]]
    assert capture.began[0].admission.mode == "text"
    assert capture.began[0].admission.parent_call_id is None
    assert capture.began[0].prefix is None


def test_managed_text_admission_with_request_replay_stays_parentless_root():
    from nemo_gym.token_id_capture.replay import replay_context
    from nemo_gym.token_id_capture.staging.records import CaptureAdmission

    ng_capture_field, _, _ = _wire_fields()
    host, capture = _installed_host()
    app = _App(payload=_response([1, 2, 3]))
    tokenize, seen = _tokenize_to([1, 2, 3])
    middleware = TokenCaptureMiddleware(app, host=host, tokenize_fn=tokenize)

    messages = [
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "ok"},
        {"role": "user", "content": "next"},
    ]
    admission = CaptureAdmission(
        capture_key="r0",
        model_call_id="c2",
        mode="text",
        request_replay=replay_context(messages, render_digest="b" * 64),
    ).model_dump(mode="json")

    status, _, _ = _drive(
        middleware, _request(messages=messages, **{ng_capture_field: admission})
    )

    assert status == 200
    assert seen == [[]]
    assert capture.began[0].admission.mode == "text"
    assert capture.began[0].admission.parent_call_id is None
    assert capture.began[0].admission.request_replay is None
    assert capture.began[0].prefix is None


def test_downstream_base_exception_poisons_the_call():
    ng_capture_field, _, _ = _wire_fields()
    host, capture = _installed_host()

    async def failing_app(scope, receive, send):
        raise RuntimeError("downstream exploded")

    tokenize, _ = _tokenize_to([1, 2])
    middleware = TokenCaptureMiddleware(failing_app, host=host, tokenize_fn=tokenize)

    with pytest.raises(RuntimeError, match="downstream exploded"):
        _drive(middleware, _request(**{ng_capture_field: _text_admission()}))

    assert capture.failed == ["engine_error"]
    assert capture.completed == []


def test_non_captured_chat_request_passes_through_when_capture_installed():
    host, capture = _installed_host()
    app = _App(payload={"ok": True})
    tokenize, seen = _tokenize_to([1, 2])
    middleware = TokenCaptureMiddleware(app, host=host, tokenize_fn=tokenize)
    request = _request()

    status, _, out = _drive(middleware, request)

    assert (status, out, seen) == (200, {"ok": True}, [])
    assert app.body == request
    assert capture.began == []
    assert capture.completed == []
    assert capture.failed == []


@pytest.mark.parametrize(
    "extra, message",
    [
        ({"stream": True}, "non-streaming"),
        ({}, "authorized capture prefix"),
    ],
)
def test_unadmittable_calls_are_rejected_before_inference(extra, message):
    ng_capture_field, _, _ = _wire_fields()
    host, capture = _installed_host()
    app = _App()
    # Renders a prompt that does not start with the inline prefix.
    tokenize, _ = _tokenize_to([1, 2])
    middleware = TokenCaptureMiddleware(app, host=host, tokenize_fn=tokenize)
    admission = {
        "capture_key": "r0",
        "model_call_id": "c2",
        "mode": "token_in",
        "parent_call_id": "c1",
        "prev_len": 2,
        "parent_chain_hash": _PARENT_CHAIN_HASH,
        "required_prefix_token_ids": [5, 6],
    }

    status, _, out = _drive(
        middleware, _request(**{ng_capture_field: admission}, **extra)
    )

    assert status == 400
    assert message in out["error"]["message"]
    assert app.body is None
    assert capture.failed == []


@pytest.mark.parametrize("version", [-1, 1.0, True])
def test_rollout_weight_version_must_be_a_non_negative_int(version):
    with pytest.raises(ValueError, match="non-negative int"):
        TrtllmCaptureHost().set_rollout_weight_version(version)


class _InMemorySink:
    """In-memory StagingSink for testing real RolloutTokenCapture round-trips."""

    def __init__(self, staging_key: str = "k1"):
        self.staging_key = staging_key
        self.staged = []

    def stage(self, record, *, attachments=None):
        from nemo_gym.token_id_capture.staging import StageResult

        self.staged.append(record)
        return StageResult(ok=True, staging_key=self.staging_key)


def test_setup_wires_data_plane_chain_prefix_and_dynamic_weight_version(monkeypatch):
    from nemo_gym.token_id_capture.adapters.vllm import VLLMCaptureAdapter
    from nemo_gym.token_id_capture.staging import RolloutTokenCapture
    from nemo_gym.token_id_capture.staging.records import CaptureAdmission

    import nemo_rl.data_plane as data_plane_mod
    import nemo_rl.data_plane.tq_token_sink as tq_token_sink_mod

    dp_cfg = {"backend": "transfer_queue"}
    fake_client = object()
    fake_source = object()
    fake_sink = _InMemorySink(staging_key="stage_part/c1")

    build_client_mock = MagicMock(return_value=fake_client)
    source_cls_mock = MagicMock(return_value=fake_source)
    sink_cls_mock = MagicMock(return_value=fake_sink)

    monkeypatch.setattr(data_plane_mod, "build_data_plane_client", build_client_mock)
    monkeypatch.setattr(tq_token_sink_mod, "TQTokenSource", source_cls_mock)
    monkeypatch.setattr(tq_token_sink_mod, "TQTokenSink", sink_cls_mock)

    host = TrtllmCaptureHost()
    host.setup(dp_cfg, staging_partition="stage_part")

    build_client_mock.assert_called_once_with(dp_cfg, bootstrap=False, segment_size=0)
    source_cls_mock.assert_called_once_with(fake_client, staging_partition="stage_part")
    sink_cls_mock.assert_called_once_with(fake_client, staging_partition="stage_part")
    assert host.installed is True
    assert isinstance(host.token_capture, RolloutTokenCapture)
    assert isinstance(host.token_capture.adapter, VLLMCaptureAdapter)
    assert host._chain_prefix._source is fake_source

    # Verify weight_version_fn dynamically reflects updates and stamps admission-time version.
    call0 = host.token_capture.begin_call(
        CaptureAdmission(capture_key="r0", model_call_id="c0", mode="text")
    )
    assert call0.weight_version == 0

    host.set_rollout_weight_version(7)
    call1 = host.token_capture.begin_call(
        CaptureAdmission(capture_key="r0", model_call_id="c1", mode="text")
    )
    assert call1.weight_version == 7

    # Changing version between begin_call and complete_call keeps the admission-time version.
    host.set_rollout_weight_version(8)
    coords1 = host.token_capture.complete_call(
        call1,
        prompt_token_ids=[1, 2],
        generated_token_ids=[3],
        generated_logprobs=[-0.5],
    )
    assert coords1.disposition == "staged"
    assert coords1.weight_version == 7
    assert fake_sink.staged[-1].weight_version == 7

    call2 = host.token_capture.begin_call(
        CaptureAdmission(capture_key="r0", model_call_id="c2", mode="text")
    )
    assert call2.weight_version == 8


def test_real_rollout_token_capture_round_trip_over_attach_rollout_fields():
    from nemo_gym.token_id_capture.adapters.vllm import VLLMCaptureAdapter
    from nemo_gym.token_id_capture.staging import RolloutTokenCapture

    from nemo_rl.models.generation.trtllm.trtllm_disagg_server import (
        attach_rollout_fields,
    )

    ng_capture_field, ng_commit_coords_field, _ = _wire_fields()
    sink = _InMemorySink(staging_key="k1")
    host = TrtllmCaptureHost()
    host.set_rollout_weight_version(5)
    host.install_token_capture(
        RolloutTokenCapture(
            sink=sink,
            weight_version_fn=lambda: host._rollout_weight_version,
            adapter=VLLMCaptureAdapter(),
        )
    )

    pd_response = attach_rollout_fields(
        {
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": "ok"},
                    "token_ids": [7, 8],
                    "logprobs": {
                        "content": [
                            {"token": "token_id:7", "logprob": -0.1},
                            {"token": "token_id:8", "logprob": -0.2},
                        ]
                    },
                }
            ],
            "prompt_token_ids": [1, 2, 3],
        }
    )
    app = _App(payload=pd_response)
    tokenize, _ = _tokenize_to([1, 2, 3])
    middleware = TokenCaptureMiddleware(app, host=host, tokenize_fn=tokenize)

    status, _, out = _drive(
        middleware, _request(**{ng_capture_field: _text_admission()})
    )

    assert status == 200
    coords = out[ng_commit_coords_field]
    assert coords["disposition"] == "staged"
    assert coords["staging_key"] == "k1"
    assert coords["weight_version"] == 5
    assert "prompt_token_ids" not in out
    [choice] = out["choices"]
    assert "logprobs" not in choice and "token_ids" not in choice
    assert set(choice["message"]) == {"role", "content"}

    assert len(sink.staged) == 1
    record = sink.staged[0]
    assert record.token_ids_delta == [1, 2, 3, 7, 8]
    assert record.token_mask_delta == [0.0, 0.0, 0.0, 1.0, 1.0]
    assert record.generation_log_probs_delta == pytest.approx(
        [0.0, 0.0, 0.0, -0.1, -0.2]
    )
    assert record.weight_version == 5


def test_capture_and_drop_gym_middleware_stack_tokenizes_once_and_strips_gym_fields():
    from nemo_rl.models.generation.trtllm.trtllm_disagg_server import (
        _DropGymOnlyRequestFields,
    )

    ng_capture_field, _, _ = _wire_fields()
    host, capture = _installed_host()
    app = _App(payload=_response([1, 2, 3]))
    tokenize, seen = _tokenize_to([1, 2, 3])
    middleware = TokenCaptureMiddleware(
        _DropGymOnlyRequestFields(app, tokenize_fn=tokenize),
        host=host,
        tokenize_fn=tokenize,
    )

    status, _, _ = _drive(
        middleware,
        _request(
            return_token_ids=True,
            required_prefix_token_ids=[9],
            parallel_tool_calls=True,
            **{ng_capture_field: _text_admission()},
        ),
    )

    assert status == 200
    assert len(seen) == 1
    assert app.body is not None
    assert "prompt_token_ids_b64" in app.body
    assert ng_capture_field not in app.body
    assert "return_token_ids" not in app.body
    assert "required_prefix_token_ids" not in app.body
    assert "parallel_tool_calls" not in app.body
    assert len(capture.completed) == 1
