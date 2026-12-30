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

import asyncio
import json
import sys
import types
from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient, Response

from nemo_rl.models.generation.prefix_recovery import NoPrefixRecovery
from nemo_rl.models.generation.tito import TITO_GENERATE_ROUTE, TitoGenerateRequest
from nemo_rl.models.generation.vllm.tito_route import (
    register_tito_route,
    resolve_tito_parent,
)

MAX_MODEL_LEN = 16


def _admission(mode="token_in", *, prev_len=3, generation_cut=None, root_reason=None):
    admission = types.SimpleNamespace(
        mode=mode,
        root_reason=root_reason,
        model_call_id="call-2",
        parent_call_id="call-1",
        required_prefix_token_ids=[],
        prev_len=prev_len,
        generation_cut=generation_cut,
    )
    admission.model_copy = lambda update: types.SimpleNamespace(
        **{**vars(admission), **update}
    )
    return admission


def _worker(*, parent=(1, 2, 3)):
    worker = MagicMock()
    worker._run_capture_io = AsyncMock(
        side_effect=lambda executor, function, *args: function(*args)
    )
    worker.cfg = {
        "temperature": 1.0,
        "top_p": 1.0,
        "top_k": 20,
        "val_temperature": 0.0,
        "val_top_p": 1.0,
        "val_top_k": None,
        "stop_token_ids": [9],
        "vllm_cfg": {},
    }
    worker._prefix_recovery = NoPrefixRecovery()
    worker._resolve_admission_prefix.return_value = list(parent)
    worker._context_refusal_headers.return_value = {"x-refused": "call-2"}
    worker._finish_request_capture.side_effect = lambda request, content: {
        **content,
        "ng_commit_coords": {"staged": True},
    }
    return worker


def test_parent_of_a_root_is_empty():
    worker = _worker()

    _, parent = asyncio.run(resolve_tito_parent(worker, _admission("text", prev_len=0)))

    assert parent == []
    worker._resolve_admission_prefix.assert_not_called()


@pytest.mark.parametrize(
    "admission,match",
    [
        (_admission("candidate"), "decided capture admission"),
        (_admission(prev_len=4), "resolved to 3 tokens"),
        (_admission(generation_cut="cut"), "does not restore generation prefixes"),
    ],
)
def test_parent_resolution_rejects_an_unusable_admission(admission, match):
    with pytest.raises(ValueError, match=match):
        asyncio.run(resolve_tito_parent(_worker(), admission))


def test_parent_resolution_rejects_a_restored_generation_prefix():
    worker = _worker()
    worker._prefix_recovery = MagicMock()
    worker._prefix_recovery.resolve_restore = AsyncMock(
        side_effect=lambda admission, parent: (admission, "cut")
    )

    with pytest.raises(ValueError, match="does not restore generation prefixes"):
        asyncio.run(resolve_tito_parent(worker, _admission()))


class _App:
    def __init__(self):
        self.routes = {}

    def post(self, path):
        def decorator(handler):
            self.routes[path] = handler
            return handler

        return decorator


@pytest.fixture
def route(monkeypatch):
    """Build the route against stub vLLM modules; return its handler and parts."""

    class SamplingParams:
        def __init__(self, **kwargs):
            self.__dict__.update(kwargs)

    for name, attrs in {
        "vllm": {},
        "vllm.entrypoints": {},
        "vllm.entrypoints.serve": {},
        "vllm.entrypoints.serve.utils": {},
        "vllm.entrypoints.serve.utils.api_utils": {
            "get_max_tokens": lambda limit, requested, length, defaults, cap: min(
                limit - length,
                requested or defaults.get("max_tokens", limit),
                cap or limit,
            ),
            "with_cancellation": lambda handler: handler,
        },
        "vllm.sampling_params": {
            "SamplingParams": SamplingParams,
            "RequestOutputKind": types.SimpleNamespace(FINAL_ONLY="final"),
        },
    }.items():
        module = types.ModuleType(name)
        for attr_name, value in attrs.items():
            setattr(module, attr_name, value)
        monkeypatch.setitem(sys.modules, name, module)

    worker = _worker()
    engine_client = MagicMock()
    engine_client.model_config.max_model_len = MAX_MODEL_LEN
    engine_client.model_config.get_diff_sampling_param.return_value = {}
    engine_client.model_config.generation_config = "auto"
    engine_client.model_config.override_generation_config = {}
    engine_client.renderer.render_cmpl_async = AsyncMock(return_value=["engine-input"])
    generation = types.SimpleNamespace(
        index=0,
        token_ids=[7, 9],
        logprobs=[
            {7: types.SimpleNamespace(logprob=-0.5)},
            {9: types.SimpleNamespace(logprob=-0.25)},
        ],
        finish_reason="stop",
        stop_reason=9,
    )
    calls = []

    priorities = []

    async def generate(engine_input, sampling_params, request_id, *, priority):
        priorities.append(priority)
        calls.append((engine_input, sampling_params))
        yield types.SimpleNamespace(outputs=[generation])

    engine_client.generate = generate
    abort = AsyncMock()
    app = FastAPI()
    register_tito_route(
        app,
        worker=worker,
        engine_client=engine_client,
        abort_request_capture=abort,
        reject_root_reasons=frozenset({"no_prefix_match"}),
    )
    return types.SimpleNamespace(
        app=app,
        handler=next(
            route.endpoint for route in app.routes if route.path == TITO_GENERATE_ROUTE
        ),
        worker=worker,
        engine_client=engine_client,
        calls=calls,
        priorities=priorities,
        generation=generation,
        abort=abort,
    )


def _request(**fields):
    return TitoGenerateRequest(
        **{"token_ids": [4, 5], "temperature": 1.0, "top_p": 1.0, **fields}
    )


def _body(response):
    return json.loads(response.body)


async def _post(route, payload: dict) -> Response:
    async with AsyncClient(
        transport=ASGITransport(app=route.app), base_url="http://test"
    ) as client:
        return await client.post(TITO_GENERATE_ROUTE, json=payload)


@pytest.mark.parametrize(
    "fields,match",
    [
        ({"temperature": 0.5}, "matches neither"),
        ({"top_p": 0.5}, "matches neither"),
        ({"top_k": 4}, "must be unset or match"),
        ({"temperature": 0.0, "top_k": 20}, "must be unset or match"),
    ],
)
def test_http_rejects_off_policy_sampling_before_capture(route, fields, match):
    response = asyncio.run(_post(route, _request(**fields).model_dump()))

    assert response.status_code == 400
    assert match in response.json()["error"]["message"]
    assert response.json()["error"]["param"] is None
    route.worker._capture_admission.assert_not_called()
    route.worker._begin_request_capture.assert_not_called()
    route.engine_client.renderer.render_cmpl_async.assert_not_called()
    assert not route.calls


@pytest.mark.parametrize("temperature,expected_top_k", [(1.0, 20), (0.0, -1)])
def test_http_serves_the_matched_sampling_profile(route, temperature, expected_top_k):
    response = asyncio.run(_post(route, _request(temperature=temperature).model_dump()))

    assert response.status_code == 200
    ((_, params),) = route.calls
    assert params.temperature == temperature
    assert params.top_k == expected_top_k
    assert params.min_p == 0.0
    assert params.repetition_penalty == 1.0
    assert route.worker._run_capture_io.await_args.args[:2] == (
        route.worker._capture_write_executor,
        route.worker._finish_request_capture,
    )


@pytest.mark.nemo_gym
@pytest.mark.parametrize("capture", [{"model_call_id": "missing-key"}, {"mode": "bad"}])
def test_http_rejects_malformed_capture_before_generation(route, capture):
    from nemo_gym.token_id_capture.staging.records import CaptureAdmission

    route.worker._capture_admission.side_effect = (
        lambda request: CaptureAdmission.model_validate(request.ng_capture)
    )
    response = asyncio.run(_post(route, _request(ng_capture=capture).model_dump()))

    assert response.status_code == 400
    assert response.json()["error"]["param"] == "ng_capture"
    assert "validation error" in response.json()["error"]["message"]
    route.worker._begin_request_capture.assert_not_called()
    route.engine_client.renderer.render_cmpl_async.assert_not_called()
    assert not route.calls


def test_http_rejects_a_cut_before_no_prefix_recovery_clears_it(route):
    route.worker._capture_admission.return_value = _admission(generation_cut="cut")
    response = asyncio.run(
        _post(route, _request(ng_capture={"model_call_id": "call-2"}).model_dump())
    )

    assert response.status_code == 400
    assert "does not restore generation prefixes" in response.json()["error"]["message"]
    route.worker._resolve_admission_prefix.assert_not_called()
    route.worker._begin_request_capture.assert_not_called()
    assert not route.calls


def test_uncaptured_call_generates_from_the_submitted_tokens(route):
    route.worker._finish_request_capture.side_effect = lambda request, content: content

    response = asyncio.run(route.handler(_request(max_tokens=3), MagicMock()))

    assert _body(response) == {
        "call_id": None,
        "prompt_token_count": 2,
        "token_ids": [7, 9],
        "logprobs": [-0.5, -0.25],
        "finish_reason": "stop",
        "stop_reason": 9,
        "ng_commit_coords": None,
    }
    route.worker._capture_admission.assert_not_called()
    route.engine_client.renderer.render_cmpl_async.assert_awaited_once_with(
        [{"prompt_token_ids": [4, 5]}]
    )
    ((_, sampling_params),) = route.calls
    assert (sampling_params.top_k, sampling_params.max_tokens) == (20, 3)
    assert sampling_params.stop_token_ids == [9]


@pytest.mark.parametrize("token", [True, 1.0, "1", -1])
def test_http_rejects_non_token_ids(route, token):
    response = asyncio.run(
        _post(route, {**_request().model_dump(), "token_ids": [token]})
    )
    assert response.status_code == 422
    route.worker._begin_request_capture.assert_not_called()


def test_token_priority_uses_the_same_arrival_clock_as_chat(route, monkeypatch):
    from nemo_rl.models.generation.vllm.config import aged_turn_priority

    monkeypatch.setattr("time.time_ns", lambda: 2_000_000_000)
    route.worker.cfg["vllm_cfg"]["turn_priority_aging_s"] = 1.0
    asyncio.run(route.handler(_request(), MagicMock()))
    older_chat = aged_turn_priority(0, aging_s=1.0, arrival_ms=1000)
    newer_chat = aged_turn_priority(0, aging_s=1.0, arrival_ms=3000)
    assert older_chat < route.priorities[0] < newer_chat


def test_conflicting_inline_parent_refused_before_capture(route):
    admission = _admission()
    admission.required_prefix_token_ids = [1, 2, 4]
    route.worker._capture_admission.return_value = admission
    response = asyncio.run(_post(route, _request(ng_capture={}).model_dump()))
    assert response.status_code == 400
    assert "Inline prefix" in response.json()["error"]["message"]
    route.worker._begin_request_capture.assert_not_called()


@pytest.mark.parametrize("inline", [[], [1, 2, 3]])
def test_captured_call_continues_its_parent(route, inline):
    admission = _admission()
    admission.required_prefix_token_ids = inline
    route.worker._capture_admission.return_value = admission
    request = _request(ng_capture={"model_call_id": "call-2"})

    response = asyncio.run(route.handler(request, MagicMock()))

    body = _body(response)
    assert (body["call_id"], body["prompt_token_count"]) == ("call-2", 5)
    assert route.worker._run_capture_io.await_args_list[0].args == (
        route.worker._capture_read_executor,
        route.worker._resolve_admission_prefix,
        admission,
    )
    route.worker._begin_request_capture.assert_called_once_with(
        request,
        [1, 2, 3, 4, 5],
        admission=admission,
        prefix_token_ids=[1, 2, 3],
        rewritten_history=False,
    )
    route.engine_client.renderer.render_cmpl_async.assert_awaited_once_with(
        [{"prompt_token_ids": [1, 2, 3, 4, 5]}]
    )
    ((_, sampling_params),) = route.calls
    assert sampling_params.max_tokens == MAX_MODEL_LEN - 5
    staged = route.worker._finish_request_capture.call_args.args[1]
    assert staged["choices"][0]["message"]["generation_token_ids"] == [7, 9]


@pytest.mark.parametrize(
    "admission,token_ids,match,refused",
    [
        (None, [4, 5], "requires token capture", False),
        (_admission("candidate"), [4, 5], "decided capture admission", False),
        (
            _admission("text", prev_len=0, root_reason="no_prefix_match"),
            [4, 5],
            "start a new root (no_prefix_match)",
            False,
        ),
        (_admission(), [4] * MAX_MODEL_LEN, "maximum context length", True),
    ],
)
def test_refused_call_generates_nothing(route, admission, token_ids, match, refused):
    route.worker._capture_admission.return_value = admission
    request = _request(token_ids=token_ids, ng_capture={"model_call_id": "call-2"})

    response = asyncio.run(route.handler(request, MagicMock()))

    assert response.status_code == 400
    assert match in _body(response)["error"]["message"]
    assert (response.headers.get("x-refused") == "call-2") is refused
    assert not route.calls
    route.worker._begin_request_capture.assert_not_called()


def test_engine_failure_fails_the_capture(route):
    route.worker._capture_admission.return_value = _admission()
    route.engine_client.renderer.render_cmpl_async.side_effect = RuntimeError("boom")
    request = _request(ng_capture={"model_call_id": "call-2"})

    with pytest.raises(RuntimeError, match="boom"):
        asyncio.run(route.handler(request, MagicMock()))

    route.abort.assert_awaited_once_with(request, "engine_error")
    route.worker._finish_request_capture.assert_not_called()


@pytest.mark.parametrize("requested", [None, 10])
@pytest.mark.parametrize("source", ["auto", "custom"])
def test_output_cap_applies_with_or_without_a_request_limit(route, source, requested):
    config = route.engine_client.model_config
    config.generation_config = source
    if source == "auto":
        config.override_generation_config = {"max_new_tokens": 3}
    else:
        config.get_diff_sampling_param.return_value = {"max_tokens": 3}
    app = _App()
    register_tito_route(
        app,
        worker=route.worker,
        engine_client=route.engine_client,
        abort_request_capture=route.abort,
        reject_root_reasons=frozenset(),
    )
    asyncio.run(
        app.routes[TITO_GENERATE_ROUTE](_request(max_tokens=requested), MagicMock())
    )
    assert route.calls[0][1].max_tokens == 3


def test_engine_error_choice_aborts_without_staging(route):
    route.worker._capture_admission.return_value = _admission()
    route.generation.finish_reason = "error"
    route.generation.token_ids = []
    route.generation.logprobs = []
    request = _request(ng_capture={"model_call_id": "call-2"})
    with pytest.raises(RuntimeError, match="failed to generate"):
        asyncio.run(route.handler(request, MagicMock()))
    route.abort.assert_awaited_once_with(request, "engine_error")
    route.worker._finish_request_capture.assert_not_called()


def test_token_only_disconnect_aborts_capture(route):
    route.worker._capture_admission.return_value = _admission()
    route.engine_client.renderer.render_cmpl_async.side_effect = (
        asyncio.CancelledError()
    )
    request = _request(ng_capture={"model_call_id": "call-2"})

    with pytest.raises(asyncio.CancelledError):
        asyncio.run(route.handler(request, MagicMock()))

    route.abort.assert_awaited_once_with(request, "client_disconnect")
    route.worker._finish_request_capture.assert_not_called()


@pytest.fixture
def captured_route(route):
    from nemo_gym.token_id_capture.adapters.vllm import VLLMCaptureAdapter
    from nemo_gym.token_id_capture.staging import install_capture
    from nemo_gym.token_id_capture.staging.records import StageResult

    from nemo_rl.models.generation.prefix_recovery import CaptureRegistry
    from nemo_rl.models.generation.vllm.vllm_worker_async import (
        VllmAsyncGenerationWorkerImpl,
    )

    class Sink:
        def __init__(self):
            self.records = []

        def stage(self, record, *, attachments=None):
            self.records.append(record)
            return StageResult(ok=True, staging_key=record.model_call_id)

    worker = VllmAsyncGenerationWorkerImpl.__new__(VllmAsyncGenerationWorkerImpl)
    worker.cfg = route.worker.cfg
    worker._capture_registry = CaptureRegistry()
    worker._prefix_recovery = NoPrefixRecovery()
    worker._capture_top_logprobs = 0
    worker._cut_routes_dtype = None
    # Inline prefixes never read the staged-chain cache.
    worker._chain_prefix = None
    sink = Sink()
    install_capture(
        worker, sink=sink, weight_version_fn=lambda: 7, adapter=VLLMCaptureAdapter()
    )
    app = _App()
    register_tito_route(
        app,
        worker=worker,
        engine_client=route.engine_client,
        abort_request_capture=route.abort,
        reject_root_reasons=frozenset(),
    )
    handler = app.routes[TITO_GENERATE_ROUTE]

    return worker, sink, handler


@pytest.mark.nemo_gym
@pytest.mark.parametrize("enabled", [False, True])
def test_rewritten_root_respects_forest_policy(captured_route, enabled):
    from nemo_gym.token_id_capture.replay import replay_context

    worker, sink, handler = captured_route
    worker._invalidate_rewritten_history = enabled
    replay = replay_context(
        [
            {"role": "user", "content": "start"},
            {"role": "assistant", "content": "old"},
            {"role": "user", "content": "again"},
        ],
        render_digest="a" * 64,
    )
    request = _request(
        ng_capture={
            "capture_key": "rollout",
            "model_call_id": "second",
            "mode": "text",
            "root_reason": "no_prefix_match",
            "request_replay": replay.model_dump(mode="json"),
        }
    )
    response = _body(asyncio.run(handler(request, MagicMock())))
    assert response["ng_commit_coords"]["disposition"] == (
        "capture_failed" if enabled else "staged"
    )
    assert len(sink.records) == (0 if enabled else 1)


@pytest.mark.nemo_gym
def test_token_only_calls_stage_a_training_row(captured_route):
    """A root call and its continuation linearize into one exact training row."""
    from nemo_gym.token_id_capture.staging.rebuild import verify_and_linearize
    from nemo_gym.token_id_capture.staging.records import (
        CallRecord,
        RolloutReceipt,
        StagedCallBaseSnapshot,
    )

    _, sink, handler = captured_route
    root = _body(
        asyncio.run(
            handler(
                _request(
                    token_ids=[1, 2, 3],
                    ng_capture={
                        "capture_key": "rollout",
                        "model_call_id": "first",
                        "mode": "text",
                    },
                ),
                MagicMock(),
            )
        )
    )
    parent = [1, 2, 3, *root["token_ids"]]
    continuation = _body(
        asyncio.run(
            handler(
                _request(
                    token_ids=[4, 5],
                    ng_capture={
                        "capture_key": "rollout",
                        "model_call_id": "second",
                        "mode": "token_in",
                        "parent_call_id": "first",
                        "prev_len": len(parent),
                        "parent_chain_hash": root["ng_commit_coords"]["chain_hash"],
                        "required_prefix_token_ids": parent,
                    },
                ),
                MagicMock(),
            )
        )
    )

    assert continuation["prompt_token_count"] == len(parent) + 2
    snapshots, manifest = [], []
    for record in sink.records:
        payload = record.model_dump()
        snapshots.append(
            StagedCallBaseSnapshot(
                **{
                    key: value
                    for key, value in payload.items()
                    if key in StagedCallBaseSnapshot.model_fields
                }
            )
        )
        manifest.append(
            CallRecord(
                staging_key=record.model_call_id,
                response_id="response-" + record.model_call_id,
                **{
                    key: value
                    for key, value in payload.items()
                    if key in CallRecord.model_fields and key != "staging_key"
                },
            )
        )
    row = verify_and_linearize(
        RolloutReceipt(
            capture_key="rollout",
            terminal_model_call_id="second",
            manifest=manifest,
            terminal_selection="declared",
        ),
        snapshots,
    )
    assert row.token_ids == [1, 2, 3, 7, 9, 4, 5, 7, 9]
    assert row.token_mask == [0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0, 1.0]
    assert row.logprobs == [0.0, 0.0, 0.0, -0.5, -0.25, 0.0, 0.0, -0.5, -0.25]
    assert row.model_call_ids == ["first", "second"]
