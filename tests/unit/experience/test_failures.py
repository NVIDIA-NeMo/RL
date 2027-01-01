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

"""Tests for the rollout failure taxonomy.

The split these tests pin down is load-bearing: an infra failure re-dispatches the
prompt onto another shard, a data failure does not. Misclassifying data as infra
retries a doomed prompt; misclassifying infra as data fails a recoverable run.
"""

import asyncio
import json
import sys
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import aiohttp
import pytest
import ray.exceptions
from multidict import CIMultiDict, CIMultiDictProxy
from omegaconf import OmegaConf
from ray import cloudpickle as ray_cloudpickle
from yarl import URL

from nemo_rl.environments.nemo_gym import (
    _GYM_VALIDATION_PREFIX_BYTES,
    NemoGym,
    _gym_failure_row_error,
    _typed_gym_failure,
)
from nemo_rl.experience.failures import (
    FailureClass,
    GenerationUnavailable,
    GymAdmissionClosed,
    GymRowFailure,
    GymTerminalEpisodeFailure,
    GymTransportError,
    NoHealthyShards,
    RolloutDataFailure,
    RolloutFailure,
    RolloutInfraFailure,
    RolloutRedispatchExhausted,
    RolloutStall,
    RolloutTimeout,
    classify_rollout_failure,
    http_status_is_infra,
    is_terminal_gym_episode_failure,
)
from tests.unit.environments.test_nemo_gym_health import _fake_gym_startup, _unspun


class ClientOSError(OSError):
    """A look-alike for aiohttp's ClientOSError, used to exercise the name fallback.

    Named exactly as aiohttp names it, because the fallback path matches on MRO class
    name for environments where aiohttp cannot be imported. The shape matters too:
    aiohttp's ClientOSError derives from OSError but *not* from ConnectionError, so an
    isinstance-only table would miss it.
    """


def _response_error(status: int) -> aiohttp.ClientResponseError:
    return aiohttp.ClientResponseError(
        None, (), status=status, message=f"synthetic {status}"
    )


INFRA_CASES = [
    pytest.param(RolloutInfraFailure("x"), id="infra-base"),
    pytest.param(RolloutTimeout("x"), id="timeout"),
    pytest.param(GenerationUnavailable("x"), id="generation-unavailable"),
    pytest.param(NoHealthyShards("x"), id="no-healthy-shards"),
    pytest.param(GymTransportError("x"), id="gym-transport"),
    pytest.param(TimeoutError("x"), id="builtin-timeout"),
    pytest.param(asyncio.TimeoutError("x"), id="asyncio-timeout"),
    pytest.param(ConnectionRefusedError("x"), id="connection-refused"),
    pytest.param(ConnectionResetError("x"), id="connection-reset"),
    pytest.param(ray.exceptions.RayActorError(), id="ray-actor-error"),
    pytest.param(ray.exceptions.ActorDiedError(), id="ray-actor-died"),
    pytest.param(ray.exceptions.WorkerCrashedError(), id="ray-worker-crashed"),
    pytest.param(ray.exceptions.LocalRayletDiedError(), id="ray-raylet-died"),
    pytest.param(ray.exceptions.GetTimeoutError(), id="ray-get-timeout"),
    pytest.param(ray.exceptions.RpcError("boom"), id="ray-rpc-error"),
    pytest.param(ray.exceptions.NodeDiedError("boom"), id="ray-node-died"),
    pytest.param(ClientOSError("x"), id="client-os-error-by-name-fallback"),
    # Real aiohttp transport errors -- the ones a dying vLLM endpoint produces.
    pytest.param(
        aiohttp.ClientConnectorError(None, OSError("refused")),
        id="aiohttp-connector-error",
    ),
    pytest.param(aiohttp.ServerDisconnectedError(), id="aiohttp-server-disconnected"),
    pytest.param(aiohttp.ServerTimeoutError(), id="aiohttp-server-timeout"),
    pytest.param(aiohttp.ClientPayloadError("truncated"), id="aiohttp-payload-error"),
]

DATA_CASES = [
    pytest.param(RolloutDataFailure("x"), id="data-base"),
    pytest.param(ValueError("prompt too long"), id="value-error"),
    pytest.param(AssertionError("non-contiguous tokens"), id="assertion-error"),
    pytest.param(KeyError("reward"), id="key-error"),
    pytest.param(RuntimeError("generation logprobs contain NaN"), id="runtime-error"),
]


@pytest.mark.parametrize("exc", INFRA_CASES)
def test_infra_exceptions_classify_as_infra(exc):
    assert classify_rollout_failure(exc) is FailureClass.INFRA


@pytest.mark.parametrize("exc", DATA_CASES)
def test_unrecognized_and_data_exceptions_classify_as_data(exc):
    assert classify_rollout_failure(exc) is FailureClass.DATA


@pytest.mark.parametrize("status", [500, 502, 503, 504, 520, 408, 429])
def test_server_side_and_retriable_http_statuses_are_infra(status):
    assert classify_rollout_failure(_response_error(status)) is FailureClass.INFRA


@pytest.mark.parametrize("status", [400, 401, 403, 404, 413, 422])
def test_client_side_http_statuses_are_data(status):
    """A 4xx describes the request, so another shard would reject it identically.

    The motivating case is real: vLLM answers an over-long prompt with
    ``400 {"message": "This model's maximum context length is ..."}``. Re-dispatching
    that burns the infra budget on a prompt no shard can serve.
    """
    assert classify_rollout_failure(_response_error(status)) is FailureClass.DATA


def test_every_status_nemo_gym_retries_is_classified_infra():
    """Stay consistent with NeMo-Gym's own retry set.

    Gym retries RETRY_ERROR_CODES = [429, 502, 503, 504, 520] + [500] internally
    (nemo_gym/openai_utils.py). Anything Gym considers worth retrying must not be
    treated here as a permanent property of the prompt.
    """
    for status in (429, 500, 502, 503, 504, 520):
        assert classify_rollout_failure(_response_error(status)) is FailureClass.INFRA


def test_infra_cause_promotes_an_otherwise_unrecognized_exception():
    """A wrapper around a dead actor is still an infrastructure failure."""
    exc = RuntimeError("rollout failed")
    exc.__cause__ = ray.exceptions.RayActorError()
    assert classify_rollout_failure(exc) is FailureClass.INFRA


def test_explicit_data_failure_wins_over_an_infra_cause():
    """Callers that know a failure is prompt-specific must not be second-guessed.

    A data failure can legitimately be raised while some infra error sits in the cause
    chain (e.g. a shard hiccup surfaced as an empty generation that the prompt would
    reproduce anyway). The explicit classification is authoritative.
    """
    exc = RolloutDataFailure("prompt exceeds max_model_len")
    exc.__cause__ = ConnectionResetError("x")
    assert classify_rollout_failure(exc) is FailureClass.DATA


def test_cause_chain_is_walked_more_than_one_level():
    outer = RuntimeError("outer")
    middle = RuntimeError("middle")
    middle.__cause__ = TimeoutError("inner")
    outer.__cause__ = middle
    assert classify_rollout_failure(outer) is FailureClass.INFRA


def test_cyclic_cause_chain_terminates():
    """A self-referential chain must not spin the classifier."""
    a = RuntimeError("a")
    b = RuntimeError("b")
    a.__cause__ = b
    b.__cause__ = a
    assert classify_rollout_failure(a) is FailureClass.DATA


def test_cause_chain_deeper_than_the_bound_terminates():
    head = RuntimeError("0")
    node = head
    for i in range(1, 50):
        nxt = RuntimeError(str(i))
        node.__cause__ = nxt
        node = nxt
    # The infra marker sits past the bound, so it is not reached -- but the call must
    # still return rather than walk 50 links.
    node.__cause__ = TimeoutError("deep")
    assert classify_rollout_failure(head) is FailureClass.DATA


def test_context_is_not_followed():
    """Only __cause__ (explicit `raise ... from`) counts, not incidental __context__.

    __context__ is set by any exception raised inside an except block, so following it
    would let an unrelated earlier error silently reclassify this one.
    """
    exc = ValueError("bad prompt")
    exc.__context__ = ray.exceptions.RayActorError()
    assert classify_rollout_failure(exc) is FailureClass.DATA


def test_redispatch_exhausted_is_not_catchable_as_a_rollout_failure():
    """The per-attempt retry loop catches RolloutFailure; this must escape it."""
    assert not issubclass(RolloutRedispatchExhausted, RolloutFailure)
    assert not issubclass(RolloutStall, RolloutFailure)


def test_infra_and_data_are_disjoint_branches_of_one_base():
    assert issubclass(RolloutInfraFailure, RolloutFailure)
    assert issubclass(RolloutDataFailure, RolloutFailure)
    assert not issubclass(RolloutInfraFailure, RolloutDataFailure)
    assert not issubclass(RolloutDataFailure, RolloutInfraFailure)


@pytest.mark.parametrize("wrapper", ["direct", "cause", "ray", "group"])
def test_terminal_episode_failure_survives_serialization_and_wrappers(
    wrapper: str,
) -> None:
    terminal = GymTerminalEpisodeFailure("task weather:0 failed during seed")
    restored = ray_cloudpickle.loads(ray_cloudpickle.dumps(terminal))
    assert isinstance(restored, GymTerminalEpisodeFailure)
    assert str(restored) == str(terminal)
    error = restored
    if wrapper == "cause":
        error = RuntimeError("rollout wrapper")
        error.__cause__ = restored
    elif wrapper == "ray":
        error = ray.exceptions.RayTaskError("run_rollouts", "traceback", restored)
    elif wrapper == "group":
        error = ExceptionGroup(
            "siblings failed", [GenerationUnavailable("worker lost"), restored]
        )

    assert is_terminal_gym_episode_failure(error)
    assert classify_rollout_failure(error) is FailureClass.DATA


def test_terminal_episode_detection_ignores_context_and_terminates_on_cycles() -> None:
    error = RuntimeError("unrelated failure")
    error.__context__ = GymTerminalEpisodeFailure("earlier failure")
    error.__cause__ = error

    assert not is_terminal_gym_episode_failure(error)
    assert not is_terminal_gym_episode_failure(GenerationUnavailable("retry me"))


class TestTheRayActorBoundary:
    """Gym converts header proxies for pickling; raw aiohttp errors stress the boundary.

    Even a serializable HTTP 422 needs its body classified before reaching the driver.
    """

    @staticmethod
    def _realistic_response_error(status: int) -> aiohttp.ClientResponseError:
        """Built the way aiohttp's ``raise_for_status`` builds it -- with real headers."""
        headers = CIMultiDictProxy(CIMultiDict({"Content-Type": "application/json"}))
        request_info = aiohttp.RequestInfo(
            URL("http://gym/run"), "POST", headers, URL("http://gym")
        )
        return aiohttp.ClientResponseError(
            request_info,
            (),
            status=status,
            message=f"synthetic {status}",
            headers=headers,
        )

    def test_the_realistic_error_cannot_survive_pickling(self):
        """Raw header proxies can prevent the driver from receiving the status."""
        with pytest.raises(Exception):
            ray_cloudpickle.dumps(self._realistic_response_error(503))

    def test_the_headerless_shape_pickles_which_is_why_the_other_tests_missed_this(
        self,
    ):
        ray_cloudpickle.dumps(_response_error(503))

    @pytest.mark.parametrize(
        ("status", "expected"),
        [
            (500, FailureClass.INFRA),  # what Gym's middleware turns inner errors into
            (503, FailureClass.INFRA),
            (408, FailureClass.INFRA),
            (429, FailureClass.INFRA),
            (400, FailureClass.DATA),  # context-length overflow and friends
            (404, FailureClass.DATA),
        ],
    )
    def test_what_nemo_gym_raises_survives_the_boundary_and_still_classifies(
        self, status, expected
    ):
        typed = _typed_gym_failure(self._realistic_response_error(status))
        assert typed is not None, f"HTTP {status} should have been classified at source"
        # The boundary itself.
        restored = ray_cloudpickle.loads(ray_cloudpickle.dumps(typed))
        assert classify_rollout_failure(restored) is expected
        assert str(status) in str(restored), "the status must survive for the operator"

    def test_an_exception_without_a_status_is_left_untouched(self):
        """No status means no HTTP verdict to make; the caller re-raises as-is."""
        assert _typed_gym_failure(RuntimeError("not an HTTP failure")) is None

    def test_wrapped_webarena_seed_failure_is_infrastructure(self):
        """Gym's outer 422 must not hide a transient site/resource-server outage."""
        inner_500 = self._realistic_response_error(500)
        inner_500.response_content = (
            b'{"detail":"WebArena seed failed: RuntimeError: '
            b'Page.goto: net::ERR_CONNECTION_REFUSED"}'
        )
        # Pinned Gym formats /seed_session failures with repr(exc), which omits
        # inner_500.response_content and leaves only ClientResponseError status=500.
        assert "ERR_CONNECTION_REFUSED" not in repr(inner_500)
        interrupted = aiohttp.ClientPayloadError("Response payload is not completed")
        for detail in (
            f'WebArenaRolloutError("WebArena seed failed: {inner_500!r}")',
            f'WebArenaRolloutError("WebArena seed failed: {interrupted!r}")',
            'WebArenaRolloutError("WebArena seed failed: '
            "ClientConnectorError(ConnectionKey(), OSError(111, 'Connect call failed'))\")",
            'WebArenaRolloutError("WebArena seed failed: '
            'Page.goto: net::ERR_CONNECTION_REFUSED")',
        ):
            error = self._realistic_response_error(422)
            error.response_content = json.dumps({"detail": detail}).encode()

            typed = _typed_gym_failure(error)

            assert isinstance(typed, GymTransportError)
            restored = ray_cloudpickle.loads(ray_cloudpickle.dumps(typed))
            assert classify_rollout_failure(restored) is FailureClass.INFRA
            assert "WebArena seed failed" in str(restored)
            assert detail not in str(restored)

    def test_ordinary_422_remains_a_data_failure(self):
        """A prompt-specific 422 still uses the bounded data retry budget."""
        for detail in (
            "invalid task payload",
            f"WebArena seed failed: {self._realistic_response_error(400)!r}",
            "Seed response contained no observation",
        ):
            error = self._realistic_response_error(422)
            error.response_content = json.dumps({"detail": detail}).encode()

            assert isinstance(_typed_gym_failure(error), RolloutDataFailure)

    def test_webarena_setup_failure_remains_a_data_failure(self):
        error = self._realistic_response_error(422)
        error.response_content = (
            b'{"detail":"WebArena seed failed: initial_setup failed for task 7: '
            b'connection refused"}'
        )

        assert type(_typed_gym_failure(error)) is RolloutDataFailure

    def test_both_sides_of_the_boundary_share_one_status_policy(self):
        """Ordinary statuses agree; only the Gym actor checks 422 bodies for outages."""
        for status in (400, 404, 408, 429, 500, 503):
            at_source = isinstance(
                _typed_gym_failure(self._realistic_response_error(status)),
                GymTransportError,
            )
            assert at_source is http_status_is_infra(status)


def _gym_failure_row(
    *,
    status: int | None,
    body: str | None = None,
    failure_type: str = "ClientResponseError",
) -> dict[str, object]:
    """The ``result`` Gym's ``run_examples`` builds for a failed /run in sidecar mode."""
    return {
        "_ng_failure_class": "agent_run_error",
        "_ng_failure_type": failure_type,
        "_ng_failure_message": f"synthetic {status}",
        "_ng_failure_http_status": status,
        "_ng_failure_response_body": body,
    }


_ADMISSION_CLOSED_BODY = (
    '{"error":{"code":"checkpoint_admission_closed",'
    '"detail":"agent admission is closed for a checkpoint"}}'
)


@pytest.mark.nemo_gym
class TestGymFailureRowsKeepTheirRow:
    """Sidecar failure rows map to the same typed failures, and a refusal names its row."""

    def test_admission_closed_names_its_row_and_survives_the_boundary(self):
        failure = _gym_failure_row_error(
            {"_rowidx": 3}, _gym_failure_row(status=409, body=_ADMISSION_CLOSED_BODY)
        )

        assert isinstance(failure, GymAdmissionClosed)
        restored = ray_cloudpickle.loads(ray_cloudpickle.dumps(failure))
        assert isinstance(restored, GymAdmissionClosed)
        assert restored.rowidx == 3
        assert "checkpoint_admission_closed" in str(restored)
        # A raise without a dispatch recorder is retried, never charged as data.
        assert classify_rollout_failure(restored) is FailureClass.INFRA

    def test_gym_owns_which_failure_classes_mean_no_result(self, monkeypatch):
        """A class Gym adds to its no-result set is not mistaken for a row that ran."""
        from nemo_gym import rollout_collection

        row = {
            **_gym_failure_row(status=503),
            "_ng_failure_class": "new_gym_class",
            "reward": 0.0,
        }
        assert _gym_failure_row_error({"_rowidx": 0}, row) is None

        monkeypatch.setattr(
            rollout_collection,
            "_NO_RESULT_FAILURE_CLASSES",
            rollout_collection._NO_RESULT_FAILURE_CLASSES | {"new_gym_class"},
        )
        assert isinstance(
            _gym_failure_row_error({"_rowidx": 0}, row), GymTransportError
        )

    def test_another_409_stays_a_data_failure(self):
        body = '{"error":{"code":"checkpoint_stale_attempt","detail":"older attempt"}}'
        failure = _gym_failure_row_error(
            {"_rowidx": 0}, _gym_failure_row(status=409, body=body)
        )
        assert type(failure) is RolloutDataFailure

    @pytest.mark.parametrize("status", [400, 404, 408, 429, 500, 503])
    def test_http_failures_match_the_exception_path(self, status):
        """Sidecar mode must not change how an ordinary /run failure is budgeted."""
        failure = _gym_failure_row_error(
            {"_rowidx": 0}, _gym_failure_row(status=status)
        )
        assert isinstance(failure, GymTransportError) is http_status_is_infra(status)
        assert str(status) in str(failure)

    @pytest.mark.parametrize(
        "code", ["webarena_seed_unavailable", "webarena_initial_setup_failed"]
    )
    def test_truncated_seed_code_is_not_a_known_failure(self, code: str) -> None:
        # The read limit falls just before the suffix of a longer, unknown code.
        field = f'","code":"{code}'.encode()
        message = b'{"detail":{"message":"WebArena seed failed: status=500 '.ljust(
            _GYM_VALIDATION_PREFIX_BYTES - len(field), b"x"
        )
        prefix = message + field
        error = TestTheRayActorBoundary._realistic_response_error(422)
        error.response_content = prefix + b'_unknown"}}'

        for failure in (
            _typed_gym_failure(error),
            _gym_failure_row_error(
                {"_rowidx": 0}, _gym_failure_row(status=422, body=prefix.decode())
            ),
        ):
            assert type(failure) is RolloutDataFailure
            assert str(failure) == "NeMo-Gym /run failed with HTTP 422"

    def test_no_http_reply_is_transport_unless_the_reply_was_not_json(self):
        transport = _gym_failure_row_error(
            {"_rowidx": 0},
            _gym_failure_row(status=None, failure_type="ServerDisconnectedError"),
        )
        undecodable = _gym_failure_row_error(
            {"_rowidx": 0},
            _gym_failure_row(status=None, failure_type="JSONDecodeError"),
        )
        assert isinstance(transport, GymTransportError)
        assert type(undecodable) is RolloutDataFailure

    @pytest.mark.asyncio
    @pytest.mark.parametrize("stream", ["short", "truncated", "open", "broken"])
    @pytest.mark.parametrize(
        ("status_or_code", "expected", "reason"),
        [
            (400, RolloutDataFailure, "HTTP 422"),
            (500, GymTransportError, "WebArena seed failed"),
            (
                "webarena_initial_setup_failed",
                RolloutDataFailure,
                "webarena_initial_setup_failed",
            ),
            ("webarena_seed_unavailable", GymTransportError, "WebArena seed failed"),
        ],
    )
    async def test_seed_status_survives_gym_sidecar(
        self,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
        stream: str,
        status_or_code: int | str,
        expected: type[Exception],
        reason: str,
    ) -> None:
        """Exercise Gym's collector on short, truncated, open and interrupted 422 bodies."""
        # Gym is optional outside the marked tests.
        from nemo_gym.client import ServerClient
        from nemo_gym.config import BaseServerConfig
        from nemo_gym.rollouts.rollout_collection import (
            _MAX_FAILURE_BODY_CHARS,
            _truncated_body,
        )

        _fake_gym_startup(monkeypatch, start=MagicMock(), ports=[11000])

        def load(cls: type[ServerClient], head: BaseServerConfig) -> ServerClient:
            config = {
                "agent": {"responses_api_agents": {"webarena_agent": {}}},
                "env": {
                    "environment_servers": {
                        "legacy_agent": {"agent_server": {"name": "agent"}}
                    }
                },
            }
            return cls(
                head_server_config=head, global_config_dict=OmegaConf.create(config)
            )

        monkeypatch.setattr(ServerClient, "load_from_global_config", classmethod(load))
        padding = _MAX_FAILURE_BODY_CHARS if stream == "truncated" else 0
        private = "PRIVATE" + "x" * padding
        if isinstance(status_or_code, int):
            headers = CIMultiDictProxy(CIMultiDict({"X-Test": private}))
            request = aiohttp.RequestInfo(
                URL("http://gym/seed_session"), "POST", headers
            )
            inner = aiohttp.ClientResponseError(request, (), status=status_or_code)
            detail = f'WebArenaRolloutError("WebArena seed failed: {inner!r}")'
            marker = "status="
        else:
            detail = {"message": private, "code": status_or_code}
            marker = '"code"'
        body = json.dumps({"detail": detail}).encode()
        kept = _truncated_body(body)
        assert kept is not None and (marker not in kept) == bool(padding)
        response = MagicMock(status=422, ok=False, content=asyncio.StreamReader())
        if stream == "open":
            response.content.feed_data(body.ljust(_GYM_VALIDATION_PREFIX_BYTES))
        elif stream == "broken":
            response.content.set_exception(aiohttp.ClientPayloadError("PRIVATE"))
            expected, reason = RolloutDataFailure, "HTTP 422"
        else:
            response.content.feed_data(body)
            response.content.feed_eof()
        response.raise_for_status.side_effect = (
            TestTheRayActorBoundary._realistic_response_error(422)
        )
        post = AsyncMock(return_value=response)
        monkeypatch.setattr(ServerClient, "post", post)
        actor = _unspun()
        actor._spinup()
        actor._tokenizer = object()
        actor._forest_training = True
        rows = [{"_rowidx": 3, "agent_ref": {"name": "agent"}}]

        async with asyncio.timeout(5):
            (item,) = [item async for item in actor._stream_rollouts(rows, "timing/t")]

        post.assert_awaited_once()
        assert post.await_args.kwargs["_resend_after_disconnect"] is False
        assert isinstance(item, GymRowFailure) and item.rowidx == 3
        assert type(item.error) is expected
        captured = capsys.readouterr()
        for message in (str(item.error), captured.err):
            assert "HTTP 422" in message and reason in message
        assert "PRIVATE" not in str(item.error) + captured.out + captured.err

    @pytest.mark.parametrize(
        ("status", "body", "expected"),
        [
            (409, _ADMISSION_CLOSED_BODY.encode(), GymAdmissionClosed),
            (400, b"bad request", RolloutDataFailure),
            (
                422,
                b"WebArena seed failed: ClientResponseError(req, (), status=500, message='Internal Server Error')",
                GymTransportError,
            ),
            (
                422,
                b'{"detail":"WebArena seed failed: ClientPayloadError(\'incomplete\')"}',
                GymTransportError,
            ),
            (
                422,
                b"WebArena seed failed: ClientResponseError(req, (), status=400, message='Bad Request')",
                RolloutDataFailure,
            ),
            (
                422,
                b"WebArena seed failed: initial_setup failed for task 7",
                RolloutDataFailure,
            ),
            (
                422,
                b'{"detail":{"code":"webarena_initial_setup_failed","message":"WebArena seed failed: status=500"}}',
                RolloutDataFailure,
            ),
            (
                422,
                b'{"detail":{"code":"webarena_seed_unavailable"}}',
                GymTransportError,
            ),
            (
                422,
                b'{"detail":{"code":"webarena_seed_unavailable","message":"<pad>"}}',
                GymTransportError,
            ),
            (
                422,
                b'{"detail":[{"msg":"WebArena seed failed: status=500"}]}',
                RolloutDataFailure,
            ),
            (
                422,
                b'{"detail":[{"msg":"WebArena seed failed: status=500","input":"<pad>"}]}',
                RolloutDataFailure,
            ),
            (
                422,
                b'{"detail":"WebArena seed failed: status=500 <pad>"}',
                GymTransportError,
            ),
            (503, b"unavailable", GymTransportError),
            (None, None, GymTransportError),
        ],
        ids=[
            "admission-closed",
            "bad-request",
            "seed-outage",
            "seed-interrupted-body",
            "seed-400",
            "bad-setup",
            "coded-setup-error",
            "coded-browser-outage",
            "complete-code-truncated-message",
            "schema-error-with-misleading-text",
            "truncated-schema-error",
            "truncated-seed-outage",
            "unavailable",
            "no-reply",
        ],
    )
    def test_rows_built_by_gym_map_like_the_hand_built_ones(
        self, status, body, expected
    ):
        """Fail if Gym renames a ``_ng_failure_*`` key this mapping reads."""
        from nemo_gym.rollouts.rollout_collection import (
            _MAX_FAILURE_BODY_CHARS,
            _agent_request_failure_row,
        )

        padded = body is not None and b"<pad>" in body
        if padded:
            body = body.replace(b"<pad>", b"x" * _MAX_FAILURE_BODY_CHARS)
        if status is None:
            error: BaseException = aiohttp.ServerDisconnectedError()
        else:
            request_info = aiohttp.RequestInfo(
                URL("http://gym/run"), "POST", CIMultiDictProxy(CIMultiDict())
            )
            error = aiohttp.ClientResponseError(
                request_info, (), status=status, message="synthetic"
            )
            error.response_content = body

        row = _agent_request_failure_row(error, status)
        if padded:
            assert len(row["_ng_failure_response_body"]) < len(body)
        failure = _gym_failure_row_error({"_rowidx": 0}, row)

        assert type(failure) is expected
        if status == 422 and expected is GymTransportError:
            assert "WebArena seed failed" in str(failure)
            assert body.decode() not in str(failure)

    @pytest.mark.parametrize("sidecar", [False, True])
    @pytest.mark.parametrize(
        ("detail", "expected", "reason"),
        [
            (
                {"code": "webarena_initial_setup_failed", "message": "LOG_SENTINEL"},
                RolloutDataFailure,
                "webarena_initial_setup_failed",
            ),
            (
                {"code": "webarena_seed_unavailable", "message": "LOG_SENTINEL"},
                GymTransportError,
                "WebArena seed failed",
            ),
            (
                "WebArena seed failed: status=500 LOG_SENTINEL",
                GymTransportError,
                "WebArena seed failed",
            ),
            ({"code": "LOG_SENTINEL"}, RolloutDataFailure, "HTTP 422"),
        ],
    )
    def test_422_stream_reports_only_safe_reasons(
        self, capsys, sidecar, detail, expected, reason
    ):
        actor = object.__new__(NemoGym.__ray_metadata__.modified_class)
        actor._require_spinup = lambda: None
        actor._tokenizer = object()
        actor.cfg = {}
        actor.head_server_config = None
        actor._token_capture_enabled = False
        actor._forest_training = False
        rows = [{"_rowidx": 0, "agent_ref": {"name": "agent"}}]
        body = json.dumps({"detail": detail})

        async def fail():
            if sidecar:
                return rows[0], _gym_failure_row(status=422, body=body)
            error = TestTheRayActorBoundary._realistic_response_error(422)
            error.response_content = body.encode()
            raise error

        actor.rch = SimpleNamespace(run_examples=lambda **_: [fail()])

        async def stream() -> list:
            return [item async for item in actor._stream_rollouts(rows, "timing/t")]

        if sidecar:
            (item,) = asyncio.run(stream())
            assert isinstance(item, GymRowFailure)
            failure = item.error
        else:
            with pytest.raises(expected) as caught:
                asyncio.run(stream())
            failure = caught.value

        assert type(failure) is expected
        for message in (str(failure), capsys.readouterr().err):
            assert "HTTP 422" in message and reason in message
            assert "LOG_SENTINEL" not in message

    def test_a_reply_whose_body_broke_off_after_200_is_re_sent(self):
        """Gym stamps the reply's own 200 when only reading its body failed."""
        failure = _gym_failure_row_error(
            {"_rowidx": 0},
            _gym_failure_row(status=200, failure_type="ClientPayloadError"),
        )
        assert isinstance(failure, GymTransportError)

    @pytest.mark.parametrize(
        ("terminal", "expected"),
        [(True, RolloutDataFailure), (False, GymTransportError)],
    )
    def test_an_environment_server_failure_is_re_sent_unless_terminal(
        self, terminal, expected
    ):
        """A flat row's terminal failure uses the ordinary data attempt budget."""
        failure = _gym_failure_row_error(
            {"_rowidx": 0},
            {
                "_ng_failure_class": "environment_server_failed",
                "_ng_failure_terminal": terminal,
                "_ng_failure_message": "Unhandled environment server error",
            },
        )
        assert type(failure) is expected
        assert "environment server failed the episode" in str(failure)

    @pytest.mark.parametrize("reward", [{}, {"reward": None}], ids=["absent", "null"])
    @pytest.mark.parametrize(
        ("terminal", "expected"),
        [(True, RolloutDataFailure), (False, GymTransportError)],
    )
    def test_another_class_without_a_reward_is_a_failed_episode(
        self, terminal, expected, reward
    ):
        """An environment server states a failed flat episode's kind as its class."""
        failure = _gym_failure_row_error(
            {"_rowidx": 0},
            {
                "_ng_failure_class": "provider_credentials_rejected",
                "_ng_failure_terminal": terminal,
                "_ng_failure_message": "model request refused with HTTP 401",
                **reward,
            },
        )
        assert type(failure) is expected
        assert (
            "environment server failed the episode: provider_credentials_rejected: "
            "model request refused with HTTP 401"
        ) in str(failure)

    @pytest.mark.parametrize(
        "failure_class", ["environment_server_failed", "provider_credentials_rejected"]
    )
    @pytest.mark.parametrize(
        ("terminal", "expected"),
        [(True, GymTerminalEpisodeFailure), (False, GymTransportError)],
    )
    def test_an_environment_server_failure_of_a_task_row_is_a_task_failure(
        self, failure_class, terminal, expected
    ):
        """A materialized task row's terminal failure is a task failure, never re-sent."""
        task_row = {
            "_rowidx": 0,
            "task_id": {"taskset": "t", "task_id": "0"},
            "task_input": {},
        }
        failure = _gym_failure_row_error(
            task_row,
            {
                "_ng_failure_class": failure_class,
                "_ng_failure_terminal": terminal,
                "_ng_failure_message": "model request refused with HTTP 401",
            },
        )
        assert type(failure) is expected

    # agent_run_error is also the class of Gym's own row for a /run that failed; the
    # flat reply differs by stating _ng_failure_terminal without an HTTP status.
    @pytest.mark.parametrize(
        "failure_kind", ["provider_credentials_rejected", "agent_run_error"]
    )
    @pytest.mark.parametrize(
        ("terminal", "expected"),
        [(True, RolloutDataFailure), (False, GymTransportError)],
    )
    def test_a_failure_reply_built_by_gym_maps_like_the_hand_built_one(
        self, terminal, expected, failure_kind
    ):
        """Fail if Gym's single_agent_turn_legacy failure reply stops mapping here."""
        from environment_servers.single_agent_turn_legacy.app import (
            SingleAgentTurnLegacyEnvironmentServer,
        )
        from nemo_gym.core import EpisodeId, TaskId
        from nemo_gym.server_runtime import (
            SingleAgentTurnFailure,
            SingleAgentTurnResponse,
        )

        response = SingleAgentTurnResponse(
            episode_id=EpisodeId(rollout_id="0-0"),
            task_id=TaskId(taskset="t", task_id="0"),
            failure=SingleAgentTurnFailure(
                failure_reason="model request refused with HTTP 401",
                terminal=terminal,
                failure_kind=failure_kind,
            ),
        )
        # _legacy_result reads only config.agent_server.name from self.
        server = SimpleNamespace(
            config=SimpleNamespace(agent_server=SimpleNamespace(name="agent"))
        )
        reply = SingleAgentTurnLegacyEnvironmentServer._legacy_result(server, response)

        failure = _gym_failure_row_error({"_rowidx": 0}, reply)

        assert type(failure) is expected
        assert "model request refused with HTTP 401" in str(failure)

    def test_a_refusal_as_the_run_s_last_row_still_closes_the_run(self):
        """The run's timing rides on the refusal when no completed row is left."""
        actor = object.__new__(NemoGym.__ray_metadata__.modified_class)
        actor._require_spinup = lambda: None
        actor._tokenizer = object()
        actor.cfg = {}
        actor.head_server_config = None
        actor._token_capture_enabled = False
        actor._forest_training = False
        rows = [{"_rowidx": 0, "agent_ref": {"name": "agent"}}]

        async def refused():
            return rows[0], _gym_failure_row(status=409, body=_ADMISSION_CLOSED_BODY)

        actor.rch = SimpleNamespace(run_examples=lambda **_: [refused()])

        async def stream() -> list:
            return [item async for item in actor._stream_rollouts(rows, "timing/t")]

        (item,) = asyncio.run(stream())

        assert isinstance(item, GymAdmissionClosed)
        assert item.rowidx == 0
        assert item.timing_metrics is not None
        assert "timing/t/await_results" in item.timing_metrics
        assert "timing/t/postprocess_results_pct" not in item.timing_metrics

    def test_a_failed_row_is_yielded_and_the_stream_goes_on(self):
        """Raising would end the stream while the other rows still run in Gym."""
        actor = object.__new__(NemoGym.__ray_metadata__.modified_class)
        actor._require_spinup = lambda: None
        actor._tokenizer = object()
        actor.cfg = {}
        actor.head_server_config = None
        actor._token_capture_enabled = False
        actor._forest_training = False
        rows = [{"_rowidx": index, "agent_ref": {"name": "agent"}} for index in (0, 1)]

        async def failed(row, status):
            return row, _gym_failure_row(status=status)

        actor.rch = SimpleNamespace(
            run_examples=lambda **_: [failed(rows[0], 503), failed(rows[1], 400)]
        )

        async def stream() -> list:
            return [item async for item in actor._stream_rollouts(rows, "timing/t")]

        first, last = asyncio.run(stream())

        assert isinstance(first, GymRowFailure) and isinstance(last, GymRowFailure)
        assert (first.rowidx, last.rowidx) == (0, 1)
        assert isinstance(first.error, GymTransportError)
        assert isinstance(last.error, RolloutDataFailure)
        # The run's timing rides on its last row, failed or not.
        assert first.timing_metrics is None
        assert last.timing_metrics is not None

    def test_a_row_that_ran_is_not_a_failure(self):
        assert _gym_failure_row_error({"_rowidx": 0}, {"reward": 1.0}) is None

    def test_a_judge_failure_is_a_scored_row_not_a_transport_failure(self):
        """Gym's judge failsafe answers 200 with a masked zero-reward row.

        It carries ``_ng_failure_class`` but ran to completion, so re-sending it
        would hit the same judge and drop the prompt instead of masking one row.
        """
        judge_failed = {
            "reward": 0.0,
            "mask_sample": True,
            "failure_kind": "judge_failed",
            "_ng_failure_class": "judge_failed",
            "_ng_failure_judge_error": "judge returned no verdict",
        }
        assert _gym_failure_row_error({"_rowidx": 0}, judge_failed) is None

    def test_an_agent_run_error_without_an_http_reply_stays_retryable(self):
        """An agent may answer 200 with its own run error; it holds no rollout."""
        failure = _gym_failure_row_error(
            {"_rowidx": 0},
            {
                "reward": None,
                "response": None,
                "_ng_failure_class": "agent_run_error",
                "_ng_failure_message": "Hermes response status: failed",
            },
        )
        assert isinstance(failure, GymTransportError)


def test_a_row_that_ran_needs_no_nemo_gym_import(monkeypatch):
    """Every streamed row is checked, including in environments without the extra."""
    for module in (
        "nemo_gym",
        "nemo_gym._checkpoint.errors",
        "nemo_gym.rollout_collection",
    ):
        monkeypatch.setitem(sys.modules, module, None)

    assert _gym_failure_row_error({"_rowidx": 0}, {"reward": 1.0}) is None
