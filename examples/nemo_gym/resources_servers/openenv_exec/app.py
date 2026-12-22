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

"""Async NeMo Gym adapter for OpenEnv tasks with exec and terminal evaluate actions."""

import asyncio
import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Annotated, Any, ClassVar
from uuid import uuid4

from fastapi import FastAPI, Request
from fastapi.responses import PlainTextResponse
from nemo_gym.client import SESSION_ID_KEY
from nemo_gym.core.failure_kinds import SESSION_EXPIRED
from nemo_gym.server_runtime import (
    BaseSeedSessionRequest,
    BaseSeedSessionResponse,
    BaseVerifyRequest,
    BaseVerifyResponse,
    ResourcesSeedSessionRequest,
    ResourcesSeedSessionResponse,
    ResourcesSessionConflictError,
    ResourcesSessionLocks,
    ResourcesSessionLostError,
    lost_session_verification,
    reject_partial_typed_seed,
)
from nemo_gym.utils import is_nemo_gym_fastapi_entrypoint
from pydantic import BaseModel, BeforeValidator, Field, PrivateAttr
from resources_servers.openenv.app import (
    OpenEnvResourcesServer,
    OpenEnvResourcesServerConfig,
    SessionState,
)
from websockets.exceptions import ConnectionClosed

# OpenEnv reports server-side WebSocket error frames as RuntimeError.
_ENV_ERRORS = (TimeoutError, ConnectionError, ConnectionClosed, RuntimeError)
_ATTEMPT = "openenv_attempt"
_STEP = "openenv_step"


class TaskSeed(BaseSeedSessionRequest):
    task_id: str = Field(min_length=1)


class Command(BaseModel, extra="forbid"):
    command: str = Field(min_length=1)


class OpenEnvExecConfig(OpenEnvResourcesServerConfig):
    """Bound the lifetime of an attempt, including those abandoned before verification."""

    base_url: str
    message_timeout_s: float = Field(gt=0)
    session_ttl_s: float = Field(gt=0, allow_inf_nan=False)
    max_output_chars: int = Field(gt=0)
    required_grade_info: dict[str, str]


class ExecSession(SessionState):
    """The signed Gym cookie must acknowledge the last successful command."""

    attempt_id: str = Field(default_factory=lambda: uuid4().hex)
    expiry: asyncio.Task[None] | None = None


class OpenEnvExecServer(OpenEnvResourcesServer):
    """Run commands once per acknowledged step and reserve grading for verification."""

    config: OpenEnvExecConfig
    seed_request_model: ClassVar = TaskSeed
    _sessions: dict[str, ExecSession] = PrivateAttr(default_factory=dict)
    # Gym's verification context always releases the session it finds on entry.
    # Exclude reseeding between checking the attempt cookie and entering that context.
    _attempt_locks: ResourcesSessionLocks = PrivateAttr(
        default_factory=ResourcesSessionLocks
    )

    def setup_webserver(self) -> FastAPI:
        app = super().setup_webserver()
        # SimpleAgent routes tools by name. Keep the same command schema as /step.
        app.post("/bash")(self._handle_step)
        parent_lifespan = app.router.lifespan_context

        @asynccontextmanager
        async def lifespan(app: FastAPI) -> AsyncIterator[Any]:
            async with parent_lifespan(app) as state:
                try:
                    yield state
                finally:
                    # A failed close must not cancel cleanup of the other attempts.
                    results = await asyncio.gather(
                        *(self.retire_session_state(sid) for sid in self._sessions),
                        return_exceptions=True,
                    )
                    failures = [e for e in results if isinstance(e, BaseException)]
                    if failures:
                        raise BaseExceptionGroup("OpenEnv shutdown failed", failures)

        app.router.lifespan_context = lifespan
        return app

    async def seed_session(
        self,
        request: Request,
        body: ResourcesSeedSessionRequest
        | Annotated[TaskSeed, BeforeValidator(reject_partial_typed_seed)],
    ) -> ResourcesSeedSessionResponse | BaseSeedSessionResponse:
        """Bind the first command to this attempt, even when a cookie is reused."""
        session_id = (
            body.resources_session_id
            if isinstance(body, ResourcesSeedSessionRequest)
            else request.session[SESSION_ID_KEY]
        )
        async with self._attempt_locks.locked(session_id):
            active = self._sessions.get(session_id)
            if (
                not isinstance(body, ResourcesSeedSessionRequest)
                and active is not None
                and active.initialized
                and active.attempt_id != request.session.get(_ATTEMPT)
            ):
                raise ResourcesSessionConflictError("Stale OpenEnv attempt")
            response = await super().seed_session(body, request=request)
            session = self._sessions[session_id]
            request.session[_ATTEMPT] = session.attempt_id
            request.session[_STEP] = session.step_count
            if session.expiry is None:
                session.expiry = asyncio.create_task(self._expire_session(request))
            return response

    async def _expire_session(self, request: Request) -> None:
        """Release an abandoned attempt through Gym's locked, retryable verification."""
        session_id = request.session[SESSION_ID_KEY]
        await asyncio.sleep(self.config.session_ttl_s)
        while True:
            try:
                async with self.verifying(session_id) as verification:
                    if verification.is_live:
                        verdict = lost_session_verification(
                            "OpenEnv session expired", failure_kind=SESSION_EXPIRED
                        )
                        verification.retain((request.session[_ATTEMPT], verdict))
            except asyncio.CancelledError:
                # Retry an interrupted close, but respect cancellation of this timer.
                task = asyncio.current_task()
                if task is None or task.cancelling():
                    raise
            if not self.session_release_pending(session_id):
                self.checkpoint_session_ended(request)
                return
            await asyncio.sleep(min(30, self.config.session_ttl_s))

    async def initialize_session_state(self, session_id: str, body: TaskSeed) -> None:
        env = self._env_class(
            base_url=self.config.base_url,
            message_timeout_s=self.config.message_timeout_s,
        )
        # Gym releases partial sessions when reset fails.
        session = ExecSession(env=env, initialized=False)
        self._sessions[session_id] = session
        try:
            result = await env.reset(
                **(self.config.reset_kwargs | {"task_id": body.task_id})
            )
        except _ENV_ERRORS as exc:
            raise ResourcesSessionLostError("OpenEnv reset failed") from exc
        obs = result.observation
        if not obs.success or result.done or obs.task_id != body.task_id:
            raise ResourcesSessionLostError("OpenEnv did not reset the requested task")
        session.initialized = True

    async def _retry_partial_close(self, session_id: str, session: ExecSession) -> None:
        """A failed seed gives the caller no cookie with which to retry cleanup."""
        while True:
            await asyncio.sleep(min(30, self.config.session_ttl_s))
            async with self.session_lock(session_id):
                if self._sessions.get(session_id) is not session:
                    return
                try:
                    await self.release_session_state(session_id)
                except asyncio.CancelledError:
                    # A cancelled child can interrupt close without cancelling this task.
                    task = asyncio.current_task()
                    if task is None or task.cancelling():
                        raise
                    continue
                except _ENV_ERRORS:
                    logging.exception("OpenEnv cleanup failed for %s", session_id)
                    continue
                # Finish Gym's _initialize_session failure path. Full retirement
                # would also discard a previous attempt's retained verdict.
                self._initializing_sessions.pop(session_id, None)
                self._cookie_sessions.discard(session_id)
                return

    async def release_session_state(self, session_id: str) -> None:
        """Keep the client and its expiry task until close succeeds."""
        session = self._sessions.get(session_id)
        if session is not None:
            session.done = True
            if not session.initialized and session.expiry is None:
                session.expiry = asyncio.create_task(
                    self._retry_partial_close(session_id, session)
                )
            await session.env.close()
            if (
                session.expiry is not None
                and session.expiry is not asyncio.current_task()
            ):
                session.expiry.cancel()
            del self._sessions[session_id]

    async def _handle_step(self, request: Request, body: Command) -> PlainTextResponse:
        async with self.session_lock(request.session[SESSION_ID_KEY]):
            session = self._open_session(request)
            if session.done:
                raise ResourcesSessionLostError("OpenEnv episode ended before grading")
            if (
                request.session.get(_ATTEMPT) != session.attempt_id
                or request.session.get(_STEP) != session.step_count
            ):
                raise ResourcesSessionLostError("Stale OpenEnv command cookie")
            action = self._action_class(action_type="exec", command=body.command)
            # Cancellation may follow a side effect. Reopen only on confirmed success.
            session.done = True
            try:
                result = await session.env.step(action)
            except _ENV_ERRORS as exc:
                raise ResourcesSessionLostError("OpenEnv command interrupted") from exc
            obs = result.observation
            if not obs.success or result.done:
                raise ResourcesSessionLostError("OpenEnv could not execute this step")
            session.done = False
            session.step_count += 1
            request.session[_STEP] = session.step_count
            return PlainTextResponse(
                obs.output[: self.config.max_output_chars] or "(no output)"
            )

    async def _grade(self, session: SessionState) -> dict:
        if session.done:
            return lost_session_verification("OpenEnv episode ended before grading")
        try:
            result = await session.env.step(self._action_class(action_type="evaluate"))
        except _ENV_ERRORS:
            return lost_session_verification("OpenEnv grading interrupted")
        obs = result.observation
        info = getattr(obs, "info", None) or {}
        if (
            result.done
            and obs.success
            and not getattr(obs, "error", None)
            and result.reward in (0, 1)
            and all(
                info.get(key) == value
                for key, value in self.config.required_grade_info.items()
            )
        ):
            return {"reward": float(result.reward)}
        return lost_session_verification("Missing or invalid OpenEnv verdict")

    async def verify(
        self, request: Request, body: BaseVerifyRequest
    ) -> BaseVerifyResponse:
        """Grade only acknowledged commands, preserving Gym's verdict on retries."""
        session_id = request.session[SESSION_ID_KEY]
        async with self._attempt_locks.locked(session_id):
            verdict = await self._verify_attempt(request, session_id)
        return BaseVerifyResponse(**(body.model_dump() | verdict))

    async def _verify_attempt(self, request: Request, session_id: str) -> dict:
        attempt_id = request.session.get(_ATTEMPT)
        session = self._sessions.get(session_id)
        if session is not None and attempt_id != session.attempt_id:
            # A failed replacement can still be closing while the old grade is valid.
            if not session.initialized:
                receipt = self._verification_receipt(session_id)
                if receipt is not None and receipt.retained:
                    retained_attempt, verdict = receipt.payload
                    if attempt_id == retained_attempt:
                        return verdict
            return lost_session_verification("Stale OpenEnv attempt")
        async with self.verifying(session_id) as verification:
            if verification.is_lost:
                return lost_session_verification("No live OpenEnv session")
            if not verification.is_live:
                retained_attempt, verdict = verification.retained
                if attempt_id != retained_attempt:
                    return lost_session_verification("Stale OpenEnv attempt")
                return verdict
            session = self._sessions[session_id]
            if request.session.get(_STEP) != session.step_count:
                verdict = lost_session_verification("Unacknowledged OpenEnv command")
            else:
                verdict = await self._grade(session)
            verification.retain((session.attempt_id, verdict))
            return verdict


if __name__ == "__main__":
    OpenEnvExecServer.run_webserver()
elif is_nemo_gym_fastapi_entrypoint(__file__):
    app = OpenEnvExecServer.run_webserver()
