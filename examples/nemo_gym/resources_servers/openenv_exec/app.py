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

from typing import ClassVar

from fastapi import FastAPI, Request
from fastapi.responses import PlainTextResponse
from nemo_gym.client import SESSION_ID_KEY
from nemo_gym.server_runtime import (
    BaseSeedSessionRequest,
    BaseVerifyRequest,
    BaseVerifyResponse,
    ResourcesSessionLostError,
    lost_session_verification,
)
from nemo_gym.utils import is_nemo_gym_fastapi_entrypoint
from pydantic import BaseModel, Field
from resources_servers.openenv.app import (
    OpenEnvResourcesServer,
    OpenEnvResourcesServerConfig,
    SessionState,
)
from websockets.exceptions import ConnectionClosed

# OpenEnv reports server-side WebSocket error frames as RuntimeError.
_ENV_ERRORS = (TimeoutError, ConnectionError, ConnectionClosed, RuntimeError)


class TaskSeed(BaseSeedSessionRequest):
    task_id: str = Field(min_length=1)


class Command(BaseModel, extra="forbid"):
    command: str = Field(min_length=1)


class OpenEnvExecConfig(OpenEnvResourcesServerConfig):
    base_url: str
    message_timeout_s: float = Field(gt=0)
    max_output_chars: int = Field(gt=0)
    required_grade_info: dict[str, str]


class OpenEnvExecServer(OpenEnvResourcesServer):
    config: OpenEnvExecConfig
    seed_request_model: ClassVar = TaskSeed

    def setup_webserver(self) -> FastAPI:
        app = super().setup_webserver()
        # SimpleAgent routes tools by name. Keep the same command schema as /step.
        app.post("/bash")(self._handle_step)
        return app

    async def initialize_session_state(self, session_id: str, body: TaskSeed) -> None:
        env = self._env_class(
            base_url=self.config.base_url,
            message_timeout_s=self.config.message_timeout_s,
        )
        # Gym releases partial sessions when reset fails.
        session = SessionState(env=env, initialized=False)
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

    async def release_session_state(self, session_id: str) -> None:
        session = self._sessions.get(session_id)
        if session is not None:
            await session.env.close()
            del self._sessions[session_id]

    async def _handle_step(self, request: Request, body: Command) -> PlainTextResponse:
        async with self.session_lock(request.session[SESSION_ID_KEY]):
            session = self._open_session(request)
            if session.done:
                raise ResourcesSessionLostError("OpenEnv episode ended before grading")
            action = self._action_class(action_type="exec", command=body.command)
            try:
                result = await session.env.step(action)
            except _ENV_ERRORS as exc:
                # A command may already have taken effect. Never replay it.
                session.done = True
                raise ResourcesSessionLostError("OpenEnv command interrupted") from exc
            obs = result.observation
            if not obs.success or result.done:
                session.done = True
                raise ResourcesSessionLostError("OpenEnv could not execute this step")
            session.step_count += 1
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
        session_id = request.session[SESSION_ID_KEY]
        async with self.verifying(session_id) as verification:
            if verification.is_lost:
                verdict = lost_session_verification("No live OpenEnv session")
            elif verification.is_live:
                session = self._sessions[session_id]
                verdict = await self._grade(session)
                verification.retain(verdict)
            else:
                verdict = verification.retained
            return BaseVerifyResponse(**(body.model_dump() | verdict))


if __name__ == "__main__":
    OpenEnvExecServer.run_webserver()
elif is_nemo_gym_fastapi_entrypoint(__file__):
    app = OpenEnvExecServer.run_webserver()
