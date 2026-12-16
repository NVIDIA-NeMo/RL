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
"""HTTP control over a generation component's cluster-local command service."""

import asyncio
import hashlib
import hmac
import socket
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import ValidationError
from starlette.background import BackgroundTask
from starlette.concurrency import run_in_threadpool

from nemo_rl.runtime.component import ComponentCommand
from nemo_rl.runtime.generation_protocol import (
    G_CONTROL_REQUEST_ADAPTER,
    G_CONTROL_RESPONSE_ADAPTER,
    G_IDENTITY_ADAPTER,
    G_INFO_ADAPTER,
    G_MAX_BODY_BYTES,
    G_MAX_REQUESTS,
    G_REQUEST_ADAPTER,
    G_RESPONSE_ADAPTER,
    G_SHUTDOWN_ADAPTER,
    ControlRequest,
    ControlResponse,
    GenerateRequest,
    GenerateResponse,
    GenerationInfo,
    RequestIdentity,
    ShutdownResponse,
)


@dataclass
class _Execution:
    digest: str
    response: dict[str, Any] | None


class GenerationHTTPService:
    """Serialize admissions and retain bounded results for this deployment."""

    def __init__(
        self,
        *,
        info: GenerationInfo,
        execute: Callable[[ComponentCommand], Any],
        request_stop: Callable[[], None],
        api_key: str | None,
        batch_enabled: bool = True,
    ) -> None:
        self.info = info
        self._execute = execute
        self._request_stop = request_stop
        self._api_key = api_key
        self._batch_enabled = batch_enabled
        self._lock = threading.Lock()
        self._executions: dict[str, _Execution] = {}
        self._stopping = False
        self._uncertain = False
        self.app = FastAPI()
        self.app.add_api_route("/v1/info", self._info, methods=["GET"])
        self.app.add_api_route("/v1/health", self._health, methods=["GET"])
        self.app.add_api_route("/v1/generate", self._generate, methods=["POST"])
        self.app.add_api_route("/v1/control", self._control, methods=["POST"])
        self.app.add_api_route("/v1/shutdown", self._shutdown, methods=["POST"])

    def stop_admissions(self) -> None:
        """Drain the HTTP service before host-owned backend teardown."""
        self._stopping = True

    def _authorize(self, request: Request) -> None:
        if self._api_key is not None and not hmac.compare_digest(
            request.headers.get("authorization", ""), f"Bearer {self._api_key}"
        ):
            raise HTTPException(401, detail={"code": "unauthorized"})

    async def _body(self, request: Request) -> bytes:
        self._authorize(request)
        if (
            request.headers.get("content-type", "").split(";", 1)[0]
            != "application/json"
        ):
            raise HTTPException(415, detail={"code": "json_required"})
        chunks: list[bytes] = []
        size = 0
        async for chunk in request.stream():
            size += len(chunk)
            if size > G_MAX_BODY_BYTES:
                raise HTTPException(413, detail={"code": "body_too_large"})
            chunks.append(chunk)
        return b"".join(chunks)

    def _validate_identity(self, identity: RequestIdentity) -> None:
        if (identity.run_id, identity.instance_id) != (
            self.info.run_id,
            self.info.instance_id,
        ):
            raise HTTPException(
                409, detail={"code": "deployment_mismatch", "execution": "not_started"}
            )

    def _info(self, request: Request) -> JSONResponse:
        self._authorize(request)
        return JSONResponse(G_INFO_ADAPTER.dump_python(self.info, mode="json"))

    def _health(self, request: Request) -> JSONResponse:
        self._authorize(request)
        ready = not (self._stopping or self._uncertain)
        return JSONResponse(
            {"ready": ready, "instance_id": self.info.instance_id},
            status_code=200 if ready else 503,
        )

    async def _generate(self, request: Request) -> JSONResponse:
        return await self._command(request, control=False)

    async def _control(self, request: Request) -> JSONResponse:
        return await self._command(request, control=True)

    async def _command(self, request: Request, *, control: bool) -> JSONResponse:
        adapter = G_CONTROL_REQUEST_ADAPTER if control else G_REQUEST_ADAPTER
        try:
            command = adapter.validate_json(await self._body(request))
        except ValidationError as error:
            raise HTTPException(
                422, detail={"code": "invalid_request", "execution": "not_started"}
            ) from error
        self._validate_identity(command)
        if isinstance(command, GenerateRequest) and not self._batch_enabled:
            raise HTTPException(
                422,
                detail={
                    "code": "batch_generation_disabled",
                    "execution": "not_started",
                },
            )
        if isinstance(command, GenerateRequest) and any(
            len(prompt) + self.info.max_new_tokens > self.info.max_model_len
            or any(token >= self.info.vocab_size for token in prompt)
            for prompt in command.prompts
        ):
            raise HTTPException(
                422,
                detail={"code": "token_or_context_limit", "execution": "not_started"},
            )
        if not self._lock.acquire(blocking=False):
            pending = command.request_id in self._executions
            raise HTTPException(
                409,
                detail={
                    "code": "in_progress" if pending else "busy",
                    "execution": "unknown" if pending else "not_started",
                },
            )
        try:
            encoded = (
                G_CONTROL_REQUEST_ADAPTER.dump_json(command)
                if isinstance(command, ControlRequest)
                else G_REQUEST_ADAPTER.dump_json(command)
            )
            digest = hashlib.sha256(encoded).hexdigest()
            previous = self._executions.get(command.request_id)
            if previous is not None:
                if previous.digest != digest:
                    raise HTTPException(
                        409,
                        detail={
                            "code": "request_id_conflict",
                            "execution": "not_started",
                        },
                    )
                if previous.response is None:
                    raise HTTPException(
                        409,
                        detail={"code": "execution_uncertain", "execution": "unknown"},
                    )
                return JSONResponse(previous.response)
            if self._stopping or self._uncertain:
                raise HTTPException(
                    503, detail={"code": "not_ready", "execution": "not_started"}
                )
            if len(self._executions) >= G_MAX_REQUESTS:
                raise HTTPException(
                    503, detail={"code": "result_capacity", "execution": "not_started"}
                )
            entry = _Execution(digest=digest, response=None)
            self._executions[command.request_id] = entry
            # The synchronous bridge runs off the HTTP event loop so health remains live.
            try:
                if isinstance(command, ControlRequest):
                    result = await run_in_threadpool(
                        self._execute,
                        ComponentCommand(command.operation, command.inputs),
                    )
                    control_response = ControlResponse(
                        protocol_version=command.protocol_version,
                        run_id=command.run_id,
                        instance_id=command.instance_id,
                        request_id=command.request_id,
                        result=result,
                    )
                    entry.response = G_CONTROL_RESPONSE_ADAPTER.dump_python(
                        control_response, mode="json"
                    )
                else:
                    samples = await run_in_threadpool(
                        self._execute,
                        ComponentCommand(
                            "generate_tokens",
                            {"prompts": command.prompts, "greedy": command.greedy},
                        ),
                    )
                    response = GenerateResponse(
                        protocol_version=command.protocol_version,
                        run_id=command.run_id,
                        instance_id=command.instance_id,
                        request_id=command.request_id,
                        samples=samples,
                    )
                    if len(response.samples) != len(command.prompts):
                        raise ValueError("Backend returned the wrong number of samples")
                    entry.response = G_RESPONSE_ADAPTER.dump_python(
                        response, mode="json"
                    )
            except asyncio.CancelledError:
                self._uncertain = True
                raise
            except Exception as error:
                # A failed bridge can leave GPU work running; quarantine new admissions.
                self._uncertain = True
                raise HTTPException(
                    503,
                    detail={
                        "code": "execution_uncertain",
                        "execution": "unknown",
                        "request_id": command.request_id,
                    },
                ) from error
            return JSONResponse(entry.response)
        finally:
            self._lock.release()

    async def _shutdown(self, request: Request) -> JSONResponse:
        try:
            command = G_IDENTITY_ADAPTER.validate_json(await self._body(request))
        except ValidationError as error:
            raise HTTPException(
                422, detail={"code": "invalid_request", "execution": "not_started"}
            ) from error
        self._validate_identity(command)
        if not self._lock.acquire(blocking=False):
            raise HTTPException(
                409, detail={"code": "busy", "execution": "not_started"}
            )
        try:
            if command.request_id in self._executions:
                raise HTTPException(
                    409,
                    detail={"code": "request_id_conflict", "execution": "not_started"},
                )
            self._stopping = True
            response = ShutdownResponse(
                protocol_version=command.protocol_version,
                run_id=command.run_id,
                instance_id=command.instance_id,
                request_id=command.request_id,
                state="stopping",
            )
            return JSONResponse(
                G_SHUTDOWN_ADAPTER.dump_python(response, mode="json"),
                status_code=202,
                background=BackgroundTask(self._request_stop),
            )
        finally:
            self._lock.release()


class GenerationHTTPServer:
    """Own a bound socket and Uvicorn thread until host cleanup."""

    def __init__(self, service: GenerationHTTPService, *, host: str, port: int) -> None:
        self._service = service
        self._socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._socket.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._server = uvicorn.Server(uvicorn.Config(service.app, log_level="warning"))
        self._thread = threading.Thread(
            target=self._server.run, kwargs={"sockets": [self._socket]}, daemon=True
        )
        try:
            self._socket.bind((host, port))
        except OSError:
            self._socket.close()
            raise
        self.port = self._socket.getsockname()[1]

    def start(self) -> None:
        """Wait for HTTP readiness; report bind/start failures to the host."""
        self._thread.start()
        deadline = time.monotonic() + 15
        while not self._server.started:
            if not self._thread.is_alive() or time.monotonic() >= deadline:
                self.close()
                raise RuntimeError("Generation HTTP server failed to start")
            time.sleep(0.01)

    def close(self) -> None:
        """Drain HTTP handlers before releasing the backend service."""
        self._service.stop_admissions()
        self._server.should_exit = True
        if self._thread.ident is not None:
            self._thread.join(timeout=30)
        self._socket.close()
        if self._thread.is_alive():
            raise RuntimeError("Generation HTTP server did not stop within 30s")
