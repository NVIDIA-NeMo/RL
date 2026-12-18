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
"""Carry role-API calls over HTTP: a client transport and a component server.

One route runs any operation of the served role API::

    GET  /v1/info      identity: protocol, role, backend, run_id, instance_id
    GET  /v1/health    200 while accepting calls, 503 otherwise
    POST /v1/call      {protocol, run_id, instance_id, request_id, operation, inputs}
    POST /v1/shutdown  {protocol, run_id, instance_id, request_id}

Calls run concurrently, as they would in-process. An operation's exception is
returned to the caller and re-raised there; it does not stop the server. The
client never retries: a lost response leaves execution unknown.
"""

import hmac
import json
import math
import socket
import threading
import time
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from typing import Any
from uuid import uuid4

from nemo_rl.components.client import ComponentClient
from nemo_rl.components.wire import PROTOCOL, decode, encode, encode_error

MAX_BODY_BYTES = 64 * 1024 * 1024

# How long an idle connection is kept. The server must keep one longer than the
# client reuses it, so the client always drops it first: with equal timers a call
# can go out on a connection the server is closing, and fails as execution unknown.
CLIENT_KEEP_ALIVE_S = 5.0
SERVER_KEEP_ALIVE_S = 120


class RemoteCallError(RuntimeError):
    """The remote operation raised; carries the remote exception's identity."""

    def __init__(
        self, message: str, *, request_id: str, error_type: str, execution: str
    ) -> None:
        super().__init__(message)
        self.request_id = request_id
        self.error_type = error_type
        # "completed" (the operation ran and raised) or "unknown" (the response was
        # lost or the server refused mid-flight; the operation may still be running).
        self.execution = execution

    def __reduce__(self) -> tuple[Any, ...]:
        return (
            _rebuild_error,
            (type(self), str(self), self.request_id, self.error_type, self.execution),
        )


class RemoteNotImplementedError(RemoteCallError, NotImplementedError):
    """The remote backend does not implement the operation."""


def _rebuild_error(
    cls: type[RemoteCallError],
    message: str,
    request_id: str,
    error_type: str,
    execution: str,
) -> RemoteCallError:
    return cls(
        message, request_id=request_id, error_type=error_type, execution=execution
    )


class HttpTransport:
    """Send role-API calls to one component deployment over HTTP.

    Binds to a deployment at construction: the server must speak this protocol,
    serve the expected role and belong to ``run_id``. Every later call names that
    deployment's ``instance_id``, so a restarted component is refused rather than
    silently addressed.
    """

    in_process = False

    def __init__(
        self,
        endpoint: str,
        *,
        role: str,
        run_id: str,
        timeout_s: float,
        api_key: str | None = None,
    ) -> None:
        if not (math.isfinite(timeout_s) and timeout_s > 0):
            raise ValueError("timeout_s must be finite and positive")
        self.endpoint = endpoint.rstrip("/")
        self.role = role
        self.run_id = run_id
        self.timeout_s = timeout_s
        self._api_key = api_key
        self._http: Any = None
        self._executor: ThreadPoolExecutor | None = None
        self.identity = self._get("/v1/info")
        expected = (PROTOCOL, role, run_id)
        actual = tuple(self.identity.get(k) for k in ("protocol", "role", "run_id"))
        if actual != expected:
            self.close()
            raise ValueError(
                f"{self.endpoint} serves {actual}; expected (protocol, role, run_id) "
                f"{expected}"
            )

    def __getstate__(self) -> dict[str, Any]:
        # Connections and threads are rebuilt in the receiving process; the bound
        # instance_id travels so a restarted deployment is still refused.
        state = self.__dict__.copy()
        state["_http"] = None
        state["_executor"] = None
        return state

    def _client(self) -> Any:
        if self._http is None:
            import httpx

            headers = (
                {"Authorization": f"Bearer {self._api_key}"} if self._api_key else {}
            )
            self._http = httpx.Client(
                base_url=self.endpoint,
                timeout=self.timeout_s,
                trust_env=False,
                headers=headers,
                # httpx's default pool sizes, with the reuse window set here.
                limits=httpx.Limits(
                    max_connections=100,
                    max_keepalive_connections=20,
                    keepalive_expiry=CLIENT_KEEP_ALIVE_S,
                ),
            )
        return self._http

    def _get(self, path: str) -> dict[str, Any]:
        response = self._client().get(path)
        response.raise_for_status()
        return response.json()

    def _envelope(self, request_id: str) -> dict[str, Any]:
        return {
            "protocol": PROTOCOL,
            "run_id": self.run_id,
            "instance_id": self.identity["instance_id"],
            "request_id": request_id,
        }

    def call(self, operation: str, inputs: dict[str, Any]) -> Any:
        request_id = str(uuid4())
        body = {**self._envelope(request_id), "operation": operation}
        body["inputs"] = encode(inputs)
        reply = self._post("/v1/call", body, request_id=request_id)
        if reply.get("request_id") != request_id:
            raise RemoteCallError(
                f"{operation}: response does not match request {request_id}",
                request_id=request_id,
                error_type="ProtocolError",
                execution="unknown",
            )
        if "error" in reply:
            error = reply["error"]
            cls = (
                RemoteNotImplementedError
                if error.get("not_implemented")
                else RemoteCallError
            )
            raise cls(
                f"{operation} raised {error['type']}: {error['message']}",
                request_id=request_id,
                error_type=error["type"],
                execution="completed",
            )
        return decode(reply["result"])

    def submit(self, operation: str, inputs: dict[str, Any]) -> Future[Any]:
        if self._executor is None:
            self._executor = ThreadPoolExecutor(thread_name_prefix="component-http")
        return self._executor.submit(self.call, operation, inputs)

    def shutdown_component(self) -> None:
        """Ask the deployment to stop; returns once the request is accepted."""
        request_id = str(uuid4())
        self._post("/v1/shutdown", self._envelope(request_id), request_id=request_id)

    def close(self) -> None:
        if self._executor is not None:
            self._executor.shutdown(wait=False)
            self._executor = None
        if self._http is not None:
            self._http.close()
            self._http = None

    def _post(
        self, path: str, body: dict[str, Any], *, request_id: str
    ) -> dict[str, Any]:
        import httpx

        try:
            response = self._client().post(path, json=body)
        except httpx.TransportError as error:
            raise RemoteCallError(
                f"No response for {request_id}; it may still be running: {error}",
                request_id=request_id,
                error_type=type(error).__name__,
                execution="unknown",
            ) from error
        if response.is_error:
            raise RemoteCallError(
                f"HTTP {response.status_code} for {request_id}: {response.text[:500]}",
                request_id=request_id,
                error_type="HTTPError",
                execution="unknown" if response.status_code >= 500 else "not_started",
            )
        return response.json()


class ComponentService:
    """The HTTP application serving one role API through an in-process client."""

    def __init__(
        self,
        client: ComponentClient[Any],
        *,
        role: str,
        run_id: str,
        api_key: str | None = None,
        request_stop: Callable[[], None] = lambda: None,
    ) -> None:
        from fastapi import FastAPI, Request

        self.client = client
        self.identity = {
            "protocol": PROTOCOL,
            "role": role,
            "backend": client.info.backend,
            "run_id": run_id,
            "instance_id": str(uuid4()),
        }
        self._api_key = api_key
        self._request_stop = request_stop
        self._stopping = False
        # Called once the role API's own shutdown() has run; the host then exits.
        self.on_backend_shutdown: Callable[[], None] = lambda: None
        self.app = FastAPI()

        # FastAPI injects the request only into parameters annotated with Request.
        async def info(request: Request) -> Any:
            return await self._info(request)

        async def health(request: Request) -> Any:
            return await self._health(request)

        async def call(request: Request) -> Any:
            return await self._call(request)

        async def shutdown(request: Request) -> Any:
            return await self._shutdown(request)

        self.app.add_api_route("/v1/info", info, methods=["GET"])
        self.app.add_api_route("/v1/health", health, methods=["GET"])
        self.app.add_api_route("/v1/call", call, methods=["POST"])
        self.app.add_api_route("/v1/shutdown", shutdown, methods=["POST"])

    def stop_admissions(self) -> None:
        """Refuse new calls; calls already running finish."""
        self._stopping = True

    def _authorize(self, request: Any) -> None:
        from fastapi import HTTPException

        if self._api_key is not None and not hmac.compare_digest(
            request.headers.get("authorization", ""), f"Bearer {self._api_key}"
        ):
            raise HTTPException(401, detail="unauthorized")

    async def _body(self, request: Any) -> dict[str, Any]:
        from fastapi import HTTPException

        self._authorize(request)
        if request.headers.get("content-type", "").split(";")[0] != "application/json":
            raise HTTPException(415, detail="application/json required")
        raw = await request.body()
        if len(raw) > MAX_BODY_BYTES:
            raise HTTPException(413, detail="request body too large")
        try:
            body = json.loads(raw)
        except json.JSONDecodeError as error:
            raise HTTPException(422, detail="invalid JSON") from error
        expected = {
            "protocol": PROTOCOL,
            "run_id": self.identity["run_id"],
            "instance_id": self.identity["instance_id"],
        }
        if not isinstance(body, dict) or not isinstance(body.get("request_id"), str):
            raise HTTPException(422, detail="request_id required")
        if {key: body.get(key) for key in expected} != expected:
            raise HTTPException(409, detail="wrong protocol, run or instance")
        return body

    async def _info(self, request: Any) -> dict[str, Any]:
        self._authorize(request)
        return self.identity

    async def _health(self, request: Any) -> Any:
        from fastapi.responses import JSONResponse

        self._authorize(request)
        ready = not self._stopping
        return JSONResponse({"ready": ready}, status_code=200 if ready else 503)

    async def _call(self, request: Any) -> Any:
        from fastapi import HTTPException
        from fastapi.responses import JSONResponse
        from starlette.background import BackgroundTask
        from starlette.concurrency import run_in_threadpool

        body = await self._body(request)
        if self._stopping:
            raise HTTPException(503, detail="stopping")
        operation = body.get("operation")
        if not isinstance(operation, str):
            raise HTTPException(422, detail="operation must be a string")
        spec = self.client.operations.get(operation)
        if spec is None:
            raise HTTPException(404, detail=f"no operation {operation!r}")
        if spec.local_only is not None:
            raise HTTPException(422, detail=f"{operation} is local-only")
        try:
            inputs = decode(body.get("inputs", {}))
        except TypeError as error:
            raise HTTPException(422, detail=str(error)) from error
        reply: dict[str, Any] = {"request_id": body["request_id"]}
        try:
            result = await run_in_threadpool(self.client.call, operation, **inputs)
            reply["result"] = encode(result)
        except Exception as error:  # noqa: BLE001 - returned to the caller
            reply["error"] = encode_error(error)
            return reply
        if operation == "shutdown":
            # The backend is gone, so this component is done: stop after replying.
            self._stopping = True
            self.on_backend_shutdown()
            return JSONResponse(reply, background=BackgroundTask(self._request_stop))
        return reply

    async def _shutdown(self, request: Any) -> Any:
        from fastapi.responses import JSONResponse
        from starlette.background import BackgroundTask

        body = await self._body(request)
        self._stopping = True
        return JSONResponse(
            {"request_id": body["request_id"], "state": "stopping"},
            status_code=202,
            background=BackgroundTask(self._request_stop),
        )


class ComponentServer:
    """Own a bound socket and a Uvicorn thread serving a ComponentService."""

    def __init__(self, service: ComponentService, *, host: str, port: int) -> None:
        import uvicorn

        self.service = service
        self._socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._socket.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            self._socket.bind((host, port))
        except OSError:
            self._socket.close()
            raise
        self.port = self._socket.getsockname()[1]
        self._server = uvicorn.Server(
            uvicorn.Config(
                service.app,
                log_level="warning",
                # Leave the process's logging as configured: uvicorn's default
                # replaces it with handlers bound to the sys.stdout/stderr of the
                # moment, which outlive them (e.g. a test's captured streams).
                log_config=None,
                timeout_keep_alive=SERVER_KEEP_ALIVE_S,
            )
        )
        self._thread = threading.Thread(
            target=self._server.run, kwargs={"sockets": [self._socket]}, daemon=True
        )

    def start(self, timeout_s: float = 15.0) -> None:
        """Return once the server accepts connections."""
        self._thread.start()
        deadline = time.monotonic() + timeout_s
        while not self._server.started:
            if not self._thread.is_alive() or time.monotonic() >= deadline:
                self.close()
                raise RuntimeError("Component HTTP server failed to start")
            time.sleep(0.01)

    def close(self) -> None:
        """Stop admissions, then stop serving."""
        self.service.stop_admissions()
        self._server.should_exit = True
        if self._thread.ident is not None:
            self._thread.join(timeout=30)
        self._socket.close()
