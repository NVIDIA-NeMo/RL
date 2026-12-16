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
"""Generation HTTP client usable without Ray, Torch or a backend framework."""

import json
import math
from functools import partial
from types import TracebackType
from uuid import uuid4

import httpx

from nemo_rl.runtime.generation_protocol import (
    G_CONTROL_REQUEST_ADAPTER,
    G_CONTROL_RESPONSE_ADAPTER,
    G_IDENTITY_ADAPTER,
    G_INFO_ADAPTER,
    G_PROTOCOL_VERSION,
    G_REQUEST_ADAPTER,
    G_RESPONSE_ADAPTER,
    G_SHUTDOWN_ADAPTER,
    ControlOperation,
    ControlRequest,
    GenerateRequest,
    GenerateResponse,
    GenerationInfo,
    RequestIdentity,
    ShutdownResponse,
)


class RemoteGenerationError(RuntimeError):
    """A failed HTTP call, with whether execution could already have started."""

    def __init__(self, message: str, *, request_id: str, execution: str) -> None:
        super().__init__(message)
        self.request_id = request_id
        self.execution = execution

    def __reduce__(self) -> tuple[object, tuple[object, ...]]:
        # CPU Ray callers must preserve command identity when propagating errors.
        return (
            partial(type(self), request_id=self.request_id, execution=self.execution),
            self.args,
        )


class HttpGenerationClient:
    """Bind to a deployment and exchange versioned JSON commands without retries."""

    def __init__(
        self, endpoint: str, *, timeout_s: float, api_key: str | None = None
    ) -> None:
        if not math.isfinite(timeout_s) or timeout_s <= 0:
            raise ValueError("timeout_s must be finite and positive")
        self._http = httpx.Client(
            base_url=endpoint.rstrip("/"),
            timeout=timeout_s,
            trust_env=False,
            headers={"Authorization": f"Bearer {api_key}"} if api_key else {},
        )
        self._info: GenerationInfo | None = None

    def __enter__(self) -> "HttpGenerationClient":
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.close()

    def close(self) -> None:
        """Release connections without changing the remote component lifecycle."""
        self._http.close()

    @property
    def info(self) -> GenerationInfo:
        """The deployment identity accepted during bootstrap."""
        if self._info is None:
            raise RuntimeError("Call bootstrap before issuing generation commands")
        return self._info

    def bootstrap(
        self,
        *,
        expected_run_id: str,
        expected_model_name: str,
        expected_tokenizer_name: str,
        expected_config_digest: str | None = None,
    ) -> GenerationInfo:
        """Check protocol, run, model, tokenizer, optional config digest and health."""
        self._info = None
        response = self._http.get("/v1/info")
        response.raise_for_status()
        info = G_INFO_ADAPTER.validate_json(response.content)
        if (info.run_id, info.model_name, info.tokenizer_name) != (
            expected_run_id,
            expected_model_name,
            expected_tokenizer_name,
        ):
            raise ValueError("Remote run/model/tokenizer does not match the caller")
        if (
            expected_config_digest is not None
            and info.config_digest != expected_config_digest
        ):
            raise ValueError("Remote generation configuration digest does not match")
        health = self._http.get("/v1/health")
        health.raise_for_status()
        if health.json() != {"ready": True, "instance_id": info.instance_id}:
            raise ValueError("Remote deployment changed or is not ready")
        self._info = info
        return info

    def _post(self, path: str, body: bytes, *, request_id: str) -> bytes:
        try:
            response = self._http.post(
                path, content=body, headers={"Content-Type": "application/json"}
            )
        except httpx.TransportError as error:
            raise RemoteGenerationError(
                f"HTTP response lost for {request_id}; execution may still be running",
                request_id=request_id,
                execution="unknown",
            ) from error
        if response.is_error:
            try:
                error_body = response.json()
            except json.JSONDecodeError:
                error_body = {}
            detail = (
                error_body.get("detail", {}) if isinstance(error_body, dict) else {}
            )
            execution = (
                detail.get("execution", "unknown")
                if isinstance(detail, dict)
                else "unknown"
            )
            raise RemoteGenerationError(
                f"HTTP {response.status_code}: {detail}",
                request_id=request_id,
                execution=execution,
            )
        return response.content

    def generate(
        self, prompts: list[list[int]], *, greedy: bool, request_id: str | None = None
    ) -> GenerateResponse:
        """Return sampled tokens/logprobs in prompt order, bound to this deployment."""
        info = self.info
        command = GenerateRequest(
            protocol_version=G_PROTOCOL_VERSION,
            run_id=info.run_id,
            instance_id=info.instance_id,
            request_id=request_id if request_id is not None else str(uuid4()),
            prompts=prompts,
            greedy=greedy,
        )
        if len(command.prompts) > info.max_batch_size:
            raise ValueError("Batch exceeds remote batch limit")
        if any(
            len(prompt) + info.max_new_tokens > info.max_model_len
            or any(token >= info.vocab_size for token in prompt)
            for prompt in command.prompts
        ):
            raise ValueError("Prompt exceeds remote token/context limits")
        body = self._post(
            "/v1/generate",
            G_REQUEST_ADAPTER.dump_json(command),
            request_id=command.request_id,
        )
        try:
            result = G_RESPONSE_ADAPTER.validate_json(body)
            self._check_correlation(command, result)
            if len(result.samples) != len(command.prompts):
                raise ValueError("Wrong number of samples in remote result")
            for prompt, sample in zip(command.prompts, result.samples):
                if (
                    len(sample.token_ids) > info.max_new_tokens
                    or len(prompt) + len(sample.token_ids) > info.max_model_len
                ):
                    raise ValueError("Remote output exceeds advertised limits")
                if any(token >= info.vocab_size for token in sample.token_ids):
                    raise ValueError("Remote output contains an invalid token ID")
        except ValueError as error:
            raise RemoteGenerationError(
                f"Invalid result for {command.request_id}: {error}",
                request_id=command.request_id,
                execution="unknown",
            ) from error
        return result

    def shutdown(self, *, request_id: str | None = None) -> ShutdownResponse:
        """Request host teardown and return its admission acknowledgement."""
        info = self.info
        command = RequestIdentity(
            protocol_version=G_PROTOCOL_VERSION,
            run_id=info.run_id,
            instance_id=info.instance_id,
            request_id=request_id if request_id is not None else str(uuid4()),
        )
        body = self._post(
            "/v1/shutdown",
            G_IDENTITY_ADAPTER.dump_json(command),
            request_id=command.request_id,
        )
        try:
            result = G_SHUTDOWN_ADAPTER.validate_json(body)
            self._check_correlation(command, result)
        except ValueError as error:
            raise RemoteGenerationError(
                f"Invalid shutdown acknowledgement for {command.request_id}: {error}",
                request_id=command.request_id,
                execution="unknown",
            ) from error
        return result

    def control(
        self,
        operation: ControlOperation,
        inputs: dict,
        *,
        request_id: str | None = None,
    ) -> object:
        """Execute one deployment-bound control command without automatic retries."""
        info = self.info
        command = ControlRequest(
            protocol_version=G_PROTOCOL_VERSION,
            run_id=info.run_id,
            instance_id=info.instance_id,
            request_id=request_id if request_id is not None else str(uuid4()),
            operation=operation,
            inputs=inputs,
        )
        body = self._post(
            "/v1/control",
            G_CONTROL_REQUEST_ADAPTER.dump_json(command),
            request_id=command.request_id,
        )
        try:
            response = G_CONTROL_RESPONSE_ADAPTER.validate_json(body)
            self._check_correlation(command, response)
        except ValueError as error:
            raise RemoteGenerationError(
                f"Invalid control result for {command.request_id}: {error}",
                request_id=command.request_id,
                execution="unknown",
            ) from error
        return response.result

    @staticmethod
    def _check_correlation(command: RequestIdentity, response: RequestIdentity) -> None:
        if (response.run_id, response.instance_id, response.request_id) != (
            command.run_id,
            command.instance_id,
            command.request_id,
        ):
            raise ValueError("Response deployment or request identity does not match")
