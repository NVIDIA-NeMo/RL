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
"""The token-in/token-out core of the vLLM HTTP server."""

import asyncio
import time
import uuid
from collections.abc import Awaitable, Callable
from typing import Any

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from pydantic import ValidationError

from nemo_rl.models.generation.capture_context import rewrites_history
from nemo_rl.models.generation.gym_call import GymCallResult
from nemo_rl.models.generation.tito import (
    TITO_GENERATE_ROUTE,
    TitoGenerateRequest,
    TitoGenerateResponse,
    TitoRootRejected,
)
from nemo_rl.models.generation.vllm.config import aged_turn_priority
from nemo_rl.models.generation.vllm.utils import (
    OffPolicySamplingError,
    chat_generation_tokens,
    on_policy_sampling,
)


async def resolve_tito_parent(worker: Any, admission: Any) -> tuple[Any, list[int]]:
    """Resolve the tokens a captured call continues.

    Args:
        worker: The generation worker that hosts token capture.
        admission: The call's ``CaptureAdmission``, already decided by the
            caller: ``token_in`` continues a parent and ``text`` starts a root.

    Returns:
        The admission to record the call under and the parent's prompt followed
        by its generated tokens, which is empty for a root.

    Raises:
        ValueError: The admission is undecided, its parent's tokens differ from
            the recorded length or inline tokens, or it restores a generation prefix.
    """
    if admission.mode == "candidate":
        raise ValueError(
            "A token-in/token-out call needs a decided capture admission; "
            "candidate admissions are resolved by the chat adapter"
        )
    if admission.generation_cut is not None:
        raise ValueError(
            "The token-in/token-out interface does not restore generation prefixes"
        )
    parent: list[int] = []
    if admission.mode == "token_in":
        parent = await worker._run_capture_io(
            worker._capture_read_executor, worker._resolve_admission_prefix, admission
        )
        if len(parent) != admission.prev_len:
            raise ValueError(
                f"Parent {admission.parent_call_id} resolved to {len(parent)} "
                f"tokens but the admission records {admission.prev_len}"
            )
        if (
            admission.required_prefix_token_ids
            and admission.required_prefix_token_ids != parent
        ):
            raise ValueError("Inline prefix tokens disagree with the captured parent")
    admission, generation_cut = await worker._prefix_recovery.resolve_restore(
        admission, parent
    )
    if generation_cut is not None:
        raise ValueError(
            "The token-in/token-out interface does not restore generation prefixes"
        )
    return admission, parent


def register_tito_route(
    app: FastAPI,
    *,
    worker: Any,
    engine_client: Any,
    abort_request_capture: Callable[[Any, str], Awaitable[None]],
    reject_root_reasons: frozenset[str],
) -> None:
    """Serve token-in/token-out model calls from the worker's engine.

    Args:
        app: The worker's HTTP application.
        worker: The generation worker that hosts token capture.
        engine_client: The worker's HTTP engine client.
        abort_request_capture: Fails a request's in-flight capture.
        reject_root_reasons: Gym root reasons that refuse a call.
    """
    # vLLM is optional outside the serving worker.
    from vllm.entrypoints.serve.utils.api_utils import get_max_tokens, with_cancellation
    from vllm.sampling_params import RequestOutputKind, SamplingParams

    def refusal(
        message: str, *, param: str | None = None, headers: dict[str, str] | None = None
    ) -> JSONResponse:
        return JSONResponse(
            content={
                "error": {
                    "message": message,
                    "type": "invalid_request_error",
                    "param": param,
                    "code": 400,
                }
            },
            status_code=400,
            headers=headers,
        )

    # Match chat serving, including overrides from a custom generation config.
    model_config = engine_client.model_config
    defaults = model_config.get_diff_sampling_param()
    override_max_tokens = (
        defaults.get("max_tokens")
        if model_config.generation_config not in ("auto", "vllm")
        else model_config.override_generation_config.get("max_new_tokens")
    )

    @app.post(TITO_GENERATE_ROUTE)
    @with_cancellation
    async def tito_generate(request: TitoGenerateRequest, raw_request: Request):
        aging_s = worker.cfg["vllm_cfg"].get("turn_priority_aging_s")
        priority = 0
        if aging_s is not None:
            priority = aged_turn_priority(
                0, aging_s=aging_s, arrival_ms=time.time_ns() // 1_000_000
            )
        try:
            sampling = on_policy_sampling(
                temperature=request.temperature,
                top_p=request.top_p,
                top_k=request.top_k,
                min_p=None,
                repetition_penalty=None,
                presence_penalty=None,
                frequency_penalty=None,
                logit_bias=None,
                generation_config=worker.cfg,
            )
        except OffPolicySamplingError as error:
            return refusal(str(error))
        admission = None
        parent: list[int] = []
        if request.ng_capture is not None:
            try:
                admission = worker._capture_admission(request)
            except ValidationError as error:
                return refusal(str(error), param="ng_capture")
            if admission is None:
                return refusal(
                    "ng_capture requires token capture on this worker",
                    param="ng_capture",
                )
            if admission.root_reason in reject_root_reasons:
                return refusal(
                    str(TitoRootRejected(admission.root_reason)), param="ng_capture"
                )
            try:
                admission, parent = await resolve_tito_parent(worker, admission)
            except ValueError as error:
                return refusal(str(error), param="ng_capture")
        prompt_token_ids = request.build_prompt(parent)
        max_model_len = model_config.max_model_len
        remaining = max_model_len - len(prompt_token_ids)
        if remaining <= 0:
            # Gym matches the literal "context length" to handle overflow.
            return refusal(
                f"Prompt length ({len(prompt_token_ids)}) fills or exceeds this "
                f"model's maximum context length ({max_model_len}). No room for "
                "output tokens.",
                headers=worker._context_refusal_headers(request),
            )
        sampling_params = SamplingParams(
            **sampling,
            max_tokens=get_max_tokens(
                max_model_len,
                request.max_tokens,
                len(prompt_token_ids),
                defaults,
                override_max_tokens,
            ),
            seed=request.seed,
            logprobs=0,
            stop_token_ids=worker.cfg["stop_token_ids"],
            detokenize=False,
            output_kind=RequestOutputKind.FINAL_ONLY,
        )
        worker._begin_request_capture(
            request,
            prompt_token_ids,
            admission=admission,
            prefix_token_ids=parent or None,
            rewritten_history=rewrites_history(admission),
        )
        try:
            (engine_input,) = await engine_client.renderer.render_cmpl_async(
                [{"prompt_token_ids": prompt_token_ids}]
            )
            final_output = None
            async for output in engine_client.generate(
                engine_input,
                sampling_params,
                f"tito-{uuid.uuid4().hex}",
                priority=priority,
            ):
                final_output = output
            if final_output is None:
                raise RuntimeError("The engine returned no output")
            generation = final_output.outputs[0]
            if generation.finish_reason == "error":
                raise RuntimeError("vLLM failed to generate a TITO response")
            token_ids, logprobs = chat_generation_tokens(generation)
            # Capture stages a call from a chat-completion payload.
            content = await worker._run_capture_io(
                worker._capture_write_executor,
                worker._finish_request_capture,
                request,
                {
                    "choices": [
                        {
                            "index": 0,
                            "finish_reason": generation.finish_reason,
                            "stop_reason": generation.stop_reason,
                            "message": {
                                "role": "assistant",
                                **GymCallResult(
                                    generation_token_ids=list(token_ids),
                                    generation_log_probs=list(logprobs),
                                ).model_dump(exclude_none=True),
                            },
                        }
                    ]
                },
            )
        except asyncio.CancelledError:
            await abort_request_capture(request, "client_disconnect")
            raise
        except BaseException:
            await abort_request_capture(request, "engine_error")
            raise
        return JSONResponse(
            content=TitoGenerateResponse(
                call_id=admission.model_call_id if admission is not None else None,
                prompt_token_count=len(prompt_token_ids),
                token_ids=token_ids,
                logprobs=logprobs,
                finish_reason=generation.finish_reason,
                stop_reason=generation.stop_reason,
                ng_commit_coords=content.get("ng_commit_coords"),
            ).model_dump()
        )
