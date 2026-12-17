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

"""NeMo-Gym's chat calls on a Megatron engine behind Dynamo.

:class:`NemoRLMegatronLLMEngine` is Megatron-LM's Dynamo adapter
(``MegatronLLMEngine``) with NeMo RL's Gym call added, as
``vllm.adapter.DynamoVllmAdapter`` adds it to the vLLM engines. The frontend's
chat engine renders and prepares each call, and sends its final token ids
with the call's ``ForwardedCall`` in ``extra_args`` and the ``nemo_gym:rollout``
annotation. This adapter then:

1. on a prefill engine, runs Megatron-LM's prefill leg unchanged: it generates
   nothing, and the call's tokens come from the decode engine the frontend
   sends it to next, with the same annotations and ``extra_args``;
2. on a decode engine, builds the engine's sampling from the rendered request,
   as Megatron-LM's chat endpoint does (:func:`gym_sampling_request`);
3. runs Megatron-LM's decode leg, reads the request's ``policy_epoch`` (and,
   with router replay, its uid and the decode engine's routes) from its final
   chunk's ``engine_data``, stages a captured call in this process (the
   engine's rank zero, which holds its token-capture stager), and answers
   with one chunk whose ``engine_data`` carries the output the frontend builds
   the reply from and the call's
   :class:`~nemo_rl.models.generation.gym_call.GymCallResult`.

Everything else (NeMo RL's rollouts, probes, the KV handoff and its
recovery) is Megatron-LM's own.
"""

from __future__ import annotations

import asyncio
import dataclasses
from collections.abc import AsyncGenerator
from contextvars import ContextVar
from typing import Any, Optional, Protocol

from dynamo.llm.exceptions import InvalidArgument
from megatron.inference.integrations.dynamo.llm_engine import MegatronLLMEngine

from nemo_rl.models.generation.dynamo.chat_engine import (
    CALL_KEY,
    GYM_CALL_ANNOTATION,
    RUNTIME_DATA_KEY,
    ForwardedCall,
    GymEngineReply,
)
from nemo_rl.models.generation.gym_call import GymCallResult
from nemo_rl.models.generation.megatron.route_fragments import DecodeRoutes
from nemo_rl.models.generation.gym_prompt import PreparedPrompt


class GymCallHost(Protocol):
    """What the adapter needs from the Megatron worker it runs in (rank zero)."""

    def dynamo_chat_spec(self) -> dict[str, Any]:
        """The chat settings the frontend renders with (``megatron_chat_spec``)."""
        ...

    def stage_dynamo_gym_call(
        self,
        admission: dict[str, Any],
        *,
        prompt_token_ids: list[int],
        generated_token_ids: list[int],
        generated_log_probs: list[float],
        policy_epoch: Optional[list[list[int]]],
        decode_routes: Optional["DecodeRoutes"],
    ) -> dict[str, Any]:
        """Stage a captured call in one TQ write; returns its commit coordinates."""
        ...

    def discard_dynamo_prefill_routes(self, request_uid: str) -> None:
        """Drop the prompt routes a prefill engine staged for a call that stages none."""
        ...


# Set while a Gym call's decode leg runs in this task: its final chunk then
# carries the request's uid and the decode engine's routes, which stay in this
# process. Every other chunk (NeMo RL's own rollouts, prefill legs) leaves the
# process for the frontend.
_ROUTES_IN_FINAL_CHUNK: ContextVar[bool] = ContextVar(
    "nemo_rl_megatron_routes_in_final_chunk", default=False
)
_ROUTES_KEY = "nemo_rl_decode_routes"


def gym_sampling_request(
    request: dict[str, Any],
    wire: ForwardedCall,
    *,
    max_tokens: Optional[int],
    captured: bool,
) -> dict[str, Any]:
    """``request`` with the sampling Megatron-LM's chat endpoint builds for the call.

    Megatron-LM's adapter reads only ``sampling_options``, ``stop_conditions``
    and ``output_options``; the frontend's chat engine fills them for its
    router alone, so they are rebuilt here from the rendered chat request, as
    the native endpoint builds its ``SamplingParams``. A captured call always
    returns its sampled tokens' log probabilities, which it stages.
    """
    chat = wire["request"]
    stop = chat.get("stop")
    if isinstance(stop, str):
        stop = [stop]
    return {
        **request,
        "sampling_options": {
            "temperature": chat.get("temperature"),
            "top_p": chat.get("top_p"),
            "top_k": chat.get("top_k"),
            "seed": chat.get("seed"),
            "n": 1,
            "include_stop_str_in_output": bool(chat.get("include_stop_str_in_output")),
        },
        "stop_conditions": {
            "max_tokens": max_tokens,
            "stop": stop,
            "ignore_eos": bool(chat.get("ignore_eos")),
        },
        "output_options": ({"logprobs": 0} if captured or chat.get("logprobs") else {}),
    }


class NemoRLMegatronLLMEngine(MegatronLLMEngine):
    """Megatron-LM's Dynamo adapter, serving NeMo-Gym's chat calls too."""

    def __init__(self, config: Any, registration_model: str, *, host: GymCallHost):
        super().__init__(config, registration_model)
        self._host = host

    def _final_engine_data(self, final: dict[str, Any]) -> Optional[dict[str, Any]]:
        """Megatron-LM's ``engine_data``, plus the decode routes while a Gym call reads them."""
        engine_data = super()._final_engine_data(final)
        if not _ROUTES_IN_FINAL_CHUNK.get():
            return engine_data
        # Deferred: only a Megatron-LM that reports routing per engine has it,
        # and only router replay needs it.
        from megatron.inference.integrations.dynamo.llm_engine import final_routing

        routing = final_routing(final)
        if routing is None:
            return engine_data
        offset, routes = routing
        decode_routes = DecodeRoutes(
            request_uid=str(final.get("uid") or ""), token_offset=offset, routes=routes
        )
        return {**(engine_data or {}), _ROUTES_KEY: decode_routes}

    async def _discard_prefill_routes(self, engine_data: dict[str, Any]) -> None:
        """Drop the prompt routes staged for a call that stages no routes of its own."""
        decode_routes = engine_data.get(_ROUTES_KEY)
        if decode_routes is not None:
            await asyncio.to_thread(
                self._host.discard_dynamo_prefill_routes, decode_routes.request_uid
            )

    async def start(self, worker_id: int) -> Any:
        """Register as Megatron-LM does, with the chat settings the frontend renders with."""
        engine_config = await super().start(worker_id)
        # DRAFT: assumes Dynamo's EngineConfig is a dataclass, as the
        # keyword construction in Megatron-LM's adapter suggests.
        return dataclasses.replace(
            engine_config,
            runtime_data={
                **(engine_config.runtime_data or {}),
                RUNTIME_DATA_KEY: self._host.dynamo_chat_spec(),
            },
        )

    async def generate(
        self, request: dict[str, Any], context: Any
    ) -> AsyncGenerator[dict[str, Any], None]:
        if GYM_CALL_ANNOTATION not in (request.get("annotations") or ()):
            # NeMo RL's rollouts: token-ID completions with their own sampling.
            async for chunk in super().generate(request, context):
                yield chunk
            return
        wire: Optional[ForwardedCall] = (request.get("extra_args") or {}).get(CALL_KEY)
        if wire is None:
            raise InvalidArgument(
                "NeMo-Gym calls reach NeMo RL's engines through NeMo RL's chat "
                f"engine in the Dynamo frontend (extra_args.{CALL_KEY})."
            )
        plan = PreparedPrompt.from_json(
            wire["prepared_prompt"],
            prompt_token_ids=list(request["token_ids"]),
            # Kept as JSON: the stager validates it where it stages.
            parse_admission=lambda admission: admission,
        )
        request = gym_sampling_request(
            request,
            wire,
            max_tokens=plan.max_tokens,
            captured=plan.admission is not None,
        )
        if self.config.role == "prefill":
            # The prefill leg samples the call's first token, so it needs the
            # call's sampling too: its log probability is handed to decode, which
            # rejects a handoff whose log-probability count differs from its own.
            # Otherwise it only fills the KV cache the decode engine pulls.
            # DRAFT: assumes Dynamo's prefill router hands the decode leg the
            # request's annotations and extra_args as the frontend sent them.
            async for chunk in super().generate(request, context):
                yield chunk
            return
        try:
            chunk = await self._serve_gym_call(request, wire, plan, context)
        except ValueError as error:
            # Megatron-LM's InferenceRequestRejected and its sampling checks:
            # the native endpoint answers these with 400.
            chunk = _refusal(400, str(error))
        if chunk is not None:
            yield chunk

    async def _serve_gym_call(
        self,
        request: dict[str, Any],
        wire: ForwardedCall,
        plan: PreparedPrompt,
        context: Any,
    ) -> Optional[dict[str, Any]]:
        """Run the decode leg, then stage or answer the call in one chunk."""
        token_ids: list[int] = []
        log_probs: list[float] = []
        last: dict[str, Any] = {}
        # The decode leg runs in this task, so only its final chunk gets routes.
        routes_token = _ROUTES_IN_FINAL_CHUNK.set(True)
        try:
            async for chunk in super().generate(request, context):
                token_ids += chunk.get("token_ids") or []
                log_probs += chunk.get("log_probs") or []
                last = chunk
        finally:
            _ROUTES_IN_FINAL_CHUNK.reset(routes_token)
        engine_data = last.get("engine_data") or {}
        finish_reason = last.get("finish_reason")
        if finish_reason == "cancelled":
            # Nothing was staged: capture begins and completes in one write.
            # Drop the prompt routes the prefill engine staged for the call.
            await self._discard_prefill_routes(engine_data)
            return None
        prompt_token_ids = plan.prompt_token_ids
        output: dict[str, Any] = {
            "token_ids": token_ids,
            "finish_reason": finish_reason,
        }
        if plan.admission is not None:
            admission = dict(plan.admission)
            if admission["mode"] == "token_in":
                # Gym verifies the engine's prompt against the model's own prefix,
                # as the native Megatron prompt preparer sets it.
                admission["required_prefix_token_ids"] = prompt_token_ids[
                    : plan.prefix_len
                ]
            coords = await asyncio.to_thread(
                self._host.stage_dynamo_gym_call,
                admission,
                prompt_token_ids=prompt_token_ids,
                generated_token_ids=token_ids,
                generated_log_probs=log_probs,
                # Megatron-LM's final chunk carries the request's
                # (token_index, epoch) boundaries in engine_data.
                policy_epoch=engine_data.get("policy_epoch"),
                # With router replay, the decode engine's routes from the
                # prompt's end; the stager joins them with the prompt's, which
                # the prefill engine staged under the same request uid.
                decode_routes=engine_data.get(_ROUTES_KEY),
            )
            result = GymCallResult(ng_commit_coords=coords)
        else:
            if wire["request"].get("logprobs"):
                output["log_probs"] = log_probs
            # An uncaptured call returns no routes, as on the native Megatron
            # endpoint: Megatron stages routes only with a captured call. Drop
            # the prompt's, which the prefill engine staged without knowing.
            await self._discard_prefill_routes(engine_data)
            result = GymCallResult(
                prompt_token_ids=prompt_token_ids,
                generation_token_ids=token_ids,
                generation_log_probs=log_probs or None,
            )
        reply: GymEngineReply = {
            "output": output,
            "result": result.model_dump(exclude_none=True),
        }
        chunk: dict[str, Any] = {
            "token_ids": token_ids,
            "index": 0,
            "finish_reason": finish_reason,
            "engine_data": reply,
        }
        if last.get("completion_usage") is not None:
            chunk["completion_usage"] = last["completion_usage"]
        return chunk


def _refusal(status: int, message: str) -> dict[str, Any]:
    """A Gym call the engine refused, answered in the chunk with ``status``."""
    reply: GymEngineReply = {
        "refusal": {"status": int(status), "message": message, "acknowledge": False}
    }
    return {"token_ids": [], "index": 0, "finish_reason": "stop", "engine_data": reply}
