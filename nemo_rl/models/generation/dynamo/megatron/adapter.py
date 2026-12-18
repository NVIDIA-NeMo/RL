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
3. runs Megatron-LM's decode leg, submitting a captured call with its capture
   admission as ``offload_params``: the engine's payload stager stages the
   call when it finishes (with router replay, joining the prompt's routes the
   prefill engine staged), so no tokens or routes come back for it, only its
   commit coordinates in the final record's ``payload_stage_metadata``;
4. answers with one chunk whose ``engine_data`` carries the output the
   frontend builds the reply from and the call's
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
from nemo_rl.models.generation.gym_prompt import PreparedPrompt


class GymCallHost(Protocol):
    """What the adapter needs from the Megatron worker it runs in (rank zero)."""

    def dynamo_chat_spec(self) -> dict[str, Any]:
        """The chat settings the frontend renders with (``megatron_chat_spec``)."""
        ...

    def discard_dynamo_prefill_routes(self, request_uid: str) -> None:
        """Drop the prompt routes a prefill engine staged for a call that stages none."""
        ...


# Set while a Gym call's decode leg runs in this task, to the offload_params
# the call is submitted with (empty for an uncaptured call): its final chunk
# then carries the request's uid and commit coordinates, which stay in this
# process. Every other chunk (NeMo RL's own rollouts, prefill legs) leaves the
# process for the frontend.
_GYM_CALL_OFFLOAD: ContextVar[Optional[dict[str, Any]]] = ContextVar(
    "nemo_rl_megatron_gym_call_offload", default=None
)
_UID_KEY = "nemo_rl_request_uid"
_COORDS_KEY = "nemo_rl_commit_coords"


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

    def _offload_params(self, request: dict[str, Any]) -> Optional[dict[str, Any]]:
        """A captured Gym call's capture admission, for the engine's payload stager."""
        return _GYM_CALL_OFFLOAD.get() or None

    def _final_engine_data(self, final: dict[str, Any]) -> Optional[dict[str, Any]]:
        """Megatron-LM's ``engine_data``, plus the uid and commit coords a Gym call reads."""
        engine_data = super()._final_engine_data(final)
        if _GYM_CALL_OFFLOAD.get() is None:
            return engine_data
        engine_data = {**(engine_data or {}), _UID_KEY: final.get("uid")}
        stage_metadata = final.get("payload_stage_metadata")
        if stage_metadata:
            # Deferred: nemo_gym is an optional extra absent in non-gym runs.
            from nemo_gym.token_id_capture import NG_COMMIT_COORDS_FIELD

            engine_data[_COORDS_KEY] = stage_metadata.get(NG_COMMIT_COORDS_FIELD)
        return engine_data

    async def _discard_prefill_routes(self, engine_data: dict[str, Any]) -> None:
        """Drop the prompt routes staged for a call the engine did not stage."""
        request_uid = engine_data.get(_UID_KEY)
        if request_uid:
            await asyncio.to_thread(
                self._host.discard_dynamo_prefill_routes, str(request_uid)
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
        """Run the decode leg, which stages a captured call, then answer it in one chunk."""
        token_ids: list[int] = []
        log_probs: list[float] = []
        last: dict[str, Any] = {}
        # The decode leg runs in this task, so only it is submitted with these.
        offload_token = _GYM_CALL_OFFLOAD.set(_capture_offload_params(plan))
        try:
            async for chunk in super().generate(request, context):
                token_ids += chunk.get("token_ids") or []
                log_probs += chunk.get("log_probs") or []
                last = chunk
        finally:
            _GYM_CALL_OFFLOAD.reset(offload_token)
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
            # The engine's payload stager staged the call before it replied.
            coords = engine_data.get(_COORDS_KEY)
            if coords is None:
                raise RuntimeError(
                    "a captured NeMo-Gym call finished on a Megatron engine behind "
                    "Dynamo without commit coordinates: is token capture set up "
                    "on the engine?"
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


def _capture_offload_params(plan: PreparedPrompt) -> dict[str, Any]:
    """The ``offload_params`` a Gym call's decode leg is submitted with.

    A captured call carries its capture admission, which the engine's payload
    stager stages the call with. Gym verifies the engine's prompt against the
    model's own prefix, as the native Megatron prompt preparer sets it; only its
    length travels, and the stager slices it from the prompt the engine ran. An
    uncaptured call gets none (an empty dict marks the Gym call).
    """
    if plan.admission is None:
        return {}
    # Deferred: nemo_gym is an optional extra absent in non-gym runs.
    from nemo_gym.token_id_capture import NG_CAPTURE_FIELD

    from nemo_rl.models.generation.megatron.token_capture import (
        CAPTURE_PREFIX_LEN_FIELD,
    )

    offload_params: dict[str, Any] = {NG_CAPTURE_FIELD: dict(plan.admission)}
    if plan.admission["mode"] == "token_in":
        offload_params[CAPTURE_PREFIX_LEN_FIELD] = plan.prefix_len
    return offload_params


def _refusal(status: int, message: str) -> dict[str, Any]:
    """A Gym call the engine refused, answered in the chunk with ``status``."""
    reply: GymEngineReply = {
        "refusal": {"status": int(status), "message": message, "acknowledge": False}
    }
    return {"token_ids": [], "index": 0, "finish_reason": "stop", "engine_data": reply}
