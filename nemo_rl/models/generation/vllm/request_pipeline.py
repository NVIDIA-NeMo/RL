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

"""Turn a finished vLLM rollout into NeMo RL's per-sample generation output.

The worker's ``_serve_rollout`` builds the result; ``rollout_output`` assembles
its output tensors for ``generate_async``.
"""

import asyncio
import logging
from collections.abc import Awaitable
from contextlib import suppress
from typing import Any, Optional, cast

import torch

from nemo_rl.distributed.batched_data_dict import BatchedDataDict
from nemo_rl.models.generation.interfaces import GenerationOutputSpec
from nemo_rl.models.generation.rollout_result import RolloutResult
from nemo_rl.models.generation.score_centering import (
    extract_output_score_centering_samples,
)
from nemo_rl.models.generation.vllm.utils import (
    extract_generation_logprobs,
    pad_and_align_routed_expert_indices,
)

LOGGER = logging.getLogger(__name__)


_STAGING_DRAIN_TIMEOUT_S = 30.0


async def drain_cancelled_staging(
    completion: Awaitable[Any], *, started_at: float | None = None
) -> None:
    """Wait for a cancelled sampler write before releasing its TQ index."""
    pending = asyncio.gather(completion, return_exceptions=True)
    loop = asyncio.get_running_loop()
    deadline = (
        loop.time() if started_at is None else started_at
    ) + _STAGING_DRAIN_TIMEOUT_S
    while True:
        remaining = deadline - loop.time()
        if remaining <= 0:
            from nemo_rl.experience.failures import SamplerStagingTimeout

            raise SamplerStagingTimeout(
                f"Sampler staging still unconfirmed {_STAGING_DRAIN_TIMEOUT_S}s after cancellation. "
                "Stopping training before TQ can reuse the index."
            )
        if pending.done():
            return
        # A second cancellation must neither cancel the PUT nor reset the deadline.
        with suppress(asyncio.CancelledError):
            await asyncio.wait((pending,), timeout=remaining)


def _selected_logprobs(completion: Any) -> list[float]:
    """The sampled token's log probability at each position of a completion."""
    by_position = completion.logprobs or ()
    logprobs = []
    for idx, token_id in enumerate(completion.token_ids):
        candidates = by_position[idx] if idx < len(by_position) else None
        entry = candidates.get(token_id) if candidates else None
        logprobs.append(0.0 if entry is None else float(entry.logprob))
    return logprobs


def rollout_result(
    final_output: Any,
    *,
    input_length: int,
    return_routed_experts: bool,
    routed_experts_dtype: torch.dtype,
    device: torch.device,
    top_logprobs: int = 0,
) -> RolloutResult:
    """Build the result of a finished rollout from vLLM's final RequestOutput.

    Args:
        final_output: The request's last (cumulative) ``RequestOutput``.
        input_length: Prompt length in tokens.
        return_routed_experts: Router replay is on, so routes are required.
        routed_experts_dtype: The dtype router replay consumes.
        device: Where to place the routed-experts tensor.
        top_logprobs: Sampler top-k candidate width to extract per generated
            token; 0 disables extraction.
    """
    completion = final_output.outputs[0]
    token_ids = list(completion.token_ids)
    total_length = input_length + len(token_ids)
    # return_stats=True returns the (routes, stats) pair.
    routed_experts, r3_stats = cast(
        tuple[Optional[torch.Tensor], dict[str, int]],
        pad_and_align_routed_expert_indices(
            final_output,
            completion,
            valid_length=total_length,
            padded_length=total_length,
            device=device,
            require_complete_routed_experts=return_routed_experts,
            return_stats=True,
            routed_experts_dtype=routed_experts_dtype,
        ),
    )
    if return_routed_experts and routed_experts is None:
        raise RuntimeError(
            "vLLM was asked to return routed experts but the generation output "
            "did not include routed_experts."
        )
    if return_routed_experts and r3_stats["missing_routes"] > 0:
        LOGGER.warning(
            "R3 router replay fallback: vLLM returned incomplete "
            "routed_experts, missing_token_routes=%d, actual_routes=%d, "
            "expected_routes=%d. Megatron will use its own router for those "
            "missing token routes.",
            r3_stats["missing_routes"],
            r3_stats["actual_routes"],
            r3_stats["expected_routes"],
        )
    if top_logprobs:
        # Match Gym's sampled-token and candidate extraction for every vLLM layout.
        logprobs = extract_generation_logprobs(token_ids, completion.logprobs, start=0)
        sampler_topk = extract_output_score_centering_samples(
            completion, num_candidates=top_logprobs
        )
    else:
        logprobs = _selected_logprobs(completion)
        sampler_topk = None
    return RolloutResult(
        token_ids=token_ids,
        logprobs=logprobs,
        truncated=completion.finish_reason == "length",
        routed_experts=routed_experts,
        r3_stats=r3_stats if return_routed_experts else None,
        sampler_topk=sampler_topk,
    )


def rollout_output(
    result: RolloutResult,
    *,
    input_ids: torch.Tensor,
    input_length: int,
) -> BatchedDataDict[GenerationOutputSpec]:
    """The single-sample output ``generate_async`` yields for ``result``.

    Args:
        result: The rollout's result.
        input_ids: The sample's (right-padded) prompt row.
        input_length: Prompt length in tokens.
    """
    device = input_ids.device
    generated = result.token_ids
    output_length = input_length + len(generated)
    output_ids = torch.cat(
        (
            input_ids[:input_length],
            torch.tensor(generated, dtype=input_ids.dtype, device=device),
        )
    )
    logprobs = torch.zeros((1, output_length), dtype=torch.float32, device=device)
    logprobs[0, input_length:] = torch.tensor(
        result.logprobs, dtype=torch.float32, device=device
    )
    output: dict[str, Any] = {
        "output_ids": output_ids.unsqueeze(0),
        "logprobs": logprobs,
        "generation_lengths": torch.tensor(
            [len(generated)], dtype=torch.long, device=device
        ),
        "unpadded_sequence_lengths": torch.tensor(
            [output_length], dtype=torch.long, device=device
        ),
        "truncated": torch.tensor([result.truncated], dtype=torch.bool, device=device),
    }
    if result.r3_stats is not None:
        for key in ("missing_routes", "expected_routes", "actual_routes"):
            output[f"r3_routed_experts_{key}"] = torch.tensor(
                [result.r3_stats[key]], dtype=torch.long, device=device
            )
    if result.routed_experts is not None:
        output["routed_experts"] = result.routed_experts.to(device).unsqueeze(0)
    return BatchedDataDict[GenerationOutputSpec](output)
