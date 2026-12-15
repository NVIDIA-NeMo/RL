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
"""The rollout result pipeline behind generate_async."""

import json
import math
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from nemo_rl.models.generation.rollout_result import (
    RolloutResult,
    rollout_result_from_wire,
    rollout_result_to_wire,
)
from nemo_rl.models.generation.vllm.packed_logprobs import PackedSelectedLogprobs
from nemo_rl.models.generation.vllm.request_pipeline import (
    rollout_output,
    rollout_result,
)
from nemo_rl.models.generation.vllm.utils import R3_MISSING_ROUTE_SENTINEL

LAYERS, TOPK = 2, 2


def _logprob(value: float):
    return SimpleNamespace(logprob=value)


def _final_output(
    generated: list[int],
    *,
    finish_reason: str = "stop",
    prompt_routes: int | None = None,
    generated_routes: int | None = None,
):
    def routes(count):
        if count is None:
            return None
        return np.arange(count * LAYERS * TOPK, dtype=np.int16).reshape(
            count, LAYERS, TOPK
        )

    return SimpleNamespace(
        prompt_routed_experts=routes(prompt_routes),
        num_cached_tokens=0,
        outputs=[
            SimpleNamespace(
                token_ids=generated,
                # The second token has no reported logprob.
                logprobs=[{generated[0]: _logprob(-0.5)}, {}]
                + [{t: _logprob(-1.0)} for t in generated[2:]],
                finish_reason=finish_reason,
                routed_experts=routes(generated_routes),
            )
        ],
    )


def _result(final_output, *, input_length=3, r3=False, top_logprobs=0) -> RolloutResult:
    return rollout_result(
        final_output,
        input_length=input_length,
        return_routed_experts=r3,
        top_logprobs=top_logprobs,
        routed_experts_dtype=torch.int16,
        device=torch.device("cpu"),
    )


def test_router_replay_routes_are_aligned_and_counted() -> None:
    # 3 prompt + 3 generated tokens need 5 routes; vLLM reports prompt and
    # generated routes together on the completion, here only 4 of them.
    result = _result(_final_output([7, 8, 9], generated_routes=4), r3=True)
    output = rollout_output(result, input_ids=torch.tensor([1, 2, 3]), input_length=3)

    routed = output["routed_experts"]
    assert routed.shape == (1, 6, LAYERS, TOPK) and routed.dtype == torch.int16
    assert (routed[0, 4:] == R3_MISSING_ROUTE_SENTINEL).all()
    assert output["r3_routed_experts_expected_routes"].tolist() == [5]
    assert output["r3_routed_experts_actual_routes"].tolist() == [4]
    assert output["r3_routed_experts_missing_routes"].tolist() == [1]


def test_router_replay_requires_routes() -> None:
    with pytest.raises(RuntimeError, match="did not include routed_experts"):
        _result(_final_output([7, 8, 9]), r3=True)


def test_wire_round_trip_preserves_the_output() -> None:
    result = _result(
        _final_output([7, 8, 9], prompt_routes=3, generated_routes=3), r3=True
    )
    # The wire crosses Dynamo's frontend as strict JSON.
    wire = json.loads(json.dumps(rollout_result_to_wire(result), allow_nan=False))
    input_ids = torch.tensor([1, 2, 3])

    direct = rollout_output(result, input_ids=input_ids, input_length=3)
    shipped = rollout_output(
        rollout_result_from_wire(wire),
        input_ids=input_ids,
        input_length=3,
    )

    assert direct.keys() == shipped.keys()
    for key in direct:
        assert torch.equal(direct[key], shipped[key]), key


def test_wire_carries_non_finite_logprobs_as_strict_json() -> None:
    result = RolloutResult(
        [7, 8, 9], [-0.5, float("-inf"), float("nan")], False, None, None
    )
    # Dynamo's transport is strict JSON: non-finite floats would arrive as null.
    wire = json.loads(json.dumps(rollout_result_to_wire(result), allow_nan=False))
    logprobs = rollout_result_from_wire(wire).logprobs
    assert logprobs[:2] == [-0.5, float("-inf")] and math.isnan(logprobs[2])


def test_sampler_topk_extraction_across_logprob_containers() -> None:
    # The draw can be outside the recorded head. Filtered entries retain -inf.
    ids = [[9, 10, 11], [20, 20, 21]]
    lps = [[-3.0, -0.5, -1.5], [0.0, 0.0, -math.inf]]
    ranks = [7, 1]
    nested = [
        {
            token: SimpleNamespace(logprob=lp, rank=rank)
            for token, lp, rank in zip(row_ids, row_lps, [sample_rank, 1, 2])
        }
        for row_ids, row_lps, sample_rank in zip(ids, lps, ranks)
    ]
    flat = SimpleNamespace(
        start_indices=[0, 3],
        end_indices=[3, 6],
        token_ids=ids[0] + ids[1],
        logprobs=lps[0] + lps[1],
    )
    packed = PackedSelectedLogprobs(SimpleNamespace, width=3)
    packed.append_arrays(np.array(ids), np.array(lps), np.array(ranks))

    final = _final_output([9, 20])
    for container in (nested, flat, packed):
        final.outputs[0].logprobs = container
        result = _result(final, top_logprobs=2)
        assert result.logprobs == [-3.0, 0.0]
        ids, logprobs = result.sampler_topk
        torch.testing.assert_close(
            ids, torch.tensor([[10, 11], [20, 21]], dtype=torch.int32)
        )
        torch.testing.assert_close(
            logprobs, torch.tensor([[-0.5, -1.5], [0.0, -math.inf]])
        )


def test_sampler_topk_needs_the_sampled_token_logprob() -> None:
    final = _final_output([7, 8])
    final.outputs[0].logprobs[1] = {9: _logprob(-0.1)}
    with pytest.raises(RuntimeError, match="did not include the selected token"):
        _result(final, top_logprobs=1)


def test_nothing_generated_preserves_sampler_topk_schema() -> None:
    result = RolloutResult.nothing_generated(top_logprobs=3)
    ids, lps = result.sampler_topk
    assert ids.shape == (0, 3) and ids.dtype == torch.int32
    assert lps.shape == (0, 3) and lps.dtype == torch.float32
