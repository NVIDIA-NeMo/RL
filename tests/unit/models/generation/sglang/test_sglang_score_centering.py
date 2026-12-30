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

"""Native score centering through the SGLang HTTP and staging interfaces."""

import asyncio
import threading
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
import torch

from nemo_rl.data_plane import tq_token_sink
from nemo_rl.data_plane.schema import SAMPLER_TOPK_FIELDS
from nemo_rl.distributed.batched_data_dict import BatchedDataDict
from nemo_rl.experience.failures import SamplerStagingTimeout
from nemo_rl.models.generation.sglang.score_centering import extract_sampler_topk
from nemo_rl.models.generation.sglang.sglang_generation import SGLangGeneration
from nemo_rl.models.generation.sglang.sglang_worker import _check_sampler_head_size


@pytest.fixture
def generation() -> SGLangGeneration:
    gen = SGLangGeneration.__new__(SGLangGeneration)
    gen._owns_engines = False
    gen._async_loop = None
    gen.router_ip, gen.router_port = "localhost", 1234
    gen.sglang_cfg = {
        "_pad_token_id": 0,
        "max_new_tokens": 4,
        "temperature": 0.7,
        "top_p": 1.0,
        "top_k": None,
        "top_logprobs": 2,
        "sglang_cfg": {"context_length": 32},
    }
    gen._http_client = SimpleNamespace(
        post=AsyncMock(
            return_value={
                "meta_info": {
                    "completion_tokens": 2,
                    "output_token_logprobs": [[-3.0, 9, None], [-0.5, 4, None]],
                    "output_top_logprobs": [
                        [[-0.4, 5, None], [-2.0, 6, None]],
                        [[-0.5, 4, None], [-1.5, 3, None]],
                    ],
                    "finish_reason": {"type": "length"},
                }
            }
        )
    )
    return gen


async def _generate(gen: SGLangGeneration, *, capture: bool = True) -> BatchedDataDict:
    data = BatchedDataDict(
        {"input_ids": torch.tensor([[1, 2]]), "input_lengths": torch.tensor([2])}
    )
    if capture:
        data["sampler_staging_key"] = ["turn"]
    [(idx, batch)] = [item async for item in gen.generate_async(data)]
    assert idx == 0
    return batch


@pytest.mark.asyncio
async def test_native_score_centering_stages_only_generated_candidates(
    generation: SGLangGeneration,
) -> None:
    put = Mock(spec=lambda **kwargs: None)
    generation.setup_native_sampler_staging(
        dp_cfg=Mock(),
        dp_client=SimpleNamespace(put_samples=put),
        staging_partition="staging",
    )
    batch = await _generate(generation)
    payload = generation._http_client.post.await_args.args[1]
    assert payload["top_logprobs_num"] == 2
    assert payload["sampling_params"]["temperature"] == 0.7
    assert "top_k" not in payload["sampling_params"]
    assert batch["output_ids"].tolist() == [[1, 2, 9, 4]]
    assert batch["logprobs"].tolist() == [[0, 0, -3.0, -0.5]]
    assert batch["truncated"].item()
    assert not set(SAMPLER_TOPK_FIELDS).intersection(batch)
    put.assert_called_once()
    assert put.call_args.kwargs["sample_ids"] == ["turn"]
    assert put.call_args.kwargs["partition_id"] == "staging"
    columns = put.call_args.kwargs["fields"]
    assert set(columns.keys()) == set(SAMPLER_TOPK_FIELDS)
    torch.testing.assert_close(
        columns["sampler_topk_token_ids"],
        torch.tensor([[[5, 6], [4, 3]]], dtype=torch.int32),
    )
    torch.testing.assert_close(
        columns["sampler_topk_logprobs"], torch.tensor([[[-0.4, -2.0], [-0.5, -1.5]]])
    )


@pytest.mark.asyncio
async def test_no_staging_key_skips_candidate_collection(
    generation: SGLangGeneration,
) -> None:
    del generation._http_client.post.return_value["meta_info"]["output_top_logprobs"]
    generation._sampler_store = Mock()
    batch = await _generate(generation, capture=False)
    generation._sampler_store.put.assert_not_called()
    assert "top_logprobs_num" not in generation._http_client.post.await_args.args[1]
    assert batch["generation_lengths"].item() == 2


@pytest.mark.asyncio
async def test_empty_context_stages_empty_rows(generation: SGLangGeneration) -> None:
    generation.sglang_cfg["sglang_cfg"]["context_length"] = 3
    generation._sampler_store = Mock()
    batch = await _generate(generation)
    assert batch["generation_lengths"].item() == 0
    generation._http_client.post.assert_not_awaited()
    key, columns = generation._sampler_store.put.call_args.args
    assert key == "turn"
    for field in SAMPLER_TOPK_FIELDS:
        assert columns[field].shape == (1, 0, 2)


@pytest.mark.asyncio
async def test_missing_sampled_token_fails_before_write(
    generation: SGLangGeneration,
) -> None:
    generation._sampler_store = Mock()
    generation._http_client.post.return_value["meta_info"][
        "output_token_logprobs"
    ].pop()
    with pytest.raises(ValueError, match="got 1, expected 2"):
        await _generate(generation)
    generation._sampler_store.put.assert_not_called()


@pytest.mark.parametrize(
    "rows, error",
    [
        ([], "got 0 rows, expected 1"),
        ([None], "row 0.*got 0 candidates, expected 2"),
        ([[[-0.4, 1, None]]], "row 0.*got 1 candidates, expected 2"),
        ([[[-0.4, 1, None], [-2.0, 1, None]]], "unique"),
        ([[[-0.4, 1, None], [-0.3, 2, None]]], "unit mass"),
        ([[[-0.4, 1, None], [None, 2, None]]], "Invalid"),
        ([[[-0.4, 1, None], [-2.0, -1, None]]], "Invalid"),
    ],
)
def test_invalid_candidate_rows(rows: list, error: str) -> None:
    with pytest.raises(ValueError, match=error):
        extract_sampler_topk(rows, num_generated=1, num_candidates=2)


@pytest.mark.asyncio
async def test_sglang_score_centering_drains_put_on_repeated_cancel(
    generation: SGLangGeneration,
) -> None:
    started, release, finished = threading.Event(), threading.Event(), threading.Event()

    def put(key, columns):
        started.set()
        assert release.wait(5)
        finished.set()

    generation._sampler_store = Mock()
    generation._sampler_store.put.side_effect = put
    turn = asyncio.create_task(_generate(generation))
    try:
        assert await asyncio.to_thread(started.wait, 5)
        turn.cancel()  # The generation deadline expires.
        await asyncio.sleep(0)
        turn.cancel()  # Another sibling times out while the write drains.
        done, _ = await asyncio.wait([turn], timeout=0.1)
        assert not done
    finally:
        release.set()
    with pytest.raises(asyncio.CancelledError):
        await turn
    assert finished.is_set()


def test_sampler_head_uses_serving_vocabulary() -> None:
    args = Mock()
    args.get_model_config.return_value.vocab_size = 12
    _check_sampler_head_size(args, 0)
    args.get_model_config.assert_not_called()
    _check_sampler_head_size(args, 12)
    with pytest.raises(ValueError, match=r"top_logprobs=13.*vocabulary size .*12"):
        _check_sampler_head_size(args, 13)


@pytest.mark.asyncio
async def test_stalled_sampler_put_exceeds_cancellation_deadline(
    generation: SGLangGeneration, monkeypatch: pytest.MonkeyPatch
) -> None:
    started, release = threading.Event(), threading.Event()

    def put(key, columns):
        started.set()
        assert release.wait(5)

    monkeypatch.setattr(tq_token_sink, "_STAGING_DRAIN_TIMEOUT_S", 0.02)
    generation._sampler_store = Mock()
    generation._sampler_store.put.side_effect = put
    turn = asyncio.create_task(_generate(generation))
    try:
        assert await asyncio.to_thread(started.wait, 5)
        turn.cancel()
        with pytest.raises(SamplerStagingTimeout, match="before TQ can reuse"):
            await asyncio.wait_for(asyncio.shield(turn), timeout=1)
    finally:
        release.set()


@pytest.mark.asyncio
async def test_failed_put_does_not_mask_cancellation(
    generation: SGLangGeneration,
) -> None:
    started, release = threading.Event(), threading.Event()

    def put(key, columns):
        started.set()
        assert release.wait(5)
        raise RuntimeError("late write failure")

    generation._sampler_store = Mock()
    generation._sampler_store.put.side_effect = put
    turn = asyncio.create_task(_generate(generation))
    try:
        assert await asyncio.to_thread(started.wait, 5)
        turn.cancel()
        await asyncio.sleep(0)
    finally:
        release.set()
    with pytest.raises(asyncio.CancelledError):
        await turn
