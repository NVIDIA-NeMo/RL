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

"""Native workers must not assemble a trace from a different vLLM prompt."""

import asyncio
from types import SimpleNamespace

import pytest
import torch

from nemo_rl.distributed.batched_data_dict import BatchedDataDict
from nemo_rl.models.generation.vllm.utils import validate_rollout_prompt

PLACEHOLDER = "<|media|>"
PLACEHOLDER_ID = 7


@pytest.mark.parametrize("actual", [None, [41], [41, 42, 43], [41, 99]])
def test_returned_prompt_mismatch_is_rejected(actual):
    with pytest.raises(ValueError, match="processed prompt differs"):
        validate_rollout_prompt([41, 42], actual)


def test_returned_prompt_exact_match_and_empty_prompt():
    validate_rollout_prompt([41, 42], [41, 42])
    validate_rollout_prompt([], [])


@pytest.mark.parametrize("expanded_length", [1, 2, 35, 2048])
def test_single_placeholder_expansion_is_accepted(expanded_length):
    validate_rollout_prompt(
        [41, PLACEHOLDER_ID, 42],
        [41] + [PLACEHOLDER_ID] * expanded_length + [42],
        expanded_placeholder_token_id=PLACEHOLDER_ID,
    )


@pytest.mark.parametrize(
    "actual",
    [
        None,
        [41, 42],
        [99, 41, 7, 7, 42],
        [99, 7, 7, 42],
        [41, 7, 7, 99],
        [41, 7, 99, 7, 42],
        [41, 8, 8, 42],
        [41, 7, 7, 42, 99],
    ],
)
def test_expansion_never_hides_text_or_position_changes(actual):
    with pytest.raises(ValueError, match="processed prompt differs"):
        validate_rollout_prompt(
            [41, PLACEHOLDER_ID, 42],
            actual,
            expanded_placeholder_token_id=PLACEHOLDER_ID,
        )


def test_expansion_requires_explicit_single_placeholder():
    with pytest.raises(ValueError, match="processed prompt differs"):
        validate_rollout_prompt([41, 7, 42], [41, 7, 7, 42])
    with pytest.raises(ValueError, match="processed prompt differs"):
        validate_rollout_prompt(
            [41, 7, 42, 7], [41, 7, 7, 42, 7], expanded_placeholder_token_id=7
        )


def _worker(async_engine, response, *, vllm_cfg=None, tokenizer=None):
    """Return a real native worker whose engine replies ``response``, and its submitted prompts.

    Only the engine and sampler are replaced: no GPUs or weights are needed to
    exercise request conversion and trace construction.
    """
    from nemo_rl.models.generation.vllm.vllm_worker import VllmGenerationWorkerImpl
    from nemo_rl.models.generation.vllm.vllm_worker_async import (
        VllmAsyncGenerationWorkerImpl,
    )

    submitted = []

    def generate(prompts, sampling_params, **kwargs):
        submitted.extend(prompts)
        return [response]

    async def generate_async(*, prompt, **kwargs):
        submitted.append(prompt)
        yield response

    worker_type = (
        VllmAsyncGenerationWorkerImpl if async_engine else VllmGenerationWorkerImpl
    )
    worker = worker_type.__new__(worker_type)
    worker.routed_experts_dtype = torch.int32
    # Mirror BaseVllmGenerationWorker._init_config(), which this lightweight
    # __new__-based fixture intentionally bypasses.
    worker._native_lora_request = None
    worker.cfg = {
        "_pad_token_id": 0,
        "max_new_tokens": 2,
        "vllm_cfg": {
            "async_engine": async_engine,
            "max_model_len": 128,
            **(vllm_cfg or {}),
        },
    }
    worker._build_sampling_params = lambda **kwargs: None
    tokenizer = tokenizer or SimpleNamespace(bos_token=None)
    worker.llm = SimpleNamespace(
        generate=generate_async if async_engine else generate,
        renderer=SimpleNamespace(get_tokenizer=lambda: tokenizer),
        llm_engine=SimpleNamespace(model_config=SimpleNamespace(max_model_len=128)),
    )
    return worker, submitted


def _generate(worker, batch, async_engine):
    async def collect():
        return [result async for _, result in worker.generate_async(batch)]

    return asyncio.run(collect())[0] if async_engine else worker.generate(batch)


@pytest.mark.parametrize("async_engine", [False, True])
@pytest.mark.parametrize("mismatch", [False, True])
def test_workers_validate_returned_prompt_before_rebuilding_trace(
    async_engine, mismatch, monkeypatch
):
    # Profiling annotations are the only CUDA calls in these adapter methods.
    monkeypatch.setattr(torch.cuda.nvtx, "range_push", lambda _name: None)
    monkeypatch.setattr(torch.cuda.nvtx, "range_pop", lambda: None)

    ids = [41, 3, 7, 7, 9, 42]
    batch = BatchedDataDict(
        input_ids=torch.tensor([ids + [0, 0]]),
        input_lengths=torch.tensor([len(ids)]),
        vllm_content=["text <image> question"],
        vllm_multi_modal_data=[{"image": "image"}],
    )
    completion = SimpleNamespace(
        token_ids=[101, 102], logprobs=None, finish_reason="stop"
    )
    response = SimpleNamespace(
        prompt_token_ids=ids + [999] if mismatch else ids.copy(), outputs=[completion]
    )
    worker, submitted = _worker(async_engine, response)

    if mismatch:
        with pytest.raises(ValueError, match="processed prompt differs"):
            _generate(worker, batch, async_engine)
    else:
        result = _generate(worker, batch, async_engine)
        assert result["output_ids"][0, : len(ids) + 2].tolist() == ids + [101, 102]
        assert result["generation_lengths"].tolist() == [2]
    assert submitted[0] == {
        "prompt": "text <image> question",
        "multi_modal_data": {"image": "image"},
    }
    assert batch["input_ids"][0, : len(ids)].tolist() == ids


@pytest.mark.parametrize("async_engine", [False, True])
@pytest.mark.parametrize("declare_placeholder", [False, True])
@pytest.mark.parametrize("change_text", [False, True])
def test_workers_keep_compact_response_and_logprob_positions(
    monkeypatch, async_engine, declare_placeholder, change_text
):
    monkeypatch.setattr(torch.cuda.nvtx, "range_push", lambda _name: None)
    monkeypatch.setattr(torch.cuda.nvtx, "range_pop", lambda: None)
    batch = BatchedDataDict(
        input_ids=torch.tensor([[41, PLACEHOLDER_ID, 42, 0, 0]]),
        input_lengths=torch.tensor([3]),
        vllm_content=[f"instruction {PLACEHOLDER}"],
        vllm_multi_modal_data=[{"audio": object()}],
    )
    completion = SimpleNamespace(
        token_ids=[101, 102],
        logprobs=[
            {101: SimpleNamespace(logprob=-0.25)},
            {102: SimpleNamespace(logprob=-0.5)},
        ],
        finish_reason="stop",
    )
    response = SimpleNamespace(
        prompt_token_ids=[99 if change_text else 41] + [PLACEHOLDER_ID] * 35 + [42],
        outputs=[completion],
    )
    worker, _ = _worker(
        async_engine,
        response,
        vllm_cfg=(
            {"expanded_placeholder_token": PLACEHOLDER} if declare_placeholder else {}
        ),
        tokenizer=SimpleNamespace(
            bos_token=None, get_vocab=lambda: {PLACEHOLDER: PLACEHOLDER_ID}
        ),
    )
    if not declare_placeholder or change_text:
        with pytest.raises(ValueError, match="processed prompt differs"):
            _generate(worker, batch, async_engine)
        return
    result = _generate(worker, batch, async_engine)
    assert result["output_ids"][0, :5].tolist() == [41, 7, 42, 101, 102]
    assert result["logprobs"][0, :5].tolist() == [0, 0, 0, -0.25, -0.5]
    assert result["generation_lengths"].tolist() == [2]
    assert result["unpadded_sequence_lengths"].tolist() == [5]


def test_unknown_placeholder_token_is_rejected():
    worker, _ = _worker(
        False,
        response=None,
        vllm_cfg={"expanded_placeholder_token": "<|missing|>"},
        tokenizer=SimpleNamespace(bos_token=None, get_vocab=lambda: {}),
    )
    with pytest.raises(ValueError, match="expanded_placeholder_token"):
        worker._expanded_placeholder_token_id


@pytest.fixture
def bos_tokenizer():
    from tokenizers import Tokenizer, models, pre_tokenizers, processors
    from transformers import PreTrainedTokenizerFast

    backend = Tokenizer(
        models.WordLevel(
            {
                "<pad>": 0,
                "<bos>": 1,
                "<image>": 2,
                "question": 3,
                "answer": 4,
                "<unk>": 5,
            },
            unk_token="<unk>",
        )
    )
    backend.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    backend.post_processor = processors.TemplateProcessing(
        single="<bos> $A", special_tokens=[("<bos>", 1)]
    )
    return PreTrainedTokenizerFast(
        tokenizer_object=backend,
        bos_token="<bos>",
        pad_token="<pad>",
        unk_token="<unk>",
        additional_special_tokens=["<image>"],
    )


def test_bos_preparation_preserves_media_and_existing_token_inputs(bos_tokenizer):
    from nemo_rl.models.generation.vllm.vllm_worker import BaseVllmGenerationWorker

    worker = BaseVllmGenerationWorker.__new__(BaseVllmGenerationWorker)
    worker.llm = SimpleNamespace(
        renderer=SimpleNamespace(get_tokenizer=lambda: bos_tokenizer)
    )
    media = {"image": object()}
    prompt = {"prompt": "<bos> <image> question", "multi_modal_data": media}
    prepared = worker._tokenize_prompt_with_bos(prompt)
    assert bos_tokenizer.encode(prompt["prompt"]) == [1, 1, 2, 3]
    assert prepared["prompt_token_ids"] == [1, 2, 3]
    assert prepared["prompt"] == prompt["prompt"]
    assert prepared["multi_modal_data"] is media
    assert "prompt_token_ids" not in prompt
    assert worker._tokenize_prompt_with_bos("<bos> question") == {
        "prompt": "<bos> question",
        "prompt_token_ids": [1, 3],
    }
    assert worker._tokenize_prompt_with_bos("question") == "question"
    bos_tokenizer.bos_token = None
    assert worker._tokenize_prompt_with_bos(prompt) is prompt

    # Pretokenized and embedding inputs must not require a tokenizer at all.
    del worker.llm
    for existing in [
        {"prompt": "<bos> question", "prompt_token_ids": [1, 3]},
        {"prompt_token_ids": []},
        {"prompt_embeds": torch.zeros(1, 4)},
    ]:
        assert worker._tokenize_prompt_with_bos(existing) is existing


@pytest.mark.parametrize("async_engine", [False, True])
@pytest.mark.parametrize("evaluation", [False, True])
def test_workers_handle_mixed_bos_prompts(
    bos_tokenizer, monkeypatch, async_engine, evaluation
):
    from nemo_rl.models.generation.vllm.vllm_worker import VllmGenerationWorkerImpl
    from nemo_rl.models.generation.vllm.vllm_worker_async import (
        VllmAsyncGenerationWorkerImpl,
    )

    monkeypatch.setattr(torch.cuda.nvtx, "range_push", lambda _name: None)
    monkeypatch.setattr(torch.cuda.nvtx, "range_pop", lambda: None)
    media = {"image": object()}
    raw = ["<bos> <image> question", "<image> question", None]
    expected = [[1, 2, 2, 2, 3], [1, 2, 2, 2, 3], [1, 3]]
    submitted = []

    def respond(prompt):
        submitted.append(prompt)
        if "prompt_token_ids" in prompt:
            ids = prompt["prompt_token_ids"].copy()
        else:
            ids = bos_tokenizer.encode(prompt["prompt"])
        if prompt.get("multi_modal_data"):
            # Model only the image expansion boundary; text tokenization is real.
            assert ids.count(2) == 1
            ids = [
                part for token in ids for part in ([2, 2, 2] if token == 2 else [token])
            ]
        return SimpleNamespace(
            prompt_token_ids=ids,
            outputs=[
                SimpleNamespace(
                    token_ids=[4], logprobs=None, finish_reason="stop", text=str(ids)
                )
            ],
        )

    def generate(prompts, sampling_params, **kwargs):
        return [respond(prompt) for prompt in prompts]

    async def generate_async(*, prompt, **kwargs):
        yield respond(prompt)

    worker_type = (
        VllmAsyncGenerationWorkerImpl if async_engine else VllmGenerationWorkerImpl
    )
    worker = worker_type.__new__(worker_type)
    worker.routed_experts_dtype = torch.int32
    # Mirror BaseVllmGenerationWorker._init_config(), which this lightweight
    # __new__-based fixture intentionally bypasses.
    worker._native_lora_request = None
    worker.cfg = {
        "_pad_token_id": 0,
        "max_new_tokens": 1,
        "temperature": 1.0,
        "top_p": 1.0,
        "top_k": None,
        "stop_token_ids": [],
        "vllm_cfg": {"async_engine": async_engine, "max_model_len": 128},
    }
    worker._build_sampling_params = lambda **kwargs: None
    worker.SamplingParams = lambda **kwargs: None
    worker.llm = SimpleNamespace(
        generate=generate_async if async_engine else generate,
        renderer=SimpleNamespace(get_tokenizer=lambda: bos_tokenizer),
        llm_engine=SimpleNamespace(model_config=SimpleNamespace(max_model_len=128)),
    )
    batch = BatchedDataDict(
        input_ids=torch.tensor([row + [0] * (5 - len(row)) for row in expected]),
        input_lengths=torch.tensor([len(row) for row in expected]),
        vllm_content=raw,
        vllm_multi_modal_data=[media, media, {}],
    )
    if evaluation:
        batch = BatchedDataDict(
            prompts=[
                {"prompt": raw[0], "multi_modal_data": media},
                {"prompt": raw[1], "multi_modal_data": media},
                {"prompt_token_ids": expected[2]},
            ]
        )

    async def run_async():
        if evaluation:
            rows = {i: result async for i, result in worker.generate_text_async(batch)}
            return [rows[i] for i in range(3)]
        return [
            result
            for i in range(3)
            async for _, result in worker.generate_async(
                batch.select_indices(torch.tensor([i]))
            )
        ]

    if async_engine:
        results = asyncio.run(run_async())
    else:
        output = worker.generate_text(batch) if evaluation else worker.generate(batch)
        results = [output.select_indices(torch.tensor([i])) for i in range(3)]
    for result, ids in zip(results, expected):
        if evaluation:
            assert result["texts"] == [str(ids)]
        else:
            assert result["output_ids"][0, : len(ids) + 1].tolist() == ids + [4]
    assert submitted[0]["prompt_token_ids"] == [1, 2, 3]
    assert "prompt_token_ids" not in submitted[1]
    assert submitted[2]["prompt_token_ids"] == expected[2]
