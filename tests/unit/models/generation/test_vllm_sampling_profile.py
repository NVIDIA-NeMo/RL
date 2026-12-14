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
"""A per-request sampling profile on the vLLM workers (e.g. validation sampling)."""

import asyncio

import pytest
import torch

from nemo_rl.distributed.batched_data_dict import BatchedDataDict
from nemo_rl.models.generation.interfaces import GenerationSamplingParams

VAL_PROFILE = GenerationSamplingParams(temperature=0.6, top_p=0.95, top_k=20)


class _StopBeforeGeneration(Exception):
    pass


def _worker(worker_cls, vllm_cfg=None):
    worker = worker_cls.__new__(worker_cls)
    worker.cfg = {
        "temperature": 1.0,
        "top_p": 1.0,
        "top_k": None,
        "max_new_tokens": 16,
        "stop_token_ids": None,
        "_pad_token_id": 0,
        "vllm_cfg": vllm_cfg or {},
    }
    # Stand-in for vllm.SamplingParams: the keyword arguments it was built from.
    worker.SamplingParams = lambda **kwargs: kwargs
    return worker


def _sync_worker():
    from nemo_rl.models.generation.vllm.vllm_worker import VllmGenerationWorkerImpl

    return _worker(VllmGenerationWorkerImpl, {"max_model_len": 100})


def _profile(vllm_sampling_params):
    return tuple(vllm_sampling_params[key] for key in ("temperature", "top_p", "top_k"))


def test_configured_profile_is_the_default():
    params = _sync_worker()._build_sampling_params(greedy=False, stop_strings=None)
    assert _profile(params) == (1.0, 1.0, -1)


def test_per_request_profile_replaces_the_configured_one_for_that_request_only():
    worker = _sync_worker()
    cfg_before = dict(worker.cfg)

    params = worker._build_sampling_params(
        greedy=False, stop_strings=None, sampling_params=VAL_PROFILE
    )

    assert _profile(params) == (0.6, 0.95, 20)
    assert worker.cfg == cfg_before
    assert _profile(worker._build_sampling_params(greedy=False, stop_strings=None)) == (
        1.0,
        1.0,
        -1,
    )


def test_greedy_overrides_temperature_and_top_k_of_a_per_request_profile():
    params = _sync_worker()._build_sampling_params(
        greedy=True, stop_strings=None, sampling_params=VAL_PROFILE
    )
    assert _profile(params) == (0.0, 0.95, 1)


def _capture_build_calls(worker):
    """Record what generate hands to _build_sampling_params, then stop."""
    worker.build_calls = []

    def build_sampling_params(**kwargs):
        worker.build_calls.append(kwargs)
        raise _StopBeforeGeneration

    worker._build_sampling_params = build_sampling_params


def test_sync_worker_generate_forwards_the_profile_of_each_row():
    worker = _sync_worker()
    worker.llm = object()
    _capture_build_calls(worker)
    batch = BatchedDataDict(
        input_ids=torch.ones((1, 5), dtype=torch.long),
        input_lengths=torch.tensor([5]),
        sampling_params=[VAL_PROFILE],
    )

    with pytest.raises(_StopBeforeGeneration):
        worker.generate(batch)

    assert worker.build_calls[0]["sampling_params"] is VAL_PROFILE
    assert worker.build_calls[0]["max_new_tokens"] == 16


def test_async_worker_generate_forwards_the_profile():
    from nemo_rl.models.generation.vllm.vllm_worker_async import (
        VllmAsyncGenerationWorkerImpl,
    )

    worker = _worker(
        VllmAsyncGenerationWorkerImpl, {"max_model_len": 100, "async_engine": True}
    )
    _capture_build_calls(worker)
    batch = BatchedDataDict(
        input_ids=torch.ones((1, 5), dtype=torch.long),
        input_lengths=torch.tensor([5]),
        sampling_params=[VAL_PROFILE],
    )

    async def consume():
        async for _ in worker.generate_async(batch):
            pass

    with pytest.raises(_StopBeforeGeneration):
        asyncio.run(consume())

    assert worker.build_calls[0]["sampling_params"] is VAL_PROFILE
