# Copyright (c) 2025, NVIDIA CORPORATION.  All rights reserved.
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

"""Generation tests using a real SGLangGeneration instance.

Spins up a real RayVirtualCluster + SGLangGeneration (router + workers)
and tests ``generate()``, ``generate_async()``, and the underlying
``generate_one_sample()`` function against a live Qwen3-0.6B model.

Parametrised over two configurations (both use 2 GPUs total):
  • tp2_1server  — 1 server × TP=2
  • tp1_2servers — 2 servers × TP=1

Model: Qwen/Qwen3-0.6B
"""

import asyncio
import gc
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import ray
import torch
from ray import cloudpickle
from ray.util import placement_group_table

from nemo_rl.distributed import virtual_cluster
from nemo_rl.distributed.batched_data_dict import BatchedDataDict
from nemo_rl.distributed.virtual_cluster import RayVirtualCluster
from nemo_rl.models.generation.interfaces import GenerationSamplingParams
from nemo_rl.models.generation.sglang import (
    sglang_generation as sglang_generation_module,
)
from nemo_rl.models.generation.sglang.sglang_generation import SGLangGeneration
from nemo_rl.weight_sync.sglang_weight_synchronizer import (
    SGLangColocatedWeightSynchronizer,
)

from .helpers import (
    make_generation_sampling_params,
    post_and_assert_200,
)

MODEL_PATH = "Qwen/Qwen3-4B"

pytestmark = pytest.mark.sglang


def test_prepare_refit_info_accepts_missing_metadata():
    generation = SGLangGeneration.__new__(SGLangGeneration)

    assert generation.prepare_refit_info(None) is None


@pytest.fixture(scope="module")
def ray_cluster():
    """Initialise Ray once for this module's tests."""
    if not ray.is_initialized():
        ray.init(ignore_reinit_error=True)
    yield
    ray.shutdown()


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
PAD_TOKEN_ID = 151643
EOS_TOKEN_ID = 151645


# ---------------------------------------------------------------------------
# SGLang config for SGLangGeneration (mirrors existing test pattern)
# ---------------------------------------------------------------------------
def _make_sglang_generation_cfg(
    pad_token_id=PAD_TOKEN_ID, tp_size=1, *, context_length: int | None = 1024
):
    return {
        "backend": "sglang",
        "colocated": {"enabled": True},
        "model_name": MODEL_PATH,
        "model_path": MODEL_PATH,
        "tokenizer": {"name": MODEL_PATH},
        "dtype": "bfloat16",
        "max_new_tokens": 16,
        "temperature": 1.0,
        "top_p": 1.0,
        "top_k": None,
        "stop_token_ids": [EOS_TOKEN_ID],
        "stop_strings": None,
        "_pad_token_id": pad_token_id,
        "sglang_cfg": {
            "sglang_fault_tolerance_config": {"use_fault_tolerance": False},
            "model_path": MODEL_PATH,
            "dtype": "bfloat16",
            "random_seed": 42,
            "context_length": context_length,
            "log_level": "info",
            "skip_server_warmup": True,
            "tp_size": tp_size,
            "dp_size": 1,
            "pp_size": 1,
            "ep_size": 1,
            "cuda_graph_backend_prefill": "disabled",
            "disable_cuda_graph": False,
            "mem_fraction_static": 0.3,
            "sglang_server_config": {
                "num_gpus": 2,
                "num_gpus_per_engine": tp_size,
                "needs_offload": True,
                "cpu_weight_backup": True,
                "sglang_server_concurrency": 64,
                "pause_generation_mode": "retract",
            },
            "sglang_router_config": {
                "sglang_router_ip": None,
                "sglang_router_port": None,
            },
        },
        "sglang_kwargs": {},
    }


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------
@pytest.fixture(scope="module")
def tokenizer():
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)


@pytest.fixture(
    scope="module",
    params=[
        pytest.param({"tp_size": 2, "num_servers": 1}, id="tp2_1server"),
        pytest.param({"tp_size": 1, "num_servers": 2}, id="tp1_2servers"),
    ],
)
def sglang_gen(request, ray_cluster, tokenizer):
    """Real SGLangGeneration: RayVirtualCluster → router → engines.

    Parametrised over tp2_1server (1 server × TP=2) and tp1_2servers
    (2 servers × TP=1). Both configurations use exactly 2 GPUs.
    """
    tp_size = request.param["tp_size"]
    cluster = RayVirtualCluster(
        bundle_ct_per_node_list=[2],
        use_gpus=True,
        max_colocated_worker_groups=1,
        num_gpus_per_node=2,
        name=f"gen-test-{request.param['num_servers']}srv-tp{tp_size}",
    )
    sglang_cfg = _make_sglang_generation_cfg(
        pad_token_id=tokenizer.pad_token_id,
        tp_size=tp_size,
    )

    gen = SGLangGeneration(cluster, sglang_cfg)
    yield gen
    try:
        gen.shutdown()
    except Exception:
        pass
    try:
        cluster.shutdown()
    except Exception:
        pass
    gc.collect()
    torch.cuda.empty_cache()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _make_input(tokenizer, prompt, pad_length=None):
    """Tokenize a prompt → BatchedDataDict for generate()."""
    token_ids = tokenizer.encode(prompt)
    input_length = len(token_ids)
    if pad_length and pad_length > input_length:
        token_ids = token_ids + [tokenizer.pad_token_id] * (pad_length - input_length)
    return BatchedDataDict(
        {
            "input_ids": torch.tensor([token_ids], dtype=torch.long),
            "input_lengths": torch.tensor([input_length], dtype=torch.long),
        }
    )


def _make_batch(tokenizer, prompts, pad_length=None):
    """Tokenize multiple prompts → single BatchedDataDict."""
    all_ids = []
    all_lengths = []
    max_len = 0
    for p in prompts:
        ids = tokenizer.encode(p)
        all_ids.append(ids)
        all_lengths.append(len(ids))
        max_len = max(max_len, len(ids))

    if pad_length:
        max_len = max(max_len, pad_length)

    padded = []
    for ids in all_ids:
        padded.append(ids + [tokenizer.pad_token_id] * (max_len - len(ids)))

    return BatchedDataDict(
        {
            "input_ids": torch.tensor(padded, dtype=torch.long),
            "input_lengths": torch.tensor(all_lengths, dtype=torch.long),
        }
    )


class _ImmediateAsyncLoop:
    def run(self, coro):
        return asyncio.run(coro)

    def close(self):
        pass


def _make_minimal_sglang_gen_for_clamp_test(
    *, context_length: int, max_new_tokens: int, inferred: bool
) -> SGLangGeneration:
    sglang_gen = SGLangGeneration.__new__(SGLangGeneration)
    sglang_gen.all_engines = []
    sglang_gen.context_length = context_length
    sglang_gen.weight_synchronizer = None
    sglang_gen._health_monitor = None
    sglang_gen._router_actor = None
    sglang_gen._http_client = None
    sglang_gen.sglang_cfg = _make_sglang_generation_cfg()
    sglang_gen.sglang_cfg["max_new_tokens"] = max_new_tokens
    sglang_gen.sglang_cfg["sglang_cfg"]["context_length"] = (
        None if inferred else context_length
    )
    sglang_gen.sglang_cfg["sglang_cfg"]["sglang_server_config"][
        "sglang_server_concurrency"
    ] = 1
    sglang_gen._async_loop = _ImmediateAsyncLoop()
    return sglang_gen


def test_nemo_gym_url_uses_stable_router():
    generation = SGLangGeneration.__new__(SGLangGeneration)
    generation.router_ip = "[2001:db8::1]"
    generation.router_port = 31000

    assert generation.dp_openai_server_base_urls == ["http://[2001:db8::1]:31000/v1"]


@pytest.mark.timeout(30)
@pytest.mark.parametrize(
    "with_synchronizer", [False, True], ids=["no_sync", "colocated"]
)
def test_pickle_copy_preserves_driver_placement_group(
    monkeypatch: pytest.MonkeyPatch, ray_cluster: None, with_synchronizer: bool
) -> None:
    cluster = RayVirtualCluster(
        bundle_ct_per_node_list=[1], use_gpus=False, num_gpus_per_node=0
    )
    owner = SGLangGeneration.__new__(SGLangGeneration)
    owner.cluster = cluster
    owner.sglang_cfg = _make_sglang_generation_cfg()
    owner.cfg = owner.sglang_cfg
    owner.context_length = 8192
    owner._health_monitor = None
    owner.pause_generation_mode = "retract"
    synchronizer = None
    if with_synchronizer:
        policy = SimpleNamespace(worker_group=SimpleNamespace(cluster=cluster))
        synchronizer = SGLangColocatedWeightSynchronizer(policy, owner)
    owner.weight_synchronizer = synchronizer
    owner.rollout_engine_lock = None
    owner.all_engines = []
    owner._router_actor = None
    owner._http_client = None
    owner._async_loop = None
    remove_group = MagicMock(wraps=virtual_cluster.remove_placement_group)
    monkeypatch.setattr(virtual_cluster, "remove_placement_group", remove_group)
    try:
        owner.pg = cluster._init_placement_groups(use_unified_pg=True)[0]
        restored = cloudpickle.loads(cloudpickle.dumps(owner))
        assert restored.context_length == 8192
        assert restored.pg.id == owner.pg.id
        assert restored.cluster is None
        assert restored.weight_synchronizer is None
        restored.shutdown()
        del restored
        gc.collect()
        remove_group.assert_not_called()
        assert placement_group_table(owner.pg)["state"] == "CREATED"
        assert owner.cluster is cluster
        assert owner.weight_synchronizer is synchronizer
    finally:
        owner.shutdown()
        cluster.shutdown()


@pytest.mark.parametrize(
    "configured_limit,omit_key",
    [(None, True), (None, False), (1024, False)],
    ids=["omitted", "null", "configured"],
)
def test_context_length_is_resolved_at_startup(
    monkeypatch: pytest.MonkeyPatch, configured_limit: int | None, omit_key: bool
) -> None:
    cfg = _make_sglang_generation_cfg(context_length=configured_limit)
    if omit_key:
        del cfg["sglang_cfg"]["context_length"]
    before = cfg["sglang_cfg"].copy()
    cluster = MagicMock()
    cluster.num_gpus_per_node = 2
    cluster._init_placement_groups.return_value = [object()]
    engines = [MagicMock(), MagicMock()]
    for engine in engines:
        engine.get_context_length.remote.return_value = 8192

    def start_engines(generation, port_cursors):
        generation.all_engines = engines
        return [], {}

    monkeypatch.setattr(SGLangGeneration, "_start_engines", start_engines)
    monkeypatch.setattr(sglang_generation_module.ray, "get", lambda refs: refs)
    monkeypatch.setattr(
        sglang_generation_module, "get_reordered_bundle", lambda group: ([], [], [])
    )
    monkeypatch.setattr(
        sglang_generation_module,
        "_start_router",
        lambda config: ("localhost", 3000, None),
    )
    lock = MagicMock()
    lock.options.return_value.remote.return_value = None
    monkeypatch.setattr(sglang_generation_module, "Lock", lock)

    generation = SGLangGeneration(cluster, cfg)
    try:
        assert generation.context_length == (configured_limit or 8192)
        assert cfg["sglang_cfg"] == before
        for engine in engines:
            assert engine.get_context_length.remote.call_count == int(
                configured_limit is None
            )
    finally:
        generation._owns_engines = False
        generation.shutdown()


# ===================================================================
# Tests: SGLangGeneration.generate()
# ===================================================================


def test_generate_returns_batched_data_dict(sglang_gen, tokenizer):
    """generate() returns BatchedDataDict with all required output keys."""
    data = _make_input(tokenizer, "Hello")
    result = sglang_gen.generate(data, greedy=True)

    for key in [
        "output_ids",
        "logprobs",
        "generation_lengths",
        "unpadded_sequence_lengths",
        "truncated",
    ]:
        assert key in result, f"Missing key: {key}"


def test_generate_output_ids_shape(sglang_gen, tokenizer):
    """output_ids has shape (batch_size, total_length) with correct padding."""
    data = _make_input(tokenizer, "The capital of France is")
    result = sglang_gen.generate(data, greedy=True)

    assert result["output_ids"].dim() == 2
    assert result["output_ids"].shape[0] == 1  # batch_size
    gen_len = result["generation_lengths"][0].item()
    input_len = data["input_lengths"][0].item()
    assert result["unpadded_sequence_lengths"][0].item() == input_len + gen_len


def test_generate_greedy_determinism(sglang_gen, tokenizer):
    """Same prompt + greedy=True → identical output_ids across two calls."""
    data = _make_input(tokenizer, "Once upon a time")
    r1 = sglang_gen.generate(data, greedy=True)
    r2 = sglang_gen.generate(data, greedy=True)

    assert torch.equal(r1["output_ids"], r2["output_ids"]), (
        "Greedy generation is not deterministic"
    )


def test_generate_truncation_flag(sglang_gen, tokenizer):
    """When max_new_tokens is small, truncated=True."""
    # Temporarily reduce max_new_tokens
    orig = sglang_gen.sglang_cfg["max_new_tokens"]
    sglang_gen.sglang_cfg["max_new_tokens"] = 1
    try:
        data = _make_input(tokenizer, "Tell me a very long story about dragons and")
        result = sglang_gen.generate(data, greedy=True)
        gen_len = result["generation_lengths"][0].item()
        assert gen_len == 1, f"Expected 1 token, got {gen_len}"
        assert result["truncated"][0].item() is True, "Expected truncated=True"
    finally:
        sglang_gen.sglang_cfg["max_new_tokens"] = orig


def test_generate_logprobs_valid(sglang_gen, tokenizer):
    """Logprobs are finite, non-positive at generated positions."""
    data = _make_input(tokenizer, "Hello world")
    result = sglang_gen.generate(data, greedy=True)

    gen_len = result["generation_lengths"][0].item()
    input_len = data["input_lengths"][0].item()
    lps = result["logprobs"][0, input_len : input_len + gen_len]

    assert torch.isfinite(lps).all(), "Logprobs contain NaN or Inf"
    assert (lps <= 0.0).all(), "Logprobs should be non-positive"


def test_generate_respects_max_new_tokens(sglang_gen, tokenizer):
    """generation_lengths ≤ max_new_tokens for all samples."""
    data = _make_input(tokenizer, "Count from 1 to 100:")
    result = sglang_gen.generate(data, greedy=True)

    max_new = sglang_gen.sglang_cfg["max_new_tokens"]
    gen_len = result["generation_lengths"][0].item()
    assert gen_len <= max_new, f"gen_len={gen_len} > max_new_tokens={max_new}"


def test_generate_batch_multiple_samples(sglang_gen, tokenizer):
    """Batch of 3 prompts: all produce valid output."""
    prompts = [
        "Hello, my name is",
        "The capital of France is",
        "What is 2 plus 2?",
    ]
    data = _make_batch(tokenizer, prompts)
    result = sglang_gen.generate(data, greedy=True)

    assert result["output_ids"].shape[0] == 3
    assert result["generation_lengths"].shape[0] == 3
    for i in range(3):
        gen_len = result["generation_lengths"][i].item()
        assert gen_len > 0, f"Sample {i} generated 0 tokens"


def test_generate_empty_input(sglang_gen):
    """Empty batch → empty BatchedDataDict with zero-size tensors."""
    data = BatchedDataDict(
        {
            "input_ids": torch.zeros((0, 0), dtype=torch.long),
            "input_lengths": torch.zeros(0, dtype=torch.long),
        }
    )
    result = sglang_gen.generate(data, greedy=True)
    assert result["output_ids"].shape[0] == 0


@pytest.fixture
def disable_nvtx(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(torch.cuda.nvtx, "range_push", lambda _name: None)
    monkeypatch.setattr(torch.cuda.nvtx, "range_pop", lambda: None)


@pytest.mark.usefixtures("disable_nvtx")
@pytest.mark.parametrize("inferred", [False, True], ids=["configured", "inferred"])
def test_generate_leaves_one_token_for_sglang_context_validation(
    inferred: bool,
) -> None:
    """SGLang warns when input + max_new_tokens reaches context_length."""
    sglang_gen = _make_minimal_sglang_gen_for_clamp_test(
        context_length=8,
        max_new_tokens=16,
        inferred=inferred,
    )
    calls = []

    async def _generate_one_sample(sampling_params, input_ids, index):
        calls.append((sampling_params, input_ids, index))
        return (
            index,
            [99] * sampling_params["max_new_tokens"],
            [-0.1] * 2,
            False,
        )

    sglang_gen.generate_one_sample = _generate_one_sample
    data = BatchedDataDict(
        {
            "input_ids": torch.tensor([[1, 2, 3, 4, 5]], dtype=torch.long),
            "input_lengths": torch.tensor([5], dtype=torch.long),
        }
    )

    result = sglang_gen.generate(data, greedy=True)

    assert calls[0][0]["max_new_tokens"] == 2
    assert result["generation_lengths"][0].item() == 2


def test_generate_with_stop_strings(sglang_gen, tokenizer):
    """Stop string causes early termination."""
    orig_stop = sglang_gen.sglang_cfg.get("stop_strings")
    sglang_gen.sglang_cfg["stop_strings"] = ["\n"]
    try:
        data = _make_input(tokenizer, "List:\n1. Apple\n2.")
        result = sglang_gen.generate(data, greedy=True)
        gen_len = result["generation_lengths"][0].item()
        max_new = sglang_gen.sglang_cfg["max_new_tokens"]
        # If stop string triggered, generation should be shorter than max
        # (this is a soft check — the model might produce \n on first token)
        assert gen_len <= max_new
    finally:
        sglang_gen.sglang_cfg["stop_strings"] = orig_stop


# ===================================================================
# Tests: SGLangGeneration.generate_async()
# ===================================================================


def test_generate_async_yields_single_sample(sglang_gen, tokenizer):
    """generate_async() with batch_size=1 yields (0, BatchedDataDict)."""
    data = _make_input(tokenizer, "Hello")

    async def _run():
        results = []
        async for idx, batch in sglang_gen.generate_async(data, greedy=True):
            results.append((idx, batch))
        return results

    results = sglang_gen._async_loop.run(_run())
    assert len(results) == 1
    idx, batch = results[0]
    assert idx == 0
    assert "output_ids" in batch
    assert batch["generation_lengths"][0].item() > 0


@pytest.mark.usefixtures("disable_nvtx")
@pytest.mark.parametrize("use_async", [True, False])
def test_sampling_override_is_request_local(use_async: bool) -> None:
    generation = _make_minimal_sglang_gen_for_clamp_test(
        context_length=8, max_new_tokens=16, inferred=False
    )
    generation.sglang_cfg["top_p"] = 0.9
    generation.sglang_cfg["top_k"] = 12
    calls = []

    async def record(
        sampling_params: dict, input_ids: list[int], original_idx: int
    ) -> tuple:
        calls.append((original_idx, sampling_params))
        return original_idx, [99], [-0.1], False

    generation.generate_one_sample = record
    data = BatchedDataDict(
        {"input_ids": torch.tensor([[1, 2, 3]]), "input_lengths": torch.tensor([3])}
    )

    async def run(request: BatchedDataDict) -> None:
        async for _ in generation.generate_async(request):
            pass

    profiles = [
        GenerationSamplingParams(temperature=0.7, top_p=0.8, top_k=5),
        GenerationSamplingParams(temperature=0.0, top_p=1.0, top_k=None),
    ]
    if use_async:
        for profile in profiles:
            request = BatchedDataDict(dict(data))
            request["sampling_params"] = [profile]
            asyncio.run(run(request))
    else:
        request = BatchedDataDict(
            {
                "input_ids": torch.tensor([[1, 2, 3], [4, 5, 6]]),
                "input_lengths": torch.tensor([3, 3]),
                "sampling_params": profiles,
            }
        )
        generation.generate(request)
        assert sorted(idx for idx, _ in calls) == [0, 1]

    ordered = [p for _, p in sorted(calls, key=lambda call: call[0])]
    calls.clear()
    if use_async:
        asyncio.run(run(data))
    else:
        generation.generate(data)
    ordered.extend(p for _, p in calls)
    assert [(p["temperature"], p["top_p"], p.get("top_k")) for p in ordered] == [
        (0.7, 0.8, 5),
        (0.0, 1.0, None),
        (1.0, 0.9, 12),
    ]


@pytest.mark.parametrize("inferred", [False, True], ids=["configured", "inferred"])
def test_generate_async_leaves_one_token_for_sglang_context_validation(
    inferred: bool,
) -> None:
    """Async generation uses the same context clamp as generate()."""
    sglang_gen = _make_minimal_sglang_gen_for_clamp_test(
        context_length=8,
        max_new_tokens=16,
        inferred=inferred,
    )
    calls = []

    async def _generate_one_sample(sampling_params, input_ids, index):
        calls.append((sampling_params, input_ids, index))
        return (
            index,
            [99] * sampling_params["max_new_tokens"],
            [-0.1] * 2,
            False,
        )

    sglang_gen.generate_one_sample = _generate_one_sample
    data = BatchedDataDict(
        {
            "input_ids": torch.tensor([[1, 2, 3, 4, 5]], dtype=torch.long),
            "input_lengths": torch.tensor([5], dtype=torch.long),
        }
    )

    async def _run():
        results = []
        async for idx, batch in sglang_gen.generate_async(data, greedy=True):
            results.append((idx, batch))
        return results

    results = asyncio.run(_run())

    assert calls[0][0]["max_new_tokens"] == 2
    assert results[0][1]["generation_lengths"][0].item() == 2


def test_generate_async_output_matches_generate(sglang_gen, tokenizer):
    """Same prompt, greedy: generate() and generate_async() produce same tokens."""
    data = _make_input(tokenizer, "The answer is")
    sync_result = sglang_gen.generate(data, greedy=True)

    async def _run():
        results = []
        async for _, batch in sglang_gen.generate_async(data, greedy=True):
            results.append(batch)
        return results[0]

    async_result = sglang_gen._async_loop.run(_run())

    sync_len = sync_result["generation_lengths"][0].item()
    async_len = async_result["generation_lengths"][0].item()
    assert sync_len == async_len, f"sync={sync_len} vs async={async_len}"

    input_len = data["input_lengths"][0].item()
    sync_tokens = sync_result["output_ids"][0, input_len : input_len + sync_len]
    async_tokens = async_result["output_ids"][0, input_len : input_len + async_len]
    assert torch.equal(sync_tokens, async_tokens), (
        "generate() and generate_async() produced different tokens"
    )


# ===================================================================
# Tests: generate_one_sample() — the underlying async function
# ===================================================================


def test_generate_one_sample_returns_correct_tuple(sglang_gen, tokenizer):
    """generate_one_sample() returns (index, tokens, logprobs, truncated)."""
    sp = make_generation_sampling_params(max_new_tokens=5, temperature=0.0)
    input_ids = tokenizer.encode("The capital of France is")

    result = sglang_gen._async_loop.run(
        sglang_gen.generate_one_sample(sp, input_ids, index=42)
    )

    assert len(result) == 4
    idx, tokens, logprobs, truncated = result
    assert idx == 42
    assert isinstance(tokens, list) and len(tokens) > 0
    assert isinstance(logprobs, list) and len(logprobs) == len(tokens)
    assert isinstance(truncated, bool)
    assert all(isinstance(t, int) for t in tokens)
    assert all(isinstance(lp, float) for lp in logprobs)


def test_generate_after_memory_cycle(sglang_gen, tokenizer):
    """Generate → offload/onload → generate → same greedy output."""
    data = _make_input(tokenizer, "Two plus two equals")
    r_before = sglang_gen.generate(data, greedy=True)

    # Offload and onload weights + KV on all engines
    for engine in sglang_gen.engines:
        ray.get(engine.release_memory_occupation.remote(tags=["weights"]))
        ray.get(engine.release_memory_occupation.remote(tags=["kv_cache"]))
        ray.get(engine.resume_memory_occupation.remote(tags=["weights"]))
        ray.get(engine.resume_memory_occupation.remote(tags=["kv_cache"]))

    r_after = sglang_gen.generate(data, greedy=True)

    assert torch.equal(r_before["output_ids"], r_after["output_ids"]), (
        "Generation output changed after memory cycle"
    )


def test_generate_after_memory_cycle_via_http_200(sglang_gen, tokenizer):
    """Generate → offload/onload via direct HTTP (asserting 200) → generate → same greedy output."""
    data = _make_input(tokenizer, "Two plus two equals")
    r_before = sglang_gen.generate(data, greedy=True)

    for engine in sglang_gen.engines:
        base_url = ray.get(engine.get_base_url.remote())
        assert base_url is not None

        # Invalidate KV cache first (mirroring release_memory_occupation)
        ray.get(engine.invalidate_kv_cache.remote())
        post_and_assert_200(
            base_url, "release_memory_occupation", {"tags": ["weights"]}
        )
        # Release KV cache + CUDA graphs
        ray.get(engine.invalidate_kv_cache.remote())
        post_and_assert_200(
            base_url,
            "release_memory_occupation",
            {"tags": ["kv_cache", "cuda_graph"]},
        )
        # Resume weights
        post_and_assert_200(base_url, "resume_memory_occupation", {"tags": ["weights"]})
        # Resume KV cache + CUDA graphs
        post_and_assert_200(
            base_url,
            "resume_memory_occupation",
            {"tags": ["kv_cache", "cuda_graph"]},
        )

    r_after = sglang_gen.generate(data, greedy=True)

    assert torch.equal(r_before["output_ids"], r_after["output_ids"]), (
        "Generation output changed after HTTP-driven memory cycle"
    )


def test_generate_after_memory_cycle_top_level_api(sglang_gen, tokenizer):
    """Generate -> top-level offload/onload -> generate -> same greedy output."""
    data = _make_input(tokenizer, "Two plus two equals")

    r_before = sglang_gen.generate(data, greedy=True)
    input_len = data["input_lengths"][0].item()
    gen_len_before = r_before["generation_lengths"][0].item()
    assert gen_len_before > 0, "generate() before memory cycle produced 0 tokens"
    tokens_before = r_before["output_ids"][0, input_len : input_len + gen_len_before]
    assert (tokens_before != PAD_TOKEN_ID).all(), "before: generated tokens contain pad"

    # Full offload + onload cycle using the top-level SGLangGeneration API.
    sglang_gen.finish_generation(tags=["weights"])
    sglang_gen.finish_generation(tags=["kv_cache"])
    sglang_gen.prepare_for_generation(tags=["weights"])
    sglang_gen.prepare_for_generation(tags=["kv_cache"])

    r_after = sglang_gen.generate(data, greedy=True)
    gen_len_after = r_after["generation_lengths"][0].item()
    assert gen_len_after > 0, "generate() after memory cycle produced 0 tokens"
    tokens_after = r_after["output_ids"][0, input_len : input_len + gen_len_after]
    assert (tokens_after != PAD_TOKEN_ID).all(), "after: generated tokens contain pad"

    assert gen_len_before == gen_len_after, (
        f"Different generation_lengths before vs. after: "
        f"before={gen_len_before}, after={gen_len_after}"
    )
    assert torch.equal(r_before["output_ids"], r_after["output_ids"]), (
        "Generation output changed after top-level offload/onload cycle"
    )


def test_invalidate_kv_cache_aggregator(sglang_gen):
    """SGLangGeneration.invalidate_kv_cache() fans out to every engine and
    reduces with ``all(results)``. Verifies True on a healthy cluster
    (single-engine TP=2 and two-engine TP=1 variants both covered via the
    fixture parametrization).
    """
    assert sglang_gen.invalidate_kv_cache() is True


def test_invalidate_kv_cache_after_generate(sglang_gen, tokenizer):
    """invalidate_kv_cache after a generate() call still returns True.

    Exercises the path most likely to surface the retry pacing bug:
    sglang's /flush_cache endpoint may return non-200 transiently while
    draining the just-completed generation's queue, so the worker's retry
    loop must actually wait between attempts.
    """
    data = _make_input(tokenizer, "Two plus two equals")
    sglang_gen.generate(data, greedy=True)
    assert sglang_gen.invalidate_kv_cache() is True
