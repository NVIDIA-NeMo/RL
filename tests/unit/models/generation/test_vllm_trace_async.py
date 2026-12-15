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
"""TRACE rows on the async vLLM worker: trace_sync batching and the route carrier."""

import asyncio
import os
import threading

import numpy as np
import pytest
import torch

from nemo_rl.models.generation.vllm.quantization.trace_async import (
    AsyncTraceCollector,
    append_trace_rows,
)


class _FakeEngine:
    """Records trace_sync calls; returns one array per collected request."""

    def __init__(self, ranks: int = 1, fail: bool = False):
        self.calls: list[tuple[list, list, list]] = []
        self.gate = asyncio.Event()
        self.ranks = ranks
        self.fail = fail

    async def rpc(self, collect, register, release):
        self.calls.append((collect, register, release))
        await self.gate.wait()
        if self.fail:
            return [None] * self.ranks
        rows = [
            np.full((len(p) + len(t) - 1, 2, 4), len(p), np.uint8)
            for _, p, t in collect
        ]
        return [rows] + [None] * (self.ranks - 1)


async def _spin():
    for _ in range(5):
        await asyncio.sleep(0)


def test_finished_requests_batch_into_one_rpc():
    async def main():
        eng = _FakeEngine(ranks=2)
        trace = AsyncTraceCollector(eng.rpc)
        trace.register("a", [1, 2, 3])
        first = asyncio.ensure_future(trace.collect("a", [1, 2, 3], [7, 8]))
        await _spin()
        assert len(eng.calls) == 1
        trace.register("b", [4, 5])
        trace.register("c", [6])
        second = asyncio.ensure_future(trace.collect("b", [4, 5], [9]))
        third = asyncio.ensure_future(trace.collect("c", [6], []))
        trace.release("d")
        await _spin()
        assert len(eng.calls) == 1
        eng.gate.set()
        rows = await asyncio.gather(first, second, third)
        assert [r.shape for r in rows] == [(4, 2, 4), (2, 2, 4), (0, 2, 4)]
        assert int(rows[0][0, 0, 0]) == 3 and int(rows[1][0, 0, 0]) == 2
        assert eng.calls[0] == ([("a", [1, 2, 3], [7, 8])], [("a", [1, 2, 3])], [])
        assert eng.calls[1] == (
            [("b", [4, 5], [9]), ("c", [6], [])],
            [("b", [4, 5]), ("c", [6])],
            ["d"],
        )

    asyncio.run(main())


def test_release_alone_is_sent():
    async def main():
        eng = _FakeEngine()
        eng.gate.set()
        trace = AsyncTraceCollector(eng.rpc)
        trace.release("x")
        await trace._task
        assert trace._task is None
        assert eng.calls == [([], [], ["x"])]

    asyncio.run(main())


def test_missing_rows_raise_clear_error():
    async def main():
        eng = _FakeEngine(fail=True)
        eng.gate.set()
        trace = AsyncTraceCollector(eng.rpc)
        with pytest.raises(RuntimeError, match="no vLLM worker returned trace rows"):
            await trace.collect("a", [1], [2])
        eng.fail = False
        assert (await trace.collect("b", [1], [2])).shape == (1, 2, 4)

    asyncio.run(main())


def test_cancelled_waiter_does_not_break_batch():
    async def main():
        eng = _FakeEngine()
        trace = AsyncTraceCollector(eng.rpc)
        a = asyncio.ensure_future(trace.collect("a", [1, 2], [3]))
        b = asyncio.ensure_future(trace.collect("b", [1, 2], [3]))
        await _spin()
        a.cancel()
        eng.gate.set()
        assert (await b).shape == (2, 2, 4)
        with pytest.raises(asyncio.CancelledError):
            await a

    asyncio.run(main())


@pytest.mark.parametrize("dtype", [torch.int8, torch.int16])
def test_append_trace_rows_keeps_routes_and_bytes(dtype):
    tokens, layers, topk, extra = 5, 3, 4, 2
    routes = torch.arange(tokens * layers * topk).reshape(tokens, layers, topk)
    routes = (routes % 100).to(dtype)
    routes[-1] = -1
    g = np.random.default_rng(0)
    rows = g.integers(0, 256, size=(tokens - 1, extra, topk), dtype=np.uint8)

    out = append_trace_rows(routes, rows)

    assert out.dtype == dtype and out.shape == (tokens, layers + extra, topk)
    assert torch.equal(out[:, :layers], routes)
    payload = out[:, layers:].to(torch.uint8).numpy()
    np.testing.assert_array_equal(payload[: tokens - 1], rows)
    assert not payload[tokens - 1].any()


def test_append_trace_rows_without_rows_keeps_the_layer_axis():
    routes = torch.zeros((3, 2, 4), dtype=torch.int8)
    out = append_trace_rows(routes, np.zeros((0, 5, 4), np.uint8))
    assert out.shape == (3, 7, 4) and not out[:, 2:].any()


def test_append_trace_rows_rejects_misfit_rows():
    routes = torch.zeros((3, 2, 4), dtype=torch.int8)
    with pytest.raises(RuntimeError, match="do not fit"):
        append_trace_rows(routes, np.zeros((4, 5, 4), np.uint8))
    with pytest.raises(RuntimeError, match="do not fit"):
        append_trace_rows(routes, np.zeros((2, 5, 8), np.uint8))


def test_trace_collector_marshals_rpc_onto_engine_loop(monkeypatch):
    """HTTP-path calls run on uvicorn's loop and must marshal ZMQ RPCs to _engine_loop."""
    from nemo_rl.models.generation.vllm.vllm_worker_async import (
        VllmAsyncGenerationWorkerImpl,
    )
    from nemo_rl.quantization.trace import layout as L

    monkeypatch.setenv(L.LAYERS_ENV, "0")
    worker = object.__new__(VllmAsyncGenerationWorkerImpl)
    worker._init_frontend_state()
    assert worker._trace_collector is None

    engine_loop = asyncio.new_event_loop()
    engine_thread_id: list[int] = []
    rpc_thread_ids: list[int] = []

    def run_engine_loop():
        asyncio.set_event_loop(engine_loop)
        engine_thread_id.append(threading.get_ident())
        engine_loop.run_forever()

    t = threading.Thread(target=run_engine_loop, daemon=True)
    t.start()
    while not engine_thread_id:
        pass

    class _FakeLLM:
        async def collective_rpc(self, method, args=()):
            assert method == "trace_sync"
            rpc_thread_ids.append(threading.get_ident())
            collect_items, _, _ = args
            return [
                [
                    np.zeros((len(p) + len(toks) - 1, 2, 4), np.uint8)
                    for _, p, toks in collect_items
                ]
            ]

    worker._engine_loop = engine_loop
    worker.llm = _FakeLLM()
    try:
        collector = worker._get_trace_collector()
        assert collector is not None
        out = asyncio.run(collector.collect("r1", [1, 2], [3, 4]))
        assert out.shape == (3, 2, 4)
        assert rpc_thread_ids == engine_thread_id
        assert rpc_thread_ids[0] != threading.get_ident()
    finally:
        engine_loop.call_soon_threadsafe(engine_loop.stop)
        t.join(5)
        engine_loop.close()


@pytest.mark.vllm
def test_chat_server_appends_trace_rows_and_releases_on_error(monkeypatch):
    """HTTP chat capture appends TRACE rows to message.routed_experts and releases on failure."""
    pytest.importorskip("vllm")
    import contextlib
    from types import SimpleNamespace
    from unittest.mock import AsyncMock

    from nemo_rl.models.generation.vllm import chat_server as cs

    class _FakeResponse:
        def __init__(self, routed):
            self.choices = [
                SimpleNamespace(message=SimpleNamespace(routed_experts=routed))
            ]

    class _FakeBase:
        async def chat_completion_full_generator(
            self, request, result_generator, *args, **kwargs
        ):
            async for _ in result_generator:
                pass
            return _FakeResponse(None)

    class _Serving(cs.NeMoRLOpenAIServingChatMixin, _FakeBase):
        return_tokens_as_token_ids = False

        def __init__(self, host):
            self._host = host

        def _bypass_chat_logprobs(self, enabled=False):
            return contextlib.nullcontext()

    monkeypatch.setattr(cs, "ChatCompletionResponse", _FakeResponse)

    req = SimpleNamespace(
        stream=False,
        return_tokens_as_token_ids=False,
        logprobs=False,
        ng_capture=False,
    )
    routes = torch.zeros((4, 2, 4), dtype=torch.int8)
    trace_rows = np.full((3, 1, 4), 7, dtype=np.uint8)
    registered, released = [], []
    collector = SimpleNamespace(
        register=lambda rid, prompt: registered.append((rid, list(prompt))),
        collect=AsyncMock(return_value=trace_rows),
        release=lambda rid: released.append(rid),
    )

    class _Registry:
        def __contains__(self, item):
            return item is req

        def get(self, item):
            return SimpleNamespace(prompt_token_ids=[10, 11]) if item is req else None

    host = SimpleNamespace(
        _capture_registry=_Registry(),
        _prefix_recovery=SimpleNamespace(observe=lambda *_a: None),
        _get_trace_collector=lambda: collector,
        _return_routed_experts_enabled=lambda: True,
        routed_experts_dtype=torch.int8,
    )

    def _attach_routes(response, *_a, **_k):
        response.choices[0].message.routed_experts = routes
        return response

    monkeypatch.setattr(
        cs, "attach_routed_experts_to_chat_response_choices", _attach_routes
    )
    serving = _Serving(host)

    async def _gen():
        yield SimpleNamespace(
            request_id="req-1",
            prompt_token_ids=[10, 11],
            outputs=[SimpleNamespace(token_ids=[12, 13], routed_experts=None)],
        )

    resp = asyncio.run(
        serving.chat_completion_full_generator(req, _gen(), request_id="req-1")
    )
    assert registered == [("req-1", [10, 11])]
    assert released == []
    out = resp.choices[0].message.routed_experts
    assert out.shape == (4, 3, 4)
    np.testing.assert_array_equal(out[:3, 2:].to(torch.uint8).numpy(), trace_rows)

    async def _failing_gen():
        raise RuntimeError("boom")
        yield  # pragma: no cover

    with pytest.raises(RuntimeError, match="boom"):
        asyncio.run(
            serving.chat_completion_full_generator(
                req, _failing_gen(), request_id="req-2"
            )
        )
    assert released == ["req-2"]


def test_failed_release_rpc_does_not_strand_queued_collect():
    from nemo_rl.models.generation.vllm.quantization.trace_async import (
        AsyncTraceCollector,
    )

    want = np.full((3, 2, 4), 0xA5, dtype=np.uint8)
    calls = 0
    release_started = None

    async def _run():
        nonlocal calls, release_started
        release_started = asyncio.Event()
        unblock_release = asyncio.Event()

        async def rpc(collect, register, release):
            nonlocal calls
            calls += 1
            if calls == 1:
                assert collect == [] and release == ["aborted-1"]
                release_started.set()
                await unblock_release.wait()
                raise RuntimeError("transient release failure")
            assert len(collect) == 1 and collect[0][0] == "live-1"
            return [[want]]

        collector = AsyncTraceCollector(rpc)
        collector.release("aborted-1")
        await release_started.wait()
        fut = asyncio.create_task(collector.collect("live-1", [1, 2], [3, 4]))
        await asyncio.sleep(0)
        unblock_release.set()
        got = await asyncio.wait_for(fut, timeout=2.0)
        np.testing.assert_array_equal(got, want)
        assert calls == 2

    asyncio.run(_run())


@pytest.mark.vllm
def test_trainer_fake_quant_reproduces_flashinfer_per_token_quantize():
    """The trainer's fc1 fake quantization against the rollout's quantizer."""
    pytest.importorskip("flashinfer")
    experts = pytest.importorskip(
        "vllm.model_executor.layers.fused_moe.experts.trtllm_nvfp4_moe"
    )
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 10:
        pytest.skip("requires a Blackwell datacenter GPU")
    from nemo_rl.quantization.trace.nudge_triton import nvfp4_fakequant_fast
    from tests.unit.quantization.trace_reference import (
        fp4_lsb_from_packed,
        unpack_fp4_nibbles,
    )

    n, hidden = 257, 2048
    g = torch.Generator("cuda").manual_seed(0)
    x = torch.randn(n, hidden, device="cuda", generator=g) * 3.0
    x = x * torch.exp(torch.randn(n, 1, device="cuda", generator=g))
    x[:3, :32] = 0.0
    x = x.to(torch.bfloat16)

    codes, block, token = experts.quantize_nvfp4_per_token_input(x)
    codes = codes.view(torch.uint8).reshape(n, -1)
    block = block.view(torch.uint8).reshape(n, -1)
    token = token.reshape(n).float()
    assert codes.shape[1] == hidden // 2 and block.shape[1] == hidden // 16

    nibbles = unpack_fp4_nibbles(codes).long()
    mags = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6], device="cuda")[nibbles & 7]
    values = torch.where((nibbles & 8) != 0, -mags, mags)
    scale = block.view(torch.float8_e4m3fn).float() * token[:, None]
    rollout = (values * scale.repeat_interleave(16, dim=1)).to(torch.bfloat16)

    guided = nvfp4_fakequant_fast(
        x,
        fp4_lsb_from_packed(codes),
        torch.ones(n, dtype=torch.bool, device="cuda"),
        rollout_token_scale=token,
        rollout_block_scale=block.view(torch.float8_e4m3fn),
    )
    own = nvfp4_fakequant_fast(x)
    guided_off = (guided.float() != rollout.float()).float().mean().item()
    own_off = (own.float() != rollout.float()).float().mean().item()
    print(
        f"[trace] fc1 vs FlashInfer: guided off {guided_off:.2e}, own off {own_off:.2e}"
    )
    assert guided_off == 0.0
    exact = os.environ.get("FLASHINFER_DISABLE_FP4_QUANT_FAST_MATH") == "1"
    assert own_off < (1e-3 if exact else 2e-2)


@pytest.mark.vllm
def test_fc2_capture_uses_native_flashinfer_outputs_only_when_requested(monkeypatch):
    import inspect

    from flashinfer import fused_moe

    from nemo_rl.models.generation.vllm.quantization import trace_capture as capture

    def record(*, hidden_states, top_k, intermediate_size, fc2_input_out=None):
        return fc2_input_out

    names = ("trtllm_fp4_block_scale_routed_moe", "trtllm_fp4_block_scale_moe")
    for name in names:
        assert "fc2_input_out" in inspect.signature(getattr(fused_moe, name)).parameters
        monkeypatch.setattr(fused_moe, name, record)
    monkeypatch.setattr(capture, "_TRACE_BUF", torch.empty(8, 1, 2))
    monkeypatch.setattr(capture, "_FC2_SCRATCH", None)
    monkeypatch.setattr(capture, "_FC2_TOKENS", 0)
    capture._install_fc2_api()
    for name in names:
        call = getattr(fused_moe, name)
        kwargs = dict(hidden_states=torch.empty(3, 16), top_k=2, intermediate_size=64)
        monkeypatch.setattr(capture, "_FC2_WANTED", False)
        assert call(**kwargs) is None
        monkeypatch.setattr(capture, "_FC2_WANTED", True)
        codes, blocks, scales = call(**kwargs)
        assert capture._FC2_TOKENS == 3
        assert codes.shape == (8, 2, 32) and codes.dtype == torch.uint8
        assert blocks.shape == (8, 2, 4) and blocks.dtype == torch.uint8
        assert scales.shape == (8, 2) and scales.dtype == torch.float32
