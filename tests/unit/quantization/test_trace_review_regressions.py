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
"""Regression tests for TRACE capture, replay and weight restoration."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from nemo_rl.models.generation.vllm.quantization import trace_capture as tc
from nemo_rl.models.megatron import trace_apply
from nemo_rl.quantization.trace import layout as L
from nemo_rl.quantization.trace.config import TraceConfig


def test_pinned_ring_full_wrap_does_not_overwrite_live_slot():
    ring = tc._PinnedRing(capacity=8)
    ring._pin = False
    ring._buf = torch.empty(8, dtype=torch.uint8)
    b1, s1 = ring.alloc(4, block=False)
    b2, s2 = ring.alloc(4, block=False)
    assert s1 == (0, 4) and s2 == (4, 8)
    b2.fill_(0x77)
    ring.release(s1)
    b3, s3 = ring.alloc(4, block=False)
    assert s3 == (0, 4)
    # Ring is now completely full (head == tail == 4): next alloc MUST fail, not overwrite [4, 8).
    assert ring.alloc(4, block=False) is None
    assert (b2 == 0x77).all()
    ring.release(s2)
    ring.release(s3)


def test_capture_fc1_skips_non_first_tp_rank(monkeypatch):
    called = []
    monkeypatch.setattr(
        tc,
        "_LAYOUT",
        L.TraceLayout(topk=4, hidden_size=32, moe_intermediate_size=16, layers=(1,)),
    )
    monkeypatch.setattr(tc, "_CURRENT_MOE_LAYER", 1)
    monkeypatch.setattr(tc, "_TP_MERGE", SimpleNamespace(is_first_rank=False))
    monkeypatch.setattr(tc, "_TRACE_BUF", torch.zeros((4, 16, 4), dtype=torch.uint8))

    import nemo_rl.quantization.trace.encode_triton as enc

    monkeypatch.setattr(enc, "encode_fc1_into", lambda *a, **k: called.append(a))
    tc.capture_fc1(
        torch.zeros((2, 16), dtype=torch.uint8),
        torch.zeros((2, 2), dtype=torch.uint8),
        torch.ones((2,), dtype=torch.float32),
    )
    assert not called


def test_capture_fc1_empty_batch_noop(monkeypatch):
    monkeypatch.setattr(
        tc,
        "_LAYOUT",
        L.TraceLayout(topk=4, hidden_size=32, moe_intermediate_size=16, layers=(1,)),
    )
    monkeypatch.setattr(tc, "_CURRENT_MOE_LAYER", 1)
    monkeypatch.setattr(tc, "_TP_MERGE", None)
    monkeypatch.setattr(tc, "_TRACE_BUF", torch.zeros((4, 16, 4), dtype=torch.uint8))
    tc.capture_fc1(
        torch.zeros((0, 16), dtype=torch.uint8),
        torch.zeros((0, 2), dtype=torch.uint8),
        torch.zeros((0,), dtype=torch.float32),
    )


def test_trace_replay_fifo_1f1b_and_no_grad():
    tr = trace_apply.TraceReplay(layer_idx=3)
    e0 = (torch.full((4, 2, 2), 1, dtype=torch.uint8), torch.zeros((4, 2)))
    e1 = (torch.full((4, 2, 2), 2, dtype=torch.uint8), torch.ones((4, 2)))

    # Eval / logprobs (training=False under no_grad) must NOT push onto replay_backward_list.
    tr.action = "forward"
    tr.set_target(e0)
    with torch.no_grad():
        assert tr.begin_layer_forward(training=False) is e0
    assert tr.replay_backward_list == []

    # Non-checkpointed training (grad enabled) never replays in backward; must NOT accumulate.
    tr.set_target(e0)
    assert tr.begin_layer_forward(training=True) is e0
    assert tr.replay_backward_list == []

    # Activation-checkpointed 1F1B: TE/PyTorch checkpoint runs original forward under no_grad
    # with training=True, then replays during backward recomputation (action="backward").
    with torch.no_grad():
        tr.set_target(e0)
        assert tr.begin_layer_forward(training=True) is e0
        tr.set_target(e1)
        assert tr.begin_layer_forward(training=True) is e1
    assert len(tr.replay_backward_list) == 2

    tr.action = "backward"
    assert tr.begin_layer_forward(training=True) is e0
    assert tr.begin_layer_forward(training=True) is e1
    assert tr.replay_backward_list == []


def test_exact_ste_no_bf16_absorption(monkeypatch):
    import nemo_rl.quantization.trace.nudge_triton as nt

    x = torch.tensor([[1024.0]], dtype=torch.bfloat16, requires_grad=True)
    q = torch.tensor([[1.0]], dtype=torch.bfloat16)
    monkeypatch.setattr(nt, "nvfp4_fakequant_fast", lambda *a, **k: q)
    y = trace_apply._fake_quant(x)
    # Naive `x + (q - x).detach()` in BF16 yields 0.0; exact STE returns 1.0.
    assert float(y.item()) == 1.0
    y.sum().backward()
    assert float(x.grad.item()) == 1.0


def test_layout_single_row_unaligned_fp32_decode():
    lay = L.TraceLayout(topk=2, hidden_size=32, moe_intermediate_size=16, layers=(0,))
    slots = torch.zeros((1, lay.fc2_slot_bytes), dtype=torch.uint8)
    # width=16 -> cb=2 (not 4-byte aligned); must not raise RuntimeError on .view(float32).
    slots[:, 2:6] = torch.tensor([1.5], dtype=torch.float32).view(torch.uint8)
    _, tok, _ = L.split_fc2_slot(lay, slots)
    assert float(tok.item()) == pytest.approx(1.5)


def test_apply_trace_config_clears_stale_env_and_rejects_etp():
    from nemo_rl.models.generation.vllm.config import _apply_trace_config
    from nemo_rl.models.generation.vllm.quantization.nvfp4_pertoken_config import (
        NvFp4PerTokenRolloutConfig,
    )

    hf = SimpleNamespace(num_hidden_layers=6)
    policy = {
        "router_replay": {"enabled": True},
        "generation": {
            "vllm_cfg": {
                "async_engine": True,
                "tensor_parallel_size": 1,
                "expert_parallel_size": 1,
                "env_vars": {"NRL_TRACE_LAYERS": "3", "NRL_TRACE_QAT_LAYERS": "1:3"},
            },
            "vllm_kwargs": {},
        },
        "megatron_cfg": {
            "expert_tensor_parallel_size": 1,
            "env_vars": {"NRL_TRACE_LAYERS": "3", "NRL_TRACE_QAT_LAYERS": "1:3"},
        },
    }
    _apply_trace_config(
        policy,
        NvFp4PerTokenRolloutConfig(enabled=True, trace=TraceConfig(enabled=False)),
        hf,
        [],
        "single_controller",
    )
    assert "NRL_TRACE_LAYERS" not in policy["generation"]["vllm_cfg"]["env_vars"]
    assert "NRL_TRACE_QAT_LAYERS" not in policy["megatron_cfg"]["env_vars"]

    policy["megatron_cfg"]["expert_tensor_parallel_size"] = 2
    with pytest.raises(ValueError, match="expert_tensor_parallel_size=1"):
        _apply_trace_config(
            policy,
            NvFp4PerTokenRolloutConfig(enabled=True, trace=TraceConfig(enabled=True)),
            hf,
            [],
            "single_controller",
        )


def test_side_store_prompt_cache_lru_cap(monkeypatch):
    store = tc.SideStore(row_bytes=64, pinned_bytes=4 << 20)
    try:
        store.PROMPT_CACHE_BYTES = 128
        for i in range(4):
            toks = np.arange(i * 10, i * 10 + 2, dtype=np.int64)
            key = toks.tobytes()
            rows = np.full((2, 64), i, dtype=np.uint8)
            pool = store._prompt_rows.setdefault(0, tc.collections.OrderedDict())
            pool[key] = (toks, rows, np.ones(2, dtype=bool))
            store._prompt_cache_bytes += rows.nbytes
            store._evict_prompt_cache()
        assert store._prompt_cache_bytes <= 128
        assert len(store._prompt_rows[0]) == 1
    finally:
        store.close()


@pytest.mark.vllm
def test_nvfp4_pertoken_mtp_mapper_dropped_passthrough():
    pytest.importorskip("vllm")
    from nemo_rl.models.generation.vllm.quantization.nvfp4_pertoken import (
        NvFp4PerTokenQuantizer,
    )

    class _FakeMapper:
        def apply_name(self, name: str):
            return None if name.startswith("mtp.") else name

    q = object.__new__(NvFp4PerTokenQuantizer)
    q._model = SimpleNamespace(hf_to_vllm_mapper=_FakeMapper())
    assert q._is_mapper_dropped("mtp.layers.0.mlp.experts.0.up_proj.weight")
    assert not q._is_mapper_dropped("model.layers.3.mlp.experts.0.up_proj.weight")


def test_weight_qat_backup_and_restore_preserves_bf16_master(monkeypatch):
    import nemo_rl.quantization.trace.nudge_triton as nt

    class _DummyLin(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight0 = torch.nn.Parameter(
                torch.tensor([[1.234, -0.567], [0.891, 2.345]], dtype=torch.bfloat16)
            )

    lin = _DummyLin()
    orig = lin.weight0.data.clone()
    monkeypatch.setattr(nt, "nvfp4_fakequant_fast", lambda x, **k: torch.zeros_like(x))
    monkeypatch.setattr(trace_apply, "_QUANTIZED_MODULES", [])

    trace_apply._quantize_weights(lin)
    assert torch.equal(lin.weight0.data, torch.zeros_like(orig))

    trace_apply.restore_bf16_weights()
    assert torch.equal(lin.weight0.data, orig)
    assert lin._nrl_bf16_backup is None


@pytest.mark.mcore
@pytest.mark.parametrize("reference_first", [True, False])
def test_trace_checks_dispatcher_on_first_install(monkeypatch, reference_first):
    from megatron.core.extensions.transformer_engine import TEGroupedLinear
    from megatron.core.transformer.moe.experts import TEGroupedMLP
    from megatron.core.transformer.moe.moe_layer import MoELayer
    from megatron.core.transformer.moe.token_dispatcher import (
        MoEAlltoAllTokenDispatcher,
    )

    # Keep the real validation and avoid patching Megatron classes across tests.
    for cls in (MoELayer, MoEAlltoAllTokenDispatcher, TEGroupedMLP):
        monkeypatch.setattr(cls, "_nrl_trace_fc2", True, raising=False)
    monkeypatch.setattr(MoELayer, "_nrl_trace_fc1", True, raising=False)
    monkeypatch.setattr(TEGroupedLinear, "_nrl_trace_qat", True, raising=False)
    monkeypatch.setenv(trace_apply.QAT_LAYERS_ENV, "1")
    monkeypatch.setenv(L.LAYERS_ENV, "1")
    layout = None if reference_first else L.TraceLayout(2, 32, 16, (1,))
    monkeypatch.setattr(trace_apply, "_LAYOUT", layout)
    monkeypatch.setattr(trace_apply, "_iter_non_mtp_moe_layers", lambda m: [m])
    layer = SimpleNamespace(
        layer_number=2,
        experts=object(),
        config=SimpleNamespace(),
        token_dispatcher=object(),
    )
    with pytest.raises(NotImplementedError, match="moe_grouped_gemm"):
        trace_apply.install_qat(layer)
    layer.experts = object.__new__(TEGroupedMLP)
    with pytest.raises(NotImplementedError, match="alltoall|AlltoAll"):
        trace_apply.install_qat(layer)


@pytest.mark.mcore
def test_reference_uses_qat_without_policy_guidance_from_first_pass(monkeypatch):
    from nemo_rl.models.policy.workers.megatron_policy_worker import (
        MegatronPolicyWorkerImpl,
    )

    monkeypatch.setenv(trace_apply.QAT_LAYERS_ENV, "1")
    monkeypatch.setenv(L.LAYERS_ENV, "1")
    monkeypatch.setattr(trace_apply, "_QUANTIZED_MODULES", [])
    monkeypatch.setattr(trace_apply, "_QAT_EPOCH", 0)
    worker = object.__new__(MegatronPolicyWorkerImpl)
    worker.model = torch.nn.Linear(1, 1, bias=False)
    worker.cfg = {"megatron_cfg": {"empty_unused_memory_level": 0}}
    worker.reference_state_dict = {"weight": torch.ones(1, 1)}
    worker.should_disable_forward_pre_hook = False
    worker.sampling_params = None
    original = worker.model.weight.detach().clone()
    replay = trace_apply.TraceReplay(1)

    def install(model):
        model._nrl_trace_replay = replay

    monkeypatch.setattr(trace_apply, "install_qat", install)
    monkeypatch.setattr(trace_apply, "_iter_non_mtp_moe_layers", lambda m: [m])
    for _ in range(2):
        with worker.use_reference_model():
            assert worker.model._nrl_trace_replay is replay
            assert replay.begin_layer_forward(training=False) is None
            torch.testing.assert_close(worker.model.weight, torch.ones(1, 1))
        torch.testing.assert_close(worker.model.weight, original)
        replay.set_target((torch.ones(1), torch.zeros(1)))
