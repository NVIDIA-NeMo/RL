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

"""Unit tests for tiled output projection and log-probability backward (#4169)."""

from contextlib import nullcontext
from types import SimpleNamespace
from typing import Any

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    import nemo_automodel  # noqa: F401
except ImportError:
    pytest.skip("nemo_automodel not available", allow_module_level=True)

from nemo_rl.algorithms.logits_sampling_utils import TrainingSamplingParams
from nemo_rl.algorithms.loss import ClippedPGLossConfig, ClippedPGLossFn
from nemo_rl.algorithms.loss.interfaces import LossInputType
from nemo_rl.distributed.batched_data_dict import BatchedDataDict
from nemo_rl.models.automodel.data import ProcessedInputs, ProcessedMicrobatch
from nemo_rl.models.automodel.tiled_logprobs import (
    tiled_linear_logprobs,
    tiled_lm_head_logprobs_context,
)
from nemo_rl.models.automodel.train import (
    LogprobsPostProcessor,
    LossPostProcessor,
    PreparedModelForward,
    _resolve_tiled_lm_head_chunk_size,
    forward_with_post_processing_fn,
)

pytestmark = pytest.mark.automodel


class _ToyCausalLM(nn.Module):
    """Minimal causal LM with embedding -> backbone -> lm_head."""

    def __init__(self, vocab_size: int = 64, hidden_size: int = 16, bias: bool = False):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, hidden_size)
        self.proj = nn.Linear(hidden_size, hidden_size)
        self.lm_head = nn.Linear(hidden_size, vocab_size, bias=bias)

    def forward(self, input_ids: torch.Tensor, **_kwargs: Any) -> SimpleNamespace:
        hidden = torch.tanh(self.proj(self.embed(input_ids)))
        logits = self.lm_head(hidden)
        return SimpleNamespace(logits=logits)


@pytest.mark.parametrize("use_bias", [False, True])
@pytest.mark.parametrize("temperature", [1.0, 0.7])
def test_tiled_linear_logprobs_matches_dense_forward_and_backward(
    use_bias: bool, temperature: float
):
    torch.manual_seed(0)
    batch_size, seq_len, hidden_dim, vocab_size = 2, 37, 16, 64
    h = torch.randn(batch_size, seq_len, hidden_dim, requires_grad=True)
    w = (
        (torch.randn(vocab_size, hidden_dim) * (hidden_dim**-0.5))
        .detach()
        .requires_grad_(True)
    )
    b = torch.randn(vocab_size, requires_grad=True) if use_bias else None
    targets = torch.randint(0, vocab_size, (batch_size, seq_len))
    grad_out = torch.randn(batch_size, seq_len)
    # Zero out the first tile to exercise the zero-grad tile skip path.
    grad_out[:, :16] = 0.0

    h_ref = h.detach().clone().requires_grad_(True)
    w_ref = w.detach().clone().requires_grad_(True)
    b_ref = b.detach().clone().requires_grad_(True) if b is not None else None

    logits_ref = F.linear(h_ref, w_ref, b_ref).float() / temperature
    lp_ref = (
        F.log_softmax(logits_ref, dim=-1).gather(-1, targets.unsqueeze(-1)).squeeze(-1)
    )
    lp_ref.backward(grad_out)

    lp_tiled = tiled_linear_logprobs(
        h, w, b, targets, chunk_size=16, temperature=temperature
    )
    lp_tiled.backward(grad_out)

    assert torch.allclose(lp_tiled, lp_ref, atol=1e-5, rtol=1e-5)
    assert h.grad is not None and h_ref.grad is not None
    assert w.grad is not None and w_ref.grad is not None
    assert torch.allclose(h.grad, h_ref.grad, atol=1e-5, rtol=1e-5)
    assert torch.allclose(w.grad, w_ref.grad, atol=1e-5, rtol=1e-5)
    if b is not None and b_ref is not None:
        assert b.grad is not None and b_ref.grad is not None
        assert torch.allclose(b.grad, b_ref.grad, atol=1e-5, rtol=1e-5)


def test_tiled_linear_logprobs_handles_empty_sequence_and_invalid_args():
    h = torch.randn(2, 0, 8, requires_grad=True)
    w = torch.randn(16, 8, requires_grad=True)
    t = torch.empty((2, 0), dtype=torch.long)
    out = tiled_linear_logprobs(h, w, None, t, chunk_size=4)
    assert out.shape == (2, 0)

    with pytest.raises(ValueError, match="chunk_size"):
        tiled_linear_logprobs(h, w, None, t, chunk_size=0)
    with pytest.raises(ValueError, match="temperature"):
        tiled_linear_logprobs(h, w, None, t, chunk_size=4, temperature=0.0)


def _make_grpo_batch(
    batch_size: int = 2, seq_len: int = 12, vocab_size: int = 64
) -> BatchedDataDict[Any]:
    torch.manual_seed(42)
    input_ids = torch.randint(0, vocab_size, (batch_size, seq_len))
    input_lengths = torch.tensor([seq_len, seq_len - 2], dtype=torch.long)
    token_mask = torch.zeros((batch_size, seq_len), dtype=torch.float32)
    token_mask[0, 4:seq_len] = 1.0
    token_mask[1, 3 : seq_len - 2] = 1.0
    sample_mask = torch.ones(batch_size, dtype=torch.float32)
    return BatchedDataDict(
        {
            "input_ids": input_ids,
            "input_lengths": input_lengths,
            "token_mask": token_mask,
            "sample_mask": sample_mask,
            "prev_logprobs": torch.full((batch_size, seq_len), -4.0),
            "generation_logprobs": torch.full((batch_size, seq_len), -4.0),
            "reference_policy_logprobs": torch.full((batch_size, seq_len), -4.0),
            "advantages": torch.randn((batch_size, seq_len)),
        }
    )


def _make_pg_loss_fn() -> ClippedPGLossFn:
    return ClippedPGLossFn(
        ClippedPGLossConfig(
            reference_policy_kl_penalty=0.01,
            ratio_clip_min=0.2,
            ratio_clip_max=0.2,
            ratio_clip_c=None,
            use_on_policy_kl_approximation=False,
            use_importance_sampling_correction=False,
            truncated_importance_sampling_ratio=None,
            sequence_level_importance_ratios=False,
            normalization="global_token_mean",
            force_on_policy_ratio=False,
        )
    )


@pytest.mark.parametrize("enable_seq_packing", [False, True])
@pytest.mark.parametrize("temperature", [1.0, 0.8])
def test_forward_with_post_processing_tiled_loss_and_logprobs_parity(
    monkeypatch: pytest.MonkeyPatch, enable_seq_packing: bool, temperature: float
):
    from nemo_rl.models.automodel import tiled_logprobs as tiled_module

    original_tiled = tiled_module.tiled_linear_logprobs
    tiled_calls: list[tuple[int, float]] = []

    def _record_tiled_call(*args, **kwargs):
        tiled_calls.append((kwargs["chunk_size"], kwargs["temperature"]))
        return original_tiled(*args, **kwargs)

    monkeypatch.setattr(tiled_module, "tiled_linear_logprobs", _record_tiled_call)
    data_dict = _make_grpo_batch()
    batch_size, seq_len = data_dict["input_ids"].shape
    input_lengths = data_dict["input_lengths"]

    if enable_seq_packing:
        packed_tokens = torch.cat(
            [data_dict["input_ids"][i, : input_lengths[i]] for i in range(batch_size)],
            dim=0,
        ).unsqueeze(0)
        cu_seqlens = torch.tensor(
            [0, int(input_lengths[0]), int(input_lengths.sum())], dtype=torch.int32
        )
        processed_inputs = ProcessedInputs(
            input_ids=packed_tokens,
            seq_len=int(packed_tokens.shape[1]),
            flash_attn_kwargs=SimpleNamespace(cu_seqlens_q=cu_seqlens),  # type: ignore[arg-type]
        )
    else:
        processed_inputs = ProcessedInputs(
            input_ids=data_dict["input_ids"],
            seq_len=seq_len,
        )

    processed_mb = ProcessedMicrobatch(
        data_dict=data_dict,
        processed_inputs=processed_inputs,
        original_batch_size=batch_size,
        original_seq_len=seq_len,
    )
    prepared = PreparedModelForward(
        model_batch={"input_ids": processed_inputs.input_ids},
        cp_size=1,
        cp_sharder=None,
        model_context_factory=nullcontext,
    )
    sampling_params = TrainingSamplingParams(
        temperature=temperature, top_k=None, top_p=1.0
    )

    torch.manual_seed(7)
    dense_model = _ToyCausalLM()
    tiled_model = _ToyCausalLM()
    tiled_model.load_state_dict(dense_model.state_dict())

    # 1. LogprobsPostProcessor parity
    dense_lp_pp = LogprobsPostProcessor(
        cfg={"logprob_chunk_size": None},
        enable_seq_packing=enable_seq_packing,
        sampling_params=sampling_params,
    )
    tiled_lp_pp = LogprobsPostProcessor(
        cfg={"logprob_chunk_size": 4},
        enable_seq_packing=enable_seq_packing,
        sampling_params=sampling_params,
    )
    with torch.no_grad():
        lp_dense, lp_metrics_dense, _ = forward_with_post_processing_fn(
            dense_model,
            prepared,
            dense_lp_pp,
            processed_mb,
            sampling_params=sampling_params,
        )
        assert tiled_calls == []
        lp_tiled, lp_metrics_tiled, _ = forward_with_post_processing_fn(
            tiled_model,
            prepared,
            tiled_lp_pp,
            processed_mb,
            sampling_params=sampling_params,
        )
        assert tiled_calls == [(4, temperature)]
    assert torch.allclose(lp_tiled, lp_dense, atol=1e-5, rtol=1e-5)
    assert set(lp_metrics_tiled.keys()) == set(lp_metrics_dense.keys()) == {"logprobs"}
    assert torch.allclose(
        lp_metrics_tiled["logprobs"], lp_metrics_dense["logprobs"], atol=1e-5, rtol=1e-5
    )

    # 2. LossPostProcessor forward & backward gradient parity
    pg_loss = _make_pg_loss_fn()
    global_valid_seqs = data_dict["sample_mask"].sum()
    global_valid_toks = (
        data_dict["token_mask"] * data_dict["sample_mask"].unsqueeze(-1)
    ).sum()

    dense_loss_pp = LossPostProcessor(
        loss_fn=pg_loss,
        cfg={"logprob_chunk_size": None},
        cp_mesh=None,
        cp_size=1,
        dp_size=1,
        enable_seq_packing=enable_seq_packing,
        sampling_params=sampling_params,
    )
    tiled_loss_pp = LossPostProcessor(
        loss_fn=pg_loss,
        cfg={"logprob_chunk_size": 4},
        cp_mesh=None,
        cp_size=1,
        dp_size=1,
        enable_seq_packing=enable_seq_packing,
        sampling_params=sampling_params,
    )

    loss_dense, _ = forward_with_post_processing_fn(
        dense_model,
        prepared,
        dense_loss_pp,
        processed_mb,
        global_valid_seqs=global_valid_seqs,
        global_valid_toks=global_valid_toks,
        sampling_params=sampling_params,
    )[:2]
    assert tiled_calls == [(4, temperature)]
    loss_dense.backward()

    loss_tiled, _ = forward_with_post_processing_fn(
        tiled_model,
        prepared,
        tiled_loss_pp,
        processed_mb,
        global_valid_seqs=global_valid_seqs,
        global_valid_toks=global_valid_toks,
        sampling_params=sampling_params,
    )[:2]
    assert tiled_calls == [(4, temperature), (4, temperature)]
    loss_tiled.backward()

    assert torch.allclose(loss_tiled, loss_dense, atol=1e-5, rtol=1e-5)
    for (name, p_dense), (_, p_tiled) in zip(
        dense_model.named_parameters(), tiled_model.named_parameters(), strict=True
    ):
        assert p_dense.grad is not None and p_tiled.grad is not None, name
        assert torch.allclose(p_tiled.grad, p_dense.grad, atol=1e-5, rtol=1e-5), name


def test_resolve_tiled_lm_head_guards():
    model = _ToyCausalLM()
    pg_loss = _make_pg_loss_fn()
    pp = LossPostProcessor(
        loss_fn=pg_loss,
        cfg={"logprob_chunk_size": 16},
        cp_mesh=None,
        cp_size=1,
        dp_size=1,
    )

    assert _resolve_tiled_lm_head_chunk_size(model, pp, None, None) == 16
    # Disabled when top_p < 1.0
    assert (
        _resolve_tiled_lm_head_chunk_size(
            model, pp, None, TrainingSamplingParams(top_p=0.9)
        )
        is None
    )
    # Disabled when draft_runtime is active
    pp_draft = LossPostProcessor(
        loss_fn=pg_loss,
        cfg={"logprob_chunk_size": 16},
        cp_mesh=None,
        cp_size=1,
        dp_size=1,
        draft_runtime=object(),  # type: ignore[arg-type]
    )
    assert _resolve_tiled_lm_head_chunk_size(model, pp_draft, None, None) is None
    # Disabled for non-LOGPROB loss
    logit_loss = SimpleNamespace(input_type=LossInputType.LOGIT)
    pp_logit = LossPostProcessor(
        loss_fn=logit_loss,  # type: ignore[arg-type]
        cfg={"logprob_chunk_size": 16},
        cp_mesh=None,
        cp_size=1,
        dp_size=1,
    )
    assert _resolve_tiled_lm_head_chunk_size(model, pp_logit, None, None) is None
    # Rejects non-positive logprob_chunk_size
    pp_bad = LossPostProcessor(
        loss_fn=pg_loss,
        cfg={"logprob_chunk_size": 0},
        cp_mesh=None,
        cp_size=1,
        dp_size=1,
    )
    with pytest.raises(ValueError, match="logprob_chunk_size must be positive"):
        _resolve_tiled_lm_head_chunk_size(model, pp_bad, None, None)

    # Disabled when post-processor's own sampling_params configures top-k/top-p
    pp_topk = LogprobsPostProcessor(
        cfg={"logprob_chunk_size": 16},
        sampling_params=TrainingSamplingParams(top_k=1),
    )
    assert _resolve_tiled_lm_head_chunk_size(model, pp_topk, None, None) is None

    # Disabled when model config applies post-projection logit transformations
    model.config = SimpleNamespace(final_logit_softcapping=30.0)  # type: ignore[assignment]
    assert _resolve_tiled_lm_head_chunk_size(model, pp, None, None) is None
    model.config = SimpleNamespace(text_config=SimpleNamespace(logit_scale=0.5))  # type: ignore[assignment]
    assert _resolve_tiled_lm_head_chunk_size(model, pp, None, None) is None
    delattr(model, "config")

    # Context manager restores lm_head.forward cleanly even on exception
    orig_fwd = model.lm_head.forward
    with pytest.raises(RuntimeError, match="boom"):
        with tiled_lm_head_logprobs_context(
            model, torch.zeros((1, 4), dtype=torch.long), chunk_size=2
        ):
            raise RuntimeError("boom")
    assert "forward" not in model.lm_head.__dict__
    assert model.lm_head.forward == orig_fwd


def test_tiled_linear_logprobs_max_shifted_stability_and_autocast():
    """Verify max-shifted stability for large logits and autocast state restoration."""
    # 1. Large-logit max-shifted stability (small temperature + confident prediction)
    h_ref = torch.tensor([[[1.0]]], dtype=torch.float32, requires_grad=True)
    w_ref = torch.tensor([[40.0], [38.5]], dtype=torch.float32, requires_grad=True)
    targets = torch.tensor([[0]], dtype=torch.long)

    logits_ref = F.linear(h_ref, w_ref) / 0.125
    lp_ref = (
        F.log_softmax(logits_ref, dim=-1).gather(-1, targets.unsqueeze(-1)).squeeze(-1)
    )
    lp_ref.backward()

    h_tiled = h_ref.detach().clone().requires_grad_(True)
    w_tiled = w_ref.detach().clone().requires_grad_(True)
    lp_tiled = tiled_linear_logprobs(
        h_tiled, w_tiled, None, targets, chunk_size=1, temperature=0.125
    )
    lp_tiled.backward()

    assert torch.allclose(lp_tiled, lp_ref, atol=1e-6, rtol=1e-5)
    assert h_ref.grad is not None and h_tiled.grad is not None
    assert torch.allclose(h_tiled.grad, h_ref.grad, atol=1e-6, rtol=1e-4)

    # 2. Forward inside autocast(bf16) with mixed-dtype weight, backward outside autocast
    torch.manual_seed(11)
    h_ac_ref = torch.randn((2, 6, 8), dtype=torch.bfloat16, requires_grad=True)
    w_ac_ref = torch.randn((16, 8), dtype=torch.float32, requires_grad=True)
    t_ac = torch.randint(0, 16, (2, 6))
    grad_out = torch.randn((2, 6), dtype=torch.float32)

    with torch.amp.autocast("cpu", dtype=torch.bfloat16):
        logits_ac = F.linear(h_ac_ref, w_ac_ref).float()
        lp_ac_ref = (
            F.log_softmax(logits_ac, dim=-1).gather(-1, t_ac.unsqueeze(-1)).squeeze(-1)
        )
    lp_ac_ref.backward(grad_out)

    h_ac_tiled = h_ac_ref.detach().clone().requires_grad_(True)
    w_ac_tiled = w_ac_ref.detach().clone().requires_grad_(True)
    with torch.amp.autocast("cpu", dtype=torch.bfloat16):
        lp_ac_tiled = tiled_linear_logprobs(
            h_ac_tiled, w_ac_tiled, None, t_ac, chunk_size=2, temperature=1.0
        )
    # Backward runs outside autocast; must restore forward autocast without dtype mismatch.
    lp_ac_tiled.backward(grad_out)

    assert torch.allclose(lp_ac_tiled, lp_ac_ref, atol=1e-5, rtol=1e-5)
    assert h_ac_ref.grad is not None and h_ac_tiled.grad is not None
    assert w_ac_ref.grad is not None and w_ac_tiled.grad is not None
    assert torch.allclose(h_ac_tiled.grad, h_ac_ref.grad, atol=1e-2, rtol=1e-2)
    assert torch.allclose(w_ac_tiled.grad, w_ac_ref.grad, atol=1e-2, rtol=1e-2)


def test_post_projection_transform_guards_cover_granite_falcon_nemotron_and_deepseek_v4():
    """Fallback guard catches Granite, Falcon-H1, Nemotron-Flash, and DeepSeek-V4 while allowing unit scales."""
    from nemo_rl.models.automodel.train import _has_post_projection_logit_transform

    def _model_with_cfg(**kwargs):
        m = _ToyCausalLM()
        m.config = SimpleNamespace(**kwargs)
        return m

    assert _has_post_projection_logit_transform(_model_with_cfg(logits_scaling=2.0))
    assert _has_post_projection_logit_transform(
        _model_with_cfg(text_config=SimpleNamespace(logits_scaling=2.0))
    )
    assert not _has_post_projection_logit_transform(_model_with_cfg(logits_scaling=1.0))

    assert _has_post_projection_logit_transform(
        _model_with_cfg(lm_head_multiplier=0.0390625)
    )
    assert _has_post_projection_logit_transform(
        _model_with_cfg(text_config=SimpleNamespace(lm_head_multiplier=0.5))
    )
    assert not _has_post_projection_logit_transform(
        _model_with_cfg(lm_head_multiplier=1.0)
    )

    assert _has_post_projection_logit_transform(
        _model_with_cfg(model_type="nemotron_flash")
    )
    assert _has_post_projection_logit_transform(
        _model_with_cfg(model_type="deepseek_v4")
    )


def test_tiled_lm_head_context_preserves_first_capture_across_repeated_mtp_calls():
    """Subsequent lm_head calls (e.g. MTP depths) delegate to orig_forward without overwriting base capture."""
    from nemo_rl.models.automodel.tiled_logprobs import tiled_lm_head_logprobs_context

    torch.manual_seed(13)
    model = _ToyCausalLM()
    hidden_base = torch.randn((1, 4, 8), dtype=torch.float32, requires_grad=True)
    hidden_mtp = -hidden_base.detach().clone()
    targets = torch.randint(0, 16, (1, 3))

    with tiled_lm_head_logprobs_context(
        model, target_ids=targets, chunk_size=2, temperature=1.0
    ) as captured:
        first_out = model.lm_head(hidden_base)
        second_out = model.lm_head(hidden_mtp)

    assert captured["token_logprobs"] is first_out
    assert first_out.shape == (1, 3)
    # Second call ran the original dense linear head and returned full vocab logits.
    assert second_out.shape == (1, 4, 16)
    expected_second = F.linear(hidden_mtp, model.lm_head.weight, model.lm_head.bias)
    assert torch.allclose(second_out, expected_second, atol=1e-6, rtol=1e-6)


def test_tiled_linear_logprobs_biased_bf16_noncontiguous_tile_parity():
    """Biased BF16 tiles with batch > 1 and chunk_size < seq_len match dense projection."""
    h_ref = torch.full((2, 3, 1), 1.5, dtype=torch.bfloat16, requires_grad=True)
    w_ref = torch.tensor([[26.75], [0.0]], dtype=torch.bfloat16, requires_grad=True)
    b_ref = torch.tensor([-40.0, 0.0], dtype=torch.bfloat16, requires_grad=True)
    targets = torch.zeros((2, 3), dtype=torch.long)
    grad_out = torch.ones((2, 3), dtype=torch.float32)

    logits_ref = F.linear(h_ref, w_ref, b_ref).float()
    lp_ref = (
        F.log_softmax(logits_ref, dim=-1).gather(-1, targets.unsqueeze(-1)).squeeze(-1)
    )
    lp_ref.backward(grad_out)

    h_tiled = h_ref.detach().clone().requires_grad_(True)
    w_tiled = w_ref.detach().clone().requires_grad_(True)
    b_tiled = b_ref.detach().clone().requires_grad_(True)
    lp_tiled = tiled_linear_logprobs(
        h_tiled, w_tiled, b_tiled, targets, chunk_size=1, temperature=1.0
    )
    lp_tiled.backward(grad_out)

    assert torch.allclose(lp_tiled, lp_ref, atol=1e-5, rtol=1e-5)
    assert h_ref.grad is not None and h_tiled.grad is not None
    assert w_ref.grad is not None and w_tiled.grad is not None
    assert b_ref.grad is not None and b_tiled.grad is not None
    assert torch.allclose(h_tiled.grad, h_ref.grad, atol=1e-2, rtol=1e-2)
    assert torch.allclose(w_tiled.grad, w_ref.grad, atol=1e-2, rtol=1e-2)
    assert torch.allclose(b_tiled.grad, b_ref.grad, atol=1e-2, rtol=1e-2)
