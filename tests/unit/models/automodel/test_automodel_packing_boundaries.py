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

"""Tests for native AutoModel packed-sequence boundary isolation (#4167)."""

import copy
from types import SimpleNamespace
from typing import Any

import pytest
import torch
import torch.nn as nn

try:
    import nemo_automodel  # noqa: F401
except ImportError:
    pytest.skip("nemo_automodel not available", allow_module_level=True)

from nemo_rl.models.automodel.data import ProcessedInputs
from nemo_rl.models.automodel.train import (
    _build_model_batch,
    model_forward,
    prepare_model_forward,
)
from nemo_rl.models.huggingface.common import get_flash_attention_kwargs

pytestmark = pytest.mark.automodel


class _DummyModel(nn.Module):
    def __init__(
        self,
        attn: str | None = None,
        model_type: str | None = None,
        *,
        uses_hf_attention: bool = False,
        supports_thd: bool | None = None,
        supports_sequence_packing: bool | None = None,
    ):
        super().__init__()
        if attn is not None:
            self.backend = SimpleNamespace(attn=attn)
        if model_type is not None:
            self.config = SimpleNamespace(model_type=model_type)
        if uses_hf_attention:
            self._uses_hf_attention = True
        if supports_thd is not None:
            self.supports_thd = supports_thd
        if supports_sequence_packing is not None:
            self.supports_sequence_packing = supports_sequence_packing

    def forward(self, input_ids: torch.Tensor, **kwargs: Any) -> dict[str, Any]:
        return {"input_ids": input_ids, **kwargs}


def test_build_model_batch_translates_flash_attn_kwargs_for_native_te_backend():
    """Native AutoModel TE models receive top-level THD kwargs instead of flash_attn_kwargs."""
    model = _DummyModel(attn="te", model_type="nemotron_h")
    lengths = torch.tensor([5, 7])
    flash_kwargs = get_flash_attention_kwargs(lengths)
    processed = ProcessedInputs(
        input_ids=torch.arange(12).unsqueeze(0),
        position_ids=torch.cat([torch.arange(5), torch.arange(7)]).unsqueeze(0),
        flash_attn_kwargs=flash_kwargs,  # type: ignore[arg-type]
        seq_len=12,
    )

    batch = _build_model_batch(
        model, processed, allow_flash_attn_args=True, clone_model_tensors=False
    )

    assert "flash_attn_kwargs" not in batch
    assert batch["qkv_format"] == "thd"
    assert torch.equal(batch["cu_seqlens"], torch.tensor([0, 5, 12], dtype=torch.int32))
    assert torch.equal(batch["cu_seqlens_padded"], batch["cu_seqlens"])
    assert batch["max_seqlen"] == 7
    assert torch.equal(batch["padding_mask"], torch.zeros((1, 12), dtype=torch.bool))


def test_build_model_batch_handles_trailing_min_seq_len_padding():
    """Trailing min_seq_len pad gets its own segment and True entries in padding_mask."""
    model = _DummyModel(attn="te", model_type="nemotron_h")
    lengths = torch.tensor([4, 6])
    flash_kwargs = get_flash_attention_kwargs(lengths)
    total_len = 16  # 6 trailing pad tokens
    processed = ProcessedInputs(
        input_ids=torch.arange(total_len).unsqueeze(0),
        position_ids=torch.zeros((1, total_len), dtype=torch.long),
        flash_attn_kwargs=flash_kwargs,  # type: ignore[arg-type]
        seq_len=total_len,
    )

    batch = _build_model_batch(
        model, processed, allow_flash_attn_args=True, clone_model_tensors=False
    )

    assert torch.equal(
        batch["cu_seqlens"], torch.tensor([0, 4, 10, 16], dtype=torch.int32)
    )
    assert batch["max_seqlen"] == 6
    expected_pad_mask = torch.cat(
        [torch.zeros(10, dtype=torch.bool), torch.ones(6, dtype=torch.bool)]
    ).unsqueeze(0)
    assert torch.equal(batch["padding_mask"], expected_pad_mask)

    # Verify Mamba's seq_idx derivation isolates trajectory 0, trajectory 1, and trailing pad.
    positions = torch.arange(total_len)
    seq_idx = torch.searchsorted(batch["cu_seqlens"][1:], positions, right=True)
    assert torch.equal(seq_idx[:4], torch.zeros(4, dtype=torch.long))
    assert torch.equal(seq_idx[4:10], torch.ones(6, dtype=torch.long))
    assert torch.equal(seq_idx[10:], torch.full((6,), 2, dtype=torch.long))


def test_build_model_batch_preserves_hf_and_rejects_unsupported_native_backend():
    """HF models keep flash_attn_kwargs; unsupported native AutoModel backends fail loudly."""
    lengths = torch.tensor([4, 4])
    flash_kwargs = get_flash_attention_kwargs(lengths)
    processed = ProcessedInputs(
        input_ids=torch.arange(8).unsqueeze(0),
        position_ids=torch.zeros((1, 8), dtype=torch.long),
        flash_attn_kwargs=flash_kwargs,  # type: ignore[arg-type]
        seq_len=8,
    )

    # Plain HF model (no native AutoModel backend) keeps nested flash_attn_kwargs.
    hf_model = _DummyModel(attn=None, model_type="llama")
    hf_batch = _build_model_batch(
        hf_model, processed, allow_flash_attn_args=True, clone_model_tensors=False
    )
    assert hf_batch["flash_attn_kwargs"] is flash_kwargs
    assert "qkv_format" not in hf_batch

    # allow_flash_attn_args=False drops packing kwargs for native TE models too.
    te_model = _DummyModel(attn="te", model_type="nemotron_h")
    no_fa_batch = _build_model_batch(
        te_model, processed, allow_flash_attn_args=False, clone_model_tensors=False
    )
    assert "flash_attn_kwargs" not in no_fa_batch
    assert "qkv_format" not in no_fa_batch

    # Native dense model dispatching through HF attention keeps flash_attn_kwargs.
    hf_dispatched_native = _DummyModel(
        attn="sdpa", model_type="qwen3", uses_hf_attention=True
    )
    hf_native_batch = _build_model_batch(
        hf_dispatched_native,
        processed,
        allow_flash_attn_args=True,
        clone_model_tensors=False,
    )
    assert hf_native_batch["flash_attn_kwargs"] is flash_kwargs
    assert "qkv_format" not in hf_native_batch

    # Production-loaded native TE models (NemotronH, Qwen3-MoE, DeepSeek-V3) carry
    # supports_thd=False (reserved for custom non-TE THD paths) alongside
    # supports_sequence_packing=True; they must translate to THD rather than fail.
    for mt in ("nemotron_h", "qwen3_moe", "deepseek_v3"):
        prod_te_model = _DummyModel(
            attn="te",
            model_type=mt,
            supports_thd=False,
            supports_sequence_packing=True,
        )
        prod_batch = _build_model_batch(
            prod_te_model,
            processed,
            allow_flash_attn_args=True,
            clone_model_tensors=False,
        )
        assert prod_batch["qkv_format"] == "thd"
        assert "flash_attn_kwargs" not in prod_batch

    # Native AutoModel model declaring supports_sequence_packing=False fails loudly.
    unsupported_sp_model = _DummyModel(
        attn="te", model_type="custom_native", supports_sequence_packing=False
    )
    with pytest.raises(ValueError, match="supports_sequence_packing=False"):
        _build_model_batch(
            unsupported_sp_model,
            processed,
            allow_flash_attn_args=True,
            clone_model_tensors=False,
        )

    # Native AutoModel models whose recurrent/linear layers require 3D BSHD fail loudly.
    for mt in ("qwen3_next", "qwen3_5", "qwen3_5_moe"):
        bshd_only_model = _DummyModel(attn="te", model_type=mt)
        with pytest.raises(ValueError, match=mt):
            _build_model_batch(
                bshd_only_model,
                processed,
                allow_flash_attn_args=True,
                clone_model_tensors=False,
            )

    # Native AutoModel model with non-TE attention (e.g. sdpa) raises with exact config path.
    sdpa_model = _DummyModel(attn="sdpa", model_type="nemotron_h")
    with pytest.raises(
        ValueError, match="policy.automodel_cfg.automodel_kwargs.backend.attn='te'"
    ):
        _build_model_batch(
            sdpa_model, processed, allow_flash_attn_args=True, clone_model_tensors=False
        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for TE")
def test_nemotron_h_packed_forward_and_backward_isolates_trajectories():
    """End-to-end NemotronH TE packing through prepare_model_forward isolates trajectories."""
    try:
        from nemo_automodel.components.models.common import BackendConfig
        from nemo_automodel.components.models.nemotron_v3.model import (
            NemotronHForCausalLM,
        )
        from transformers import NemotronHConfig
    except ImportError:
        pytest.skip("NemotronH or Transformer Engine not available")

    torch.manual_seed(42)
    cfg = NemotronHConfig(
        vocab_size=256,
        hidden_size=256,
        intermediate_size=512,
        num_hidden_layers=2,
        hybrid_override_pattern="**",
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=64,
        dtype="bfloat16",
        use_cache=False,
    )
    backend = BackendConfig(attn="te", linear="torch", rms_norm="torch")
    model_packed = NemotronHForCausalLM(cfg, backend=backend).to(
        device="cuda", dtype=torch.bfloat16
    )
    model_sep = copy.deepcopy(model_packed)

    len_a, len_b, pad_tail = 37, 29, 14
    total_len = len_a + len_b + pad_tail
    seq_a = torch.randint(1, 256, (1, len_a), device="cuda")
    seq_a_changed = torch.randint(1, 256, (1, len_a), device="cuda")
    seq_b = torch.randint(1, 256, (1, len_b), device="cuda")
    pad = torch.zeros((1, pad_tail), device="cuda", dtype=torch.long)

    pos_a = torch.arange(len_a, device="cuda").unsqueeze(0)
    pos_b = torch.arange(len_b, device="cuda").unsqueeze(0)
    packed_pos = torch.cat(
        [pos_a, pos_b, torch.zeros((1, pad_tail), device="cuda", dtype=torch.long)],
        dim=1,
    )
    flash_kwargs = get_flash_attention_kwargs(
        torch.tensor([len_a, len_b], device="cuda")
    )

    def _run_packed(first_seq: torch.Tensor) -> torch.Tensor:
        packed_ids = torch.cat([first_seq, seq_b, pad], dim=1)
        processed = ProcessedInputs(
            input_ids=packed_ids,
            position_ids=packed_pos,
            flash_attn_kwargs=flash_kwargs,  # type: ignore[arg-type]
            seq_len=total_len,
        )
        prepared = prepare_model_forward(
            model_packed,
            processed,
            device_mesh=None,
            cp_size=1,
            padding_token_id=0,
            allow_flash_attn_args=True,
        )
        return model_forward(model_packed, prepared.model_batch).logits

    with torch.no_grad():
        out_packed = _run_packed(seq_a)
        out_changed = _run_packed(seq_a_changed)
        out_a_sep = model_sep(
            input_ids=seq_a, position_ids=pos_a, use_cache=False
        ).logits
        out_b_sep = model_sep(
            input_ids=seq_b, position_ids=pos_b, use_cache=False
        ).logits

    assert out_packed.shape == (1, total_len, 256)
    assert torch.equal(
        out_packed[:, len_a : len_a + len_b], out_changed[:, len_a : len_a + len_b]
    )
    assert torch.equal(out_packed[:, :len_a], out_a_sep)
    assert torch.equal(out_packed[:, len_a : len_a + len_b], out_b_sep)

    # Backward gradient parity against separate forward/backward passes.
    out_p = _run_packed(seq_a)
    loss_p = (
        out_p[:, :len_a].float().mean() + out_p[:, len_a : len_a + len_b].float().mean()
    )
    loss_p.backward()

    loss_s = (
        model_sep(input_ids=seq_a, position_ids=pos_a, use_cache=False)
        .logits.float()
        .mean()
        + model_sep(input_ids=seq_b, position_ids=pos_b, use_cache=False)
        .logits.float()
        .mean()
    )
    loss_s.backward()

    assert torch.allclose(loss_p.detach(), loss_s.detach(), atol=1e-5, rtol=1e-5)
    for (name, p_packed), (_, p_sep) in zip(
        model_packed.named_parameters(), model_sep.named_parameters(), strict=True
    ):
        if p_packed.grad is None and p_sep.grad is None:
            continue
        assert p_packed.grad is not None and p_sep.grad is not None, name
        assert torch.allclose(
            p_packed.grad.float(), p_sep.grad.float(), atol=1e-2, rtol=1e-2
        ), name


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for TE")
def test_nemotron_h_hybrid_mamba_and_attention_isolates_trajectories(
    monkeypatch: pytest.MonkeyPatch,
):
    """Hybrid M*M NemotronH (Mamba + TE Attention) isolates both attention and Mamba state."""
    import sys
    import types

    try:
        from nemo_automodel.components.models.common import BackendConfig
        from nemo_automodel.components.models.nemotron_v3.model import (
            NemotronHForCausalLM,
        )
        from transformers import NemotronHConfig
    except ImportError:
        pytest.skip("NemotronH or Transformer Engine not available")

    captured_seq_idxs: list[torch.Tensor | None] = []
    try:
        import mamba_ssm.ops.triton.ssd_combined as ssd_mod  # noqa: F401

        real_ssd = ssd_mod.mamba_split_conv1d_scan_combined

        def _wrapped_ssd(*args: Any, **kwargs: Any) -> torch.Tensor:
            captured_seq_idxs.append(kwargs.get("seq_idx"))
            return real_ssd(*args, **kwargs)

        monkeypatch.setattr(ssd_mod, "mamba_split_conv1d_scan_combined", _wrapped_ssd)
    except ImportError:
        # Exercise the real NemotronV3Mamba2Mixer.forward seq_idx construction with a
        # faithful seq_idx-isolated causal recurrence when mamba_ssm is not installed.
        def _stub_ssd(zxbcdt: torch.Tensor, *args: Any, **kwargs: Any) -> torch.Tensor:
            seq_idx = kwargs.get("seq_idx")
            captured_seq_idxs.append(seq_idx)
            # zxbcdt: [B, T, d_proj]; first d_inner = nheads * headdim channels are z/x.
            bsz, seqlen, _ = zxbcdt.shape
            nheads = 4
            headdim = kwargs["headdim"]
            x = zxbcdt[..., : nheads * headdim]
            if seq_idx is None:
                return torch.cumsum(x, dim=1) / max(seqlen, 1)
            out = torch.empty_like(x)
            for b in range(bsz):
                for seg in torch.unique(seq_idx[b]):
                    mask = seq_idx[b] == seg
                    seg_x = x[b, mask]
                    out[b, mask] = torch.cumsum(seg_x, dim=0) / max(seg_x.shape[0], 1)
            return out

        for mod_name in (
            "mamba_ssm",
            "mamba_ssm.ops",
            "mamba_ssm.ops.triton",
            "mamba_ssm.ops.triton.ssd_combined",
        ):
            mod = types.ModuleType(mod_name)
            if mod_name.endswith(".ssd_combined"):
                mod.mamba_split_conv1d_scan_combined = _stub_ssd  # type: ignore[attr-defined]
            monkeypatch.setitem(sys.modules, mod_name, mod)

    torch.manual_seed(42)
    cfg = NemotronHConfig(
        vocab_size=256,
        hidden_size=256,
        intermediate_size=512,
        num_hidden_layers=3,
        hybrid_override_pattern="M*M",
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=64,
        mamba_num_heads=4,
        mamba_head_dim=64,
        ssm_state_size=64,
        conv_kernel=4,
        n_groups=1,
        chunk_size=64,
        expand=2,
        dtype="bfloat16",
        use_cache=False,
    )
    backend = BackendConfig(attn="te", linear="torch", rms_norm="torch")
    model = NemotronHForCausalLM(cfg, backend=backend).to(
        device="cuda", dtype=torch.bfloat16
    )

    len_a, len_b, pad_tail = 23, 19, 8
    total_len = len_a + len_b + pad_tail
    seq_a = torch.randint(1, 256, (1, len_a), device="cuda")
    seq_a_changed = torch.randint(1, 256, (1, len_a), device="cuda")
    seq_b = torch.randint(1, 256, (1, len_b), device="cuda")
    pad = torch.zeros((1, pad_tail), device="cuda", dtype=torch.long)
    packed_pos = torch.cat(
        [
            torch.arange(len_a, device="cuda").unsqueeze(0),
            torch.arange(len_b, device="cuda").unsqueeze(0),
            torch.zeros((1, pad_tail), device="cuda", dtype=torch.long),
        ],
        dim=1,
    )
    flash_kwargs = get_flash_attention_kwargs(
        torch.tensor([len_a, len_b], device="cuda")
    )

    def _run_packed(first_seq: torch.Tensor) -> torch.Tensor:
        processed = ProcessedInputs(
            input_ids=torch.cat([first_seq, seq_b, pad], dim=1),
            position_ids=packed_pos,
            flash_attn_kwargs=flash_kwargs,  # type: ignore[arg-type]
            seq_len=total_len,
        )
        prepared = prepare_model_forward(
            model,
            processed,
            device_mesh=None,
            cp_size=1,
            padding_token_id=0,
            allow_flash_attn_args=True,
        )
        return model_forward(model, prepared.model_batch).logits

    with torch.no_grad():
        out_packed = _run_packed(seq_a)
        out_changed = _run_packed(seq_a_changed)

    # Both Mamba layers received non-None seq_idx isolating trajectory 0, trajectory 1, and pad.
    assert len(captured_seq_idxs) == 4
    expected_seq_idx = torch.cat(
        [
            torch.zeros(len_a, dtype=torch.int32, device="cuda"),
            torch.ones(len_b, dtype=torch.int32, device="cuda"),
            torch.full((pad_tail,), 2, dtype=torch.int32, device="cuda"),
        ]
    ).unsqueeze(0)
    for seq_idx in captured_seq_idxs:
        assert seq_idx is not None
        assert torch.equal(seq_idx, expected_seq_idx)

    # Changing trajectory 0 has zero effect on trajectory 1 through Mamba + Attention + Mamba.
    assert torch.equal(
        out_packed[:, len_a : len_a + len_b], out_changed[:, len_a : len_a + len_b]
    )

    # Packed-vs-separate forward logits and backward parameter gradient parity
    # on the hybrid M*M stack (excluding trailing padding, identical loss normalization).
    model_sep = copy.deepcopy(model)
    pos_a = torch.arange(len_a, device="cuda").unsqueeze(0)
    pos_b = torch.arange(len_b, device="cuda").unsqueeze(0)

    with torch.no_grad():
        out_a_sep = model_sep(
            input_ids=seq_a, position_ids=pos_a, use_cache=False
        ).logits
        out_b_sep = model_sep(
            input_ids=seq_b, position_ids=pos_b, use_cache=False
        ).logits

    assert torch.allclose(
        out_packed[:, :len_a].float(), out_a_sep.float(), atol=1e-2, rtol=1e-2
    )
    assert torch.allclose(
        out_packed[:, len_a : len_a + len_b].float(),
        out_b_sep.float(),
        atol=1e-2,
        rtol=1e-2,
    )

    model.zero_grad(set_to_none=True)
    model_sep.zero_grad(set_to_none=True)

    out_p = _run_packed(seq_a)
    loss_p = (
        out_p[:, :len_a].float().mean() + out_p[:, len_a : len_a + len_b].float().mean()
    )
    loss_p.backward()

    loss_s = (
        model_sep(input_ids=seq_a, position_ids=pos_a, use_cache=False)
        .logits.float()
        .mean()
        + model_sep(input_ids=seq_b, position_ids=pos_b, use_cache=False)
        .logits.float()
        .mean()
    )
    loss_s.backward()

    assert torch.allclose(loss_p.detach(), loss_s.detach(), atol=1e-2, rtol=1e-2)
    for (name, p_packed), (_, p_sep) in zip(
        model.named_parameters(), model_sep.named_parameters(), strict=True
    ):
        if p_packed.grad is None and p_sep.grad is None:
            continue
        assert p_packed.grad is not None and p_sep.grad is not None, name
        assert torch.allclose(
            p_packed.grad.float(), p_sep.grad.float(), atol=2e-2, rtol=2e-2
        ), name
