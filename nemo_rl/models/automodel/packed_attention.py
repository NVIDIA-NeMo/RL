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

"""Model-specific attention adapters for packed AutoModel microbatches."""

from typing import Any

import torch
from torch import nn

from nemo_rl.models.automodel.data import ProcessedInputs

_QWEN35_MODEL_TYPES = frozenset(
    {"qwen3_5", "qwen3_5_text", "qwen3_5_moe", "qwen3_5_moe_text"}
)


def _squeeze_qwen35_packed_te_inputs(
    _module: nn.Module, args: tuple[Any, ...], kwargs: dict[str, Any]
) -> tuple[tuple[Any, ...], dict[str, Any]] | None:
    # Keep the model inputs batch-major for Gated DeltaNet. Only the TE
    # attention call needs its singleton batch dimension removed for THD.
    if kwargs.get("qkv_format") != "thd":
        return None
    return tuple(arg.squeeze(0) for arg in args), kwargs


def configure_qwen35_packed_attention(model: nn.Module) -> None:
    """Connect NeMo RL's packing metadata to AutoModel's native Qwen3.5."""
    model_type = getattr(getattr(model, "config", None), "model_type", None)
    if model_type not in _QWEN35_MODEL_TYPES or _qwen35_adapter_configured(model):
        return

    # Keep these optional model imports off the generic AutoModel path.
    from nemo_automodel.components.models.qwen3_5.model import (
        Qwen3_5ForCausalLM,
        Qwen3_5ForConditionalGeneration,
    )
    from nemo_automodel.components.models.qwen3_5_moe.model import (
        Qwen3_5MoeForCausalLM,
        Qwen3_5MoeForConditionalGeneration,
    )
    from nemo_automodel.components.models.qwen3_next.layers import (
        Qwen3NextAttention,
    )

    if not isinstance(
        model,
        (
            Qwen3_5ForCausalLM,
            Qwen3_5ForConditionalGeneration,
            Qwen3_5MoeForCausalLM,
            Qwen3_5MoeForConditionalGeneration,
        ),
    ):
        raise ValueError("Qwen3.5 packing requires the native AutoModel model")
    if model.backend.attn != "te" or model.backend.rope_fusion:
        raise ValueError("Qwen3.5 packing requires TE attention and rope_fusion=false")
    for attention in model.modules():
        if isinstance(attention, Qwen3NextAttention):
            attention.attn_module.register_forward_pre_hook(
                _squeeze_qwen35_packed_te_inputs, with_kwargs=True
            )
    model._nemo_rl_qwen35_packed_te = True


def _qwen35_packed_forward_kwargs(processed_inputs: ProcessedInputs) -> dict[str, Any]:
    flash = processed_inputs.flash_attn_kwargs
    cu_seqlens = flash.cu_seqlens_q.to(torch.int32)
    positions = torch.arange(
        processed_inputs.seq_len, dtype=cu_seqlens.dtype, device=cu_seqlens.device
    )
    padding = positions >= cu_seqlens[-1]
    # Native Gated DeltaNet reads 1-based document IDs and ignores ID 0.
    document_ids = torch.searchsorted(cu_seqlens[1:], positions, right=True) + 1
    document_ids = document_ids.masked_fill(padding, 0)
    max_seqlen = flash.max_seqlen_q
    trailing_padding = processed_inputs.seq_len - int(cu_seqlens[-1])
    if trailing_padding:
        # TE THD expects boundaries covering all QKV tokens. Treat the
        # trailing physical padding as its own attention segment.
        cu_seqlens = torch.cat(
            (cu_seqlens, cu_seqlens.new_tensor([processed_inputs.seq_len]))
        )
        max_seqlen = max(max_seqlen, trailing_padding)
    return {
        "_packed_seq_ids": document_ids.unsqueeze(0),
        "padding_mask": padding.unsqueeze(0),
        "cu_seqlens": cu_seqlens,
        "max_seqlen": max_seqlen,
    }


def _qwen35_adapter_configured(model: nn.Module) -> bool:
    return getattr(model, "_nemo_rl_qwen35_packed_te", False) is True


def packed_attention_kwargs(
    model: nn.Module, processed_inputs: ProcessedInputs
) -> dict[str, Any]:
    """Resolve packed attention arguments for the loaded AutoModel policy."""
    if _qwen35_adapter_configured(model):
        return _qwen35_packed_forward_kwargs(processed_inputs)
    return {"flash_attn_kwargs": processed_inputs.flash_attn_kwargs}
