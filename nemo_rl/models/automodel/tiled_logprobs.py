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

"""Tiled output projection and selected-token log-probability autograd for Automodel.

Avoids materializing full ``[B, S, V]`` logits and ``[B, S, V]`` backward
gradients during long-context FSDP2/AutoModel GRPO training by tiling the
``lm_head`` linear projection and FP32 log-softmax across sequence chunks of
``chunk_size`` tokens.
"""

from contextlib import contextmanager
from typing import Any, Generator

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributed.tensor import DTensor


class TiledLinearLogprobFunction(torch.autograd.Function):
    """Fused tiled ``lm_head`` projection + selected-token log-softmax.

    Computes ``log_softmax(linear(hidden_states, weight, bias).float() / temperature, dim=-1)``
    gathered at ``target_ids`` without ever materializing a full ``[B, T, V]``
    tensor in forward or backward. Peak memory scales with ``O(B * chunk_size * V)``
    instead of ``O(B * T * V)``.
    """

    @staticmethod
    def forward(
        ctx: Any,
        hidden_states: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor | None,
        target_ids: torch.Tensor,
        chunk_size: int,
        temperature: float,
    ) -> torch.Tensor:
        if chunk_size <= 0:
            raise ValueError(f"chunk_size must be positive, got {chunk_size}")
        if temperature <= 0.0:
            raise ValueError(f"temperature must be positive, got {temperature}")

        batch_size, seq_len, _ = hidden_states.shape
        device_type = hidden_states.device.type
        autocast_enabled = torch.is_autocast_enabled(device_type)
        autocast_dtype = (
            torch.get_autocast_dtype(device_type) if autocast_enabled else None
        )

        logprobs = torch.empty(
            (batch_size, seq_len), dtype=torch.float32, device=hidden_states.device
        )
        row_max = torch.empty(
            (batch_size, seq_len), dtype=torch.float32, device=hidden_states.device
        )
        lse_shifted = torch.empty(
            (batch_size, seq_len), dtype=torch.float32, device=hidden_states.device
        )

        with torch.no_grad():
            for start in range(0, seq_len, chunk_size):
                end = min(start + chunk_size, seq_len)
                logits_tile = F.linear(
                    hidden_states[:, start:end, :].contiguous(), weight, bias
                ).float()
                if temperature != 1.0:
                    logits_tile.div_(temperature)
                row_max_tile = logits_tile.amax(dim=-1, keepdim=True)
                shifted_tile = logits_tile - row_max_tile
                lse_tile = torch.logsumexp(shifted_tile, dim=-1, keepdim=True)
                target_tile = target_ids[:, start:end].unsqueeze(-1)
                target_shifted = shifted_tile.gather(-1, target_tile)
                logprobs[:, start:end] = (target_shifted - lse_tile).squeeze(-1)
                row_max[:, start:end] = row_max_tile.squeeze(-1)
                lse_shifted[:, start:end] = lse_tile.squeeze(-1)

        ctx.save_for_backward(
            hidden_states, weight, bias, target_ids, row_max, lse_shifted
        )
        ctx.chunk_size = chunk_size
        ctx.temperature = temperature
        ctx.device_type = device_type
        ctx.autocast_enabled = autocast_enabled
        ctx.autocast_dtype = autocast_dtype
        return logprobs

    @staticmethod
    def backward(ctx: Any, *grad_outputs: Any) -> Any:
        (grad_logprobs,) = grad_outputs
        hidden_states, weight, bias, target_ids, row_max, lse_shifted = (
            ctx.saved_tensors
        )
        chunk_size: int = ctx.chunk_size
        temperature: float = ctx.temperature
        device_type: str = ctx.device_type
        autocast_enabled: bool = ctx.autocast_enabled
        autocast_dtype: torch.dtype | None = ctx.autocast_dtype
        _, seq_len, hidden_dim = hidden_states.shape
        vocab_size = weight.shape[0]

        need_dh = ctx.needs_input_grad[0]
        need_dw = ctx.needs_input_grad[1]
        need_db = bias is not None and ctx.needs_input_grad[2]

        d_hidden = torch.empty_like(hidden_states) if need_dh else None
        d_weight = torch.zeros_like(weight, dtype=torch.float32) if need_dw else None
        d_bias = torch.zeros_like(bias, dtype=torch.float32) if need_db else None

        with (
            torch.no_grad(),
            torch.amp.autocast(
                device_type=device_type,
                enabled=autocast_enabled,
                dtype=autocast_dtype,
            ),
        ):
            for start in range(0, seq_len, chunk_size):
                end = min(start + chunk_size, seq_len)
                g_tile = grad_logprobs[:, start:end].float()
                h_tile = hidden_states[:, start:end, :].contiguous()
                logits_raw = F.linear(h_tile, weight, bias)
                proj_dtype = logits_raw.dtype
                logits_tile = logits_raw.float()
                if temperature != 1.0:
                    logits_tile.div_(temperature)
                shifted_tile = logits_tile - row_max[:, start:end].unsqueeze(-1)
                probs_tile = torch.exp(
                    shifted_tile - lse_shifted[:, start:end].unsqueeze(-1)
                )
                d_logits = -g_tile.unsqueeze(-1) * probs_tile
                d_logits.scatter_add_(
                    -1,
                    target_ids[:, start:end].unsqueeze(-1),
                    g_tile.unsqueeze(-1),
                )
                if temperature != 1.0:
                    d_logits.div_(temperature)

                if d_bias is not None:
                    d_bias.add_(d_logits.sum(dim=(0, 1)))

                d_logits_cast = d_logits.to(proj_dtype)
                if d_hidden is not None:
                    weight_proj = (
                        weight if weight.dtype == proj_dtype else weight.to(proj_dtype)
                    )
                    d_hidden[:, start:end, :] = torch.matmul(
                        d_logits_cast, weight_proj
                    ).to(hidden_states.dtype)
                if d_weight is not None:
                    h_tile_proj = (
                        h_tile if h_tile.dtype == proj_dtype else h_tile.to(proj_dtype)
                    )
                    d_weight.add_(
                        torch.matmul(
                            d_logits_cast.reshape(-1, vocab_size).t(),
                            h_tile_proj.reshape(-1, hidden_dim),
                        )
                    )

        return (
            d_hidden,
            d_weight.to(weight.dtype) if d_weight is not None else None,
            d_bias.to(bias.dtype) if d_bias is not None else None,
            None,
            None,
            None,
        )


def tiled_linear_logprobs(
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    target_ids: torch.Tensor,
    *,
    chunk_size: int,
    temperature: float = 1.0,
) -> torch.Tensor:
    """Compute selected-token log-probabilities via tiled output projection."""
    result = TiledLinearLogprobFunction.apply(
        hidden_states, weight, bias, target_ids, chunk_size, temperature
    )
    assert isinstance(result, torch.Tensor)
    return result


def is_plain_linear_lm_head(lm_head: Any) -> bool:
    """Return True for plain or FSDP2-wrapped ``nn.Linear`` heads.

    Matches ``nn.Linear`` (including FSDP2 ``FSDPLinear``) whose ``forward``
    has not been overridden by a custom subclass or instance hook.
    """
    return (
        isinstance(lm_head, nn.Linear)
        and type(lm_head).forward is nn.Linear.forward
        and "forward" not in lm_head.__dict__
    )


@contextmanager
def tiled_lm_head_logprobs_context(
    model: nn.Module,
    target_ids: torch.Tensor,
    *,
    chunk_size: int,
    temperature: float = 1.0,
) -> Generator[dict[str, torch.Tensor | None], None, None]:
    """Temporarily replace ``model.lm_head.forward`` with tiled logprob projection.

    Replacing ``lm_head.forward`` as an instance attribute runs *inside* any
    FSDP2 ``forward_pre_hook`` / ``forward_hook`` on ``lm_head``: FSDP2
    all-gathers ``lm_head.weight`` before forward and backward and
    reduce-scatters ``lm_head.weight.grad`` automatically.

    If ``model.lm_head`` is not a plain ``nn.Linear`` (or FSDP2-wrapped
    ``FSDPLinear``) or its weight inside ``forward`` is still a ``DTensor``
    (e.g. tensor-parallel sharded), the original ``lm_head.forward`` runs
    unchanged and ``captured["token_logprobs"]`` stays ``None`` so the caller
    falls back seamlessly to the dense path.
    """
    captured: dict[str, torch.Tensor | None] = {"token_logprobs": None}
    lm_head = getattr(model, "lm_head", None)
    if not is_plain_linear_lm_head(lm_head):
        yield captured
        return

    assert isinstance(lm_head, nn.Linear)
    orig_forward = lm_head.forward

    def _tiled_forward(hidden_states: torch.Tensor) -> torch.Tensor:
        if captured["token_logprobs"] is not None:
            return orig_forward(hidden_states)
        weight = lm_head.weight
        bias = lm_head.bias
        if isinstance(weight, DTensor) or (
            bias is not None and isinstance(bias, DTensor)
        ):
            return orig_forward(hidden_states)

        target_len = target_ids.shape[1]
        if hidden_states.ndim != 3 or hidden_states.shape[1] < target_len:
            return orig_forward(hidden_states)

        targets_on_dev = target_ids.to(hidden_states.device)
        token_logprobs = tiled_linear_logprobs(
            hidden_states[:, :target_len, :],
            weight,
            bias,
            targets_on_dev,
            chunk_size=chunk_size,
            temperature=temperature,
        )
        captured["token_logprobs"] = token_logprobs
        return token_logprobs

    lm_head.forward = _tiled_forward  # type: ignore[method-assign]
    try:
        yield captured
    finally:
        lm_head.__dict__.pop("forward", None)
