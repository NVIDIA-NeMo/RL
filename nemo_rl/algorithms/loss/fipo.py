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
"""Future-KL Influenced Policy Optimization (https://arxiv.org/abs/2603.19835)."""

import math
from collections.abc import Sequence
from typing import Optional, Self

import numpy as np
import torch
from pydantic import BaseModel, Field, model_validator

from nemo_rl.data.multimodal_utils import PackedTensor
from nemo_rl.utils.sequence_lengths import CpuIntTuple, to_cpu_int_tuple


class FIPOLossConfig(BaseModel, extra="allow", strict=True, allow_inf_nan=False):
    """Control the discounted future log-ratio and detached actor weights."""

    enabled: bool = False
    decay_rate: float = Field(default=32.0, gt=0.0)
    clip_range: Optional[float] = Field(default=0.2, ge=0.0)
    clip_high_only: bool = False
    safety_threshold: Optional[float] = Field(default=1.2, gt=0.0)
    safety_min_weight: float = Field(default=0.5, ge=0.0, le=1.0)
    dual_clip_participation_mask: bool = True
    max_future_kl: float = Field(default=20.0, gt=0.0)
    chunk_size: int = Field(default=128, gt=0)

    @model_validator(mode="after")
    def validate_clipping(self) -> Self:
        if self.clip_high_only and self.clip_range is None:
            raise ValueError(
                "fipo.clip_high_only=true requires fipo.clip_range to be set."
            )
        return self


def _boundaries(cu_seqlens: object) -> CpuIntTuple:
    if isinstance(cu_seqlens, torch.Tensor):
        if cu_seqlens.ndim != 1 or cu_seqlens.dtype not in (
            torch.int8,
            torch.int16,
            torch.int32,
            torch.int64,
            torch.uint8,
        ):
            raise ValueError("cu_seqlens must be a 1D integer tensor.")
    elif not isinstance(cu_seqlens, Sequence) or any(
        not isinstance(v, int) or isinstance(v, bool) for v in cu_seqlens
    ):
        raise ValueError("cu_seqlens must be a sequence of integers.")
    bounds = to_cpu_int_tuple(cu_seqlens)
    if (
        len(bounds) < 2
        or bounds[0] != 0
        or any(b < a for a, b in zip(bounds, bounds[1:]))
    ):
        raise ValueError(
            "cu_seqlens must contain at least two non-decreasing boundaries starting at 0."
        )
    return bounds


def fipo_target_boundaries(
    cu_seqlens: PackedTensor | torch.Tensor | Sequence[int] | list[torch.Tensor],
    *,
    length: int,
) -> CpuIntTuple:
    """Align physical packed boundaries with the loss's shifted target mask.

    Args:
        cu_seqlens: Cumulative physical or target lengths for one packed row.
        length: Number of target positions after shifting.

    Returns:
        Cumulative offsets in the shifted target layout.
    """
    if isinstance(cu_seqlens, PackedTensor):
        cu_seqlens = cu_seqlens.as_tensor()
        if cu_seqlens is None:
            raise ValueError("FIPO requires nonempty packed cu_seqlens.")
    elif isinstance(cu_seqlens, list) and len(cu_seqlens) == 1:
        cu_seqlens = cu_seqlens[0]
    if (
        isinstance(cu_seqlens, torch.Tensor)
        and cu_seqlens.ndim == 2
        and cu_seqlens.shape[0] == 1
    ):
        cu_seqlens = cu_seqlens[0]
    bounds = _boundaries(cu_seqlens)
    if bounds[-1] == length + 1:
        # Target column t corresponds to physical token t + 1, including masked starts.
        return tuple(max(0, offset - 1) for offset in bounds)
    if bounds[-1] != length:
        raise ValueError(
            f"Packed cu_seqlens must end at {length} targets or {length + 1} tokens."
        )
    return bounds


def compute_discounted_future_kl(
    log_ratio: torch.Tensor,
    *,
    response_mask: torch.Tensor,
    decay_rate: float,
    chunk_size: int,
    participation_mask: torch.Tensor | None = None,
    cu_seqlens: torch.Tensor | Sequence[int] | None = None,
) -> torch.Tensor:
    """Sum discounted log-ratios from each response token through its segment end.

    Args:
        log_ratio: Current minus previous log probabilities, shaped [B, L].
        response_mask: Positive entries select output positions.
        decay_rate: Discount half-life in tokens.
        chunk_size: Maximum width of a triangular discount block.
        participation_mask: Optional contributor subset, preserving token distances.
        cu_seqlens: Optional segment boundaries for a single packed row.

    Returns:
        Discounted suffix sums in float32 or float64, zero outside the response.
    """
    if log_ratio.ndim != 2 or response_mask.shape != log_ratio.shape:
        raise ValueError("log_ratio and response_mask must have the same 2D shape.")
    if participation_mask is not None and participation_mask.shape != log_ratio.shape:
        raise ValueError("participation_mask must match log_ratio.shape.")
    if isinstance(decay_rate, bool) or not math.isfinite(decay_rate) or decay_rate <= 0:
        raise ValueError("decay_rate must be finite and positive.")
    if (
        isinstance(chunk_size, bool)
        or not isinstance(chunk_size, int)
        or chunk_size <= 0
    ):
        raise ValueError("chunk_size must be a positive integer.")

    batch, length = log_ratio.shape
    bounds: CpuIntTuple = (0, length)
    if cu_seqlens is not None:
        bounds = _boundaries(cu_seqlens)
        if batch != 1 or bounds[-1] != length:
            raise ValueError(
                f"cu_seqlens requires one packed row and must end at {length}."
            )

    compute_dtype = torch.float64 if log_ratio.dtype == torch.float64 else torch.float32
    with torch.autocast(device_type=log_ratio.device.type, enabled=False):
        result = torch.empty_like(log_ratio, dtype=compute_dtype)
        if batch == 0 or length == 0:
            return result
        active = response_mask > 0
        contrib_mask = (
            active if participation_mask is None else active & (participation_mask > 0)
        )
        delta = torch.where(contrib_mask, log_ratio.to(compute_dtype), 0.0)

        # Row n discounts the incoming suffix just beyond an n-token block.
        width = min(chunk_size, length)
        positions = torch.arange(width + 1, device=delta.device, dtype=compute_dtype)
        dist = positions[:, None] - positions[None, :width]
        log_gamma = max(
            -math.log(2.0) / float(decay_rate), -torch.finfo(compute_dtype).max
        )
        kernel = (dist.clamp_min(0) * log_gamma).exp().tril()
        for start, end in zip(bounds, bounds[1:]):
            carry = delta.new_zeros((batch, 1))
            for right in range(end, start, -width):
                left = max(start, right - width)
                n = right - left
                block = delta[:, left:right] @ kernel[:n, :n] + carry * kernel[n, :n]
                result[:, left:right] = block
                carry = block[:, :1]
        return result.masked_fill(~active, 0.0)


def _inward_bound(bound: float, dtype: torch.dtype) -> float:
    """Round a weight limit toward one if a float32 cast widens the interval."""
    if dtype == torch.float64:
        return bound
    rounded = np.float32(bound)
    if (bound > 1 and float(rounded) > bound) or (bound < 1 and float(rounded) < bound):
        return float(np.nextafter(rounded, np.float32(1.0)))
    return float(rounded)


@torch.no_grad()
def compute_fipo_influence(
    curr_logprobs: torch.Tensor,
    *,
    prev_logprobs: torch.Tensor,
    advantages: torch.Tensor,
    mask: torch.Tensor,
    cfg: FIPOLossConfig,
    ratio_clip_c: float | None = None,
    cu_seqlens: torch.Tensor | Sequence[int] | None = None,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Return detached FIPO actor weights and per-token diagnostics.

    Args:
        curr_logprobs: Current policy log probabilities, shaped [B, L].
        prev_logprobs: Previous policy log probabilities.
        advantages: Token advantages for the high-ratio safety clamp.
        mask: Positive entries select valid response tokens.
        cfg: Discount, clipping and safety settings.
        ratio_clip_c: Optional dual-clip participation threshold.
        cu_seqlens: Optional cumulative target lengths for a single packed row.

    Returns:
        Float32 or float64 multipliers and per-token statistics in the same layout.
    """
    if curr_logprobs.ndim != 2 or any(
        x.shape != curr_logprobs.shape for x in (prev_logprobs, advantages, mask)
    ):
        raise ValueError(
            "curr_logprobs, prev_logprobs, advantages and mask must have the same 2D shape."
        )
    if ratio_clip_c is not None and (
        isinstance(ratio_clip_c, bool)
        or not math.isfinite(ratio_clip_c)
        or ratio_clip_c <= 1
    ):
        raise ValueError("ratio_clip_c must be finite and greater than 1.")

    compute_dtype = (
        torch.float64 if curr_logprobs.dtype == torch.float64 else torch.float32
    )
    with torch.autocast(device_type=curr_logprobs.device.type, enabled=False):
        active = mask > 0
        safe_curr = torch.where(active, curr_logprobs.to(compute_dtype), 0.0)
        safe_prev = torch.where(active, prev_logprobs.to(compute_dtype), 0.0)
        safe_advantages = torch.where(active, advantages.to(compute_dtype), 0.0)
        log_ratio = (safe_curr - safe_prev).clamp(-20.0, 20.0)
        # Compare in log space so exp(log(c)) cannot round past the threshold.
        participating = None
        if cfg.dual_clip_participation_mask and ratio_clip_c is not None:
            participating = log_ratio <= math.log(ratio_clip_c)

        future_kl = compute_discounted_future_kl(
            log_ratio,
            response_mask=active,
            decay_rate=cfg.decay_rate,
            participation_mask=participating,
            chunk_size=cfg.chunk_size,
            cu_seqlens=cu_seqlens,
        )
        # Reserve exponent headroom for the rollout correction and actor loss.
        limits = torch.finfo(compute_dtype)
        exp_lower = max(-cfg.max_future_kl, math.log(limits.tiny))
        exp_upper = min(cfg.max_future_kl, 0.5 * math.log(limits.max))
        raw_weight = future_kl.clamp(min=exp_lower, max=exp_upper).exp()
        if cfg.clip_range is not None:
            lower = 1.0 if cfg.clip_high_only else max(0.0, 1.0 - cfg.clip_range)
            lower = _inward_bound(lower, compute_dtype)
            upper = _inward_bound(min(1.0 + cfg.clip_range, limits.max), compute_dtype)
            clipped = active & ((raw_weight < lower) | (raw_weight > upper))
            weight = raw_weight.clamp(min=lower, max=upper)
        else:
            clipped = torch.zeros_like(active)
            weight = raw_weight

        if cfg.safety_threshold is not None:
            safety_triggered = (
                active
                & (safe_advantages < 0)
                & (log_ratio > math.log(cfg.safety_threshold))
            )
            weight = torch.where(
                safety_triggered,
                weight.clamp(
                    min=_inward_bound(cfg.safety_min_weight, compute_dtype), max=1.0
                ),
                weight,
            )
        else:
            safety_triggered = torch.zeros_like(active)

        weight = torch.where(active, weight, 1.0)
        return weight, {
            "future_kl": future_kl,
            "influence_weight": weight,
            "safety_triggered": safety_triggered,
            "clipped": clipped,
        }
