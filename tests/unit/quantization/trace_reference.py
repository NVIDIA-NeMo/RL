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
"""Torch reference for the TRACE NVFP4 fake quantization kernel (tests only)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch

from nemo_rl.quantization.trace import layout as trace_layout


def _shifts(device) -> torch.Tensor:
    return torch.arange(8, dtype=torch.uint8, device=device)


def unpack_fp4_nibbles(packed: torch.Tensor) -> torch.Tensor:
    """``[..., K/2]`` uint8 -> ``[..., K]`` uint8 4-bit codes."""
    if packed.dtype != torch.uint8:
        raise TypeError(f"expected uint8 packed FP4, got {packed.dtype}")
    lo = packed & 0x0F
    hi = packed >> 4
    return torch.stack((lo, hi), dim=-1).flatten(-2)


def pack_fp4_nibbles(codes: torch.Tensor) -> torch.Tensor:
    """``[..., K]`` uint8 4-bit codes -> ``[..., K/2]`` uint8."""
    if codes.shape[-1] % 2:
        raise ValueError(f"last dim must be even, got {codes.shape[-1]}")
    codes = codes.to(torch.uint8)
    return codes[..., 0::2] | (codes[..., 1::2] << 4)


def pack_bits(bits: torch.Tensor) -> torch.Tensor:
    """``[..., K]`` bool/0-1 -> ``[..., K/8]`` uint8 (little-endian in byte)."""
    if bits.shape[-1] % 8:
        raise ValueError(f"last dim must be a multiple of 8, got {bits.shape[-1]}")
    b = bits.to(torch.uint8).unflatten(-1, (-1, 8))
    return (b << _shifts(b.device)).sum(dim=-1, dtype=torch.uint8)


def unpack_bits(packed: torch.Tensor) -> torch.Tensor:
    """``[..., K/8]`` uint8 -> ``[..., K]`` bool."""
    return ((packed.unsqueeze(-1) >> _shifts(packed.device)) & 1).flatten(-2).bool()


def fp4_lsb_from_packed(packed: torch.Tensor) -> torch.Tensor:
    """Packed NVFP4 data ``[..., K/2]`` -> packed mantissa-bit mask ``[..., K/8]``."""
    return pack_bits(unpack_fp4_nibbles(packed) & 1)


def _bytes(t: torch.Tensor) -> torch.Tensor:
    n = t.shape[0]
    return t.contiguous().view(torch.uint8).reshape(n, -1)


def _pad_to_rows(
    layout: trace_layout.TraceLayout, parts: list[torch.Tensor], rows: int
) -> torch.Tensor:
    n = parts[0].shape[0]
    rec = torch.cat(parts, dim=1)
    pad = rows * layout.topk - rec.shape[1]
    if pad:
        rec = torch.nn.functional.pad(rec, (0, pad))
    return rec.view(n, rows, layout.topk)


def _marker(n: int, device) -> torch.Tensor:
    return torch.full(
        (n, trace_layout.MARKER_BYTES),
        trace_layout.MARKER,
        dtype=torch.uint8,
        device=device,
    )


def encode_fc1(
    layout: trace_layout.TraceLayout,
    rec: trace_layout.SiteRecord,
    packed_codes: torch.Tensor,
    block_scale: torch.Tensor,
    token_scale: torch.Tensor,
) -> torch.Tensor:
    n = packed_codes.shape[0]
    parts = [
        _marker(n, packed_codes.device),
        _bytes(token_scale.to(torch.float32).reshape(n, 1)),
        _bytes(block_scale),
        fp4_lsb_from_packed(_bytes(packed_codes)),
    ]
    return _pad_to_rows(layout, parts, rec.rows)


def encode_fc2(
    layout: trace_layout.TraceLayout,
    rec: trace_layout.SiteRecord,
    slots: torch.Tensor,
) -> torch.Tensor:
    """Encode fc2 slots ``[n, topk * slot_bytes]`` uint8 in rollout top-k order."""
    return _pad_to_rows(
        layout, [_marker(slots.shape[0], slots.device), slots], rec.rows
    )


FP4_MAX = 6.0
E4M3_MAX = 448.0
BLOCK = 16
E2M1_MAGNITUDES = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


@dataclass
class GuidedRoundStats:
    """Element counts for one guided rounding call (padding rows excluded)."""

    elements: int
    guided_elements: int
    flipped: int


def guided_e2m1(
    scaled: torch.Tensor,
    guide_lsb: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Round ``scaled`` (fp32, already clipped to [-6, 6]) to 4-bit E2M1 codes."""
    mags = torch.tensor(E2M1_MAGNITUDES, device=scaled.device, dtype=torch.float32)
    mag = scaled.abs()
    lower = (torch.bucketize(mag, mags, right=True) - 1).clamp_(0, 7)
    upper = (lower + 1).clamp_(max=7)
    lo_val = mags[lower]
    hi_val = mags[upper]
    on_grid = lo_val == mag
    mid = (lo_val + hi_val) * 0.5
    tie_to_upper = (lower & 1) == 1
    rtn = torch.where(
        on_grid | (mag < mid) | ((mag == mid) & ~tie_to_upper), lower, upper
    )
    if guide_lsb is None:
        mag_code = rtn
    else:
        guided = torch.where((lower & 1) == guide_lsb.to(lower.dtype), lower, upper)
        mag_code = torch.where(on_grid, rtn, guided)
    sign = (scaled < 0).to(torch.uint8) << 3
    return mag_code.to(torch.uint8) | sign, rtn.to(torch.uint8) | sign


@dataclass
class NVFP4RowScaled:
    """Row-scaled NVFP4 operand in TE's rowwise layout (unswizzled)."""

    data: torch.Tensor
    decode_scale: torch.Tensor
    row_amax: torch.Tensor
    stats: GuidedRoundStats
    global_decode: Optional[torch.Tensor] = None


def nvfp4_rowscaled_quantize_ref(
    x: torch.Tensor,
    *,
    guide_lsb_packed: Optional[torch.Tensor] = None,
    guide_valid: Optional[torch.Tensor] = None,
    rollout_decode_scale: Optional[torch.Tensor] = None,
    rollout_token_scale: Optional[torch.Tensor] = None,
) -> NVFP4RowScaled:
    """Quantize ``x`` [M, K] to row-scaled NVFP4, optionally rollout-guided."""
    if x.ndim != 2 or x.shape[1] % BLOCK:
        raise ValueError(f"expected [M, K] with K % {BLOCK} == 0, got {tuple(x.shape)}")
    if (rollout_decode_scale is None) != (rollout_token_scale is None):
        raise ValueError("rollout_decode_scale and rollout_token_scale go together")
    m, k = x.shape
    dev = x.device
    fp32_max = torch.tensor(torch.finfo(torch.float32).max, device=dev)
    xb = x.view(m, k // BLOCK, BLOCK)

    if rollout_token_scale is None:
        fp4_max = torch.tensor(FP4_MAX, device=dev, dtype=torch.float32)
        e4m3_max = torch.tensor(E4M3_MAX, device=dev, dtype=torch.float32)
        row_amax = x.abs().amax(dim=1).to(torch.float32)
        global_encode = torch.minimum(
            torch.div(e4m3_max * fp4_max, row_amax.view(m, 1, 1)), fp32_max
        )
        global_encode = torch.where(
            global_encode == 0.0, torch.ones_like(global_encode), global_encode
        )
        global_decode = torch.div(1.0, global_encode)
        vec_max = xb.abs().amax(dim=-1, keepdim=True).to(torch.float32)
        decode = torch.minimum(
            vec_max * (global_encode * torch.reciprocal(fp4_max)), fp32_max
        )
        decode = decode.clamp(-E4M3_MAX, E4M3_MAX).to(torch.float8_e4m3fn)
    else:
        global_decode = rollout_token_scale.to(torch.float32).view(m, 1, 1)
        row_amax = rollout_token_scale.to(torch.float32) * (E4M3_MAX * FP4_MAX)
        decode = rollout_decode_scale.view(m, k // BLOCK, 1)

    encode = torch.minimum(
        torch.div(1.0, decode.to(torch.float32) * global_decode), fp32_max
    )
    scaled = (xb.to(torch.float32) * encode).clamp(-FP4_MAX, FP4_MAX).view(m, k)

    guide = None
    if guide_lsb_packed is not None:
        guide = unpack_bits(guide_lsb_packed)[:, :k]
    codes, rtn = guided_e2m1(scaled, guide)
    if guide is not None and guide_valid is not None:
        codes = torch.where(guide_valid.view(m, 1), codes, rtn)

    n_guided = (
        0
        if guide is None
        else (k * (m if guide_valid is None else int(guide_valid.sum())))
    )
    stats = GuidedRoundStats(
        elements=m * k,
        guided_elements=n_guided,
        flipped=int((codes != rtn).sum()),
    )
    return NVFP4RowScaled(
        data=pack_fp4_nibbles(codes),
        decode_scale=decode.view(m, k // BLOCK),
        row_amax=row_amax,
        stats=stats,
        global_decode=global_decode.reshape(m),
    )


def dequantize_rowscaled_ref(q: NVFP4RowScaled, dtype=torch.float32) -> torch.Tensor:
    """Dequantize a :class:`NVFP4RowScaled`."""
    codes = unpack_fp4_nibbles(q.data)
    mags = torch.tensor(E2M1_MAGNITUDES, device=codes.device, dtype=torch.float32)
    vals = mags[(codes & 7).long()]
    vals = torch.where((codes & 8) != 0, -vals, vals)
    m, k = vals.shape
    global_decode = (q.row_amax / (E4M3_MAX * FP4_MAX)).view(m, 1, 1)
    scale = q.decode_scale.to(torch.float32).view(m, k // BLOCK, 1) * global_decode
    return (vals.view(m, k // BLOCK, BLOCK) * scale).view(m, k).to(dtype)
