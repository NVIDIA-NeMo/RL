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

"""Per-row segmented tensor representation for deferred microbatch padding."""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, TypeGuard

import torch


@dataclass(frozen=True, slots=True)
class SegmentedRow:
    """One conversation's per-token tensor segments kept unconcatenated.

    Attributes:
        segments: Ordered per-message tensors sharing ``dtype``, ``device``,
            and ``trailing_shape``.
        dtype: Element dtype shared across ``segments``.
        device: Torch device shared across ``segments``.
        trailing_shape: Shape after the leading token dimension ``shape[1:]``.
        length: Total token count ``sum(seg.shape[0] for seg in segments)``.
    """

    segments: tuple[torch.Tensor, ...]
    dtype: torch.dtype
    device: torch.device
    trailing_shape: tuple[int, ...]
    length: int

    @classmethod
    def from_segments(
        cls,
        segments: Sequence[torch.Tensor],
        *,
        key: str | None = None,
    ) -> "SegmentedRow":
        """Build a validated row referencing ``segments`` without copying.

        Args:
            segments: Non-empty sequence of per-message tensors.
            key: Optional field name included in error messages.

        Returns:
            SegmentedRow referencing the provided tensors directly.

        Raises:
            ValueError: If ``segments`` is empty or contains a 0-D tensor.
            TypeError: If any segment is not a ``torch.Tensor``.
            RuntimeError: If segments disagree on rank, trailing shape, dtype,
                or device.
        """
        segs = tuple(segments)
        if not segs:
            raise ValueError("SegmentedRow.from_segments requires at least one tensor.")
        for seg in segs:
            if not isinstance(seg, torch.Tensor):
                raise TypeError(
                    f"SegmentedRow expects torch.Tensor segments, got {type(seg).__name__}."
                )
            if seg.ndim < 1:
                raise ValueError(
                    "SegmentedRow segments must have at least one dimension."
                )

        first = segs[0]
        first_trailing = tuple(first.shape[1:])
        if any(seg.ndim != first.ndim for seg in segs):
            label = f"{key=}" if key is not None else "SegmentedRow"
            raise RuntimeError(
                f"tensors for {label} must have same number of dimensions: "
                f"{[seg.shape for seg in segs]}"
            )
        if any(tuple(seg.shape[1:]) != first_trailing for seg in segs):
            label = f"{key=}" if key is not None else "SegmentedRow"
            raise RuntimeError(
                f"tensors for {label} must have matching trailing shapes: "
                f"{[seg.shape for seg in segs]}"
            )
        if any(seg.dtype != first.dtype for seg in segs):
            raise RuntimeError(
                f"expected consistent types but got: {[seg.dtype for seg in segs]}"
            )
        if any(seg.device != first.device for seg in segs):
            raise RuntimeError(
                "expected tensors on the same device but got: "
                f"{[seg.device for seg in segs]}"
            )

        total_len = sum(seg.shape[0] for seg in segs)
        return cls(
            segments=segs,
            dtype=first.dtype,
            device=first.device,
            trailing_shape=first_trailing,
            length=total_len,
        )

    @classmethod
    def empty_like(cls, template: "SegmentedRow") -> "SegmentedRow":
        """Return a zero-length row matching ``template``'s metadata."""
        return cls(
            segments=(),
            dtype=template.dtype,
            device=template.device,
            trailing_shape=template.trailing_shape,
            length=0,
        )

    def __len__(self) -> int:
        """Return the concatenated token length across all segments."""
        return self.length

    def __deepcopy__(self, memo: dict[int, Any]) -> "SegmentedRow":
        """Preserve shared immutable segment references across ``deepcopy``."""
        return self

    def to(
        self,
        device: str | torch.device,
        *,
        memo: dict[int, torch.Tensor] | None = None,
    ) -> "SegmentedRow":
        """Move segments to ``device``, deduplicating shared tensors via ``memo``."""
        target = torch.device(device)
        if self.device == target:
            return self
        if not self.segments:
            return SegmentedRow(
                segments=(),
                dtype=self.dtype,
                device=target,
                trailing_shape=self.trailing_shape,
                length=0,
            )
        moved: list[torch.Tensor] = []
        for seg in self.segments:
            if memo is not None and id(seg) in memo:
                moved.append(memo[id(seg)])
            else:
                converted = seg.to(target)
                if memo is not None:
                    memo[id(seg)] = converted
                moved.append(converted)
        return SegmentedRow(
            segments=tuple(moved),
            dtype=self.dtype,
            device=moved[0].device,
            trailing_shape=self.trailing_shape,
            length=self.length,
        )

    def materialize(self) -> torch.Tensor:
        """Concatenate segments into a dense ``[length, *trailing_shape]`` tensor."""
        if not self.segments:
            return torch.empty(
                (0, *self.trailing_shape),
                dtype=self.dtype,
                device=self.device,
            )
        if len(self.segments) == 1:
            return self.segments[0]
        return torch.cat(self.segments, dim=0)


def is_segmented_row_list(value: Any) -> TypeGuard[list[SegmentedRow]]:
    """Return True when ``value`` is a non-empty list of ``SegmentedRow``."""
    return (
        isinstance(value, list)
        and bool(value)
        and all(isinstance(item, SegmentedRow) for item in value)
    )


def validate_segmented_rows(rows: Sequence[SegmentedRow]) -> None:
    """Verify that all ``SegmentedRow`` entries agree on dtype, device, and trailing shape."""
    if not rows:
        return
    first = rows[0]
    if any(row.dtype != first.dtype for row in rows):
        raise RuntimeError(
            f"expected consistent types but got: {[row.dtype for row in rows]}"
        )
    if any(row.device != first.device for row in rows):
        raise RuntimeError(
            "expected tensors on the same device but got: "
            f"{[row.device for row in rows]}"
        )
    if any(row.trailing_shape != first.trailing_shape for row in rows):
        raise RuntimeError(
            "expected consistent trailing shapes but got: "
            f"{[row.trailing_shape for row in rows]}"
        )


def pad_segmented_rows(
    rows: Sequence[SegmentedRow],
    pad: int | float,
    pad_to_seqlen: int,
    *,
    widen: bool = True,
    pin_memory: bool = False,
) -> torch.Tensor:
    """Materialize and right-pad ``rows`` into one ``[batch, width, *trailing]`` tensor."""
    if not rows:
        width = pad_to_seqlen if widen else 0
        return torch.empty((0, width), dtype=torch.long)

    validate_segmented_rows(rows)
    first = rows[0]
    seqlen = max(len(row) for row in rows)
    width = max(seqlen, pad_to_seqlen) if widen else seqlen
    use_pin = pin_memory and first.device.type == "cpu" and torch.cuda.is_available()
    out = torch.empty(
        (len(rows), width, *first.trailing_shape),
        dtype=first.dtype,
        device=first.device,
        pin_memory=use_pin,
    )
    for row_idx, row in enumerate(rows):
        cursor = 0
        for seg in row.segments:
            seg_len = seg.shape[0]
            if seg_len:
                out[row_idx, cursor : cursor + seg_len].copy_(seg)
                cursor += seg_len
        if cursor < width:
            out[row_idx, cursor:width].fill_(pad)
    return out


def _copy_row_span(
    row: SegmentedRow,
    seq_len: int,
    span_lo: int,
    span_hi: int,
    dst: torch.Tensor,
    dst_offset: int,
    *,
    missing_pad: int | float,
    tail_route: torch.Tensor | None,
) -> int:
    """Copy token positions ``[span_lo, span_hi)`` of ``row`` into ``dst`` without intermediate padding.

    Positions in ``[0, min(len(row), seq_len))`` come directly from ``row.segments``.
    Positions in ``[len(row), seq_len)`` (if a row is shorter than ``seq_len``) receive ``missing_pad``.
    Positions in ``[seq_len, padded_len)`` (CP alignment tail) receive ``tail_route`` (``arange(topk)``)
    if provided, else ``missing_pad``.
    """
    valid_end = min(len(row), seq_len)
    # 1. Copy overlapping pieces from row.segments for [span_lo, min(span_hi, valid_end))
    seg_lo = span_lo
    seg_hi = min(span_hi, valid_end)
    if seg_lo < seg_hi:
        pos = 0
        for seg in row.segments:
            n = seg.shape[0]
            if n == 0:
                continue
            seg_end = pos + n
            ov_lo = max(seg_lo, pos)
            ov_hi = min(seg_hi, seg_end)
            if ov_lo < ov_hi:
                src_lo = ov_lo - pos
                src_hi = ov_hi - pos
                d_lo = dst_offset + (ov_lo - span_lo)
                d_hi = dst_offset + (ov_hi - span_lo)
                dst[d_lo:d_hi].copy_(seg[src_lo:src_hi])
            pos = seg_end
            if pos >= seg_hi:
                break

    # 2. Fill missing valid tokens [max(span_lo, valid_end), min(span_hi, seq_len))
    miss_lo = max(span_lo, valid_end)
    miss_hi = min(span_hi, seq_len)
    if miss_lo < miss_hi:
        d_lo = dst_offset + (miss_lo - span_lo)
        d_hi = dst_offset + (miss_hi - span_lo)
        dst[d_lo:d_hi].fill_(missing_pad)

    # 3. Fill CP/sequence-packing alignment tail [max(span_lo, seq_len), span_hi)
    tail_lo = max(span_lo, seq_len)
    tail_hi = span_hi
    if tail_lo < tail_hi:
        d_lo = dst_offset + (tail_lo - span_lo)
        d_hi = dst_offset + (tail_hi - span_lo)
        if tail_route is not None:
            dst[d_lo:d_hi].copy_(tail_route.expand(tail_hi - tail_lo, *row.trailing_shape))
        else:
            dst[d_lo:d_hi].fill_(missing_pad)

    return dst_offset + (span_hi - span_lo)


def pack_segmented_rows(
    rows: Sequence[SegmentedRow],
    seq_lengths: Sequence[int] | torch.Tensor,
    cu_seqlens: Sequence[int] | torch.Tensor,
    cu_seqlens_padded: Sequence[int] | torch.Tensor | None = None,
    *,
    cp_rank: int = 0,
    cp_size: int = 1,
    missing_pad: int | float = -1,
    pad_tail_with_arange_topk: bool = True,
    pin_memory: bool = False,
) -> torch.Tensor:
    """Directly pack ``SegmentedRow`` entries into ``[1, total_tokens(/cp_size), *trailing]``.

    Bypasses ``[batch, max_seq, *trailing]`` rectangular padding completely. When ``cp_size > 1``,
    only the two zigzag chunks owned by ``cp_rank`` are materialized into the output buffer,
    reducing both host allocation and PCIe H2D volume by ``cp_size`` on top of zero-pad savings.
    """
    validate_segmented_rows(rows)
    if not rows:
        return torch.empty((1, 0), dtype=torch.long)

    first = rows[0]
    seq_lens = seq_lengths.tolist() if isinstance(seq_lengths, torch.Tensor) else list(seq_lengths)
    cu = (
        cu_seqlens_padded.tolist()
        if isinstance(cu_seqlens_padded, torch.Tensor)
        else (
            list(cu_seqlens_padded)
            if cu_seqlens_padded is not None
            else (cu_seqlens.tolist() if isinstance(cu_seqlens, torch.Tensor) else list(cu_seqlens))
        )
    )
    padded_lens = [int(cu[b + 1] - cu[b]) for b in range(len(rows))]
    if cp_size > 1:
        for plen in padded_lens:
            if plen % (cp_size * 2) != 0:
                raise ValueError(
                    f"padded_len {plen} must be divisible by 2 * cp_size ({2 * cp_size})"
                )
        total_out_tokens = sum(plen // cp_size for plen in padded_lens)
    else:
        total_out_tokens = sum(padded_lens)

    use_pin = pin_memory and first.device.type == "cpu" and torch.cuda.is_available()
    out = torch.empty(
        (1, total_out_tokens, *first.trailing_shape),
        dtype=first.dtype,
        device=first.device,
        pin_memory=use_pin,
    )
    flat_dst = out[0]

    tail_route: torch.Tensor | None = None
    if pad_tail_with_arange_topk and len(first.trailing_shape) >= 1:
        topk = first.trailing_shape[-1]
        view_shape = (1,) * len(first.trailing_shape) + (topk,)
        tail_route = torch.arange(topk, dtype=first.dtype, device=first.device).view(*view_shape)

    cursor = 0
    for b, row in enumerate(rows):
        slen = int(seq_lens[b])
        plen = padded_lens[b]
        if cp_size == 1:
            cursor = _copy_row_span(
                row, slen, 0, plen, flat_dst, cursor,
                missing_pad=missing_pad, tail_route=tail_route,
            )
        else:
            shard_size = plen // (cp_size * 2)
            for ind in (cp_rank, (cp_size * 2) - cp_rank - 1):
                cursor = _copy_row_span(
                    row, slen, ind * shard_size, (ind + 1) * shard_size, flat_dst, cursor,
                    missing_pad=missing_pad, tail_route=tail_route,
                )
    return out
