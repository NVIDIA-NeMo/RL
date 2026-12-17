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
) -> torch.Tensor:
    """Materialize and right-pad ``rows`` into one ``[batch, width, *trailing]`` tensor."""
    if not rows:
        width = pad_to_seqlen if widen else 0
        return torch.empty((0, width), dtype=torch.long)

    validate_segmented_rows(rows)
    first = rows[0]
    seqlen = max(len(row) for row in rows)
    width = max(seqlen, pad_to_seqlen) if widen else seqlen
    out = torch.empty(
        (len(rows), width, *first.trailing_shape),
        dtype=first.dtype,
        device=first.device,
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
