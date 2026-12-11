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

"""Packed sample-logprob histories for captured FINAL_ONLY vLLM requests."""

from __future__ import annotations

import operator
from array import array
from collections.abc import Callable, Sequence
from typing import Any, overload

import numpy as np


class PackedSelectedLogprobs(Sequence[dict[int, Any]]):
    """Own three numeric buffers; materialize native Logprob mappings on demand.

    Each position stores ``width`` entries in vLLM's order: the sampled token,
    then the request's top-k (``width`` is top-k + 1). Ranks are stored only for
    the sampled token; the top-k ranks are their column numbers, as in native
    vLLM. Binary64 preserves the Python floats produced by native float32 and
    float64 logprob arrays. No view of a growable buffer escapes this class.
    Appends run under the worker's existing publication lock; cuts pin a length
    there and read only that append-only prefix afterward.
    """

    __slots__ = ("_ids", "_values", "_ranks", "_length", "_width", "_factory")

    def __init__(self, logprob_factory: Callable[..., Any], *, width: int = 1) -> None:
        if width < 1:
            raise ValueError(f"Packed logprob width must be positive, got {width}")
        self._ids: array[int] = array("q")
        self._values: array[float] = array("d")
        self._ranks: array[int] = array("q")
        self._length = 0
        self._width = width
        self._factory = logprob_factory
        if self._ids.itemsize != 8 or self._values.itemsize != 8:
            raise RuntimeError("Packed capture requires 64-bit integer/double buffers")

    def __len__(self) -> int:
        return self._length

    @property
    def width(self) -> int:
        """Entries per position: the sampled token plus the request's top-k."""
        return self._width

    def append_arrays(
        self, ids: np.ndarray, values: np.ndarray, ranks: np.ndarray
    ) -> None:
        """Append ``[n, width]`` rows and their sampled-token ranks, rolling back on errors."""
        width = self._width
        if (
            ids.ndim != 2
            or ids.shape[1] != width
            or values.shape != ids.shape
            or ranks.shape != (ids.shape[0],)
        ):
            raise ValueError(
                f"Expected {width} logprob columns and one rank per position"
            )
        if ids.dtype.kind not in "iu" or ranks.dtype.kind not in "iu":
            raise ValueError("Packed token IDs and ranks must be integers")
        if values.dtype.kind != "f" or values.dtype.itemsize > 8:
            raise ValueError(
                "Packed logprobs require floating point values up to binary64"
            )
        for integers in (ids, ranks):
            if integers.dtype.kind == "u" and integers.dtype.itemsize == 8:
                if np.any(integers > np.iinfo(np.int64).max):
                    raise OverflowError(
                        "Packed token ID/rank exceeds signed 64-bit range"
                    )
        count = ids.shape[0]
        before = self._length
        try:
            if count == 1 and width == 1:
                self._ids.append(int(ids[0, 0]))
                self._values.append(float(values[0, 0]))
                self._ranks.append(int(ranks[0]))
            elif count:
                self._ids.frombytes(np.asarray(ids, dtype=np.int64).tobytes())
                self._values.frombytes(np.asarray(values, dtype=np.float64).tobytes())
                self._ranks.frombytes(np.asarray(ranks, dtype=np.int64).tobytes())
        except BaseException:
            # Never publish a partially appended position, including on OOM.
            del self._ids[before * width :]
            del self._values[before * width :]
            del self._ranks[before:]
            raise
        self._length = before + count

    def cumulative_after(self, previous: float, *, start: int) -> float:
        """Match native sequential Python float addition, including NaN/inf."""
        width = self._width
        for position in range(start, self._length):
            previous += self._values[position * width]
        return previous

    def selected_values(
        self,
        token_ids: Sequence[int],
        *,
        start: int,
        stop: int,
        floor: float,
        where: str = "",
    ) -> list[float]:
        """Copy a frozen prefix, checking alignment without per-token mappings."""
        if not 0 <= start <= stop <= self._length or len(token_ids) != stop - start:
            raise ValueError(
                "Selected logprob bounds do not match the published prefix"
            )
        width = self._width
        selected = []
        for position, token_id in enumerate(token_ids, start):
            index = position * width
            if self._ids[index] != token_id:
                raise RuntimeError(
                    "Packed logprobs do not include the selected token: "
                    f"{where}position={position}, token_id={token_id}, "
                    f"stored_token_id={self._ids[index]}"
                )
            selected.append(max(self._values[index], floor))
        return selected

    def rows(self, start: int, stop: int) -> tuple[np.ndarray, np.ndarray]:
        """Copy positions ``start:stop`` as ``[n, width]`` int64 IDs and float64 logprobs."""
        if not 0 <= start <= stop <= self._length:
            raise ValueError(
                "Packed logprob rows are outside the published prefix: "
                f"start={start}, stop={stop}, published={self._length}"
            )
        width = self._width
        ids = np.array(self._ids[start * width : stop * width], dtype=np.int64)
        values = np.array(self._values[start * width : stop * width], dtype=np.float64)
        return ids.reshape(stop - start, width), values.reshape(stop - start, width)

    @overload
    def __getitem__(self, index: int) -> dict[int, Any]: ...

    @overload
    def __getitem__(self, index: slice) -> PackedSelectedLogprobs: ...

    def __getitem__(
        self, index: int | slice
    ) -> dict[int, Any] | PackedSelectedLogprobs:
        width = self._width
        if isinstance(index, slice):
            # Slice explicitly against published length, including negative steps.
            indices = range(*index.indices(self._length))
            result = PackedSelectedLogprobs(self._factory, width=width)
            result._ids = array(
                "q", (self._ids[i * width + c] for i in indices for c in range(width))
            )
            result._values = array(
                "d",
                (self._values[i * width + c] for i in indices for c in range(width)),
            )
            result._ranks = array("q", (self._ranks[i] for i in indices))
            result._length = len(indices)
            return result
        position = operator.index(index)
        if position < 0:
            position += self._length
        if not 0 <= position < self._length:
            raise IndexError("Packed logprob position is out of range")
        base = position * width
        # Same mapping as native FlatLogprobs: a sampled token that is also in
        # the top-k keeps its first key slot and takes the top-k entry's rank.
        return {
            self._ids[base + column]: self._factory(
                logprob=self._values[base + column],
                rank=self._ranks[position] if column == 0 else column,
                decoded_token=None,
            )
            for column in range(width)
        }
