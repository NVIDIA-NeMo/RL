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

"""Mergeable token histograms for raw importance-weight percentiles."""

import math
from collections.abc import Sequence

import numpy as np
import torch

RAW_IW_HISTOGRAM_KEY = "_raw_iw_histogram"
_LOG2_LIMIT = 32
_BINS_PER_OCTAVE = 32
_NUM_BINS = 2 * _LOG2_LIMIT * _BINS_PER_OCTAVE
_PERMILLE = (1, 10, *range(50, 1000, 50), 990, 999)


@torch.no_grad()
def raw_iw_histogram(
    *,
    current_logprobs: torch.Tensor,
    generation_logprobs: torch.Tensor,
    mask: torch.Tensor,
) -> np.ndarray:
    """Count masked tokens in log2 bins, with separate underflow, overflow and nonfinite bins."""
    delta = current_logprobs.float() - generation_logprobs.float()
    finite = torch.isfinite(delta) & torch.isfinite(delta.exp())
    # Bin zero holds the lower tail. The final two bins hold the upper tail and invalid weights.
    offset = (delta / math.log(2) * _BINS_PER_OCTAVE).floor()
    indices = (offset + _NUM_BINS // 2 + 1).clamp(0, _NUM_BINS + 1)
    indices = torch.where(finite, indices, _NUM_BINS + 2).long()
    counts = delta.new_zeros(_NUM_BINS + 3)
    # Fractional loss multipliers change gradients, but an included token still counts once.
    counts.scatter_add_(0, indices.flatten(), mask.bool().float().flatten())
    return counts.cpu().numpy()


def raw_iw_percentiles(histograms: Sequence[np.ndarray]) -> dict[str, float]:
    """Estimate nearest-rank percentiles from pooled counts using geometric bin centers."""
    totals = np.sum(histograms, axis=0, dtype=np.float64)
    metrics = {"raw_iw_nonfinite_tokens": float(totals[-1])}
    cumulative = totals[:-1].cumsum()
    count = cumulative[-1]
    if count == 0:
        return metrics

    metrics["raw_iw_below_histogram_range_fraction"] = float(totals[0] / count)
    metrics["raw_iw_above_histogram_range_fraction"] = float(totals[-2] / count)
    ranks = count * np.asarray(_PERMILLE) / 1000
    bins = cumulative.searchsorted(ranks)
    centers = (bins - 0.5) / _BINS_PER_OCTAVE - _LOG2_LIMIT
    estimates = np.exp2(centers.clip(-_LOG2_LIMIT, _LOG2_LIMIT))
    for permille, estimate in zip(_PERMILLE, estimates, strict=True):
        suffix = f"{permille / 10:g}".replace(".", "_")
        metrics[f"raw_iw_p{suffix}"] = float(estimate)
    return metrics
