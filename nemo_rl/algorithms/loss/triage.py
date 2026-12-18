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
"""TRIAGE Gate and Repair for learner–sampler mismatch (arXiv:2610.07043)."""

import torch
from pydantic import BaseModel, Field, model_validator
from torch import Tensor

from nemo_rl.algorithms.loss.interfaces import ObjectiveReduction

TRIAGE_REPAIR_WEIGHT = "triage_repair_weight"


class TriageConfig(BaseModel, extra="forbid", allow_inf_nan=False):
    """Response-relative segment sizes, gap thresholds and loss weights."""

    enabled: bool = False
    gate_segment_size: int = Field(default=64, gt=0)
    gate_mean_gap_threshold: float = -0.15
    gate_mean_gap_weight: float = Field(default=0.3, gt=0.0, le=1.0)
    gate_severe_gap_threshold: float = -0.45
    gate_severe_weight: float = Field(default=0.1, ge=1e-8, le=1.0)
    gate_tail_gap_threshold: float = Field(default=-1.5, lt=0.0)
    gate_tail_count: int = Field(default=2, gt=0)

    repair_segment_size: int = Field(default=128, gt=0)
    repair_gap_threshold: float = -0.03
    repair_huber_beta: float = Field(default=0.022360679775, gt=0.0)
    repair_coef: float = Field(default=0.015, ge=0.0)

    @property
    def repair_enabled(self) -> bool:
        """Only Repair needs a whole-update segment count."""
        return self.enabled and self.repair_coef > 0

    @model_validator(mode="after")
    def _check_order(self) -> "TriageConfig":
        if not self.gate_severe_gap_threshold < self.gate_mean_gap_threshold < 0:
            raise ValueError(
                "TRIAGE requires gate_severe_gap_threshold < gate_mean_gap_threshold < 0"
            )
        if self.gate_severe_weight > self.gate_mean_gap_weight:
            raise ValueError(
                "TRIAGE requires gate_severe_weight <= gate_mean_gap_weight"
            )
        return self


def _segment_sum(values: Tensor, ids: Tensor, size: int) -> Tensor:
    batch, width = values.shape
    out = values.new_zeros((batch, (width + size - 1) // size))
    return out.scatter_add_(1, ids, values)


def _get_segment_ids_and_counts(
    active: Tensor, size: int, response_mask: Tensor | None = None
) -> tuple[Tensor, Tensor]:
    """Anchor windows before policy filtering and count only active tokens."""
    width = active.shape[-1]
    if width == 0:
        return active.long(), active.float()
    response = active if response_mask is None else response_mask > 0
    start = response.long().argmax(dim=-1, keepdim=True)
    positions = torch.arange(width, device=active.device)
    ids = (positions - start).clamp_min(0) // size
    return ids, _segment_sum(active.float(), ids, size)


def _segment_stats(
    delta: Tensor,
    *,
    advantages: Tensor,
    active: Tensor,
    size: int,
    response_mask: Tensor | None,
) -> tuple[Tensor, Tensor, Tensor]:
    """Return token segment ids, mean gap and summed advantage per segment.

    Only the sign of the mean advantage matters. Fractional sample weights
    belong in the outer reduction, not in the segment statistics.
    """
    ids, counts = _get_segment_ids_and_counts(active, size, response_mask)
    gap = _segment_sum(delta * active.float(), ids, size) / counts.clamp_min(1)
    advantage = _segment_sum(advantages.detach().float() * active, ids, size)
    return ids, gap, advantage


@torch.no_grad()
def compute_triage_gate_weights(
    delta: Tensor,
    *,
    advantages: Tensor,
    mask: Tensor,
    cfg: TriageConfig,
    response_mask: Tensor | None = None,
) -> tuple[Tensor, Tensor]:
    """Return mean-one weights per response and the raw gated-token indicator."""
    active = mask > 0
    size = cfg.gate_segment_size
    ids, gap, advantage = _segment_stats(
        delta.float(),
        advantages=advantages,
        active=active,
        size=size,
        response_mask=response_mask,
    )
    mean_weight = torch.where(
        gap < cfg.gate_mean_gap_threshold, cfg.gate_mean_gap_weight, 1.0
    )
    mean_weight = torch.where(
        gap < cfg.gate_severe_gap_threshold, cfg.gate_severe_weight, mean_weight
    )
    tail = _segment_sum(
        ((delta < cfg.gate_tail_gap_threshold) & active).float(), ids, size
    )
    tail_fraction = (tail / cfg.gate_tail_count).clamp_max(1)
    # Preserve tiny weights when 1 - gate_severe_weight rounds to 1 in fp32.
    tail_weight = (1 - tail_fraction) + cfg.gate_severe_weight * tail_fraction
    weight = torch.where(advantage < 0, torch.minimum(mean_weight, tail_weight), 1.0)
    raw = torch.where(active & (delta < 0), weight.gather(1, ids), 1.0)
    mean = (raw * active).sum(-1, keepdim=True) / active.sum(
        -1, keepdim=True
    ).clamp_min(1)
    return raw / torch.where(active, mean, 1.0), raw < 1


def compute_triage_repair_penalty(
    delta: Tensor,
    *,
    advantages: Tensor,
    mask: Tensor,
    cfg: TriageConfig,
    response_mask: Tensor | None = None,
) -> Tensor:
    """Sum one-sided pseudo-Huber penalties on positive-advantage segments per row."""
    _, gap, advantage = _segment_stats(
        delta,
        advantages=advantages,
        active=mask > 0,
        size=cfg.repair_segment_size,
        response_mask=response_mask,
    )
    violation = torch.relu(cfg.repair_gap_threshold - gap)
    beta = cfg.repair_huber_beta
    penalty = beta**2 * (torch.sqrt(1 + (violation / beta).square()) - 1)
    return (penalty * (advantage > 0)).sum(-1)


@torch.no_grad()
def compute_triage_repair_normalizer(
    token_mask: Tensor,
    sample_mask: Tensor,
    reduction: ObjectiveReduction,
    *,
    segment_size: int,
) -> Tensor:
    """Convert the actor's final division into a mean over the update's valid segments."""
    _, counts = _get_segment_ids_and_counts(token_mask[:, 1:] > 0, segment_size)
    segments = ((counts > 0).sum(-1) * sample_mask.float()).sum()
    _, _, actor_mass = reduction.local_counts(
        {"token_mask": token_mask, "sample_mask": sample_mask}
    )
    weight = torch.where(segments > 0, actor_mass / segments, 0.0)
    return weight.expand_as(sample_mask).clone()
