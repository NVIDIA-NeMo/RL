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

import pytest
import torch

from nemo_rl.algorithms.loss import ClippedPGLossConfig, ClippedPGLossFn
from nemo_rl.algorithms.loss.interfaces import SequenceMeanReduction
from nemo_rl.algorithms.loss.triage import (
    TRIAGE_REPAIR_WEIGHT,
    TriageConfig,
    compute_triage_gate_weights,
    compute_triage_repair_normalizer,
    compute_triage_repair_penalty,
)
from nemo_rl.algorithms.loss.wrapper import StreamingObjectiveLoss
from nemo_rl.distributed.batched_data_dict import BatchedDataDict


@pytest.mark.parametrize("normalization", ["global_token_mean", "sequence_mean"])
@pytest.mark.parametrize("tis", [False, True])
def test_triage_loss_and_gradients_across_microbatches(normalization, tis):
    """Gate and Repair use the current gap. Only Repair differentiates through it."""
    cfg = TriageConfig(enabled=True, gate_segment_size=2, repair_segment_size=3)
    token_level = normalization == "global_token_mean"
    # Two prompt tokens, then eight response positions. The positive row skips
    # a full Repair window and part of the first one.
    gap = torch.tensor(
        [
            [0, 0, -0.4, 0, -1.2, 0, -0.2, 1, -0.1, 0],
            [0, 0, -1.0, -1.0, 0, 0, 0, 0, 0, 0],
        ]
    )
    tokens = torch.ones_like(gap)
    tokens[:, :2] = 0
    tokens[1, 4:8] = 0
    samples = torch.tensor([0.5, 1.0])
    prev = torch.full_like(gap, -5.0)
    data = BatchedDataDict(
        token_mask=tokens,
        sample_mask=samples,
        advantages=torch.tensor([-1.0, 1.0])[:, None].expand_as(gap),
        prev_logprobs=prev,
        generation_logprobs=prev - gap,
    )
    loss_fn = ClippedPGLossFn(
        ClippedPGLossConfig(
            triage=cfg,
            normalization=normalization,
            reference_policy_kl_penalty=0.0,
            use_importance_sampling_correction=tis,
            truncated_importance_sampling_type="tis" if tis else None,
            truncated_importance_sampling_ratio=2.0 if tis else None,
        )
    )
    data[TRIAGE_REPAIR_WEIGHT] = compute_triage_repair_normalizer(
        tokens,
        samples,
        loss_fn.objective_reduction,
        segment_size=cfg.repair_segment_size,
    )

    # The first window's mean gap moves from -0.2 to -0.1, clearing the
    # -0.15 threshold. The second window remains severe at -0.5.
    current = (prev[:, 1:] + 0.1).requires_grad_()
    mask = tokens[:, 1:]
    raw = mask.clone()
    raw[0, 3] = 0.1
    actor = -data["advantages"][:, 1:] * (current - prev[:, 1:]).exp()
    if tis:
        actor = actor * gap[:, 1:].exp().clamp_max(2)
    response = (actor * raw).sum(-1) / raw.sum(-1)
    lengths = mask.sum(-1)
    mass = samples * lengths if token_level else samples

    # Only the first positive window violates the target. The denominator
    # counts all valid windows, including the three on the negative row.
    current_gap = current[1, 1:3] - data["generation_logprobs"][1, 2:4]
    violation = cfg.repair_gap_threshold - current_gap.mean()
    beta = cfg.repair_huber_beta
    penalty = beta**2 * (torch.sqrt(1 + (violation / beta) ** 2) - 1)
    repair = penalty * samples[1] / (3 * samples[0] + 2 * samples[1])
    expected = (response * mass).sum() / mass.sum() + cfg.repair_coef * repair
    expected_grad = torch.autograd.grad(expected, current)[0]

    total_tokens = (samples * lengths).sum()
    full, metrics = loss_fn(
        next_token_logprobs=current,
        data=data,
        global_valid_seqs=samples.sum(),
        global_valid_toks=total_tokens,
    )
    assert metrics["triage_repair_loss"] == pytest.approx(repair.item())
    assert metrics["triage_gated_token_fraction"] == pytest.approx(
        (samples[0] / total_tokens).item()
    )

    # SingleController accumulates unnormalized microbatches before dividing once.
    streaming = StreamingObjectiveLoss(loss_fn)
    one = torch.tensor(1.0)
    chunks = []
    for i in range(len(samples)):
        chunk, _ = streaming(
            next_token_logprobs=current[i : i + 1],
            data=data.slice(i, i + 1),
            global_valid_seqs=one,
            global_valid_toks=one,
        )
        chunks.append(chunk)
    for loss in (full, sum(chunks) / mass.sum()):
        torch.testing.assert_close(loss, expected)
        torch.testing.assert_close(
            torch.autograd.grad(loss, current)[0], expected_grad, rtol=1e-5, atol=1e-7
        )


@pytest.mark.parametrize("threshold", [float("nan"), float("-inf")])
def test_reject_nonfinite_repair_threshold(threshold):
    with pytest.raises(ValueError, match="repair_gap_threshold"):
        TriageConfig(repair_gap_threshold=threshold)


def test_filtered_first_token_keeps_response_windows():
    # The two surviving gaps straddle the original boundary. Re-anchoring
    # would average them to zero and suppress both Gate and Repair.
    cfg = TriageConfig(enabled=True, gate_segment_size=2, repair_segment_size=2)
    loss_fn = ClippedPGLossFn(
        ClippedPGLossConfig(triage=cfg, reference_policy_kl_penalty=0.0)
    )
    tokens = torch.tensor([[0.0, 1.0, 1.0, 1.0]]).repeat(2, 1)
    samples = torch.ones(2)
    prev = torch.full_like(tokens, -2.0)
    data = BatchedDataDict(
        token_mask=tokens,
        sample_mask=samples,
        advantages=torch.tensor([[-1.0], [1.0]]).expand_as(tokens),
        generation_logprobs=prev - torch.tensor([0.0, 0.0, -0.6, 0.6]),
        prev_logprobs=prev,
    )
    data[TRIAGE_REPAIR_WEIGHT] = compute_triage_repair_normalizer(
        tokens, samples, loss_fn.objective_reduction, segment_size=2
    )
    _, metrics = loss_fn(
        next_token_logprobs=prev[:, 1:],
        data=data,
        global_valid_seqs=samples.sum(),
        global_valid_toks=tokens.sum(),
        policy_support_mask=torch.tensor([[False, True, True]]).repeat(2, 1),
    )
    assert metrics["triage_gated_token_fraction"] == pytest.approx(1 / 6)
    assert metrics["triage_repair_loss"] > 0


def test_gate_only_scales_score_centering_gradient():
    # With replay and a uniform two-token head, each slot has mass 1/2.
    head = torch.full((1, 3, 2), 0.5).log()
    policy = torch.tensor([[[0.5, 0.5], [0.3, 0.7], [0.5, 0.5]]]).log()
    topk = policy[:, 1:].requires_grad_()
    data = BatchedDataDict(
        token_mask=torch.tensor([[0.0, 1.0, 1.0]]),
        sample_mask=torch.ones(1),
        advantages=-torch.ones(1, 3),
        generation_logprobs=head[..., 0],
        prev_logprobs=policy[..., 0],
        sampler_topk_logprobs=head,
    )
    loss_fn = ClippedPGLossFn(
        ClippedPGLossConfig(
            triage=TriageConfig(enabled=True, repair_coef=0.0),
            reference_policy_kl_penalty=0.0,
            score_centering=True,
        )
    )
    loss, metrics = loss_fn(
        data=data,
        next_token_logprobs=policy[:, 1:, 0],
        policy_logprobs_at_sampler_topk=topk,
        policy_support_mask=torch.ones(1, 2, dtype=torch.bool),
        global_valid_seqs=torch.tensor(1.0),
        global_valid_toks=torch.tensor(2.0),
    )
    assert "triage_repair_loss" not in metrics
    raw = torch.tensor([0.3, 1.0])
    expected = (-0.5 * raw / raw.sum()).view(1, 2, 1).expand_as(topk)
    torch.testing.assert_close(torch.autograd.grad(loss, topk)[0], expected)


@pytest.mark.parametrize("tail_count,weight", [(1, 0.55), (2, 0.1)])
def test_tail_gate_only_reweights_negative_gaps(tail_count, weight):
    delta = torch.tensor([[-2.0] * tail_count + [3.0] * (4 - tail_count)])
    gate, gated = compute_triage_gate_weights(
        delta,
        advantages=-torch.ones_like(delta),
        mask=torch.ones_like(delta),
        cfg=TriageConfig(enabled=True),
    )
    raw = torch.where(delta < 0, weight, 1.0)
    torch.testing.assert_close(gate, raw / raw.mean())
    torch.testing.assert_close(gated, delta < 0)


def test_tail_gate_preserves_unit_mean_at_minimum_weight():
    delta = torch.tensor([[-2.0, -2.0]])
    gate, _ = compute_triage_gate_weights(
        delta,
        advantages=-torch.ones_like(delta),
        mask=torch.ones_like(delta),
        cfg=TriageConfig(enabled=True, gate_severe_weight=1e-8),
    )
    torch.testing.assert_close(gate, torch.ones_like(delta))


@pytest.mark.parametrize("width", [0, 4])
def test_empty_responses(width):
    empty = torch.zeros(2, width)
    kwargs = dict(advantages=empty, mask=empty, cfg=TriageConfig(enabled=True))
    gate, gated = compute_triage_gate_weights(empty, **kwargs)
    assert torch.all(gate == 1) and not gated.any()
    assert torch.all(compute_triage_repair_penalty(empty, **kwargs) == 0)
    assert torch.all(
        compute_triage_repair_normalizer(
            empty, torch.ones(2), SequenceMeanReduction(), segment_size=2
        )
        == 0
    )
