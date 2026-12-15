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
from nemo_rl.algorithms.loss.score_centering import compute_score_centering_term
from nemo_rl.algorithms.loss.triage import (
    REPAIR_WEIGHT_KEY,
    TriageConfig,
    gate_weights,
    repair_penalty,
    repair_weight,
)
from nemo_rl.algorithms.loss.wrapper import StreamingObjectiveLoss
from nemo_rl.distributed.batched_data_dict import BatchedDataDict


def _reference_gate(delta, adv, mask, cfg):
    """Loop implementation of the paper's Gate (Eqs. 5-7, App. B.1)."""
    out = torch.ones_like(delta)
    for i in range(delta.shape[0]):
        valid = (mask[i] > 0).nonzero().flatten().tolist()
        if not valid:
            continue
        for s in range(valid[0], delta.shape[1], cfg.gate_segment_size):
            idx = [t for t in range(s, s + cfg.gate_segment_size) if t in valid]
            if not idx or adv[i, idx].mean() >= 0:
                continue
            mean = delta[i, idx].mean().item()
            w_mean = 1.0
            if mean < cfg.gate_mean_gap_threshold:
                w_mean = cfg.gate_mean_gap_weight
            if mean < cfg.gate_severe_gap_threshold:
                w_mean = cfg.gate_severe_weight
            k = (delta[i, idx] < cfg.gate_tail_gap_threshold).sum().item()
            w_tail = 1 - (1 - cfg.gate_severe_weight) * min(k / cfg.gate_tail_count, 1)
            for t in idx:
                if delta[i, t] < 0:
                    out[i, t] = min(w_mean, w_tail)
    return out


def _reference_repair(delta, adv, mask, cfg):
    """Loop implementation of the per-response Repair sum (Eq. 10)."""
    totals = []
    beta = cfg.repair_huber_beta
    for i in range(delta.shape[0]):
        total = delta.new_zeros(())
        valid = (mask[i] > 0).nonzero().flatten().tolist()
        if valid:
            for s in range(valid[0], delta.shape[1], cfg.repair_segment_size):
                idx = [t for t in range(s, s + cfg.repair_segment_size) if t in valid]
                if not idx or adv[i, idx].mean() <= 0:
                    continue
                q = torch.relu(cfg.repair_gap_threshold - delta[i, idx].mean())
                total = total + beta**2 * (torch.sqrt(1 + (q / beta) ** 2) - 1)
        totals.append(total)
    return torch.stack(totals)


def _loss_data():
    batch, width = 4, 24
    g = torch.Generator().manual_seed(3)
    token_mask = torch.ones(batch, width)
    token_mask[:, :3] = 0
    token_mask[0, 9:15] = 0  # one fully masked Repair window
    token_mask[1, 20:] = 0  # shorter response
    adv = torch.tensor([1.0, -1.0, 0.5, -0.5]).unsqueeze(-1).expand(-1, width)
    prev = -torch.rand(batch, width, generator=g)
    gen = prev + torch.randn(batch, width, generator=g) * 2.0 + 1.0
    data = BatchedDataDict(
        {
            "token_mask": token_mask,
            "sample_mask": torch.ones(batch),
            "advantages": adv.clone(),
            "prev_logprobs": prev,
            "generation_logprobs": gen,
        }
    )
    curr = prev[:, 1:] + 0.01 * torch.randn(batch, width - 1, generator=g)
    return data, curr


def _counts(data):
    samples = data["sample_mask"]
    return {
        "global_valid_seqs": samples.sum(),
        "global_valid_toks": (data["token_mask"][:, 1:].sum(-1) * samples).sum(),
    }


@pytest.mark.parametrize("use_is", [True, False])
@pytest.mark.parametrize("normalization", ["global_token_mean", "sequence_mean"])
@pytest.mark.parametrize("fractional", [False, True])
def test_loss_and_grad_match_reference_and_microbatching(
    normalization, use_is, fractional
):
    """Check both the full objective and SingleController's delayed normalization."""
    data, curr = _loss_data()
    if fractional:
        data["sample_mask"] = torch.tensor([0.25, 0.5, 1.0, 0.0])
    samples = data["sample_mask"]
    cfg = TriageConfig(enabled=True, gate_segment_size=4, repair_segment_size=6)
    token_level = normalization == "global_token_mean"
    data[REPAIR_WEIGHT_KEY] = repair_weight(
        data["token_mask"],
        sample_mask=samples,
        segment_size=cfg.repair_segment_size,
        token_normalized=token_level,
    )
    loss_fn = ClippedPGLossFn(
        ClippedPGLossConfig(
            reference_policy_kl_penalty=0.0,
            normalization=normalization,
            use_importance_sampling_correction=use_is,
            truncated_importance_sampling_type="tis" if use_is else None,
            truncated_importance_sampling_ratio=2.0 if use_is else None,
            triage=cfg,
        )
    )
    mask = data["token_mask"][:, 1:]
    adv = data["advantages"][:, 1:]
    prev = data["prev_logprobs"][:, 1:]
    gen = data["generation_logprobs"][:, 1:]
    raw = _reference_gate(prev - gen, adv, mask, cfg)
    ref = curr.clone().requires_grad_(True)
    ratio = torch.exp(ref - prev)
    clip = torch.maximum(-adv * ratio, -adv * ratio.clamp(0.8, 1.2))
    token_loss = torch.exp(prev - gen).clamp(max=2.0) * clip if use_is else clip
    response = (token_loss * raw * mask).sum(-1) / (raw * mask).sum(-1)
    mass = samples * mask.sum(-1) if token_level else samples
    pg = (response * mass).sum() / mass.sum()
    penalties = _reference_repair(ref - gen, adv, mask, cfg)
    # 21 tokens per response, except a masked 6-token window and a shorter row.
    segments = torch.tensor([3, 3, 4, 4])
    repair = (penalties * samples).sum() / (segments * samples).sum()
    expected = pg + cfg.repair_coef * repair
    expected.backward()

    full = curr.clone().requires_grad_(True)
    loss, metrics = loss_fn(next_token_logprobs=full, data=data, **_counts(data))
    loss.backward()
    assert metrics["triage_repair_loss"] == pytest.approx(repair.item(), rel=1e-5)
    gated = ((raw < 1) * mask * samples[:, None]).sum() / _counts(data)[
        "global_valid_toks"
    ]
    assert metrics["triage_gated_token_fraction"] == pytest.approx(gated.item())
    torch.testing.assert_close(loss, expected)
    torch.testing.assert_close(full.grad, ref.grad)

    parts = curr.clone().requires_grad_(True)
    streaming = StreamingObjectiveLoss(loss_fn)
    one = torch.tensor(1.0)
    split_loss = (
        sum(
            streaming(
                next_token_logprobs=parts[s:e],
                data=data.slice(s, e),
                global_valid_seqs=one,
                global_valid_toks=one,
            )[0]
            for s, e in ((0, 1), (1, 4))
        )
        / mass.sum()
    )
    split_loss.backward()
    torch.testing.assert_close(split_loss, expected)
    torch.testing.assert_close(parts.grad, ref.grad)


@pytest.mark.parametrize("tail_count,weight", [(0, 1.0), (1, 0.55), (2, 0.1)])
def test_tail_gate_only_reweights_negative_gaps(tail_count, weight):
    delta = torch.tensor([[-7.0] * tail_count + [8.0] * (4 - tail_count)])
    gate, gated = gate_weights(
        delta,
        advantages=-torch.ones_like(delta),
        mask=torch.ones_like(delta),
        cfg=TriageConfig(enabled=True),
    )
    raw = torch.where(delta < 0, weight, 1.0)
    torch.testing.assert_close(gate, raw / raw.mean())
    torch.testing.assert_close(gated, delta < 0)


@pytest.mark.parametrize("normalization", ["global_token_mean", "sequence_mean"])
def test_gate_only_scales_score_centering_without_repair_column(normalization):
    data, curr = _loss_data()
    g = torch.Generator().manual_seed(1)
    data["sampler_topk_logprobs"] = torch.randn(4, 24, 8, generator=g).log_softmax(-1)[
        ..., :5
    ]
    topk = torch.randn(4, 23, 8, generator=g).log_softmax(-1)[..., :5]
    cfg = ClippedPGLossConfig(
        reference_policy_kl_penalty=0.0,
        normalization=normalization,
        use_importance_sampling_correction=True,
        truncated_importance_sampling_type="tis",
        truncated_importance_sampling_ratio=2.0,
        triage=TriageConfig(enabled=True, repair_coef=0.0),
    )
    inputs = dict(next_token_logprobs=curr, data=data, **_counts(data))
    base, metrics = ClippedPGLossFn(cfg)(**inputs)
    assert "triage_repair_loss" not in metrics
    assert 0 < metrics["triage_gated_token_fraction"] < 1
    both = ClippedPGLossFn(cfg.model_copy(update={"score_centering": True}))
    centered, _ = both(policy_logprobs_at_sampler_topk=topk, **inputs)
    mask = data["token_mask"][:, 1:]
    correction, _ = compute_score_centering_term(
        topk,
        sampler_topk_logprobs=data["sampler_topk_logprobs"][:, 1:],
        importance_sampling_mode="tis",
        is_bounds=both._get_score_centering_is_bounds(),
        token_mask=mask,
        sampler_replay=False,
    )
    adv = data["advantages"][:, 1:]
    delta = data["prev_logprobs"][:, 1:] - data["generation_logprobs"][:, 1:]
    weights = _reference_gate(delta, adv, mask, cfg.triage) * mask
    response = (adv * correction * weights).sum(-1) / weights.sum(-1)
    expected = (
        (response * mask.sum(-1)).sum() / mask.sum()
        if normalization == "global_token_mean"
        else response.mean()
    )
    torch.testing.assert_close(centered - base, expected, rtol=1e-4, atol=1e-7)


def test_disabled_triage_is_bit_identical():
    data, curr = _loss_data()
    inputs = dict(next_token_logprobs=curr, data=data, **_counts(data))
    cfg = ClippedPGLossConfig(reference_policy_kl_penalty=0.0)
    base_loss, base_metrics = ClippedPGLossFn(cfg)(**inputs)
    data[REPAIR_WEIGHT_KEY] = torch.full((4,), 123.0)
    cfg.triage = TriageConfig(enabled=False, repair_coef=5.0)
    loss, metrics = ClippedPGLossFn(cfg)(**inputs)
    assert torch.equal(loss, base_loss)
    assert metrics == base_metrics
    assert not any(name.startswith("triage_") for name in metrics)


@pytest.mark.parametrize("width", [0, 4])
def test_empty_responses(width):
    empty = torch.zeros(2, width)
    kwargs = dict(advantages=empty, mask=empty, cfg=TriageConfig(enabled=True))
    gate, gated = gate_weights(empty, **kwargs)
    assert torch.all(gate == 1) and not gated.any()
    assert torch.all(repair_penalty(empty, **kwargs) == 0)
    assert torch.all(
        repair_weight(
            empty, sample_mask=torch.ones(2), segment_size=2, token_normalized=False
        )
        == 0
    )
