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

"""Tests for EPRO (Execution-Policy Robust Optimization)."""

import copy
import math
from types import SimpleNamespace

import pytest
import torch

from nemo_rl.algorithms.logits_sampling_utils import TrainingSamplingParams
from nemo_rl.algorithms.loss.epro import (
    EPRO_TAIL_FLOOR,
    compute_epro_token_loss,
    compute_epro_transport_terms,
)
from nemo_rl.algorithms.loss.interfaces import LossInputType, MetricNormalizer
from nemo_rl.algorithms.loss.loss_functions import ClippedPGLossConfig, ClippedPGLossFn
from nemo_rl.algorithms.loss.loss_input import prepare_loss_input
from nemo_rl.algorithms.loss.score_centering import compute_score_centering_term
from nemo_rl.algorithms.single_controller_utils.utils import (
    aggregate_minibatch_step_metrics,
)
from nemo_rl.data_plane.schema import (
    PREV_LOGPROBS_AT_SAMPLER_TOPK_FIELD,
    SAMPLER_TOPK_LOGPROBS_FIELD,
    SAMPLER_TOPK_TOKEN_IDS_FIELD,
)
from nemo_rl.distributed.batched_data_dict import BatchedDataDict

_REPLAY = TrainingSamplingParams(top_k=4, top_p=0.9, sampler_replay=True)


def _reference_epro_loss(
    *,
    log_u_a: torch.Tensor,
    log_p0_a: torch.Tensor,
    advantages: torch.Tensor,
    log_q_head: torch.Tensor,
    log_p0_head: torch.Tensor,
    log_u_head: torch.Tensor,
    tis_cap: float | None,
    ssc_tau: float,
    ssc_sigma: float,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Direct transcription of Appendix B of arXiv:2611.32810."""
    with torch.no_grad():
        q_head = log_q_head.float().exp()
        p0_head = log_p0_head.float().exp()
        u_head = log_u_head.float().exp()

        q_tail = (1.0 - q_head.sum(dim=-1)).clamp_min(EPRO_TAIL_FLOOR)
        p0_tail = (1.0 - p0_head.sum(dim=-1)).clamp_min(EPRO_TAIL_FLOOR)
        u_tail = (1.0 - u_head.sum(dim=-1)).clamp_min(EPRO_TAIL_FLOOR)

        rho0 = q_tail / p0_tail
        log_ratio_head = log_u_head.float() - log_p0_head.float()
        head_unnorm = (log_q_head.float() + log_ratio_head).exp()
        z_tilde = (head_unnorm.sum(dim=-1) + rho0 * u_tail).clamp_min(EPRO_TAIL_FLOOR)
        log_z = z_tilde.log()

        mu_head = head_unnorm / z_tilde.unsqueeze(-1)
        tail_scale = rho0 / z_tilde
        weights = mu_head - tail_scale.unsqueeze(-1) * u_head

        log_r_tail = u_tail.log() - p0_tail.log()
        mean_lr = (p0_head * log_ratio_head).sum(dim=-1) + p0_tail * log_r_tail
        second_lr = (p0_head * log_ratio_head.square()).sum(
            dim=-1
        ) + p0_tail * log_r_tail.square()
        policy_shift = (second_lr - mean_lr.square()).clamp_min(0.0).sqrt()

        log_r = log_u_a.float() - log_p0_a.float()
        tis_weight = (log_r - log_z).clamp(max=20.0).exp()
        if tis_cap is not None:
            tis_weight = tis_weight.clamp(max=tis_cap)

        outward = (advantages.float() * log_r) > 0.0
        excess = (policy_shift - ssc_tau).clamp_min(0.0)
        ssc_gate = torch.where(outward, torch.exp(-excess / ssc_sigma), 1.0)
        coeff = advantages.float() * tis_weight * ssc_gate

    centering = (weights * log_u_head.float()).sum(dim=-1)
    loss = -coeff * (log_u_a.float() - centering)
    return loss, {
        "log_z": log_z,
        "policy_shift": policy_shift,
        "tis_weight": tis_weight,
        "ssc_gate": ssc_gate,
    }


def _sample_distributions(batch_size: int, seq_len: int, vocab_size: int, k: int):
    """Build distinct q, p0, u full-vocab distributions and top-k head slices."""
    logits_q = torch.randn(batch_size, seq_len, vocab_size)
    logits_p0 = logits_q + 0.15 * torch.randn(batch_size, seq_len, vocab_size)
    logits_u = logits_p0 + 0.35 * torch.randn(batch_size, seq_len, vocab_size)
    logits_u.requires_grad_(True)

    log_q_full = logits_q.log_softmax(dim=-1)
    log_p0_full = logits_p0.log_softmax(dim=-1)
    log_u_full = logits_u.log_softmax(dim=-1)

    head_ids = log_q_full.topk(k, dim=-1).indices
    action_ids = head_ids[..., 0]

    log_q_head = log_q_full.gather(-1, head_ids)
    log_p0_head = log_p0_full.gather(-1, head_ids)
    log_u_head = log_u_full.gather(-1, head_ids)

    log_p0_a = log_p0_full.gather(-1, action_ids.unsqueeze(-1)).squeeze(-1)
    log_u_a = log_u_full.gather(-1, action_ids.unsqueeze(-1)).squeeze(-1)
    return (
        logits_u,
        log_q_full,
        log_p0_full,
        log_u_full,
        head_ids,
        log_q_head,
        log_p0_head,
        log_u_head,
        log_p0_a,
        log_u_a,
    )


@pytest.mark.parametrize("tis_cap", [2.0, None])
def test_epro_matches_appendix_b_reference_forward_and_backward(tis_cap):
    torch.manual_seed(7)
    (
        logits_u,
        _,
        _,
        _,
        _,
        log_q_head,
        log_p0_head,
        log_u_head,
        log_p0_a,
        log_u_a,
    ) = _sample_distributions(3, 6, 16, 5)
    advantages = torch.randn(3, 6)
    mask = torch.ones(3, 6)

    loss, diag = compute_epro_token_loss(
        next_token_logprobs=log_u_a,
        prev_logprobs=log_p0_a,
        advantages=advantages,
        sampler_topk_logprobs=log_q_head,
        prev_logprobs_at_sampler_topk=log_p0_head,
        policy_logprobs_at_sampler_topk=log_u_head,
        mask=mask,
        tis_cap=tis_cap,
        ssc_tau=0.125,
        ssc_sigma=0.0625,
    )
    ref_loss, ref_diag = _reference_epro_loss(
        log_u_a=log_u_a,
        log_p0_a=log_p0_a,
        advantages=advantages,
        log_q_head=log_q_head,
        log_p0_head=log_p0_head,
        log_u_head=log_u_head,
        tis_cap=tis_cap,
        ssc_tau=0.125,
        ssc_sigma=0.0625,
    )

    torch.testing.assert_close(loss, ref_loss, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(diag["log_z"], ref_diag["log_z"], atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(
        diag["policy_shift"], ref_diag["policy_shift"], atol=1e-5, rtol=1e-5
    )
    torch.testing.assert_close(
        diag["tis_weight"], ref_diag["tis_weight"], atol=1e-5, rtol=1e-5
    )
    torch.testing.assert_close(
        diag["ssc_gate"], ref_diag["ssc_gate"], atol=1e-5, rtol=1e-5
    )

    grad_actual = torch.autograd.grad(loss.sum(), logits_u, retain_graph=True)[0]
    grad_ref = torch.autograd.grad(ref_loss.sum(), logits_u)[0]
    torch.testing.assert_close(grad_actual, grad_ref, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("sampler_replay", [False, True])
def test_epro_on_policy_reduces_to_static_score_centering(sampler_replay):
    """When u == p0, Z_tilde = 1, shift = 0, gate = 1, and TSC == static SC."""
    torch.manual_seed(11)
    B, S, V, K = 2, 5, 12, 4
    logits_q = torch.randn(B, S, V)
    logits_p = logits_q + 0.2 * torch.randn(B, S, V)
    logits_p.requires_grad_(True)

    log_q_full = logits_q.log_softmax(dim=-1)
    log_p_full = logits_p.log_softmax(dim=-1)
    head_ids = log_q_full.topk(K, dim=-1).indices

    if sampler_replay:
        # Filtered slot 3 has -inf logprob; renormalize q and p over slots 0..2.
        q_raw = logits_q.gather(-1, head_ids)
        p_raw = logits_p.gather(-1, head_ids)
        q_raw = q_raw.clone()
        q_raw[..., 3] = -float("inf")
        p_raw = p_raw.masked_fill(torch.isneginf(q_raw), -float("inf"))
        log_q_head = q_raw - q_raw.logsumexp(dim=-1, keepdim=True)
        log_u_head = p_raw - p_raw.logsumexp(dim=-1, keepdim=True)
    else:
        log_q_head = log_q_full.gather(-1, head_ids)
        log_u_head = log_p_full.gather(-1, head_ids)

    log_p0_head = log_u_head.detach()
    mask = torch.ones(B, S)

    epro_terms = compute_epro_transport_terms(
        sampler_topk_logprobs=log_q_head,
        prev_logprobs_at_sampler_topk=log_p0_head,
        policy_logprobs_at_sampler_topk=log_u_head,
        mask=mask,
        sampler_replay=sampler_replay,
    )
    sc_centering, sc_head_mass = compute_score_centering_term(
        sampler_topk_logprobs=log_q_head,
        policy_logprobs_at_sampler_topk=log_u_head,
        mask=mask,
        importance_sampling_mode=None,
    )

    torch.testing.assert_close(
        epro_terms["log_z"], torch.zeros(B, S), atol=1e-5, rtol=1e-5
    )
    torch.testing.assert_close(
        epro_terms["policy_shift"], torch.zeros(B, S), atol=1e-5, rtol=1e-5
    )
    torch.testing.assert_close(
        epro_terms["centering"], sc_centering, atol=1e-5, rtol=1e-5
    )
    torch.testing.assert_close(
        epro_terms["head_mass"], sc_head_mass, atol=1e-5, rtol=1e-5
    )

    g_epro = torch.autograd.grad(
        epro_terms["centering"].sum(), logits_p, retain_graph=True
    )[0]
    g_sc = torch.autograd.grad(sc_centering.sum(), logits_p)[0]
    torch.testing.assert_close(g_epro, g_sc, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("mode", ["incomplete_head", "full_head", "sampler_replay"])
def test_epro_transported_centering_has_zero_expected_gradient(mode):
    """E_{a ~ mu_tilde_theta}[grad_theta (log u(a) - C_tr)] == 0 (Theorem / Prop. 1)."""
    torch.manual_seed(17)
    V = 8
    K = V if mode == "full_head" else 4
    logits_q = torch.randn(1, 1, V)
    logits_p0 = logits_q + 0.3 * torch.randn(1, 1, V)
    logits_u = (logits_p0 + 0.4 * torch.randn(1, 1, V)).detach().requires_grad_(True)

    log_q_full = logits_q.log_softmax(dim=-1)
    log_p0_full = logits_p0.log_softmax(dim=-1)
    log_u_full = logits_u.log_softmax(dim=-1)
    head_ids = log_q_full.topk(K, dim=-1).indices

    if mode == "sampler_replay":
        q_h = logits_q.gather(-1, head_ids).clone()
        q_h[..., -1] = -float("inf")
        p0_h = logits_p0.gather(-1, head_ids).masked_fill(
            torch.isneginf(q_h), -float("inf")
        )
        u_h = logits_u.gather(-1, head_ids).masked_fill(
            torch.isneginf(q_h), -float("inf")
        )
        log_q_head = q_h - q_h.logsumexp(dim=-1, keepdim=True)
        log_p0_head = p0_h - p0_h.logsumexp(dim=-1, keepdim=True)
        log_u_head = u_h - u_h.logsumexp(dim=-1, keepdim=True)

        terms = compute_epro_transport_terms(
            sampler_topk_logprobs=log_q_head,
            prev_logprobs_at_sampler_topk=log_p0_head,
            policy_logprobs_at_sampler_topk=log_u_head,
            mask=torch.ones(1, 1),
            sampler_replay=True,
        )
        # Transported distribution mu_tilde over finite slots.
        valid = torch.isfinite(log_q_head)
        mu_unnorm = torch.where(
            valid,
            (log_q_head + log_u_head.detach() - log_p0_head).exp(),
            0.0,
        )
        mu_probs = mu_unnorm / mu_unnorm.sum(dim=-1, keepdim=True)
        expected_score = (
            mu_probs
            * (torch.where(valid, log_u_head, 0.0) - terms["centering"].unsqueeze(-1))
        ).sum()
        grad = torch.autograd.grad(expected_score, logits_u)[0]
        torch.testing.assert_close(grad, torch.zeros_like(grad), atol=1e-5, rtol=1e-5)
        return

    log_q_head = log_q_full.gather(-1, head_ids)
    log_p0_head = log_p0_full.gather(-1, head_ids)
    log_u_head = log_u_full.gather(-1, head_ids)

    terms = compute_epro_transport_terms(
        sampler_topk_logprobs=log_q_head,
        prev_logprobs_at_sampler_topk=log_p0_head,
        policy_logprobs_at_sampler_topk=log_u_head,
        mask=torch.ones(1, 1),
        sampler_replay=False,
    )

    # Construct the exact head-tail proxy distribution mu_tilde over all V actions.
    with torch.no_grad():
        q_head = log_q_head.exp()
        p0_head = log_p0_head.exp()
        u_head = log_u_head.exp()
        q_tail = (1.0 - q_head.sum(dim=-1)).clamp_min(EPRO_TAIL_FLOOR)
        p0_tail = (1.0 - p0_head.sum(dim=-1)).clamp_min(EPRO_TAIL_FLOOR)
        u_tail = (1.0 - u_head.sum(dim=-1)).clamp_min(EPRO_TAIL_FLOOR)
        rho0 = q_tail / p0_tail

        mu_unnorm = rho0.unsqueeze(-1) * log_u_full.detach().exp()
        head_unnorm = (log_q_head + log_u_head.detach() - log_p0_head).exp()
        mu_unnorm.scatter_(-1, head_ids, head_unnorm)
        z = (head_unnorm.sum(dim=-1) + rho0 * u_tail).clamp_min(EPRO_TAIL_FLOOR)
        mu_probs = mu_unnorm / z.unsqueeze(-1)

    expected_centered_logp = (
        mu_probs * (log_u_full - terms["centering"].unsqueeze(-1))
    ).sum()
    grad = torch.autograd.grad(expected_centered_logp, logits_u)[0]
    torch.testing.assert_close(grad, torch.zeros_like(grad), atol=1e-5, rtol=1e-5)


def test_epro_ssc_directionality():
    """SSC attenuates only outward moves (A * log(u/p0) > 0) when shift > tau."""
    torch.manual_seed(29)
    B, S, V, K = 1, 4, 10, 4
    logits_q = torch.randn(B, S, V)
    logits_p0 = logits_q.clone()
    # Large perturbation so policy_shift >> tau.
    logits_u = (logits_p0 + 1.5 * torch.randn(B, S, V)).detach().requires_grad_(True)

    log_q_full = logits_q.log_softmax(dim=-1)
    log_p0_full = logits_p0.log_softmax(dim=-1)
    log_u_full = logits_u.log_softmax(dim=-1)
    head_ids = log_q_full.topk(K, dim=-1).indices
    action_ids = head_ids[..., 0]

    log_q_head = log_q_full.gather(-1, head_ids)
    log_p0_head = log_p0_full.gather(-1, head_ids)
    log_u_head = log_u_full.gather(-1, head_ids)
    log_p0_a = log_p0_full.gather(-1, action_ids.unsqueeze(-1)).squeeze(-1)
    log_u_a = log_u_full.gather(-1, action_ids.unsqueeze(-1)).squeeze(-1)

    # Make advantage oppose log_r everywhere -> strictly inward moves.
    log_r = (log_u_a - log_p0_a).detach()
    adv_inward = -torch.sign(log_r)
    adv_inward = torch.where(adv_inward == 0, torch.ones_like(adv_inward), adv_inward)

    _, diag_in = compute_epro_token_loss(
        next_token_logprobs=log_u_a,
        prev_logprobs=log_p0_a,
        advantages=adv_inward,
        sampler_topk_logprobs=log_q_head,
        prev_logprobs_at_sampler_topk=log_p0_head,
        policy_logprobs_at_sampler_topk=log_u_head,
        mask=torch.ones(B, S),
        tis_cap=2.0,
        ssc_tau=0.05,
        ssc_sigma=0.05,
    )
    assert (diag_in["policy_shift"] > 0.05).all()
    torch.testing.assert_close(diag_in["ssc_gate"], torch.ones(B, S))
    torch.testing.assert_close(diag_in["ssc_attenuated"], torch.zeros(B, S))

    # Flip sign -> strictly outward moves -> strictly attenuated (< 1).
    _, diag_out = compute_epro_token_loss(
        next_token_logprobs=log_u_a,
        prev_logprobs=log_p0_a,
        advantages=-adv_inward,
        sampler_topk_logprobs=log_q_head,
        prev_logprobs_at_sampler_topk=log_p0_head,
        policy_logprobs_at_sampler_topk=log_u_head,
        mask=torch.ones(B, S),
        tis_cap=2.0,
        ssc_tau=0.05,
        ssc_sigma=0.05,
    )
    assert (diag_out["ssc_gate"] < 1.0).all()
    torch.testing.assert_close(diag_out["ssc_attenuated"], torch.ones(B, S))


def test_epro_masked_positions_and_filtered_slots_stay_finite():
    torch.manual_seed(31)
    B, S, K = 2, 4, 3
    log_q_head = torch.tensor(
        [
            [
                [-0.7, -1.2, -float("inf")],
                [-0.5, -1.5, -float("inf")],
                [0.0, 0.0, 0.0],
                [float("nan"), 0.0, 0.0],
            ],
            [
                [-0.6, -1.1, -float("inf")],
                [-0.8, -0.9, -float("inf")],
                [-float("inf"), -float("inf"), -float("inf")],
                [0.0, 0.0, 0.0],
            ],
        ]
    )
    log_p0_head = log_q_head.clone()
    log_u_head = (log_q_head.clone() - 0.1).requires_grad_(True)
    log_p0_a = torch.zeros(B, S)
    log_u_a = torch.zeros(B, S, requires_grad=True)
    advantages = torch.ones(B, S)
    mask = torch.tensor([[1.0, 1.0, 0.0, 0.0], [1.0, 1.0, 0.0, 0.0]])

    loss, diag = compute_epro_token_loss(
        next_token_logprobs=log_u_a,
        prev_logprobs=log_p0_a,
        advantages=advantages,
        sampler_topk_logprobs=log_q_head,
        prev_logprobs_at_sampler_topk=log_p0_head,
        policy_logprobs_at_sampler_topk=log_u_head,
        mask=mask,
        tis_cap=2.0,
        ssc_tau=0.125,
        ssc_sigma=0.0625,
        sampler_replay=True,
    )
    assert torch.isfinite(loss).all()
    for name, val in diag.items():
        assert torch.isfinite(val).all(), f"{name} had non-finite entries"
    # Masked-out positions carry zero loss and zero gradient.
    assert (loss[mask == 0] == 0).all()
    g_a, g_h = torch.autograd.grad(loss.sum(), (log_u_a, log_u_head))
    assert torch.isfinite(g_a).all()
    assert torch.isfinite(g_h).all()
    assert (g_a[mask == 0] == 0).all()
    assert (g_h[mask == 0] == 0).all()
    assert (g_h[..., 2] == 0).all()


@pytest.mark.parametrize("sampling_params", [None, _REPLAY])
def test_epro_prepare_loss_input_and_clipped_pg_loss_fn(sampling_params):
    torch.manual_seed(43)
    B, S, V, K = 2, 6, 11, 3
    logits_p0 = torch.randn(B, S, V)
    logits_u = (logits_p0 + 0.25 * torch.randn(B, S, V)).detach().requires_grad_(True)

    ids = torch.stack([torch.randperm(V)[:K] for _ in range(B * S)]).view(B, S, K)
    kept = K if sampling_params is None else K - 1
    sampler_lp = torch.full((B, S, K), -math.log(kept))
    if sampling_params is not None:
        sampler_lp[..., -1] = -float("inf")

    if sampling_params is None:
        p0_head = logits_p0[:, :-1].log_softmax(-1).gather(-1, ids[:, 1:])
        p0_tok = p0_head[..., 0]
    else:
        support = ids[:, 1:].masked_fill(torch.isneginf(sampler_lp[:, 1:]), 0)
        z = logits_p0[:, :-1].gather(-1, support)
        z = z.masked_fill(torch.isneginf(sampler_lp[:, 1:]), -float("inf"))
        p0_head = z - z.logsumexp(-1, keepdim=True)
        p0_tok = p0_head[..., 0]

    prev_logprobs = torch.cat([torch.zeros(B, 1), p0_tok], dim=1)
    prev_head = torch.cat([torch.zeros(B, 1, K), p0_head], dim=1)

    token_mask = torch.ones(B, S)
    token_mask[:, 0] = 0.0
    data = BatchedDataDict(
        {
            "input_ids": ids[..., 0],
            "token_mask": token_mask,
            "sample_mask": torch.ones(B),
            "advantages": torch.randn(B, S),
            "prev_logprobs": prev_logprobs,
            "generation_logprobs": sampler_lp[..., 0],
            SAMPLER_TOPK_TOKEN_IDS_FIELD: ids,
            SAMPLER_TOPK_LOGPROBS_FIELD: sampler_lp,
            PREV_LOGPROBS_AT_SAMPLER_TOPK_FIELD: prev_head,
        }
    )

    cfg = ClippedPGLossConfig(
        ratio_clip_min=0.2,
        ratio_clip_max=0.2,
        ratio_clip_c=None,
        reference_policy_kl_penalty=0.0,
        disable_ppo_ratio=False,
        use_on_policy_kl_approximation=False,
        use_importance_sampling_correction=False,
        token_level_loss=True,
        epro=True,
        epro_tis_cap=2.0,
        epro_ssc_tau=0.125,
        epro_ssc_sigma=0.0625,
    )
    loss_fn = ClippedPGLossFn(cfg)

    for metric_name in (
        "epro_head_mass",
        "epro_log_z",
        "epro_policy_shift",
        "epro_tis_weight",
        "epro_tis_oob_ratio",
        "epro_ssc_gate",
        "epro_ssc_attenuated_frac",
    ):
        assert loss_fn.metric_normalizations[metric_name] == MetricNormalizer.TOKENS

    prepared, data = prepare_loss_input(
        logits_u, data, loss_fn, sampling_params=sampling_params, chunk_size=2
    )
    loss, metrics = loss_fn(
        data=data,
        global_valid_seqs=torch.tensor(float(B)),
        global_valid_toks=token_mask[:, 1:].sum(),
        **prepared,
    )
    assert torch.isfinite(loss)
    loss.backward()
    assert logits_u.grad is not None and torch.isfinite(logits_u.grad).all()
    for metric_name in (
        "epro_head_mass",
        "epro_log_z",
        "epro_policy_shift",
        "epro_tis_weight",
        "epro_tis_oob_ratio",
        "epro_ssc_gate",
        "epro_ssc_attenuated_frac",
    ):
        assert metric_name in metrics
        assert math.isfinite(metrics[metric_name])


def test_epro_prepare_loss_input_requires_prev_head():
    ids = torch.zeros(2, 5, 3, dtype=torch.long)
    data = BatchedDataDict(
        {
            "input_ids": ids[..., 0],
            "token_mask": torch.ones(2, 5),
            "sample_mask": torch.ones(2),
            SAMPLER_TOPK_TOKEN_IDS_FIELD: ids,
            SAMPLER_TOPK_LOGPROBS_FIELD: torch.full((2, 5, 3), -1.0),
        }
    )
    loss_fn = SimpleNamespace(
        input_type=LossInputType.LOGPROB, score_centering=False, epro=True
    )
    with pytest.raises(ValueError, match="prev_logprobs_at_sampler_topk"):
        prepare_loss_input(torch.randn(2, 5, 7), data, loss_fn)


@pytest.mark.parametrize(
    "overrides",
    [
        {"score_centering": True},
        {"force_on_policy_ratio": True},
        {"use_importance_sampling_correction": True},
        {"sequence_level_importance_ratios": True},
        {"use_cispo": True},
        {"disable_ppo_ratio": True},
        {"epro_tis_cap": 0.0},
        {"epro_ssc_tau": -0.1},
        {"epro_ssc_sigma": 0.0},
    ],
)
def test_epro_loss_fn_rejects_invalid_configs(overrides):
    base = dict(
        ratio_clip_min=0.2,
        ratio_clip_max=0.2,
        ratio_clip_c=None,
        reference_policy_kl_penalty=0.0,
        disable_ppo_ratio=False,
        use_on_policy_kl_approximation=False,
        use_importance_sampling_correction=False,
        token_level_loss=True,
        epro=True,
    )
    base.update(overrides)
    with pytest.raises(AssertionError):
        ClippedPGLossFn(ClippedPGLossConfig(**base))


@pytest.mark.parametrize("sampling_params", [None, _REPLAY])
def test_automodel_logprobs_post_processor_collects_sampler_topk_head(sampling_params):
    from nemo_rl.models.automodel.data import ProcessedInputs
    from nemo_rl.models.automodel.train import LogprobsPostProcessor

    torch.manual_seed(53)
    B, S, V, K = 2, 6, 10, 3
    logits = torch.randn(B, S, V)
    ids = torch.stack([torch.randperm(V)[:K] for _ in range(B * S)]).view(B, S, K)
    kept = K if sampling_params is None else K - 1
    sampler_lp = torch.full((B, S, K), -math.log(kept))
    if sampling_params is not None:
        sampler_lp[..., -1] = -float("inf")

    input_lengths = torch.tensor([6, 4])
    data = BatchedDataDict(
        {
            "input_ids": ids[..., 0],
            "input_lengths": input_lengths,
            "token_mask": torch.ones(B, S),
            "sample_mask": torch.ones(B),
            SAMPLER_TOPK_TOKEN_IDS_FIELD: ids,
            SAMPLER_TOPK_LOGPROBS_FIELD: sampler_lp,
        }
    )
    processed = ProcessedInputs(
        input_ids=ids[..., 0],
        seq_len=S,
        attention_mask=torch.ones(B, S),
        position_ids=torch.arange(S).unsqueeze(0).expand(B, -1),
        flash_attn_kwargs=SimpleNamespace(cu_seqlens_q=None),
        vlm_kwargs={},
    )
    post = LogprobsPostProcessor(
        cfg={"logprob_chunk_size": 2},
        enable_seq_packing=False,
        sampling_params=sampling_params,
        collect_sampler_topk_logprobs=True,
    )
    tok_lp, head_lp = post(
        logits=logits,
        data_dict=data,
        processed_inputs=processed,
        original_batch_size=B,
        original_seq_len=S,
        cp_sharder=None,
    )
    assert tok_lp.shape == (B, S)
    assert head_lp.shape == (B, S, K)
    # Position 0 and padded tail (row 1, positions 4..5) are zeroed.
    assert (head_lp[:, 0] == 0).all()
    assert (head_lp[1, 4:] == 0).all()
    # Slot 0 of head_lp equals tok_lp on valid positions.
    torch.testing.assert_close(head_lp[0, 1:6, 0], tok_lp[0, 1:6])
    torch.testing.assert_close(head_lp[1, 1:4, 0], tok_lp[1, 1:4])


def test_single_controller_epro_and_multi_minibatch_grpo_config():
    from nemo_rl.algorithms.single_controller_utils.advantage_stage import (
        AdvantageStageConfig,
    )
    from nemo_rl.algorithms.single_controller_utils.config import (
        grpo_policy_minibatches,
        validate_single_controller_config,
    )
    from nemo_rl.algorithms.single_controller_utils.setup import (
        _megatron_train_iters,
        _trainer_warmup_skip_reason,
    )
    from tests.unit.single_controller.test_setup import _make_master_config

    mc = _make_master_config()
    mc.grpo.num_prompts_per_step = 4
    mc.grpo.num_generations_per_prompt = 2
    mc.async_rl.min_groups_for_streaming_train = 4
    mc.policy["train_global_batch_size"] = 4  # 8 samples / 4 = 2 minibatches
    mc.policy["generation"]["backend"] = "vllm"
    mc.policy["generation"]["top_logprobs"] = 8
    mc.policy["generation"]["temperature"] = 1.0
    mc.policy["generation"]["top_k"] = None
    mc.policy["generation"]["top_p"] = 1.0
    mc.token_capture.enabled = True
    mc.loss_fn = mc.loss_fn.model_copy(
        update={
            "epro": True,
            "score_centering": False,
            "force_on_policy_ratio": False,
            "use_importance_sampling_correction": False,
        }
    )

    validate_single_controller_config(mc)
    assert grpo_policy_minibatches(mc) == 2

    # Megatron train_iters scales by the minibatch count.
    mc_meg = copy.deepcopy(mc)
    mc_meg.policy["megatron_cfg"] = {"enabled": True}
    mc_meg.grpo.max_num_steps = 10
    policy_iters, value_iters = _megatron_train_iters(mc_meg)
    assert policy_iters == 20
    assert value_iters is None
    assert (
        _trainer_warmup_skip_reason(mc_meg, is_ppo=False, opd=False, steps_left=True)
        == "EPRO is not covered"
    )

    # Train fields include both sampler head and prev trainer head.
    stage_cfg = AdvantageStageConfig.from_master_config(mc)
    train_fields = stage_cfg.train_fields(mc)
    assert SAMPLER_TOPK_TOKEN_IDS_FIELD in train_fields
    assert SAMPLER_TOPK_LOGPROBS_FIELD in train_fields
    assert PREV_LOGPROBS_AT_SAMPLER_TOPK_FIELD in train_fields

    # Streaming multi-minibatch GRPO is rejected.
    mc_stream = copy.deepcopy(mc)
    mc_stream.async_rl.min_groups_for_streaming_train = 2
    with pytest.raises(ValueError, match="must equal policy.train_global_batch_size"):
        validate_single_controller_config(mc_stream)

    # Multi-minibatch GRPO with force_on_policy_ratio=True is rejected.
    mc_forced = copy.deepcopy(mc)
    mc_forced.loss_fn = mc_forced.loss_fn.model_copy(
        update={"epro": False, "force_on_policy_ratio": True}
    )
    mc_forced.policy["generation"]["top_logprobs"] = 0
    with pytest.raises(ValueError, match="must equal policy.train_global_batch_size"):
        validate_single_controller_config(mc_forced)

    # EPRO with top_logprobs == 0 is rejected.
    mc_no_topk = copy.deepcopy(mc)
    mc_no_topk.policy["generation"]["top_logprobs"] = 0
    with pytest.raises(ValueError, match="top_logprobs > 0"):
        validate_single_controller_config(mc_no_topk)

    # EPRO + score_centering is rejected.
    mc_both = copy.deepcopy(mc)
    mc_both.loss_fn = mc_both.loss_fn.model_copy(update={"score_centering": True})
    with pytest.raises(ValueError, match="mutually exclusive"):
        validate_single_controller_config(mc_both)


def test_aggregate_minibatch_step_metrics():
    mb1 = {
        "loss": torch.tensor(1.0),
        "grad_norm": torch.tensor(2.0),
        "total_flops": 100.0,
        "num_ranks": 8,
        "all_mb_metrics": {
            "global_valid_toks": [50.0],
            "probs_ratio_min": [0.8],
            "probs_ratio_max": [1.2],
            "epro_policy_shift": [0.10],
        },
    }
    mb2 = {
        "loss": torch.tensor(3.0),
        "grad_norm": torch.tensor(4.0),
        "total_flops": 150.0,
        "num_ranks": 8,
        "all_mb_metrics": {
            "global_valid_toks": [60.0],
            "probs_ratio_min": [0.6],
            "probs_ratio_max": [1.5],
            "epro_policy_shift": [0.30],
        },
    }
    agg = aggregate_minibatch_step_metrics([mb1, mb2])
    assert agg["loss"] == pytest.approx(2.0)
    assert agg["grad_norm"] == pytest.approx(3.0)
    assert agg["total_flops"] == pytest.approx(250.0)
    assert agg["num_ranks"] == 8
    assert agg["global_valid_toks"] == pytest.approx(110.0)
    assert agg["probs_ratio_min"] == pytest.approx(0.6)
    assert agg["probs_ratio_max"] == pytest.approx(1.5)
    assert agg["epro_policy_shift"] == pytest.approx(0.20)
