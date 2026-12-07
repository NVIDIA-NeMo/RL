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

"""Execution-Policy Robust Optimization (EPRO): transport, TSC, and SSC."""

import torch

EPRO_TAIL_FLOOR = 1e-8


def compute_epro_transport_terms(
    policy_logprobs_at_sampler_topk: torch.Tensor,
    *,
    prev_logprobs_at_sampler_topk: torch.Tensor,
    sampler_topk_logprobs: torch.Tensor,
    token_mask: torch.Tensor,
    sampler_replay: bool,
    tail_floor: float = EPRO_TAIL_FLOOR,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Per-token transported score-centering correction, log normalizer, and Policy Shift.

    Implements the head-tail transport estimator from EPRO (arXiv:2611.32810,
    Appendix B). Let ``q = mu_0`` be the rollout sampler, ``p0 = pi_0`` the
    rollout-checkpoint trainer, and ``u = pi_theta`` the current trainer. The
    current execution policy is estimated by transporting training-policy
    changes from ``mu_0``:

    ``mhat(v) ∝ q(v) * u(v) / p0(v)``

    On the recorded top-k head ``H`` this is exact; outside ``H`` the execution
    tail is proxied by ``rho0 * p0(v)`` with ``rho0 = (1 - q(H)) / (1 - p0(H))``,
    giving normalizer ``Z = sum_H q*u/p0 + rho0 * (1 - u(H))`` and centering
    correction ``C = sum_H sg(mhat(v) - rho0 * u(v) / Z) * log u(v)``, whose
    gradient is ``E_{mhat}[grad log u(v)]``.

    Under ``sampler_replay`` the head holds the sampler's full kept support
    ``S_q`` (filtered slots carry ``-inf``), so there is no tail (``rho0 = 0``)
    and Policy Shift is computed over the finite head slots only.

    Args:
        policy_logprobs_at_sampler_topk: Current trainer log-probs ``log u`` at
            the sampler's top-k ids, ``[B, S, k]``, carrying gradients.
        prev_logprobs_at_sampler_topk: Rollout-checkpoint trainer log-probs
            ``log p0`` at those same ids, ``[B, S, k]``.
        sampler_topk_logprobs: Rollout sampler log-probs ``log q`` at those ids,
            ``[B, S, k]``; ``-inf`` where sampling filters removed the id.
        token_mask: Active token/sample positions ``[B, S]``.
        sampler_replay: Whether trainer log-probs are renormalized over ``S_q``
            so the head covers the full support and ``rho0 = 0``.
        tail_floor: Numerical floor for tail probability masses.

    Returns:
        Tuple ``(correction, log_z, policy_shift, head_mass)``, each ``[B, S]``
        in float32 and zeroed on inactive positions. Only ``correction`` carries
        a gradient (through ``policy_logprobs_at_sampler_topk``).
    """
    active = token_mask.bool()
    slots = active.unsqueeze(-1) & ~torch.isneginf(sampler_topk_logprobs)
    log_u = torch.where(slots, policy_logprobs_at_sampler_topk.float(), 0.0)
    log_p0 = torch.where(slots, prev_logprobs_at_sampler_topk.detach().float(), 0.0)
    log_q = torch.where(slots, sampler_topk_logprobs.detach().float(), 0.0)

    with torch.no_grad():
        log_u_det = log_u.detach()
        u = torch.where(slots, log_u_det.exp(), 0.0)
        p0 = torch.where(slots, log_p0.exp(), 0.0)
        q = torch.where(slots, log_q.exp(), 0.0)
        q_head_mass = q.sum(-1)
        p0_head_mass = p0.sum(-1)
        u_head_mass = u.sum(-1)

        head_terms = log_q + log_u_det - log_p0
        head_weights = torch.where(slots, head_terms.exp(), 0.0)
        dl_head = torch.where(slots, log_u_det - log_p0, 0.0)

        if sampler_replay:
            rho = torch.zeros_like(q_head_mass)
            z = head_weights.sum(-1).clamp_min(tail_floor)
            w_shift = p0 / p0_head_mass.clamp_min(tail_floor).unsqueeze(-1)
            d_mean = (w_shift * dl_head).sum(-1, keepdim=True)
            policy_shift = (
                (w_shift * (dl_head - d_mean).square()).sum(-1).clamp_min(0.0).sqrt()
            )
        else:
            q_tail = (1.0 - q_head_mass).clamp_min(tail_floor)
            p0_tail = (1.0 - p0_head_mass).clamp_min(tail_floor)
            u_tail = (1.0 - u_head_mass).clamp_min(tail_floor)
            rho = q_tail / p0_tail
            z = (head_weights.sum(-1) + rho * u_tail).clamp_min(tail_floor)

            dl = torch.cat(
                [dl_head, (u_tail.log() - p0_tail.log()).unsqueeze(-1)], dim=-1
            )
            w_shift = torch.cat([p0, p0_tail.unsqueeze(-1)], dim=-1)
            w_shift = w_shift / w_shift.sum(-1, keepdim=True).clamp_min(tail_floor)
            d_mean = (w_shift * dl).sum(-1, keepdim=True)
            policy_shift = (
                (w_shift * (dl - d_mean).square()).sum(-1).clamp_min(0.0).sqrt()
            )

        log_z = z.log()
        mhat_head = torch.where(slots, (head_terms - log_z.unsqueeze(-1)).exp(), 0.0)
        coeff = torch.where(slots, mhat_head - (rho / z).unsqueeze(-1) * u, 0.0)

    correction = (coeff.detach() * log_u).sum(-1)
    return (
        torch.where(active, correction, 0.0),
        torch.where(active, log_z, 0.0),
        torch.where(active, policy_shift, 0.0),
        torch.where(active, q_head_mass, 0.0),
    )


def compute_epro_token_loss(
    curr_logprobs: torch.Tensor,
    *,
    prev_logprobs: torch.Tensor,
    advantages: torch.Tensor,
    correction: torch.Tensor,
    log_z: torch.Tensor,
    policy_shift: torch.Tensor,
    mask: torch.Tensor,
    tis_cap: float | None,
    ssc_tau: float,
    ssc_sigma: float,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Per-token EPRO surrogate loss with Shift-Aware Soft Clipping (SSC).

    Computes ``-sg(A * min(w, C) * kappa) * (log u(a) - correction)`` where
    ``log w = log u(a) - log p0(a) - log Z`` is the transported importance
    weight ``mhat(a) / mu_0(a)`` and ``kappa = exp(-relu(shift - tau) / sigma)``
    attenuates outward updates (``A * log(u(a) / p0(a)) > 0``).

    Args:
        curr_logprobs: Current trainer log-probs ``log u(a_t)``, ``[B, S]``.
        prev_logprobs: Rollout-checkpoint trainer log-probs ``log p0(a_t)``, ``[B, S]``.
        advantages: Per-token advantages ``A_t``, ``[B, S]``.
        correction: Differentiable transported score-centering term, ``[B, S]``.
        log_z: Detached log transport normalizer ``log Z``, ``[B, S]``.
        policy_shift: Detached bucketed Policy Shift ``[B, S]``.
        mask: Active token/sample mask ``[B, S]``.
        tis_cap: Upper cap ``C`` on transported importance weights, or ``None``.
        ssc_tau: Policy Shift threshold ``tau`` where SSC attenuation begins.
        ssc_sigma: Positive scale ``sigma`` controlling SSC attenuation strength.

    Returns:
        Tuple ``(token_loss, stats)`` where ``token_loss`` is ``[B, S]`` float32
        and ``stats`` holds detached ``[B, S]`` tensors ``w``, ``w_capped``,
        ``w_oob``, ``kappa``, and ``attenuated``.
    """
    if tis_cap is not None and tis_cap <= 0:
        raise ValueError(f"epro_tis_cap must be positive or None, got {tis_cap}")
    if ssc_sigma <= 0:
        raise ValueError(f"epro_ssc_sigma must be positive, got {ssc_sigma}")

    active = mask.bool()
    log_u_a = torch.where(active, curr_logprobs.float(), 0.0)
    log_p0_a = torch.where(active, prev_logprobs.detach().float(), 0.0)
    corr = torch.where(active, correction.float(), 0.0)

    with torch.no_grad():
        log_r = log_u_a.detach() - log_p0_a
        log_w = log_r - torch.where(active, log_z.float(), 0.0)
        w = log_w.clamp(max=20.0).exp()
        if tis_cap is not None:
            w_capped = w.clamp(max=tis_cap)
            w_oob = (w > tis_cap).float()
        else:
            w_capped = w
            w_oob = torch.zeros_like(w)

        adv = torch.where(active, advantages.detach().float(), 0.0)
        outward = (adv * log_r) > 0
        excess = (torch.where(active, policy_shift.float(), 0.0) - ssc_tau).clamp_min(
            0.0
        )
        kappa = torch.where(
            outward, (-excess / ssc_sigma).exp(), torch.ones_like(excess)
        )
        attenuated = (outward & (excess > 0)).float()
        scale = adv * w_capped * kappa

    token_loss = -scale * (log_u_a - corr)
    token_loss = torch.where(active, token_loss, 0.0)
    return token_loss, {
        "w": torch.where(active, w, 0.0),
        "w_capped": torch.where(active, w_capped, 0.0),
        "w_oob": torch.where(active, w_oob, 0.0),
        "kappa": torch.where(active, kappa, 0.0),
        "attenuated": torch.where(active, attenuated, 0.0),
    }
