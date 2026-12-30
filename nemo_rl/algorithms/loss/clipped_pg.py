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

from typing import Optional

import torch

from nemo_rl.algorithms.loss.interfaces import ObjectiveReduction
from nemo_rl.algorithms.utils import calculate_kl
from nemo_rl.utils.tensor_ops import masked_max, masked_mean, masked_min


def materialize_scalar_metrics(
    metrics: dict[str, torch.Tensor], dtype: torch.dtype
) -> dict[str, float]:
    """Copy scalar metrics to the host in one synchronization."""
    values: list[float] = (
        torch.stack(
            tuple(
                value.detach().to(dtype=dtype).reshape(()) for value in metrics.values()
            )
        )
        .cpu()
        .tolist()
    )
    return dict(zip(metrics, values, strict=True))


def adaptive_ppo_clip_kept_mask(
    importance_weights: torch.Tensor,
    *,
    advantages: torch.Tensor,
    lower_bound: float,
    upper_bound: float,
    outer_bound: float,
) -> torch.Tensor:
    return (
        (importance_weights <= outer_bound)
        & ((advantages >= 0) | (importance_weights >= lower_bound))
        & ((advantages <= 0) | (importance_weights <= upper_bound))
    )


@torch.no_grad()
def clipped_pg_diagnostic_metrics(
    *,
    curr_logprobs: torch.Tensor,
    prev_logprobs: torch.Tensor,
    generation_logprobs: torch.Tensor,
    ratios: torch.Tensor,
    ratios_clamped: torch.Tensor,
    mask: torch.Tensor,
    global_valid_toks: torch.Tensor,
    reference_policy_kl_type: str,
) -> dict[str, torch.Tensor]:
    """Compute optional diagnostics for the full metric set."""
    gen_kl_error = masked_mean(
        calculate_kl(
            logprobs=generation_logprobs,
            logprobs_reference=prev_logprobs,
            kl_type=reference_policy_kl_type,
            input_clamp_value=None,
            output_clamp_value=None,
        ),
        mask,
        global_normalization_factor=global_valid_toks,
    )
    policy_kl_error = masked_mean(
        calculate_kl(
            logprobs=prev_logprobs,
            logprobs_reference=generation_logprobs,
            kl_type=reference_policy_kl_type,
            input_clamp_value=None,
            output_clamp_value=None,
        ),
        mask,
        global_normalization_factor=global_valid_toks,
    )

    # Jensen-Shannon divergence via KL(P_train || M) and KL(P_gen || M).
    log_mixture = torch.log(
        0.5 * torch.exp(prev_logprobs) + 0.5 * torch.exp(generation_logprobs)
    )
    prev_to_mixture = prev_logprobs - log_mixture
    gen_to_mixture = generation_logprobs - log_mixture
    kl_prev_to_mixture = torch.exp(prev_to_mixture) - prev_to_mixture - 1
    kl_gen_to_mixture = torch.exp(gen_to_mixture) - gen_to_mixture - 1
    js_divergence_error = masked_mean(
        0.5 * kl_prev_to_mixture + 0.5 * kl_gen_to_mixture,
        mask,
        global_normalization_factor=global_valid_toks,
    )
    seq_entropy_approx = -masked_mean(
        torch.exp(curr_logprobs - generation_logprobs) * curr_logprobs,
        mask,
        global_normalization_factor=global_valid_toks,
    )

    return {
        "probs_ratio": masked_mean(
            ratios, mask, global_normalization_factor=global_valid_toks
        ),
        "probs_ratio_clamped": masked_mean(
            ratios_clamped, mask, global_normalization_factor=global_valid_toks
        ),
        "probs_ratio_min": masked_min(ratios, mask),
        "probs_ratio_max": masked_max(ratios, mask),
        "probs_ratio_clamped_min": masked_min(ratios_clamped, mask),
        "probs_ratio_clamped_max": masked_max(ratios_clamped, mask),
        "gen_kl_error": gen_kl_error,
        "policy_kl_error": policy_kl_error,
        "js_divergence_error": js_divergence_error,
        "approx_entropy": seq_entropy_approx,
    }


def clipped_pg_ratios(
    curr_logprobs: torch.Tensor,
    *,
    prev_logprobs: torch.Tensor,
    token_mask: torch.Tensor,
    ratio_clip_min: float,
    ratio_clip_max: float,
    disable_ppo_ratio: bool,
    force_on_policy_ratio: bool,
    sequence_level_importance_ratios: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute policy ratios for the actor or for ungated diagnostics."""
    if force_on_policy_ratio:
        # Ratio is one in the forward pass, but gradients still flow.
        ratios = (curr_logprobs - curr_logprobs.detach()).exp()
        ratios_clamped = ratios
    elif not disable_ppo_ratio:
        log_ratios = curr_logprobs - prev_logprobs
        if sequence_level_importance_ratios:
            seq_ratio = masked_mean(log_ratios, token_mask, dim=-1).unsqueeze(-1).exp()
            ratios = seq_ratio.expand_as(curr_logprobs)
        else:
            ratios = log_ratios.exp()
        ratios_clamped = ratios.clamp(1.0 - ratio_clip_min, 1.0 + ratio_clip_max)
    else:
        ratios = curr_logprobs
        ratios_clamped = curr_logprobs
    return ratios, ratios_clamped


def clipped_pg_actor_objective(
    curr_logprobs: torch.Tensor,
    *,
    prev_logprobs: torch.Tensor,
    advantages: torch.Tensor,
    token_mask: torch.Tensor,
    mask: torch.Tensor,
    sample_mask: torch.Tensor,
    importance_weights: Optional[torch.Tensor],
    objective_denominator: torch.Tensor,
    ratio_clip_min: float,
    ratio_clip_max: float,
    ratio_clip_c: float,
    disable_ppo_ratio: bool,
    force_on_policy_ratio: bool,
    sequence_level_importance_ratios: bool,
    use_cispo: bool,
    reduction: ObjectiveReduction,
    per_response_weights: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute and reduce the actor objective in one compilable region."""
    ratios, ratios_clamped = clipped_pg_ratios(
        curr_logprobs,
        prev_logprobs=prev_logprobs,
        token_mask=token_mask,
        ratio_clip_min=ratio_clip_min,
        ratio_clip_max=ratio_clip_max,
        disable_ppo_ratio=disable_ppo_ratio,
        force_on_policy_ratio=force_on_policy_ratio,
        sequence_level_importance_ratios=sequence_level_importance_ratios,
    )

    if use_cispo:
        clip_loss = -advantages * ratios_clamped.detach() * curr_logprobs
    else:
        clip_loss = torch.maximum(-advantages * ratios, -advantages * ratios_clamped)

    # Dual-clipping; see https://arxiv.org/pdf/1912.09729.
    if ratio_clip_c > 0:
        clip_loss = torch.where(
            advantages < 0,
            torch.minimum(clip_loss, -advantages * ratio_clip_c),
            clip_loss,
        )

    actor_values = (
        clip_loss if importance_weights is None else importance_weights * clip_loss
    )
    actor_loss = reduction.reduce(
        actor_values,
        token_mask=token_mask,
        sample_mask=sample_mask,
        mask=mask,
        denominator=objective_denominator,
        per_response_weights=per_response_weights,
    )
    return actor_loss, ratios, ratios_clamped
