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
"""SDPO loss function (logit-level self-distillation).

Reference: Hübotter et al. (2026) "Reinforcement Learning via Self-Distillation"
           arXiv:2601.20802
"""

from typing import Any, NotRequired, Optional, TypedDict

import torch
from pydantic import BaseModel

from nemo_rl.algorithms.loss.interfaces import (
    LossFunction,
    LossInputType,
    LossType,
)
from nemo_rl.distributed.batched_data_dict import BatchedDataDict

_KL_TYPES = ("reverse", "js", "forward")


class SDPOLossConfig(BaseModel, extra="forbid"):
    """Configuration for the SDPO (Self-Distillation Policy Optimization) loss."""

    # Minimum reward for a rollout to count as successful (used by sdpo_train).
    success_reward_threshold: float
    # Divergence between student and teacher: "reverse" KL(student || teacher)
    # (paper, with feedback), "js" Jensen-Shannon (paper, without feedback) or
    # "forward" KL(teacher || student).
    kl_type: str = "reverse"
    # Truncated importance-sampling correction for off-policy mini-batch
    # updates (paper: "Rollout importance sampling clip" = 2): each token's
    # loss is weighted by min(pi_theta / pi_rollout, clip), detached. None
    # disables it. Requires data["generation_logprobs"].
    rollout_importance_sampling_clip: Optional[float] = None


class SDPOLossDataDict(TypedDict):
    """Required keys in the data BatchedDataDict for SDPOLossFn."""

    input_ids: torch.Tensor  # [B, S]
    token_mask: torch.Tensor  # [B, S]      1 = response token
    sample_mask: torch.Tensor  # [B]         1 = valid sample
    sdpo_mask: torch.Tensor  # [B]         1 = sample has a teacher
    # [B, S, K] full-vocabulary teacher log-probs at the K ids, aligned to
    # student positions (see full_vocab_topk_logprobs below).
    teacher_topk_logits: torch.Tensor
    teacher_topk_indices: torch.Tensor  # [B, S, K]
    generation_logprobs: NotRequired[
        torch.Tensor
    ]  # [B, S]  rollout-policy logprobs; required when rollout_importance_sampling_clip is set


class SDPOLossFn(LossFunction):
    """Self-Distillation Policy Optimization loss (logit-level divergence).

    Trains the student (current policy on the original prompt) towards the
    self-teacher (the policy conditioned on feedback f):

        L(θ) = Σ_t  D( π_θ(·|x, y_<t) , stopgrad q(·|x, f, y_<t) )

    The divergence is approximated on K token ids per position plus one
    remainder bucket (paper A.3): with p and q the full-vocabulary
    probabilities at the K ids, both distributions get a (K+1)-th category of
    mass 1 - Σ p and 1 - Σ q, and D is taken over the K+1 categories.

    The loss of a mini-batch is the token mean per rollout, averaged over the
    rollouts. Rollouts without a teacher (sdpo_mask=0) contribute zero.
    """

    loss_type = LossType.TOKEN_LEVEL
    input_type = LossInputType.DISTILLATION
    # Contract with prepare_loss_input (see LossFunction): student and teacher
    # arrive as full-vocabulary log-probs at the K ids, which the remainder
    # bucket needs.
    full_vocab_topk_logprobs = True

    def __init__(self, cfg: SDPOLossConfig):
        # Accept a plain dict (e.g. from unit tests) as well as a validated model.
        if isinstance(cfg, dict):
            cfg = SDPOLossConfig(**cfg)
        self.kl_type: str = cfg.kl_type
        self.rollout_importance_sampling_clip: Optional[float] = (
            cfg.rollout_importance_sampling_clip
        )
        if self.kl_type not in _KL_TYPES:
            raise ValueError(
                f"SDPOLossFn: kl_type must be one of {_KL_TYPES}, got {self.kl_type!r}"
            )
        if (
            self.rollout_importance_sampling_clip is not None
            and self.rollout_importance_sampling_clip <= 0.0
        ):
            raise ValueError(
                f"SDPOLossFn: rollout_importance_sampling_clip must be > 0 (or None to disable), "
                f"got {self.rollout_importance_sampling_clip}"
            )

    def __call__(
        self,
        student_topk_logprobs: torch.Tensor,
        teacher_topk_logprobs: torch.Tensor,
        H_all: Optional[torch.Tensor],
        data: BatchedDataDict,
        global_valid_seqs: torch.Tensor,
        global_valid_toks: torch.Tensor,
        next_token_logprobs: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        """Compute the SDPO loss.

        Args:
            student_topk_logprobs: full-vocabulary log π_θ at the K ids, shape [B, S-1, K].
            teacher_topk_logprobs: full-vocabulary log q at the K ids, shape [B, S-1, K].
            H_all: unused; part of the distillation loss input.
            data: must contain keys defined in SDPOLossDataDict.
            global_valid_seqs: number of valid sequences in the global batch.
            global_valid_toks: unused.
            next_token_logprobs: log π_θ at the sampled tokens from this
                training forward, shape [B, S-1]. Required with
                rollout_importance_sampling_clip; prepare_loss_input supplies it.

        Returns:
            (loss, metrics)
        """
        # Remainder bucket: append log(1 - Σ p) to both sides. The student's
        # bucket carries gradient through Σ exp(logprobs). eps must be
        # representable next to 1.0 in fp32 (spacing ~1.2e-7): with 1e-8 the
        # clamp would be a no-op and log1p(-1.0) = -inf would turn into NaN on
        # near-deterministic tokens whose top-k mass is numerically 1.0.
        eps = 1e-6
        student_sum = student_topk_logprobs.exp().sum(dim=-1).clamp(max=1.0 - eps)
        teacher_sum = teacher_topk_logprobs.exp().sum(dim=-1).clamp(max=1.0 - eps)
        student_logprobs = torch.cat(
            [student_topk_logprobs, torch.log1p(-student_sum).unsqueeze(-1)], dim=-1
        )
        teacher_logprobs = torch.cat(
            [teacher_topk_logprobs, torch.log1p(-teacher_sum).unsqueeze(-1)], dim=-1
        )
        student_probs = student_logprobs.exp()  # [B, S-1, K+1]
        teacher_probs = teacher_logprobs.exp()  # [B, S-1, K+1]

        if self.kl_type == "reverse":
            per_category = student_probs * (student_logprobs - teacher_logprobs)
        elif self.kl_type == "forward":
            per_category = teacher_probs * (teacher_logprobs - student_logprobs)
        else:
            # Jensen-Shannon: bounded in [0, log 2] per position.
            log_mixture = (0.5 * (student_probs + teacher_probs)).clamp_min(1e-12).log()
            per_category = 0.5 * student_probs * (
                student_logprobs - log_mixture
            ) + 0.5 * teacher_probs * (teacher_logprobs - log_mixture)
        per_token_loss = per_category.sum(dim=-1)  # [B, S-1]

        # Truncated rollout importance sampling. With several off-policy
        # mini-batch updates per rollout step, the prefixes y_<t were sampled
        # from the rollout policy, not the current one; reweighting each token
        # by min(pi_theta / pi_rollout, clip), detached, corrects for that.
        rollout_is_ratio: Optional[torch.Tensor] = None
        if self.rollout_importance_sampling_clip is not None:
            assert next_token_logprobs is not None, (
                "SDPOLossFn: rollout_importance_sampling_clip requires the "
                "current-policy logprobs (next_token_logprobs) from the "
                "training forward; prepare_loss_input supplies them."
            )
            assert "generation_logprobs" in data, (
                "SDPOLossFn: rollout_importance_sampling_clip requires "
                "data['generation_logprobs'] (rollout-policy logprobs)."
            )
            max_len = per_token_loss.shape[1]
            # Prefer unfiltered logprobs when top-k/top-p training filtering is
            # active, consistent with the unfiltered rollout logprobs.
            current_logprobs = data.get(
                "curr_logprobs_unfiltered", next_token_logprobs
            ).detach()[:, :max_len]
            rollout_logprobs = data["generation_logprobs"][:, 1:][:, :max_len]
            rollout_is_ratio = torch.exp(current_logprobs - rollout_logprobs)
            per_token_loss = per_token_loss * rollout_is_ratio.clamp(
                max=self.rollout_importance_sampling_clip
            )

        # Response token AND rollout has a teacher AND rollout is valid.
        # token_mask is [B, S]; align to [B, S-1] and trim to the loss length.
        sample_mask = data["sample_mask"]
        token_mask = data["token_mask"][:, 1:][:, : per_token_loss.shape[1]]
        effective_mask = (
            token_mask
            * data["sdpo_mask"].unsqueeze(-1).float()
            * sample_mask.unsqueeze(-1)
        )

        # Token mean per rollout, then the mean over the rollouts of the
        # global batch (rollouts without a teacher count as zero).
        per_rollout_loss = (per_token_loss * effective_mask).sum(
            dim=-1
        ) / effective_mask.sum(dim=-1).clamp(min=1.0)
        loss = per_rollout_loss.sum() / (global_valid_seqs + 1e-8)

        # Token-averaged diagnostics are logged as additive numerator /
        # denominator pairs ("<name>/num", "<name>/den"). The policy worker sums
        # per-microbatch metrics within a global batch, so a per-microbatch
        # mean would be inflated by the number of microbatches; sdpo_train
        # divides the summed numerator by the summed denominator instead.
        n_tok = effective_mask.sum().item()
        metrics = {
            "loss": loss.item() if loss.ndim == 0 else loss,
            "num_valid_samples": sample_mask.sum().item(),
            "sdpo/per_pos_kl/num": (per_token_loss * effective_mask).sum().item(),
            "sdpo/per_pos_kl/den": n_tok,
        }
        if rollout_is_ratio is not None:
            metrics["sdpo/rollout_is_ratio_mean/num"] = (
                (rollout_is_ratio * effective_mask).sum().item()
            )
            metrics["sdpo/rollout_is_ratio_mean/den"] = n_tok
            metrics["sdpo/rollout_is_clip_frac/num"] = (
                (
                    (rollout_is_ratio > self.rollout_importance_sampling_clip).float()
                    * effective_mask
                )
                .sum()
                .item()
            )
            metrics["sdpo/rollout_is_clip_frac/den"] = n_tok

        return loss, metrics
