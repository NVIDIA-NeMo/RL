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
"""SDPO loss functions (logit-level self-distillation, and the SDPO+GRPO hybrid).

Reference: Hübotter et al. (2026) "Reinforcement Learning via Self-Distillation"
           arXiv:2601.20802
"""

from typing import Any, NotRequired, Optional, TypedDict

import torch
from pydantic import BaseModel

from nemo_rl.algorithms.loss import ClippedPGLossConfig, ClippedPGLossFn
from nemo_rl.algorithms.loss.interfaces import (
    LossFunction,
    LossInputType,
    LossType,
)
from nemo_rl.algorithms.utils import calculate_kl
from nemo_rl.distributed.batched_data_dict import BatchedDataDict
from nemo_rl.utils.tensor_ops import masked_mean

# ============================================================================
# SDPO Loss
# ============================================================================


class SDPOLossConfig(BaseModel, extra="allow"):
    """Configuration for the SDPO (Self-Distilled Policy Optimization) loss.

    SDPO computes a logit-level KL between a student (current policy on the
    original prompt) and a self-teacher (same policy conditioned on a successful
    demonstration), summed over the full vocabulary at every response position
    (top-k approximation).

    Defaults:
        kl_type: "reverse"            - "forward", "mixed", or "js" (symmetric
                                        Jensen-Shannon, bounded in [0, log 2] per token) also supported
        mixed_kl_weight: 0.5          - weight on forward-KL when kl_type="mixed"
        zero_outside_topk: True       - model the teacher as having ~0 mass outside top-k
                                        and add the corresponding tail-correction term to the loss.
                                        Setting False omits the tail and keeps only the top-k sum
                                        (cheaper, less accurate).
        success_reward_threshold: 1.0 - minimum reward to count as "successful" (used by orchestration)
        rollout_importance_sampling_clip: None
                                      - when set (paper Table 12 uses 2), weight each token's
                                        distillation loss by min(pi_theta/pi_rollout, clip), detached.
                                        Corrects for prefixes sampled from the rollout policy when
                                        training takes multiple off-policy mini-batch updates per
                                        rollout step. Requires data["generation_logprobs"].
    """

    # success_reward_threshold is intentionally REQUIRED (no default): it is the
    # discriminator that distinguishes a pure-SDPO loss_fn from a hybrid one in
    # the MasterConfig.loss_fn union (SDPOHybridLossConfig has no top-level
    # success_reward_threshold, but does require grpo_weight). Giving it a default
    # would let a hybrid block match this model and silently drop grpo_weight.
    success_reward_threshold: float
    kl_type: str = "reverse"
    mixed_kl_weight: float = 0.5
    zero_outside_topk: bool = True
    # When penalty > 0, the loss adds beta * KL(student || ref) summed over
    # response positions, where the KL is estimated by one of Schulman's
    # k1/k2/k3 estimators at the sampled tokens.
    reference_policy_kl_penalty: float = 0.0
    reference_policy_kl_type: str = "k3"
    # Truncated importance-sampling correction for off-policy mini-batch
    # updates (paper Table 12: "Rollout importance sampling clip" = 2).
    # None disables (no extra logprob computation in the training forward).
    rollout_importance_sampling_clip: Optional[float] = None
    # Tail construction (paper A.3 / reference core_algos.py):
    # "legacy": teacher renormalized within its top-k + a -100 student tail
    #   term (the original approximation; internally inconsistent).
    # "k_plus_one": append a (K+1)-th remainder bucket log(1 - sum p) to BOTH
    #   distributions built from full-vocabulary log-probs and take the KL
    #   over K+1 categories. Requires teacher log-probs from sdpo_train
    #   (get_logits_at_indices with return_logsumexp=True; Automodel backend
    #   only).
    #   zero_outside_topk is ignored in this mode — the bucket replaces the
    #   tail correction.
    tail_mode: str = "legacy"
    # How per-token losses are averaged over a mini-batch.
    # "token-mean": one mean over all response tokens of the mini-batch, so a
    #   long response weighs more than a short one.
    # "seq-mean-token-mean": token mean per rollout, then the mean over the
    #   valid rollouts of the mini-batch (rollouts without a teacher count as
    #   zero). This is what the reference implementation computes with its
    #   micro-batch of one rollout.
    loss_agg_mode: str = "token-mean"


class SDPOLossDataDict(TypedDict):
    """Required keys in the data BatchedDataDict for SDPOLossFn."""

    input_ids: torch.Tensor  # [B, S]
    token_mask: torch.Tensor  # [B, S]      1 = response token
    sample_mask: torch.Tensor  # [B]         1 = valid sample
    sdpo_mask: torch.Tensor  # [B]         1 = sample has a demonstration
    teacher_topk_logits: torch.Tensor  # [B, S, K]   aligned to student positions
    teacher_topk_indices: torch.Tensor  # [B, S, K]
    generation_logprobs: NotRequired[
        torch.Tensor
    ]  # [B, S]  rollout-policy logprobs; required when rollout_importance_sampling_clip is set


class SDPOLossFn(LossFunction):
    """Self-Distilled Policy Optimization loss (logit-level KL).

    Trains the student (current policy on the original prompt) to match the
    self-teacher (current policy conditioned on a successful demonstration) via
    a top-k logit-level KL summed over response positions:

        L(θ) = Σ_t  D_KL( π_θ(·|x, y_<t)  ‖  stopgrad π_θ(·|x, f, y_<t) )
             ≈ Σ_t  Σ_{ŷ ∈ topK}  π_θ(ŷ|x,y_<t) · [log π_θ(ŷ|x,y_<t) − log π_T(ŷ|x,f,y_<t)]
               + tail_correction_t       (when zero_outside_topk=True)

    The K distillation indices come in via ``data["teacher_topk_indices"]``;
    ``sdpo.topk_source`` selects whether they are the teacher's own top-k
    (legacy) or the student's top-k (paper §2.2). Tail correction uses the
    full-vocab student entropy H_all returned by the training forward, so the gather
    over top-k preserves an unbiased estimate of the full-vocabulary KL even with
    K << |V|.

    Samples without a demonstration (sdpo_mask=0) contribute zero to the loss.

    References:
        Hübotter et al. (2026) "Reinforcement Learning via Self-Distillation"
        arXiv:2601.20802
    """

    loss_type = LossType.TOKEN_LEVEL
    input_type = LossInputType.DISTILLATION

    def __init__(self, cfg: SDPOLossConfig):
        # Accept a plain dict (e.g. from unit tests) as well as a validated model.
        if isinstance(cfg, dict):
            cfg = SDPOLossConfig(**cfg)
        self.kl_type: str = cfg.kl_type
        self.mixed_kl_weight: float = cfg.mixed_kl_weight
        self.zero_outside_topk: bool = cfg.zero_outside_topk
        self.log_infinitesimal: float = -100.0
        self.reference_policy_kl_penalty: float = cfg.reference_policy_kl_penalty
        self.reference_policy_kl_type: str = cfg.reference_policy_kl_type
        self.rollout_importance_sampling_clip: Optional[float] = (
            cfg.rollout_importance_sampling_clip
        )
        self.tail_mode: str = cfg.tail_mode
        self.loss_agg_mode: str = cfg.loss_agg_mode

        if self.loss_agg_mode not in {"token-mean", "seq-mean-token-mean"}:
            raise ValueError(
                "SDPOLossFn: loss_agg_mode must be 'token-mean' or "
                f"'seq-mean-token-mean', got {self.loss_agg_mode!r}"
            )
        if self.tail_mode not in {"legacy", "k_plus_one"}:
            raise ValueError(
                f"SDPOLossFn: tail_mode must be 'legacy' or 'k_plus_one', got {self.tail_mode!r}"
            )
        # Contract with prepare_loss_input (see LossFunction): with the K+1
        # buckets both sides must be full-vocabulary log-probs at the k ids.
        self.full_vocab_topk_logprobs: bool = self.tail_mode == "k_plus_one"
        if self.kl_type not in {"forward", "reverse", "mixed", "js"}:
            raise ValueError(
                f"SDPOLossFn: kl_type must be one of forward/reverse/mixed/js, got {self.kl_type}"
            )
        if not 0.0 <= self.mixed_kl_weight <= 1.0:
            raise ValueError(
                f"SDPOLossFn: mixed_kl_weight must be in [0, 1], got {self.mixed_kl_weight}"
            )
        if self.reference_policy_kl_penalty < 0.0:
            raise ValueError(
                f"SDPOLossFn: reference_policy_kl_penalty must be >= 0, got {self.reference_policy_kl_penalty}"
            )
        if self.reference_policy_kl_type not in {"k1", "k2", "k3"}:
            raise ValueError(
                f"SDPOLossFn: reference_policy_kl_type must be one of k1/k2/k3, got {self.reference_policy_kl_type}"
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
        """Compute the SDPO logit-level KL loss.

        Args:
            student_topk_logprobs: log π_θ at the distillation top-k indices, shape [B, S-1, K].
            teacher_topk_logprobs: log π_T at the distillation top-k indices, shape [B, S-1, K].
            H_all: full-vocab student entropy, shape [B, S-1] (or None when not needed).
            data: must contain keys defined in SDPOLossDataDict.
            global_valid_seqs: number of valid sequences in this microbatch.
            global_valid_toks: number of valid tokens in this microbatch.
            next_token_logprobs: grad-carrying log π_θ at the sampled tokens from
                this training forward, shape [B, S-1]. Required when
                reference_policy_kl_penalty > 0 (student side of the ref-KL);
                prepare_loss_input supplies it.

        Returns:
            (loss, metrics)
        """
        # K+1 tail buckets (paper A.3; reference core_algos.py:1112-1131):
        # both tensors hold full-vocabulary log-probs here (student from the
        # full-vocab gather, teacher from logits - logsumexp in sdpo_train, possibly
        # geometrically mixed with the reference — the mixture's missing
        # normalizer Z <= 1 lands in the teacher's remainder bucket, keeping
        # it a valid categorical). Append log(1 - sum p) to both and run the
        # usual divergence over K+1 categories; the legacy tail correction is
        # skipped below (the bucket replaces it). The student bucket carries
        # gradient through sum(exp(logprobs)).
        if self.tail_mode == "k_plus_one":
            # eps must be representable next to 1.0 in fp32 (spacing ~1.2e-7):
            # 1.0 - 1e-8 rounds back to exactly 1.0, making the clamp a no-op
            # and log1p(-1.0) = -inf -> 0 * -inf = NaN on near-deterministic
            # tokens whose top-k mass is numerically 1.0.
            eps = 1e-6
            s_sum = student_topk_logprobs.exp().sum(dim=-1).clamp(max=1.0 - eps)
            t_sum = teacher_topk_logprobs.exp().sum(dim=-1).clamp(max=1.0 - eps)
            student_topk_logprobs = torch.cat(
                [student_topk_logprobs, torch.log1p(-s_sum).unsqueeze(-1)], dim=-1
            )
            teacher_topk_logprobs = torch.cat(
                [teacher_topk_logprobs, torch.log1p(-t_sum).unsqueeze(-1)], dim=-1
            )

        student_probs = student_topk_logprobs.exp()  # [B, S-1, K] (K+1 in bucket mode)
        teacher_probs = teacher_topk_logprobs.exp()  # [B, S-1, K] (K+1 in bucket mode)

        if self.kl_type == "forward":
            per_token_kl = teacher_probs * (
                teacher_topk_logprobs - student_topk_logprobs
            )
        elif self.kl_type == "reverse":
            per_token_kl = student_probs * (
                student_topk_logprobs - teacher_topk_logprobs
            )
        elif self.kl_type == "js":
            # Symmetric Jensen-Shannon divergence at top-k positions, bounded in
            # [0, log 2] per (sample, position).
            m_probs = 0.5 * (student_probs + teacher_probs)
            log_m = m_probs.clamp_min(1e-12).log()
            per_token_kl = 0.5 * student_probs * (
                student_topk_logprobs - log_m
            ) + 0.5 * teacher_probs * (teacher_topk_logprobs - log_m)
        else:
            kl_forward = teacher_probs * (teacher_topk_logprobs - student_topk_logprobs)
            kl_reverse = student_probs * (student_topk_logprobs - teacher_topk_logprobs)
            per_token_kl = (
                self.mixed_kl_weight * kl_forward
                + (1.0 - self.mixed_kl_weight) * kl_reverse
            )

        per_token_kl = per_token_kl.sum(dim=-1)  # [B, S-1]

        # Tail correction for tokens outside top-k (mirrors core DistillationLossFn). Added when we treat the teacher as having ~0
        # mass outside its top-k (zero_outside_topk=True): the student-weighted
        # tail entropy is added back so the approximation stays unbiased.
        # Skipped for "forward" (teacher's near-zero tail mass already implies
        # ~zero contribution) and "js" (the JS midpoint distribution doesn't
        # factor into a clean single-direction tail; top-K truncation already
        # bounds the per-token loss and JS is bounded in [0, log 2] regardless).
        if (
            self.tail_mode != "k_plus_one"
            and self.zero_outside_topk
            and self.kl_type not in {"forward", "js"}
        ):
            assert H_all is not None, (
                "SDPOLossFn requires H_all when zero_outside_topk=True; "
                "the policy training forward must compute full-vocab entropy."
            )
            H_rest = H_all - (student_probs * student_topk_logprobs).sum(-1)
            P_rest = 1.0 - student_probs.sum(-1)
            tail = H_rest - self.log_infinitesimal * P_rest  # [B, S-1]
            if self.kl_type == "mixed":
                tail = tail * (1.0 - self.mixed_kl_weight)
            per_token_kl = per_token_kl + tail

        # Truncated rollout importance sampling (paper Table 12: clip = 2).
        # With multiple off-policy mini-batch updates per rollout step, the
        # prefixes y_<t were sampled from the rollout policy, not the current
        # one; reweighting each token by min(pi_theta/pi_rollout, clip),
        # detached, corrects the prefix distribution. Applied to the
        # distillation term only — the ref-KL below carries its own
        # score-function correction.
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
            is_max_len = per_token_kl.shape[1]
            # Prefer unfiltered logprobs when top-k/top-p training filtering is
            # active, consistent with the ref-KL path below.
            curr_lp_is = data.get(
                "curr_logprobs_unfiltered", next_token_logprobs
            ).detach()[:, :is_max_len]
            rollout_lp = data["generation_logprobs"][:, 1:][:, :is_max_len]
            rollout_is_ratio = torch.exp(curr_lp_is - rollout_lp)
            per_token_kl = per_token_kl * rollout_is_ratio.clamp(
                max=self.rollout_importance_sampling_clip
            )

        # Trust-region anchor to a frozen-init reference policy. The student
        # side must be the grad-carrying logprobs from this training forward:
        # building the KL from two detached data-dict tensors (as an earlier
        # version did with prev_logprobs) changes the logged loss but
        # contributes zero gradient. ref_kl is added regardless of sdpo_mask so
        # that even samples without a teacher demonstration are still anchored
        # to the init policy.
        ref_kl_per_token: Optional[torch.Tensor] = None
        if self.reference_policy_kl_penalty > 0.0:
            assert next_token_logprobs is not None, (
                "SDPOLossFn: reference_policy_kl_penalty > 0 requires the "
                "grad-carrying current logprobs (next_token_logprobs) from the "
                "training forward; prepare_loss_input supplies them."
            )
            assert "reference_policy_logprobs" in data, (
                "SDPOLossFn: reference_policy_kl_penalty > 0 requires "
                "data['reference_policy_logprobs']."
            )
            max_len = per_token_kl.shape[1]
            # Prefer unfiltered logprobs when top-k/top-p filtering is active,
            # to be consistent with the unfiltered reference logprobs (mirrors
            # ClippedPGLossFn's ref-KL path).
            curr_lp = data.get("curr_logprobs_unfiltered", next_token_logprobs)[
                :, :max_len
            ]  # [B, S-1]
            ref_lp = data["reference_policy_logprobs"][:, 1:][:, :max_len]
            # exp(x - x.detach()) == 1 in the forward pass but adds the
            # score-function term to the gradient: the KL samples come from the
            # policy being optimized (see ClippedPGLossFn's ref-KL path).
            kl_importance_weights = torch.exp(curr_lp - curr_lp.detach())
            ref_kl_per_token = calculate_kl(
                logprobs=curr_lp,
                logprobs_reference=ref_lp,
                kl_type=self.reference_policy_kl_type,
                importance_sampling_weights=kl_importance_weights,
            )
            per_token_kl = (
                per_token_kl + self.reference_policy_kl_penalty * ref_kl_per_token
            )

        # Effective mask: response token AND sample has demo AND sample is valid.
        # token_mask is [B, S]; align to [B, S-1] and trim to per_token_kl length.
        token_mask = data["token_mask"][:, 1:]
        sdpo_mask = data["sdpo_mask"]
        sample_mask = data["sample_mask"]
        max_len = per_token_kl.shape[1]
        token_mask = token_mask[:, :max_len]
        effective_mask = (
            token_mask * sdpo_mask.unsqueeze(-1).float() * sample_mask.unsqueeze(-1)
        )

        if self.loss_agg_mode == "seq-mean-token-mean":
            per_seq_tokens = effective_mask.sum(dim=-1)
            per_seq_loss = (per_token_kl * effective_mask).sum(
                dim=-1
            ) / per_seq_tokens.clamp(min=1.0)
            loss = per_seq_loss.sum() / (global_valid_seqs + 1e-8)
        else:
            loss = masked_mean(
                per_token_kl,
                effective_mask,
                global_normalization_factor=global_valid_toks,
            )

        # Token-averaged diagnostics are logged as additive numerator /
        # denominator pairs ("<name>/num", "<name>/den"). The policy worker sums
        # per-microbatch metrics within a global batch, so a per-microbatch
        # mean would be inflated by the number of microbatches; sdpo_train
        # divides the summed numerator by the summed denominator instead.
        n_tok = effective_mask.sum().item()
        metrics = {
            "loss": loss.item() if loss.ndim == 0 else loss,
            "num_valid_samples": sample_mask.sum().item(),
            "sdpo/per_pos_kl/num": (per_token_kl * effective_mask).sum().item(),
            "sdpo/per_pos_kl/den": n_tok,
            # sdpo/frac_with_demo removed: the per-microbatch fraction breaks
            # under the policy worker's metric aggregation (divides by
            # num_global_batches, not num_microbatches, producing a value >> 1
            # when it should be in [0, 1]). Use sdpo/frac_with_demo_pre_train
            # (logged once per step in sdpo_train) for the correct fraction.
        }
        if ref_kl_per_token is not None:
            # Response-position mask without sdpo_mask: ref-KL applies to every
            # sample regardless of whether a teacher demonstration is available.
            ref_mask = token_mask * sample_mask.unsqueeze(-1)
            metrics["sdpo/ref_kl/num"] = (ref_kl_per_token * ref_mask).sum().item()
            metrics["sdpo/ref_kl/den"] = ref_mask.sum().item()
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


# ============================================================================
# SDPO + GRPO hybrid loss
# ============================================================================


class SDPOHybridLossConfig(BaseModel, extra="allow"):
    """Configuration for the SDPO+GRPO hybrid loss.

    The hybrid blends a clipped policy-gradient (GRPO) term with the SDPO
    logit-level KL distillation term:

        L(θ) = grpo_weight · L_GRPO(θ)  +  (1 − grpo_weight) · L_SDPO(θ)

    Note on fidelity: the paper combines the two *advantages*
    (A = λ·A_GRPO + (1−λ)·A_SDPO). Because this codebase realizes SDPO as a KL
    distillation loss rather than an advantage, we blend at the *loss* level
    instead. Mixing the losses mixes their gradients, which captures the same
    bias/variance trade-off the paper describes, but is not bit-identical to
    the advantage-space formula.

    The two component configs are nested (rather than flattened) so the
    `reference_policy_kl_penalty` key — which means different things for SDPO
    (anchor to the frozen-init policy) and GRPO (KL penalty in the PG loss) —
    does not collide.

    Fields:
        grpo_weight: λ ∈ [0, 1]. 0 ⇒ pure SDPO, 1 ⇒ pure GRPO clipped-PG.
        sdpo: an SDPOLossConfig (see SDPOLossFn).
        grpo: a ClippedPGLossConfig (see ClippedPGLossFn).
    """

    # grpo_weight is REQUIRED (no default) so it discriminates the hybrid from a
    # pure SDPOLossConfig in the MasterConfig.loss_fn union.
    grpo_weight: float
    sdpo: SDPOLossConfig
    grpo: ClippedPGLossConfig


class SDPOHybridLossFn(LossFunction):
    """SDPO+GRPO hybrid loss, blended at the loss level.

    Composes an inner SDPOLossFn and ClippedPGLossFn and returns

        grpo_weight · L_GRPO + (1 − grpo_weight) · L_SDPO

    The combined training forward (LossInputType.DISTILLATION_AND_LOGPROB)
    produces both the distillation top-k logprobs (for the SDPO term) and the
    next-token logprobs (for the clipped-PG term); see
    nemo_rl/algorithms/loss/loss_input.py:prepare_loss_input.

    The SDPO term only affects samples that have a teacher demonstration
    (sdpo_mask=1); the GRPO term affects every valid sample. This means even
    demonstration-less samples still receive the policy-gradient signal.

    References:
        Hübotter et al. (2026) "Reinforcement Learning via Self-Distillation"
        arXiv:2601.20802 §4.5
    """

    loss_type = LossType.TOKEN_LEVEL
    input_type = LossInputType.DISTILLATION_AND_LOGPROB

    def __init__(self, cfg: SDPOHybridLossConfig):
        # Accept a plain dict (e.g. from unit tests) as well as a validated model.
        if isinstance(cfg, dict):
            cfg = SDPOHybridLossConfig(**cfg)
        self.grpo_weight: float = float(cfg.grpo_weight)
        if not 0.0 <= self.grpo_weight <= 1.0:
            raise ValueError(
                f"SDPOHybridLossFn: grpo_weight must be in [0, 1], got {self.grpo_weight}"
            )
        self.sdpo_loss = SDPOLossFn(cfg.sdpo)
        self.grpo_loss = ClippedPGLossFn(cfg.grpo)
        # Core prepare_loss_input reads these two generic attributes for
        # LossInputType.DISTILLATION_AND_LOGPROB.
        self.distillation_loss = self.sdpo_loss
        self.logprob_loss = self.grpo_loss

    def __call__(
        self,
        student_topk_logprobs: torch.Tensor,
        teacher_topk_logprobs: torch.Tensor,
        H_all: Optional[torch.Tensor],
        next_token_logprobs: torch.Tensor,
        data: BatchedDataDict,
        global_valid_seqs: torch.Tensor,
        global_valid_toks: torch.Tensor,
        policy_support_mask: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        sdpo_loss, sdpo_metrics = self.sdpo_loss(
            student_topk_logprobs,
            teacher_topk_logprobs,
            H_all,
            data,
            global_valid_seqs,
            global_valid_toks,
            next_token_logprobs=next_token_logprobs,
        )
        grpo_loss, grpo_metrics = self.grpo_loss(
            next_token_logprobs,
            data,
            global_valid_seqs,
            global_valid_toks,
            # Current top-k/top-p support; supplied only with filtering.
            policy_support_mask=policy_support_mask,
        )

        loss = self.grpo_weight * grpo_loss + (1.0 - self.grpo_weight) * sdpo_loss

        metrics: dict[str, Any] = {
            "loss": loss.item(),
            # Both component losses mask by sample_mask, so either count works.
            "num_valid_samples": grpo_metrics["num_valid_samples"],
            # loss-like values aggregate correctly under the worker's
            # divide-by-num_global_batches-then-sum scheme (like "loss").
            # grpo_weight is a constant and would be corrupted by it, so it is
            # logged once per step in sdpo_train instead.
            "hybrid/loss_grpo": grpo_loss.item(),
            "hybrid/loss_sdpo": sdpo_loss.item(),
        }
        # Namespace the GRPO component metrics; keep SDPO's (already sdpo/*).
        for k, v in grpo_metrics.items():
            if k in ("loss", "num_valid_samples"):
                continue
            metrics[f"grpo/{k}"] = v
        for k, v in sdpo_metrics.items():
            if k in ("loss", "num_valid_samples"):
                continue
            metrics[k] = v

        return loss, metrics
