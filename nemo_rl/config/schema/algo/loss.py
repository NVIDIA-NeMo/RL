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

from typing import Literal, Optional

from pydantic import BaseModel, Field

LossNormalization = Literal["global_token_mean", "sequence_mean", "group_token_mean"]


class ClippedPGLossConfig(BaseModel, extra="allow"):
    # --- Loss type ---
    disable_ppo_ratio: bool = False
    # None selects global_token_mean.
    # group_token_mean requires SingleController GRPO with Megatron.
    normalization: LossNormalization | None = None
    # If True, apply the off-policy importance-sampling correction at the
    # sequence level (one weight per generated sample), as in GSPO.
    # If False (default), correction is applied at the token level as in the
    # original GRPO paper.
    sequence_level_importance_ratios: bool = False

    # --- Clipping ---
    ratio_clip_min: float = 0.2
    ratio_clip_max: float = 0.2
    # Dual-clipping value (should be >1 if enabled; usually set to 3 empirically). None to disable.
    ratio_clip_c: Optional[float] = Field(default=None, gt=1)

    # --- KL regularization ---
    reference_policy_kl_penalty: float = Field(default=0.01, ge=0, allow_inf_nan=False)
    # Can be set to k1, k2, k3
    # For more details, see http://joschu.net/blog/kl-approx.html
    reference_policy_kl_type: Literal["k1", "k2", "k3"] = "k3"
    kl_input_clamp_value: Optional[float] = 20.0
    kl_output_clamp_value: Optional[float] = 10.0
    # If True, add KL penalty to reward instead of loss (used by Reinforce++)
    use_kl_in_reward: bool = False

    # --- Importance sampling correction ---
    # Async GRPO requires importance sampling correction enabled
    # Set to true when async_grpo.enabled is true
    use_importance_sampling_correction: bool = False
    # --- Truncated importance sampling ---
    # Type of truncated importance sampling:
    #   "tis"          – clamp IS weights to [min, max], where min defaults to 0
    #   "icepop"       – zero out tokens with IS weight outside [min, max]
    #   "adaptive-ppo-clip" – advantage-aware token filtering with an
    #                         entropy-adaptive upper bound
    #   "seq-mask-tis" – zero out sequences by geometric-mean IS ratio, non-truncated token IS correction
    truncated_importance_sampling_type: Optional[
        Literal["tis", "icepop", "adaptive-ppo-clip", "seq-mask-tis"]
    ] = None
    truncated_importance_sampling_ratio: Optional[float] = None
    # Lower bound for TIS clipping, or ICE-POP / adaptive-ppo-clip /
    # seq-mask-tis filtering
    truncated_importance_sampling_ratio_min: Optional[float] = None
    # adaptive-ppo-clip only; ignored by the other truncated importance
    # sampling types. The positive-advantage upper bound is
    # truncated_importance_sampling_ratio + k. After each training step, k rises
    # by k_step if approx_entropy is below the target entropy and falls by k_step
    # if it is above, clamped to [0, k_max]. Tokens with IS weight above
    # outer_bound are dropped regardless of advantage sign.
    truncated_importance_sampling_adaptive_target_entropy: float = Field(
        default=0.3, ge=0.0
    )
    truncated_importance_sampling_adaptive_k_step: float = Field(default=0.25, gt=0.0)
    truncated_importance_sampling_adaptive_k_max: float = Field(default=1.0, ge=0.0)
    truncated_importance_sampling_adaptive_outer_bound: float = Field(
        default=50.0, gt=0.0
    )

    # --- On-policy ---
    # (default off) loss formulation improvements (docs/guides/grpo.md#loss)
    use_on_policy_kl_approximation: bool = False
    # If True, force the PPO ratio to 1.0 while preserving its gradient.
    # Generation-to-trainer importance sampling remains independently enabled.
    # NOTE: This should only be used when doing exactly one update per rollout
    # (i.e., num_prompts_per_step * num_generations_per_prompt == train_global_batch_size)
    force_on_policy_ratio: bool = False
    # Evaluate the algorithm's seq_logprob_error_threshold in the training loss, then
    # normalize accumulated gradients over survivors before the optimizer step.
    # Opt-in; supported only for token-level, force-on-policy Megatron GRPO
    # (non-streaming or SingleController) and SingleController PPO with ppo_epochs=1.
    seq_logprob_error_in_loss: bool = False
    # If True, use CISPO (Clipped IS-weight Policy Optimization) from MiniMax-M1.
    use_cispo: bool = False
    # VAPO: weight μ for positive-example NLL loss on correct samples.
    # L = L_PPO + μ·L_NLL(correct)   (arXiv:2504.05118, Eq. 10)
    # Set to 0 to disable.
    positive_example_nll_weight: float = 0.0
    # Diagnostic metrics are useful for monitoring, but are not needed for
    # the objective. full preserves the historical metric surface;
    # minimal keeps only objective/importance-sampling bookkeeping.
    metrics_level: Literal["full", "minimal"] = "full"
    # Compile the tensor-only actor objective when supported by the active
    # backend. The eager implementation remains the default path.
    enable_torch_compile: bool = False
    # Score centering (arXiv:2609.20807): per token, add A * sum_v sg(c_v) log p_v
    # over the sampler's top-k ids so the update subtracts the sampler-expected
    # weighted score. Needs policy.generation.top_logprobs > 0; supports IS off,
    # token-level untruncated IS, TIS, ICEPOP and adaptive-ppo-clip.
    score_centering: bool = False

    @property
    def resolved_normalization(self) -> LossNormalization:
        """Return the selected mode, treating None as global_token_mean."""
        return self.normalization or "global_token_mean"


class DPOLossConfig(BaseModel, extra="allow"):
    reference_policy_kl_penalty: float = 0.05
    preference_loss_weight: float = 1.0
    sft_loss_weight: float = 0.0
    preference_average_log_probs: bool = False
    sft_average_log_probs: bool = False


class MPOLossConfig(BaseModel, extra="allow"):
    """Mixed Preference Optimization loss configuration."""

    reference_policy_kl_penalty: float = 0.05
    preference_loss_weight: float = 1.0
    sft_loss_weight: float = 0.0
    bco_loss_weight: float = 1.0
    preference_average_log_probs: bool = False
    sft_average_log_probs: bool = False
    quality_average_log_probs: bool = False
    reward_shift_momentum: float = Field(default=0.99, ge=0, lt=1)
    reward_shift: float = 0.0


class DistillationLossConfig(BaseModel, extra="allow"):
    kl_type: Literal["forward", "reverse", "mixed"] = "mixed"
    mixed_kl_weight: float = Field(default=0.5, ge=0, le=1)
    zero_outside_topk: bool = False


class MseValueLossConfig(BaseModel, extra="forbid"):
    """Config for the MSE value loss used by PPO's value model."""

    # Scaling factor applied to the value loss before it is added to the policy loss.
    scale: float = 1.0
    # Clipping range for value predictions (PPO-style). Set to None to disable clipping.
    cliprange: Optional[float] = None


class CrossTokenizerDistillationLossConfig(BaseModel, extra="allow"):
    """Config for cross-tokenizer distillation loss.

    Attributes:
        gold_loss: If True, switch to the gold-loss formulation: split the
            vocab into an exact-token-mapped *common* set (KL) and an
            *uncommon* set (sorted L1).
        xtoken_loss: Modifier inside the gold-loss path. If True, relaxes
            the exact-map threshold to >= 0.6 (vs == 1.0) and adds
            a collision-replacement rule so multi-token projections can
            still contribute exact maps. Requires gold_loss=True.
        temperature: Softmax temperature applied symmetrically to student
            and teacher logits before KL.
        vocab_topk: Microbatch-global top-k size. Used by the P-KL path
            (gold_loss=False) and by every same-tokenizer teacher, whatever
            gold_loss is, except the all-same-tokenizer averaged_logits
            path, which uses the full vocab. Computed inside the loss fn from
            full teacher logits.
        uncommon_topk: Cap on the L1 uncommon-tail sort in the gold path.
            Defaults to 8192. Inert when gold_loss=False.
        reverse_kl: If True, compute KL(student || teacher) instead of
            KL(teacher || student).
        exact_token_match_only: If True, only aligned pairs flagged as
            'is_correct' contribute to KL; mismatched pairs are masked out.
            Used by the P-KL path only.
        kl_loss_weight: Scalar multiplier on the distillation (KD) term in
            fixed-weight mode (dynamic_loss_scaling=False). Applies to
            both the P-KL and gold-loss paths.
        ce_loss_scale: Scalar multiplier on the next-token CE term in
            fixed-weight mode. Applies to both the P-KL and gold-loss paths.
        dynamic_loss_scaling: If True, rescale the KD term each step so its
            detached magnitude matches CE, then add CE; kl_loss_weight /
            ce_loss_scale are ignored in this mode. Applies to both the
            P-KL and gold-loss paths.
    """

    gold_loss: bool = False
    xtoken_loss: bool = False
    temperature: float = 1.0
    vocab_topk: int = 8192
    uncommon_topk: int = 8192
    reverse_kl: bool = False
    exact_token_match_only: bool = False
    kl_loss_weight: float = 1.0
    ce_loss_scale: float = 0.1
    dynamic_loss_scaling: bool = True
    # Multi-teacher aggregation. gold_loss/xtoken_loss above are the global
    # defaults; teachers[i].gold_loss / .xtoken_loss can override them per
    # teacher in kd_loss_mode="sum".
    kd_loss_mode: Literal["sum", "averaged_logits", "select_teacher"] = "sum"
    # sum-mode only: scale each teacher's KD by log(V_t_i)/log(min_j V_t_j)
    normalize_teacher_by_vocab: bool = False
    # softmax temperature on dynamic teacher-weight scores (sum_weights_metric)
    alpha: float = 1.0
    # None selects static teacher weights in sum mode.
    sum_weights_metric: Literal["ce", "entropy", "max_prob"] | None = None
