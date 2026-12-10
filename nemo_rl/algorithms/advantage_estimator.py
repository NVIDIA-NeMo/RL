# Copyright (c) 2025, NVIDIA CORPORATION.  All rights reserved.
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

"""Advantage Estimators for RL algorithms.

This module provides different advantage estimation strategies:
- GRPOAdvantageEstimator: Standard GRPO advantage with leave-one-out baseline
- GDPOAdvantageEstimator: Multi-reward GDPO (per-component baselines, optional per-reward weights, then normalize)
  GRPO and GDPO apply ``loss_fn.use_kl_in_reward`` through RewardKLPenalty, after normalization
- ReinforcePlusPlusAdvantageEstimator: Reinforce++ with optional baseline subtraction (minus_baseline) and KL penalty in reward
- RawRewardAdvantageEstimator: Raw reward as advantage with optional batch normalization (no baseline, no value model)
- GeneralizedAdvantageEstimator: Generalized Advantage Estimation (GAE) with temporal bootstrapping
- OPDAdvantageEstimator: Multi-Teacher On-Policy Distillation (MOPD) token-level distillation advantages

Every group-relative estimator (GRPO, GDPO, Reinforce++) accepts a binary
``valid_mask`` and must honor it. GRPO training selects this mask with
``grpo.masked_reward_policy`` independently of the sample loss mask: ``include``
lets every row with a nonzero dataset weight vote in the group statistics and
the batch normalization, masked rewards too; ``exclude_infra`` (the default)
does the same after ingestion gives infrastructure-masked rows a dataset weight
of 0; ``exclude`` lets only rows with a nonzero loss weight vote. Token-capture placeholder rows and
over-length prompts (dataset weight 0) never vote. Reinforce++ also
receives a ``normalization_mask`` for its token-level statistics; the loss mask
is unchanged.
Forest deduplicates segments before estimation so each logical rollout contributes
at most one reward, using the same participation rule as ordinary rollouts.

Reference papers:
- ProRLv2: https://developer.nvidia.com/blog/scaling-llm-reinforcement-learning-with-prolonged-training-using-prorl-v2/
- Reinforce++: https://arxiv.org/abs/2501.03262
- GAE: https://arxiv.org/abs/1506.02438 (High-Dimensional Continuous Control Using Generalized Advantage Estimation)
- MOPD: https://arxiv.org/abs/2601.02780
"""

import math
from abc import ABC, abstractmethod
from typing import Annotated, Callable, ClassVar, Literal, Optional

import torch
from pydantic import BaseModel, Field, model_validator

from nemo_rl.algorithms.loss import ClippedPGLossConfig
from nemo_rl.algorithms.utils import (
    calculate_baseline_and_std_per_prompt,
    calculate_kl,
    get_gdpo_reward_component_keys,
)
from nemo_rl.utils.tensor_ops import masked_mean, masked_var


class AdvEstimatorConfig(BaseModel, extra="allow"):
    """Configuration for advantage estimator (GRPO, GDPO, OPD, or Reinforce++)."""

    name: Literal["grpo", "gdpo", "opd", "reinforce_plus_plus"] = "grpo"
    # GRPO specific
    normalize_rewards: bool = True
    # Full valid-group sample SD; only valid with use_leave_one_out_baseline=true.
    full_group_std: Optional[bool] = None
    use_leave_one_out_baseline: bool = True
    # GDPO specific: optional per-component weights w_n for the aggregation.
    reward_weights: list[float] | None = None
    # Reinforce++ specific
    minus_baseline: bool = True
    # OPD specific: TROPD proximal-teacher weight alpha in (0, 1]. The advantage
    # targets the mixture log(alpha * p_teacher + (1 - alpha) * p_student)
    # instead of the teacher itself; 1.0 is plain MOPD.
    proximal_teacher_alpha: Annotated[float, Field(gt=0.0, le=1.0)] = 1.0
    # OPD specific: subtract the mean advantage over every valid token in the
    # batch the estimator sees (a whole step; see OPDAdvantageEstimator).
    subtract_global_baseline: bool = False

    @model_validator(mode="after")
    def validate_full_group_std(self) -> "AdvEstimatorConfig":
        """Reject full_group_std where it would be ignored."""
        if self.full_group_std and self.name != "grpo":
            raise ValueError(
                f"adv_estimator.full_group_std is only supported for name='grpo', got {self.name!r}."
            )
        if self.full_group_std and not self.normalize_rewards:
            raise ValueError(
                "adv_estimator.full_group_std requires normalize_rewards=true; "
                "without normalization the group std is never applied."
            )
        if self.full_group_std is not None and not self.use_leave_one_out_baseline:
            raise ValueError(
                "adv_estimator.full_group_std requires use_leave_one_out_baseline=true; "
                "without it the std already covers the whole group."
            )
        return self


class GAEConfig(BaseModel, extra="allow"):
    """Configuration for the value-model advantage estimators (PPO)."""

    name: Literal["gae", "raw_reward"] = "gae"
    gae_lambda: float = 0.95
    gae_gamma: float = 1.0
    normalize_advantages: bool = True
    # VAPO decoupled GAE (None = standard GAE, no decoupling)
    gae_lambda_value: Optional[float] = None
    gae_lambda_policy: Optional[float] = None
    # Length-adaptive λ_policy = 1 - 1/(α·l). 0 = disabled.
    length_adaptive_alpha: float = 0.0


class RewardKLPenalty:
    """Reference-policy KL applied to advantages instead of the loss.

    ``ClippedPGLossFn`` zeroes its own reference KL coefficient when
    ``loss_fn.use_kl_in_reward`` is set, so the estimator that owns the flag must
    apply the penalty or it is silently dropped. Applying it here, once, is what
    keeps the penalty from being counted twice or not at all.

    The penalty is token-level and is subtracted from the finished advantage:
    ``A_t = A_seq - kl_coef * KL_t``. It is deliberately not folded into the
    group baseline or the normalization. It is a regularizer with an explicit
    coefficient rather than a reward component, so renormalizing it by a reward
    spread would make ``kl_coef`` depend on the batch. Under GDPO this means
    the per-component normalization, the weighted sum and the final batch
    whitening all act on the verifiable rewards only. The KL is estimated from
    the same ``reference_policy_kl_type`` and clamps as the loss-side term.

    Tokens outside ``mask`` and tokens whose policy logprob is ``-inf`` (outside
    the top-k/top-p support, which the actor loss excludes) get no penalty.
    """

    def __init__(self, loss_config: ClippedPGLossConfig | None) -> None:
        if loss_config is None:
            self.kl_coef: float = 0.0
            self.kl_type: str = "k3"
            self.input_clamp_value: float | None = None
            self.output_clamp_value: float | None = None
            self.enabled = False
            return
        self.kl_coef = loss_config.reference_policy_kl_penalty
        self.kl_type = loss_config.reference_policy_kl_type
        self.input_clamp_value = loss_config.kl_input_clamp_value
        self.output_clamp_value = loss_config.kl_output_clamp_value
        self.enabled = bool(loss_config.use_kl_in_reward and self.kl_coef > 0)

    def apply(
        self,
        advantages: torch.Tensor,
        *,
        mask: torch.Tensor,
        logprobs_policy: torch.Tensor | None,
        logprobs_reference: torch.Tensor | None,
    ) -> torch.Tensor:
        """Return ``advantages`` minus the token-level KL penalty.

        Args:
            advantages: Token-level advantages of shape [batch_size, seq_len].
            mask: Response token mask of shape [batch_size, seq_len].
            logprobs_policy: Policy logprobs of shape [batch_size, seq_len].
            logprobs_reference: Reference logprobs of shape [batch_size, seq_len].

        Returns:
            ``advantages`` unchanged when the penalty is disabled.

        Raises:
            ValueError: If the penalty is enabled and a logprob tensor is missing
                or does not match ``mask``. Skipping silently would reproduce the
                dropped penalty this class exists to prevent.
        """
        if not self.enabled:
            return advantages
        if logprobs_policy is None or logprobs_reference is None:
            raise ValueError(
                "loss_fn.use_kl_in_reward with a nonzero "
                "loss_fn.reference_policy_kl_penalty needs policy and reference "
                "logprobs to build the reward-side KL, but got "
                f"logprobs_policy={'set' if logprobs_policy is not None else None}, "
                f"logprobs_reference={'set' if logprobs_reference is not None else None}."
            )
        if (
            logprobs_policy.shape != mask.shape
            or logprobs_reference.shape != mask.shape
        ):
            raise ValueError(
                "Reward-side KL logprobs must match the response mask shape "
                f"{tuple(mask.shape)}; got policy {tuple(logprobs_policy.shape)} "
                f"and reference {tuple(logprobs_reference.shape)}."
            )
        valid = mask.bool() & ~torch.isneginf(logprobs_policy)
        # Sanitize before the KL arithmetic: a nonfinite value at an ignored
        # position must not reach exp() and survive a later multiplication by 0.
        kl = calculate_kl(
            torch.where(valid, logprobs_policy, 0.0),
            torch.where(valid, logprobs_reference, 0.0),
            kl_type=self.kl_type,
            input_clamp_value=self.input_clamp_value,
            output_clamp_value=self.output_clamp_value,
        )
        kl = torch.where(valid, kl, 0.0)
        return advantages - self.kl_coef * kl.to(advantages.dtype)


class AdvantageEstimator(ABC):
    """Advantage computation and the batch it needs to produce consistent results."""

    @property
    @abstractmethod
    def requires_global_batch(self) -> bool:
        """Whether one call must contain the entire training step's batch.

        True forbids streaming chunks and sharding across advantage actors.
        False allows both, provided each prompt group and response stays intact.
        Implementations must account for settings that enable batch statistics.
        """

    # Each estimator takes different inputs; callers know which one they hold.
    compute_advantage: ClassVar[
        Callable[..., torch.Tensor | tuple[torch.Tensor, torch.Tensor | None]]
    ]


class GRPOAdvantageEstimator(AdvantageEstimator):
    """GRPO-style advantage estimator with leave-one-out baseline.

    Note: GRPO computes advantages over all responses for each prompt.
    """

    def __init__(
        self,
        estimator_config: AdvEstimatorConfig,
        loss_config: ClippedPGLossConfig | None = None,
    ):
        self.use_leave_one_out_baseline = estimator_config.use_leave_one_out_baseline
        self.normalize_rewards = estimator_config.normalize_rewards
        self.full_group_std = bool(estimator_config.full_group_std)
        self.reward_kl = RewardKLPenalty(loss_config)

    @property
    def requires_global_batch(self) -> bool:
        return False

    def compute_advantage(
        self,
        prompt_ids,
        rewards,
        mask,
        valid_mask=None,
        normalize_rows=None,
        *,
        logprobs_policy: torch.Tensor | None = None,
        logprobs_reference: torch.Tensor | None = None,
        **kwargs,
    ):
        """Compute GRPO advantages.

        Args:
            prompt_ids: Row equality keys of shape [batch_size, k] identifying
                rollout groups; GRPO callers supply explicit ids with k=1.
            rewards: Tensor of shape [batch_size] containing reward for each sample.
            mask: Response token mask of shape [batch_size, seq_len], 1 for valid response tokens, 0 for padding.
                  Used only for expanding advantages to token-level shape.
            valid_mask: Optional tensor of shape [batch_size], 1.0 for samples whose
                  reward should participate in the per-prompt baseline/std. Token-capture
                  placeholder rows carry 0.0 (their sample_mask already excludes them
                  from the loss; excluding them here keeps siblings' baselines unbiased).
                  None keeps the legacy all-valid behavior.
            normalize_rows: Optional bool tensor of shape [batch_size] that
                  replaces ``normalize_rewards`` row by row: True divides that
                  row's advantage by its group's reward std (grpo.agent_overrides).
                  None applies ``normalize_rewards`` to every row.
            logprobs_policy: Policy logprobs [batch_size, seq_len]; required only
                  when ``loss_fn.use_kl_in_reward`` has a nonzero KL coefficient.
            logprobs_reference: Reference logprobs [batch_size, seq_len]; required
                  under the same condition.
            **kwargs: Additional arguments (unused).

        Returns:
            Advantages tensor of shape [batch_size, seq_len]. With reward-side
            KL, the token-level penalty is subtracted after normalization (see
            ``RewardKLPenalty``).
        """
        (
            baseline,
            std,
            is_trivial_distribution,
        ) = calculate_baseline_and_std_per_prompt(
            prompt_ids,
            rewards,
            torch.ones_like(rewards) if valid_mask is None else valid_mask.float(),
            leave_one_out_baseline=self.use_leave_one_out_baseline,
            full_group_std=self.full_group_std,
        )
        advantages = (rewards - baseline).unsqueeze(-1)

        if normalize_rows is not None or self.normalize_rewards:
            # don't sharpen the ones with no variation
            epsilon = 1e-6
            normalize_mask = (std > 0) & ~is_trivial_distribution
            if normalize_rows is not None:
                normalize_rows = normalize_rows.reshape(-1).to(
                    device=normalize_mask.device, dtype=torch.bool
                )
                if normalize_rows.numel() != normalize_mask.numel():
                    raise ValueError(
                        f"normalize_rows has {normalize_rows.numel()} rows; "
                        f"expected {normalize_mask.numel()}"
                    )
                normalize_mask = normalize_mask & normalize_rows
            advantages[normalize_mask] = advantages[normalize_mask] / (
                std.unsqueeze(-1)[normalize_mask] + epsilon
            )

        if self.full_group_std:
            valid = (
                torch.ones_like(rewards, dtype=torch.bool)
                if valid_mask is None
                else valid_mask.bool()
            )
            advantages = torch.where(
                (valid & (std > 0)).unsqueeze(-1),
                advantages,
                torch.zeros_like(advantages),
            )
        return self.reward_kl.apply(
            advantages.expand(mask.shape),
            mask=mask,
            logprobs_policy=logprobs_policy,
            logprobs_reference=logprobs_reference,
        )


class GDPOAdvantageEstimator(AdvantageEstimator):
    """GDPO-style advantage estimator with leave-one-out baseline.

    Note: GDPO computes advantages for each reward separately over all responses for each prompt.
    """

    def __init__(
        self,
        estimator_config: AdvEstimatorConfig,
        loss_config: ClippedPGLossConfig | None = None,
    ):
        self.use_leave_one_out_baseline = estimator_config.use_leave_one_out_baseline
        self.normalize_rewards = estimator_config.normalize_rewards
        # Optional per-reward weights w_n for the aggregation A = sum_n w_n * A_n
        # (paper: https://arxiv.org/abs/2601.05242). None => equal weights (all 1.0).
        self.reward_weights = estimator_config.reward_weights
        self.reward_kl = RewardKLPenalty(loss_config)

    @property
    def requires_global_batch(self) -> bool:
        return True

    def compute_advantage(
        self,
        prompt_ids,
        rewards,
        mask,
        repeated_batch,
        valid_mask=None,
        *,
        logprobs_policy: torch.Tensor | None = None,
        logprobs_reference: torch.Tensor | None = None,
        **kwargs,
    ):
        """Compute GDPO advantages.

        Args:
            prompt_ids: Tensor identifying which prompt each sample belongs to (for per-prompt baselines).
            rewards: Unused; for interface consistency.
            repeated_batch: Batch containing named reward component keys (e.g. reward/correctness, reward/format).
            mask: Response token mask of shape [batch_size, seq_len], 1 for valid response tokens, 0 for padding.
            valid_mask: Optional tensor of shape [batch_size], 1.0 for samples whose
                  reward components should participate in the per-prompt baseline/std
                  and final batch normalization. None keeps the all-valid behavior.
            logprobs_policy: Policy logprobs [batch_size, seq_len]; required only
                  when ``loss_fn.use_kl_in_reward`` has a nonzero KL coefficient.
            logprobs_reference: Reference logprobs [batch_size, seq_len]; required
                  under the same condition.
            **kwargs: Additional arguments (unused).

        Returns:
            Advantages tensor of shape [batch_size, seq_len]. With reward-side
            KL, the token-level penalty is subtracted from the sequence-level
            advantage after the per-component normalization, the weighted sum
            and the final batch whitening, so it never rescales the rewards and
            is never rescaled by them (see ``RewardKLPenalty``).
        """
        reward_component_keys = get_gdpo_reward_component_keys(repeated_batch)
        if len(reward_component_keys) < 2:
            raise ValueError(
                f"GDPO requires multiple reward components (reward/name1, reward/name2, ...). "
                f"This batch has {len(reward_component_keys)} component(s): {reward_component_keys}. "
                "Switch to GRPO by setting grpo.adv_estimator.name to 'grpo' in your config."
            )
        # Resolve per-reward weights (ordered to match the reward/<name> components,
        # sorted alphabetically by name — same order as reward_component_keys).
        weights = self.reward_weights
        if weights is None:
            weights = [1.0] * len(reward_component_keys)
        elif len(weights) != len(reward_component_keys):
            raise ValueError(
                f"reward_weights has {len(weights)} entries but this batch has "
                f"{len(reward_component_keys)} reward components ({reward_component_keys}). "
                "Provide exactly one weight per component, ordered alphabetically by "
                "component name (matching the sorted reward/<name> keys)."
            )
        reference = repeated_batch[reward_component_keys[0]]
        valid = torch.ones_like(reference) if valid_mask is None else valid_mask.float()
        leave_one_out = self.use_leave_one_out_baseline
        assert prompt_ids.shape[0] == valid.shape[0], (
            "prompt_ids must match reward batch size; "
            f"got {prompt_ids.shape[0]} vs {valid.shape[0]}"
        )
        advantage_parts = []
        for key in reward_component_keys:
            r = repeated_batch[key]
            (
                base,
                std_k,
                is_trivial_distribution,
            ) = calculate_baseline_and_std_per_prompt(
                prompt_ids,
                r,
                valid,
                leave_one_out_baseline=leave_one_out,
            )
            adv_k = (r - base).unsqueeze(-1)
            if self.normalize_rewards:
                epsilon = 1e-6
                normalize_mask = (std_k > 0) & ~is_trivial_distribution
                adv_k[normalize_mask] = adv_k[normalize_mask] / (
                    std_k.unsqueeze(-1)[normalize_mask] + epsilon
                )

            advantage_parts.append(adv_k)

        advantages = torch.stack(
            [weight * adv_k for weight, adv_k in zip(weights, advantage_parts)]
        ).sum(dim=0)
        # Use the same participants for the final normalization as for each
        # reward component; otherwise excluded rewards still rescale valid rows.
        if valid.sum() <= 1:
            advantages = torch.zeros_like(advantages)
        else:
            batch_mask = valid.unsqueeze(-1)
            adv_mean = masked_mean(advantages, batch_mask)
            adv_std = masked_var(advantages, batch_mask, mean=adv_mean).sqrt()
            advantages = advantages - adv_mean
            if adv_std > 0:
                advantages = advantages / adv_std

        return self.reward_kl.apply(
            advantages.expand(mask.shape),
            mask=mask,
            logprobs_policy=logprobs_policy,
            logprobs_reference=logprobs_reference,
        )


class ReinforcePlusPlusAdvantageEstimator(AdvantageEstimator):
    """Reinforce++ advantage estimator with optional baseline subtraction and KL penalty in reward.

    Args:
        minus_baseline: If True, subtract per-prompt mean baseline from rewards.
        use_kl_in_reward: If True, add KL penalty to reward instead of loss.
    """

    def __init__(
        self, estimator_config: AdvEstimatorConfig, loss_config: ClippedPGLossConfig
    ):
        self.minus_baseline = estimator_config.minus_baseline
        self.use_kl_in_reward = loss_config.use_kl_in_reward
        self.kl_coef = loss_config.reference_policy_kl_penalty
        self.kl_type = loss_config.reference_policy_kl_type

    @property
    def requires_global_batch(self) -> bool:
        return True

    def compute_advantage(
        self,
        prompt_ids,
        rewards,
        mask,
        *,
        logprobs_policy=None,
        logprobs_reference=None,
        valid_mask=None,
        normalization_mask: torch.Tensor | None = None,
        **kwargs,
    ):
        """Compute Reinforce++ advantages with optional KL penalty.

        Args:
            prompt_ids: Tensor of shape [batch_size] identifying which prompt each sample belongs to.
            rewards: Tensor of shape [batch_size] containing reward for each sample.
            mask: Response token mask of shape [batch_size, seq_len], 1 for valid response tokens, 0 for padding.
                  Used for: (1) expanding advantages to token-level shape, (2) global normalization
                  that only considers valid tokens.
            logprobs_policy: Policy log probabilities of shape [batch_size, seq_len], required if use_kl_in_reward.
            logprobs_reference: Reference policy log probabilities of shape [batch_size, seq_len], required if use_kl_in_reward.
            valid_mask: Optional tensor of shape [batch_size], 1.0 for samples whose
                  reward should participate in the per-prompt mean baseline. Token-capture
                  placeholder rows carry 0.0 (their sample_mask already excludes them from
                  the loss; excluding them here keeps siblings' baselines unbiased).
                  None keeps the legacy all-valid behavior.
            normalization_mask: Optional token-level statistics mask of shape
                  [batch_size, seq_len]. May include loss-masked responses, but must
                  exclude prompt and padding tokens. None uses mask for backward
                  compatibility. This does not change the training loss mask.
            **kwargs: Additional arguments (unused).

        Returns:
            Advantages tensor of shape [batch_size, seq_len], globally normalized across participating tokens.
        """
        # minus baseline
        if self.minus_baseline:
            mean, _, _ = calculate_baseline_and_std_per_prompt(
                prompt_ids,
                rewards,
                torch.ones_like(rewards) if valid_mask is None else valid_mask.float(),
                leave_one_out_baseline=False,
            )
            adv = rewards - mean
        else:
            adv = rewards

        adv = adv.unsqueeze(-1)
        adv = adv.expand(mask.shape)

        # add kl penalty to reward (token-level)
        if (
            self.use_kl_in_reward
            and logprobs_policy is not None
            and logprobs_reference is not None
        ):
            kl = calculate_kl(
                logprobs_policy,
                logprobs_reference,
                kl_type=self.kl_type,
            )
            # Tokens outside the filtered policy support are excluded from the
            # actor loss; keep their -inf logprobs from poisoning the batch.
            kl = torch.where(~torch.isneginf(logprobs_policy), kl, 0.0)
            adv = adv - self.kl_coef * kl

        # Statistics participation is independent of loss participation.
        stats_mask = mask if normalization_mask is None else normalization_mask
        num_tokens = stats_mask.sum()
        if num_tokens == 0:
            return torch.zeros_like(adv)
        adv_mean = (adv * stats_mask).sum() / num_tokens
        adv_var = ((adv - adv_mean).pow(2) * stats_mask).sum() / num_tokens
        adv_rstd = adv_var.clamp(min=1e-8).rsqrt()
        adv = (adv - adv_mean) * adv_rstd

        return adv


class RawRewardAdvantageEstimator(AdvantageEstimator):
    """Advantage estimator that uses the raw reward directly as the advantage.

    No value model, no baselines. Optionally normalizes across the batch.
    """

    def __init__(self, estimator_config: GAEConfig, loss_config: ClippedPGLossConfig):
        self.normalize_advantages = estimator_config.normalize_advantages

    @property
    def requires_global_batch(self) -> bool:
        return self.normalize_advantages

    def compute_advantage(self, prompt_ids, rewards, mask, **kwargs):
        """Compute advantages as raw rewards expanded to token-level shape.

        Args:
            prompt_ids: Tensor of shape [batch_size] (unused).
            rewards: Tensor of shape [batch_size] containing reward for each sample.
            mask: Response token mask of shape [batch_size, seq_len].
            **kwargs: Additional arguments (unused).

        Returns:
            Tuple of (advantages, returns) where returns is None.
        """
        adv = rewards.unsqueeze(-1).expand(mask.shape)

        if self.normalize_advantages:
            adv_mean = (adv * mask).sum() / mask.sum().clamp(min=1)
            adv_var = ((adv - adv_mean).pow(2) * mask).sum() / mask.sum().clamp(min=1)
            adv_rstd = adv_var.clamp(min=1e-8).rsqrt()
            adv = (adv - adv_mean) * adv_rstd

        adv = adv.masked_fill(~mask.bool(), 0.0)
        return adv, None


class GeneralizedAdvantageEstimator(AdvantageEstimator):
    """Generalized Advantage Estimation (GAE) with temporal bootstrapping.

    GAE computes advantages using temporal difference (TD) and exponentially-weighted averages:
        δ_t = r_t + γ * V(s_{t+1}) * (1 - done_t) - V(s_t)
        A_t = Σ_{l=0}^{∞} (γλ)^l * δ_{t+l}

    This is computed recursively backwards:
        A_t = δ_t + γλ * (1 - done_t) * A_{t+1}

    KL penalty is applied to token-level rewards *externally* before calling the
    pure GAE computation, following veRL's separation-of-concerns approach.  This
    keeps the core GAE loop agnostic to reward construction and makes it easy to
    swap in different reward signals (process reward models, no KL, etc.) without
    touching the advantage estimator.

    The GAE loop uses carry-forward masking: at masked positions the running
    accumulators (next_values, last_gae_lam) are preserved from the last valid
    token rather than being zeroed.  This correctly skips over non-response tokens
    (padding, separators in multi-turn) without introducing phantom TD errors.

    Args:
        gae_lambda: GAE λ parameter (decay factor for advantage estimation, typically 0.95-0.98)
        gae_gamma: Discount factor γ (typically 0.99)
        normalize_advantages: If True, normalize advantages globally across batch
    """

    def __init__(self, estimator_config: GAEConfig, loss_config: ClippedPGLossConfig):
        self.gae_lambda = estimator_config.gae_lambda
        self.gae_gamma = estimator_config.gae_gamma
        self.normalize_advantages = estimator_config.normalize_advantages

        # VAPO decoupled GAE: separate λ for value returns vs policy advantages.
        # None for both = standard GAE (use gae_lambda everywhere, no decoupling).
        self.gae_lambda_value = estimator_config.gae_lambda_value
        self.gae_lambda_policy = estimator_config.gae_lambda_policy
        # Length-adaptive λ_policy = 1 - 1/(α·l). 0 = disabled (use fixed λ).
        self.length_adaptive_alpha = estimator_config.length_adaptive_alpha

        self.use_kl_in_reward = loss_config.use_kl_in_reward
        self.kl_coef = loss_config.reference_policy_kl_penalty
        self.kl_type = loss_config.reference_policy_kl_type

    @property
    def requires_global_batch(self) -> bool:
        return self.normalize_advantages

    def _reward_whiten(
        self,
        rewards: torch.Tensor,
        mask: torch.Tensor,
        shift_mean: bool = True,
    ) -> torch.Tensor:
        mean = masked_mean(rewards, mask)
        var = masked_var(rewards, mask, mean)

        whitened_rewards = (rewards - mean) * torch.rsqrt(var + 1e-8)

        if not shift_mean:
            whitened_rewards = whitened_rewards + mean
        return whitened_rewards

    def _build_token_level_rewards(
        self,
        rewards: torch.Tensor,
        mask: torch.Tensor,
        logprobs_policy: torch.Tensor | None = None,
        logprobs_reference: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Build per-token reward tensor with optional KL penalty.

        Constructs token_level_rewards = -kl_coef * KL  (at every response token)
                                        + terminal_reward  (at last valid token)

        Args:
            rewards: Scalar reward per sample, shape [batch_size].
            mask: Response token mask, shape [batch_size, seq_len].
            logprobs_policy: Current policy log probs, shape [batch_size, seq_len].
            logprobs_reference: Reference policy log probs, shape [batch_size, seq_len].

        Returns:
            token_level_rewards: shape [batch_size, seq_len].
        """
        seq_len = mask.shape[1]
        token_level_rewards = torch.zeros(
            rewards.shape[0], seq_len, device=rewards.device, dtype=rewards.dtype
        )

        # Apply KL penalty at every response token (gated by use_kl_in_reward).
        if (
            self.use_kl_in_reward
            and self.kl_coef > 0
            and logprobs_policy is not None
            and logprobs_reference is not None
        ):
            kl = calculate_kl(logprobs_policy, logprobs_reference, self.kl_type)
            # Tokens outside the filtered policy support are excluded from the
            # actor loss; keep their -inf logprobs from poisoning the rewards.
            kl = torch.where(~torch.isneginf(logprobs_policy), kl, 0.0)
            token_level_rewards = token_level_rewards - self.kl_coef * kl

        # Place terminal reward at the last response token (last mask=1
        # position) for each sample. Using mask (not a separate `lengths`
        # tensor) ensures the reward lands on an assistant token even in
        # multi-turn scenarios where the sequence may end with a non-assistant
        # message.
        last_response_idx = mask.shape[1] - 1 - mask.fliplr().argmax(dim=1)
        has_response = mask.any(dim=1)
        token_level_rewards[has_response, last_response_idx[has_response]] += rewards[
            has_response
        ]

        # Zero out prompt/padding positions
        token_level_rewards = token_level_rewards * mask

        return token_level_rewards

    def _resolve_lambda_policy(self, mask: torch.Tensor) -> float | torch.Tensor:
        """Return the λ to use for policy advantages.

        Priority: length_adaptive_alpha > gae_lambda_policy > gae_lambda.
        """
        if self.length_adaptive_alpha > 0:
            resp_lens = mask.sum(dim=1).float()  # [batch_size]
            lam = 1.0 - 1.0 / (self.length_adaptive_alpha * resp_lens).clamp(min=1.0)
            return lam.clamp(min=0.0, max=1.0)
        if self.gae_lambda_policy is not None:
            return self.gae_lambda_policy
        return self.gae_lambda

    def _resolve_lambda_value(self) -> float:
        """Return the λ to use for value returns.

        Returns gae_lambda_value if set, else gae_lambda (standard GAE).
        """
        if self.gae_lambda_value is not None:
            return self.gae_lambda_value
        return self.gae_lambda

    def compute_advantage(
        self,
        prompt_ids,
        rewards,
        mask,
        values,
        *,
        logprobs_policy=None,
        logprobs_reference=None,
        **kwargs,
    ):
        """Compute GAE advantages with temporal bootstrapping.

        Supports VAPO-style decoupled GAE when gae_lambda_value or
        gae_lambda_policy or length_adaptive_alpha are set:
        - Value returns use gae_lambda_value (default: gae_lambda)
        - Policy advantages use gae_lambda_policy or length-adaptive λ
          (default: gae_lambda)
        When none of these are set, this is standard GAE.

        Returns:
            Tuple of (advantages, returns), each of shape [batch_size, seq_len].
        """
        token_level_rewards = self._build_token_level_rewards(
            rewards,
            mask,
            logprobs_policy,
            logprobs_reference,
        )

        lam_value = self._resolve_lambda_value()
        lam_policy = self._resolve_lambda_policy(mask)

        # A tensor policy lambda is length-adaptive and may differ per sample.
        # Scalar overrides only need separate passes when their resolved values differ.
        need_decouple = isinstance(lam_policy, torch.Tensor) or (
            lam_value != lam_policy
        )
        if need_decouple:
            _, returns = self._compute_gae(
                token_level_rewards,
                values,
                mask,
                gae_lambda=lam_value,
            )
            advantages, _ = self._compute_gae(
                token_level_rewards,
                values,
                mask,
                gae_lambda=lam_policy,
            )
        else:
            advantages, returns = self._compute_gae(
                token_level_rewards,
                values,
                mask,
                gae_lambda=lam_value,
            )

        # Whiten advantages (optional) and zero out masked positions (always)
        if self.normalize_advantages:
            advantages = self._reward_whiten(advantages, mask)
        advantages = torch.masked_fill(advantages, ~(mask.bool()), 0)
        return advantages, returns

    def _compute_gae(
        self,
        token_level_rewards: torch.Tensor,
        values: torch.Tensor,
        mask: torch.Tensor,
        gae_lambda: torch.Tensor | float | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Pure GAE computation with carry-forward masking.

        At masked positions the running accumulators (next_values, last_gae_lam)
        are preserved from the last valid token rather than being corrupted by
        zeroed-out values.  This correctly handles non-contiguous response masks
        (multi-turn conversations, tool-use delimiters, packed sequences).

        Args:
            token_level_rewards: Per-token rewards, shape [batch_size, response_length].
            values: Value predictions, shape [batch_size, response_length].
            mask: Response token mask, shape [batch_size, response_length].
            gae_lambda: Override for self.gae_lambda.  Can be a scalar or a
                per-sample tensor of shape [batch_size] (VAPO length-adaptive).

        Returns:
            advantages: shape [batch_size, response_length].
            returns: advantages + values, shape [batch_size, response_length].
        """
        lam = gae_lambda if gae_lambda is not None else self.gae_lambda

        gen_len = token_level_rewards.shape[-1]
        if self.gae_gamma == 1.0 and not isinstance(lam, torch.Tensor) and lam == 1.0:
            print(
                f"Fast GAE compute activated for lambda={lam}, gamma={self.gae_gamma}",
                flush=True,
            )

            # With zero terminal bootstrap, the TD value terms telescope:
            # A_t = sum_{k=t}^T r_k - V_t. Scan rewards instead of running
            # one Python/PyTorch iteration per token. Keep tensor-valued lambda
            # on the general path.
            masked_rewards = token_level_rewards * mask
            reward_to_go = (
                masked_rewards.to(
                    torch.promote_types(masked_rewards.dtype, values.dtype)
                )
                .flip(-1)
                .cumsum(-1)
                .flip(-1)
            )

            # At masked positions, the loop carries the next valid token's
            # advantage. Gather that token's value to preserve this behavior
            # for both advantages and returns, including fully masked rows.
            indices = torch.arange(gen_len, device=values.device)
            next_valid = torch.where(mask.bool(), indices, gen_len)
            next_valid = next_valid.flip(-1)
            next_valid = next_valid.cummin(-1).values
            next_valid = next_valid.flip(-1)
            padded_values = torch.nn.functional.pad(values, (0, 1))
            advantages = reward_to_go - padded_values.gather(-1, next_valid)
            return advantages, advantages + values

        next_values: torch.Tensor = torch.zeros(
            values.shape[0], device=values.device, dtype=values.dtype
        )
        last_gae_lam: torch.Tensor = torch.zeros_like(next_values)
        advantages_reversed = []

        for t in reversed(range(gen_len)):
            delta = (
                token_level_rewards[:, t] + self.gae_gamma * next_values - values[:, t]
            )
            new_gae_lam = delta + self.gae_gamma * lam * last_gae_lam

            # Carry-forward: at masked positions, preserve accumulators from
            # the last valid token instead of updating them.
            m = mask[:, t]
            next_values = values[:, t] * m + (1 - m) * next_values
            last_gae_lam = new_gae_lam * m + (1 - m) * last_gae_lam

            advantages_reversed.append(last_gae_lam)

        advantages = torch.stack(advantages_reversed[::-1], dim=1)
        returns = advantages + values
        return advantages, returns


class OPDAdvantageEstimator(AdvantageEstimator):
    """Multi-Teacher On-Policy Distillation (MOPD) advantage estimator (arXiv:2601.02780).

    Computes token-level distillation advantages:
        Â_MOPD,t = sg[log π_teacher - log π_student]

    This is Equation 8 from the MOPD paper. The IS truncation (w_t, the
    hard gate on the training-to-inference ratio) is handled separately by
    ICE-POP mode in ClippedPGLoss — not here.

    With ``proximal_teacher_alpha < 1`` (TROPD) the student is pulled toward a
    proximal teacher that stays within a trust region of the student:
        log π_prox = log(α · π_teacher + (1 − α) · π_student)
        Â_TROPD,t = sg[log π_prox − log π_student]
    The advantage is bounded below by log(1 − α), so tokens the teacher
    strongly rejects cannot dominate the update. α = 1 recovers Â_MOPD exactly.

    ``subtract_global_baseline`` then centers the advantage on the mean over
    every valid token passed to one ``compute_advantage`` call. That call
    covers a whole training step on ``run_grpo.py``; the SingleController
    requires one chunk per step and sends that complete batch to one advantage
    actor when this baseline is enabled.

    The loss function should be configured with:
        disable_ppo_ratio: true               (REINFORCE, no PPO ratio)
        use_importance_sampling_correction: true
        truncated_importance_sampling_type: icepop
        truncated_importance_sampling_ratio_min: <eps_low>
        truncated_importance_sampling_ratio: <eps_high>

    Required kwargs in compute_advantage:
        teacher_logprobs: [B, S] teacher model log probabilities
        prev_logprobs: [B, S] student training-engine log probabilities
    """

    def __init__(
        self, estimator_config: AdvEstimatorConfig, loss_config: ClippedPGLossConfig
    ):
        self.proximal_teacher_alpha = estimator_config.proximal_teacher_alpha
        self.subtract_global_baseline = estimator_config.subtract_global_baseline
        self.last_metrics: dict[str, float] = {}

    @property
    def requires_global_batch(self) -> bool:
        return self.subtract_global_baseline

    def compute_advantage(
        self,
        prompt_ids,
        rewards,
        mask,
        teacher_logprobs=None,
        prev_logprobs=None,
        **kwargs,
    ):
        """Compute OPD distillation advantages.

        Args:
            prompt_ids: [B] prompt IDs (unused, kept for interface compatibility)
            rewards: [B] rewards (unused for pure distillation)
            mask: [B, S] token mask
            teacher_logprobs: [B, S] teacher model logprobs (required)
            prev_logprobs: [B, S] student training-engine logprobs (required)

        Returns:
            [B, S] token-level distillation advantages (stop-gradient)
        """
        if teacher_logprobs is None:
            raise ValueError("OPD requires teacher_logprobs")
        if prev_logprobs is None:
            raise ValueError("OPD requires prev_logprobs")

        # Â_MOPD,t = sg[log π_teacher - log π_student]  (Equation 8). Metrics
        # report this raw gap even when TROPD changes the training signal.
        teacher_student_gap = (teacher_logprobs - prev_logprobs).detach()

        if self.proximal_teacher_alpha == 1.0:
            distill_advantages = teacher_student_gap
        else:
            # TROPD: log(α · π_teacher + (1 − α) · π_student), in log space.
            alpha = self.proximal_teacher_alpha
            proximal_teacher_logprobs = torch.logaddexp(
                teacher_logprobs + math.log(alpha),
                prev_logprobs + math.log1p(-alpha),
            )
            distill_advantages = (proximal_teacher_logprobs - prev_logprobs).detach()

        # Exclude unsupported student tokens from the baseline and metrics as
        # well as the actor signal, including when using a proximal teacher.
        student_support = ~torch.isneginf(prev_logprobs)
        mask = mask * student_support.to(mask.dtype)
        teacher_student_gap = torch.where(student_support, teacher_student_gap, 0.0)
        distill_advantages = torch.where(student_support, distill_advantages, 0.0)

        if self.subtract_global_baseline:
            valid_advantages = torch.masked_select(distill_advantages, mask.bool())
            if valid_advantages.numel() > 0:
                distill_advantages = distill_advantages - valid_advantages.mean()

        # Apply mask
        advantages = distill_advantages * mask

        # Metrics
        self._compute_metrics(teacher_student_gap, advantages, mask)

        return advantages

    def _compute_metrics(self, teacher_student_gap, advantages, mask):
        """Compute OPD logging metrics and store in self.last_metrics."""
        valid_bool = mask.bool()
        distill_valid = torch.masked_select(teacher_student_gap, valid_bool)
        adv_valid = torch.masked_select(advantages, valid_bool)

        distill_mean = distill_valid.mean().item() if distill_valid.numel() > 0 else 0.0
        adv_mean = adv_valid.mean().item() if adv_valid.numel() > 0 else 0.0
        adv_std = adv_valid.std().item() if adv_valid.numel() > 1 else 0.0

        self.last_metrics = {
            "on_policy_distillation/teacher_student_logprob_gap_mean": distill_mean,
            "on_policy_distillation/adv_mean": adv_mean,
            "on_policy_distillation/adv_std": adv_std,
        }


def create_advantage_estimator(
    config: AdvEstimatorConfig | GAEConfig, loss_config: ClippedPGLossConfig
) -> AdvantageEstimator:
    """Create the advantage estimator selected by the algorithm configuration.

    Args:
        config: GRPO-family or PPO advantage estimator configuration.
        loss_config: Loss settings used by estimators that include KL rewards.

    Returns:
        The configured advantage estimator.
    """
    if isinstance(config, GAEConfig):
        if config.name == "gae":
            return GeneralizedAdvantageEstimator(config, loss_config)
        if config.name == "raw_reward":
            return RawRewardAdvantageEstimator(config, loss_config)
        raise ValueError(
            f"Invalid adv_estimator name for PPO: {config.name!r}. "
            "PPO only supports 'gae' or 'raw_reward'."
        )
    if config.name == "grpo":
        return GRPOAdvantageEstimator(config, loss_config)
    if config.name == "gdpo":
        return GDPOAdvantageEstimator(config, loss_config)
    if config.name == "reinforce_plus_plus":
        return ReinforcePlusPlusAdvantageEstimator(config, loss_config)
    if config.name == "opd":
        return OPDAdvantageEstimator(config, loss_config)
    raise ValueError(f"Invalid adv_estimator name: {config.name}")
