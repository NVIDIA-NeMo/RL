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

from __future__ import annotations

import warnings
from typing import TYPE_CHECKING

from pydantic import BaseModel

from nemo_rl.algorithms.metric_utils import (
    UNIFORM_REWARD_GROUP_PCT_KEY,
    ZERO_ADVANTAGE_GROUP_PCT_KEY,
)
from nemo_rl.config.constants import SFT_V2_WORKER
from nemo_rl.config.interfaces import EntryPoint
from nemo_rl.config.utils import (
    get_algo_config,
    get_env_config,
    get_policy_config,
    is_async_grpo_enabled,
    is_async_ppo_enabled,
    is_automodel_enabled,
    is_megatron_enabled,
    is_validation_enabled,
    skip_policy_logprob,
    skip_reference_logprob,
)
from nemo_rl.data.energon.config import EnergonSourceConfig
from nemo_rl.data.packing import PackingAlgorithm
from nemo_rl.models.megatron.alignment import (
    get_fp8_token_alignment,
    get_parallel_token_alignment,
)
from nemo_rl.utils.length_penalty import split_length_settings_in_use

if TYPE_CHECKING:
    from nemo_rl.algorithms.cross_tokenizer_distillation import (
        MasterConfig as XTokenMasterConfig,
    )
    from nemo_rl.algorithms.distillation import MasterConfig as DistillationMasterConfig
    from nemo_rl.algorithms.dpo import MasterConfig as DPOMasterConfig
    from nemo_rl.algorithms.grpo import MasterConfig as GRPOMasterConfig
    from nemo_rl.algorithms.mpo import MasterConfig as MPOMasterConfig
    from nemo_rl.algorithms.ppo import MasterConfig as PPOMasterConfig
    from nemo_rl.algorithms.rm import MasterConfig as RMMasterConfig
    from nemo_rl.algorithms.sft import MasterConfig as SFTMasterConfig
    from nemo_rl.algorithms.sft_v2 import MasterConfig as SFTV2MasterConfig
    from nemo_rl.algorithms.single_controller_utils.config import (
        MasterConfig as SingleControllerMasterConfig,
    )
    from nemo_rl.evals.eval import MasterConfig as EvalMasterConfig


def check_common(config: BaseModel, *, entrypoint: EntryPoint) -> None:
    """Check configuration prerequisites and conflicts shared across algorithms."""
    # resolve config
    grpo = getattr(config, "grpo", None)
    ppo = getattr(config, "ppo", None)
    policy = get_policy_config(config)
    path = "ppo" if ppo is not None else "grpo"
    penalties = getattr(config, "reward_penalties", None)

    # dpo and mpo
    if entrypoint in (EntryPoint.DPO, EntryPoint.MPO):
        # resolve config
        preference = getattr(config, entrypoint.value)

        # stop after step
        if (
            preference.stop_after_step is not None
            and preference.stop_after_step > preference.max_num_steps
        ):
            raise ValueError(
                f"{entrypoint.value}.stop_after_step must not exceed "
                f"{entrypoint.value}.max_num_steps, got {preference.stop_after_step} "
                f"and {preference.max_num_steps}."
            )

    # grpo and ppo (legacy and single controller)
    if entrypoint in (EntryPoint.GRPO, EntryPoint.PPO, EntryPoint.SINGLE_CONTROLLER):
        # resolve config
        algo = get_algo_config(config)
        loss_fn = config.loss_fn
        scaling = algo.reward_scaling
        shaping = algo.reward_shaping
        normalization = loss_fn.resolved_normalization
        sequence_ratios = loss_fn.sequence_level_importance_ratios
        correction = loss_fn.use_importance_sampling_correction
        tis_type = loss_fn.truncated_importance_sampling_type
        tis_max = loss_fn.truncated_importance_sampling_ratio
        tis_min = loss_fn.truncated_importance_sampling_ratio_min
        gating = loss_fn.is_correction_gating
        actor_min = loss_fn.actor_importance_sampling_ratio_min
        actor_max = loss_fn.actor_importance_sampling_ratio_max

        # group token mean
        if normalization == "group_token_mean":
            # positive example loss
            if loss_fn.positive_example_nll_weight != 0:
                raise ValueError(
                    "group_token_mean requires loss_fn.positive_example_nll_weight=0."
                )

            # in-loss filtering
            if loss_fn.seq_logprob_error_in_loss:
                raise ValueError(
                    "group_token_mean requires masks finalized before training. Set loss_fn.seq_logprob_error_in_loss=false."
                )

        # sequence-level ratios
        if sequence_ratios and normalization != "sequence_mean":
            raise ValueError(
                "loss_fn.sequence_level_importance_ratios requires loss_fn.normalization=sequence_mean."
            )

        # cispo
        if loss_fn.use_cispo:
            # ppo ratio
            if loss_fn.disable_ppo_ratio:
                raise ValueError(
                    "loss_fn.use_cispo requires loss_fn.disable_ppo_ratio=false."
                )

            # on-policy ratio
            if loss_fn.force_on_policy_ratio and not (correction and tis_type == "tis"):
                raise ValueError(
                    "loss_fn.use_cispo with force_on_policy_ratio requires importance sampling correction with TIS."
                )

            # token-level normalization
            if sequence_ratios or normalization == "sequence_mean":
                raise ValueError(
                    "loss_fn.use_cispo requires token-level ratios and global_token_mean or group_token_mean normalization."
                )

            # dual clipping
            if loss_fn.ratio_clip_c is not None:
                raise ValueError(
                    "Dual clipping overwrites CISPO. Set loss_fn.ratio_clip_c=null when loss_fn.use_cispo=true."
                )

        # actor importance sampling bounds
        if actor_max is not None and actor_min > actor_max:
            raise ValueError(
                "loss_fn.actor_importance_sampling_ratio_min cannot exceed "
                f"loss_fn.actor_importance_sampling_ratio_max, got {actor_min} and {actor_max}."
            )

        # sequence divergence gates use only an upper bound
        if gating != "ratio":
            if tis_type != "seq-mask-tis":
                raise ValueError(
                    f"loss_fn.is_correction_gating={gating!r} requires "
                    f"loss_fn.truncated_importance_sampling_type='seq-mask-tis', got {tis_type!r}."
                )

            if tis_min is not None and tis_min > 0:
                raise ValueError(
                    f"loss_fn.is_correction_gating={gating!r} requires "
                    f"loss_fn.truncated_importance_sampling_ratio_min <= 0 or null, got {tis_min}. "
                    "For Forest with Reinforce++, set loss_fn.is_correction_gating=ratio "
                    "and restore both ratio bounds, for example "
                    "loss_fn.truncated_importance_sampling_ratio_min=0.999 and "
                    "loss_fn.truncated_importance_sampling_ratio=1.002."
                )

        # truncated importance sampling
        if tis_type is not None:
            # importance sampling correction
            if not correction:
                raise ValueError(
                    f"loss_fn.truncated_importance_sampling_type={tis_type} requires use_importance_sampling_correction=true."
                )

            # ratio bounds
            if tis_max is None or not tis_max > 0:
                raise ValueError(
                    f"{tis_type} requires loss_fn.truncated_importance_sampling_ratio > 0, got {tis_max}."
                )
            if tis_min is not None and not tis_min <= tis_max:
                raise ValueError(
                    f"loss_fn.truncated_importance_sampling_ratio_min must be <= truncated_importance_sampling_ratio, got {tis_min} and {tis_max}."
                )
            if tis_type != "tis" and gating == "ratio" and tis_min is None:
                raise ValueError(
                    f"{tis_type} requires loss_fn.truncated_importance_sampling_ratio_min."
                )

            # plain tis clamps actor weights a second time
            if tis_type == "tis" and (
                actor_min > tis_max
                or (
                    actor_max is not None
                    and tis_min is not None
                    and actor_max < tis_min
                )
            ):
                raise ValueError(
                    "With loss_fn.truncated_importance_sampling_type='tis', "
                    f"loss_fn.actor_importance_sampling_ratio_min/max [{actor_min}, {actor_max}] "
                    f"and loss_fn.truncated_importance_sampling_ratio_min/ratio [{tis_min}, {tis_max}] "
                    "must overlap. Adjust the bounds or leave the actor bounds at 0 and null."
                )

            # sequence-level ratios
            if tis_type in ("seq-mask-tis", "adaptive-ppo-clip") and sequence_ratios:
                raise ValueError(
                    f"{tis_type} requires loss_fn.sequence_level_importance_ratios=false."
                )

        # adaptive ppo clipping
        if tis_type == "adaptive-ppo-clip":
            # on-policy ratio
            if not loss_fn.force_on_policy_ratio:
                raise ValueError(
                    "adaptive-ppo-clip is intended for async RL. Set loss_fn.force_on_policy_ratio=true."
                )

            # entropy metrics
            if loss_fn.metrics_level != "full":
                raise ValueError(
                    "adaptive-ppo-clip requires loss_fn.metrics_level=full to compute approx_entropy."
                )

        # score centering
        if loss_fn.score_centering and (sequence_ratios or tis_type == "seq-mask-tis"):
            raise ValueError(
                "loss_fn.score_centering requires token-level ratios without seq-mask-tis."
            )

        # the centering term models the IS mode, not an extra clamp on actor weights
        if (
            loss_fn.score_centering
            and correction
            and (actor_min != 0.0 or actor_max is not None)
        ):
            raise ValueError(
                "loss_fn.score_centering does not support actor importance-sampling bounds. "
                f"Got actor bounds min={actor_min!r}, max={actor_max!r}. "
                "Set loss_fn.actor_importance_sampling_ratio_min=0 and "
                "loss_fn.actor_importance_sampling_ratio_max=null."
            )

        # reward scaling
        if scaling.enabled and scaling.source_min >= scaling.source_max:
            raise ValueError(
                f"{path}.reward_scaling.source_min={scaling.source_min} must be less "
                f"than {path}.reward_scaling.source_max={scaling.source_max}."
            )

        # reward shaping
        if shaping.enabled:
            coef = shaping.stop_properly_penalty_coef
            if (
                coef is not None
                and not shaping.combine_stop_properly_and_overlong
                and shaping.clamp_overlong_penalty
            ):
                raise ValueError(
                    "reward_shaping.clamp_overlong_penalty=true has no effect while "
                    "stop_properly_penalty_coef is set and combine_stop_properly_and_overlong "
                    "is false. Set combine_stop_properly_and_overlong=true or clamp_overlong_penalty=false."
                )
            if coef is None and shaping.combine_stop_properly_and_overlong:
                raise ValueError(
                    "reward_shaping.combine_stop_properly_and_overlong=true needs "
                    "stop_properly_penalty_coef to be set; there is no truncation "
                    "penalty to combine with the overlong penalty."
                )

            # overlong penalty
            if coef is None or shaping.combine_stop_properly_and_overlong:
                buffer_length = shaping.overlong_buffer_length
                buffer_penalty = shaping.overlong_buffer_penalty
                max_response_length = shaping.max_response_length
                if (
                    buffer_length is None
                    or buffer_penalty is None
                    or max_response_length is None
                ):
                    missing = [
                        name
                        for name, value in (
                            ("overlong_buffer_length", buffer_length),
                            ("overlong_buffer_penalty", buffer_penalty),
                            ("max_response_length", max_response_length),
                        )
                        if value is None
                    ]
                    raise ValueError(
                        f"reward_shaping is enabled but {', '.join(missing)} "
                        f"{'is' if len(missing) == 1 else 'are'} unset. DAPO overlong "
                        "shaping needs all three"
                        + (
                            "."
                            if shaping.combine_stop_properly_and_overlong
                            else ", or set stop_properly_penalty_coef to use the truncation "
                            "penalty instead."
                        )
                    )

                if max_response_length <= buffer_length:
                    warnings.warn(
                        f"reward_shaping.max_response_length={max_response_length} is not "
                        f"greater than reward_shaping.overlong_buffer_length={buffer_length}. "
                        "The overlong penalty starts at a non-positive response length; "
                        "check whether these values were swapped.",
                        stacklevel=2,
                    )

        # dynamic sampling
        if (
            (entrypoint != EntryPoint.SINGLE_CONTROLLER or grpo is not None)
            and algo.use_dynamic_sampling
            and algo.dynamic_sampling_max_gen_batches < 1
        ):
            raise ValueError(
                f"{path}.dynamic_sampling_max_gen_batches must be >= 1 when "
                f"{path}.use_dynamic_sampling=true, got {algo.dynamic_sampling_max_gen_batches}."
            )

        # reference policy logprobs
        if (
            algo.skip_reference_policy_logprobs_calculation
            and loss_fn.reference_policy_kl_penalty != 0
        ):
            raise ValueError(
                f"{path}.skip_reference_policy_logprobs_calculation=true requires "
                f"loss_fn.reference_policy_kl_penalty=0, got {loss_fn.reference_policy_kl_penalty}."
            )

        # unwanted tokens
        if (
            penalties is not None
            and penalties.penalize_unwanted_tokens
            and (penalties.token_ids is None or not penalties.token_ids.unwanted)
        ):
            raise ValueError(
                "reward_penalties.token_ids.unwanted must be set when "
                "reward_penalties.penalize_unwanted_tokens is true."
            )

    # grpo and ppo (legacy only)
    if entrypoint in (EntryPoint.GRPO, EntryPoint.PPO):
        # resolve config
        algo = get_algo_config(config)
        loss_fn = config.loss_fn
        async_grpo_enabled = is_async_grpo_enabled(config, entrypoint=entrypoint)
        async_ppo_enabled = is_async_ppo_enabled(config, entrypoint=entrypoint)
        async_rl_enabled = async_grpo_enabled or async_ppo_enabled

        # importance sampling correction
        if async_rl_enabled and not loss_fn.use_importance_sampling_correction:
            raise ValueError(
                f"Async {path.upper()} requires loss_fn.use_importance_sampling_correction=true."
            )

        # batch multiplier
        if not algo.use_dynamic_sampling and algo.batch_multiplier != 1:
            raise ValueError(
                f"{path}.batch_multiplier must be 1 when {path}.use_dynamic_sampling=false."
            )

        # on-policy batch size
        if (
            loss_fn.force_on_policy_ratio
            and policy is not None
            and algo.num_prompts_per_step * algo.num_generations_per_prompt
            != policy["train_global_batch_size"]
        ):
            raise ValueError(
                "loss_fn.force_on_policy_ratio requires train_global_batch_size "
                "== num_prompts_per_step * num_generations_per_prompt."
            )

    # grpo (legacy and single controller) and ppo (single controller only)
    if entrypoint in (EntryPoint.GRPO, EntryPoint.SINGLE_CONTROLLER):
        # resolve config
        algo = get_algo_config(config)
        loss_fn = config.loss_fn
        env = get_env_config(config)
        enable_nemo_gym = bool(env and env.get("should_use_nemo_gym"))

        # in-loss filtering
        if loss_fn.seq_logprob_error_in_loss:
            # threshold
            if algo.seq_logprob_error_threshold is None:
                raise ValueError(
                    "loss_fn.seq_logprob_error_in_loss requires seq_logprob_error_threshold"
                )

            # normalization
            if (
                not loss_fn.force_on_policy_ratio
                or loss_fn.resolved_normalization != "global_token_mean"
            ):
                raise ValueError(
                    "loss_fn.seq_logprob_error_in_loss requires force_on_policy_ratio=true "
                    "and normalization=global_token_mean"
                )

            # advantage estimator
            if loss_fn.use_kl_in_reward or (
                ppo is None and algo.adv_estimator.name != "grpo"
            ):
                raise ValueError(
                    "loss_fn.seq_logprob_error_in_loss requires the grpo advantage estimator "
                    "(or PPO) without use_kl_in_reward"
                )

            # reward statistics
            if ppo is None and algo.masked_reward_policy == "exclude":
                raise ValueError(
                    "grpo.masked_reward_policy=exclude is incompatible with "
                    "loss_fn.seq_logprob_error_in_loss=true. Set masked_reward_policy to "
                    "exclude_infra or include, or seq_logprob_error_in_loss=false to filter "
                    "before advantage calculation."
                )

            # advantage normalization
            if ppo is not None and ppo.adv_estimator.normalize_advantages:
                raise ValueError(
                    "ppo.adv_estimator.normalize_advantages=true is incompatible with "
                    "loss_fn.seq_logprob_error_in_loss=true. Set normalize_advantages=false "
                    "and ppo.masked_reward_policy=exclude, or set "
                    "seq_logprob_error_in_loss=false to filter before advantage calculation. "
                    "Normalization then follows ppo.masked_reward_policy: exclude uses "
                    "the filtered batch; include retains real loss-masked response tokens."
                )

        # flashreinforce
        if grpo is not None and grpo.adv_estimator.name == "flash_reinforce":
            # reward kl is incompatible even with a separate logprob pass
            grpo.adv_estimator.check_flash_reinforce_loss(loss_fn)

            # training checkpoint ranking
            checkpointing = config.checkpointing
            rank_metric = checkpointing.metric_name if checkpointing.enabled else None
            if rank_metric == f"train:{ZERO_ADVANTAGE_GROUP_PCT_KEY}":
                raise ValueError(
                    f"checkpointing.metric_name={rank_metric!r} is incompatible with "
                    "grpo.adv_estimator.name='flash_reinforce'. For NeMo-Gym without "
                    f"token capture, set checkpointing.metric_name='train:{UNIFORM_REWARD_GROUP_PCT_KEY}' "
                    "to rank by groups with equal rewards. Otherwise use 'train:reward'."
                )

            # receipt-based rollouts do not emit the Gym group diagnostic
            if rank_metric == f"train:{UNIFORM_REWARD_GROUP_PCT_KEY}" and (
                not enable_nemo_gym
                or (
                    entrypoint == EntryPoint.SINGLE_CONTROLLER
                    and config.token_capture.enabled
                )
            ):
                raise ValueError(
                    f"checkpointing.metric_name={rank_metric!r} requires "
                    "env.should_use_nemo_gym=true without token capture. "
                    "Set checkpointing.metric_name='train:reward' instead."
                )

        # reward kl requires policy logprobs
        if (
            loss_fn.use_kl_in_reward
            and loss_fn.reference_policy_kl_penalty > 0
            and skip_policy_logprob(loss_fn, algo)
        ):
            raise ValueError(
                "loss_fn.use_kl_in_reward=true with a nonzero "
                "loss_fn.reference_policy_kl_penalty requires policy logprobs. "
                "Set loss_fn.force_on_policy_ratio=false or configure "
                f"{path}.seq_logprob_error_threshold."
            )

        # native rollouts
        if not enable_nemo_gym:
            # message-level advantages
            if (
                algo.invalid_tool_call_advantage is not None
                or algo.malformed_thinking_advantage is not None
            ):
                raise ValueError(
                    f"{path}.invalid_tool_call_advantage / {path}.malformed_thinking_advantage "
                    "require the NeMo-Gym path (env.should_use_nemo_gym=true)."
                )

            # reward penalties
            if penalties is not None and penalties.any_enabled:
                raise ValueError(
                    "reward_penalties require the NeMo-Gym path (env.should_use_nemo_gym=true)."
                )

            # length penalty
            if grpo is not None and grpo.length_penalty is not None:
                raise ValueError(
                    "grpo.length_penalty requires the NeMo-Gym path (env.should_use_nemo_gym=true)."
                )

    # grpo (legacy and single controller)
    if entrypoint == EntryPoint.GRPO or (
        entrypoint == EntryPoint.SINGLE_CONTROLLER and grpo is not None
    ):
        # resolve config
        loss_fn = config.loss_fn
        estimator = grpo.adv_estimator
        length_penalty = grpo.length_penalty
        overrides = grpo.agent_overrides
        opd = getattr(config, "on_policy_distillation", None)

        # length penalty
        if length_penalty is not None:
            profile_band = length_penalty.profile_band
            if profile_band is not None:
                for _, channel in profile_band.defaults:
                    if channel is not None and channel.b <= channel.a:
                        raise ValueError(
                            f"profile band requires b > a, got a={channel.a}, b={channel.b}"
                        )

            for name, params in length_penalty.resolved_agent_params():
                if not params["enabled"]:
                    continue

                zero_over_max = (
                    params["profiled_length_penalty_type"] == "zero_over_max"
                )
                if zero_over_max and params["profiled_length_penalty"] != 0.0:
                    raise ValueError(
                        f"{name}: profiled_length_penalty_type is zero_over_max, which sets "
                        "over-cap rewards to 0, so profiled_length_penalty="
                        f"{params['profiled_length_penalty']} would be ignored. Set "
                        "profiled_length_penalty_type: constant_over_n_std to subtract the "
                        "constant, or leave profiled_length_penalty at 0."
                    )
                if (
                    params["profiled_length_allow_non_binary_rewards"]
                    and not zero_over_max
                ):
                    raise ValueError(
                        f"{name}: profiled_length_allow_non_binary_rewards only applies to "
                        "profiled_length_penalty_type: zero_over_max; every other length "
                        "penalty requires binary (0/1) rewards. Set it to false, or use "
                        "zero_over_max."
                    )
                if params["length_type"] == "all_generated_tokens":
                    in_use = split_length_settings_in_use(params)
                    if in_use:
                        raise ValueError(
                            f"{name}: length_type all_generated_tokens counts generated "
                            "tokens with no reasoning/answer split, so it cannot drive "
                            f"{in_use}. Use total-length settings only, or length_type "
                            "tokens or chars."
                        )

        # full group standard deviation
        if estimator.full_group_std and estimator.name != "grpo":
            raise ValueError(
                f"adv_estimator.full_group_std is only supported for name='grpo', got {estimator.name!r}."
            )
        if estimator.full_group_std and not estimator.normalize_rewards:
            raise ValueError(
                "adv_estimator.full_group_std requires normalize_rewards=true; "
                "without normalization the group std is never applied."
            )
        if (
            estimator.full_group_std is not None
            and not estimator.use_leave_one_out_baseline
        ):
            raise ValueError(
                "adv_estimator.full_group_std requires use_leave_one_out_baseline=true; "
                "without it the std already covers the whole group."
            )

        # dynamic sampling discards zero-variance groups before batch centering
        if grpo.use_dynamic_sampling and estimator.name == "flash_reinforce":
            raise ValueError(
                "grpo.use_dynamic_sampling=true is incompatible with "
                "grpo.adv_estimator.name='flash_reinforce'. Set grpo.use_dynamic_sampling=false "
                "and grpo.batch_multiplier=1 to keep the full batch, including single-rollout "
                "and homogeneous groups."
            )

        # dynamic sampling
        if grpo.use_dynamic_sampling and grpo.num_generations_per_prompt < 2:
            raise ValueError(
                "grpo.use_dynamic_sampling requires "
                "num_generations_per_prompt >= 2: a single generation has no "
                "within-group spread, so every group would be filtered "
                f"(got {grpo.num_generations_per_prompt})."
            )

        # agent overrides
        if overrides is not None:
            if not overrides:
                raise ValueError(
                    "grpo.agent_overrides must name at least one attribution key (or be null)."
                )
            for agent, override in overrides.items():
                if not agent:
                    raise ValueError(
                        "grpo.agent_overrides keys must be non-empty attribution keys."
                    )
                if (
                    override.overlong_filtering is None
                    and override.normalize_rewards is None
                ):
                    raise ValueError(
                        f"grpo.agent_overrides.{agent} sets nothing. Set "
                        "overlong_filtering and/or normalize_rewards."
                    )

                # reward normalization
                if override.normalize_rewards is not None and estimator.name != "grpo":
                    raise ValueError(
                        f"grpo.agent_overrides.{agent}.normalize_rewards needs "
                        f"grpo.adv_estimator.name 'grpo', got {estimator.name}."
                    )

                # dynamic sampling uses the run-wide filter to select voters
                if (
                    override.overlong_filtering not in (None, grpo.overlong_filtering)
                    and grpo.use_dynamic_sampling
                    and grpo.masked_reward_policy == "exclude"
                ):
                    raise ValueError(
                        f"grpo.agent_overrides.{agent}.overlong_filtering must match "
                        "grpo.overlong_filtering when using dynamic sampling with "
                        "masked_reward_policy 'exclude'."
                    )

        # opd teacher logprobs
        if estimator.name == "opd" and (opd is None or not opd.enabled):
            raise ValueError(
                "grpo.adv_estimator.name='opd' requires on_policy_distillation.enabled=true."
            )

        # on-policy distillation
        if opd is not None and opd.enabled:
            # resolve config
            full = opd.full
            teachers = opd.non_colocated_teachers
            alias = opd.default_teacher_alias

            # fallback teacher
            if (
                teachers is not None
                and teachers.enabled
                and not opd.strict_agent_name_match
                and alias is not None
                and alias not in opd.teacher_model_by_agent_name
            ):
                raise ValueError(
                    f"default_teacher_alias '{alias}' is not a key in teacher_model_by_agent_name "
                    f"(available: {sorted(opd.teacher_model_by_agent_name)})."
                )

            # opd advantage estimator
            if estimator.name == "opd":
                # student logprobs
                if skip_policy_logprob(loss_fn, config.grpo):
                    raise ValueError(
                        "adv_estimator='opd' requires real prev_logprobs, but the config zeros them "
                        "(loss_fn.force_on_policy_ratio=True with either "
                        "grpo.seq_logprob_error_threshold unset or loss_fn.seq_logprob_error_in_loss=True). "
                        "Set seq_logprob_error_threshold and disable seq_logprob_error_in_loss, "
                        "or disable force_on_policy_ratio."
                    )

                # trust region
                if (
                    full is not None
                    and full.enabled
                    and (
                        estimator.proximal_teacher_alpha != 1.0
                        or estimator.subtract_global_baseline
                    )
                ):
                    raise ValueError(
                        "grpo.adv_estimator.proximal_teacher_alpha < 1 and "
                        "grpo.adv_estimator.subtract_global_baseline have no effect with "
                        "on_policy_distillation.full.enabled=true: the full-vocabulary loss "
                        "ignores advantages. Set proximal_teacher_alpha=1.0 and "
                        "subtract_global_baseline=false."
                    )

    # ppo (legacy and single controller)
    if entrypoint == EntryPoint.PPO or (
        entrypoint == EntryPoint.SINGLE_CONTROLLER and ppo is not None
    ):
        # resolve config
        loss_fn = config.loss_fn
        async_ppo = ppo.async_ppo
        estimator = ppo.adv_estimator
        megatron = policy.get("megatron_cfg") if policy else None
        megatron_enabled = is_megatron_enabled(megatron)

        # forcing the ratio to one removes the trust region on later epochs
        if loss_fn.force_on_policy_ratio and ppo.ppo_epochs != 1:
            raise ValueError(
                f"loss_fn.force_on_policy_ratio requires ppo.ppo_epochs=1, got {ppo.ppo_epochs}."
            )

        # masked rewards
        if ppo.masked_reward_policy == "include" and (
            estimator.name != "gae" or not estimator.normalize_advantages
        ):
            raise ValueError(
                "ppo.masked_reward_policy=include requires GAE with normalize_advantages=true."
            )

        # policy optimizer state appears after critic warmup and changes the checkpoint layout
        if (
            megatron_enabled
            and ppo.policy_training_start_step > 0
            and config.checkpointing.enabled
            and config.checkpointing.save_optimizer
            and "checkpoint" in megatron
            and megatron["checkpoint"].get("ckpt_assume_constant_structure")
        ):
            raise ValueError(
                "policy.megatron_cfg.checkpoint.ckpt_assume_constant_structure=true "
                "is incompatible with PPO critic warmup when optimizer checkpointing "
                "is enabled. Set ckpt_assume_constant_structure=false, "
                "ppo.policy_training_start_step=0, or checkpointing.save_optimizer=false."
            )

        # async generation lead
        if async_ppo is not None and async_ppo.warmup_generation_lead_steps is not None:
            if (
                async_ppo.warmup_generation_lead_steps
                < async_ppo.max_trajectory_age_steps
            ):
                raise ValueError(
                    "ppo.async_ppo.warmup_generation_lead_steps must be greater than "
                    "or equal to ppo.async_ppo.max_trajectory_age_steps."
                )
            if async_ppo.enabled and ppo.policy_training_start_step == 0:
                raise ValueError(
                    "ppo.async_ppo.warmup_generation_lead_steps requires policy_training_start_step > 0."
                )


def check_distillation(config: DistillationMasterConfig) -> None:
    """Check configuration prerequisites and conflicts for distillation."""
    pass


def check_dpo(config: DPOMasterConfig) -> None:
    """Check configuration prerequisites and conflicts for DPO."""
    pass


def check_eval(config: EvalMasterConfig) -> None:
    """Check configuration prerequisites and conflicts for evaluation."""
    # resolve config
    evaluation = config.eval
    generation = config.generation

    # samples per prompt
    if evaluation.num_tests_per_prompt < evaluation.k_value:
        raise ValueError(
            "num_tests_per_prompt must be greater than or equal to k_value"
        )

    # sampling
    if evaluation.num_tests_per_prompt > 1 and not (
        generation["temperature"] > 0 and generation["top_k"] != 1
    ):
        raise ValueError(
            "temperature > 0 and top_k != 1 are required for multiple samples"
        )


def check_grpo(config: GRPOMasterConfig) -> None:
    """Check configuration prerequisites and conflicts for GRPO."""
    if config.grpo.async_grpo is None:
        raise ValueError(
            "Legacy GRPO requires grpo.async_grpo. Set grpo.async_grpo.enabled=false "
            "for synchronous training or use run_single_controller.py."
        )

    # resolve config
    grpo = config.grpo

    # pass at k
    if (
        grpo.stop_at_validation_metric == "pass_k"
        and grpo.val_num_generations_per_prompt <= 1
    ):
        raise ValueError(
            "grpo.stop_at_validation_metric='pass_k' requires "
            "grpo.val_num_generations_per_prompt > 1."
        )

    # early stopping
    if (
        grpo.stop_at_validation_metric is not None
        and grpo.stop_at_validation_threshold is None
    ):
        raise ValueError(
            "grpo.stop_at_validation_threshold must be set when "
            "grpo.stop_at_validation_metric is set."
        )


def check_mpo(config: MPOMasterConfig) -> None:
    """Check configuration prerequisites and conflicts for MPO."""
    # resolve config
    policy = config.policy
    packing = policy.get("sequence_packing")
    megatron = policy.get("megatron_cfg")
    megatron_enabled = is_megatron_enabled(megatron)
    cluster = config.cluster

    # pair-safe sequence packing
    if packing and packing["enabled"]:
        for key, required in (("pair_grouping_key", "pair_index"), ("fuse_loss", True)):
            if packing.get(key) != required:
                raise ValueError(
                    f"MPO requires policy.sequence_packing.{key}={required!r}, "
                    f"got {packing.get(key)!r}."
                )

        # one pair per bin requires equal pair counts across data parallel ranks
        if megatron_enabled and packing.get("max_sequences_per_bin") == 1:
            world_size = cluster.num_nodes * cluster.gpus_per_node
            model_parallel_size = (
                megatron["tensor_model_parallel_size"]
                * megatron["pipeline_model_parallel_size"]
                * megatron["context_parallel_size"]
            )
            if world_size % model_parallel_size == 0:
                dp_size = world_size // model_parallel_size
                train_gbs = policy["train_global_batch_size"]
                if train_gbs % dp_size != 0:
                    raise ValueError(
                        "policy.train_global_batch_size must be divisible by the data "
                        "parallel degree when policy.sequence_packing.max_sequences_per_bin=1, "
                        f"got train_global_batch_size={train_gbs}, DP={dp_size} from "
                        f"{cluster.num_nodes} nodes x {cluster.gpus_per_node} GPUs."
                    )


def check_ppo(config: PPOMasterConfig) -> None:
    """Check configuration prerequisites and conflicts for PPO."""
    if config.ppo.async_ppo is None:
        raise ValueError(
            "Legacy PPO requires ppo.async_ppo. Set ppo.async_ppo.enabled=false "
            "for synchronous training or use run_single_controller.py."
        )

    # async ppo
    if config.ppo.async_ppo.enabled:
        # resolve config
        loss_fn = config.loss_fn

        # on-policy ratio
        if loss_fn.force_on_policy_ratio:
            raise ValueError("Async PPO requires loss_fn.force_on_policy_ratio=false.")


def check_rm(config: RMMasterConfig) -> None:
    """Check configuration prerequisites and conflicts for RM."""
    # resolve config
    reward_model = config.policy.get("reward_model_cfg")

    # reward model
    if not reward_model or not reward_model["enabled"]:
        raise ValueError("RM requires policy.reward_model_cfg.enabled=true.")


def check_sft(config: SFTMasterConfig) -> None:
    """Check configuration prerequisites and conflicts for SFT."""
    pass


def check_sft_v2(config: SFTV2MasterConfig) -> None:
    """Check configuration prerequisites and conflicts for SFT v2."""
    # resolve config
    data = config.data
    energon = data.get("energon")
    packing = energon.task_encoder.packing if energon is not None else None
    max_sequence_length = data.get("max_input_seq_length")
    policy = config.policy
    worker = policy.get("worker_extension_cls_fqn")
    megatron = policy.get("megatron_cfg")
    megatron_enabled = is_megatron_enabled(megatron)
    sequence_packing = policy.get("sequence_packing")
    packing_enabled = bool(sequence_packing and sequence_packing["enabled"])
    fuse_loss = bool(sequence_packing and sequence_packing.get("fuse_loss"))
    dynamic_batching = policy["dynamic_batching"]

    # data backend
    if data.get("backend") != "energon":
        raise ValueError("SFTv2 requires data.backend=energon.")

    # policy worker
    if worker not in (None, SFT_V2_WORKER):
        raise ValueError(
            f"SFTv2 requires policy.worker_extension_cls_fqn={SFT_V2_WORKER}, got {worker}."
        )

    # sequence length
    if max_sequence_length is None:
        raise ValueError("SFTv2 requires data.max_input_seq_length.")

    # energon packing
    if packing is None:
        if packing_enabled or dynamic_batching["enabled"]:
            raise ValueError("SFTv2 without Energon packing requires fixed batching.")
    else:
        # fused loss
        if not packing_enabled or not fuse_loss:
            raise ValueError(
                "Energon packing requires sequence_packing enabled with fuse_loss."
            )

        # packing algorithm
        if packing.name not in {algorithm.value for algorithm in PackingAlgorithm}:
            raise ValueError("Energon SFT requires a supported packing algorithm.")

        # balancing options
        if (
            packing.options.balanced_knapsack_delta is not None
            and packing.name != PackingAlgorithm.BALANCED_GREEDY_KNAPSACK.value
        ):
            raise ValueError(
                "data.energon.task_encoder.packing.options.balanced_knapsack_delta requires packing.name=balanced_greedy_knapsack."
            )

        # token alignment
        if megatron_enabled:
            # resolve config
            pad_multiple = policy["make_sequence_length_divisible_by"]
            parallel_multiple = get_parallel_token_alignment(megatron)
            fp8_multiple = get_fp8_token_alignment(megatron) * parallel_multiple

            # padding multiple
            if pad_multiple <= 0:
                raise ValueError(
                    "Energon packing requires make_sequence_length_divisible_by to be positive."
                )

            # parallelism
            if pad_multiple % parallel_multiple != 0:
                raise ValueError(
                    "Energon packing requires make_sequence_length_divisible_by to "
                    f"be a multiple of {parallel_multiple}."
                )

            # sequence padding
            if max_sequence_length % pad_multiple != 0:
                raise ValueError(
                    "Energon packing requires max_input_seq_length to be divisible by "
                    "make_sequence_length_divisible_by."
                )

            # fp8
            if (
                fp8_multiple > parallel_multiple
                and max_sequence_length % fp8_multiple != 0
            ):
                raise ValueError(
                    "Energon packing requires max_input_seq_length to be divisible "
                    f"by the FP8 packed-token alignment ({fp8_multiple})."
                )

    # virtual epoch length
    source = EnergonSourceConfig.model_validate(data["train"])
    if source.virtual_epoch_length <= 0:
        raise ValueError(
            "Energon training requires data.train.virtual_epoch_length > 0 in batches."
        )


def check_single_controller(config: SingleControllerMasterConfig) -> None:
    """Check configuration prerequisites and conflicts for SingleController.

    Keep only algorithm checks specific to SingleController here. Put checks
    shared with legacy GRPO or PPO in check_common.

    Once the legacy entrypoints are removed, keep checks shared by GRPO and
    PPO here and dispatch to _check_grpo or _check_ppo for algorithm-specific
    checks.
    """
    # async_utils imports config through grpo
    from nemo_rl.algorithms.async_utils.staleness_sampler import (
        required_buffer_capacity_for_config,
        validate_queue_recycle_concurrency,
    )

    # resolve config
    grpo = config.grpo
    ppo = config.ppo
    algo = get_algo_config(config)
    validation_enabled = is_validation_enabled(algo)
    policy = config.policy
    value = config.value
    privilege = value.get("privileged_value") if value else None
    loss_fn = config.loss_fn
    automodel = policy.get("automodel_cfg")
    automodel_enabled = is_automodel_enabled(automodel)
    megatron = policy.get("megatron_cfg")
    megatron_enabled = is_megatron_enabled(megatron)
    generation = policy["generation"]
    router_replay = policy.get("router_replay")
    router_replay_enabled = bool(router_replay and router_replay.get("enabled"))
    token_capture = config.token_capture
    forest = token_capture.forest
    env = get_env_config(config)
    enable_nemo_gym = bool(env and env.get("should_use_nemo_gym"))
    async_rl = config.async_rl
    sampler = async_rl.sampler
    warmup = getattr(sampler, "warmup_lookahead_versions", None)
    min_groups = async_rl.min_groups_for_streaming_train
    max_groups = async_rl.max_groups_for_streaming_train
    step_samples = algo.num_prompts_per_step * algo.num_generations_per_prompt
    opd = config.on_policy_distillation
    opd_enabled = opd is not None and opd.enabled
    full = opd.full if opd_enabled else None

    # legacy async settings
    if grpo is not None and grpo.async_grpo is not None:
        raise ValueError(
            "SC requires `grpo.async_grpo: null`; use `async_rl.*` instead. "
            "See docs/guides/single-controller.md#migrating-a-legacy-async-config."
        )
    if ppo is not None and ppo.async_ppo is not None:
        raise ValueError(
            "SC requires `ppo.async_ppo: null`; use `async_rl.*` instead. "
            "See docs/guides/single-controller.md#migrating-a-legacy-async-config."
        )

    # streaming chunk bounds
    if automodel_enabled and min_groups < 1:
        raise ValueError(
            "Automodel requires async_rl.min_groups_for_streaming_train >= 1"
        )
    if max_groups is not None and max_groups < min_groups:
        raise ValueError(
            f"async_rl.max_groups_for_streaming_train ({max_groups}) must be >= "
            f"async_rl.min_groups_for_streaming_train ({min_groups}), "
            "otherwise the minimum has no effect."
        )

    # streaming batch size
    if algo.num_prompts_per_step < min_groups:
        raise ValueError(
            f"num_prompts_per_step ({algo.num_prompts_per_step}) "
            f"must be >= async_rl.min_groups_for_streaming_train ({min_groups})"
        )

    # sampler lookahead during critic warmup
    if warmup is not None:
        if sampler.name == "in_order" and warmup < sampler.max_lookahead_versions:
            raise ValueError(
                "warmup_lookahead_versions must be greater than or equal to max_lookahead_versions"
            )
        if ppo is None:
            raise ValueError(
                "async_rl.sampler.warmup_lookahead_versions is a PPO critic-warmup knob. "
                "Remove it or use PPO with policy_training_start_step > 0."
            )
        if ppo.policy_training_start_step == 0:
            raise ValueError(
                "async_rl.sampler.warmup_lookahead_versions requires "
                "ppo.policy_training_start_step > 0; without critic warmup there is "
                "no frozen-policy window to widen."
            )

    # ready-first importance sampling
    if sampler.name == "ready_first" and not loss_fn.use_importance_sampling_correction:
        raise ValueError(
            "the ready_first sampler requires loss_fn.use_importance_sampling_correction=true"
        )

    # weight_fifo concurrency
    if (
        sampler.name == "weight_fifo"
        and min_groups > 1
        and sampler.max_staleness_versions > 0
    ):
        # All lookahead prompts must be able to start before refit. FIFO
        # cannot fill a split batch with groups from newer weights.
        colocated = generation.get("colocated")
        colocated_enabled = bool(colocated and colocated["enabled"])
        # Colocated training pauses rollouts at selection, before the
        # finishing prompt releases its slot. Allow the current batch too.
        required_batches = sampler.max_staleness_versions + (
            1 if colocated_enabled else 0
        )
        lookahead_prompts = algo.num_prompts_per_step * required_batches
        if async_rl.max_inflight_prompts < lookahead_prompts:
            raise ValueError(
                "weight_fifo requires async_rl.max_inflight_prompts "
                f"({async_rl.max_inflight_prompts}) to be at least {lookahead_prompts} "
                f"({required_batches} batches of {algo.num_prompts_per_step} prompts) "
                f"when async_rl.min_groups_for_streaming_train={min_groups}, "
                f"async_rl.sampler.max_staleness_versions={sampler.max_staleness_versions} "
                f"and policy.generation.colocated.enabled={colocated_enabled}. "
                "Increase concurrency or reduce lookahead to avoid splitting a "
                "prompt batch across weight versions at refit."
            )

    # queue recycling concurrency
    if sampler.name == "queue_recycle":
        validate_queue_recycle_concurrency(
            max_inflight_prompts=async_rl.max_inflight_prompts,
            num_prompts_per_step=algo.num_prompts_per_step,
            max_staleness_versions=sampler.max_staleness_versions,
        )

    # sampler buffer capacity
    if sampler.name != "custom":
        required_capacity = required_buffer_capacity_for_config(
            sampler,
            algo.num_prompts_per_step,
            min_groups_for_streaming_train=min_groups,
        )
        if (
            required_capacity is not None
            and async_rl.max_buffered_rollouts < required_capacity
        ):
            raise ValueError(
                f"max_buffered_rollouts ({async_rl.max_buffered_rollouts}) is below "
                f"the {sampler.name} sampler's required capacity ({required_capacity}); "
                "the rollout pump would deadlock waiting for buffer slots."
            )

    # full-vocabulary distillation
    if full is not None and full.enabled:
        # resolve config
        temperature = generation["temperature"]

        # fused linear logprobs
        if megatron_enabled and megatron.get("use_fused_linear_logprobs"):
            raise ValueError(
                "opd_full requires raw logits. Set policy.megatron_cfg.use_fused_linear_logprobs=false."
            )

        # full OPD computes reverse KL directly, bypassing PPO ratios and importance sampling
        if not loss_fn.disable_ppo_ratio:
            raise ValueError("opd_full requires loss_fn.disable_ppo_ratio=true.")

        # dual clipping
        if loss_fn.ratio_clip_c is not None:
            raise ValueError(
                "opd_full is incompatible with dual PPO clipping. Set loss_fn.ratio_clip_c=null."
            )

        # truncated importance sampling
        if loss_fn.truncated_importance_sampling_type is not None:
            raise ValueError(
                "opd_full requires loss_fn.truncated_importance_sampling_type=null."
            )

        # positive example loss
        if loss_fn.positive_example_nll_weight != 0:
            raise ValueError("opd_full requires loss_fn.positive_example_nll_weight=0.")

        # loss modifiers
        for option in (
            "use_cispo",
            "force_on_policy_ratio",
            "use_on_policy_kl_approximation",
            "sequence_level_importance_ratios",
            "use_importance_sampling_correction",
            "use_kl_in_reward",
            "score_centering",
        ):
            if getattr(loss_fn, option):
                raise ValueError(
                    f"opd_full computes reverse KL directly. Set loss_fn.{option}=false."
                )

        # teacher temperature
        if full.teacher_payload == "hidden_states" and temperature != 1.0:
            raise ValueError(
                "on_policy_distillation.full.teacher_payload='hidden_states' does not "
                f"support policy.generation.temperature != 1.0 (got {temperature}). "
                "Use teacher_payload='logits' to scale both student and teacher logits."
            )

    # epoch limit
    if algo.max_num_epochs is not None and algo.max_num_epochs <= 0:
        raise ValueError(
            f"max_num_epochs={algo.max_num_epochs} trains zero steps on the "
            "SingleController path, which does not use the -1 convention that v1 "
            "async PPO requires. Set a positive max_num_epochs and bound the run "
            "with max_num_steps."
        )

    # batch multiplier
    if algo.batch_multiplier != 1.0:
        raise ValueError(
            f"batch_multiplier={algo.batch_multiplier} has no effect on the "
            "SingleController path: the dataloader batches num_prompts_per_step "
            "directly, so nothing over-generates. Set it to 1."
        )

    # agent overrides
    if (
        grpo is not None
        and grpo.agent_overrides is not None
        and not token_capture.enabled
    ):
        raise ValueError(
            "grpo.agent_overrides requires token_capture.enabled=true on "
            "SingleController: only the token-capture finalizer tags rows with "
            "their attribution key, so without it every row keeps the run-wide "
            "settings"
        )

    # dynamic sampling
    if ppo is not None and ppo.use_dynamic_sampling:
        raise ValueError(
            "ppo.use_dynamic_sampling must be false. Filtering constant rewards is GRPO-only "
            "because PPO advantages depend on the critic."
        )
    if grpo is not None and grpo.use_dynamic_sampling:
        if grpo.adv_estimator.name != "grpo":
            raise ValueError(
                "grpo.use_dynamic_sampling requires grpo.adv_estimator.name='grpo': "
                "constant rewards do not imply zero advantage for other estimators."
            )
        for key in ("invalid_tool_call_advantage", "malformed_thinking_advantage"):
            if getattr(grpo, key) not in (None, 0):
                raise ValueError(
                    f"grpo.use_dynamic_sampling requires grpo.{key} to be 0 or null: "
                    "nonzero message-level overrides can train constant-reward groups."
                )

    # critic selection
    for name, block in (("value", value), ("value_loss_fn", config.value_loss_fn)):
        if ppo is None and block is not None:
            raise ValueError(
                f"{name} is set but the `ppo` block is absent. Add a `ppo` block or remove `{name}`."
            )
        if ppo is not None and block is None:
            raise ValueError(
                f"the `ppo` block selects the PPO path, which needs `{name}`. "
                "See examples/configs/ppo_math_1B_megatron_single_controller.yaml."
            )

    # policy batch size
    if step_samples != policy["train_global_batch_size"]:
        raise ValueError(
            "num_prompts_per_step * num_generations_per_prompt "
            f"({step_samples}) must equal policy.train_global_batch_size "
            f"({policy['train_global_batch_size']}) so each RL step makes one optimizer update."
        )

    # critic batch size
    if value is not None and step_samples != value["train_global_batch_size"]:
        raise ValueError(
            "num_prompts_per_step * num_generations_per_prompt "
            f"({step_samples}) must equal value.train_global_batch_size "
            f"({value['train_global_batch_size']}) so each critic epoch consumes one RL batch."
        )

    # streaming ppo
    if (
        ppo is not None
        and min_groups < ppo.num_prompts_per_step
        and ppo.ppo_epochs != 1
    ):
        raise ValueError(
            "Streaming PPO requires ppo.ppo_epochs=1 when "
            "async_rl.min_groups_for_streaming_train < ppo.num_prompts_per_step. "
            f"Got ppo.ppo_epochs={ppo.ppo_epochs}. Use a full-batch chunk "
            "to run multiple policy epochs."
        )

    # privileged critic
    if (
        ppo is not None
        and value is not None
        and privilege is not None
        and privilege.enabled is True
    ):
        # privileged_value imports models.policy, which imports config
        from nemo_rl.algorithms.ppo_utils.privileged_value import (
            privilege_budget_tokens,
        )

        if ppo.value_training_mode != "whole_batch":
            raise ValueError(
                "value.privileged_value requires ppo.value_training_mode=whole_batch "
                "because split training omits the reference block."
            )

        # critic token budgets
        prefix_tokens = privilege_budget_tokens(privilege)
        needed = policy["max_total_sequence_length"] + prefix_tokens
        budgets = {
            "value.max_total_sequence_length": value["max_total_sequence_length"]
        }
        for name, batching in (
            ("sequence_packing", value.get("sequence_packing")),
            ("dynamic_batching", value.get("dynamic_batching")),
        ):
            if batching is not None and batching["enabled"] is True:
                budgets[f"value.{name}.train_mb_tokens"] = batching["train_mb_tokens"]
                budgets[f"value.{name}.logprob_mb_tokens"] = batching[
                    "logprob_mb_tokens"
                ]
        too_small = {name: size for name, size in budgets.items() if size < needed}
        if too_small:
            raise ValueError(
                f"value.privileged_value adds up to {prefix_tokens} tokens to each critic row. "
                f"The critic needs at least {needed} tokens, but {too_small} is smaller."
            )

    # on-policy distillation
    if opd_enabled:
        if ppo is not None:
            raise ValueError(
                "on_policy_distillation is only supported with the `grpo` algorithm block."
            )
        if algo.adv_estimator.name != "opd":
            raise ValueError(
                "on_policy_distillation.enabled=true requires grpo.adv_estimator.name='opd'."
            )

        # teacher routing
        if not enable_nemo_gym:
            raise ValueError(
                "on_policy_distillation requires env.should_use_nemo_gym=true for teacher routing."
            )
        if not opd.teacher_model_by_agent_name:
            raise ValueError(
                "on_policy_distillation.teacher_model_by_agent_name must contain at least one teacher mapping."
            )

    # multimodal critic
    if ppo is not None and policy.get("is_vlm") and value is not None:
        if not policy.get("model_name") or not value.get("model_name"):
            raise ValueError(
                "Multimodal PPO requires model_name for both the policy and critic."
            )

    # megatron router replay
    if (
        router_replay_enabled
        and generation["backend"] == "megatron"
        and not token_capture.enabled
    ):
        raise ValueError(
            "Megatron router replay requires token_capture.enabled=true so "
            "MInf routing indices can be joined with Gym lineage"
        )

    # deferred routed experts
    if token_capture.defer_routed_experts_to_policy:
        if not token_capture.enabled:
            raise ValueError(
                "token_capture.defer_routed_experts_to_policy requires token_capture.enabled=true"
            )
        if not router_replay_enabled:
            raise ValueError(
                "token_capture.defer_routed_experts_to_policy requires policy.router_replay.enabled=true"
            )

    # token capture
    if token_capture.enabled and not enable_nemo_gym:
        raise ValueError(
            "token_capture.enabled requires the NeMo-Gym rollout path "
            "(env.should_use_nemo_gym=true)."
        )

    # forest
    if forest.enabled:
        if not token_capture.enabled:
            raise ValueError(
                "token_capture.forest.enabled requires token_capture.enabled=true"
            )

        # rewritten history
        if forest.invalidate_rewritten_history:
            gym = env.get("nemo_gym") if env else None
            if gym and not gym.get("shards"):
                # nemo_gym imports config through models.generation
                from nemo_rl.environments.nemo_gym import (
                    validate_rewritten_history_compaction,
                )

                validate_rewritten_history_compaction(gym)

        # unpacked logprob passes
        packing = policy.get("sequence_packing")
        packing_enabled = bool(packing and packing["enabled"])
        logprobs_required = not (
            skip_policy_logprob(loss_fn, algo) and skip_reference_logprob(loss_fn, algo)
        )
        if (
            not packing_enabled
            and logprobs_required
            and "logprob_batch_size" not in policy
        ):
            raise ValueError(
                "Forest requires policy.logprob_batch_size for policy or reference "
                "logprob passes when sequence packing is disabled."
            )

    # validation batch size
    if validation_enabled and grpo is not None:
        if grpo.val_batch_size is None or grpo.val_batch_size < 1:
            raise ValueError("Validation batch size must be positive")
        if grpo.max_val_samples is not None and grpo.max_val_samples < 1:
            raise ValueError("max_val_samples must be positive or null")


def check_xtoken_off_policy_distillation(config: XTokenMasterConfig) -> None:
    """Check configuration prerequisites and conflicts for XToken off-policy distillation."""
    # resolve config
    policy = config.policy
    automodel = policy.get("automodel_cfg")
    automodel_enabled = is_automodel_enabled(automodel)
    student_div = policy["make_sequence_length_divisible_by"]
    loss_fn = config.loss_fn
    mode = loss_fn.kd_loss_mode

    # cross-tokenizer loss
    if loss_fn.xtoken_loss and not loss_fn.gold_loss:
        raise ValueError("loss_fn.xtoken_loss=True requires loss_fn.gold_loss=True.")

    # teacher weighting
    if mode != "sum":
        # weighting metric
        if loss_fn.sum_weights_metric is not None:
            raise ValueError(
                f"loss_fn.sum_weights_metric={loss_fn.sum_weights_metric!r} "
                f"requires kd_loss_mode=sum, got {mode}."
            )

        # vocabulary normalization
        if loss_fn.normalize_teacher_by_vocab:
            raise ValueError(
                f"loss_fn.normalize_teacher_by_vocab requires kd_loss_mode=sum, got {mode}."
            )

    # averaged logits divide by the sum of the teacher weights
    if mode == "averaged_logits":
        teacher_weights = [teacher.weight for teacher in config.teachers]
        if sum(teacher_weights) == 0:
            raise ValueError(
                "Teacher weights must not sum to zero in "
                f"kd_loss_mode=averaged_logits, got {teacher_weights}."
            )

    # student context parallelism
    if automodel_enabled:
        student_cp = automodel["context_parallel_size"]
        if student_div % student_cp != 0:
            raise ValueError(
                f"policy.make_sequence_length_divisible_by ({student_div}) must be a "
                f"multiple of policy.automodel_cfg.context_parallel_size ({student_cp})."
            )

    # teacher settings
    for index, teacher in enumerate(config.teachers):
        # resolve config
        teacher_automodel = getattr(teacher, "automodel_cfg", None)
        teacher_automodel_enabled = is_automodel_enabled(teacher_automodel)

        # per-teacher loss overrides
        if mode == "sum" and teacher.aligner.projection_matrix_path is not None:
            gold = (
                teacher.gold_loss
                if teacher.gold_loss is not None
                else loss_fn.gold_loss
            )
            xtoken = (
                teacher.xtoken_loss
                if teacher.xtoken_loss is not None
                else loss_fn.xtoken_loss
            )
            if xtoken and not gold:
                raise ValueError(
                    f"teacher {index}: xtoken_loss=True requires gold_loss=True."
                )

        # teacher context parallelism
        if teacher_automodel_enabled:
            teacher_cp = teacher_automodel["context_parallel_size"]

            # same-vocabulary teachers forward the student batch
            if teacher.aligner.projection_matrix_path is None:
                if student_div % teacher_cp != 0:
                    raise ValueError(
                        f"teachers.{index} is a same-vocab teacher, which forwards the "
                        f"student batch: policy.make_sequence_length_divisible_by "
                        f"({student_div}) must be a multiple of its "
                        f"automodel_cfg.context_parallel_size ({teacher_cp})."
                    )
            else:
                # cross-tokenizer teachers use their own padding
                teacher_div = teacher.make_sequence_length_divisible_by
                if teacher_div % teacher_cp != 0:
                    raise ValueError(
                        f"teachers.{index}.make_sequence_length_divisible_by ({teacher_div}) "
                        f"must be a multiple of its automodel_cfg.context_parallel_size "
                        f"({teacher_cp})."
                    )
