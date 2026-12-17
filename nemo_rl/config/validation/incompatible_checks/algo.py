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

import math
from typing import TYPE_CHECKING, cast

from pydantic import BaseModel

from nemo_rl.config.constants import REWARD_PENALTY_FLAGS, SFT_V2_WORKER
from nemo_rl.config.interfaces import EntryPoint
from nemo_rl.config.utils import (
    get_env_config,
    get_grpo_batch_sizes,
    get_policy_config,
    is_automodel_enabled,
    is_megatron_enabled,
    skips_policy_logprob_pass,
    uses_async_rollouts,
)
from nemo_rl.data.energon.config import EnergonSourceConfig
from nemo_rl.data.packing import PackingAlgorithm
from nemo_rl.models.megatron.alignment import (
    get_fp8_token_alignment,
    get_parallel_token_alignment,
)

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
    from nemo_rl.models.generation.megatron.config import MCoreGenerationConfig


def check_common(config: BaseModel, *, entrypoint: EntryPoint) -> None:
    """Check configuration prerequisites and conflicts shared across algorithms."""
    # resolve config
    grpo = getattr(config, "grpo", None)
    ppo = getattr(config, "ppo", None)
    algo = ppo if ppo is not None else grpo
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
        scaling = getattr(algo, "reward_scaling", None)

        # reward scaling
        if scaling is not None and scaling.enabled:
            path = "ppo.reward_scaling" if ppo is not None else "grpo.reward_scaling"

            # finite bounds
            non_finite = [
                f"{name}={value}"
                for name, value in (
                    ("source_min", scaling.source_min),
                    ("source_max", scaling.source_max),
                    ("target_min", scaling.target_min),
                    ("target_max", scaling.target_max),
                )
                if not math.isfinite(value)
            ]
            if non_finite:
                raise ValueError(
                    f"{path} bounds must be finite, got {', '.join(non_finite)}."
                )

            # source interval
            if scaling.source_min >= scaling.source_max:
                raise ValueError(
                    f"{path}.source_min={scaling.source_min} must be less "
                    f"than {path}.source_max={scaling.source_max}."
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
        legacy = cast("GRPOMasterConfig | PPOMasterConfig", config)
        algo = grpo if entrypoint == EntryPoint.GRPO else ppo
        loss_fn = legacy.loss_fn
        path = entrypoint.value

        # dynamic sampling
        if algo.use_dynamic_sampling:
            if algo.dynamic_sampling_max_gen_batches <= 0:
                raise ValueError(
                    f"{path}.dynamic_sampling_max_gen_batches must be > 0 when "
                    f"{path}.use_dynamic_sampling=true."
                )
        elif algo.batch_multiplier != 1:
            raise ValueError(
                f"{path}.batch_multiplier must be 1 when {path}.use_dynamic_sampling=false."
            )

        # on-policy batch size
        if loss_fn.force_on_policy_ratio and (
            algo.num_prompts_per_step * algo.num_generations_per_prompt
            != legacy.policy["train_global_batch_size"]
        ):
            raise ValueError(
                "loss_fn.force_on_policy_ratio requires train_global_batch_size "
                "== num_prompts_per_step * num_generations_per_prompt."
            )

        # reference policy logprobs
        if (
            algo.skip_reference_policy_logprobs_calculation
            and loss_fn.reference_policy_kl_penalty != 0
        ):
            raise ValueError(
                f"{path}.skip_reference_policy_logprobs_calculation=true requires "
                "loss_fn.reference_policy_kl_penalty=0."
            )

    # grpo (legacy and single controller) and ppo (single controller only)
    if entrypoint in (EntryPoint.GRPO, EntryPoint.SINGLE_CONTROLLER):
        # resolve config
        loss_fn = getattr(config, "loss_fn", None)
        env = get_env_config(config)
        enable_nemo_gym = bool(env and env.get("should_use_nemo_gym"))
        path = "ppo" if ppo is not None else "grpo"

        # in-loss filtering
        if loss_fn is not None and loss_fn.seq_logprob_error_in_loss:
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

            # policy epochs
            if ppo is not None and ppo.ppo_epochs != 1:
                raise ValueError(
                    "loss_fn.seq_logprob_error_in_loss requires ppo.ppo_epochs=1, got "
                    f"ppo.ppo_epochs={ppo.ppo_epochs}"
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

        # native rollouts
        if not enable_nemo_gym:
            # message-level advantages
            if algo is not None and (
                algo.invalid_tool_call_advantage is not None
                or algo.malformed_thinking_advantage is not None
            ):
                raise ValueError(
                    f"{path}.invalid_tool_call_advantage / {path}.malformed_thinking_advantage "
                    "require the NeMo-Gym path (env.should_use_nemo_gym=true)."
                )

            # reward penalties
            if penalties is not None and any(
                getattr(penalties, flag) for flag in REWARD_PENALTY_FLAGS
            ):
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
        overrides = grpo.agent_overrides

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
                if (
                    override.normalize_rewards is not None
                    and grpo.adv_estimator.name != "grpo"
                ):
                    raise ValueError(
                        f"grpo.agent_overrides.{agent}.normalize_rewards needs "
                        f"grpo.adv_estimator.name 'grpo', got {grpo.adv_estimator.name}."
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

    # ppo (legacy and single controller)
    if entrypoint == EntryPoint.PPO or (
        entrypoint == EntryPoint.SINGLE_CONTROLLER and ppo is not None
    ):
        # resolve config
        async_ppo = ppo.async_ppo
        estimator = ppo.adv_estimator
        policy = get_policy_config(config)
        megatron = policy.get("megatron_cfg") if policy else None
        megatron_enabled = is_megatron_enabled(megatron)

        # masked rewards
        if ppo.masked_reward_policy == "include" and (
            estimator.name != "gae" or not estimator.normalize_advantages
        ):
            raise ValueError(
                "ppo.masked_reward_policy=include requires GAE with normalize_advantages=true."
            )

        # critic warmup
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


def _check_opd(config: GRPOMasterConfig | SingleControllerMasterConfig) -> None:
    """Check on-policy distillation settings for GRPO and SingleController."""
    opd = config.on_policy_distillation
    if opd is None:
        return

    # resolve config
    grpo = config.grpo
    estimator = grpo.adv_estimator if grpo is not None else None
    threshold = grpo.seq_logprob_error_threshold if grpo is not None else None
    full = opd.full
    teachers = opd.non_colocated_teachers
    alias = opd.default_teacher_alias

    # divergence chunks
    if full is not None and full.chunk_size is not None and full.chunk_size < 1:
        raise ValueError(
            f"on_policy_distillation.full.chunk_size must be >= 1, got {full.chunk_size}."
        )

    # fallback teacher
    if (
        opd.enabled
        and teachers is not None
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
    if opd.enabled and estimator is not None and estimator.name == "opd":
        # student logprobs
        if skips_policy_logprob_pass(config.loss_fn, threshold):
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


def check_grpo(config: GRPOMasterConfig) -> None:
    """Check configuration prerequisites and conflicts for GRPO."""
    # resolve config
    grpo = config.grpo
    data = config.data
    loss_fn = config.loss_fn
    generation = config.policy["generation"]
    async_grpo = grpo.async_grpo
    enable_nemo_gym = config.env.get("should_use_nemo_gym")
    disaggregation = generation.get("disaggregation")
    megatron = config.policy.get("megatron_cfg")
    megatron_enabled = is_megatron_enabled(megatron)

    # dispatch checks
    _check_opd(config)

    # zero train-gen mismatch
    if megatron_enabled and (
        megatron.get("zero_train_gen_mismatch") or megatron.get("batch_invariant_mode")
    ):
        from nemo_rl.models.megatron.zero_train_gen_mismatch import (
            validate_zero_train_gen_kl,
        )

        validate_zero_train_gen_kl(config.policy, check_environment=False)

    # disaggregated generation
    if disaggregation is not None and disaggregation.enabled and not enable_nemo_gym:
        raise ValueError(
            "policy.generation.disaggregation.enabled requires NeMo-Gym rollouts (env.should_use_nemo_gym=true)."
        )

    # async grpo
    if async_grpo is not None and async_grpo.enabled:
        # async generation
        if not uses_async_rollouts(config, generation):
            raise ValueError(
                "Async GRPO requires Megatron, or an async vLLM or TRT-LLM generation engine. Set async_engine=true."
            )

        # importance sampling correction
        if not loss_fn.use_importance_sampling_correction:
            raise ValueError(
                "Async GRPO requires loss_fn.use_importance_sampling_correction=true."
            )

        # kv cache recomputation
        if generation["backend"] == "megatron":
            recompute_kv_cache = async_grpo.recompute_kv_cache_after_weight_updates
            mcore = cast("MCoreGenerationConfig", generation)["mcore_generation_config"]
            kv_cache_mode = mcore["kv_cache_management_mode"]
            if recompute_kv_cache != (kv_cache_mode == "recompute"):
                raise ValueError(
                    "grpo.async_grpo.recompute_kv_cache_after_weight_updates="
                    f"{recompute_kv_cache} conflicts with policy.generation."
                    f"mcore_generation_config.kv_cache_management_mode={kv_cache_mode!r}: "
                    "with policy.generation.backend='megatron' the two must agree. "
                    "Either set the flag to true with kv_cache_management_mode="
                    "'recompute', or leave the flag false with 'persist'/'offload'."
                )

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

    # multiple dataloaders
    if data.get("use_multiple_dataloader"):
        step_size, loader_size = get_grpo_batch_sizes(grpo, data)
        if loader_size <= 0 or step_size % loader_size:
            raise ValueError(
                "grpo.num_prompts_per_step must be a multiple of a positive "
                "data.num_prompts_per_dataloader after applying batch_multiplier, "
                f"got {step_size} and {loader_size}."
            )

    # kl in reward
    if (
        loss_fn.use_kl_in_reward
        and loss_fn.reference_policy_kl_penalty != 0
        and skips_policy_logprob_pass(loss_fn, grpo.seq_logprob_error_threshold)
    ):
        raise ValueError(
            "loss_fn.use_kl_in_reward with nonzero loss_fn.reference_policy_kl_penalty "
            "requires real prev_logprobs. Disable loss_fn.force_on_policy_ratio."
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

    # resolve config
    value_megatron = config.value.get("megatron_cfg")
    value_megatron_enabled = is_megatron_enabled(value_megatron)

    # critic context parallelism
    if (
        value_megatron_enabled
        and value_megatron["context_parallel_size"] > 1
        and not config.value["sequence_packing"]["enabled"]
    ):
        raise ValueError(
            "Context parallelism (CP>1) for the Megatron PPO value model requires "
            "value.sequence_packing.enabled=true."
        )

    # on-policy epochs
    if config.loss_fn.force_on_policy_ratio and config.ppo.ppo_epochs != 1:
        raise ValueError(
            f"loss_fn.force_on_policy_ratio requires ppo.ppo_epochs=1, got {config.ppo.ppo_epochs}."
        )

    # async ppo
    if config.ppo.async_ppo.enabled:
        # resolve config
        generation = config.policy["generation"]
        vllm = generation.get("vllm_cfg")
        # dynamo enables the async engine during generation setup
        async_engine = generation.get("dynamo") or (vllm and vllm.get("async_engine"))
        loss_fn = config.loss_fn

        # async generation
        if generation["backend"] != "vllm" or not async_engine:
            raise ValueError(
                "Async PPO requires policy.generation.backend=vllm and "
                "policy.generation.vllm_cfg.async_engine=true."
            )

        # colocated generation
        if generation["colocated"]["enabled"]:
            raise ValueError(
                "Async PPO requires non-colocated generation. "
                "Set policy.generation.colocated.enabled=false."
            )

        # importance sampling correction
        if not loss_fn.use_importance_sampling_correction:
            raise ValueError(
                "Async PPO requires loss_fn.use_importance_sampling_correction=true."
            )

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
    # resolve config
    megatron = config.policy.get("megatron_cfg")
    megatron_enabled = is_megatron_enabled(megatron)
    automodel = config.policy.get("automodel_cfg")
    automodel_enabled = is_automodel_enabled(automodel)

    # data
    data = config.data
    data_default = data.get("default")
    default_name = data_default.get("dataset_name") if data_default else None
    default_split_size = (
        data_default.get("split_validation_size", 0) if data_default else 0
    )
    packed_train = packed_validation = 0
    for split_name, split in (
        ("train", data["train"]),
        ("validation", data.get("validation")),
    ):
        if split is None:
            continue
        for dataset in split if isinstance(split, list) else [split]:
            if isinstance(dataset, BaseModel):
                # Energon sources do not use the response dataset loader.
                continue
            if dataset.get("dataset_name", default_name) != "megatron_sft_packed":
                continue
            if split_name == "train":
                packed_train += 1
                # A training dataset can also register a validation processor.
                if dataset.get("split_validation_size", default_split_size) > 0:
                    packed_validation += 1
            else:
                packed_validation += 1

    # automodel pipeline buffers use the training microbatch size
    if automodel_enabled and automodel.get("pipeline_parallel_size", 1) > 1:
        if config.sft.val_micro_batch_size != config.policy["train_micro_batch_size"]:
            raise ValueError(
                "policy.automodel_cfg.pipeline_parallel_size > 1 requires "
                "sft.val_micro_batch_size to equal policy.train_micro_batch_size, got "
                f"{config.sft.val_micro_batch_size} and {config.policy['train_micro_batch_size']}."
            )

    # direct megatron-lm prepacked sft
    if (packed_train or packed_validation) and not megatron_enabled:
        raise ValueError(
            "Direct Megatron-LM prepacked SFT requires the Megatron backend. "
            "Set policy.megatron_cfg.enabled=true and policy.automodel_cfg.enabled=false."
        )

    # packed datasets share a task name and would overwrite each other's processors
    for split, count in (("train", packed_train), ("validation", packed_validation)):
        if count > 1:
            raise ValueError(
                f"data.{split} contains multiple megatron_sft_packed datasets. "
                "Merge them into one packed dataset per split."
            )

    # packed training microbatches
    if packed_train and config.policy["train_micro_batch_size"] != 1:
        raise ValueError(
            "Direct Megatron-LM prepacked SFT requires policy.train_micro_batch_size=1"
        )

    # packed validation microbatches
    if packed_validation and config.sft.val_micro_batch_size != 1:
        raise ValueError(
            "Direct Megatron-LM prepacked SFT requires sft.val_micro_batch_size=1"
        )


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
    checkpoint = megatron.get("checkpoint") if megatron_enabled else None
    sequence_packing = policy.get("sequence_packing")
    packing_enabled = bool(sequence_packing and sequence_packing["enabled"])
    fuse_loss = bool(sequence_packing and sequence_packing.get("fuse_loss"))
    dynamic_batching = policy["dynamic_batching"]

    # data backend
    if data.get("backend") != "energon":
        raise ValueError("SFTv2 requires data.backend=energon.")

    # energon loader
    if energon is None:
        raise ValueError("SFTv2 requires data.energon.")

    # policy worker
    if worker not in (None, SFT_V2_WORKER):
        raise ValueError(
            f"SFTv2 requires policy.worker_extension_cls_fqn={SFT_V2_WORKER}, got {worker}."
        )

    # deferred checkpoint finalization
    if config.sft.defer_async_checkpoint_finalize and not (
        checkpoint and checkpoint.get("async_save")
    ):
        raise ValueError(
            "sft.defer_async_checkpoint_finalize requires "
            "policy.megatron_cfg.checkpoint.async_save=true."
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
    """Check configuration prerequisites and conflicts for SingleController."""
    # dispatch checks
    _check_opd(config)


def check_xtoken_off_policy_distillation(config: XTokenMasterConfig) -> None:
    """Check configuration prerequisites and conflicts for XToken off-policy distillation."""
    # resolve config
    policy = config.policy
    automodel = policy.get("automodel_cfg")
    automodel_enabled = is_automodel_enabled(automodel)
    student_div = policy["make_sequence_length_divisible_by"]

    # student context parallelism
    if automodel_enabled:
        student_cp = automodel["context_parallel_size"]
        if student_div % student_cp != 0:
            raise ValueError(
                f"policy.make_sequence_length_divisible_by ({student_div}) must be a "
                f"multiple of policy.automodel_cfg.context_parallel_size ({student_cp})."
            )

    # teacher context parallelism
    for index, teacher in enumerate(config.teachers):
        # resolve config
        teacher_automodel = getattr(teacher, "automodel_cfg", None)
        teacher_automodel_enabled = is_automodel_enabled(teacher_automodel)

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
