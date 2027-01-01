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

from typing import TYPE_CHECKING, Any, Iterator, TypeGuard, TypeIs, cast

from pydantic import BaseModel

from nemo_rl.config.constants import SPECULATOR_TYPES
from nemo_rl.config.interfaces import EntryPoint

if TYPE_CHECKING:
    from nemo_rl.algorithms.grpo import GRPOConfig
    from nemo_rl.algorithms.loss.loss_functions import ClippedPGLossConfig
    from nemo_rl.algorithms.ppo import PPOConfig
    from nemo_rl.algorithms.single_controller_utils.config import (
        MasterConfig as SingleControllerMasterConfig,
    )
    from nemo_rl.data import DataConfig
    from nemo_rl.environments.reward_model_environment import (
        RewardModelEnvironmentConfig,
    )
    from nemo_rl.models.generation.interfaces import GenerationConfig
    from nemo_rl.models.policy import (
        AutomodelConfig,
        AutomodelConfigDisabled,
        Fp8Config,
        MegatronConfig,
        MegatronConfigDisabled,
        PolicyConfig,
    )
    from nemo_rl.models.policy.draft_config import DraftConfig


# =============================================================================
# Shortcuts for reading config sections across entrypoints
# =============================================================================


def get_data_config(config: BaseModel) -> DataConfig | None:
    """Read data settings from the top-level config."""
    data = getattr(config, "data", None)
    return cast("DataConfig", dict(data)) if isinstance(data, BaseModel) else data


def get_env_config(config: BaseModel) -> dict[str, Any] | None:
    """Read environment settings from the top-level config."""
    env = getattr(config, "env", None)
    return dict(env) if isinstance(env, BaseModel) else env


def get_policy_config(config: BaseModel) -> PolicyConfig | None:
    """Read the top-level policy block."""
    policy = getattr(config, "policy", None)
    return (
        cast("PolicyConfig", dict(policy)) if isinstance(policy, BaseModel) else policy
    )


def get_draft_config(policy: PolicyConfig) -> DraftConfig | None:
    """Read a validated draft or a raw draft mapping from an XToken teacher."""
    draft = policy.get("draft")
    if draft is None:
        return None

    # importing policy loads the vllm worker, which imports is_lora_enabled from here
    from nemo_rl.models.policy.draft_config import coerce_draft_config

    return coerce_draft_config(draft)


def get_generation_config(config: BaseModel) -> GenerationConfig | None:
    """Read generation settings from the policy or the top-level config."""
    policy_config = get_policy_config(config)
    if policy_config is not None:
        return policy_config.get("generation")
    return getattr(config, "generation", None)


def get_policy_configs(
    config: BaseModel | dict[str, Any],
) -> Iterator[tuple[str, PolicyConfig]]:
    """Yields (dotted path, config) for every block that selects a training backend.

    The policy, the value model, the teachers and the reward-model environment. A check
    for any backend key can iterate these rather than re-deriving the locations.

    Distillation keeps its single teacher under "teacher", while the multi-teacher
    algorithms use a "teachers" list, so both spellings are visited.
    """
    if isinstance(config, BaseModel):
        config = dict(config)

    # policy, value model and single-teacher (distillation) blocks
    blocks = [
        (section, config.get(section)) for section in ("policy", "value", "teacher")
    ]

    # multi-teacher blocks
    teachers = config.get("teachers")
    if isinstance(teachers, (list, tuple)):
        blocks += [(f"teachers.{i}", t) for i, t in enumerate(teachers)]

    # reward-model environment block
    env = config.get("env")
    if isinstance(env, dict):
        blocks.append(("env.reward_model", env.get("reward_model")))

    for path, block in blocks:
        if isinstance(block, BaseModel):
            block = dict(block)
        if isinstance(block, dict):
            yield path, cast("PolicyConfig", block)


def get_algo_config(config: BaseModel) -> GRPOConfig | PPOConfig:
    """Return the active algorithm block for a GRPO or PPO run."""
    return config.ppo if is_ppo_run(config) else config.grpo


def get_reward_model_config(config: BaseModel) -> RewardModelEnvironmentConfig | None:
    """Read the reward model settings from the environment section."""
    env = get_env_config(config)
    return env.get("reward_model") if env else None


# =============================================================================
# Derived config values
# =============================================================================


def get_required_env_names(data: DataConfig) -> list[str]:
    """Return the distinct environment names referenced by the data config."""
    env_names = set()
    for key in ("train", "validation", "default"):
        configs = data.get(key)
        if not isinstance(configs, list):
            configs = [configs]
        for config in configs:
            if isinstance(config, dict) and "env_name" in config:
                env_names.add(config["env_name"])
    return list(env_names)


def get_reward_model_reservation(
    reward_model: RewardModelEnvironmentConfig | None, num_nodes: int
) -> tuple[int, int]:
    """Return whole nodes and shared-node GPUs reserved for the reward model.

    On a single node the reward model shares GPUs with the student. On a
    multi-node cluster it occupies whole nodes.
    """
    if reward_model is None:
        return 0, 0
    resources = reward_model["resources"]
    if num_nodes == 1:
        return 0, resources["gpus_per_node"]
    return resources["num_nodes"], 0


def get_inference_resources(generation: GenerationConfig) -> tuple[int, int]:
    """Return the validated node and GPU counts for non-colocated generation."""
    resources = generation["colocated"]["resources"]
    return resources.get("num_nodes") or 1, cast(int, resources["gpus_per_node"])


def get_grpo_batch_sizes(grpo: GRPOConfig, data: DataConfig) -> tuple[int, int]:
    """Return the prompt counts per step and per dataloader after scaling."""
    step_size = grpo.num_prompts_per_step
    loader_size = (
        data.get("num_prompts_per_dataloader", 0)
        if data.get("use_multiple_dataloader")
        else step_size
    )
    if grpo.use_dynamic_sampling:
        step_size = int(step_size * grpo.batch_multiplier)
        loader_size = int(loader_size * grpo.batch_multiplier)
    return step_size, loader_size


# =============================================================================
# Feature flags
# =============================================================================


def uses_reward_model(config: BaseModel, *, entrypoint: EntryPoint) -> bool:
    """Whether a dataset routes to a native reward model."""
    if entrypoint == EntryPoint.DISTILLATION:
        return False
    if entrypoint == EntryPoint.SINGLE_CONTROLLER:
        env = get_env_config(config)
        if env and env.get("should_use_nemo_gym"):
            return False
    data = get_data_config(config)
    return data is not None and "reward_model" in get_required_env_names(data)


def is_megatron_enabled(
    megatron: MegatronConfig | MegatronConfigDisabled | None,
) -> TypeIs[MegatronConfig]:
    """Return whether the Megatron training backend is enabled."""
    return megatron is not None and megatron["enabled"] is True


def is_automodel_enabled(
    automodel: AutomodelConfig | AutomodelConfigDisabled | None,
) -> TypeIs[AutomodelConfig]:
    """Return whether the Automodel training backend is enabled."""
    return automodel is not None and automodel["enabled"] is True


def is_hybridep_prepadding_enabled(megatron: MegatronConfig) -> bool:
    """Whether HybridEP pads packed inputs before the forward pass."""
    return megatron.get("moe_flex_dispatcher_backend") == "hybridep" and bool(
        megatron.get("moe_hybridep_prepad_packed_inputs")
    )


def skip_policy_logprob(
    loss_fn: ClippedPGLossConfig, algo: GRPOConfig | PPOConfig
) -> bool:
    """Return whether training can skip the separate policy logprob pass."""
    return loss_fn.force_on_policy_ratio and (
        algo.seq_logprob_error_threshold is None or loss_fn.seq_logprob_error_in_loss
    )


def skip_reference_logprob(
    loss_fn: ClippedPGLossConfig, algo: GRPOConfig | PPOConfig
) -> bool:
    """Return whether training can skip the reference logprob pass."""
    return (
        not (loss_fn.reference_policy_kl_penalty > 0)
        or algo.skip_reference_policy_logprobs_calculation
    )


def rollout_snapshots_enabled(config: BaseModel) -> bool:
    """Return whether periodic snapshots or turn recovery require rollout snapshots."""
    return (
        config.rollout_checkpointing.snapshot_attempt_interval_s is not None
        or config.rollout_recovery.turn_checkpointing_enabled
    )


def windowed_can_close_short(config: SingleControllerMasterConfig) -> bool:
    """Windowed evictions can leave a partial batch when the dataset runs out."""
    return (
        config.async_rl.sampler.name == "windowed"
        and config.grpo is not None
        and config.grpo.max_num_epochs is not None
    )


def is_validation_enabled(algo: GRPOConfig | PPOConfig) -> bool:
    """Return whether validation runs at the start, periodically or at the end."""
    return algo.val_period > 0 or algo.val_at_start or algo.val_at_end


def is_validation_sampling_overridden(generation: GenerationConfig) -> bool:
    """Return whether validation uses different sampling parameters from training."""
    return any(
        val_key in generation and generation.get(val_key) != generation.get(key)
        for val_key, key in (
            ("val_temperature", "temperature"),
            ("val_top_p", "top_p"),
            ("val_top_k", "top_k"),
        )
    )


def uses_async_rollouts(config: BaseModel, generation: GenerationConfig) -> bool:
    """Return whether generation uses async rollouts after setup."""
    env = get_env_config(config)
    if (
        env
        and env.get("should_use_nemo_gym")
        and generation["backend"] in ("vllm", "trtllm")
    ):
        return True
    backend = generation["backend"]
    if backend == "vllm":
        return bool(
            generation.get("dynamo")
            or (generation.get("vllm_cfg") or {}).get("async_engine")
        )
    if backend == "trtllm":
        return bool((generation.get("trtllm_cfg") or {}).get("async_engine"))
    if backend == "sglang":
        return bool(generation.get("use_async_rollouts"))
    return backend == "megatron"


def is_async_grpo_enabled(config: BaseModel, *, entrypoint: EntryPoint) -> bool:
    """Return whether the GRPO entrypoint runs asynchronous training."""
    if entrypoint != EntryPoint.GRPO:
        return False

    grpo = getattr(config, "grpo", None)
    async_grpo = getattr(grpo, "async_grpo", None)
    return async_grpo is not None and async_grpo.enabled


def is_async_ppo_enabled(config: BaseModel, *, entrypoint: EntryPoint) -> bool:
    """Return whether the PPO entrypoint runs asynchronous training."""
    if entrypoint != EntryPoint.PPO:
        return False

    ppo = getattr(config, "ppo", None)
    async_ppo = getattr(ppo, "async_ppo", None)
    return async_ppo is not None and async_ppo.enabled


def is_lora_enabled(policy: PolicyConfig) -> bool:
    """Return whether the training backend has LoRA enabled."""
    automodel = policy.get("automodel_cfg")
    megatron = policy.get("megatron_cfg")
    lora = automodel.get("lora_cfg") if is_automodel_enabled(automodel) else None
    peft = megatron.get("peft") if is_megatron_enabled(megatron) else None
    return bool((lora and lora["enabled"]) or (peft and peft["enabled"]))


def is_speculator_type(value: object) -> TypeGuard[str]:
    """Return whether the value names a supported draft speculator."""
    return value in SPECULATOR_TYPES


def is_blockwise_fp8_param_storage(fp8: Fp8Config | None) -> bool:
    """Return whether training stores blockwise FP8 weights for physical FP8 export."""
    return bool(
        fp8 and fp8.get("fp8_param", False) and fp8.get("fp8_recipe") == "blockwise"
    )


def is_ppo_run(config: BaseModel) -> bool:
    """Return whether the run has a PPO block."""
    return getattr(config, "ppo", None) is not None


def is_vllm_checkpoint_engine_transport(transport: object) -> bool:
    """Recognize NIXL and custom module:class checkpoint engines."""
    return isinstance(transport, str) and (transport == "nixl" or ":" in transport)


# Mirror the pinned EngineArgs defaults without importing vLLM on the driver.
VLLM_RESHARD_CP_KEYS = ("decode_context_parallel_size", "prefill_context_parallel_size")


def unsupported_vllm_reshard_cp_sizes(
    generation: GenerationConfig,
) -> Iterator[tuple[str, int]]:
    """Yield non-unit vLLM context parallel sizes unsupported by nccl_reshard."""
    for section in ("vllm_cfg", "vllm_kwargs"):
        options = generation.get(section) or {}
        for key in VLLM_RESHARD_CP_KEYS:
            size = options.get(key)
            if size is not None and size != 1:
                yield f"policy.generation.{section}.{key}", size
