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

from typing import TYPE_CHECKING, Any, Iterator, TypeIs, cast

from pydantic import BaseModel

from nemo_rl.config.interfaces import EntryPoint
from nemo_rl.data.energon.config import EnergonSourceConfig
from nemo_rl.models.policy.draft_config import coerce_draft_config

if TYPE_CHECKING:
    from nemo_rl.algorithms.grpo import GRPOConfig
    from nemo_rl.algorithms.loss.loss_functions import ClippedPGLossConfig
    from nemo_rl.algorithms.ppo import PPOConfig
    from nemo_rl.data import DataConfig
    from nemo_rl.models.generation.interfaces import GenerationConfig
    from nemo_rl.models.policy import (
        AutomodelConfig,
        AutomodelConfigDisabled,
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


# =============================================================================
# Derived config values
# =============================================================================


def get_energon_train_source(data: DataConfig) -> EnergonSourceConfig:
    """Read the training split as an Energon source."""
    return EnergonSourceConfig.model_validate(data["train"])


def get_packed_sft_dataset_counts(data: DataConfig) -> tuple[int, int]:
    """Count direct Megatron packed datasets in the train and validation splits."""
    data_default = data.get("default")
    default_name = data_default.get("dataset_name") if data_default else None
    default_split_size = (
        data_default.get("split_validation_size", 0) if data_default else 0
    )
    train_count = validation_count = 0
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
                train_count += 1
                # A training dataset can also register a validation processor.
                if dataset.get("split_validation_size", default_split_size) > 0:
                    validation_count += 1
            else:
                validation_count += 1
    return train_count, validation_count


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


def iter_teacher_models(
    models: dict[str, str], *, deduplicate: bool
) -> Iterator[tuple[str, str]]:
    """Yield the alias and checkpoint of each teacher that needs a placement group."""
    seen = set()
    for alias, model in models.items():
        if deduplicate and model in seen:
            continue
        seen.add(model)
        yield alias, model


def get_inference_resources(
    generation: GenerationConfig, policy_nodes: int
) -> tuple[int, int]:
    """Return the validated node and GPU counts for non-colocated generation."""
    resources = generation["colocated"]["resources"]
    nodes = 1 if policy_nodes == 1 else resources["num_nodes"]
    return cast(tuple[int, int], (nodes, resources["gpus_per_node"]))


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


def skips_policy_logprob_pass(
    loss_fn: ClippedPGLossConfig, seq_logprob_error_threshold: float | None
) -> bool:
    """Return whether training can skip the separate policy logprob pass."""
    return loss_fn.force_on_policy_ratio and (
        seq_logprob_error_threshold is None or loss_fn.seq_logprob_error_in_loss
    )


def is_validation_enabled(algo: GRPOConfig | PPOConfig | None) -> bool:
    """Return whether validation runs at the start, periodically or at the end."""
    return algo is not None and (
        algo.val_period > 0 or algo.val_at_start or algo.val_at_end
    )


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
