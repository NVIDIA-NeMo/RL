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
"""Rejects config the code no longer accepts, pointing at the migration to apply."""

from typing import Any

from nemo_rl.config.constants import LEGACY_VLLM_FP32_LM_HEAD_ENV_VAR
from nemo_rl.config.utils import get_policy_configs


def reject_outdated_automodel_block(config: dict[str, Any]) -> None:
    """Fail when a config still uses the old name or the removed _v2 key for the Automodel block.

    Blocks that select Megatron are skipped because the run reads neither key.
    The entrypoint checks that exactly one training backend is enabled.

    Args:
        config: The config as the user wrote it, resolved to plain dicts.
    """
    for path, policy_config in get_policy_configs(config):
        megatron_cfg = policy_config.get("megatron_cfg")
        if isinstance(megatron_cfg, dict) and megatron_cfg.get("enabled"):
            continue

        if "dtensor_cfg" in policy_config:
            raise ValueError(
                f"{path}.dtensor_cfg has been renamed to {path}.automodel_cfg. The "
                f"contents are unchanged, only the key. Automodel is the old "
                f"dtensor_cfg with _v2=true, which is the only mode left."
            )

        automodel_cfg = policy_config.get("automodel_cfg")
        if isinstance(automodel_cfg, dict) and "_v2" in automodel_cfg:
            raise ValueError(
                f"{path}.automodel_cfg._v2 has been removed. DTensor v1 (_v2=false) is "
                f"gone and Automodel is what _v2=true selected, so delete the key."
            )


def reject_outdated_use_custom_fsdp(config: dict[str, Any]) -> None:
    """Fail when a Megatron DDP block still names the Megatron-FSDP switch use_custom_fsdp.

    Args:
        config: The config as the user wrote it, resolved to plain dicts.
    """
    for path, policy_config in get_policy_configs(config):
        megatron_cfg = policy_config.get("megatron_cfg")
        if not isinstance(megatron_cfg, dict):
            continue
        ddp_config = megatron_cfg.get("distributed_data_parallel_config")
        if isinstance(ddp_config, dict) and "use_custom_fsdp" in ddp_config:
            raise ValueError(
                f"{path}.megatron_cfg.distributed_data_parallel_config.use_custom_fsdp "
                "has been renamed to use_megatron_fsdp, the name Megatron-Core uses. "
                "Rename the key. use_custom_fsdp was never passed to Megatron, so "
                "use_megatron_fsdp: true is what turns Megatron-FSDP on."
            )


def reject_outdated_teacher_projection_matrix_path(config: dict[str, Any]) -> None:
    """Fail when an x-token teacher's projection path is outside its aligner block.

    Args:
        config: The config as the user wrote it, resolved to plain dicts.
    """
    for path, teacher_config in get_policy_configs(config):
        if path.startswith("teachers.") and "projection_matrix_path" in teacher_config:
            raise ValueError(
                f"{path}.projection_matrix_path is no longer supported; "
                f"move it to {path}.aligner.projection_matrix_path."
            )


def reject_outdated_dataset_config(config: dict[str, Any]) -> None:
    """Fail when data still uses the flat pre-train/validation layout.

    Args:
        config: The config as the user wrote it, resolved to plain dicts.
    """
    data = config.get("data")
    if isinstance(data, dict) and "train" not in data:
        raise ValueError(
            "data has no train section. The dataset config structure changed: datasets "
            "now live under data.train and data.validation. See the dataset section of "
            "your algorithm's guide (https://github.com/NVIDIA-NeMo/RL/blob/main/docs/guides/grpo.md#dataset, "
            "https://github.com/NVIDIA-NeMo/RL/blob/main/docs/guides/sft.md#datasets, "
            "https://github.com/NVIDIA-NeMo/RL/blob/main/docs/guides/dpo.md#datasets) and "
            "the migration guides in https://github.com/NVIDIA-NeMo/RL/pull/1649 "
            "(response datasets) and https://github.com/NVIDIA-NeMo/RL/pull/1763 "
            "(preference datasets)."
        )


_AUTOMODEL_ONLY_CHECKPOINT_FIELDS = frozenset(
    {
        "model_save_format",
        "save_consolidated",
        "single_rank_consolidation",
        "consolidation_timeout_minutes",
        "model_cache_dir",
        "model_repo_id",
        "is_peft",
        "peft_config",
        "is_async",
    }
)


def reject_outdated_checkpoint_fields(config: dict[str, Any]) -> None:
    """Reject Automodel options removed from top-level checkpointing."""
    checkpointing = config.get("checkpointing")
    if not isinstance(checkpointing, dict):
        return
    fields = sorted(_AUTOMODEL_ONLY_CHECKPOINT_FIELDS.intersection(checkpointing))
    if fields:
        raise ValueError(
            f"Remove Automodel-only fields from checkpointing: {', '.join(fields)}. "
            "Configure model_save_format, save_consolidated, single_rank_consolidation "
            "and consolidation_timeout_minutes under policy.automodel_cfg "
            "(and value.automodel_cfg for value models). The remaining fields "
            "are managed internally."
        )


def reject_outdated_metric_name_format(config: dict[str, Any]) -> None:
    """Fail when checkpointing.metric_name still uses the bare-name format.

    Args:
        config: The config as the user wrote it, resolved to plain dicts.
    """
    checkpointing = config.get("checkpointing")
    if not isinstance(checkpointing, dict):
        return

    metric_name = checkpointing.get("metric_name")
    if metric_name is None or metric_name.startswith(("train:", "val:")):
        return

    raise ValueError(
        f"checkpointing.metric_name={metric_name!r} must start with 'train:' or 'val:', "
        f"followed by the name in the matching metrics dictionary. The bare-name format "
        f"is gone, and the name after the prefix depends on the algorithm: SFT "
        f"'val:val_loss', DPO/RM 'val:validation-<dataset>_loss' (default "
        f"'val:validation-default_loss'), GRPO/PPO/distillation 'val:accuracy'."
    )


def reject_outdated_mcore_generation_keys(config: dict[str, Any]) -> None:
    """Fail when a removed `policy.generation.mcore_generation_config` key is present.

    A config copied from an old exemplar usually carries several of these at once;
    they are reported in the order below, one per run.

    Args:
        config: The config as the user wrote it, resolved to plain dicts.
    """
    policy = config.get("policy")
    if not isinstance(policy, dict):
        return
    generation = policy.get("generation")
    if not isinstance(generation, dict):
        return
    mcore_generation = generation.get("mcore_generation_config")
    if not isinstance(mcore_generation, dict):
        return
    if mcore_generation.get("async_engine") is not None:
        raise ValueError(
            "policy.generation.mcore_generation_config.async_engine was removed. "
            "Megatron Inference always uses the async engine. Delete the key."
        )
    removed = (
        (
            "offload_policy_before_refit",
            "was removed. Set policy.offload_policy_before_refit instead.",
        ),
        (
            "buffer_guaranteed_fraction",
            "was removed: Megatron-Core replaced it with paused_buffer_size_gb and "
            "NeMo-RL stopped forwarding it in PR #1902. Delete the key; buffer_size_gb "
            "alone sizes the KV pool.",
        ),
        (
            "unified_memory_level",
            "was removed: NeMo-RL stopped forwarding it to Megatron-Core in PR #2355, "
            "so it had no effect. Delete the key; kv_cache_management_mode controls KV "
            "cache placement across suspend/resume.",
        ),
    )
    for key, message in removed:
        if key in mcore_generation:
            raise ValueError(
                f"policy.generation.mcore_generation_config.{key} {message}"
            )


def reject_outdated_real_quant_ignore(config: dict[str, Any]) -> None:
    """Fail when generation still contains the removed real-quant ignore list.

    Args:
        config: The config as the user wrote it, resolved to plain dicts.
    """
    policy = config.get("policy")
    if not isinstance(policy, dict):
        return
    generation = policy.get("generation")
    if isinstance(generation, dict) and "real_quant_ignore" in generation:
        raise ValueError(
            "policy.generation.real_quant_ignore was removed. Move quantization "
            "exclusions into the ModelOpt recipe referenced by policy.quant_cfg."
        )


def _dynamo_frontend_args(config: dict[str, Any]) -> dict[str, Any]:
    """``policy.generation.dynamo_cfg.frontend_args``, or ``{}`` when absent."""
    node: Any = config
    for key in ("policy", "generation", "dynamo_cfg", "frontend_args"):
        if not isinstance(node, dict):
            return {}
        node = node.get(key)
    return node if isinstance(node, dict) else {}


def reject_outdated_dynamo_router_reset_states(config: dict[str, Any]) -> None:
    """Fail when the Dynamo frontend's removed router-reset-states key is present.

    Args:
        config: The config as the user wrote it, resolved to plain dicts.
    """
    if "router_reset_states" in _dynamo_frontend_args(config):
        raise ValueError(
            "policy.generation.dynamo_cfg.frontend_args.router_reset_states was "
            "removed: Dynamo 1.4 dropped the frontend's --router-reset-states flag. "
            "Delete the key."
        )


def reject_outdated_dynamo_router_mode(config: dict[str, Any]) -> None:
    """Fail on the Dynamo router mode that Dynamo 1.7 removed.

    Args:
        config: The config as the user wrote it, resolved to plain dicts.
    """
    if _dynamo_frontend_args(config).get("router_mode") == "power-of-two":
        raise ValueError(
            "policy.generation.dynamo_cfg.frontend_args.router_mode='power-of-two' "
            "was removed: Dynamo 1.7 dropped the power-of-two router. Use "
            "'least-loaded', or 'kv' to route on cached prefixes."
        )


# Keys of the managed dynamo.vllm backend's dynamo_cfg with no counterpart now that
# Dynamo serves NeMo RL's own vLLM workers, and what replaces each.
_REMOVED_DYNAMO_CFG_KEYS = {
    "engine": "Dynamo always serves the vLLM backend's workers",
    "control_timeout_s": "refit and pause use the vLLM backend's own controls",
    "metrics_include_prefixes": "set vllm_cfg.enable_vllm_metrics_logger instead",
    "metrics_exclude_prefixes": "set vllm_cfg.enable_vllm_metrics_logger instead",
    "worker_args": (
        "NeMo RL's chat engine in the frontend renders and parses NeMo-Gym's calls "
        "with the native server's vllm_cfg.http_server_serving_chat_kwargs and "
        "parser plugins, and engines are configured through vllm_cfg and "
        "vllm_kwargs"
    ),
}
_REMOVED_DYNAMO_FRONTEND_KEYS = (
    "tokenizer",
    "tokenizer_cache",
    "tokenizer_cache_bytes",
)


def reject_outdated_dynamo_backend(config: dict[str, Any]) -> None:
    """Fail on the removed ``backend: dynamo`` and its dynamo_cfg keys.

    Dynamo now serves NeMo RL's own vLLM workers: ``backend: vllm`` plus
    ``dynamo: true``. One migration, so the backend is reported first and the
    dynamo_cfg keys that no longer exist with it.

    Args:
        config: The config as the user wrote it, resolved to plain dicts.
    """
    policy = config.get("policy")
    if not isinstance(policy, dict):
        return
    generation = policy.get("generation")
    if not isinstance(generation, dict):
        return
    problems = []
    if generation.get("backend") == "dynamo":
        problems.append(
            "policy.generation.backend='dynamo' was removed: Dynamo now serves NeMo "
            "RL's own vLLM workers. Set policy.generation.backend=vllm and "
            "policy.generation.dynamo=true; vllm_cfg and vllm_kwargs keep their "
            "meaning."
        )
    dynamo_cfg = generation.get("dynamo_cfg")
    if isinstance(dynamo_cfg, dict):
        for key, replacement in _REMOVED_DYNAMO_CFG_KEYS.items():
            if key in dynamo_cfg:
                problems.append(
                    f"policy.generation.dynamo_cfg.{key} was removed: {replacement}."
                )
        frontend_args = dynamo_cfg.get("frontend_args")
        if isinstance(frontend_args, dict):
            for key in _REMOVED_DYNAMO_FRONTEND_KEYS:
                if key in frontend_args:
                    problems.append(
                        f"policy.generation.dynamo_cfg.frontend_args.{key} was "
                        "removed: NeMo RL never uses the frontend's tokenizer: "
                        "rollouts send token IDs, and NeMo-Gym's chat calls are "
                        "rendered by NeMo RL's own chat engine."
                    )
    if problems:
        raise ValueError(" ".join(problems))


# Removed token_capture key -> its key in the token_capture.forest block.
_MOVED_FOREST_KEYS = {
    "context_compaction": "enabled",
    "forest_training": "enabled",
    "selection_policy": "selection_policy",
}


def reject_outdated_forest_keys(config: dict[str, Any]) -> None:
    """Reject Forest keys that moved into the token_capture.forest block."""
    capture = config.get("token_capture")
    if not isinstance(capture, dict):
        return
    moved = [key for key in _MOVED_FOREST_KEYS if key in capture]
    if moved:
        renames = ", ".join(
            f"token_capture.{key} -> token_capture.forest.{_MOVED_FOREST_KEYS[key]}"
            for key in moved
        )
        raise ValueError(
            f"Forest keys moved into the token_capture.forest block: {renames}. "
            "Move each key, keeping its value."
        )


# Removed rollout_recovery key -> the key that replaced it.
_RENAMED_ROLLOUT_RECOVERY_KEYS = {
    "default_granularity": "target_level",
    "task_granularity_overrides": "task_source_target_level_overrides",
    "task_source_granularity_overrides": "task_source_target_level_overrides",
    "agent_granularity_overrides": "agent_target_level_overrides",
}


def reject_outdated_rollout_recovery_granularity(config: dict[str, Any]) -> None:
    """Fail when rollout_recovery still uses the *_granularity keys.

    Args:
        config: The config as the user wrote it, resolved to plain dicts.
    """
    rollout_recovery = config.get("rollout_recovery")
    if not isinstance(rollout_recovery, dict):
        return

    removed = sorted(_RENAMED_ROLLOUT_RECOVERY_KEYS.keys() & rollout_recovery.keys())
    if not removed:
        return

    renames = ", ".join(
        f"rollout_recovery.{key} -> rollout_recovery.{_RENAMED_ROLLOUT_RECOVERY_KEYS[key]}"
        for key in removed
    )
    message = (
        f"rollout_recovery no longer accepts {removed!r}. Rename them ({renames}); "
        f"the values ('sibling', 'prompt_group') are unchanged."
    )
    if "task_granularity_overrides" in removed:
        message += (
            " task_granularity_overrides was keyed by task name; its replacement is "
            "keyed by extra_env_info.task_source."
        )
    raise ValueError(message)


def reject_outdated_token_level_loss(config: dict[str, Any]) -> None:
    """Reject the removed loss selector and explain how to preserve its reduction."""
    loss_config = config.get("loss_fn")
    if isinstance(loss_config, dict) and "token_level_loss" in loss_config:
        raise ValueError(
            "loss_fn.token_level_loss was removed. Set loss_fn.normalization="
            "global_token_mean for true or sequence_mean for false, and remove "
            "token_level_loss. If its value is null, just remove the key."
        )


def reject_outdated_gdpo_reward_weights(config: dict[str, Any]) -> None:
    """Fail when grpo.adv_estimator.reward_weights uses the removed list form.

    Args:
        config: The config as the user wrote it, resolved to plain dicts.
    """
    grpo = config.get("grpo")
    if not isinstance(grpo, dict):
        return
    adv_estimator = grpo.get("adv_estimator")
    if not isinstance(adv_estimator, dict):
        return
    if isinstance(adv_estimator.get("reward_weights"), list):
        raise ValueError(
            "grpo.adv_estimator.reward_weights no longer accepts a list. "
            "Pass a {name: weight} mapping keyed by component name without the "
            "'reward/' prefix (e.g. {correctness: 1.0, format: 0.5}), or omit it "
            "for equal weights."
        )


def reject_outdated_checkpoint_engine(config: dict[str, Any]) -> None:
    """Reject the former checkpoint-engine block before schema validation."""
    policy = config.get("policy")
    if not isinstance(policy, dict):
        return
    generation = policy.get("generation")
    if not isinstance(generation, dict):
        return
    if generation.get("checkpoint_engine") is not None:
        raise ValueError(
            "policy.generation.checkpoint_engine was replaced by "
            "policy.generation.refit_transport='nixl' and policy.generation.refit_cfg.nixl."
        )


def reject_outdated_vllm_fp32_lm_head(config: dict[str, Any]) -> None:
    """Reject the old vLLM environment override before schema validation."""
    policy = config.get("policy")
    if not isinstance(policy, dict):
        return
    generation = policy.get("generation")
    if not isinstance(generation, dict):
        return
    vllm = generation.get("vllm_cfg")
    if not isinstance(vllm, dict):
        return
    env_vars = vllm.get("env_vars")
    if isinstance(env_vars, dict) and LEGACY_VLLM_FP32_LM_HEAD_ENV_VAR in env_vars:
        raise ValueError(
            f"policy.generation.vllm_cfg.env_vars.{LEGACY_VLLM_FP32_LM_HEAD_ENV_VAR} is no longer read. "
            "Set policy.generation.vllm_cfg.fp32_lm_head instead."
        )


def reject_outdated_async_rl_blocks(config: dict[str, Any]) -> None:
    """Reject renamed watchdog, fleet health and router blocks."""
    async_rl = config.get("async_rl")
    if not isinstance(async_rl, dict):
        return

    renamed = {
        "watchdog": "stall_watchdog",
        "fleet_health": "generation_fleet_health",
        "policy_router": "generation_router",
    }
    stale = [
        f"  async_rl.{old} -> async_rl.{new}"
        for old, new in renamed.items()
        if async_rl.get(old) is not None
    ]
    if stale:
        raise ValueError("async_rl blocks have been renamed:\n" + "\n".join(stale))


def reject_outdated_rollout_timeouts(config: dict[str, Any]) -> None:
    """Reject rollout timeouts that moved under rollout_failure."""
    async_rl = config.get("async_rl")
    if not isinstance(async_rl, dict):
        return

    moved = {
        "rollout_timeout_s": "nemo_gym.rollout_timeout_s",
        "generation_timeout_s": "native.generation_timeout_s",
        "env_timeout_s": "native.env_timeout_s",
    }
    stale = [
        f"  async_rl.{old} -> async_rl.rollout_failure.{new}"
        for old, new in moved.items()
        if async_rl.get(old) is not None
    ]
    if stale:
        raise ValueError("async_rl timeout keys have moved:\n" + "\n".join(stale))


def reject_outdated_rollout_failure_keys(config: dict[str, Any]) -> None:
    """Reject renamed rollout failure settings."""
    async_rl = config.get("async_rl")
    if not isinstance(async_rl, dict):
        return
    failure = async_rl.get("rollout_failure")
    if not isinstance(failure, dict):
        return

    renamed = {
        "max_attempts_per_prompt": "max_infra_attempts_per_prompt",
        "on_data_exhausted": "max_skipped_prompts (0 = the old 'fail_fast')",
        "max_gym_row_attempts": "nemo_gym.max_row_attempts",
    }
    stale = [
        f"  async_rl.rollout_failure.{old} -> async_rl.rollout_failure.{new}"
        for old, new in renamed.items()
        if failure.get(old) is not None
    ]
    if stale:
        raise ValueError(
            "async_rl.rollout_failure keys have been renamed:\n" + "\n".join(stale)
        )


def check_outdated_config(config: dict[str, Any]) -> None:
    """Reject outdated settings in training YAML files and explain how to migrate.

    validate_config runs this check only for training YAML files, before schema
    validation can report a missing key without explaining the migration. Add a
    check when a previously supported key is removed or its accepted shape changes.
    Spellings or shapes introduced and replaced within the same unmerged PR need no check.

    Args:
        config: The config as the user wrote it, resolved by OmegaConf.to_container.
    """
    reject_outdated_automodel_block(config)
    reject_outdated_use_custom_fsdp(config)
    reject_outdated_teacher_projection_matrix_path(config)
    reject_outdated_dataset_config(config)
    reject_outdated_checkpoint_fields(config)
    reject_outdated_metric_name_format(config)
    reject_outdated_mcore_generation_keys(config)
    reject_outdated_real_quant_ignore(config)
    reject_outdated_dynamo_router_reset_states(config)
    reject_outdated_dynamo_router_mode(config)
    reject_outdated_dynamo_backend(config)
    reject_outdated_forest_keys(config)
    reject_outdated_rollout_recovery_granularity(config)
    reject_outdated_gdpo_reward_weights(config)
    reject_outdated_token_level_loss(config)
    reject_outdated_checkpoint_engine(config)
    reject_outdated_vllm_fp32_lm_head(config)
    reject_outdated_async_rl_blocks(config)
    reject_outdated_rollout_timeouts(config)
    reject_outdated_rollout_failure_keys(config)
