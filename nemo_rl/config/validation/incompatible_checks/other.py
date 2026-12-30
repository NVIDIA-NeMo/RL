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

from typing import TYPE_CHECKING, cast

from pydantic import BaseModel

from nemo_rl.algorithms.metric_utils import (
    VALIDATION_ACCURACY_KEY,
    VALIDATION_AVG_LENGTH_KEY,
    VALIDATION_NUM_SAMPLES_KEY,
    VALIDATION_PASS_K_KEY,
)
from nemo_rl.config.interfaces import EntryPoint
from nemo_rl.config.utils import (
    get_algo_config,
    get_data_config,
    get_env_config,
    get_grpo_batch_sizes,
    get_policy_config,
    is_megatron_enabled,
    is_ppo_run,
    is_validation_enabled,
    rollout_snapshots_enabled,
)
from nemo_rl.experience.rollout_recovery import RecoveryTargetLevel

if TYPE_CHECKING:
    from nemo_rl.algorithms.single_controller_utils.config import (
        MasterConfig as SingleControllerMasterConfig,
    )


def check_single_controller_checkpoint_dir(
    config: SingleControllerMasterConfig,
) -> None:
    """Guard automatic checkpoint discovery even when the trainer does not save."""
    if not str(config.checkpointing.checkpoint_dir).strip():
        raise ValueError(
            "SingleController requires a nonempty checkpointing.checkpoint_dir "
            "even when saving is disabled. Use an empty directory for a fresh run."
        )


def _check_checkpointing(config: BaseModel, *, entrypoint: EntryPoint) -> None:
    # deferred checkpoint finalization
    if entrypoint == EntryPoint.SFT_V2 and config.sft.defer_async_checkpoint_finalize:
        # resolve config
        policy = get_policy_config(config)
        megatron = policy.get("megatron_cfg") if policy else None
        checkpoint = (
            megatron.get("checkpoint") if is_megatron_enabled(megatron) else None
        )

        # async save
        if not checkpoint or not checkpoint.get("async_save"):
            raise ValueError(
                "sft.defer_async_checkpoint_finalize requires "
                "policy.megatron_cfg.checkpoint.async_save=true."
            )

    # single controller checkpointing
    if entrypoint == EntryPoint.SINGLE_CONTROLLER:
        # resolve config
        config = cast("SingleControllerMasterConfig", config)
        rollout = config.rollout_checkpointing
        recovery = config.rollout_recovery

        check_single_controller_checkpoint_dir(config)

        # checkpoint fingerprint exclusions
        invalid = [
            path
            for path in rollout.extra_fingerprint_excluded_paths
            if not path
            or path != path.strip()
            or any(not segment for segment in path.split("."))
            or path in {"*", "**"}
        ]
        if invalid:
            raise ValueError(
                "rollout_checkpointing.extra_fingerprint_excluded_paths must contain non-empty "
                f"dotpaths and cannot exclude the whole config, got {invalid}."
            )

        # deferred checkpoint finalization
        if config.async_rl.defer_async_checkpoint_finalize:
            megatron = config.policy.get("megatron_cfg")
            checkpoint = (
                megatron.get("checkpoint") if is_megatron_enabled(megatron) else None
            )
            if not checkpoint or not checkpoint.get("async_save"):
                raise ValueError(
                    "async_rl.defer_async_checkpoint_finalize requires the Megatron "
                    "policy backend with policy.megatron_cfg.checkpoint.async_save=true."
                )

            # rollout snapshots need the trainer checkpoint before the next step
            if rollout.snapshot_attempt_interval_s is not None or (
                recovery.turn_checkpointing_enabled
                and rollout.snapshot_on_trainer_checkpoint
            ):
                raise ValueError(
                    "async_rl.defer_async_checkpoint_finalize cannot be combined with "
                    "rollout_checkpointing.snapshot_attempt_interval_s or, with turn or "
                    "prefix recovery, rollout_checkpointing.snapshot_on_trainer_checkpoint."
                )

        # checkpoint ranking
        checkpointing = config.checkpointing
        rank_metric = checkpointing.metric_name if checkpointing.enabled else None
        if rank_metric is not None and not (
            rank_metric.startswith(("train:", "val:")) and rank_metric.split(":", 1)[1]
        ):
            raise ValueError(
                "checkpointing.metric_name requires train:<name> or val:<name>"
            )

        # validation checkpoint ranking
        val_rank_metric = (
            rank_metric.removeprefix("val:")
            if rank_metric and rank_metric.startswith("val:")
            else None
        )
        algo = get_algo_config(config)
        validation_enabled = is_validation_enabled(algo)

        # early stopping
        grpo = config.grpo
        stop_metric = grpo.stop_at_validation_metric if grpo is not None else None
        if grpo is not None and (stop_metric is None) != (
            grpo.stop_at_validation_threshold is None
        ):
            raise ValueError(
                "Set both stop_at_validation_metric and stop_at_validation_threshold"
            )

        # validation schedule
        if not validation_enabled and (
            val_rank_metric is not None or stop_metric is not None
        ):
            raise ValueError(
                "Validation checkpoint ranking and early stopping require validation to be enabled"
            )
        if val_rank_metric is not None and not (algo.val_period > 0 or algo.val_at_end):
            raise ValueError(
                "Validation checkpoint ranking requires periodic or final validation"
            )

        # available validation metrics
        if validation_enabled and grpo is not None:
            env = get_env_config(config)
            allowed_metrics = {VALIDATION_ACCURACY_KEY, VALIDATION_NUM_SAMPLES_KEY}
            if not (env and env.get("should_use_nemo_gym")):
                allowed_metrics.add(VALIDATION_AVG_LENGTH_KEY)
            if grpo.val_num_generations_per_prompt > 1:
                allowed_metrics.add(VALIDATION_PASS_K_KEY)
            for metric in (val_rank_metric, stop_metric):
                if metric is not None and metric not in allowed_metrics:
                    raise ValueError(
                        f"Validation metric {metric!r} requires one of {sorted(allowed_metrics)}"
                    )


def _check_data(config: BaseModel, *, entrypoint: EntryPoint) -> None:
    data = get_data_config(config)
    if data is None:
        return

    # resolve config
    backend = data.get("backend")
    energon = data.get("energon")
    multiple_dataloaders = data.get("use_multiple_dataloader")

    # legacy grpo multiple dataloaders
    if entrypoint == EntryPoint.GRPO and multiple_dataloaders:
        step_size, loader_size = get_grpo_batch_sizes(config.grpo, data)
        if loader_size <= 0 or step_size % loader_size:
            raise ValueError(
                "grpo.num_prompts_per_step must be a multiple of a positive "
                "data.num_prompts_per_dataloader after applying batch_multiplier, "
                f"got {step_size} and {loader_size}."
            )

    # single controller multiple dataloaders
    if entrypoint == EntryPoint.SINGLE_CONTROLLER and multiple_dataloaders:
        # resolve config
        algo = get_algo_config(config)
        prompts_per_source = data.get("num_prompts_per_dataloader")
        custom_dataloader = data.get("custom_dataloader")
        train = data["train"]

        # prompts per source
        if (
            prompts_per_source is None
            or prompts_per_source <= 0
            or algo.num_prompts_per_step % prompts_per_source
        ):
            raise ValueError(
                "SingleController multiple dataloaders require a positive "
                "data.num_prompts_per_dataloader that divides num_prompts_per_step."
            )

        # custom dataloader
        if not custom_dataloader:
            raise ValueError(
                "SingleController multiple dataloaders require data.custom_dataloader."
            )

        # task sources
        if not isinstance(train, list) or len(train) < 2:
            raise ValueError(
                "SingleController multiple dataloaders require data.train to list "
                "exactly two task sources."
            )

        # example dataloader batch size
        if (
            custom_dataloader
            == "examples.custom_dataloader.custom_dataloader.example_custom_dataloader"
            and algo.num_prompts_per_step != len(train) * prompts_per_source
        ):
            raise ValueError(
                "example_custom_dataloader takes one batch from each task. Set "
                "grpo.num_prompts_per_step to twice data.num_prompts_per_dataloader."
            )

    # energon
    if backend == "energon":
        # energon loader
        if energon is None:
            raise ValueError("data.backend=energon requires a data.energon block.")

        # training shuffle
        if not data["shuffle"]:
            raise ValueError("Energon training requires shuffle=true.")

        # component selection
        encoder = energon.task_encoder
        cookers = energon.cookers
        for label, component in [
            ("Task encoder", encoder),
            *(("Cooker", cooker) for cooker in cookers),
        ]:
            if component.name is not None:
                if (
                    component.python_file is not None
                    or component.object_name is not None
                ):
                    raise ValueError(
                        f"{label} must use either name or python_file and object_name."
                    )
            elif not component.python_file or not component.object_name:
                raise ValueError(
                    f"File-backed {label.lower()}s require python_file and object_name."
                )

        # task encoder options
        if encoder.name == "generic_sft" and encoder.options:
            raise ValueError("Task encoder 'generic_sft' has no configurable options.")

        # cooker selection
        filters = [cooker.has_subflavors for cooker in cookers]
        if filters.count(None) > 1:
            raise ValueError("At most one Energon cooker can omit has_subflavors.")
        if None in filters[:-1]:
            raise ValueError("An Energon fallback cooker must be the final cooker.")
        if any(current in filters[:index] for index, current in enumerate(filters)):
            raise ValueError("Energon cooker has_subflavors filters must be unique.")


def _check_data_plane(config: BaseModel, *, entrypoint: EntryPoint) -> None:
    if entrypoint != EntryPoint.SINGLE_CONTROLLER:
        return

    # resolve config
    config = cast("SingleControllerMasterConfig", config)
    data_plane = config.data_plane
    recovery = config.rollout_recovery

    # rollout storage
    if not data_plane or not data_plane.get("enabled"):
        raise ValueError("SingleController requires data_plane.enabled=True.")

    # prefix writers
    if recovery.prefix_writers > 1 and not (
        recovery.generation_prefix_cuts_enabled
        and data_plane["impl"] == "transfer_queue"
    ):
        raise ValueError(
            "rollout_recovery.prefix_writers > 1 applies only to "
            "rollout_recovery.target_level='prefix' with "
            "data_plane.impl='transfer_queue'; elsewhere no writer actor runs. Got "
            f"prefix_writers={recovery.prefix_writers}, "
            f"target_level={recovery.target_level.value!r}, data_plane.impl={data_plane['impl']!r}"
        )

    # rollout snapshots
    if rollout_snapshots_enabled(config):
        if not config.checkpointing.enabled:
            raise ValueError(
                "rollout checkpointing requires checkpointing.enabled=true"
            )
        if not config.checkpointing.save_data_plane:
            raise ValueError(
                "rollout checkpointing requires checkpointing.save_data_plane=true"
            )
        if not recovery.turn_checkpointing_enabled and not config.token_capture.enabled:
            raise ValueError(
                "rollout checkpointing currently requires token_capture.enabled=true"
            )


def _check_nemogym(config: BaseModel, *, entrypoint: EntryPoint) -> None:
    env = get_env_config(config)
    if env is None:
        return

    if entrypoint not in (
        EntryPoint.GRPO,
        EntryPoint.PPO,
        EntryPoint.DISTILLATION,
        EntryPoint.SINGLE_CONTROLLER,
    ):
        return

    # resolve config
    use_nemo_gym = bool(env.get("should_use_nemo_gym"))
    mask_sample_rules = env.get("mask_sample_rules")

    if use_nemo_gym:
        # resolve config
        if entrypoint == EntryPoint.SINGLE_CONTROLLER:
            section = "ppo" if is_ppo_run(config) else "grpo"
        else:
            section = entrypoint.value
        algo = getattr(config, section)

        # rollout turns
        if algo.max_rollout_turns != 1:
            raise ValueError(
                f"env.should_use_nemo_gym=true requires {section}.max_rollout_turns=1 "
                f"because NeMo-Gym manages turn limits. Got {algo.max_rollout_turns}."
            )
    else:
        # sample masking
        if mask_sample_rules:
            raise ValueError(
                "env.mask_sample_rules requires the NeMo-Gym rollout path "
                "(env.should_use_nemo_gym=true)."
            )


def _check_fault_tolerance(config: BaseModel, *, entrypoint: EntryPoint) -> None:
    if entrypoint != EntryPoint.SINGLE_CONTROLLER:
        return

    # resolve config
    config = cast("SingleControllerMasterConfig", config)
    failure = config.async_rl.rollout_failure
    watchdog = config.async_rl.stall_watchdog
    rollout_timeout_s = failure.nemo_gym.rollout_timeout_s
    recovery = config.rollout_recovery
    rollout = config.rollout_checkpointing
    token_capture = config.token_capture
    env = get_env_config(config)
    enable_nemo_gym = bool(env and env.get("should_use_nemo_gym"))

    # rollout retry backoff
    if failure.max_backoff_s < failure.backoff_base_s:
        raise ValueError(
            f"async_rl.rollout_failure.max_backoff_s ({failure.max_backoff_s}) must be "
            f">= backoff_base_s ({failure.backoff_base_s})."
        )

    # dropped prompt replacement
    if failure.on_dropped_prompt == "replace":
        if failure.max_replacement_attempts < 1:
            raise ValueError(
                "async_rl.rollout_failure.on_dropped_prompt='replace' requires "
                f"max_replacement_attempts >= 1, got {failure.max_replacement_attempts}."
            )
        if failure.replacement_reserve_prompts < 1:
            raise ValueError(
                "async_rl.rollout_failure.on_dropped_prompt='replace' requires "
                f"replacement_reserve_prompts >= 1, got {failure.replacement_reserve_prompts}."
            )

    # watchdog interval
    if watchdog.stall_timeout_s <= watchdog.interval_s:
        raise ValueError(
            f"async_rl.stall_watchdog.stall_timeout_s ({watchdog.stall_timeout_s}) must be "
            f"> interval_s ({watchdog.interval_s})."
        )

    # watchdog and rollout deadlines
    for name, deadline in (
        ("nemo_gym.rollout_timeout_s", rollout_timeout_s),
        ("native.generation_timeout_s", failure.native.generation_timeout_s),
        ("native.env_timeout_s", failure.native.env_timeout_s),
    ):
        if deadline is not None and watchdog.stall_timeout_s <= deadline:
            raise ValueError(
                f"async_rl.stall_watchdog.stall_timeout_s ({watchdog.stall_timeout_s}) "
                f"must be > async_rl.rollout_failure.{name} ({deadline})."
            )

    # restart-only gym servers
    if (
        recovery.allow_restart_only_gym_servers
        and not recovery.target_level.requires_environment_checkpoint
    ):
        raise ValueError(
            "rollout_recovery.allow_restart_only_gym_servers applies only to "
            f"target_level='turn' or 'prefix', got {recovery.target_level.value}."
        )

    # recovery target overrides
    for name, overrides in (
        (
            "task_source_target_level_overrides",
            recovery.task_source_target_level_overrides,
        ),
        ("agent_target_level_overrides", recovery.agent_target_level_overrides),
    ):
        finer = sorted(
            key
            for key, level in overrides.items()
            if level.rank < recovery.target_level.rank
        )
        if finer:
            raise ValueError(
                f"rollout_recovery.{name} may only force a coarser recovery level than "
                f"target_level='{recovery.target_level.value}', got {finer}."
            )

    # inactive rollout path
    if env is not None:
        unused_name = "native" if enable_nemo_gym else "nemo_gym"
        unused_block = getattr(failure, unused_name)
        unused_defaults = type(unused_block)()
        populated = [
            f"  async_rl.rollout_failure.{unused_name}.{field}="
            f"{getattr(unused_block, field)!r}"
            for field in type(unused_block).model_fields
            if getattr(unused_block, field) != getattr(unused_defaults, field)
        ]
        if populated:
            active = "nemo_gym" if enable_nemo_gym else "native"
            raise ValueError(
                f"this run uses the {active} rollout path, so these "
                f"{unused_name}-only settings would be silently ignored:\n"
                + "\n".join(populated)
                + f"\nMove them under async_rl.rollout_failure.{active}, or remove them."
            )

    # recovery policies
    if (
        not token_capture.enabled
        and not recovery.turn_checkpointing_enabled
        and (
            recovery.target_level is not RecoveryTargetLevel.SIBLING
            or recovery.task_source_target_level_overrides
            or recovery.agent_target_level_overrides
        )
    ):
        raise ValueError(
            "non-default rollout_recovery policies require token_capture.enabled=true; "
            "without token capture, unfinished Gym siblings have no durable receipts to recover"
        )

    # turn and prefix recovery
    if recovery.turn_checkpointing_enabled:
        target = recovery.target_level.value
        if not enable_nemo_gym:
            raise ValueError(
                f"rollout_recovery.target_level={target!r} requires the NeMo-Gym "
                "rollout path (env.should_use_nemo_gym=true)"
            )
        if not token_capture.enabled:
            raise ValueError(
                f"rollout_recovery.target_level={target!r} requires token_capture.enabled=true"
            )

        # environment snapshots
        if (
            rollout.snapshot_attempt_interval_s is None
            and not rollout.snapshot_on_trainer_checkpoint
            and config.checkpointing.checkpoint_must_save_by is None
        ):
            raise ValueError(
                f"rollout_recovery.target_level={target!r} would never save environment state: "
                "set rollout_checkpointing.snapshot_on_trainer_checkpoint=true, "
                "rollout_checkpointing.snapshot_attempt_interval_s, or checkpointing.checkpoint_must_save_by"
            )
        if rollout.restore_mode != "latest":
            raise ValueError(
                f"rollout_recovery.target_level={target!r} requires rollout_checkpointing.restore_mode='latest'"
            )

        # watchdog deadline during gym prepare, commit and drain
        gym_park_s = (
            recovery.gym_prepare_timeout_s + 2 * token_capture.control_timeout_s
        )
        stall_s = watchdog.stall_timeout_s
        if stall_s <= gym_park_s:
            raise ValueError(
                f"async_rl.stall_watchdog.stall_timeout_s ({stall_s}) must be > "
                "rollout_recovery.gym_prepare_timeout_s + 2 * "
                f"token_capture.control_timeout_s ({gym_park_s}); a turn snapshot "
                "can hold rollout dispatch that long."
            )


def _check_logger(config: BaseModel, *, entrypoint: EntryPoint) -> None:
    if entrypoint == EntryPoint.EVAL:
        return

    # resolve config
    logger = getattr(config, "logger", None)
    if logger is None:
        return

    # enabled backends
    for name, enabled, block in (
        ("wandb", logger.wandb_enabled, logger.wandb),
        ("swanlab", logger.swanlab_enabled, logger.swanlab),
        ("tensorboard", logger.tensorboard_enabled, logger.tensorboard),
        ("mlflow", logger.mlflow_enabled, logger.mlflow),
    ):
        if enabled and block is None:
            raise ValueError(
                f"logger.{name}_enabled=true requires a logger.{name} block."
            )


def check_other(config: BaseModel, *, entrypoint: EntryPoint) -> None:
    """Check compatibility within the remaining configuration sections.

    If the checks for a section grow too large, move them into a separate module.
    """
    # dispatch checks
    _check_checkpointing(config, entrypoint=entrypoint)
    _check_data(config, entrypoint=entrypoint)
    _check_data_plane(config, entrypoint=entrypoint)
    _check_nemogym(config, entrypoint=entrypoint)
    _check_fault_tolerance(config, entrypoint=entrypoint)
    _check_logger(config, entrypoint=entrypoint)
