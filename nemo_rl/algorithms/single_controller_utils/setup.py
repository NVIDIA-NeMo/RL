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
"""Driver-side factory for the SingleController (async-RL) training path.

setup builds the full SingleControllerActorArgs on the driver and the caller passes it to
SingleControllerActor.remote. Everything lives on the driver because driver-side
TQPolicy owns the worker group directly — running this inside another Ray actor nests
runtime_envs and breaks Ray's resource resolution (see the PR #2692 follow-up).
"""

from __future__ import annotations

import os
import threading
import time
import warnings
from collections.abc import Iterable
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from concurrent.futures import TimeoutError as FuturesTimeoutError
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any, Callable, Optional, TypeVar, cast

import ray
import yaml
from ray.util.scheduling_strategies import NodeAffinitySchedulingStrategy
from torchdata.stateful_dataloader import StatefulDataLoader
from transformers import AutoProcessor
from transformers.tokenization_utils_base import PreTrainedTokenizerBase

from nemo_rl.algorithms import opd as opd_module
from nemo_rl.algorithms.async_utils.replay_buffer import (
    DATA_PLANE_CHECKPOINT_DIR,
    LEGACY_REPLAY_BUFFER_FILENAME,
    REPLAY_BUFFER_METADATA_FILENAME,
    REPLAY_BUFFER_METADATA_SCHEMA_VERSION,
    DataPlaneCheckpointMetadata,
    TQReplayBuffer,
)
from nemo_rl.algorithms.async_utils.staleness_sampler import (
    sampler_supports_buffer_checkpoint,
    sampler_supports_training_claims,
    sampler_supports_transactional_admission,
)
from nemo_rl.algorithms.grpo import (
    GRPOConfig,
    GRPOSaveState,
    RewardPenaltyConfig,
    _get_effort_config,
    _get_grpo_save_state,
    _restore_adaptive_loss_state,
    exclude_infra_policy_kinds,
    uses_fused_linear_logprobs,
)
from nemo_rl.algorithms.grpo import MasterConfig as GRPOMasterConfig
from nemo_rl.algorithms.loss import ClippedPGLossFn
from nemo_rl.algorithms.loss.interfaces import LossFunction, make_objective_reduction
from nemo_rl.algorithms.loss.loss_functions import MseValueLossFn
from nemo_rl.algorithms.metric_utils import (
    SetupTimingMetrics,
    print_setup_timing_summary,
)
from nemo_rl.algorithms.ppo import MasterConfig as PPOMasterConfig
from nemo_rl.algorithms.ppo_utils.privileged_value import PrivilegePrefixStore
from nemo_rl.algorithms.rollout_checkpointing.manifest import (
    BOOTSTRAP_DIRNAME,
    BootstrapCompatibilityIdentity,
    bootstrap_compatibility_identity,
    resolve_latest_snapshot,
    validate_bootstrap_anchor,
)
from nemo_rl.algorithms.single_controller_utils.advantage_stage import (
    AdvantageStageConfig,
)
from nemo_rl.algorithms.single_controller_utils.config import (
    MasterConfig,
    algo_config,
    dedicated_value_enabled,
    forest_execution_row_multiple,
    is_ppo_run,
    resolve_grpo_chunk_alignment,
    resolve_ppo_chunk_alignment,
    rollout_snapshots_enabled,
    validate_automodel_grpo_chunk_alignment,
    validate_single_controller_config,
)
from nemo_rl.algorithms.single_controller_utils.simulator import (
    NoOpTrainer,
    NoOpWeightSynchronizer,
    SimulatorConfig,
    validate_simulator_config,
)
from nemo_rl.algorithms.utils import set_seed
from nemo_rl.config.utils import get_required_env_names
from nemo_rl.data import DataConfig, ResponseDatasetConfig
from nemo_rl.data.captured_media import media_capture_family
from nemo_rl.data.collate_fn import rl_collate_fn
from nemo_rl.data.dataloader import MultipleDataloaderWrapper
from nemo_rl.data.multimodal_utils import (
    WIRE_MULTIMODAL_FIELDS,
    per_token_multimodal_schema,
)
from nemo_rl.data.utils import (
    load_dataloader_state,
    setup_response_data,
)
from nemo_rl.data_plane import (
    DATA_PLANE_CHECKPOINT_SCHEMA_VERSION,
    DataPlaneClient,
    build_data_plane_client,
    data_plane_supports_checkpointing,
)
from nemo_rl.data_plane.schema import (
    DP_TRAIN_FIELDS,
    SAMPLER_TOPK_FIELDS,
    SC_ROLLOUT_SCHEMA_FIELDS,
    fields_with_optional_routed_experts,
)
from nemo_rl.distributed.virtual_cluster import (
    RayVirtualCluster,
    _get_free_port_local,
    _get_node_ip_local,
    prepare_segment_topology,
    reserve_disjoint_clusters,
)
from nemo_rl.environments.interfaces import EnvironmentInterface
from nemo_rl.environments.nemo_gym import (
    NemoGymShardSet,
    build_nemo_gym_actors,
    collect_dataset_agent_names,
    set_nemo_gym_log_dir,
    should_use_nemo_gym,
    validate_dataset_agent_coverage,
    validate_policy_failure_kinds,
)
from nemo_rl.experience.mask_sample_rules import parse_mask_sample_rules
from nemo_rl.experience.rollout_manager import (
    RolloutManager,
    RolloutRetryPolicy,
    RolloutTimeouts,
)
from nemo_rl.experience.rollout_recovery import ROLLOUT_RECOVERY_STATE_FILENAME
from nemo_rl.experience.rollouts import (
    get_nemo_gym_thinking_tags,
    resolve_reward_penalty_config,
    should_mask_flagged_samples,
)
from nemo_rl.modelopt.utils import prepare_real_quant_generation_config
from nemo_rl.models.generation import resolve_generation_class
from nemo_rl.models.generation.dynamo.config import dynamo_enabled, external_dynamo_cfg
from nemo_rl.models.generation.fleet_health import (
    FleetHealthPolicy,
    GenerationFleetHealth,
    HealthyShardSelector,
)
from nemo_rl.models.generation.generation_router import (
    GenerationRouterActor,
    GenerationRouterImpl,
)
from nemo_rl.models.generation.interfaces import sampler_replay_enabled
from nemo_rl.models.generation.megatron import megatron_generation_cls
from nemo_rl.models.generation.megatron.megatron_generation import MegatronGeneration
from nemo_rl.models.generation.sglang.config import SGLangConfig
from nemo_rl.models.generation.sglang.sglang_generation import SGLangGeneration
from nemo_rl.models.generation.trtllm import TrtllmConfig, TrtllmGeneration
from nemo_rl.models.generation.trtllm.config import replica_width
from nemo_rl.models.generation.vllm import VllmGeneration
from nemo_rl.models.generation.vllm.config import (
    VllmConfig,
    merge_vllm_hf_overrides,
    normalize_nvfp4_pertoken_policy_config,
)
from nemo_rl.models.megatron.router_replay import (
    configure_vllm_for_router_replay,
    router_replay_enabled,
)
from nemo_rl.models.policy import OnPolicyDistillationFullTransport, PolicyConfig
from nemo_rl.models.policy.tq_policy import TQPolicy
from nemo_rl.models.policy.utils import configure_lora_refit, is_lora_enabled
from nemo_rl.models.value.config import PrivilegedValueConfig
from nemo_rl.models.value.tq_value import TQValue
from nemo_rl.utils.checkpoint import (
    CheckpointManager,
    validate_warm_start_checkpoint,
)
from nemo_rl.utils.logger import should_log_nemo_gym_full_result_tables
from nemo_rl.utils.path_utils import is_msc_path, open_path
from nemo_rl.weight_sync import WeightSynchronizer, create_weight_synchronizer
from nemo_rl.weight_sync.refit_actor import RemoteWeightSynchronizer


@dataclass
class SingleControllerActorArgs:
    """All inputs SingleControllerActor needs, built driver-side by setup_single_controller().

    Passed as a single arg to SingleControllerActor.remote. Heavy objects are
    cloudpickled in; Mooncake restore stays actor-side so its process-local memory
    segment is attached before checkpoint data is loaded.
    """

    gen_handle: Any
    trainer_handle: Any  # driver-side TQPolicy
    env_handles: dict[str, EnvironmentInterface]
    # None on a simulator run with the no-op trainer: every node is inference.
    train_cluster: Optional[RayVirtualCluster]
    # External Dynamo serves outside the training Ray cluster.
    inference_cluster: RayVirtualCluster | None
    dp_client: DataPlaneClient
    dataloader: StatefulDataLoader | MultipleDataloaderWrapper
    weight_synchronizer: WeightSynchronizer
    advantage_estimator: Any
    loss_fn: LossFunction
    rollout_manager: RolloutManager
    tq_buffer: TQReplayBuffer
    partition_id: str
    save_state: GRPOSaveState
    last_checkpoint_path: Optional[str]
    finalizer_actors: list[Any]
    advantage_actors: list[Any]
    # Defaulted fields must follow the required ones above, so these stay last.
    val_dataloader: StatefulDataLoader | None = None
    val_env_handles: dict[str, EnvironmentInterface] | None = None
    data_plane_checkpoint_metadata: Optional[DataPlaneCheckpointMetadata] = None
    partition_includes_multimodal_fields: bool = False
    bootstrap_identity: Optional[BootstrapCompatibilityIdentity] = None
    rollout_checkpoint_load_metrics: Optional[dict[str, float]] = None
    # Whether last_checkpoint_path is a rollout snapshot rather than a trainer
    # checkpoint. Only a snapshot holds Gym state; a trainer checkpoint never
    # pauses Gym, so its unfinished turn-level rollouts restart from their tasks.
    restored_from_rollout_snapshot: bool = False
    # MooncakeStorageUnit actors; empty unless storage_unit_segment_size > 0.
    storage_units: tuple[Any, ...] = ()
    # None when async_rl.generation_fleet_health is disabled; the SingleController
    # drives the probe loop when it is present.
    fleet_monitor: Optional[GenerationFleetHealth] = None
    # None unless async_rl.generation_router is enabled.
    generation_router: Optional[ray.actor.ActorHandle[GenerationRouterImpl]] = None
    # Populated only for text MOPD. Aliases may outnumber worker groups when
    # multiple agents share one deduplicated teacher checkpoint.
    teacher_worker_groups: Optional[dict[str, Any]] = None
    alias_to_group_alias: Optional[dict[str, str]] = None
    # None on a GRPO run. Both are set together on the PPO path: the critic and
    # the MSE loss it trains under.
    value_handle: Optional[TQValue] = None
    value_loss_fn: Optional[LossFunction] = None
    # None on a training run. A simulator run (run_single_controller_simulator.py)
    # carries the stand-in settings the controller reads for its held train step.
    simulator: Optional[SimulatorConfig] = None
    ppo_group_multiple: int = 1
    ppo_min_remaining_groups: int = 0
    # Row multiple the controller pads each Forest training batch to; 1 without
    # Forest.
    forest_step_row_multiple: int = 1
    # Privileged value (value.privileged_value.enabled); None otherwise.
    privilege_store: Optional[PrivilegePrefixStore] = None
    # warmup_first_pass's arguments when the controller runs the trainer warm-up;
    # None when setup already ran it or it does not run.
    trainer_warmup_kwargs: Optional[dict[str, Any]] = None
    grpo_group_multiple: int = 1


# Checkpoints written before loss_normalization was recorded could only have
# been trained under one of these.
_PRE_METADATA_LOSS_NORMALIZATIONS = ("global_token_mean", "sequence_mean")


def _validate_checkpoint_loss_normalization(
    metadata: DataPlaneCheckpointMetadata, loss_normalization: str
) -> None:
    """Reject resuming buffered rollouts under a different loss normalization.

    The restored rows were prepared for the normalization they were written
    under, so resuming in the same checkpoint_dir keeps it. A new stage that
    only initializes from a checkpoint's weights does not restore rows and is
    not affected.
    """
    saved = metadata.get("loss_normalization")
    if saved is None:
        if loss_normalization in _PRE_METADATA_LOSS_NORMALIZATIONS:
            return
        saved_description = (
            "an unrecorded normalization (one of "
            f"{', '.join(_PRE_METADATA_LOSS_NORMALIZATIONS)})"
        )
    elif saved == loss_normalization:
        return
    else:
        saved_description = repr(saved)
    raise ValueError(
        "Native TQ checkpoint was written under loss_fn.normalization="
        f"{saved_description}, but this run uses {loss_normalization!r}. "
        "Resume with the original normalization, or start a new run in a new "
        "checkpoint_dir that initializes from this checkpoint's weights."
    )


def _default_token_capture_dir() -> str:
    """Return a fresh node-local capture directory for this run.

    The path is resolved here on the driver.
    Gym creates it on each node that hosts a Gym actor.
    The parent is per user because it outlives the run,
    and another user could not create a directory in it.
    The random suffix keeps two runs on one node apart, even within one Slurm job,
    because their rollout IDs can repeat.
    """
    import getpass
    import secrets

    try:
        user = getpass.getuser()
    except OSError:
        # A container running as an arbitrary uid may have no user name at all.
        user = str(os.getuid())
    run_name = os.environ.get("SLURM_JOB_ID") or "local"
    return os.path.join(
        "/tmp",
        f"nemo_rl-{user}",
        "token_capture",
        f"{run_name}-{secrets.token_hex(4)}",
    )


def _maybe_restore_native_data_plane_checkpoint(
    *,
    load_checkpoint: Callable[[str | Path], dict[str, Any]],
    last_checkpoint_path: Optional[str],
    save_state: GRPOSaveState,
    partition_id: str,
    sampler_name: str,
    loss_normalization: str,
    opd_full_teacher_checkpoints: Optional[list[str]] = None,
) -> Optional[DataPlaneCheckpointMetadata]:
    """Load and validate an authoritative native TQ checkpoint when present.

    The replay metadata file is the format marker. Checkpoints without
    any replay artifact resume trainer state with an empty replay buffer;
    legacy tensor-bearing replay files are rejected rather than silently
    ignored. Rollout tensors are never serialized into a controller-side
    replay checkpoint.
    """
    if last_checkpoint_path is None:
        return None
    checkpoint_path = Path(last_checkpoint_path)
    replay_metadata_path = checkpoint_path / REPLAY_BUFFER_METADATA_FILENAME
    if not replay_metadata_path.is_file():
        legacy_replay_path = checkpoint_path / LEGACY_REPLAY_BUFFER_FILENAME
        if legacy_replay_path.is_file():
            raise RuntimeError(
                "Checkpoint contains legacy replay_buffer.pt state, which "
                "predates authoritative native TQ replay recovery. Resume it "
                "with the older implementation or explicitly start without "
                "restoring buffered rollouts."
            )
        print(
            f"⚠️ No {REPLAY_BUFFER_METADATA_FILENAME} found in checkpoint "
            f"{checkpoint_path}. The matching TQ checkpoint will not be loaded, "
            "and recovery will use an empty replay buffer. The dataloader cursor "
            "is still restored, so any prompt groups buffered at checkpoint time "
            "will be discarded.",
            flush=True,
        )
        return None

    data_plane_path = checkpoint_path / DATA_PLANE_CHECKPOINT_DIR
    if not data_plane_path.is_dir():
        raise FileNotFoundError(
            "Metadata-only replay checkpoint requires a matching native TQ "
            f"checkpoint at {data_plane_path}"
        )

    print(f"📦 Restoring native TQ checkpoint: {data_plane_path}", flush=True)
    raw_metadata = load_checkpoint(data_plane_path)
    if not isinstance(raw_metadata, dict):
        raise TypeError(
            "Native TQ checkpoint load must return a metadata dictionary, "
            f"got {type(raw_metadata).__name__}"
        )
    metadata = cast(DataPlaneCheckpointMetadata, raw_metadata)
    expected_values: DataPlaneCheckpointMetadata = {
        "data_plane_checkpoint_schema_version": (DATA_PLANE_CHECKPOINT_SCHEMA_VERSION),
        "single_controller_train_steps": save_state.current_step,
        "single_controller_trainer_version": (
            save_state.trainer_version
            if save_state.trainer_version is not None
            else save_state.current_step
        ),
        "single_controller_epoch": save_state.current_epoch,
        "partition_id": partition_id,
        "sampler_name": sampler_name,
        "mode": "authoritative",
        "replay_metadata_schema_version": REPLAY_BUFFER_METADATA_SCHEMA_VERSION,
    }
    mismatches = {
        key: {"checkpoint": metadata.get(key), "expected": expected}
        for key, expected in expected_values.items()
        if metadata.get(key) != expected
    }
    if mismatches:
        raise ValueError(
            "Native TQ checkpoint metadata does not match the trainer "
            f"checkpoint: {mismatches}"
        )
    # The buffered rows carry a teacher_index each, and nothing re-tags them on
    # restore: a config that renumbers the teachers would silently project them
    # through the wrong LM head.
    if opd_full_teacher_checkpoints != metadata.get("opd_full_teacher_checkpoints"):
        raise ValueError(
            "Native TQ checkpoint was written under a different opd_full "
            "teacher set: its rows are tagged with "
            f"{metadata.get('opd_full_teacher_checkpoints')!r}, this run would "
            f"number them {opd_full_teacher_checkpoints!r}."
        )
    _validate_checkpoint_loss_normalization(metadata, loss_normalization)
    manifest_digest = metadata.get("replay_manifest_digest")
    if not isinstance(manifest_digest, str) or not manifest_digest:
        raise ValueError(
            "Native TQ checkpoint metadata is missing replay_manifest_digest"
        )
    group_count = metadata.get("replay_group_count")
    if not isinstance(group_count, int) or group_count < 0:
        raise ValueError(
            "Native TQ checkpoint metadata has invalid replay_group_count: "
            f"{group_count!r}"
        )
    print(
        f"📦 Native TQ checkpoint restored and validated: groups={group_count}",
        flush=True,
    )
    return metadata


def _register_single_controller_partitions(
    dp_client: DataPlaneClient,
    *,
    master_config: MasterConfig,
    partition_id: str,
    include_multimodal_fields: bool,
    row_output_fields: Iterable[str] = (),
) -> None:
    """Warm all SingleController partitions before concurrent data-plane use.

    ``row_output_fields`` are the loss's declared per-row outputs, which the
    policy workers write back for the training-data dump.

    VLM token capture (``include_multimodal_fields`` with capture enabled) adds
    the media columns the generation workers (vLLM or Megatron Inference) stage
    beside each captured call to the staging partition.
    """
    algo_cfg = algo_config(master_config)
    policy_config = master_config.policy
    token_capture_cfg = master_config.token_capture
    r3_enabled = router_replay_enabled(policy_config)
    capture_media = token_capture_cfg.enabled and include_multimodal_fields
    group_size = algo_cfg.num_generations_per_prompt
    num_rollout_samples = master_config.async_rl.max_buffered_rollouts * group_size

    if not token_capture_cfg.enabled:
        partition_fields = fields_with_optional_routed_experts(
            SC_ROLLOUT_SCHEMA_FIELDS,
            enabled=r3_enabled,
        )
    else:
        partition_fields = fields_with_optional_routed_experts(
            SC_ROLLOUT_SCHEMA_FIELDS
            if token_capture_cfg.forest.enabled
            else DP_TRAIN_FIELDS,
            enabled=r3_enabled and not token_capture_cfg.defer_routed_experts_to_policy,
        )
        if master_config.policy["generation"]["top_logprobs"] > 0:
            partition_fields.extend(SAMPLER_TOPK_FIELDS)
    partition_fields.extend(
        field for field in sorted(row_output_fields) if field not in partition_fields
    )
    # Reducers declare their columns before any producer can publish values.
    partition_fields.extend(
        make_objective_reduction(
            master_config.loss_fn.resolved_normalization
        ).extra_fields
    )
    if include_multimodal_fields:
        partition_fields.extend(
            field
            for field in sorted(WIRE_MULTIMODAL_FIELDS)
            if field not in partition_fields
        )
    dp_client.register_partition(
        partition_id=partition_id,
        fields=partition_fields,
        num_samples=num_rollout_samples,
        consumer_tasks=["prev_lp", "ref_lp", "train"],
        grpo_group_size=group_size,
    )

    if token_capture_cfg.enabled:
        from nemo_rl.data_plane.schema import (
            ROUTED_EXPERTS_FIELD as STAGING_ROUTED_EXPERTS_FIELD,
        )
        from nemo_rl.data_plane.tq_token_sink import (
            MEDIA_STAGING_FIELDS,
            STAGING_FIELDS,
        )

        dp_client.register_partition(
            partition_id=token_capture_cfg.staging_partition,
            fields=list(STAGING_FIELDS)
            + ([STAGING_ROUTED_EXPERTS_FIELD] if r3_enabled else [])
            + (list(MEDIA_STAGING_FIELDS) if capture_media else [])
            + (
                list(SAMPLER_TOPK_FIELDS)
                if master_config.policy["generation"]["top_logprobs"] > 0
                else []
            ),
            num_samples=num_rollout_samples,
            consumer_tasks=["finalize", "prev_lp", "train"],
        )


def _non_colocated_teacher_node_count(master_config: MasterConfig) -> int:
    """Validate teacher GPU geometry and return its deduplicated node count."""
    if not opd_module.is_non_colocated_teachers_enabled(master_config):
        return 0

    # Lazy to preserve teacher_worker_group's existing import cycle boundary:
    # that module imports the OPD config schemas.
    from nemo_rl.models.policy.teacher_worker_group import (
        create_teacher_configs_from_opd_config,
    )

    teacher_configs = create_teacher_configs_from_opd_config(
        opd_module._opd_cfg(master_config)
    )
    cluster_gpus_per_node = master_config.cluster.gpus_per_node
    for teacher_config in teacher_configs:
        if teacher_config.gpus_per_node > cluster_gpus_per_node:
            raise ValueError(
                f"OPD teacher {teacher_config.alias!r} requests "
                f"gpus_per_node={teacher_config.gpus_per_node}, which exceeds "
                f"cluster.gpus_per_node={cluster_gpus_per_node}."
            )
    return sum(config.num_nodes for config in teacher_configs)


def _inference_gpus_per_instance(master_config: MasterConfig) -> int:
    """GPUs one generation instance spans: the unit kept inside one NVLink domain.

    vLLM: TP x PP. SGLang: gpus_per_server already covers every parallelism
    dimension. Megatron: the NVLink-domain span of the generation parallelism.
    """
    generation_config = cast(dict[str, Any], master_config.policy["generation"])
    backend = generation_config["backend"]
    if backend == "vllm":
        vllm_cfg = generation_config["vllm_cfg"]
        return vllm_cfg["tensor_parallel_size"] * vllm_cfg.get(
            "pipeline_parallel_size", 1
        )
    if backend == "sglang":
        return generation_config["sglang_cfg"].get("gpus_per_server", 1)
    if backend == "trtllm":
        # Under PD disaggregation the unit to keep inside one NVLink
        # domain is the whole replica, not one engine (as in grpo.setup).
        return replica_width(cast(TrtllmConfig, generation_config))
    if backend == "megatron":
        return MegatronGeneration.nvlink_domain_span(master_config.policy)
    raise ValueError(
        "single_controller_utils.setup only supports vllm, sglang, trtllm, "
        f"or megatron generation; got {backend!r}"
    )


def _build_inference_only_cluster(
    master_config: MasterConfig,
) -> RayVirtualCluster:
    """Allocate every node to generation: a simulator run with no trainer.

    Sized by ``policy.generation.colocated.resources``, as the non-colocated
    split sizes its inference side, so the engines keep the recipe's shape (TP,
    PP, GPUs per node); the allocation simply holds no training nodes. Each
    multi-node instance is pinned to one NVLink domain, as ``_build_clusters``
    does for the inference cluster of a training run.

    Returns:
        The inference cluster.
    """
    cluster_config = master_config.cluster
    generation_config = master_config.policy["generation"]
    if generation_config["colocated"]["enabled"]:
        raise ValueError(
            "An inference-only cluster needs policy.generation.colocated.enabled="
            "false: colocated generation is sized by the training cluster it shares."
        )
    inference_resources = generation_config["colocated"]["resources"]
    inference_gpus_per_node = inference_resources["gpus_per_node"]
    if inference_gpus_per_node is None:
        raise ValueError(
            "Non-colocated generation requires "
            "policy.generation.colocated.resources.gpus_per_node."
        )
    inference_nodes = inference_resources["num_nodes"] or 1
    segment_size = cluster_config.segment_size

    inference_constraints = None
    inference_segment_size = None
    if segment_size is not None:
        gpus_per_instance = _inference_gpus_per_instance(master_config)
        nodes_per_instance = (
            gpus_per_instance + inference_gpus_per_node - 1
        ) // inference_gpus_per_node
        if inference_nodes % nodes_per_instance == 0:
            inference_segment_size = nodes_per_instance
            inference_constraints, _, _ = prepare_segment_topology(
                inference_segment_size,
                inference_nodes,
                role="inference",
            )
        else:
            print(
                f"  ⚠ inference_nodes={inference_nodes} is not divisible by "
                f"nodes_per_instance={nodes_per_instance}; skipping inference "
                "topology constraints",
                flush=True,
            )

    inference_cluster = RayVirtualCluster(
        name="sc_inference_cluster",
        bundle_ct_per_node_list=[inference_gpus_per_node] * inference_nodes,
        use_gpus=True,
        num_gpus_per_node=inference_gpus_per_node,
        max_colocated_worker_groups=1,
        port_range_low=cluster_config.master_port_range_low,
        port_range_high=cluster_config.master_port_range_high,
        segment_size=inference_segment_size,
        node_resource_constraints=inference_constraints,
    )
    return inference_cluster


def _reward_model_reservation(master_config: MasterConfig) -> tuple[int, int]:
    """Return the (whole nodes, GPUs on the shared node) the reward-model env claims.

    ``RewardModelEnvironment`` builds its own ``RayVirtualCluster`` from
    ``env.reward_model.resources``, and on the native path ``setup_response_data``
    constructs it before the student clusters exist. The student clusters must
    leave those GPUs free, or each side waits on a placement group the other
    holds. Same split as legacy GRPO setup: on one node the reward model shares
    the node with the student; on more, it takes whole nodes. NeMo-Gym runs build
    no native environments, so they reserve nothing.
    """
    env_names = get_required_env_names(master_config.data)
    if "reward_model" not in env_names or should_use_nemo_gym(master_config):
        return 0, 0
    resources = master_config.env["reward_model"]["resources"]
    rm_nodes = resources["num_nodes"]
    rm_gpus_per_node = resources["gpus_per_node"]
    if rm_nodes <= 0 or rm_gpus_per_node <= 0:
        raise ValueError(
            "env.reward_model.resources requires positive num_nodes and "
            f"gpus_per_node; got num_nodes={rm_nodes}, gpus_per_node={rm_gpus_per_node}."
        )
    if rm_gpus_per_node > master_config.cluster.gpus_per_node:
        raise ValueError(
            f"env.reward_model.resources.gpus_per_node={rm_gpus_per_node} exceeds "
            f"cluster.gpus_per_node={master_config.cluster.gpus_per_node}."
        )
    # SC scores one sample at a time, so extra DP copies add no throughput.
    # Read parallel sizes like setup_distributed so this matches the worker.
    automodel_cfg = master_config.env["reward_model"]["automodel_cfg"]
    model_parallel_size = (
        automodel_cfg.get("tensor_parallel_size", 1)
        * automodel_cfg.get("context_parallel_size", 1)
        * automodel_cfg["pipeline_parallel_size"]
    )
    rm_dp_size = rm_nodes * rm_gpus_per_node // model_parallel_size
    if rm_dp_size > 1:
        raise ValueError(
            f"env.reward_model would run {rm_dp_size} data-parallel copies "
            f"({rm_nodes * rm_gpus_per_node} GPUs / tensor x context x pipeline "
            f"parallel size {model_parallel_size}). SingleController scores one "
            "sample at a time, so extra copies add no throughput. Give the reward "
            "model one GPU, or spread it with automodel_cfg.tensor_parallel_size, "
            "context_parallel_size or pipeline_parallel_size."
        )
    if master_config.cluster.num_nodes == 1:
        if rm_nodes != 1:
            raise ValueError(
                f"env.reward_model.resources.num_nodes={rm_nodes} exceeds "
                "cluster.num_nodes=1."
            )
        return 0, rm_gpus_per_node
    return rm_nodes, 0


def _dedicated_value_node_count(master_config: MasterConfig) -> int:
    """Return the nodes a dedicated PPO critic takes, or 0 when it shares the trainer's."""
    if not dedicated_value_enabled(master_config):
        return 0
    value_config = master_config.value
    assert value_config is not None, "dedicated value resources need a value config"
    return cast(int, value_config["resources"].num_nodes)


def _student_room(master_config: MasterConfig) -> tuple[int, int]:
    """Return (student nodes, GPUs per student node) left after teachers, value and reward model.

    Raises if nothing is left. Pure config arithmetic, so setup runs it before it
    loads data or starts environments, and ``_build_clusters`` sizes the student
    clusters from it.
    """
    cluster_config = master_config.cluster
    num_nodes = cluster_config.num_nodes
    gpus_per_node = cluster_config.gpus_per_node
    teacher_nodes = _non_colocated_teacher_node_count(master_config)
    value_nodes = _dedicated_value_node_count(master_config)
    rm_nodes, rm_gpus_per_node = _reward_model_reservation(master_config)
    policy_nodes = num_nodes - teacher_nodes - value_nodes - rm_nodes
    if policy_nodes <= 0:
        raise ValueError(
            "cluster.num_nodes must leave at least one node for the student after "
            f"reserving {teacher_nodes} non-colocated teacher node(s), "
            f"{value_nodes} value node(s) and {rm_nodes} reward-model node(s); "
            f"got cluster.num_nodes={num_nodes}."
        )
    # GPUs of the shared node left to the student (only nonzero with one node).
    student_gpus_per_node = gpus_per_node - rm_gpus_per_node
    if student_gpus_per_node <= 0:
        raise ValueError(
            f"cluster.gpus_per_node={gpus_per_node} leaves no GPU for the student "
            f"after reserving env.reward_model.resources.gpus_per_node="
            f"{rm_gpus_per_node} on the same node."
        )
    return policy_nodes, student_gpus_per_node


def _build_clusters(
    master_config: MasterConfig,
) -> tuple[
    RayVirtualCluster,
    RayVirtualCluster | None,
    Optional[RayVirtualCluster],
    Optional[dict[str, tuple[str, int]]],
]:
    """Allocate student clusters while leaving validated nodes for teachers.

    Colocated (Megatron generation only) shares one cluster for policy and generation;
    other backends split nodes into training and inference clusters. Dedicated value
    resources reserve a third cluster. A reward-model environment's GPUs are left
    out; see ``_reward_model_reservation``.
    """
    cluster_config = master_config.cluster
    generation_config = master_config.policy["generation"]
    colocated = generation_config["colocated"]["enabled"]
    backend = generation_config["backend"]
    gpus_per_node = cluster_config.gpus_per_node
    segment_size = cluster_config.segment_size
    port_range_low = cluster_config.master_port_range_low
    port_range_high = cluster_config.master_port_range_high
    dedicated_value = dedicated_value_enabled(master_config)
    value_nodes = _dedicated_value_node_count(master_config)
    policy_nodes, student_gpus_per_node = _student_room(master_config)

    # Worker groups sharing the training GPUs: the policy, plus the critic on
    # the PPO path.
    train_worker_groups = 1 if not is_ppo_run(master_config) or dedicated_value else 2

    if colocated:
        # Policy (+ critic) + generation share GPUs — one cluster.
        node_constraints, remaining_ids, topology = prepare_segment_topology(
            segment_size,
            policy_nodes,
            role="policy",
        )
        teacher_topology = (
            {node_id: topology[node_id] for node_id in remaining_ids}
            if segment_size is not None
            else None
        )
        cluster = RayVirtualCluster(
            name="sc_policy_cluster",
            bundle_ct_per_node_list=[student_gpus_per_node] * policy_nodes,
            use_gpus=True,
            num_gpus_per_node=student_gpus_per_node,
            max_colocated_worker_groups=(
                train_worker_groups
                if backend == "megatron"
                else train_worker_groups + 1
            ),
            port_range_low=port_range_low,
            port_range_high=port_range_high,
            segment_size=segment_size,
            node_resource_constraints=node_constraints,
        )
        return cluster, cluster, None, teacher_topology

    external = external_dynamo_cfg(generation_config)
    if external is not None:
        inference_nodes = inference_gpus_per_node = 0
        train_gpus_per_node = student_gpus_per_node
        train_nodes = policy_nodes
    else:
        # Non-colocated: split node into train + inference clusters.
        inference_resources = generation_config["colocated"]["resources"]
        inference_gpus_per_node = inference_resources["gpus_per_node"]
        if inference_gpus_per_node is None:
            raise ValueError(
                "Non-colocated generation requires "
                "policy.generation.colocated.resources.gpus_per_node."
            )
        inference_nodes = inference_resources["num_nodes"] or 1
        if policy_nodes == 1:
            train_gpus_per_node = student_gpus_per_node - inference_gpus_per_node
            train_nodes = 1
            assert train_gpus_per_node > 0, (
                f"Not enough GPUs for training: {student_gpus_per_node} - {inference_gpus_per_node} = {train_gpus_per_node}"
            )
        else:
            train_gpus_per_node = gpus_per_node
            train_nodes = policy_nodes - inference_nodes
            assert train_nodes > 0, (
                f"train_nodes must be > 0: {policy_nodes} - {inference_nodes} = {train_nodes}"
            )

    train_constraints = None
    value_constraints = None
    inference_constraints = None
    train_segment_size = None
    inference_segment_size = None
    teacher_topology = None
    if segment_size is not None and external is not None:
        train_constraints, _, _ = prepare_segment_topology(
            segment_size, train_nodes, role="training"
        )
        train_segment_size = segment_size
    elif segment_size is not None:
        if policy_nodes == 1:
            # Train and inference intentionally split one physical node by GPU.
            shared_constraints, remaining_ids, topology = prepare_segment_topology(
                segment_size,
                1,
                role="student",
            )
            train_constraints = shared_constraints
            inference_constraints = shared_constraints
            train_segment_size = segment_size
            inference_segment_size = segment_size
            teacher_topology = {node_id: topology[node_id] for node_id in remaining_ids}
        else:
            train_constraints, remaining_ids, topology = prepare_segment_topology(
                segment_size,
                train_nodes,
                role="training",
            )
            train_segment_size = segment_size
            remaining_topology = {
                node_id: topology[node_id] for node_id in remaining_ids
            }
            if dedicated_value:
                value_constraints, value_remaining_ids, _ = prepare_segment_topology(
                    segment_size, value_nodes, topology=remaining_topology, role="value"
                )
                remaining_topology = {
                    node_id: topology[node_id] for node_id in value_remaining_ids
                }
            gpus_per_instance = _inference_gpus_per_instance(master_config)
            nodes_per_instance = (
                gpus_per_instance + inference_gpus_per_node - 1
            ) // inference_gpus_per_node
            if inference_nodes % nodes_per_instance == 0:
                inference_segment_size = nodes_per_instance
                (
                    inference_constraints,
                    inference_remaining_ids,
                    _,
                ) = prepare_segment_topology(
                    inference_segment_size,
                    inference_nodes,
                    topology=remaining_topology,
                    role="inference",
                )
                teacher_topology = {
                    node_id: topology[node_id] for node_id in inference_remaining_ids
                }
            else:
                print(
                    f"  ⚠ inference_nodes={inference_nodes} is not divisible by "
                    f"nodes_per_instance={nodes_per_instance}; skipping inference "
                    "topology constraints",
                    flush=True,
                )
                teacher_topology = remaining_topology

    train_cluster = RayVirtualCluster(
        name="sc_train_cluster",
        bundle_ct_per_node_list=[train_gpus_per_node] * train_nodes,
        use_gpus=True,
        num_gpus_per_node=train_gpus_per_node,
        max_colocated_worker_groups=train_worker_groups,
        port_range_low=port_range_low,
        port_range_high=port_range_high,
        segment_size=train_segment_size,
        node_resource_constraints=train_constraints,
    )
    inference_cluster = None
    if external is None:
        inference_cluster = RayVirtualCluster(
            name="sc_inference_cluster",
            bundle_ct_per_node_list=[inference_gpus_per_node] * inference_nodes,
            use_gpus=True,
            num_gpus_per_node=inference_gpus_per_node,
            max_colocated_worker_groups=1,
            port_range_low=port_range_low,
            port_range_high=port_range_high,
            segment_size=inference_segment_size,
            node_resource_constraints=inference_constraints,
        )
    value_cluster = None
    if dedicated_value:
        value_cluster = RayVirtualCluster(
            name="sc_value_cluster",
            bundle_ct_per_node_list=[gpus_per_node] * value_nodes,
            use_gpus=True,
            num_gpus_per_node=gpus_per_node,
            max_colocated_worker_groups=1,
            port_range_low=port_range_low,
            port_range_high=port_range_high,
            segment_size=segment_size,
            node_resource_constraints=value_constraints,
        )
    return train_cluster, inference_cluster, value_cluster, teacher_topology


def _apply_vllm_generation_config(master_config: MasterConfig) -> None:
    """Write the generation-config keys vLLM derives from the policy (idempotent)."""
    generation_config = master_config.policy["generation"]
    generation_config["model_name"] = master_config.policy["model_name"]
    vllm_config = cast(VllmConfig, generation_config)
    merge_vllm_hf_overrides(
        vllm_config.setdefault("vllm_kwargs", {}), master_config.policy
    )
    configure_vllm_for_router_replay(master_config.policy)


def _build_generation(
    inference_cluster: RayVirtualCluster | None,
    master_config: MasterConfig,
    *,
    defer_model_load: bool = False,
    reserved_http_server_ports: Optional[dict[int, int]] = None,
    tokenizer: Optional[PreTrainedTokenizerBase] = None,
    processor: Optional[AutoProcessor] = None,
    quantization_config: Optional[dict[str, Any]] = None,
) -> tuple[Any, float]:
    """Spin up the generation backend (vLLM, SGLang, TRT-LLM, or Megatron).

    Args:
        inference_cluster: Ray cluster for managed workers, or None for external Dynamo.
        master_config: SC MasterConfig.
        defer_model_load: If True (for the NeMo-Gym flow), reserve OpenAI server URLs without loading weights; caller runs gen.load_and_start() later (vLLM only).
        reserved_http_server_ports: OpenAI server ports pre-published to NeMo-Gym,
            keyed by the distributed rank that adopts each one (Megatron only).
        tokenizer: Tokenizer for the dedicated Megatron inference policy (Megatron only).
        processor: Optional AutoProcessor for VLM paths (Megatron only).
        quantization_config: Trainer-produced ModelOpt config for real-quant
            rollout (vLLM only).

    Returns:
        A tuple of (generation object, wall time spent in this call). The
        generation object is a VllmGeneration, SGLangGeneration, TrtllmGeneration,
        or MegatronGeneration.
    """
    t0 = time.perf_counter()
    generation_config = master_config.policy["generation"]
    generation_config["model_name"] = master_config.policy["model_name"]
    backend = generation_config["backend"]

    external = external_dynamo_cfg(generation_config)
    if external is not None:
        from nemo_rl.models.generation.dynamo.vllm.external_generation import (
            ExternalDynamoGeneration,
        )

        gen = ExternalDynamoGeneration(
            cast(VllmConfig, generation_config), external=external
        )
        return gen, time.perf_counter() - t0

    assert inference_cluster is not None

    if backend == "vllm":
        _apply_vllm_generation_config(master_config)
        vllm_config = cast(VllmConfig, generation_config)
        if quantization_config is not None:
            # After the merge above: merged later, a user quantization_config would be
            # deep-merged into this one without an error; injected now, any difference raises.
            prepare_real_quant_generation_config(vllm_config, quantization_config)
        gen = VllmGeneration(
            cluster=inference_cluster,
            config=vllm_config,
            defer_model_load=defer_model_load,
        )

    elif backend == "trtllm":
        assert not defer_model_load, (
            "defer_model_load is only supported for the vllm backend"
        )
        gen = TrtllmGeneration(
            cluster=inference_cluster,
            config=cast(TrtllmConfig, generation_config),
        )

    elif backend == "sglang":
        assert not defer_model_load, (
            "defer_model_load is only supported for the vllm backend"
        )
        sglang_config = cast(SGLangConfig, generation_config)
        sglang_config["sglang_cfg"].setdefault(
            "model_path", master_config.policy["model_name"]
        )
        gen = SGLangGeneration(
            cluster=inference_cluster,
            sglang_cfg=sglang_config,
        )

    elif backend == "megatron":
        assert not defer_model_load, (
            "defer_model_load is only supported for the vllm backend"
        )
        assert tokenizer is not None, "Megatron generation requires a tokenizer"
        # Non-colocated only: colocated Megatron routes to `_build_trainer_then_megatron_generation`
        # at the dispatch and never reaches here.
        # The inference and trainer policies build in parallel;
        # the inference engine only becomes live at the initial refit, which delivers weights.
        # With policy.generation.dynamo=true this is MegatronDynamoGeneration, which
        # builds one engine per prefill/decode role instead of one inference policy.
        gen = megatron_generation_cls(generation_config)(
            config=master_config.policy,
            tokenizer=tokenizer,
            cluster=inference_cluster,
            reserved_http_server_ports=reserved_http_server_ports,
            processor=processor,
            skip_weight_load=True,
        )

    else:
        raise ValueError(
            "single_controller_utils.setup only supports vllm, sglang, trtllm, "
            f"or megatron generation; got {backend!r}"
        )

    if not defer_model_load:
        gen.finish_generation()

    return gen, time.perf_counter() - t0


def _finish_deferred_generation(generation: Any) -> tuple[Any, float]:
    """Finish loading and starting the deferred generation.

    Args:
        generation: The deferred generation object.

    Returns:
        A tuple of (finished generation object, wall time spent in this call).
    """
    t0 = time.perf_counter()
    generation.load_and_start()
    generation.finish_generation()
    return generation, time.perf_counter() - t0


def _build_trainer(
    train_cluster: RayVirtualCluster,
    master_config: MasterConfig,
    tokenizer,
    processor,
    *,
    weights_path: Optional[Path],
    optimizer_path: Optional[Path],
    checkpointing: bool,
    storage_unit_node_ids: Optional[list[str]] = None,
    reserved_http_server_ports: Optional[dict[int, int]] = None,
) -> tuple[Any, float]:
    """Build the TQ-mediated trainer (driver-side TQPolicy).

    Args:
        train_cluster: Ray virtual cluster the trainer workers run on.
        master_config: SC MasterConfig.
        tokenizer: Tokenizer used by the policy.
        processor: Optional AutoProcessor for VLM paths.
        weights_path: Checkpointed policy weights to resume from, or None.
        optimizer_path: Checkpointed optimizer state to resume from, or None.
        checkpointing: Whether data-plane checkpoint save or restore is needed.
        storage_unit_node_ids: Storage-unit plan for TQ's bootstrap, one Ray
            node ID per unit; None when storage units are off.
        reserved_http_server_ports: Pre-published OpenAI server ports for NeMo Gym,
            keyed by the colocated Megatron trainer rank that adopts each one.

    Returns:
        A tuple of (TQPolicy trainer, wall time spent in this call).
    """
    t0 = time.perf_counter()
    loss_config = master_config.loss_fn
    init_reference_model = loss_config.reference_policy_kl_penalty > 0
    trainer = TQPolicy(
        cluster=train_cluster,
        config=master_config.policy,
        tokenizer=tokenizer,
        processor=processor,
        weights_path=weights_path,
        optimizer_path=optimizer_path,
        init_optimizer=True,
        init_reference_model=init_reference_model,
        dp_cfg=master_config.data_plane,
        checkpointing=checkpointing,
        storage_unit_node_ids=storage_unit_node_ids,
        reserved_http_server_ports=reserved_http_server_ports,
    )
    return trainer, time.perf_counter() - t0


def _build_value(
    train_cluster: RayVirtualCluster,
    master_config: MasterConfig,
    tokenizer: PreTrainedTokenizerBase,
    *,
    seed: int,
    weights_path: Optional[Path],
    optimizer_path: Optional[Path],
) -> tuple[TQValue, float]:
    """Build the TQ-mediated PPO critic (driver-side TQValue).

    Args:
        train_cluster: Ray virtual cluster the critic shares with the trainer.
        master_config: SC MasterConfig.
        tokenizer: Tokenizer used by the value model.
        seed: Algorithm seed forwarded to the critic; the Megatron critic ignores it.
        weights_path: Checkpointed value weights to resume from, or None.
        optimizer_path: Checkpointed value optimizer state to resume from, or None.

    Returns:
        A tuple of (TQValue critic, wall time spent in this call).
    """
    t0 = time.perf_counter()
    value = TQValue(
        cluster=train_cluster,
        config=master_config.value,
        tokenizer=tokenizer,
        seed=seed,
        name_prefix="lm_value",
        weights_path=weights_path,
        optimizer_path=optimizer_path,
        init_optimizer=True,
        dp_cfg=master_config.data_plane,
    )
    return value, time.perf_counter() - t0


def _spinup_gym(
    master_config: MasterConfig,
    base_urls: list[str],
    tokenizer: PreTrainedTokenizerBase,
    policy_api_key: Optional[str],
) -> tuple[NemoGymShardSet, float]:
    """Spin up the NeMo-Gym shard set against the reserved vLLM URLs.

    Args:
        master_config: SC MasterConfig.
        base_urls: Reserved vLLM OpenAI server URLs.
        tokenizer: Installed on the actor at spinup rather than passed per rollout
            call. See NemoGym.set_tokenizer.
        policy_api_key: The bearer token the vLLM server requires on its OpenAI
            routes (VllmGeneration.http_server_api_key), or None when it checks none.

    Returns:
        A tuple of (NeMo-Gym shard set, wall time spent in this call).
    """
    t0 = time.perf_counter()
    policy_config = master_config.policy
    generation_config = policy_config["generation"]
    enable_router_replay = router_replay_enabled(policy_config)
    checkpoint_dir = master_config.checkpointing.checkpoint_dir
    turn_checkpointing = master_config.rollout_recovery.turn_checkpointing_enabled
    # Gym keeps its record of sandbox snapshots in the run's own checkpoint
    # directory: one per run, the same across restarts, and outside the step_N
    # directories that checkpoint pruning deletes.
    checkpoint_state_root = (
        os.path.join(os.path.abspath(checkpoint_dir), "gym_checkpoint_state")
        if turn_checkpointing
        else None
    )
    shard_set = build_nemo_gym_actors(
        master_config.env,
        base_urls=base_urls,
        model_name=generation_config["model_name"],
        tokenizer=tokenizer,
        enable_router_replay=enable_router_replay,
        use_fastokens=bool(policy_config["tokenizer"].get("use_fastokens")),
        policy_api_key=policy_api_key,
        turn_checkpointing_enabled=turn_checkpointing,
        generation_prefix_cuts_enabled=(
            master_config.rollout_recovery.generation_prefix_cuts_enabled
        ),
        # Capture transport config includes the generation request's candidate count.
        token_capture=(
            {
                **master_config.token_capture.model_dump(),
                "top_logprobs": generation_config["top_logprobs"],
            }
            if master_config.token_capture.enabled
            else None
        ),
        checkpoint_state_root=checkpoint_state_root,
    )
    return shard_set, time.perf_counter() - t0


def _spinup_gym_after_generation(
    master_config: MasterConfig,
    tokenizer: PreTrainedTokenizerBase,
    generation_future: Future,
) -> tuple[NemoGymShardSet, float]:
    """Spin up NeMo-Gym once a backend that cannot reserve URLs has started.

    TRT-LLM reports its OpenAI server (or PD frontend) URLs only after its
    engines are up. Waiting here, on a build-pool thread, lets that startup
    overlap trainer initialization instead of running ahead of it.

    Args:
        master_config: SC MasterConfig.
        tokenizer: Forwarded to :func:`_spinup_gym`.
        generation_future: Future of the ``_build_generation`` task. A failed
            build re-raises here, so Gym never starts against missing engines.

    Returns:
        A tuple of (NeMo-Gym shard set, wall time spent in Gym spinup only).
    """
    generation, _ = generation_future.result()
    base_urls = list(generation.dp_openai_server_base_urls or [])
    if not base_urls or not all(base_urls):
        raise ValueError(
            "NeMo-Gym needs an OpenAI server URL from every generation shard; "
            f"got {base_urls!r}. For TRT-LLM set trtllm_cfg.expose_http_server=true."
        )
    # TRT-LLM's OpenAI servers and PD frontends do not check an API key.
    return _spinup_gym(
        master_config=master_config,
        base_urls=base_urls,
        tokenizer=tokenizer,
        policy_api_key=None,
    )


def _generation_max_seq_len(generation_config) -> int:
    """Return the per-backend max sequence length.

    vllm uses vllm_cfg.max_model_len;
    sglang uses sglang_cfg.context_length; megatron uses
    mcore_generation_config.max_model_len;
    trtllm uses trtllm_cfg.max_model_len.
    """
    backend = generation_config["backend"]
    if backend == "vllm":
        return generation_config["vllm_cfg"]["max_model_len"]
    if backend == "trtllm":
        return generation_config["trtllm_cfg"]["max_model_len"]
    if backend == "sglang":
        return generation_config["sglang_cfg"]["context_length"]
    if backend == "megatron":
        return generation_config["mcore_generation_config"]["max_model_len"]
    raise ValueError(f"Unknown generation backend: {backend!r}")


# On the overlapped path the trainer build waits up to this long for the dataset. Within it, the trainer is built once
# for the clamped step count; past it, the trainer starts with the unclamped count and is rebuilt if the clamp changes
# train_iters. A rebuild costs a full second trainer build, while a fast load costs the trainer only its own duration,
# so the wait is cheap insurance; a slow load loses at most this much.
_TRAINER_BUILD_DATASET_WAIT_S = 20.0


def _build_training_dataloader(
    dataset: Any,
    data_config: DataConfig,
    *,
    num_prompts_per_step: int,
    recovery_checkpoint_path: str | None,
) -> StatefulDataLoader | MultipleDataloaderWrapper:
    """Build the SC input stream with any saved cursors loaded before iteration."""
    multiple = data_config.get("use_multiple_dataloader", False)
    batch_size = (
        data_config["num_prompts_per_dataloader"] if multiple else num_prompts_per_step
    )

    def build(source: Any, *, suffix: str = "") -> StatefulDataLoader:
        dataloader = StatefulDataLoader(
            source,
            batch_size=batch_size,
            shuffle=data_config["shuffle"],
            collate_fn=rl_collate_fn,
            drop_last=True,
            num_workers=data_config["num_workers"],
        )
        if recovery_checkpoint_path is not None:
            if suffix:
                load_dataloader_state(
                    dataloader,
                    recovery_checkpoint_path,
                    data_config,
                    suffix=suffix,
                    require_nonempty_state=True,
                )
            else:
                load_dataloader_state(dataloader, recovery_checkpoint_path, data_config)
        return dataloader

    if not multiple:
        return build(dataset)

    train_configs = cast(list[ResponseDatasetConfig], data_config["train"])
    if len(dataset) != len(train_configs):
        raise ValueError(
            "SingleController multiple dataloaders require distinct task names "
            "across data.train sources."
        )
    if recovery_checkpoint_path is not None:
        with open_path(os.path.join(recovery_checkpoint_path, "config.yaml")) as f:
            saved_config = cast(dict[str, Any], yaml.safe_load(f))
        if saved_config["data"] != data_config:
            raise ValueError(
                "SingleController multiple dataloader resume requires matching data configuration."
            )

    dataloaders = {}
    for task_name, source in dataset.items():
        if not task_name or "/" in task_name or "\\" in task_name:
            raise ValueError(f"Invalid dataloader checkpoint task name: {task_name!r}")
        dataloader = build(source, suffix=f"_{task_name}")
        if len(dataloader) == 0:
            raise ValueError(f"Task {task_name!r} has no full dataloader batch.")
        dataloaders[task_name] = dataloader
    return MultipleDataloaderWrapper(
        expected_num_prompts=num_prompts_per_step,
        data_config=data_config,
        dataloaders=dataloaders,
        defer_iterator_creation=True,
    )


def _clamp_max_num_steps(
    master_config: MasterConfig, dataloader: StatefulDataLoader
) -> None:
    """Clamp max_num_steps to max_num_epochs * len(dataloader)."""
    algo_cfg = algo_config(master_config)
    max_num_epochs = algo_cfg.max_num_epochs
    if max_num_epochs is None:
        return
    algo_cfg.max_num_steps = min(
        algo_cfg.max_num_steps,
        max_num_epochs * len(dataloader),
    )


def _megatron_train_iters(
    master_config: MasterConfig,
) -> tuple[Optional[int], Optional[int]]:
    """Return the Megatron train_iters that the current max_num_steps implies.

    Pure: reads the config without writing it, so it is safe to call while a
    trainer build on another thread reads the same config.

    Args:
        master_config: The run config.

    Returns:
        A tuple of (policy train_iters, value train_iters). Each is None when that
        model does not train with Megatron; the value entry is also None outside PPO.
    """
    algo_cfg = algo_config(master_config)
    ppo_config = master_config.ppo if is_ppo_run(master_config) else None
    # train_iters is a scheduler-tick budget. Policy and value need separate
    # budgets when their epoch counts or training start steps differ.
    policy_epochs = ppo_config.ppo_epochs if ppo_config is not None else 1
    policy_training_steps = algo_cfg.max_num_steps
    if ppo_config is not None:
        policy_training_steps = max(
            policy_training_steps - ppo_config.policy_training_start_step,
            0,
        )

    policy_train_iters = None
    if master_config.policy.get("megatron_cfg", {}).get("enabled", False):
        # Megatron-Bridge requires a positive scheduler horizon at setup. A PPO
        # policy scheduler is never advanced when critic warmup spans the whole run.
        policy_train_iters = max(policy_training_steps * policy_epochs, 1)

    value_train_iters = None
    if ppo_config is not None and master_config.value.get("megatron_cfg", {}).get(
        "enabled", False
    ):
        value_train_iters = algo_cfg.max_num_steps * ppo_config.critic_ppo_epochs
    return policy_train_iters, value_train_iters


def _maybe_inject_megatron_train_iters(master_config: MasterConfig) -> None:
    """Set train_iters from max_num_steps after its dataloader clamp."""
    policy_train_iters, value_train_iters = _megatron_train_iters(master_config)
    if policy_train_iters is not None:
        master_config.policy["megatron_cfg"]["train_iters"] = policy_train_iters
    if value_train_iters is not None:
        master_config.value["megatron_cfg"]["train_iters"] = value_train_iters  # type: ignore[index]


def _maybe_attach_fleet_health(
    generation: Any, master_config: MasterConfig
) -> Optional[GenerationFleetHealth]:
    """Route generation through fleet health, when it is enabled and supported.

    Returns:
        The monitor the SingleController should drive, or None when fleet health is
        disabled or the backend does not support it.
    """
    fleet_config = master_config.async_rl.generation_fleet_health
    if not fleet_config.enabled:
        return None

    monitor = GenerationFleetHealth(
        shard_count=generation.worker_group.dp_size,
        policy=FleetHealthPolicy(
            unhealthy_threshold=fleet_config.unhealthy_threshold,
            healthy_threshold=fleet_config.healthy_threshold,
            max_restart_attempts_per_shard=fleet_config.max_restart_attempts_per_shard,
            min_healthy_shards=fleet_config.min_healthy_shards,
        ),
        # All-None means the backend reports no OpenAI servers (async_engine=false).
        # Health tracking works fine without URLs -- only the router push needs them --
        # so drop the list rather than letting the shard-count check reject it with a
        # message that reads like an internal bug.
        base_urls=_shard_base_urls(generation),
    )
    # Unconditional: GenerationInterface declares attach_fleet_health, so a backend that
    # does not support it raises its own NotImplementedError naming itself.
    generation.attach_fleet_health(monitor, HealthyShardSelector(monitor=monitor))
    return monitor


def _shard_base_urls(generation: Any) -> Optional[list[Optional[str]]]:
    """Per-shard OpenAI base URLs, or None when the backend exposes no servers."""
    urls = list(generation.dp_openai_server_base_urls or [])
    if not any(urls):
        return None
    return urls


def _maybe_start_generation_router(
    base_urls: list[Optional[str]], master_config: MasterConfig
) -> Any:
    """Start the NeMo-Gym-facing router, if enabled.

    Args:
        base_urls: OpenAI server URLs for the router.
        master_config: SingleController MasterConfig.

    Returns:
        The router actor handle, or None when the router is disabled.
    """
    router_config = master_config.async_rl.generation_router
    if not router_config.enabled:
        return None

    if not master_config.async_rl.generation_fleet_health.enabled:
        # Legitimate, but the operator should know what they are not getting: nothing
        # ever calls set_serving_backends, so the router stays health-blind for the run.
        # It still delivers the stable URL Gym never re-resolves, a backend deadline Gym
        # sets nowhere, and least-outstanding balancing -- just no failover.
        print(
            "⚠️  async_rl.generation_router.enabled=true with generation_fleet_health.enabled=false: "
            "the router will never receive a serving-set update, so it cannot route "
            "around a dead shard. Enable async_rl.generation_fleet_health for failover.",
            flush=True,
        )

    backend_urls = [url for url in (base_urls or []) if url]
    if not backend_urls:
        raise ValueError(
            "async_rl.generation_router.enabled=true requires generation backends that "
            "expose OpenAI-compatible servers; none were reported. This needs the vllm "
            "backend with async_engine and expose_http_server enabled."
        )

    # Reserved once and passed in, so Ray recreating a restarted actor rebinds the same
    # address. NeMo-Gym holds this URL for the life of the run and never re-resolves it.
    port = _get_free_port_local(
        router_config.port_range_low, router_config.port_range_high
    )
    router = GenerationRouterActor.options(  # type: ignore[attr-defined]
        scheduling_strategy=NodeAffinitySchedulingStrategy(
            node_id=ray.get_runtime_context().get_node_id(), soft=False
        )
    ).remote(
        backend_urls=backend_urls,
        host=_get_node_ip_local(),
        port=port,
        backend_timeout_s=router_config.backend_timeout_s,
        connect_timeout_s=router_config.connect_timeout_s,
        no_healthy_backend_status=router_config.no_healthy_backend_status,
        # Only a monitor-driven run ever pushes membership, and the router's reflex drop
        # of a failing backend is only safe because a later push restores it. Without
        # one, arming the reflex would retire backends permanently.
        health_managed=master_config.async_rl.generation_fleet_health.enabled,
    )
    # Resolve the URL now so the driver fails here rather than inside Gym if the actor
    # could not start. The router binds its socket inside __init__, so a port conflict
    # fails actor construction and surfaces here with the port in the traceback.
    base_url = ray.get(router.base_url.remote())
    print(f"📡 Policy router fronting {len(backend_urls)} backend(s) at {base_url}")
    return router


def _build_advantage_estimator(master_config: MasterConfig) -> Any:
    """Build the advantage estimator from whichever algorithm's factory applies."""
    if is_ppo_run(master_config):
        # TODO(#2625): raw_reward passes this factory but yields no returns, so
        # the critic train would then fetch a column nobody wrote.
        from nemo_rl.algorithms.ppo import _create_advantage_estimator

        return _create_advantage_estimator(cast(PPOMasterConfig, master_config))
    else:
        from nemo_rl.algorithms.grpo import _create_advantage_estimator

        return _create_advantage_estimator(cast(GRPOMasterConfig, master_config))


def _build_retry_policy(master_config: MasterConfig) -> RolloutRetryPolicy:
    """Translate ``async_rl.rollout_failure`` into the rollout layer's policy object."""
    failure_config = master_config.async_rl.rollout_failure
    return RolloutRetryPolicy(
        max_infra_attempts=failure_config.max_infra_attempts_per_prompt,
        max_data_attempts=failure_config.max_data_attempts_per_prompt,
        backoff_base_s=failure_config.backoff_base_s,
        max_backoff_s=failure_config.max_backoff_s,
        max_skipped_prompts=failure_config.max_skipped_prompts,
        max_consecutive_dropped_prompts=failure_config.max_consecutive_dropped_prompts,
        max_gym_row_attempts=failure_config.nemo_gym.max_row_attempts,
    )


_T = TypeVar("_T")


def _start_on_daemon_thread(fn: Callable[[], _T], name: str) -> Future[_T]:
    """Run ``fn`` on a new daemon thread and return a future for its result.

    A ``ThreadPoolExecutor`` worker is joined at interpreter exit, so a task left
    running by a failed setup (such as a rendezvous waiting on a dead peer) would
    keep the process alive; a daemon thread does not.
    """
    future: Future[_T] = Future()

    def run() -> None:
        if not future.set_running_or_notify_cancel():
            return
        try:
            future.set_result(fn())
        except BaseException as error:
            future.set_exception(error)

    threading.Thread(target=run, name=name, daemon=True).start()
    return future


def _start_communicator_early(
    generation_backend: str, *, colocated: bool, has_teachers: bool
) -> bool:
    """Whether the refit communicator may start as soon as the trainer and generation builds return.

    Only non-colocated vLLM without OPD teachers: the teacher LM-head load runs collectives on
    the student workers that must not interleave with the refit metadata collectives.
    """
    return generation_backend == "vllm" and not colocated and not has_teachers


def _load_opd_full_teacher_lm_heads(
    trainer: Any,
    teacher_worker_groups: dict[str, Any],
) -> None:
    """Load every unique teacher's LM head onto each student worker.

    One RPC per unique checkpoint (``TeacherWorkerGroup.teacher_index``,
    assigned by ``create_teacher_worker_groups``), so the student ends up with
    one LM-head shard per teacher, keyed by that same index -- the key every
    row's ``OPD_FULL_TEACHER_INDEX_FIELD`` tag resolves against at training
    time (see ``reconstruct_opd_full_teacher_logits``).

    Callers gate this on the ``hidden_states`` payload; the ``logits`` payload
    ships the projected distribution and needs no teacher LM head.

    Args:
        trainer: The driver-side policy whose workers hold the student model.
        teacher_worker_groups: Deduplicated teacher groups, keyed by primary alias.
    """
    # teacher_worker_groups already holds one entry per physical teacher
    # (aliases sharing a checkpoint were deduplicated upstream), so this only
    # re-keys it by the index rows are tagged with, to walk the teachers in a
    # stable index order below.
    teachers_by_index: dict[int, Any] = {
        teacher.teacher_index: teacher for teacher in teacher_worker_groups.values()
    }
    for teacher_index in sorted(teachers_by_index):
        teacher = teachers_by_index[teacher_index]
        # Resolution happens on the student workers, not here: validate_model_paths
        # imports megatron.bridge at module scope, and only the Megatron worker
        # actors get the mcore extra.
        results = ray.get(
            trainer.worker_group.run_all_workers_single_data(
                "load_opd_full_teacher_lm_head",
                teacher_path_config=cast(PolicyConfig, teacher.cfg),
                teacher_index=teacher_index,
            )
        )
        print(
            f"  ✓ Loaded opd_full teacher LM head [index={teacher_index}, "
            f"alias={teacher.alias!r}] from {results[0]}",
            flush=True,
        )


def _move_synchronizer_to_refit_actor(
    weight_synchronizer: WeightSynchronizer, generation: Any
) -> WeightSynchronizer:
    """Hand an initialized synchronizer to a RefitActor (async_rl.refit_actor.enabled).

    Done after ``init_communicator`` and the setup-time refit, so setup itself is
    unchanged; from here on every call goes through the returned proxy. The supported
    transports are checked from config by ``validate_single_controller_config``.
    """
    remote = RemoteWeightSynchronizer(weight_synchronizer, generation)
    generation.weight_synchronizer = remote
    print(
        f"  refit actor: {type(weight_synchronizer).__name__} runs in a separate "
        "RefitActor",
        flush=True,
    )
    return remote


def _trainer_warmup_skip_reason(
    master_config: MasterConfig, *, is_ppo: bool, opd: bool, steps_left: bool
) -> Optional[str]:
    """Why the trainer warm-up does not apply to this run, or None if it does."""
    policy_config = master_config.policy
    if not (
        "megatron_cfg" in policy_config and policy_config["megatron_cfg"]["enabled"]
    ):
        return "the trainer is not Megatron"
    if policy_config["generation"]["colocated"]["enabled"]:
        return "generation shares the trainer's GPUs"
    if is_ppo:
        return "PPO steps are not covered"
    if opd:
        return "on-policy distillation is not covered"
    if master_config.loss_fn.score_centering:
        return "score centering is not covered"
    if sampler_replay_enabled(policy_config["generation"]):
        return "sampler replay is not covered"
    if not steps_left:
        return "no train step is left"
    return None


def _trainer_warmup_kwargs(
    master_config: MasterConfig, *, current_step: int
) -> Optional[dict[str, Any]]:
    """Arguments for warmup_first_pass, or None when the warm-up does not run."""
    warmup_cfg = master_config.async_rl.trainer_warmup
    if not warmup_cfg.enabled:
        return None
    stage_cfg = AdvantageStageConfig.from_master_config(master_config)
    reason = _trainer_warmup_skip_reason(
        master_config,
        is_ppo=stage_cfg.is_ppo,
        opd=stage_cfg.teacher_logprobs_required,
        steps_left=current_step < stage_cfg.algo.max_num_steps,
    )
    if reason is not None:
        print(f"  ⚠ Trainer warm-up skipped: {reason}.", flush=True)
        return None
    return {
        "train_fields": stage_cfg.train_fields(master_config),
        "run_logprobs": stage_cfg.policy_logprobs_required,
        "seqlens": warmup_cfg.seqlens,
    }


def _dump_loss_outputs(master_config: MasterConfig, *, opd_full: Any) -> bool:
    """Whether the loss returns its per-row outputs for the training-data dump."""
    return (
        master_config.async_rl.log_full_train_data
        and opd_full is None
        and not (
            is_ppo_run(master_config) and algo_config(master_config).ppo_epochs > 1
        )
    )


def _build_loss_fn(master_config: MasterConfig) -> ClippedPGLossFn:
    """Build the policy loss of a SingleController run from its config.

    The SingleController check of tests/unit/test_config_validation.py calls it too, so the
    check builds the loss as training does.
    """
    algo_cfg = algo_config(master_config)
    opd_full = opd_module.get_opd_full_config(master_config)
    dump_loss_outputs = _dump_loss_outputs(master_config, opd_full=opd_full)
    return ClippedPGLossFn(
        master_config.loss_fn,
        use_fused_linear_logprobs=uses_fused_linear_logprobs(master_config.policy),
        opd_full=opd_full,
        seq_logprob_error_threshold=algo_cfg.seq_logprob_error_threshold,
        return_curr_logprobs=dump_loss_outputs,
        return_seq_logprob_error=dump_loss_outputs,
    )


def setup_single_controller(
    master_config: MasterConfig,
    tokenizer: PreTrainedTokenizerBase,
    *,
    processor: Optional[AutoProcessor] = None,
    partition_id: str = "rollout_data",
    simulator: Optional[SimulatorConfig] = None,
) -> tuple[SingleControllerActorArgs, SetupTimingMetrics]:
    """Build the full SC actor args driver-side.

    Args:
        master_config: SC MasterConfig.
        tokenizer: Tokenizer used by the policy.
        processor: Optional AutoProcessor for VLM paths.
        partition_id: TQ partition the rollout writer + sampler share.
        simulator: Settings of a simulator run
            (examples/run_single_controller_simulator.py), or None for a
            training run. With the ``no_op`` train backend no trainer is built:
            every node is an inference node, a ``NoOpTrainer`` bootstraps the
            data plane, and the refit is a ``NoOpWeightSynchronizer``.

    Returns:
        A tuple of (pre-built SC actor args, driver-side per-phase timings
        logged by the SC actor).
    """
    validate_single_controller_config(master_config)
    if simulator is not None:
        validate_simulator_config(master_config, simulator)
    no_op_trainer = simulator is not None and simulator.uses_no_op_trainer
    if not no_op_trainer:
        # Fail on GPU budgets that cannot fit before loading data or starting
        # environments (a reward-model env claims its GPUs as soon as it starts).
        _student_room(master_config)

    generation_config = master_config.policy["generation"]
    # Normalize the optional request count once before partitions/workers start.
    top_logprobs = generation_config.setdefault("top_logprobs", 0)
    if top_logprobs > 0:
        vllm_config = cast(VllmConfig, generation_config)
        vllm_kwargs = vllm_config.setdefault("vllm_kwargs", {})
        cap = vllm_kwargs.get("max_logprobs")
        if cap is None or (cap != -1 and cap < top_logprobs):
            vllm_kwargs["max_logprobs"] = top_logprobs
    resolved_reward_penalty_config = resolve_reward_penalty_config(
        master_config.reward_penalties,
        tokenizer,
        thinking_tags=get_nemo_gym_thinking_tags(master_config.env),
    )

    # short names for config sections
    algo_cfg = algo_config(master_config)
    dp_config = master_config.data_plane
    policy_config = master_config.policy
    generation_config = policy_config["generation"]
    data_config = master_config.data
    use_multiple_dataloader = data_config.get("use_multiple_dataloader", False)

    # Validate every LoRA rollout representation and materialize native vLLM
    # settings before generation and trainer are constructed concurrently.
    configure_lora_refit(policy_config)
    # Only GRPO has end-to-end coverage here; the other algorithms warn.
    if is_ppo_run(master_config):
        nvfp4_entry_point = "single_controller_ppo"
    elif opd_module.is_opd_enabled(master_config):
        nvfp4_entry_point = "single_controller_distillation"
    else:
        nvfp4_entry_point = "single_controller"
    normalize_nvfp4_pertoken_policy_config(policy_config, entry_point=nvfp4_entry_point)

    # Every nccl_reshard precondition, checked once, here, before any GPU work.
    #
    # This guard existed but had exactly one production caller -- grpo.setup -- which the
    # single-controller path does not go through: run_single_controller goes straight
    # to setup_single_controller. So on SC none of it was enforced, and a config violating
    # e.g. colocated.enabled or enable_eplb got as far as the first refit before anything
    # noticed. This PR makes that worse rather than better: recovery rebuilds the reshard
    # communicators, so a bad config now has a second, later chance to fail.
    #
    # Deliberately after validate_single_controller_config, so the SC-specific errors a
    # reader is more likely to have caused come first.
    if generation_config.get("refit_transport") == "nccl_reshard":
        from nemo_rl.weight_sync.nccl_reshard_utils import (
            check_nccl_reshard_refit_support,
        )

        check_nccl_reshard_refit_support(master_config)

    if dp_config is None or not dp_config.get("enabled", False):
        raise ValueError(
            "single_controller_utils.setup requires "
            "master_config.data_plane.enabled=True. The async-RL "
            "SingleController path is built on the TransferQueue data plane."
        )
    if algo_cfg.use_dynamic_sampling:
        if not sampler_supports_transactional_admission(master_config.async_rl.sampler):
            raise ValueError(
                "Dynamic sampling requires TransactionalAdmissionSampler: the admission "
                "wait must permit filtering-pool refill outside checkpoint mutations."
            )
    data_plane_checkpointing_supported = data_plane_supports_checkpointing(dp_config)
    rollout_checkpoint_cfg = master_config.rollout_checkpointing
    snapshots_enabled = rollout_snapshots_enabled(master_config)
    if master_config.rollout_recovery.turn_checkpointing_enabled:
        recovery_target = master_config.rollout_recovery.target_level.value
        if generation_config["backend"] != "vllm":
            raise NotImplementedError(
                f"rollout_recovery.target_level={recovery_target!r} currently "
                "supports only "
                "the vllm generation backend; "
                f"got {generation_config['backend']!r}"
            )
        if not should_use_nemo_gym(master_config):
            raise ValueError(
                f"rollout_recovery.target_level={recovery_target!r} requires "
                "the NeMo-Gym "
                "rollout path (env.should_use_nemo_gym=true)"
            )
        if (
            rollout_checkpoint_cfg.snapshot_attempt_interval_s is None
            and not rollout_checkpoint_cfg.snapshot_on_trainer_checkpoint
            and master_config.checkpointing.checkpoint_must_save_by is None
        ):
            raise ValueError(
                f"rollout_recovery.target_level={recovery_target!r} would never save "
                "environment state: set "
                "rollout_checkpointing.snapshot_on_trainer_checkpoint=true, "
                "rollout_checkpointing.snapshot_attempt_interval_s, or "
                "checkpointing.checkpoint_must_save_by"
            )
        if not master_config.token_capture.enabled:
            raise ValueError(
                f"rollout_recovery.target_level={recovery_target!r} requires "
                "token_capture.enabled=true"
            )
        if rollout_checkpoint_cfg.restore_mode != "latest":
            raise ValueError(
                f"rollout_recovery.target_level={recovery_target!r} requires "
                "rollout_checkpointing.restore_mode='latest'"
            )
    if (
        master_config.checkpointing.save_data_plane or snapshots_enabled
    ) and not data_plane_checkpointing_supported:
        raise NotImplementedError(
            "SingleController data-plane checkpointing is not supported for "
            f"data_plane.backend={dp_config['backend']!r}."
        )
    if master_config.checkpointing.enabled:
        sampler_supports_replay_recovery = sampler_supports_buffer_checkpoint(
            master_config.async_rl.sampler
        )
        # msc:// checkpoints cannot hold data-plane snapshots, so the replay-capable
        # sampler falls back to the same cursor-only recovery as the others.
        checkpoint_dir_is_msc = is_msc_path(master_config.checkpointing.checkpoint_dir)
        if (
            sampler_supports_replay_recovery
            and not master_config.checkpointing.save_data_plane
            and not checkpoint_dir_is_msc
        ):
            error_message = (
                "SingleController checkpointing with a replay-checkpoint-capable "
                "sampler requires checkpointing.save_data_plane=true so "
                "completed, unconsumed rollouts are recoverable."
            )
            if not data_plane_checkpointing_supported:
                error_message += (
                    f" The configured data_plane.backend={dp_config['backend']!r} "
                    "does not support data-plane checkpointing; use "
                    "data_plane.backend='simple' or set "
                    "checkpointing.enabled=false."
                )
            raise ValueError(error_message)
        if not sampler_supports_replay_recovery or checkpoint_dir_is_msc:
            reason = " with an msc:// checkpoint_dir" if checkpoint_dir_is_msc else ""
            warnings.warn(
                f"Sampler {master_config.async_rl.sampler.name!r} cannot recover "
                f"completed buffered rollouts{reason}. On resume, the dataloader "
                "cursor is restored while buffered prompt groups are discarded.",
                UserWarning,
                stacklevel=2,
            )

    assert generation_config is not None, (
        "single_controller_utils.setup requires policy.generation in master_config"
    )

    telemetry_interval_s = master_config.rollout_checkpointing.telemetry_interval_s
    if telemetry_interval_s is not None:
        generation_backend = generation_config["backend"]
        if generation_backend != "vllm":
            warnings.warn(
                "rollout_checkpointing.telemetry_interval_s is enabled with "
                f"policy.generation.backend={generation_backend!r}. Canonical "
                "rollout telemetry will be recorded, but vLLM token, request, "
                "and KV-cache signals are unavailable for this backend.",
                stacklevel=2,
            )
        else:
            vllm_cfg = cast(dict[str, Any], generation_config)["vllm_cfg"]
            if not vllm_cfg.get("enable_vllm_metrics_logger"):
                warnings.warn(
                    "rollout_checkpointing.telemetry_interval_s is enabled, but "
                    "policy.generation.vllm_cfg.enable_vllm_metrics_logger is "
                    "false. Canonical rollout telemetry will be recorded, but "
                    "vLLM token, request, and KV-cache signals will be absent.",
                    stacklevel=2,
                )
            elif not vllm_cfg["async_engine"]:
                warnings.warn(
                    "rollout_checkpointing.telemetry_interval_s and "
                    "policy.generation.vllm_cfg.enable_vllm_metrics_logger are "
                    "enabled, but vLLM metric collection requires "
                    "policy.generation.vllm_cfg.async_engine=true. Canonical "
                    "rollout telemetry will be recorded, but vLLM token, request, "
                    "and KV-cache signals will be absent.",
                    stacklevel=2,
                )

    if (
        opd_module.is_opd_enabled(master_config)
        and processor is not None
        and not master_config.token_capture.enabled
    ):
        raise ValueError(
            "SingleController multimodal MOPD requires token_capture.enabled=true "
            "to reuse the rollout's captured media for teacher scoring."
        )

    checkpointing_pretrained = master_config.checkpointing.pretrained_checkpoint
    if checkpointing_pretrained is not None:
        policy_config["pretrained_checkpoint"] = checkpointing_pretrained

    # Token capture: validate the supported combination loudly at setup
    # (NeMo-Gym rollout path; vLLM with async_engine=true, or Megatron with
    # expose_http_server=true). The serving worker's venv already carries
    # nemo_gym for both backends (see ACTOR_ENVIRONMENTS in
    # nemo_rl/distributed/actor_environments.py), so nothing here needs to
    # change the worker's environment.
    token_capture_cfg = master_config.token_capture
    if (
        generation_config["backend"] == "megatron"
        and router_replay_enabled(master_config.policy)
        and not token_capture_cfg.enabled
    ):
        raise ValueError(
            "Megatron router replay requires token_capture.enabled=true so "
            "MInf routing indices can be joined with Gym lineage"
        )
    capture_media = token_capture_cfg.enabled and processor is not None
    # The driver picks the media family from the processor; the serving workers
    # only confirm that their engine built the matching processor.
    media_family = media_capture_family(processor) if capture_media else None
    generation_prefix_cuts_enabled = (
        master_config.rollout_recovery.generation_prefix_cuts_enabled
    )
    if capture_media:
        if media_family is None:
            raise ValueError(
                "VLM token capture supports the Nemotron Omni and Pixtral (Mistral3) "
                f"processors; got {type(processor).__name__}"
            )
        if media_family == "pixtral":
            # The vLLM worker captures Pixtral images, but no learner reads that
            # captured layout yet.
            raise ValueError("Pixtral (Mistral3) media capture has no learner yet")
        if not policy_config["megatron_cfg"]["enabled"]:
            raise ValueError(
                "Omni media token capture currently requires the Megatron learner"
            )
        if token_capture_cfg.defer_routed_experts_to_policy:
            raise ValueError("VLM token capture requires direct router replay assembly")
    if (
        token_capture_cfg.enabled
        and token_capture_cfg.defer_routed_experts_to_policy
        and not router_replay_enabled(master_config.policy)
    ):
        raise ValueError(
            "token_capture.defer_routed_experts_to_policy requires "
            "policy.router_replay.enabled=true"
        )
    if master_config.rollout_recovery.prefix_writers > 1 and not (
        generation_prefix_cuts_enabled
        and dp_config is not None
        and dp_config["impl"] == "transfer_queue"
    ):
        raise ValueError(
            "rollout_recovery.prefix_writers > 1 applies only to "
            "rollout_recovery.target_level='prefix' with "
            "data_plane.impl='transfer_queue'; elsewhere no writer actor runs. Got "
            f"prefix_writers={master_config.rollout_recovery.prefix_writers}, "
            f"target_level={master_config.rollout_recovery.target_level.value!r}, "
            f"data_plane.impl={None if dp_config is None else dp_config['impl']!r}"
        )
    if snapshots_enabled:
        if not master_config.checkpointing.enabled:
            raise ValueError(
                "rollout checkpointing requires checkpointing.enabled=true"
            )
        if not master_config.checkpointing.save_data_plane:
            raise ValueError(
                "rollout checkpointing requires checkpointing.save_data_plane=true"
            )
        if not token_capture_cfg.enabled:
            raise ValueError(
                "rollout checkpointing currently requires token_capture.enabled=true"
            )
        if not sampler_supports_buffer_checkpoint(master_config.async_rl.sampler):
            raise ValueError(
                "rollout checkpointing requires a sampler that supports "
                "replay-buffer recovery"
            )
        if not sampler_supports_training_claims(master_config.async_rl.sampler):
            raise ValueError(
                "rollout checkpointing requires a sampler that explicitly "
                "supports training-claim ownership"
            )
        if (
            rollout_checkpoint_cfg.snapshot_attempt_interval_s is not None
            and master_config.checkpointing.save_period != 1
        ):
            warnings.warn(
                "rollout checkpointing is enabled with "
                f"checkpointing.save_period={master_config.checkpointing.save_period}; "
                "periodic rollout snapshots can only be saved while a matching "
                "trainer checkpoint exists. Set checkpointing.save_period=1 for "
                "continuous post-step coverage.",
                UserWarning,
                stacklevel=2,
            )
    if token_capture_cfg.enabled:
        if not should_use_nemo_gym(master_config):
            raise ValueError(
                "token_capture.enabled requires the NeMo-Gym rollout path "
                "(env.should_use_nemo_gym=true) — the ledger lives in Gym's "
                "policy model server"
            )
        if (
            capture_media
            and not is_ppo_run(master_config)
            and master_config.grpo.deduplicate_multimodal_data
        ):
            raise ValueError(
                "token_capture.enabled does not support "
                "grpo.deduplicate_multimodal_data=true: capture rows carry "
                "their own media"
            )
        generation_config_dict = cast(dict[str, Any], generation_config)
        generation_backend = generation_config["backend"]
        if generation_backend == "vllm":
            if not generation_config_dict["vllm_cfg"]["async_engine"]:
                raise ValueError(
                    "token_capture.enabled requires "
                    "policy.generation.vllm_cfg.async_engine=true (the capture "
                    "host is the worker's in-process HTTP server)"
                )
        elif generation_backend == "megatron":
            if not generation_config_dict["mcore_generation_config"][
                "expose_http_server"
            ]:
                raise ValueError(
                    "Megatron token capture requires policy.generation."
                    "mcore_generation_config.expose_http_server=true"
                )
        elif generation_backend == "trtllm":
            if capture_media:
                raise NotImplementedError("TRT-LLM token capture is text-only")
        else:
            raise AssertionError(
                f"Unexpected token capture backend: {generation_backend}"
            )

        # Fill the derived ledger-hosting fields (see TokenCaptureConfig):
        # a per-run control-plane bearer token,
        # the capture directory each Gym actor's servers share on its node,
        # and the capture-host backend.
        token_capture_cfg.generation_backend = (
            "dynamo" if dynamo_enabled(generation_config) else generation_backend
        )
        if token_capture_cfg.control_auth_token is None:
            # Deferred import: only needed on the capture path.
            import secrets

            token_capture_cfg.control_auth_token = secrets.token_hex(32)
        if token_capture_cfg.capture_dir is None:
            token_capture_cfg.capture_dir = _default_token_capture_dir()

    # Resolved once here so the student workers and the teacher worker group
    # (which deep-copies this config) read the same settings. Absent means the
    # feature is off; workers must not re-derive a default.
    opd_full_config = opd_module.get_opd_full_config(master_config)
    if opd_full_config is not None:
        # model_dump() is typed dict[str, Any], so the envelope is assembled here
        # and cast: OnPolicyDistillationFullConfig stays the single source of the
        # keys and their defaults, and OnPolicyDistillationFullTransport mirrors
        # it for the workers that read it.
        policy_config["on_policy_distillation_full"] = cast(
            OnPolicyDistillationFullTransport,
            {
                **opd_full_config.model_dump(),
                "payload_field": opd_module.opd_full_payload_field(opd_full_config),
                "teacher_index_field": opd_module.opd_full_teacher_index_field(
                    opd_full_config
                ),
            },
        )

    set_seed(algo_cfg.seed)

    # ==========================
    # Checkpointing
    # ==========================
    checkpointer = CheckpointManager(master_config.checkpointing)
    # No-op trainer runs start fresh even when training checkpoints already exist.
    trainer_checkpoint_path = (
        None if no_op_trainer else checkpointer.get_latest_checkpoint_path()
    )
    loaded_state = cast(
        Optional[dict[str, Any]],
        checkpointer.load_training_info(trainer_checkpoint_path),
    )
    save_state = _get_grpo_save_state(loaded_state)
    weights_path, optimizer_path = checkpointer.get_resume_paths(
        trainer_checkpoint_path
    )
    if is_ppo_run(master_config):
        # Only a fresh run reads this; a resume ignores it and restores the critic
        # from its own checkpoint, so the key can stay in the config.
        warm_start = (
            master_config.ppo.warm_start_value_checkpoint
            if trainer_checkpoint_path is None
            else None
        )
        if warm_start is not None:
            validate_warm_start_checkpoint(warm_start)
            print(f"🔥 Warm-starting the value model from {warm_start} (weights only)")
        value_weights_path, value_optimizer_path = checkpointer.get_resume_paths(
            trainer_checkpoint_path or warm_start,
            model_component="value",
        )
        if warm_start is not None:
            # The seed's Adam state and LR-scheduler step count belong to the run
            # that produced it, so the critic rebuilds both -- only the weights
            # carry over.
            value_optimizer_path = None

    restore_mode = rollout_checkpoint_cfg.restore_mode
    recovery_checkpoint_path = trainer_checkpoint_path
    bootstrap_anchor = checkpointer.checkpoint_dir / BOOTSTRAP_DIRNAME
    needs_bootstrap_identity = trainer_checkpoint_path is None and snapshots_enabled
    bootstrap_identity = (
        bootstrap_compatibility_identity(master_config)
        if needs_bootstrap_identity
        else None
    )
    bootstrap_digest = (
        bootstrap_identity.fingerprint() if bootstrap_identity is not None else None
    )
    resolved_snapshot = None
    restored_trainer_version = (
        save_state.trainer_version
        if save_state.trainer_version is not None
        else save_state.current_step
    )
    snapshot_resolution_started = time.monotonic()
    if (
        trainer_checkpoint_path is not None
        and snapshots_enabled
        and restore_mode == "latest"
    ):
        resolved_snapshot = resolve_latest_snapshot(
            Path(trainer_checkpoint_path),
            expected_train_step=save_state.current_step,
            expected_trainer_version=restored_trainer_version,
            expected_bootstrap_fingerprint=None,
        )
    elif trainer_checkpoint_path is None:
        if snapshots_enabled:
            assert bootstrap_digest is not None
            assert bootstrap_identity is not None
            if bootstrap_anchor.is_dir():
                validate_bootstrap_anchor(
                    bootstrap_anchor,
                    identity=bootstrap_identity,
                )
                if restore_mode == "trainer_checkpoint":
                    raise ValueError(
                        "rollout_checkpointing.restore_mode='trainer_checkpoint' "
                        "cannot start a fresh bootstrap lineage because checkpoint "
                        f"state already exists at {bootstrap_anchor}. Use "
                        "restore_mode='latest' to recover it or choose a new "
                        "checkpoint_dir. Existing checkpoint state was not modified."
                    )
        if snapshots_enabled and restore_mode == "latest" and bootstrap_anchor.is_dir():
            resolved_snapshot = resolve_latest_snapshot(
                bootstrap_anchor,
                expected_train_step=0,
                expected_trainer_version=0,
                expected_bootstrap_fingerprint=bootstrap_digest,
            )
    snapshot_resolution_seconds = time.monotonic() - snapshot_resolution_started
    if resolved_snapshot is not None:
        recovery_checkpoint_path = str(resolved_snapshot.path)
        save_state.current_epoch = resolved_snapshot.manifest.current_epoch
        save_state.sampler_dispatch_index = (
            resolved_snapshot.manifest.sampler_dispatch_index
        )
        if resolved_snapshot.manifest.next_nemo_gym_task_index is not None:
            save_state.next_nemo_gym_task_index = (
                resolved_snapshot.manifest.next_nemo_gym_task_index
            )
        print(
            f"📦 Selected rollout recovery snapshot: {recovery_checkpoint_path}",
            flush=True,
        )
    elif restore_mode == "trainer_checkpoint" and trainer_checkpoint_path:
        print(
            "📦 Restoring rollout state from the durable trainer checkpoint "
            f"without considering newer periodic snapshots: {trainer_checkpoint_path}",
            flush=True,
        )
    if use_multiple_dataloader and recovery_checkpoint_path is not None:
        if is_msc_path(recovery_checkpoint_path):
            raise RuntimeError(
                "Multiple dataloader resume requires a POSIX checkpoint; "
                f"msc:// is unsupported: {recovery_checkpoint_path!r}."
            )
        if not master_config.checkpointing.load_replay_buffer:
            raise RuntimeError(
                "Multiple dataloader resume requires "
                "checkpointing.load_replay_buffer=true."
            )

    recovery_path = (
        Path(recovery_checkpoint_path) if recovery_checkpoint_path is not None else None
    )
    if use_multiple_dataloader and recovery_path is not None:
        missing = [
            name
            for name in (
                REPLAY_BUFFER_METADATA_FILENAME,
                ROLLOUT_RECOVERY_STATE_FILENAME,
            )
            if not (recovery_path / name).is_file()
        ]
        if missing:
            raise RuntimeError(
                f"Multiple dataloader resume from {recovery_path} requires native "
                f"replay metadata and a rollout recovery ledger; missing: {', '.join(missing)}."
            )
    has_rollout_checkpoint_payload = recovery_path is not None and (
        (recovery_path / REPLAY_BUFFER_METADATA_FILENAME).is_file()
        or (recovery_path / ROLLOUT_RECOVERY_STATE_FILENAME).is_file()
    )
    rollout_checkpoint_load_metrics: Optional[dict[str, float]] = (
        {"snapshot_resolution_seconds": snapshot_resolution_seconds}
        if has_rollout_checkpoint_payload
        else None
    )

    # ==========================
    # Setup Dataset & Environments
    # ==========================
    use_nemo_gym = should_use_nemo_gym(master_config)
    mask_sample_rules = parse_mask_sample_rules(master_config.env)
    if mask_sample_rules and not use_nemo_gym:
        # The rules read fields of the NeMo-Gym response; the native rollout
        # path has none, so they would silently mask nothing.
        raise ValueError(
            "env.mask_sample_rules requires the NeMo-Gym rollout path "
            "(env.should_use_nemo_gym=true)."
        )
    data_tokenizer = processor if processor is not None else tokenizer
    is_vlm = processor is not None
    # Backend settings checks are pure config: run them before anything builds.
    resolve_generation_class(generation_config).validate_settings(master_config)

    validation_enabled = (
        algo_cfg.val_period > 0 or algo_cfg.val_at_start or algo_cfg.val_at_end
    )

    def _load_data() -> tuple[
        Any,
        Any,
        dict[str, EnvironmentInterface],
        StatefulDataLoader | MultipleDataloaderWrapper,
        dict[str, EnvironmentInterface],
        StatefulDataLoader | None,
    ]:
        """Load the datasets, build the dataloader, and clamp max_num_steps to it.

        Megatron's train_iters is left to the caller: on the overlapped path a
        trainer build on another thread is reading that config while this runs.

        Returns:
            A tuple of (training dataset, validation dataset, env handles,
            training dataloader, validation environment handles, validation dataloader).
        """
        train_env_handles: dict[str, EnvironmentInterface] = {}
        val_env_handles: dict[str, EnvironmentInterface] = {}
        if use_nemo_gym:
            # NeMo-Gym creates the env actor outside setup_response_data; we wire
            # it in after generation is up (it needs the OpenAI server URLs).
            response_data = setup_response_data(
                data_tokenizer, data_config, env_configs=None, is_vlm=is_vlm
            )
            assert len(response_data) == 2
            train_dataset, val_dataset = response_data
        else:
            response_data = setup_response_data(
                data_tokenizer,
                data_config,
                env_configs=master_config.env,
                is_vlm=is_vlm,
            )
            assert len(response_data) == 4
            train_dataset, val_dataset, train_env_handles, val_env_handles = (
                response_data
            )
        dataloader_load_started = time.monotonic()
        if recovery_checkpoint_path is not None:
            print(
                f"📦 Restoring dataloader state from checkpoint: {recovery_checkpoint_path}"
            )
        train_dataloader = _build_training_dataloader(
            train_dataset,
            data_config,
            num_prompts_per_step=algo_cfg.num_prompts_per_step,
            recovery_checkpoint_path=recovery_checkpoint_path,
        )
        if (
            recovery_checkpoint_path is not None
            and rollout_checkpoint_load_metrics is not None
        ):
            rollout_checkpoint_load_metrics["dataloader_load_seconds"] = (
                time.monotonic() - dataloader_load_started
            )

        if not isinstance(train_dataloader, MultipleDataloaderWrapper):
            _clamp_max_num_steps(master_config, train_dataloader)
        if validation_enabled and (val_dataset is None or len(val_dataset) == 0):
            raise ValueError(
                "SingleController validation requires a nonempty validation dataset"
            )
        val_dataloader = None
        if validation_enabled:
            val_dataloader = StatefulDataLoader(
                val_dataset,
                batch_size=algo_cfg.val_batch_size,
                shuffle=False,
                collate_fn=rl_collate_fn,
                num_workers=data_config["num_workers"],
            )
        return (
            train_dataset,
            val_dataset,
            train_env_handles,
            train_dataloader,
            val_env_handles,
            val_dataloader,
        )

    # Loading a large dataset is minutes of single-threaded parsing on the driver,
    # and on the NeMo-Gym + vLLM + non-colocated path no worker build needs it:
    # generation and Gym need only URLs and the tokenizer, and the trainer needs only
    # Megatron's train_iters. That is max_num_steps clamped to max_num_epochs *
    # len(dataloader), and the clamp only binds when a run asks for more steps than
    # its data holds. So on that path the trainer is built with the unclamped value,
    # the dataset loads while all three build, and the trainer is rebuilt if the
    # clamp changed train_iters (unless the load beats _TRAINER_BUILD_DATASET_WAIT_S).
    # Every other path and every resume keeps the original order, except real quant:
    # its vLLM is built from the trainer's ModelOpt export config, so the trainer
    # builds first and the dataset loads up front, as in grpo.py.
    real_quant = generation_config["backend"] == "vllm" and bool(
        generation_config.get("real_quant")
    )
    overlap_dataset_load = (
        use_nemo_gym
        and not real_quant
        and generation_config["backend"] == "vllm"
        and not generation_config["colocated"]["enabled"]
        # A resume restores Megatron's LR scheduler, which asserts that its saved
        # horizon equals train_iters; only the clamped value is known to match.
        and trainer_checkpoint_path is None
    )
    preloaded_training_data: Optional[
        tuple[
            Any,
            Any,
            dict[str, EnvironmentInterface],
            StatefulDataLoader | MultipleDataloaderWrapper,
            dict[str, EnvironmentInterface],
            StatefulDataLoader | None,
        ]
    ] = None
    speculative_train_iters: Optional[tuple[Optional[int], Optional[int]]] = None
    if overlap_dataset_load:
        _maybe_inject_megatron_train_iters(master_config)
        speculative_train_iters = _megatron_train_iters(master_config)
    else:
        preloaded_training_data = _load_data()
        _maybe_inject_megatron_train_iters(master_config)

    # ==========================
    # Setup Clusters & Workers
    # ==========================
    setup_start_time = time.perf_counter()
    setup_timing_metrics = SetupTimingMetrics()

    # Create clusters
    if no_op_trainer:
        # Every node serves generation: there is no trainer to hand GPUs to.
        train_cluster = None
        value_cluster = None
        inference_cluster = _build_inference_only_cluster(master_config)
        teacher_segment_topology = None
    else:
        train_cluster, inference_cluster, value_cluster, teacher_segment_topology = (
            _build_clusters(master_config)
        )
    dedicated_value = value_cluster is not None
    colocated = generation_config["colocated"]["enabled"]
    segment_size = master_config.cluster.segment_size

    # Claim constrained training nodes before unconstrained inference or Gym
    # tasks can consume them. This matters when inference topology alignment
    # falls back while the training cluster remains topology-constrained.
    if train_cluster is not None and value_cluster is not None:
        reserve_disjoint_clusters(train_cluster, value_cluster)
    elif not colocated and segment_size is not None and train_cluster is not None:
        train_cluster.get_placement_groups()

    # Claim teacher placement groups before deferred generation starts NeMo-Gym,
    # whose resource servers may otherwise opportunistically consume those GPUs.
    teacher_clusters: dict[str, RayVirtualCluster] = {}
    if opd_module.is_non_colocated_teachers_enabled(master_config):
        t0 = time.perf_counter()
        teacher_clusters = opd_module.reserve_teacher_clusters(
            master_config,
            segment_size=segment_size,
            teacher_segment_topology=teacher_segment_topology,
        )
        setup_timing_metrics.teacher_reservation_time_s = time.perf_counter() - t0

    # NIXL units with storage_unit_placement=inference read the inference
    # placement groups when TQ bootstraps inside the trainer build, which runs
    # in parallel with the generation build: reserve them first.
    from nemo_rl.data_plane.interfaces import backend_config

    if (
        inference_cluster is not None
        and not colocated
        and dp_config["backend"] == "nixl"
        and backend_config(dp_config).storage_unit_placement == "inference"
    ):
        inference_cluster.get_placement_groups()

    # Storage-unit plan, one Ray node ID per unit (None: units off). Made once,
    # after the train/teacher claims above, and used twice: TQ's bootstrap in
    # the trainer pins SimpleStorageUnits to it, and start_storage_units below
    # starts the Mooncake units on it.
    from nemo_rl.data_plane.mooncake_storage_unit import (
        plan_storage_unit_nodes,
        start_storage_units,
    )

    clusters_by_name: dict[str, RayVirtualCluster] = {}
    if train_cluster is not None:
        clusters_by_name["train"] = train_cluster
    if inference_cluster is not None:
        clusters_by_name["inference"] = inference_cluster
    if value_cluster is not None:
        clusters_by_name["value"] = value_cluster
    clusters_by_name.update(
        {f"teacher:{name}": c for name, c in teacher_clusters.items()}
    )
    storage_unit_node_ids = plan_storage_unit_nodes(dp_config, clusters_by_name)

    # Create build tasks for generation / trainer / (nemo-gym) workers
    build_tasks: dict[str, Callable[[], Any]] = {}
    generation = None
    defer_generation_model_load = False
    gen_reserve_time = 0.0
    # True when the Gym spinup needs URLs only a finished generation build reports
    # (TRT-LLM); the Gym task then waits on that build instead of reserving ahead.
    gym_waits_for_generation = False
    # Started inside the use_nemo_gym branch below, not here: main's parallel-build
    # restructure leaves `generation` as None at this point, and the router needs a
    # live generation to front. None is also the correct value whenever the router
    # is disabled or NeMo-Gym is not in play -- it is Gym that needs one stable URL.
    generation_router = None
    megatron_backend = generation_config["backend"] == "megatron"
    megatron_reserved_urls: list[str] = []
    megatron_port_holders: list[Any] = []
    reserved_http_server_ports = None
    weight_synchronizer: Optional[WeightSynchronizer] = None
    ppo_group_multiple, ppo_min_remaining_groups = (1, 0)
    grpo_group_multiple = 1
    if megatron_backend:
        generation_config["model_name"] = master_config.policy["model_name"]

    def _build_trainer_and_value(
        reserved_http_server_ports: Optional[dict[int, int]] = None,
    ) -> tuple[Any, Optional[TQValue], dict[str, float]]:
        """Build the trainer, then the critic when this is a PPO run.

        Shared workers load serially, with the policy offloaded while the critic
        loads. Dedicated value workers load onto their own cluster and both
        models remain resident.

        Args:
            reserved_http_server_ports: Pre-published OpenAI server ports keyed
                by trainer rank; only colocated Megatron passes them.

        Returns:
            A tuple of (TQPolicy trainer, TQValue critic or None, per-phase wall
            times keyed as "trainer_time" and "value_time").
        """
        nonlocal ppo_group_multiple, ppo_min_remaining_groups, grpo_group_multiple
        # Only the no-op trainer runs without a training cluster, and it
        # never calls this builder.
        assert train_cluster is not None, "building a trainer needs a train cluster"
        time_metrics: dict[str, float] = {}
        trainer, time_metrics["trainer_time"] = _build_trainer(
            train_cluster,
            master_config,
            tokenizer,
            processor,
            weights_path=weights_path,
            optimizer_path=optimizer_path,
            checkpointing=bool(
                recovery_checkpoint_path is not None
                or (
                    master_config.checkpointing.enabled
                    and master_config.checkpointing.save_data_plane
                )
            ),
            storage_unit_node_ids=storage_unit_node_ids,
            reserved_http_server_ports=reserved_http_server_ports,
        )
        if not is_ppo_run(master_config):
            policy_dp = trainer.sharding_annotations.get_axis_size("data_parallel")
            grpo_group_multiple = resolve_grpo_chunk_alignment(master_config, policy_dp)
            validate_automodel_grpo_chunk_alignment(master_config, policy_dp)
            automodel = master_config.policy.get("automodel_cfg")
            if automodel and automodel["enabled"]:
                if (
                    master_config.async_rl.min_groups_for_streaming_train
                    < algo_cfg.num_prompts_per_step
                    or policy_config["dynamic_batching"]["enabled"]
                    or algo_cfg.use_dynamic_sampling
                ):
                    trainer.run_all_workers_single_data("validate_sc_moe_gates")
                if is_lora_enabled(policy_config):
                    trainer.run_all_workers_single_data("validate_sc_lora")
            return trainer, None, time_metrics

        if not dedicated_value:
            trainer.offload_to_cpu()
        value, time_metrics["value_time"] = _build_value(
            value_cluster if value_cluster is not None else train_cluster,
            master_config,
            tokenizer,
            seed=algo_cfg.seed,
            weights_path=value_weights_path,
            optimizer_path=value_optimizer_path,
        )
        # Blocks on the critic's async Ray __init__.
        ppo_group_multiple, ppo_min_remaining_groups = resolve_ppo_chunk_alignment(
            master_config,
            trainer.sharding_annotations.get_axis_size("data_parallel"),
            value.sharding_annotations.get_axis_size("data_parallel"),
        )
        if dedicated_value:
            value.prepare_for_training()
        else:
            value.finish_training()
            trainer.prepare_for_training()
        return trainer, value, time_metrics

    def _build_no_op_trainer() -> tuple[Any, Optional[TQValue], dict[str, float]]:
        """Build the simulator's trainer stand-in.

        It bootstraps the TransferQueue controller exactly where TQPolicy would,
        so the connect-only clients built later find it.

        Returns:
            A tuple of (NoOpTrainer, None, per-phase wall time keyed "trainer_time").
        """
        t0 = time.perf_counter()
        trainer = NoOpTrainer(
            dp_cfg=dp_config,
            storage_unit_node_ids=storage_unit_node_ids,
        )
        return trainer, None, {"trainer_time": time.perf_counter() - t0}

    trainer_factory = (
        _build_no_op_trainer if no_op_trainer else _build_trainer_and_value
    )

    def _build_generation_then_trainer(
        defer_generation_model_load: bool, generation=None
    ) -> tuple[Any, Any, Optional[TQValue], dict[str, float]]:
        """Build generation then trainer (and critic) serially.

        Args:
            defer_generation_model_load: If True, generation is a pre-reserved handle and this call
                finishes its model load; if False, builds generation from scratch.
            generation: Pre-reserved generation handle when defer_generation_model_load=True; None otherwise.

        Returns:
            A tuple of (finalized generation object, TQPolicy trainer, TQValue
            critic or None, per-phase wall times keyed as "gen_time",
            "trainer_time" and "value_time").
        """
        time_metrics = {}

        # generation
        if defer_generation_model_load:
            generation, time_metrics["gen_time"] = _finish_deferred_generation(
                generation
            )
        else:
            generation, time_metrics["gen_time"] = _build_generation(
                inference_cluster, master_config
            )

        # trainer (+ critic when PPO)
        trainer, value, train_side_metrics = _build_trainer_and_value()
        time_metrics.update(train_side_metrics)

        return generation, trainer, value, time_metrics

    def _build_trainer_then_megatron_generation() -> tuple[
        Any, Any, Optional[TQValue], dict[str, float]
    ]:
        """Build the trainer (and critic), then colocated Megatron generation.

        Serial by construction: colocated generation wraps the trainer's policy, so the trainer
        must exist first; the reserved OpenAI port is adopted by the trainer's rank 0.

        Returns:
            A tuple of (MegatronGeneration, TQPolicy trainer, TQValue critic or
            None, per-phase wall times keyed as "gen_time", "trainer_time" and
            "value_time").
        """
        time_metrics = {}

        # Colocated Megatron generation serves from the trainer's workers, so
        # every frontend-hosting trainer rank adopts its pre-published socket.
        trainer, value, train_side_metrics = _build_trainer_and_value(
            reserved_http_server_ports=reserved_http_server_ports,
        )
        time_metrics.update(train_side_metrics)

        t0 = time.perf_counter()
        generation = MegatronGeneration(
            config=master_config.policy,
            tokenizer=tokenizer,
            policy=trainer,
            processor=processor,
        )
        # Stood down like every other backend; the setup-time initial refit
        # (gym) or the actor's startup sync (native) wakes it with weights.
        generation.finish_generation()
        time_metrics["gen_time"] = time.perf_counter() - t0

        return generation, trainer, value, time_metrics

    if not use_nemo_gym and master_config.async_rl.generation_router.enabled:
        # The router exists to hand NeMo-Gym one URL; the native path calls generation
        # over Ray and never sees it. Silently ignoring the flag would be the opposite of
        # how generation_fleet_health treats an unsupported backend.
        raise ValueError(
            "async_rl.generation_router.enabled=true has no effect on the native rollout "
            "path: the router fronts NeMo-Gym's HTTP traffic, and this run does not use "
            "NeMo-Gym. Set env.should_use_nemo_gym=true, or disable the router."
        )

    early_trainer_executor: Optional[ThreadPoolExecutor] = None
    early_trainer_future = None
    if (
        master_config.async_rl.early_trainer_build
        and overlap_dataset_load
        and segment_size is not None
    ):
        # Built beside the vLLM reserve only once segment_size has the training
        # placement groups claimed above; otherwise the two could interleave on nodes.
        # The trainer thread reads this config, so write it before the thread starts.
        _apply_vllm_generation_config(master_config)
        early_trainer_executor = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="early-trainer"
        )
        early_trainer_future = early_trainer_executor.submit(trainer_factory)

    real_quant_config: Optional[dict[str, Any]] = None
    if real_quant:
        # The trainer reads this config, so write it first, as for the early build.
        _apply_vllm_generation_config(master_config)
        trainer_result = _build_trainer_and_value()
        real_quant_config = trainer_result[0].get_real_quantization_config()
        # Consumed below like an early trainer build.
        early_trainer_future = Future()
        early_trainer_future.set_result(trainer_result)

    if use_nemo_gym:
        assert inference_cluster is not None
        # Before the Gym build task below reads master_config.env.
        set_nemo_gym_log_dir(master_config.env, master_config.logger.log_dir)
        if megatron_backend:
            # Megatron serves one frontend per model-parallel group; pre-publish
            # every address so Gym can spread sessions over all of them.
            t0 = time.perf_counter()
            (
                megatron_reserved_urls,
                reserved_http_server_ports,
                megatron_port_holders,
            ) = MegatronGeneration.reserve_http_server_addresses(
                inference_cluster,
                master_config.policy,
            )
            gen_reserve_time = time.perf_counter() - t0
            print(
                f"  ✓ Reserved {len(megatron_reserved_urls)} Megatron server URL(s): "
                f"{megatron_reserved_urls}",
                flush=True,
            )
            gym_base_urls: list[Optional[str]] = list(megatron_reserved_urls)
        elif generation_config["backend"] == "trtllm":
            # Gym waits on the generation future for TRT-LLM's post-startup URLs (router rejected in unsupported_checks).
            gym_waits_for_generation = True
            gym_base_urls = []
        else:
            # defer generation, only get base_urls for nemo_gym spinup
            generation, gen_reserve_time = _build_generation(
                inference_cluster,
                master_config=master_config,
                defer_model_load=True,
                quantization_config=real_quant_config,
            )
            defer_generation_model_load = True
            gym_base_urls = generation.client_base_urls
        # Before the Gym task is built, so Gym can be handed the router's single URL.
        # These two statements are the only failable ones related to the port holder's creation.
        try:
            generation_router = _maybe_start_generation_router(
                gym_base_urls, master_config
            )
            gym_spinup_base_urls = (
                [ray.get(generation_router.base_url.remote())]
                if generation_router is not None
                else gym_base_urls
            )
        except BaseException:
            for megatron_port_holder in megatron_port_holders:
                ray.kill(megatron_port_holder)
            raise
        # add nemo_gym spinup task (when gym_waits_for_generation is True, it is
        # submitted directly below once the generation future exists).
        if not gym_waits_for_generation:
            build_tasks["nemo_gym"] = partial(
                _spinup_gym,
                master_config=master_config,
                base_urls=cast(list[str], gym_spinup_base_urls),
                tokenizer=tokenizer,
                # Only the deferred vLLM backend exists at this point and can carry
                # a key; a Megatron generation server is built later and checks none.
                policy_api_key=(
                    generation.http_server_api_key if generation is not None else None
                ),
            )

    if megatron_backend and colocated:
        # Colocated Megatron generation wraps the trainer's worker group,
        # so the trainer must come first; serial by construction.
        build_tasks["generation_trainer"] = _build_trainer_then_megatron_generation
    elif colocated:
        # Colocated: vLLM prefers a clean GPU at load time, so generation comes up before the trainer.
        build_tasks["generation_trainer"] = partial(
            _build_generation_then_trainer,
            defer_generation_model_load=defer_generation_model_load,
            generation=generation,
        )
    else:
        # Non-colocated: generation + trainer run on disjoint GPUs, so bring them up in parallel.
        if defer_generation_model_load:
            build_tasks["generation"] = partial(
                _finish_deferred_generation,
                generation=generation,
            )
        else:
            build_tasks["generation"] = partial(
                _build_generation,
                inference_cluster=inference_cluster,
                master_config=master_config,
                reserved_http_server_ports=reserved_http_server_ports,
                tokenizer=tokenizer,
                processor=processor,
                quantization_config=real_quant_config,
            )
        if early_trainer_future is None:
            build_tasks["trainer"] = trainer_factory

    dataset_agent_names = None
    loss_fn = _build_loss_fn(master_config)
    _restore_adaptive_loss_state(loss_fn, save_state)

    # The communicator needs only the trainer and generation: start it when both return, beside Gym's last stretch.
    start_communicator_early = _start_communicator_early(
        generation_config["backend"],
        colocated=colocated,
        has_teachers=bool(teacher_clusters),
    )
    tail_lane_secs: dict[str, float] = {}
    communicator_future: Optional[Future[WeightSynchronizer]] = None

    def _init_communicator() -> WeightSynchronizer:
        """Refit communicator rendezvous; needs only the trainer and generation.

        Started with the builds, it overlaps them, so its time is printed on its
        own line rather than as a setup-tail lane.
        """
        existing_synchronizer = weight_synchronizer
        if existing_synchronizer is not None:
            return existing_synchronizer
        t0 = time.perf_counter()
        new_synchronizer: WeightSynchronizer
        if no_op_trainer:
            # The engine loads the checkpoint itself, so refit only holds for
            # the simulated transfer time.
            assert simulator is not None
            new_synchronizer = NoOpWeightSynchronizer(
                refit_time_s=simulator.refit_time_s
            )
        else:
            new_synchronizer = create_weight_synchronizer(
                policy=trainer,
                generation=generation,
                generation_backend=generation_config["backend"],
                colocated=colocated,
                train_cluster=train_cluster,
                inference_cluster=inference_cluster,
                refit_buffer_size_gb=policy_config.get("refit_buffer_size_gb"),
                refit_timeout_s=master_config.async_rl.generation_fleet_health.refit_timeout_s,
            )
        generation.weight_synchronizer = new_synchronizer
        new_synchronizer.init_communicator()
        elapsed = time.perf_counter() - t0
        setup_timing_metrics.collective_init_time_s = elapsed
        if start_communicator_early:
            print(
                f"  ✓ Refit communicator ready in {elapsed:.1f}s "
                "(started when the trainer and generation builds returned)",
                flush=True,
            )
        else:
            tail_lane_secs["refit communicator"] = elapsed
        return new_synchronizer

    # Submit build tasks and get results
    submitted: dict[str, Any] = {}
    nemo_gym_shards = None
    try:
        with ThreadPoolExecutor(
            max_workers=len(build_tasks) + int(gym_waits_for_generation)
        ) as executor:
            # A Megatron trainer waits for the dataset; see _TRAINER_BUILD_DATASET_WAIT_S.
            defer_trainer = (
                overlap_dataset_load
                and "trainer" in build_tasks
                and speculative_train_iters is not None
                and any(iters is not None for iters in speculative_train_iters)
            )
            submitted = {
                k: executor.submit(fn)
                for k, fn in build_tasks.items()
                if not (defer_trainer and k == "trainer")
            }
            if early_trainer_future is not None:
                submitted["trainer"] = early_trainer_future
            if gym_waits_for_generation:
                # Its own pool thread blocks on the generation build, never the
                # trainer's, so the two still come up in parallel.
                submitted["nemo_gym"] = executor.submit(
                    _spinup_gym_after_generation,
                    generation_future=submitted["generation"],
                    master_config=master_config,
                    tokenizer=tokenizer,
                )
            if preloaded_training_data is not None:
                (
                    dataset,
                    _val_dataset,
                    env_handles,
                    dataloader,
                    val_env_handles,
                    val_dataloader,
                ) = preloaded_training_data
            else:
                # Generation and Gym build meanwhile; the load does not write train_iters,
                # which a trainer already building would be reading.
                t0 = time.perf_counter()
                with ThreadPoolExecutor(
                    max_workers=1, thread_name_prefix="training-data-load"
                ) as load_executor:
                    load_future = load_executor.submit(_load_data)
                    if defer_trainer:
                        try:
                            load_future.result(timeout=_TRAINER_BUILD_DATASET_WAIT_S)
                        except FuturesTimeoutError:
                            # Slow load: start the trainer on the unclamped count
                            # (already in the config) and rebuild it below if needed.
                            pass
                        else:
                            # The clamp is known, so the trainer is built once, for it.
                            _maybe_inject_megatron_train_iters(master_config)
                            speculative_train_iters = _megatron_train_iters(
                                master_config
                            )
                            print(
                                f"  ✓ Dataset ready in {time.perf_counter() - t0:.1f}s; "
                                f"building the trainer for max_num_steps="
                                f"{algo_cfg.max_num_steps}",
                                flush=True,
                            )
                        submitted["trainer"] = executor.submit(build_tasks["trainer"])
                    (
                        dataset,
                        _val_dataset,
                        env_handles,
                        dataloader,
                        val_env_handles,
                        val_dataloader,
                    ) = load_future.result()
                print(
                    f"  ✓ Dataset and dataloader ready in {time.perf_counter() - t0:.1f}s "
                    "(overlapped with generation and NeMo-Gym spin-up)",
                    flush=True,
                )
                final_train_iters = _megatron_train_iters(master_config)
                # The no-op trainer has no scheduler horizon, so a clamp changes
                # nothing for it; rebuilding would only bootstrap TQ twice.
                if final_train_iters != speculative_train_iters and not no_op_trainer:
                    # Correct but slow: the speculative trainer has the wrong
                    # scheduler horizon, so it is replaced.
                    print(
                        f"  ⚠ max_num_steps clamped to {algo_cfg.max_num_steps} by the "
                        f"dataset; Megatron train_iters {speculative_train_iters} -> "
                        f"{final_train_iters} (policy, value). Rebuilding the trainer. "
                        "Set max_num_steps <= max_num_epochs * steps per epoch to "
                        "avoid this.",
                        flush=True,
                    )
                    stale_trainer, stale_value, _ = submitted["trainer"].result()
                    if stale_value is not None:
                        stale_value.shutdown()
                    stale_trainer.shutdown()
                    _maybe_inject_megatron_train_iters(master_config)
                    # The shared executor has no spare worker for an early trainer.
                    submitted["trainer"] = (early_trainer_executor or executor).submit(
                        _build_trainer_and_value
                    )
            # After the dataset load, which can clamp max_num_steps.
            warmup_kwargs = _trainer_warmup_kwargs(
                master_config, current_step=save_state.current_step
            )
            if use_nemo_gym:
                dataset_agent_names = collect_dataset_agent_names(
                    {"training": dataset, "validation": _val_dataset}
                )
            if "generation_trainer" in submitted:
                generation, trainer, value, time_metrics = submitted[
                    "generation_trainer"
                ].result()
                gen_load_time = time_metrics["gen_time"]
            else:
                gen_f, trainer_f = submitted["generation"], submitted["trainer"]
                refs = None
                if warmup_kwargs is not None:
                    # Only while generation still loads; otherwise the controller
                    # runs the warm-up beside the first rollouts.
                    wait([gen_f, trainer_f], return_when=FIRST_COMPLETED)
                    if trainer_f.done() and not gen_f.done():
                        refs = trainer_f.result()[0].start_warmup_first_pass(
                            loss_fn, **warmup_kwargs
                        )
                generation, gen_load_time = gen_f.result()
                trainer, value, time_metrics = trainer_f.result()
                if refs is not None:
                    print(
                        f"  ✓ Trainer warm-up (rank 0): {ray.get(refs)[0]}", flush=True
                    )
                    warmup_kwargs = None  # done; the controller must not run it again
            if start_communicator_early:
                communicator_future = _start_on_daemon_thread(
                    _init_communicator, name="refit-communicator"
                )
            if megatron_reserved_urls:
                # Gym initialization needs a live URL that will respond to health checks.
                # Megatron generation can only respond to health checks once initialized.
                # The Megatron engine cannot be initialized with dummy weights.
                # Thus, we must do an initial refit during initialization,
                # before Gym can spin up.
                t0 = time.perf_counter()
                weight_synchronizer = create_weight_synchronizer(
                    policy=trainer,
                    generation=generation,
                    generation_backend=generation_config["backend"],
                    colocated=colocated,
                    train_cluster=train_cluster,
                    inference_cluster=inference_cluster,
                    refit_buffer_size_gb=policy_config.get("refit_buffer_size_gb"),
                    refit_timeout_s=master_config.async_rl.generation_fleet_health.refit_timeout_s,
                )
                generation.weight_synchronizer = weight_synchronizer
                weight_synchronizer.init_communicator()
                setup_timing_metrics.collective_init_time_s = time.perf_counter() - t0
                t0 = time.perf_counter()
                weight_synchronizer.sync_weights()
                setup_timing_metrics.weight_sync_time_s = time.perf_counter() - t0
            if use_nemo_gym:
                nemo_gym_shards, gym_time = submitted["nemo_gym"].result()
                route_datasets = {"training": dataset, "validation": _val_dataset}
                validate_dataset_agent_coverage(
                    nemo_gym_shards, route_datasets, agent_names=dataset_agent_names
                )
                if not is_ppo_run(master_config) and (
                    kinds := exclude_infra_policy_kinds(cast(GRPOConfig, algo_cfg))
                ):
                    validate_policy_failure_kinds(nemo_gym_shards, kinds)
                env_handles["nemo_gym"] = cast(EnvironmentInterface, nemo_gym_shards)
                setup_timing_metrics.nemo_gym_init_time_s = gym_time
    except BaseException:
        if use_nemo_gym:
            if nemo_gym_shards is None and "nemo_gym" in submitted:
                try:
                    nemo_gym_shards, _ = submitted["nemo_gym"].result()
                except BaseException:
                    pass
            if nemo_gym_shards is not None:
                nemo_gym_shards.shutdown()
        raise
    finally:
        for megatron_port_holder in megatron_port_holders:
            # The frontend ranks adopted (or will never adopt) the held sockets;
            # drop the holders.
            ray.kill(megatron_port_holder)
        if early_trainer_executor is not None:
            early_trainer_executor.shutdown(wait=True)

    setup_timing_metrics.generation_init_time_s = gen_reserve_time + gen_load_time

    setup_timing_metrics.policy_init_time_s = time_metrics["trainer_time"]
    if "value_time" in time_metrics:
        setup_timing_metrics.value_init_time_s = time_metrics["value_time"]

    # SimpleStorage's dedicated storage actors already exist, so preserve its
    # driver-side restore order. Mooncake capacity is contributed by each client
    # process; defer its restore until actor deserialization has connected the
    # final process-local client.
    restore_data_plane_in_actor = dp_config["backend"] == "mooncake_cpu"
    data_plane_checkpoint_metadata = None
    if not restore_data_plane_in_actor:
        data_plane_load_started = time.monotonic()
        data_plane_checkpoint_metadata = _maybe_restore_native_data_plane_checkpoint(
            load_checkpoint=trainer.load_data_plane_checkpoint,
            last_checkpoint_path=recovery_checkpoint_path,
            save_state=save_state,
            partition_id=partition_id,
            sampler_name=master_config.async_rl.sampler.name,
            loss_normalization=master_config.loss_fn.resolved_normalization,
            opd_full_teacher_checkpoints=(
                opd_module.opd_full_teacher_checkpoints_by_index(master_config)
            ),
        )
        if rollout_checkpoint_load_metrics is not None:
            rollout_checkpoint_load_metrics["tq_load_seconds"] = (
                time.monotonic() - data_plane_load_started
            )

    if use_nemo_gym:
        # the two fields are only meaningful when use_nemo_gym enabled
        setup_timing_metrics.generation_init_reserve_time_s = gen_reserve_time
        setup_timing_metrics.generation_init_load_time_s = gen_load_time

    if megatron_reserved_urls:
        MegatronGeneration.verify_served_addresses(
            generation.dp_openai_server_base_urls, megatron_reserved_urls
        )

    # Loading a teacher with the same checkpoint as the student must happen only
    # after student initialization finishes: both use the same HF-to-Megatron
    # cache path, and concurrent conversion can expose a partial checkpoint.
    teacher_worker_groups: dict[str, Any] = {}
    alias_to_group_alias: dict[str, str] = {}
    if teacher_clusters:
        t0 = time.perf_counter()
        teacher_worker_groups, alias_to_group_alias = (
            opd_module.create_teacher_worker_groups(
                master_config,
                cast(dict[str, Any], policy_config),
                tokenizer,
                teacher_clusters=teacher_clusters,
            )
        )
        for teacher in teacher_worker_groups.values():
            teacher.setup_data_plane(dp_config)
        # Only reachable now: create_teacher_worker_groups above materializes the
        # teacher's Megatron checkpoint, so the LM head cannot be read earlier.
        if (
            opd_full_config is not None
            and opd_full_config.teacher_payload == "hidden_states"
        ):
            _load_opd_full_teacher_lm_heads(trainer, teacher_worker_groups)
        setup_timing_metrics.teacher_model_init_time_s = time.perf_counter() - t0
        setup_timing_metrics.teacher_init_time_s = (
            setup_timing_metrics.teacher_reservation_time_s or 0.0
        ) + setup_timing_metrics.teacher_model_init_time_s

    worker_setup_time = time.perf_counter() - setup_start_time
    setup_timing_metrics.worker_setup_time_s = worker_setup_time

    # Attach fleet health before any rollout runs, so the very first request is
    # already health-aware.
    fleet_monitor = _maybe_attach_fleet_health(generation, master_config)

    # ==========================
    # Setup Data Plane Client & Weight Sync
    # ==========================
    # Connect-only DP client; TQPolicy already bootstrapped the controller.
    dp_client = build_data_plane_client(dp_config, bootstrap=False)

    # Token-capture mode: pre-register both rollout partitions from this
    # single driver thread before any producer is live. TQ's controller
    # registers unseen field names lazily inside update_production_status
    # without a lock, so the first concurrent puts into an unregistered
    # partition can race kv_retrieve_meta and kill the controller thread
    # (see TQDataPlaneClient.register_partition).
    token_capture_cfg = master_config.token_capture
    if not restore_data_plane_in_actor:
        _register_single_controller_partitions(
            dp_client,
            master_config=master_config,
            partition_id=partition_id,
            include_multimodal_fields=processor is not None,
            row_output_fields=loss_fn.row_output_kinds,
        )
    media_columns = None
    # Mooncake memory owners when storage_unit_segment_size > 0.
    storage_units = start_storage_units(dp_config, storage_unit_node_ids)
    if token_capture_cfg.enabled:
        media_columns = generation.setup_token_capture(
            dp_config,
            token_capture_cfg.staging_partition,
            capture_media=capture_media,
            media_family=media_family,
            top_logprobs=master_config.policy["generation"]["top_logprobs"],
            generation_prefix_cuts_enabled=generation_prefix_cuts_enabled,
            generation_cut_control_token=token_capture_cfg.control_auth_token,
            generation_cut_control_timeout_s=token_capture_cfg.control_timeout_s,
            prefix_write_max_rows=master_config.rollout_recovery.prefix_write_max_rows,
            prefix_write_max_tokens=(
                master_config.rollout_recovery.prefix_write_max_tokens
            ),
            prefix_writers=master_config.rollout_recovery.prefix_writers,
            prefix_read_max_rows=master_config.rollout_recovery.prefix_read_max_rows,
            invalidate_rewritten_history=(
                token_capture_cfg.forest.invalidate_rewritten_history
                if token_capture_cfg.forest.enabled
                else False
            ),
        )
        if capture_media and media_columns is None:
            raise RuntimeError(
                "media capture is enabled but no serving worker reported the "
                "media column spec it pinned the staging column to"
            )
        generation.set_rollout_weight_version(0)

    # ==========================
    # Setup Algorithm + Rollout Wiring
    # ==========================
    advantage_estimator = _build_advantage_estimator(master_config)
    value_loss_fn: Optional[LossFunction] = (
        MseValueLossFn(master_config.value_loss_fn)  # type: ignore
        if is_ppo_run(master_config)
        else None
    )

    pad_id = int(getattr(tokenizer, "pad_token_id", 0) or 0)
    # exclude_infra kinds for both payload paths; None for PPO.
    policy_failure_kinds = exclude_infra_policy_kinds(
        None if is_ppo_run(master_config) else cast(GRPOConfig, algo_cfg)
    )
    tq_buffer = TQReplayBuffer(
        dp_client,
        partition_id=partition_id,
        pad_value_dict={"token_ids": pad_id, "input_ids": pad_id},
        # Captured rows use a separate producer and derive validity in workers.
        per_token_multimodal_fields=(
            () if token_capture_cfg.enabled else per_token_multimodal_schema(processor)
        ),
        include_message_violation_fields=(
            algo_cfg.invalid_tool_call_advantage is not None
            or algo_cfg.malformed_thinking_advantage is not None
        ),
        policy_failure_kinds=policy_failure_kinds,
        require_routed_experts=router_replay_enabled(policy_config),
        staging_partition_id=(
            token_capture_cfg.staging_partition if token_capture_cfg.enabled else None
        ),
    )

    def _create_finalizers() -> list[Any]:
        """Rollout reassembler pool; needs the token-capture result, not the communicator."""
        lane_t0 = time.perf_counter()
        finalizer_actors: list[Any] = []
        if token_capture_cfg.enabled:
            from nemo_rl.experience.rollout_reassembler_actor import (
                RolloutReassemblerActorConfig,
                create_rollout_reassembler_actors,
            )

            # Set by the resolver only when the think-tag penalty is on.
            thinking_tags = None
            if master_config.reward_penalties.penalize_malformed_think_tag:
                assert resolved_reward_penalty_config is not None
                thinking_tags = resolved_reward_penalty_config["thinking_tags"]
            finalizer_actors = create_rollout_reassembler_actors(
                dp_config,
                RolloutReassemblerActorConfig(
                    partition_id=partition_id,
                    staging_partition=token_capture_cfg.staging_partition,
                    pad_token_id=pad_id,
                    router_replay_enabled=router_replay_enabled(policy_config),
                    defer_routed_experts_to_policy=token_capture_cfg.defer_routed_experts_to_policy,
                    max_seq_len=_generation_max_seq_len(generation_config),
                    capture_media=capture_media,
                    media_columns=media_columns,
                    forest_penalty_scope=(
                        token_capture_cfg.forest.penalty_scope
                        if token_capture_cfg.forest.enabled
                        else None
                    ),
                    owner_failure_scope=(
                        token_capture_cfg.forest.owner_failure_scope
                        if token_capture_cfg.forest.enabled
                        else "owner"
                    ),
                    mask_uncontinued_roots=(
                        token_capture_cfg.forest.enabled
                        and token_capture_cfg.forest.mask_uncontinued_roots
                    ),
                    effort_config=_get_effort_config(
                        cast(GRPOMasterConfig, master_config)
                    ),
                    reward_penalty_config=RewardPenaltyConfig.model_validate(
                        resolved_reward_penalty_config
                    ),
                    length_penalty_config=(
                        master_config.grpo.length_penalty
                        if master_config.grpo is not None
                        else None
                    ),
                    tokenizer_config=(
                        policy_config["tokenizer"]
                        if master_config.reward_penalties.penalize_malformed_think_tag
                        else None
                    ),
                    thinking_tags=thinking_tags,
                    top_logprobs=master_config.policy["generation"]["top_logprobs"],
                    stamp_agent_names=(
                        master_config.grpo is not None
                        and bool(master_config.grpo.agent_overrides)
                    ),
                ),
                num_workers=token_capture_cfg.num_reassembler_workers,
            )
            if restore_data_plane_in_actor:
                # Actor creation is asynchronous. A Mooncake restore must not start
                # until every finalizer's process-local TQ client has attached and
                # registered its checkpoint participant.
                ray.get([actor.__ray_ready__.remote() for actor in finalizer_actors])

        if finalizer_actors:
            tail_lane_secs["rollout reassemblers"] = time.perf_counter() - lane_t0
        return finalizer_actors

    def _create_advantage() -> list[Any]:
        """Advantage actor pool; needs the estimator and the data plane."""
        lane_t0 = time.perf_counter()
        advantage_actors: list[Any] = []
        if master_config.async_rl.num_advantage_workers > 0:
            from nemo_rl.algorithms.advantage_actor import create_advantage_actors

            # Same ordering constraint as the finalizers above: these attach their
            # own TQ clients, so they have to exist before the controller configures
            # checkpoint participants and before any Mooncake restore.
            advantage_actors = create_advantage_actors(
                dp_config,
                AdvantageStageConfig.from_master_config(master_config),
                advantage_estimator,
                num_workers=master_config.async_rl.num_advantage_workers,
            )

        if advantage_actors:
            tail_lane_secs["advantage actors"] = time.perf_counter() - lane_t0
        return advantage_actors

    # The pools and the communicator share no state, so they run together: the setup waits for the slowest, not the sum.
    # All finish before the rollout manager is built, so the pools exist before any checkpoint participant or restore.
    tail_started = time.perf_counter()
    with ThreadPoolExecutor(
        max_workers=3, thread_name_prefix="setup-tail"
    ) as tail_executor:
        finalizer_future = tail_executor.submit(_create_finalizers)
        advantage_future = tail_executor.submit(_create_advantage)
        if communicator_future is None:
            # Not started with the builds: colocated, non-vLLM or OPD-teacher setups.
            communicator_future = tail_executor.submit(_init_communicator)
    weight_synchronizer = communicator_future.result()
    finalizer_actors = finalizer_future.result()
    advantage_actors = advantage_future.result()
    if tail_lane_secs:
        print(
            "  ✓ Setup tail: "
            + ", ".join(f"{name} {secs:.1f}s" for name, secs in tail_lane_secs.items())
            + f" (concurrent; the tail waited {time.perf_counter() - tail_started:.1f}s)",
            flush=True,
        )
    if token_capture_cfg.forest.enabled:
        # Padding or borrowed inputs may appear in any step. Validate the loaded
        # models before admitting rollouts, even if the first batch needs neither.
        ray.get(
            trainer.worker_group.run_all_workers_single_data(
                "configure_forest_router_padding"
            )
        )
        if value is not None:
            ray.get(
                value.worker_group.run_all_workers_single_data(
                    "configure_forest_router_padding"
                )
            )
    forest_row_multiple = (
        forest_execution_row_multiple(
            master_config,
            algo_cfg,
            policy_dp=trainer.sharding_annotations.get_axis_size("data_parallel"),
            value_dp=(
                None
                if value is None
                else value.sharding_annotations.get_axis_size("data_parallel")
            ),
        )
        if token_capture_cfg.forest.enabled
        else 1
    )
    rollout_manager = RolloutManager(
        tokenizer=tokenizer,
        task_to_env=env_handles,
        num_generations_per_prompt=algo_cfg.num_generations_per_prompt,
        max_seq_len=_generation_max_seq_len(generation_config),
        rollout_recovery_config=master_config.rollout_recovery,
        max_rollout_turns=algo_cfg.max_rollout_turns,
        policy_generation=generation,
        generation_config=generation_config,
        use_nemo_gym=use_nemo_gym,
        mask_env_flagged_samples=should_mask_flagged_samples(master_config.env),
        mask_sample_rules=mask_sample_rules,
        policy_failure_kinds=policy_failure_kinds,
        log_full_result_tables=should_log_nemo_gym_full_result_tables(
            wandb_enabled=master_config.logger.wandb_enabled,
            wandb_config=master_config.logger.wandb,
        ),
        reward_penalty_config=resolved_reward_penalty_config,
        length_penalty_config=(
            master_config.grpo.length_penalty
            if master_config.grpo is not None
            else None
        ),
        tq_buffer=tq_buffer,
        timeouts=RolloutTimeouts(
            rollout_s=master_config.async_rl.rollout_failure.nemo_gym.rollout_timeout_s,
            generation_s=master_config.async_rl.rollout_failure.native.generation_timeout_s,
            env_s=master_config.async_rl.rollout_failure.native.env_timeout_s,
        ),
        retry_policy=_build_retry_policy(master_config),
        forest_training=token_capture_cfg.forest.enabled,
        effort_config=_get_effort_config(cast(GRPOMasterConfig, master_config)),
        filter_zero_variance_groups=algo_cfg.use_dynamic_sampling,
        # The advantage stage's participation knobs; None on PPO, which has no group baseline.
        masked_reward_policy=(
            None
            if is_ppo_run(master_config)
            else cast(GRPOConfig, algo_cfg).masked_reward_policy
        ),
        overlong_filtering=algo_cfg.overlong_filtering,
    )

    # Print setup timing metrics
    total_setup_time = time.perf_counter() - setup_start_time
    setup_timing_metrics.total_setup_time_s = total_setup_time
    setup_timing_metrics.other_setup_time_s = total_setup_time - worker_setup_time
    print_setup_timing_summary(setup_timing_metrics)

    # None on a GRPO run: validation already rejected a value block without ppo.
    privilege_cfg = (
        master_config.value.get("privileged_value")
        if master_config.value is not None
        else None
    )
    privilege_store = (
        PrivilegePrefixStore(tokenizer, privilege_cfg)
        if isinstance(privilege_cfg, PrivilegedValueConfig)
        else None
    )

    if master_config.async_rl.refit_actor.enabled:
        weight_synchronizer = _move_synchronizer_to_refit_actor(
            weight_synchronizer, generation
        )

    # Build actor args and return
    actor_args = SingleControllerActorArgs(
        gen_handle=generation,
        trainer_handle=trainer,
        env_handles=env_handles,
        val_env_handles=val_env_handles,
        val_dataloader=val_dataloader,
        train_cluster=train_cluster,
        inference_cluster=inference_cluster,
        dp_client=dp_client,
        dataloader=dataloader,
        weight_synchronizer=weight_synchronizer,
        advantage_estimator=advantage_estimator,
        loss_fn=loss_fn,
        rollout_manager=rollout_manager,
        tq_buffer=tq_buffer,
        partition_id=partition_id,
        save_state=save_state,
        last_checkpoint_path=recovery_checkpoint_path,
        data_plane_checkpoint_metadata=data_plane_checkpoint_metadata,
        partition_includes_multimodal_fields=processor is not None,
        bootstrap_identity=bootstrap_identity,
        rollout_checkpoint_load_metrics=rollout_checkpoint_load_metrics,
        restored_from_rollout_snapshot=resolved_snapshot is not None,
        finalizer_actors=finalizer_actors,
        storage_units=storage_units,
        advantage_actors=advantage_actors,
        fleet_monitor=fleet_monitor,
        generation_router=generation_router,
        teacher_worker_groups=teacher_worker_groups,
        alias_to_group_alias=alias_to_group_alias,
        trainer_warmup_kwargs=warmup_kwargs,
        # PPO extras
        value_handle=value,
        value_loss_fn=value_loss_fn,
        simulator=simulator,
        ppo_group_multiple=ppo_group_multiple,
        ppo_min_remaining_groups=ppo_min_remaining_groups,
        grpo_group_multiple=grpo_group_multiple,
        forest_step_row_multiple=forest_row_multiple,
        privilege_store=privilege_store,
    )
    return actor_args, setup_timing_metrics
