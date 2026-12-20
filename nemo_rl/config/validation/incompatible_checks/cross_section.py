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

from nemo_rl.config.interfaces import EntryPoint
from nemo_rl.config.utils import (
    get_generation_config,
    get_required_env_names,
    is_validation_enabled,
    is_validation_sampling_overridden,
    uses_async_rollouts,
)

if TYPE_CHECKING:
    from nemo_rl.algorithms.distillation import MasterConfig as DistillationMasterConfig
    from nemo_rl.algorithms.grpo import MasterConfig as GRPOMasterConfig
    from nemo_rl.algorithms.ppo import MasterConfig as PPOMasterConfig
    from nemo_rl.models.generation.interfaces import GenerationConfig


def _check_validation_sampling(
    config: BaseModel,
    generation: GenerationConfig | None,
    *,
    entrypoint: EntryPoint,
) -> None:
    """Require a validation path that consumes the sampling overrides."""
    if generation is None or not is_validation_sampling_overridden(generation):
        return

    # resolve config
    grpo = getattr(config, "grpo", None)
    validation_sampling_enabled = (
        entrypoint in (EntryPoint.GRPO, EntryPoint.SINGLE_CONTROLLER)
        and getattr(config, "ppo", None) is None
        and is_validation_enabled(grpo)
    )

    # unused validation sampling overrides
    if not validation_sampling_enabled:
        if entrypoint == EntryPoint.EVAL:
            path = "generation"
        else:
            path = "policy.generation"
        raise ValueError(
            f"This run does not use {path}.val_temperature, val_top_p or val_top_k, "
            "so set them equal to temperature, top_p and top_k, respectively."
        )


def _check_resources(
    config: BaseModel, generation: GenerationConfig | None, *, entrypoint: EntryPoint
) -> None:
    """Check the node and GPU budget for training, generation and auxiliary models."""
    if generation is None or entrypoint not in (
        EntryPoint.GRPO,
        EntryPoint.PPO,
        EntryPoint.DISTILLATION,
    ):
        return

    # resolve config
    legacy = cast(
        "GRPOMasterConfig | PPOMasterConfig | DistillationMasterConfig", config
    )
    cluster = legacy.cluster
    colocated = generation["colocated"]
    policy_nodes = cluster.num_nodes
    policy_gpus = cluster.gpus_per_node
    opd = getattr(config, "on_policy_distillation", None)

    # reward model
    if entrypoint in (
        EntryPoint.GRPO,
        EntryPoint.PPO,
    ) and "reward_model" in get_required_env_names(legacy.data):
        reward = legacy.env["reward_model"]["resources"]
        if cluster.num_nodes == 1:
            policy_gpus -= reward["gpus_per_node"]
        else:
            policy_nodes -= reward["num_nodes"]
        if policy_nodes <= 0 or policy_gpus <= 0:
            raise ValueError(
                "The reward model must leave nodes and GPUs for the policy. "
                f"Got policy_nodes={policy_nodes}, policy_gpus={policy_gpus}, "
                f"cluster.num_nodes={cluster.num_nodes}, cluster.gpus_per_node={cluster.gpus_per_node}, "
                f"reward_nodes={cluster.num_nodes - policy_nodes}, "
                f"reward_gpus_on_shared_node={cluster.gpus_per_node - policy_gpus}."
            )

    # non-colocated teachers
    if (
        entrypoint == EntryPoint.GRPO
        and opd is not None
        and opd.enabled
        and opd.non_colocated_teachers is not None
        and opd.non_colocated_teachers.enabled
    ):
        # resolve config
        nodes_before_teachers = policy_nodes

        # async generation
        if not uses_async_rollouts(config, generation):
            raise ValueError("Non-colocated OPD teachers require async rollouts.")

        # teacher_worker_group imports the policy schema through the loss modules
        from nemo_rl.models.policy.teacher_worker_group import (
            create_teacher_configs_from_opd_config,
        )

        # teacher placement
        for teacher in create_teacher_configs_from_opd_config(
            opd.model_dump(exclude_none=True)
        ):
            if teacher.gpus_per_node > cluster.gpus_per_node:
                raise ValueError(
                    f"OPD teacher '{teacher.alias}' requests gpus_per_node={teacher.gpus_per_node} > "
                    f"cluster.gpus_per_node={cluster.gpus_per_node}. Each teacher placement group must fit on one node."
                )
            policy_nodes -= teacher.num_nodes

        # training nodes
        if policy_nodes <= 0:
            raise ValueError(
                "policy_nodes must be > 0 after reserving OPD teacher nodes. "
                f"Got policy_nodes={policy_nodes}, cluster.num_nodes={cluster.num_nodes}, "
                f"reward_nodes={cluster.num_nodes - nodes_before_teachers}, "
                f"teacher_nodes={nodes_before_teachers - policy_nodes}."
            )

    # non-colocated generation
    if not colocated["enabled"]:
        # resolve config
        resources = colocated.get("resources") or {}
        nodes = resources.get("num_nodes")
        gpus = resources.get("gpus_per_node")
        path = "policy.generation.colocated.resources"

        # shared node
        if policy_nodes == 1:
            if gpus is None or gpus <= 0:
                raise ValueError(
                    f"{path}.gpus_per_node must be explicitly set to a value > 0 "
                    f"when policy_nodes = 1, got {gpus}."
                )

            # inference nodes
            if nodes not in (None, 1):
                raise ValueError(
                    f"{path}.num_nodes must be 1 or set to null when policy_nodes = 1, got {nodes}."
                )

            # training gpus
            if gpus >= policy_gpus:
                raise ValueError(
                    "Not enough GPUs for training after reserving non-colocated generation resources. "
                    f"Got cluster.gpus_per_node={cluster.gpus_per_node}, "
                    f"reward_gpus={cluster.gpus_per_node - policy_gpus}, "
                    f"{path}.gpus_per_node={gpus}, training_gpus={policy_gpus - gpus}."
                )
        else:
            # dedicated inference nodes
            if nodes is None or nodes <= 0:
                raise ValueError(
                    f"{path}.num_nodes must be > 0 for multi-node generation, got {nodes}."
                )

            # full-node allocation
            if gpus != cluster.gpus_per_node:
                raise ValueError(
                    f"{path}.gpus_per_node must be explicitly set and equal to "
                    f"cluster.gpus_per_node={cluster.gpus_per_node}, got {gpus}."
                )

            # training nodes
            if nodes >= policy_nodes:
                raise ValueError(
                    "Non-colocated generation requires both training and inference resources. "
                    f"Got policy_nodes={policy_nodes}, {path}.num_nodes={nodes}, "
                    f"training_nodes={policy_nodes - nodes}."
                )


def _check_nccl_reshard_refit_support(
    config: BaseModel, generation: GenerationConfig | None, *, entrypoint: EntryPoint
) -> None:
    """Check NCCL reshard refit across training and generation backends."""
    if (
        entrypoint not in (EntryPoint.GRPO, EntryPoint.SINGLE_CONTROLLER)
        or generation is None
        or generation.get("refit_transport") != "nccl_reshard"
    ):
        return

    # weight_sync imports vllm.config, which imports config.constants
    from nemo_rl.weight_sync.nccl_reshard_utils import check_nccl_reshard_refit_support

    check_nccl_reshard_refit_support(config)


def check_cross_section(config: BaseModel, *, entrypoint: EntryPoint) -> None:
    """Check shared features whose compatibility depends on multiple config sections.

    Use one private helper per feature and call it once under # dispatch checks.
    Resolve common sections here. Pass config to helpers that need to read
    feature-specific settings. Keep entrypoint-specific features in algo.py.
    """
    # resolve config
    generation = get_generation_config(config)

    # dispatch checks
    _check_validation_sampling(config, generation, entrypoint=entrypoint)
    _check_resources(config, generation, entrypoint=entrypoint)
    _check_nccl_reshard_refit_support(config, generation, entrypoint=entrypoint)
