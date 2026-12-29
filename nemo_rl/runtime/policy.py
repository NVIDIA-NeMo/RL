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
"""Policy construction for component-local Ray runtimes."""

from __future__ import annotations

import time
from pathlib import Path
from typing import TYPE_CHECKING, Any, Optional

if TYPE_CHECKING:
    from transformers import AutoProcessor, PreTrainedTokenizerBase

    from nemo_rl.algorithms.single_controller_utils.config import MasterConfig
    from nemo_rl.distributed.virtual_cluster import RayVirtualCluster


def build_trainer(
    train_cluster: RayVirtualCluster,
    master_config: MasterConfig,
    tokenizer: PreTrainedTokenizerBase,
    processor: Optional[AutoProcessor],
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
    # Load training dependencies only when constructing the policy runtime.
    from nemo_rl.models.policy.tq_policy import TQPolicy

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
