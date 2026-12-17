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

"""Lightweight unit tests for RewardModelEnvironment resource planning and validation."""

from typing import Any
from unittest.mock import MagicMock, patch

import pytest
from pydantic import ValidationError

from nemo_rl.environments.reward_model_environment import (
    RewardModelEnvironment,
    RewardModelResourcesConfig,
)


def _base_rm_config(**resource_overrides: Any) -> dict[str, Any]:
    resources: dict[str, Any] = {"num_nodes": 2, "gpus_per_node": 4}
    resources.update(resource_overrides)
    return {
        "enabled": True,
        "model_name": "dummy-rm",
        "tokenizer": {"name": "dummy-rm"},
        "precision": "bfloat16",
        "batch_size": 4,
        "checkpoint_path": None,
        "logprob_batch_size": 4,
        "max_grad_norm": None,
        "resources": resources,
        "reward_model_cfg": {
            "enabled": True,
            "reward_model_type": "bradley_terry",
        },
        "dynamic_batching": {"enabled": False},
        "sequence_packing": {"enabled": False},
        "automodel_cfg": {
            "enabled": True,
            "cpu_offload": False,
            "activation_checkpointing": False,
        },
    }


def test_reward_model_constructor_plans_segment_and_forwards_constraints():
    """Constructor passes segment_size, num_nodes, role, and min_free_gpus and forwards constraints."""
    rm_cls = RewardModelEnvironment.__ray_metadata__.modified_class
    planned_constraints = [{"nvlink_d0": 0.001}, {"nvlink_d1": 0.001}]

    with (
        patch(
            "nemo_rl.environments.reward_model_environment.prepare_segment_topology",
            return_value=(planned_constraints, [], {}),
        ) as mock_plan,
        patch(
            "nemo_rl.environments.reward_model_environment.RayVirtualCluster"
        ) as mock_cluster,
        patch(
            "nemo_rl.environments.reward_model_environment.get_tokenizer",
            return_value=MagicMock(),
        ),
        patch(
            "nemo_rl.environments.reward_model_environment.Policy",
            return_value=MagicMock(),
        ),
    ):
        rm_cls(_base_rm_config(num_nodes=2, gpus_per_node=4, segment_size=1))

    mock_plan.assert_called_once_with(
        1,
        2,
        role="reward_model",
        min_free_gpus=4.0,
    )
    cluster_kwargs = mock_cluster.call_args.kwargs
    assert cluster_kwargs["bundle_ct_per_node_list"] == [4, 4]
    assert cluster_kwargs["node_resource_constraints"] == planned_constraints


def test_reward_model_explicit_constraints_take_precedence_and_skip_segment_validation():
    """Explicit node_resource_constraints bypasses prepare_segment_topology and irrelevant segment_size checks."""
    rm_cls = RewardModelEnvironment.__ray_metadata__.modified_class
    explicit = [{"nvlink_d2": 0.001}, {"nvlink_d3": 0.001}]

    with (
        patch(
            "nemo_rl.environments.reward_model_environment.prepare_segment_topology"
        ) as mock_plan,
        patch(
            "nemo_rl.environments.reward_model_environment.RayVirtualCluster"
        ) as mock_cluster,
        patch(
            "nemo_rl.environments.reward_model_environment.get_tokenizer",
            return_value=MagicMock(),
        ),
        patch(
            "nemo_rl.environments.reward_model_environment.Policy",
            return_value=MagicMock(),
        ),
    ):
        # segment_size=3 does not divide num_nodes=2, but explicit constraints take precedence.
        rm_cls(
            _base_rm_config(
                num_nodes=2,
                gpus_per_node=4,
                segment_size=3,
                node_resource_constraints=explicit,
            )
        )

    mock_plan.assert_not_called()
    assert mock_cluster.call_args.kwargs["node_resource_constraints"] == explicit


def test_reward_model_resources_validation_rejects_invalid_segment_and_reserved_keys():
    """Typed resource schema rejects booleans, non-dividing segment_size, and reserved CPU/GPU keys."""
    with pytest.raises(ValidationError, match="must be divisible"):
        RewardModelResourcesConfig.model_validate(
            {"num_nodes": 3, "gpus_per_node": 4, "segment_size": 2}
        )

    with pytest.raises(ValidationError):
        RewardModelResourcesConfig.model_validate(
            {"num_nodes": 2, "gpus_per_node": 4, "segment_size": True}
        )

    with pytest.raises(ValidationError, match="reserved Ray keys"):
        RewardModelResourcesConfig.model_validate(
            {
                "num_nodes": 1,
                "gpus_per_node": 4,
                "node_resource_constraints": [{"GPU": 1.0}],
            }
        )

    with pytest.raises(ValidationError, match="reserved Ray keys"):
        RewardModelResourcesConfig.model_validate(
            {
                "num_nodes": 1,
                "gpus_per_node": 4,
                "node_resource_constraints": [{"CPU": 1.0}],
            }
        )
