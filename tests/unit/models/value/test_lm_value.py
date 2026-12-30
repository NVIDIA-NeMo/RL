# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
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
from unittest.mock import MagicMock

import pytest

from nemo_rl.algorithms.ppo import MasterConfig
from nemo_rl.config import EntryPoint
from nemo_rl.config.validation.incompatible_checks.policy import (
    check_policy as check_policy_settings,
)
from nemo_rl.config.validation.unsupported_checks.policy import check_policy


@pytest.fixture(scope="session", autouse=True)
def init_ray_cluster():
    yield


@pytest.fixture(scope="session", autouse=True)
def ray_gpu_monitor():
    monitor = MagicMock()
    monitor._collect_metrics.return_value = {}
    yield monitor


@pytest.fixture(scope="session", autouse=True)
def session_data(_unit_test_data):
    yield _unit_test_data


def test_value_rejects_policy_only_deterministic_option():
    config = MasterConfig.model_construct(
        value={
            "automodel_cfg": {
                "enabled": True,
                "context_parallel_size": 1,
                "deterministic": True,
            }
        }
    )
    with pytest.raises(
        ValueError, match=r"value\.automodel_cfg\.deterministic is not supported"
    ):
        check_policy(config, entrypoint=EntryPoint.PPO)


def test_value_rejects_automodel_pipeline_parallel():
    config = MasterConfig.model_construct(
        value={
            "automodel_cfg": {
                "enabled": True,
                "context_parallel_size": 1,
                "pipeline_parallel_size": 2,
            }
        }
    )

    with pytest.raises(
        ValueError, match=r"value\.automodel_cfg\.pipeline_parallel_size"
    ):
        check_policy(config, entrypoint=EntryPoint.PPO)


def test_megatron_critic_uses_its_own_regression_head():
    megatron = {"enabled": True, "pipeline_model_parallel_size": 1}
    reward_model = {"enabled": True, "reward_model_type": "regression"}
    value = {"megatron_cfg": megatron, "reward_model_cfg": reward_model}
    config = MasterConfig.model_construct(value=value)
    check_policy(config, entrypoint=EntryPoint.PPO)


def test_automodel_critic_requires_regression_head():
    automodel = {"enabled": True}
    reward_model = {"enabled": True, "reward_model_type": "bradley_terry"}
    value = {"automodel_cfg": automodel, "reward_model_cfg": reward_model}
    config = MasterConfig.model_construct(value=value)
    with pytest.raises(ValueError, match="value.reward_model_cfg.reward_model_type"):
        check_policy_settings(config, entrypoint=EntryPoint.PPO)
