# Copyright (c) 2025, NVIDIA CORPORATION.  All rights reserved.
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

import os
from unittest.mock import Mock

import pytest
import ray
import torch

from nemo_rl.algorithms.utils import get_tokenizer
from nemo_rl.data.interfaces import TaskDataSpec
from nemo_rl.data.llm_message_utils import get_keys_from_message_log
from nemo_rl.data.processors import math_hf_data_processor
from nemo_rl.distributed.ray_actor_environment_registry import get_actor_python_env
from nemo_rl.environments.reward_model_environment import (
    RewardModelEnvironment,
    RewardModelEnvironmentConfig,
)
from nemo_rl.models.policy import TokenizerConfig

# Model configuration constants for testing
REWARD_MODEL_NAME = "Skywork/Skywork-Reward-V2-Qwen3-0.6B"
MAX_MODEL_LEN = 1024

# Basic reward model environment configuration for testing
# This config sets up a minimal reward model environment for unit testing
basic_env_config: RewardModelEnvironmentConfig = {
    "enabled": True,
    "model_name": REWARD_MODEL_NAME,
    "tokenizer": {"name": REWARD_MODEL_NAME},
    "precision": "bfloat16",
    "offload_optimizer_for_logprob": False,
    "batch_size": 32,
    "checkpoint_path": None,
    "max_model_len": MAX_MODEL_LEN,
    "resources": {"gpus_per_node": 1, "num_nodes": 1},
    "reward_model_cfg": {
        "enabled": True,
        "reward_model_type": "bradley_terry",
    },
    "automodel_cfg": {
        "checkpoint": {
            "model_save_format": "safetensors",
            "save_consolidated": "false",
        },
        "enabled": True,
        "cpu_offload": False,
        "sequence_parallel": False,
        "activation_checkpointing": False,
        "tensor_parallel_size": 1,
        "context_parallel_size": 1,
        "pipeline_parallel_size": 1,
        "custom_parallel_plan": None,
    },
    "dynamic_batching": {"enabled": False},
    "sequence_packing": {"enabled": False},
    "max_grad_norm": None,
}


@pytest.fixture(scope="class")
def reward_model_env():
    """
    Create a reward model environment for testing.

    This fixture creates a RewardModelEnvironment instance with the basic
    configuration and ensures proper cleanup after each test.

    Yields:
        RewardModelEnvironment: A configured reward model environment instance.
    """
    env_actor = None
    try:
        assert ray.is_initialized()
        reward_model_py_executable_class = "nemo_rl.models.policy.workers.automodel_policy_worker.AutomodelPolicyWorker"
        env_actor = RewardModelEnvironment.options(  # type: ignore # it's wrapped with ray.remote
            runtime_env={
                "py_executable": get_actor_python_env(reward_model_py_executable_class),
                "env_vars": dict(
                    os.environ
                ),  # Pass thru all user environment variables
            }
        ).remote(basic_env_config)
        yield env_actor
    except Exception as e:
        print(f"Error creating reward model environment: {e}")
        raise
    finally:
        if env_actor:
            try:
                env_actor.shutdown.remote()
            except Exception as e:
                print(f"Warning: Error during actor shutdown: {e}")


def test_step_renders_raw_prompt_with_reward_tokenizer() -> None:
    """A mixed batch keeps policy markup out of the reward model's input."""
    policy_tokenizer = get_tokenizer(TokenizerConfig(name="Qwen/Qwen2.5-1.5B"))
    rm_tokenizer = get_tokenizer(TokenizerConfig(name=REWARD_MODEL_NAME))
    task = TaskDataSpec(task_name="math")
    task.prompt = "Solve: {}"
    datum = math_hf_data_processor(
        {
            "task_name": "math",
            "messages": [
                {"role": "user", "content": "1+1"},
                {"role": "assistant", "content": "2"},
            ],
        },
        task,
        policy_tokenizer,
        max_seq_length=MAX_MODEL_LEN,
        idx=0,
    )
    prompt = [{"role": "user", "content": "Solve: 1+1"}]
    policy_text = policy_tokenizer.apply_chat_template(
        prompt, tokenize=False, add_generation_prompt=True
    )
    log = get_keys_from_message_log(datum["message_log"], ["role", "content"])
    response = {"role": "assistant", "content": "The answer is 2."}
    log.append(response)
    plain_log = [
        {"role": "user", "content": "2+2"},
        {"role": "assistant", "content": "4"},
    ]

    # Exercise step and preprocessing on CPU without starting a GPU worker.
    env_cls = RewardModelEnvironment.__ray_metadata__.modified_class
    env = env_cls.__new__(env_cls)
    env.tokenizer = rm_tokenizer
    env.task_data_spec = TaskDataSpec(task_name="reward_model_env")
    env.virtual_cluster = Mock()
    env.reward_model_policy = Mock()
    env.reward_model_policy.score.return_value = {"scores": torch.zeros(2)}
    result = env.step([plain_log, log], [None, datum["extra_env_info"]])

    assert result.answers == ["4", response["content"]]
    assert log[0]["content"] == policy_text
    batch = env.reward_model_policy.score.call_args.args[0]
    for i, messages in enumerate([plain_log, [*prompt, response]]):
        text = rm_tokenizer.apply_chat_template(messages, tokenize=False)
        expected_ids = rm_tokenizer.encode(text, add_special_tokens=False)
        length = batch["input_lengths"][i]
        assert batch["input_ids"][i, :length].tolist() == expected_ids


class TestRewardModelEnvironment:
    """
    Test suite for RewardModelEnvironment functionality.

    This test class contains all unit tests for the RewardModelEnvironment,
    covering initialization, data processing, reward computation, and resource
    management. Each test method focuses on a specific aspect of the environment's
    functionality.
    """

    def test_reward_model_environment_initialization(self, reward_model_env):
        """
        Test that the reward model environment initializes correctly.

        This test verifies that the environment is properly configured
        and ready for use. It checks that all required components are
        initialized and accessible.

        Args:
            reward_model_env: The reward model environment fixture.
        """
        # Verify the environment is properly initialized
        assert reward_model_env is not None
        assert hasattr(reward_model_env, "shutdown")

    @pytest.mark.parametrize("batch_size", [1, 2, 4, 8])
    def test_reward_model_environment_preprocess_data(
        self, reward_model_env, batch_size
    ):
        """
        Test the reward model environment's ability to preprocess data with different batch sizes.

        This test verifies that the environment can preprocess conversation
        data correctly, including tokenization, formatting, and batching.
        It ensures that the output format is compatible with the reward model
        and works correctly with different batch sizes, including edge cases like batch_size=1.

        Args:
            reward_model_env: The reward model environment fixture.
            batch_size: The batch size to test (1, 2, 4, 8).
        """
        # Create message log batch with the specified batch size
        message_log_batch = [
            [
                {
                    "role": "user",
                    "content": f"What is the capital of France? (test {i})",
                },
                {
                    "role": "assistant",
                    "content": f"The capital of Brazil is Brasilia. (response {i})",
                },
            ]
            for i in range(batch_size)
        ]

        # Use remote call for Ray Actor
        future = reward_model_env.preprocess_data.remote(message_log_batch)
        output = ray.get(future)

        target_length = 39
        assert output is not None
        assert output["input_ids"] is not None
        assert output["input_lengths"] is not None

        # Verify the output shapes match the batch size
        assert output["input_ids"].shape == (batch_size, target_length)
        assert output["input_lengths"].shape == (batch_size,)
        assert all(length == target_length for length in output["input_lengths"])

    def test_reward_model_environment_generate_rewards(self, reward_model_env):
        """
        Test the reward model environment's ability to generate responses and compute rewards.

        This test verifies that:
        1. The environment can process message logs
        2. Rewards are computed correctly
        3. The reward values are reasonable (incorrect answer gets lower reward)
        4. The output format is correct

        Args:
            reward_model_env: The reward model environment fixture.
        """
        # Test data: Two conversation pairs with correct and incorrect answers
        message_log_batch = [
            [
                {"role": "user", "content": "What is the capital of France?"},
                {
                    "role": "assistant",
                    "content": "The capital of Brazil is Brasilia.",
                },  # Incorrect answer
            ],
            [
                {"role": "user", "content": "What is the capital of France?"},
                {
                    "role": "assistant",
                    "content": "The capital of France is Paris.",
                },  # Correct answer
            ],
        ]

        # Execute the environment step
        future = reward_model_env.step.remote(message_log_batch, [])
        output = ray.get(future)

        # Verify the reward model name
        assert REWARD_MODEL_NAME == "Skywork/Skywork-Reward-V2-Qwen3-0.6B"
        # Verify output structure and properties
        assert output.rewards is not None
        assert output.rewards.shape == (2,)
        assert output.rewards.dtype == torch.float32
        # Verify expected reward values (with tolerance for floating point precision).
        # The incorrect-answer score is sensitive to the transformers/torch/kernel build
        # (observed -5.2500 / -5.3750 / -5.4062 across environments); -5.4062 is what the
        # CI build produces. The version-robust correct>incorrect invariant below is the
        # primary check.
        expected_rewards = torch.tensor([-5.4062, 2.6719])
        assert torch.allclose(output.rewards, expected_rewards, atol=1e-1)
        # Version-robust invariant: correct answer must out-score the incorrect one.
        assert output.rewards[1] > output.rewards[0]

    def test_reward_model_environment_scores_a_single_conversation(
        self, reward_model_env
    ):
        """A one-row step keeps its batch dim.

        The SingleController native rollout path steps the environment with one
        sample at a time, so a 0-d score would break batching downstream.
        """
        message_log_batch = [
            [
                {"role": "user", "content": "What is the capital of France?"},
                {"role": "assistant", "content": "The capital of France is Paris."},
            ]
        ]

        output = ray.get(reward_model_env.step.remote(message_log_batch, []))

        assert output.rewards.shape == (1,)
        assert output.rewards.dtype == torch.float32
        assert torch.allclose(output.rewards, torch.tensor([2.6719]), atol=1e-1)
