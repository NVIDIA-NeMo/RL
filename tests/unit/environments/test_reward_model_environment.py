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
from unittest.mock import Mock, call

import pytest
import ray
import torch

from nemo_rl.algorithms.utils import get_tokenizer
from nemo_rl.distributed.batched_data_dict import BatchedDataDict
from nemo_rl.distributed.ray_actor_environment_registry import get_actor_python_env
from nemo_rl.environments import utils as env_utils
from nemo_rl.environments.reward_model_environment import (
    RewardModelEnvironment,
    RewardModelEnvironmentConfig,
)
from nemo_rl.models.generation.vllm import reward_model as vllm_rm

# Model configuration constants for testing
REWARD_MODEL_NAME = "Skywork/Skywork-Reward-V2-Qwen3-0.6B"
MAX_MODEL_LEN = 1024

# Raw Skywork logits for the Brasilia and Paris answers below, evaluated with
# Hugging Face eager attention on CPU in FP32, both individually and together.
FRANCE_FP32_SCORES = torch.tensor([-5.303838, 2.615852])
FRANCE_BF16_SCORES = FRANCE_FP32_SCORES.bfloat16().float()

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
        # BF16 kernels vary by build. Compare to the rounded reference instead
        # of a single GPU result (observed from -5.40625 to -5.21875).
        assert torch.allclose(output.rewards, FRANCE_BF16_SCORES, atol=1e-1)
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
        assert torch.allclose(output.rewards, FRANCE_BF16_SCORES[1:], atol=1e-1)


@pytest.mark.parametrize(
    "config", [{}, {"backend": None}, {"backend": "automodel"}, {"backend": "vllm"}]
)
def test_only_vllm_reward_steps_can_overlap(
    monkeypatch: pytest.MonkeyPatch, config: dict[str, str | None]
) -> None:
    actor = Mock()
    monkeypatch.setattr(env_utils, "get_object", lambda _: actor)
    env_utils.create_env("reward_model", config)

    options = actor.options.call_args.kwargs
    if config.get("backend") == "vllm":
        assert options["max_concurrency"] > 1
    else:
        assert "max_concurrency" not in options


def test_reward_model_rejects_unknown_backend():
    with pytest.raises(ValueError, match="env.reward_model.backend"):
        env_utils.create_env("reward_model", {"backend": "vlllm"})


@pytest.mark.parametrize(
    ("override", "key"),
    [
        ({"checkpoint_path": "step_1"}, "checkpoint_path"),
        ({"hf_config_overrides": {"pad_token_id": 9}}, "hf_config_overrides"),
        ({"automodel_cfg": {"lora_cfg": {"enabled": True}}}, "lora_cfg"),
        ({"automodel_cfg": {"lora_cfg": {"restore_from": "adapter"}}}, "lora_cfg"),
        ({"automodel_cfg": {"tensor_parallel_size": 2}}, "tensor_parallel_size"),
        ({"automodel_cfg": {"context_parallel_size": 2}}, "context_parallel_size"),
        ({"automodel_cfg": {"pipeline_parallel_size": 2}}, "pipeline_parallel_size"),
        ({"automodel_cfg": {"expert_parallel_size": 2}}, "expert_parallel_size"),
        ({"automodel_cfg": {"dp_replicate_size": 2}}, "dp_replicate_size"),
    ],
)
def test_vllm_rejects_ignored_settings_before_actor_creation(
    monkeypatch: pytest.MonkeyPatch, override: dict, key: str
) -> None:
    actor = Mock()
    monkeypatch.setattr(env_utils, "get_object", lambda _: actor)
    with pytest.raises(ValueError, match=key):
        env_utils.create_env("reward_model", {"backend": "vllm", **override})
    actor.options.assert_not_called()


@pytest.mark.parametrize(
    ("pooling", "model_pad", "tokenizer_pad", "expected"),
    [
        ("LAST", 0, 9, [1, 0, 9]),
        ("LAST", None, 0, [1, 0, 9]),
        ("LAST", 9, 0, [1, 0, 9, 0, 0]),
        ("MEAN", 0, 0, [1, 0, 9, 0, 0]),
    ],
)
def test_pooling_preserves_interior_tokens_and_distinct_eos(
    pooling: str, model_pad: int | None, tokenizer_pad: int, expected: list[int]
) -> None:
    model = Mock()
    model.pooler_config.get_seq_pooling_type.return_value = pooling
    model.hf_text_config.pad_token_id = model_pad
    assert (
        vllm_rm._pooling_token_ids(
            [1, 0, 9, 0, 0], model_config=model, tokenizer_pad_token_id=tokenizer_pad
        )
        == expected
    )


def test_last_pooling_rejects_all_padding() -> None:
    model = Mock()
    model.pooler_config.get_seq_pooling_type.return_value = "LAST"
    model.hf_text_config.pad_token_id = 0
    with pytest.raises(ValueError, match="non-padding token"):
        vllm_rm._pooling_token_ids([0, 0], model_config=model, tokenizer_pad_token_id=0)


def test_vllm_startup_error_survives_dead_replica(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    group = Mock()
    group.shutdown.side_effect = [
        ray.exceptions.ActorDiedError(),
        RuntimeError("forced cleanup failed"),
    ]
    monkeypatch.setattr(vllm_rm, "RayWorkerGroup", lambda **kwargs: group)
    monkeypatch.setattr(ray, "get", Mock(side_effect=ValueError("bad classifier")))

    with pytest.raises(ValueError, match="bad classifier"):
        vllm_rm.VllmRewardModel(
            Mock(world_size=lambda: 2),
            model=REWARD_MODEL_NAME,
            precision="bfloat16",
            max_model_len=MAX_MODEL_LEN,
            tokenizer_pad_token_id=0,
        )
    assert group.shutdown.call_args_list == [
        call(cleanup_method="shutdown"),
        call(force=True),
    ]


def test_vllm_routes_unpadded_rows_across_calls(monkeypatch):
    group = Mock(workers=[Mock(), Mock()])
    monkeypatch.setattr(vllm_rm, "RayWorkerGroup", lambda **kwargs: group)
    get = Mock(side_effect=lambda refs: refs)
    monkeypatch.setattr(ray, "get", get)
    model = vllm_rm.VllmRewardModel(
        Mock(world_size=lambda: 2),
        model=REWARD_MODEL_NAME,
        precision="bfloat16",
        max_model_len=MAX_MODEL_LEN,
        tokenizer_pad_token_id=0,
    )
    first, second = group.workers
    first.score.remote.side_effect = [2.5, 0.0]
    second.score.remote.side_effect = [-1.5, 4.5]
    batch = BatchedDataDict(
        {
            "input_ids": torch.tensor([[1, 2, 0], [3, 0, 0], [4, 5, 6]]),
            "input_lengths": torch.tensor([2, 1, 3]),
        }
    )

    scores = model.score(batch)["scores"]
    torch.testing.assert_close(scores, torch.tensor([2.5, -1.5, 0.0]))
    assert first.score.remote.call_args_list == [call([1, 2]), call([4, 5, 6])]
    second.score.remote.assert_called_once_with([3])
    get.assert_called_with([2.5, -1.5, 0.0])

    # SingleController sends separate singleton calls. Routing must not reset.
    single = BatchedDataDict(
        {"input_ids": torch.tensor([[7]]), "input_lengths": torch.tensor([1])}
    )
    torch.testing.assert_close(model.score(single)["scores"], torch.tensor([4.5]))
    assert second.score.remote.call_args_list[-1] == call([7])
    model.shutdown()
    group.shutdown.assert_called_once_with(cleanup_method="shutdown")


@pytest.mark.gpu
@pytest.mark.parametrize("shared_pad_eos", [False, True], ids=["default", "pad_is_eos"])
def test_vllm_concurrent_scores_match_automodel(shared_pad_eos: bool) -> None:
    """Compare raw logits at higher precision to isolate padding and ordering errors."""
    conversations = [
        [
            {"role": "user", "content": "What is the capital of France?"},
            {"role": "assistant", "content": answer},
        ]
        for answer in (
            "Paris.",
            "The capital of Brazil is Brasilia.",
            "The capital of France is Paris.",
        )
    ]
    config = {**basic_env_config, "precision": "float32"}
    if shared_pad_eos:
        # End each turn with the model's PAD token, including the final answer.
        tokenizer = get_tokenizer(config["tokenizer"])
        config["tokenizer"] = {
            "name": config["model_name"],
            "tokenizer_kwargs": {"eos_token": tokenizer.pad_token},
            "chat_template": (
                "{% for message in messages %}"
                "{{ '<|im_start|>' + message['role'] + '\\n' + message['content'] + eos_token }}"
                "{% endfor %}"
            ),
        }
    baseline = env_utils.create_env("reward_model", config)
    try:
        if shared_pad_eos:
            data = ray.get(baseline.preprocess_data.remote(conversations))
            last = data["input_ids"][
                torch.arange(len(conversations)), data["input_lengths"] - 1
            ]
            assert (last == tokenizer.pad_token_id).all()
        expected = ray.get(baseline.step.remote(conversations, [])).rewards
        if not shared_pad_eos:
            torch.testing.assert_close(
                expected[1:], FRANCE_FP32_SCORES, rtol=0.005, atol=0.02
            )
    finally:
        env_utils.shutdown_environments({"reward_model": baseline})

    vllm_config = {**config, "backend": "vllm"}
    if shared_pad_eos:
        # A fallback to AutoModel must fail instead of scoring both sides identically.
        del vllm_config["automodel_cfg"]
    env = env_utils.create_env("reward_model", vllm_config)
    try:
        pending = [env.step.remote([log], []) for log in conversations]
        outputs = ray.get(pending)
        batch = ray.get(env.step.remote(conversations, []))
        assert all(out.rewards.shape == (1,) for out in outputs)
        scores = torch.cat([out.rewards for out in outputs])
        torch.testing.assert_close(scores, expected, rtol=0.005, atol=0.02)
        torch.testing.assert_close(batch.rewards, expected, rtol=0.005, atol=0.02)
    finally:
        env_utils.shutdown_environments({"reward_model": env})
