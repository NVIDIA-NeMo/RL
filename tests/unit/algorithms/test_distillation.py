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

import copy
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch
from torchdata.stateful_dataloader import StatefulDataLoader
from transformers import PretrainedConfig

import nemo_rl.algorithms.distillation as distil_mod
from nemo_rl.algorithms.distillation import (
    DistillationConfig,
    MasterConfig,
    _get_distillation_save_state,
    _initial_distillation_save_state,
    check_vocab_equality,
    distillation_train,
    validate,
)
from nemo_rl.algorithms.loss import DistillationLossConfig, DistillationLossFn
from nemo_rl.algorithms.metric_utils import (
    TOTAL_FLOPS_KEY,
    TRAIN_FLOPS_PER_GPU_KEY,
    TRAIN_FP_UTILIZATION_KEY,
)
from nemo_rl.config import EntryPoint
from nemo_rl.config.validation.incompatible_checks.cross_section import (
    check_cross_section,
)
from nemo_rl.config.validation.incompatible_checks.generation import (
    check_generation as check_generation_compatibility,
)
from nemo_rl.config.validation.unsupported_checks.generation import check_generation
from nemo_rl.config.validation.unsupported_checks.other import check_other
from nemo_rl.config.validation.unsupported_checks.policy import check_policy
from nemo_rl.data.interfaces import DatumSpec
from nemo_rl.distributed.batched_data_dict import BatchedDataDict
from nemo_rl.distributed.virtual_cluster import ClusterConfig
from nemo_rl.utils.checkpoint import CheckpointingConfig
from nemo_rl.utils.logger import LoggerConfig
from nemo_rl.utils.timer import Timer


@pytest.fixture
def mock_components():
    # Create mock components
    student_policy = MagicMock()
    student_policy.train.return_value = {
        "loss": torch.tensor(0.5),
        "grad_norm": torch.tensor(1.0),
        "all_mb_metrics": {"global_valid_toks": [10]},
    }
    # Add generate method since student_generation will be set to student_policy
    student_policy.generate.return_value = {
        "output_ids": torch.randint(0, 8, (2, 10)),
        "generation_lengths": torch.tensor([5, 7]),
        "unpadded_sequence_lengths": torch.tensor([8, 10]),
        "logprobs": torch.randn(2, 10, 8),
    }

    teacher_policy = MagicMock()
    teacher_policy.get_topk_logits.return_value = {
        "topk_logits": torch.randn(2, 10, 64),
        "topk_indices": torch.randint(0, 8, (2, 10, 64)),
    }

    # Set student_generation to None to avoid Ray-related refit issues
    # This makes NEED_REFIT = False, so refit_policy_generation won't be called
    student_generation = None

    # Simulate a completed rollout, including logprobs on its generated turn.
    # Use BatchedDataDict instead of regular dict to support repeat_interleave
    mock_batch = BatchedDataDict[DatumSpec](
        {
            "message_log": [
                [
                    {
                        "token_ids": torch.tensor([1, 2, 3]),
                        "role": "user",
                        "content": "What is 1+1?",
                    },
                    {
                        "token_ids": torch.tensor([4, 5, 6]),
                        "role": "assistant",
                        "content": "The answer is 2.",
                        "generation_logprobs": torch.zeros(3),
                    },
                ]
            ],
            "loss_multiplier": torch.tensor(
                [1.0]
            ),  # Make it 1D tensor for batch dimension
            "task_name": ["math"],
            "extra_env_info": [{}],
            "length": torch.tensor([6]),  # Make it 1D tensor for batch dimension
            "idx": torch.tensor([0]),  # Make it 1D tensor for batch dimension
        }
    )

    # Create mock dataloader with 10 batches that can be iterated multiple times
    train_dataloader = MagicMock(spec=StatefulDataLoader)

    def train_iter(self):
        return iter([mock_batch] * 10)

    train_dataloader.__iter__ = train_iter
    train_dataloader.__len__ = MagicMock(return_value=10)

    val_dataloader = MagicMock(spec=StatefulDataLoader)

    def val_iter(self):
        return iter([mock_batch] * 10)

    val_dataloader.__iter__ = val_iter
    val_dataloader.__len__ = MagicMock(return_value=10)

    tokenizer = MagicMock()
    tokenizer.pad_token_id = 0

    loss_fn = DistillationLossFn(
        DistillationLossConfig(
            kl_type="forward",
            mixed_kl_weight=0.5,
            zero_outside_topk=False,
        )
    )

    logger = MagicMock()
    checkpointer = MagicMock()

    # Create mock environments
    task_to_env = {"math": MagicMock()}
    val_task_to_env = {"math": MagicMock()}

    # Create mock master config
    master_config = MasterConfig.model_construct(
        **{
            "distillation": DistillationConfig.model_construct(
                max_num_steps=5,
                max_num_epochs=10,
                val_period=100,
                val_batch_size=1,
                val_at_start=False,
                val_at_end=False,
                max_val_samples=10,
                topk_logits_k=64,
                num_prompts_per_step=1,
                num_generations_per_prompt=1,
                max_rollout_turns=0,
                seed=42,
            ),
            "policy": {
                "train_global_batch_size": 1,
                "make_sequence_length_divisible_by": 8,
                "max_total_sequence_length": 2048,
                "generation": {
                    "temperature": 1.0,
                    "top_p": 1.0,
                    "top_k": None,
                    "val_temperature": 1.0,
                    "val_top_p": 1.0,
                    "val_top_k": None,
                    "colocated": {
                        "enabled": False,
                    },
                },
            },
            "teacher": {
                "model_name": "test-teacher",
            },
            "loss_fn": DistillationLossConfig(
                kl_type="forward",
                mixed_kl_weight=0.5,
                zero_outside_topk=False,
            ),
            "data": {
                "dataset_name": "test_dataset",
            },
            "env": {
                "math": {
                    "num_workers": 1,
                },
            },
            "logger": LoggerConfig.model_construct(num_val_samples_to_print=5),
            "cluster": ClusterConfig(num_nodes=1, gpus_per_node=2),
            "checkpointing": CheckpointingConfig.model_construct(
                enabled=False,
                checkpoint_must_save_by=None,
                save_period=10,
                metric_name=None,
            ),
        }
    )

    return {
        "student_policy": student_policy,
        "teacher_policy": teacher_policy,
        "student_generation": student_generation,
        "train_dataloader": train_dataloader,
        "val_dataloader": val_dataloader,
        "tokenizer": tokenizer,
        "loss_fn": loss_fn,
        "logger": logger,
        "checkpointer": checkpointer,
        "task_to_env": task_to_env,
        "val_task_to_env": val_task_to_env,
        "master_config": master_config,
    }


def test_get_distillation_save_state_handles_legacy_checkpoint_and_filters_metrics():
    assert _get_distillation_save_state({}) == _initial_distillation_save_state()

    loaded_state = {
        "total_steps": 13,
        "current_epoch": 1,
        "current_step": 3,
        "consumed_samples": 32,
        "val:accuracy": 0.75,
    }

    save_state = _get_distillation_save_state(loaded_state)

    assert vars(save_state) == {
        "total_steps": 13,
        "current_epoch": 1,
        "current_step": 3,
        "val_reward": -99999999.0,
        "consumed_samples": 32,
        "total_valid_tokens": 0,
    }
    assert "total_valid_tokens" not in loaded_state
    assert not hasattr(save_state, "val:accuracy")


def test_distillation_save_state_checkpoint_round_trip():
    save_state = _initial_distillation_save_state()
    save_state.current_step = 4
    save_state.total_steps = 4
    save_state.total_valid_tokens = 128
    save_state.val_reward = 0.8
    setattr(save_state, "val:accuracy", 0.8)

    restored_state = _get_distillation_save_state(vars(save_state))

    assert restored_state.current_step == 4
    assert restored_state.total_steps == 4
    assert restored_state.total_valid_tokens == 128
    assert restored_state.val_reward == 0.8
    assert not hasattr(restored_state, "val:accuracy")


def test_distillation_train_max_steps(mock_components):
    """Test that training terminates correctly when maximum steps are reached."""
    mock_components["master_config"].distillation.max_num_steps = 5

    distillation_save_state = _initial_distillation_save_state()

    # Run training
    distillation_train(
        mock_components["student_policy"],
        mock_components["teacher_policy"],
        mock_components["student_generation"],
        mock_components["train_dataloader"],
        mock_components["val_dataloader"],
        mock_components["tokenizer"],
        mock_components["loss_fn"],
        mock_components["task_to_env"],
        mock_components["val_task_to_env"],
        mock_components["logger"],
        mock_components["checkpointer"],
        distillation_save_state,
        mock_components["master_config"],
    )

    assert mock_components["student_policy"].train.call_count == 5
    final_timing_call = [
        call
        for call in mock_components["logger"].log_metrics.call_args_list
        if call.kwargs.get("prefix") == "timing/train"
    ][-1]
    assert final_timing_call.kwargs["step_finished"] is True


def test_distillation_train_logs_the_flop_rates_over_the_policy_training_timer(
    mock_components,
):
    """The FLOP rates reach the Logger, and over policy_training, not the step."""
    mock_components["master_config"].distillation.max_num_steps = 1
    mock_components["student_policy"].train.return_value = {
        **mock_components["student_policy"].train.return_value,
        TOTAL_FLOPS_KEY: 32e12,
        "num_ranks": 2,
        "theoretical_tflops": 80.0,
    }

    with patch.object(
        Timer,
        "get_timing_metrics",
        side_effect=lambda *_args, **_kwargs: {
            "policy_training": 4.0,
            "total_step_time": 16.0,
        },
    ):
        distillation_train(
            mock_components["student_policy"],
            mock_components["teacher_policy"],
            mock_components["student_generation"],
            mock_components["train_dataloader"],
            mock_components["val_dataloader"],
            mock_components["tokenizer"],
            mock_components["loss_fn"],
            mock_components["task_to_env"],
            mock_components["val_task_to_env"],
            mock_components["logger"],
            mock_components["checkpointer"],
            _initial_distillation_save_state(),
            mock_components["master_config"],
        )

    train_metrics = [
        call
        for call in mock_components["logger"].log_metrics.call_args_list
        if call.kwargs.get("prefix") == "train"
    ][-1].args[0]

    # 32e12 FLOP over 4s is 8 TFLOPS, so 4 per GPU across two ranks, and 10% of
    # the 80 TFLOPS the two ranks peak at.
    assert train_metrics[TRAIN_FLOPS_PER_GPU_KEY] == pytest.approx(4.0)
    assert train_metrics[TRAIN_FP_UTILIZATION_KEY] == pytest.approx(0.1)


def test_ft_save_period_triggers_periodic_saves(mock_components):
    """ft_save_period triggers checkpoint saves independent of save_period."""
    cfg = mock_components["master_config"]
    cfg.distillation.max_num_steps = 5
    cfg.distillation.val_period = 0
    cfg.checkpointing.enabled = True
    cfg.checkpointing.save_period = 100  # only the final step would save
    cfg.checkpointing.ft_save_period = 2
    cfg.checkpointing.metric_name = None

    checkpointer = mock_components["checkpointer"]
    checkpointer.init_tmp_checkpoint.return_value = "/tmp/ft_ckpt_test/tmp_step"

    distillation_save_state = _initial_distillation_save_state()

    with patch("nemo_rl.algorithms.distillation.torch.save"):
        distillation_train(
            mock_components["student_policy"],
            mock_components["teacher_policy"],
            mock_components["student_generation"],
            mock_components["train_dataloader"],
            mock_components["val_dataloader"],
            mock_components["tokenizer"],
            mock_components["loss_fn"],
            mock_components["task_to_env"],
            mock_components["val_task_to_env"],
            mock_components["logger"],
            checkpointer,
            distillation_save_state,
            cfg,
        )

    # ft_save_period=2 -> steps 2, 4; save_period=100 contributes only the last step (5).
    saved_steps = [c.args[0] for c in checkpointer.init_tmp_checkpoint.call_args_list]
    assert saved_steps == [2, 4, 5]


def test_distillation_train_uses_nemo_gym_rollout_when_enabled(mock_components):
    master_config = mock_components["master_config"]
    master_config.distillation.max_num_steps = 1
    master_config.distillation.max_num_epochs = 1
    master_config.distillation.val_period = 0
    master_config.env["should_use_nemo_gym"] = True
    master_config.policy["generation"]["backend"] = "vllm"
    master_config.policy["generation"]["vllm_cfg"] = {
        "async_engine": True,
        "expose_http_server": True,
    }

    mock_rollout_result = SimpleNamespace(
        final_batch=next(iter(mock_components["train_dataloader"])),
        rollout_metrics={"mean_gen_tokens_per_sample": 3.0},
    )

    with (
        patch(
            "nemo_rl.algorithms.distillation.run_nemo_gym_rollout_sync",
            return_value=mock_rollout_result,
        ) as mock_nemo_gym_rollout,
        patch(
            "nemo_rl.algorithms.distillation.run_async_multi_turn_rollout"
        ) as mock_async_rollout,
        patch("nemo_rl.algorithms.distillation.run_multi_turn_rollout") as mock_rollout,
    ):
        distillation_train(
            mock_components["student_policy"],
            mock_components["teacher_policy"],
            mock_components["student_generation"],
            mock_components["train_dataloader"],
            mock_components["val_dataloader"],
            mock_components["tokenizer"],
            mock_components["loss_fn"],
            mock_components["task_to_env"],
            mock_components["val_task_to_env"],
            mock_components["logger"],
            mock_components["checkpointer"],
            _initial_distillation_save_state(),
            master_config,
        )

    mock_nemo_gym_rollout.assert_called_once()
    mock_async_rollout.assert_not_called()
    mock_rollout.assert_not_called()
    train_metric_calls = [
        call
        for call in mock_components["logger"].log_metrics.call_args_list
        if call.kwargs.get("prefix") == "train"
    ]
    assert train_metric_calls
    assert train_metric_calls[-1].args[0]["mean_gen_tokens_per_sample"] == 3.0


@pytest.mark.parametrize("rollout_mode", ["sync", "async", "nemo_gym"])
def test_distillation_excludes_prompt_history_from_loss_masks(
    mock_components: dict, monkeypatch: pytest.MonkeyPatch, rollout_mode: str
) -> None:
    """Train and teacher inference see only generated assistant tokens as targets."""
    config = mock_components["master_config"]
    config.distillation.max_num_steps = 1
    config.distillation.max_num_epochs = 1
    config.distillation.val_period = 0
    config.distillation.max_rollout_turns = 2
    config.env["should_use_nemo_gym"] = rollout_mode == "nemo_gym"
    config.policy["generation"].update(
        backend="vllm",
        vllm_cfg={"async_engine": rollout_mode != "sync", "expose_http_server": True},
    )
    batch = next(iter(mock_components["train_dataloader"]))
    messages = batch["message_log"][0]
    messages[1:1] = [
        {
            "role": "assistant",
            "content": "history",
            "token_ids": torch.ones(100, dtype=torch.long),
        },
        {
            "role": "user",
            "content": "follow-up",
            "token_ids": torch.ones(5, dtype=torch.long),
        },
    ]
    messages[-1]["token_ids"] = torch.ones(15, dtype=torch.long)
    messages[-1]["generation_logprobs"] = torch.zeros(15)
    messages.extend(
        [
            {
                "role": "tool",
                "content": "result",
                "token_ids": torch.ones(2, dtype=torch.long),
            },
            {
                "role": "assistant",
                "content": "final",
                "token_ids": torch.ones(10, dtype=torch.long),
                "generation_logprobs": torch.zeros(10),
            },
        ]
    )
    runner_name = {
        "sync": "run_multi_turn_rollout",
        "async": "run_async_multi_turn_rollout",
        "nemo_gym": "run_nemo_gym_rollout_sync",
    }[rollout_mode]
    rollout_result = (
        SimpleNamespace(
            final_batch=batch, rollout_metrics={"mean_gen_tokens_per_sample": 25.0}
        )
        if rollout_mode == "nemo_gym"
        else (batch, {"mean_gen_tokens_per_sample": 25.0})
    )
    runner = MagicMock(return_value=rollout_result)
    monkeypatch.setattr(distil_mod, runner_name, runner)
    distillation_train(
        mock_components["student_policy"],
        mock_components["teacher_policy"],
        mock_components["student_generation"],
        mock_components["train_dataloader"],
        mock_components["val_dataloader"],
        mock_components["tokenizer"],
        mock_components["loss_fn"],
        mock_components["task_to_env"],
        mock_components["val_task_to_env"],
        mock_components["logger"],
        mock_components["checkpointer"],
        _initial_distillation_save_state(),
        config,
    )
    runner.assert_called_once()
    expected = torch.tensor([[0] * 108 + [1] * 15 + [0] * 2 + [1] * 10 + [0]])
    train_data = mock_components["student_policy"].train.call_args.args[0]
    teacher_data = mock_components["teacher_policy"].get_topk_logits.call_args.args[0]
    torch.testing.assert_close(train_data["token_mask"], expected)
    torch.testing.assert_close(teacher_data["token_mask"], expected)


def test_exit_on_timeout(mock_components, capsys, tmp_path):
    """Test that training loop exits when timeout is reached"""
    # Set max steps to large number
    mock_components["master_config"].distillation.max_num_steps = 100
    mock_components["master_config"].checkpointing.enabled = True
    mock_components["master_config"].checkpointing.metric_name = None
    mock_components["checkpointer"].init_tmp_checkpoint.return_value = str(
        tmp_path / "tmp_step"
    )

    distillation_save_state = _initial_distillation_save_state()

    # Mock TimeoutChecker to return False for first 7 checks, then True (timeout)
    with (
        patch("nemo_rl.algorithms.distillation.torch.save"),
        patch("nemo_rl.algorithms.distillation.TimeoutChecker") as mock_timeout_class,
    ):
        mock_timeout_instance = MagicMock()
        # Create a side_effect that returns False 7 times, then True
        check_results = [False] * 7 + [True]
        mock_timeout_instance.check_save.side_effect = check_results
        mock_timeout_class.return_value = mock_timeout_instance

        # Run training
        distillation_train(
            mock_components["student_policy"],
            mock_components["teacher_policy"],
            mock_components["student_generation"],
            mock_components["train_dataloader"],
            mock_components["val_dataloader"],
            mock_components["tokenizer"],
            mock_components["loss_fn"],
            mock_components["task_to_env"],
            mock_components["val_task_to_env"],
            mock_components["logger"],
            mock_components["checkpointer"],
            distillation_save_state,
            mock_components["master_config"],
        )

        # Verify training stopped at 8 steps (when check_save returned True)
        assert mock_components["student_policy"].train.call_count == 8
        assert (
            mock_components["student_policy"].save_checkpoint.call_args.kwargs[
                "is_final_checkpoint"
            ]
            is False
        )

        # Verify the timeout message was printed and training actually stopped
        captured = capsys.readouterr()
        output_lines = captured.out.strip().split("\n")

        # Find the timeout message
        timeout_line_idx = None
        for i, line in enumerate(output_lines):
            if "Timeout has been reached, stopping training early" in line:
                timeout_line_idx = i
                break

        assert timeout_line_idx is not None, "Timeout message not found in output"

        # For distillation, verify we don't see more step messages after timeout
        remaining_lines = output_lines[timeout_line_idx:]
        for line in remaining_lines:
            # Distillation doesn't have epochs, but check for step markers
            assert not line.startswith("Step ") or "Step 8" in line, (
                f"Training continued after timeout: {line}"
            )


def test_non_colocated_offloads_student_optimizer_before_teacher_inference(
    mock_components,
):
    """Student optimizer state must be offloaded before the teacher is onloaded.

    In non-colocated mode the refit path no longer offloads the student
    optimizer, so it stays on the train GPUs, and the training loop must
    offload it (offload_before_refit) before each teacher prepare_for_lp_inference
    call, otherwise the teacher top-k forward OOMs once optimizer state
    materializes after the first training step.
    """
    mock_components["master_config"].distillation.max_num_steps = 2
    assert not mock_components["master_config"].policy["generation"]["colocated"][
        "enabled"
    ]

    # Reparent the relevant child mocks onto one manager to record global call order.
    manager = MagicMock()
    manager.attach_mock(
        mock_components["student_policy"].offload_before_refit, "student_offload"
    )
    manager.attach_mock(
        mock_components["teacher_policy"].prepare_for_lp_inference, "teacher_prep"
    )

    distillation_train(
        mock_components["student_policy"],
        mock_components["teacher_policy"],
        mock_components["student_generation"],
        mock_components["train_dataloader"],
        mock_components["val_dataloader"],
        mock_components["tokenizer"],
        mock_components["loss_fn"],
        mock_components["task_to_env"],
        mock_components["val_task_to_env"],
        mock_components["logger"],
        mock_components["checkpointer"],
        _initial_distillation_save_state(),
        mock_components["master_config"],
    )

    # student_generation is None so refit never runs; every offload_before_refit
    # call comes from the teacher-inference prep path, once per step, and must
    # immediately precede the teacher onload.
    call_names = [name for name, _, _ in manager.mock_calls]
    assert call_names == [
        "student_offload",
        "teacher_prep",
        "student_offload",
        "teacher_prep",
    ]


def test_colocated_does_not_offload_student_optimizer_before_teacher_inference(
    mock_components,
):
    """In colocated mode refit already offloads the student; the loop must not."""
    mock_components["master_config"].distillation.max_num_steps = 2
    mock_components["master_config"].policy["generation"]["colocated"]["enabled"] = True

    distillation_train(
        mock_components["student_policy"],
        mock_components["teacher_policy"],
        mock_components["student_generation"],
        mock_components["train_dataloader"],
        mock_components["val_dataloader"],
        mock_components["tokenizer"],
        mock_components["loss_fn"],
        mock_components["task_to_env"],
        mock_components["val_task_to_env"],
        mock_components["logger"],
        mock_components["checkpointer"],
        _initial_distillation_save_state(),
        mock_components["master_config"],
    )

    assert mock_components["teacher_policy"].prepare_for_lp_inference.call_count == 2
    mock_components["student_policy"].offload_before_refit.assert_not_called()


def test_validate_function(mock_components):
    """Test independent validation function to ensure validation logic correctness."""
    # Run validation
    val_metrics, validation_timings = validate(
        mock_components["student_generation"],
        mock_components["val_dataloader"],
        mock_components["tokenizer"],
        mock_components["val_task_to_env"],
        step=0,
        master_config=mock_components["master_config"],
    )

    # Verify validation results
    assert isinstance(val_metrics, dict)
    assert isinstance(validation_timings, dict)
    # For distillation, we don't need environment interaction since max_rollout_turns=0
    # The validation focuses on generation and teacher-student knowledge transfer
    # Note: validate() function itself doesn't call logger.log_metrics - that's done by the caller


def test_validate_uses_nemo_gym_rollout_when_enabled(mock_components):
    master_config = mock_components["master_config"]
    master_config.distillation.max_val_samples = 1
    master_config.distillation.val_batch_size = 1
    master_config.env["should_use_nemo_gym"] = True
    master_config.env["should_log_nemo_gym_responses"] = False
    master_config.policy["generation"]["backend"] = "vllm"
    master_config.policy["generation"]["vllm_cfg"] = {
        "async_engine": True,
        "expose_http_server": True,
    }

    final_batch = BatchedDataDict[DatumSpec](
        {
            "message_log": [
                [
                    {
                        "token_ids": torch.tensor([1, 2]),
                        "role": "user",
                        "content": "What is 1+1?",
                    },
                    {
                        "token_ids": torch.tensor([3, 4]),
                        "role": "assistant",
                        "content": "2",
                    },
                ]
            ],
            "total_reward": torch.tensor([1.0]),
        }
    )
    mock_rollout_result = SimpleNamespace(
        final_batch=final_batch,
        rollout_metrics={
            "mean_gen_tokens_per_sample": 2.0,
            "score": 0.5,
        },
    )

    with (
        patch(
            "nemo_rl.algorithms.distillation.run_nemo_gym_rollout_sync",
            return_value=mock_rollout_result,
        ) as mock_nemo_gym_rollout,
        patch(
            "nemo_rl.algorithms.distillation.run_async_multi_turn_rollout"
        ) as mock_async_rollout,
        patch("nemo_rl.algorithms.distillation.run_multi_turn_rollout") as mock_rollout,
    ):
        val_metrics, validation_timings = validate(
            mock_components["student_generation"],
            mock_components["val_dataloader"],
            mock_components["tokenizer"],
            mock_components["val_task_to_env"],
            step=0,
            master_config=master_config,
        )

    mock_nemo_gym_rollout.assert_called_once()
    rollout_kwargs = mock_nemo_gym_rollout.call_args.kwargs
    assert rollout_kwargs["policy_generation"] is mock_components["student_generation"]
    assert rollout_kwargs["task_to_env"] is mock_components["val_task_to_env"]
    assert rollout_kwargs["generation_config"] is master_config.policy["generation"]
    assert rollout_kwargs["max_seq_len"] is None
    assert rollout_kwargs["max_rollout_turns"] is None
    assert rollout_kwargs["greedy"] is False
    assert rollout_kwargs["log_full_result_tables"] is False
    assert rollout_kwargs["skip_token_capture"] is True
    mock_async_rollout.assert_not_called()
    mock_rollout.assert_not_called()
    assert val_metrics["accuracy"] == 1.0
    assert val_metrics["avg_length"] == 2.0
    assert val_metrics["mean_gen_tokens_per_sample"] == 2.0
    assert val_metrics["score"] == 0.5
    assert isinstance(validation_timings, dict)


def test_validate_logs_data_when_logger_provided(mock_components):
    """Test that validation data is logged to JSONL when logger is provided."""
    mock_batch = BatchedDataDict[DatumSpec](
        {
            "message_log": [
                [
                    {
                        "role": "user",
                        "content": "test1",
                        "token_ids": torch.tensor([1, 2, 3]),
                    },
                    {
                        "role": "assistant",
                        "content": "response1",
                        "token_ids": torch.tensor([4, 5, 6]),
                    },
                ],
            ],
            "total_reward": torch.tensor([1.0]),
        }
    )
    mock_rollout_metrics = {"mean_gen_tokens_per_sample": 10.0}

    mock_logger = MagicMock()
    logged_data = {}

    def capture_log(data, filename):
        logged_data["data"] = data
        logged_data["filename"] = filename

    mock_logger.log_batched_dict_as_jsonl = MagicMock(side_effect=capture_log)

    master_config = mock_components["master_config"]
    master_config.distillation.val_batch_size = 1
    master_config.logger.num_val_samples_to_print = 1

    with (
        patch(
            "nemo_rl.algorithms.distillation.run_multi_turn_rollout",
            return_value=(mock_batch, mock_rollout_metrics),
        ),
        patch(
            "nemo_rl.algorithms.distillation.should_use_nemo_gym", return_value=False
        ),
        patch(
            "nemo_rl.algorithms.distillation.should_use_async_rollouts",
            return_value=False,
        ),
        patch("nemo_rl.algorithms.distillation.print_message_log_samples"),
    ):
        val_metrics, timing = validate(
            mock_components["student_generation"],
            mock_components["val_dataloader"],
            mock_components["tokenizer"],
            mock_components["val_task_to_env"],
            step=5,
            master_config=master_config,
            logger=mock_logger,
        )

    mock_logger.log_batched_dict_as_jsonl.assert_called_once()
    assert logged_data["filename"] == "val_data_step5.jsonl"
    assert "content" in logged_data["data"]
    assert "rewards" in logged_data["data"]


def test_validate_works_without_logger(mock_components):
    """Test that validation works when logger is None (backward compat)."""
    mock_batch = BatchedDataDict[DatumSpec](
        {
            "message_log": [
                [
                    {
                        "role": "user",
                        "content": "test1",
                        "token_ids": torch.tensor([1, 2, 3]),
                    },
                    {
                        "role": "assistant",
                        "content": "response1",
                        "token_ids": torch.tensor([4, 5, 6]),
                    },
                ],
            ],
            "total_reward": torch.tensor([1.0]),
        }
    )
    mock_rollout_metrics = {"mean_gen_tokens_per_sample": 10.0}

    master_config = mock_components["master_config"]
    master_config.logger.num_val_samples_to_print = 1

    with (
        patch(
            "nemo_rl.algorithms.distillation.run_multi_turn_rollout",
            return_value=(mock_batch, mock_rollout_metrics),
        ),
        patch(
            "nemo_rl.algorithms.distillation.should_use_nemo_gym", return_value=False
        ),
        patch(
            "nemo_rl.algorithms.distillation.should_use_async_rollouts",
            return_value=False,
        ),
        patch("nemo_rl.algorithms.distillation.print_message_log_samples"),
    ):
        val_metrics, timing = validate(
            mock_components["student_generation"],
            mock_components["val_dataloader"],
            mock_components["tokenizer"],
            mock_components["val_task_to_env"],
            step=5,
            master_config=master_config,
            logger=None,
        )

    assert "accuracy" in val_metrics
    assert "avg_length" in val_metrics


@pytest.mark.parametrize("student_composite", [False, True])
@pytest.mark.parametrize("teacher_composite", [False, True])
def test_check_vocab_equality_pass(
    monkeypatch, student_composite: bool, teacher_composite: bool
):
    student_tokenizer = MagicMock()
    student_tokenizer.get_vocab.return_value = {"a": 0, "b": 1}
    student_tokenizer.__len__.return_value = 2

    teacher_tokenizer = MagicMock()
    teacher_tokenizer.get_vocab.return_value = {"a": 0, "b": 1}
    teacher_tokenizer.__len__.return_value = 2

    student_config = PretrainedConfig(vocab_size=2)
    teacher_config = PretrainedConfig(vocab_size=2)
    if student_composite:
        student_config = PretrainedConfig(text_config=student_config)
    if teacher_composite:
        teacher_config = PretrainedConfig(text_config=teacher_config)

    monkeypatch.setattr(
        distil_mod.AutoTokenizer,
        "from_pretrained",
        lambda name: teacher_tokenizer,
    )
    monkeypatch.setattr(
        distil_mod.AutoConfig,
        "from_pretrained",
        lambda name: student_config if name == "student-model" else teacher_config,
    )

    # Should not raise
    check_vocab_equality(student_tokenizer, "student-model", "teacher-model")


def test_check_vocab_equality_vocab_mismatch_raises(monkeypatch):
    student_tokenizer = MagicMock()
    student_tokenizer.get_vocab.return_value = {"a": 0, "b": 1}
    student_tokenizer.__len__.return_value = 2

    teacher_tokenizer = MagicMock()
    teacher_tokenizer.get_vocab.return_value = {"a": 0, "c": 2}
    teacher_tokenizer.__len__.return_value = 2

    student_config = MagicMock()
    student_config.vocab_size = 2
    teacher_config = MagicMock()
    teacher_config.vocab_size = 2

    monkeypatch.setattr(
        distil_mod.AutoTokenizer,
        "from_pretrained",
        lambda name: teacher_tokenizer,
    )
    monkeypatch.setattr(
        distil_mod.AutoConfig,
        "from_pretrained",
        lambda name: student_config if name == "student-model" else teacher_config,
    )

    with pytest.raises(AssertionError):
        check_vocab_equality(student_tokenizer, "student-model", "teacher-model")


def test_check_vocab_equality_length_mismatch_raises(monkeypatch):
    # Same vocab mapping but different __len__ values
    vocab = {"a": 0, "b": 1}
    student_tokenizer = MagicMock()
    student_tokenizer.get_vocab.return_value = vocab
    student_tokenizer.__len__.return_value = 2

    teacher_tokenizer = MagicMock()
    teacher_tokenizer.get_vocab.return_value = vocab
    teacher_tokenizer.__len__.return_value = 3

    student_config = MagicMock()
    student_config.vocab_size = 2
    teacher_config = MagicMock()
    teacher_config.vocab_size = 2

    monkeypatch.setattr(
        distil_mod.AutoTokenizer,
        "from_pretrained",
        lambda name: teacher_tokenizer,
    )
    monkeypatch.setattr(
        distil_mod.AutoConfig,
        "from_pretrained",
        lambda name: student_config if name == "student-model" else teacher_config,
    )

    with pytest.raises(AssertionError):
        check_vocab_equality(student_tokenizer, "student-model", "teacher-model")


@pytest.mark.parametrize("student_composite", [False, True])
@pytest.mark.parametrize("teacher_composite", [False, True])
def test_check_vocab_equality_config_vocab_size_mismatch_raises(
    monkeypatch, student_composite: bool, teacher_composite: bool
):
    vocab = {"a": 0, "b": 1}
    student_tokenizer = MagicMock()
    student_tokenizer.get_vocab.return_value = vocab
    student_tokenizer.__len__.return_value = 2

    teacher_tokenizer = MagicMock()
    teacher_tokenizer.get_vocab.return_value = vocab
    teacher_tokenizer.__len__.return_value = 2

    student_config = PretrainedConfig(vocab_size=2)
    teacher_config = PretrainedConfig(vocab_size=3)
    if student_composite:
        student_config = PretrainedConfig(text_config=student_config)
    if teacher_composite:
        teacher_config = PretrainedConfig(text_config=teacher_config)

    monkeypatch.setattr(
        distil_mod.AutoTokenizer,
        "from_pretrained",
        lambda name: teacher_tokenizer,
    )
    monkeypatch.setattr(
        distil_mod.AutoConfig,
        "from_pretrained",
        lambda name: student_config if name == "student-model" else teacher_config,
    )

    with pytest.raises(AssertionError):
        check_vocab_equality(student_tokenizer, "student-model", "teacher-model")


def test_noncolocated_inference_requires_explicit_gpus_per_node_single_node():
    """Test that non-colocated inference requires explicit gpus_per_node when cluster.num_nodes=1."""
    from unittest.mock import MagicMock, patch

    from nemo_rl.algorithms.distillation import setup

    # Create minimal config with non-colocated inference but gpus_per_node=None
    master_config = MasterConfig.model_construct(
        **{
            "policy": {
                "offload_policy_before_refit": False,
                "offload_optimizer_for_refit": True,
                "generation": {
                    "temperature": 1.0,
                    "top_p": 1.0,
                    "top_k": None,
                    "val_temperature": 1.0,
                    "val_top_p": 1.0,
                    "val_top_k": None,
                    "backend": "vllm",
                    "vllm_cfg": {},
                    "colocated": {
                        "enabled": False,  # Non-colocated
                        "resources": {
                            "gpus_per_node": None,  # This should trigger error
                            "num_nodes": None,
                        },
                    },
                },
                "automodel_cfg": {
                    "enabled": False,
                },
            },
            "teacher": {
                "automodel_cfg": {
                    "enabled": False,
                },
            },
            "loss_fn": DistillationLossConfig(
                kl_type="forward",
                mixed_kl_weight=0.5,
                zero_outside_topk=False,
            ),
            "distillation": DistillationConfig.model_construct(
                seed=42,
                topk_logits_k=64,
                num_prompts_per_step=1,
                val_period=0,
                val_at_start=False,
                val_at_end=False,
            ),
            "data": {"shuffle": False},
            "logger": LoggerConfig.model_construct(),  # Config extraction requires this key
            "checkpointing": CheckpointingConfig.model_construct(),  # Config extraction requires this key
            "cluster": ClusterConfig(
                num_nodes=1,  # Single node
                gpus_per_node=8,
            ),
        }
    )

    tokenizer = MagicMock()
    dataset = MagicMock()
    dataset.__len__ = MagicMock(return_value=10)

    # Mock everything we don't need to test
    with (
        patch("nemo_rl.algorithms.distillation.Logger") as mock_logger,
        patch("nemo_rl.algorithms.distillation.CheckpointManager") as mock_checkpointer,
        patch("nemo_rl.algorithms.distillation.StatefulDataLoader"),
        pytest.raises(
            AssertionError,
            match="policy.generation.colocated.resources.gpus_per_node must be explicitly set",
        ),
    ):
        # Configure mocks to skip checkpoint loading
        mock_checkpointer.return_value.get_latest_checkpoint_path.return_value = None
        setup(master_config, tokenizer, dataset, None)


def test_distillation_rejects_mask_sample_rules():
    config = MasterConfig.model_construct(
        env={"mask_sample_rules": [{"field": "evaluation_completed", "equals": False}]},
    )
    with pytest.raises(ValueError, match="mask_sample_rules.*SingleController"):
        check_other(config, entrypoint=EntryPoint.DISTILLATION)


def test_distillation_rejects_sglang_generation(mock_components):
    master_config = mock_components["master_config"]
    master_config.policy["generation"]["backend"] = "sglang"
    with pytest.raises(ValueError, match="sglang generation.*distillation"):
        check_generation(master_config, entrypoint=EntryPoint.DISTILLATION)


@pytest.mark.parametrize("backend", ["sglang", "megatron"])
def test_gym_distillation_recommends_only_vllm(mock_components, backend):
    config = mock_components["master_config"]
    config.env["should_use_nemo_gym"] = True
    config.policy["generation"].update(backend=backend, mcore_generation_config={})

    with pytest.raises(ValueError, match=r"distillation\. Please use vLLM\."):
        check_generation(config, entrypoint=EntryPoint.DISTILLATION)


def test_distillation_rejects_teacher_automodel_pipeline_parallel(mock_components):
    master_config = mock_components["master_config"]
    master_config.policy["generation"]["colocated"]["enabled"] = True
    master_config.policy["automodel_cfg"] = {
        "enabled": True,
        "context_parallel_size": 1,
        "pipeline_parallel_size": 2,
        "sequence_parallel": False,
        "cpu_offload": False,
    }
    master_config.teacher["automodel_cfg"] = {
        **master_config.policy["automodel_cfg"],
        "pipeline_parallel_size": 1,
    }
    check_policy(master_config, entrypoint=EntryPoint.DISTILLATION)

    master_config.teacher["automodel_cfg"]["pipeline_parallel_size"] = 2

    with pytest.raises(ValueError, match="pipeline parallelism.*teacher"):
        check_policy(master_config, entrypoint=EntryPoint.DISTILLATION)


def test_distillation_rejects_megatron_dynamo(mock_components):
    config = mock_components["master_config"]
    config.policy["generation"] = {
        "backend": "megatron",
        "dynamo": True,
        "mcore_generation_config": {},
    }
    with pytest.raises(ValueError, match="dynamo=true.*SingleController"):
        check_generation(config, entrypoint=EntryPoint.DISTILLATION)


@pytest.mark.parametrize("transport", ["vllm_s3_sparse", "vllm_zmq_sparse"])
def test_distillation_rejects_remote_sparse_refit(mock_components, transport):
    config = mock_components["master_config"]
    config.policy["generation"].update(
        backend="vllm", vllm_cfg={}, refit_transport=transport
    )
    with pytest.raises(ValueError, match="remote sparse refit.*distillation"):
        check_generation(config, entrypoint=EntryPoint.DISTILLATION)


@pytest.mark.parametrize(
    "nodes, resources, message",
    [
        (1, {"gpus_per_node": 0}, "gpus_per_node must be explicitly set"),
        (1, {"gpus_per_node": 1, "num_nodes": 2}, "num_nodes must be 1"),
        (2, {"gpus_per_node": 2, "num_nodes": 0}, "num_nodes must be > 0"),
        (2, {"gpus_per_node": 1, "num_nodes": 1}, "equal to cluster.gpus_per_node"),
    ],
)
def test_distillation_checks_non_colocated_resources(nodes, resources, message):
    config = MasterConfig.model_construct(
        cluster=ClusterConfig(num_nodes=nodes, gpus_per_node=2),
        policy={
            "generation": {"colocated": {"enabled": False, "resources": resources}}
        },
    )
    with pytest.raises(ValueError, match=message):
        check_cross_section(config, entrypoint=EntryPoint.DISTILLATION)


def test_distillation_train_shuts_down_environments_after_failure():
    task_to_env = {"nemo_gym": MagicMock()}
    val_task_to_env = task_to_env

    with (
        patch.object(
            distil_mod,
            "_distillation_train_impl",
            side_effect=RuntimeError("rollout failed"),
        ),
        patch.object(distil_mod, "shutdown_environments") as shutdown,
        pytest.raises(RuntimeError, match="rollout failed"),
    ):
        distillation_train(
            student_policy=MagicMock(),
            teacher_policy=MagicMock(),
            student_generation=MagicMock(),
            dataloader=MagicMock(),
            val_dataloader=None,
            tokenizer=MagicMock(),
            loss_fn=MagicMock(),
            task_to_env=task_to_env,
            val_task_to_env=val_task_to_env,
            logger=MagicMock(),
            checkpointer=MagicMock(),
            distillation_save_state=MagicMock(),
            master_config=MagicMock(),
        )

    shutdown.assert_called_once_with(task_to_env, val_task_to_env)


def test_distillation_train_shuts_down_environments_after_success():
    task_to_env = {"nemo_gym": MagicMock()}

    with (
        patch.object(distil_mod, "_distillation_train_impl"),
        patch.object(distil_mod, "shutdown_environments") as shutdown,
    ):
        distillation_train(
            student_policy=MagicMock(),
            teacher_policy=MagicMock(),
            student_generation=MagicMock(),
            dataloader=MagicMock(),
            val_dataloader=None,
            tokenizer=MagicMock(),
            loss_fn=MagicMock(),
            task_to_env=task_to_env,
            val_task_to_env=task_to_env,
            logger=MagicMock(),
            checkpointer=MagicMock(),
            distillation_save_state=MagicMock(),
            master_config=MagicMock(),
        )

    shutdown.assert_called_once_with(task_to_env, task_to_env)


@pytest.mark.parametrize(
    ("refit_transport", "offload_policy_before_refit"),
    [(None, False), (None, True), ("nixl", False)],
)
@pytest.mark.parametrize("env_config", [{}, {"mask_sample_rules": []}])
def test_distillation_setup_non_colocated_smoke(
    monkeypatch, refit_transport, offload_policy_before_refit, env_config
):
    """Smoke test: calling setup with a non-colocated config should succeed."""
    from unittest.mock import MagicMock, patch

    import nemo_rl.algorithms.distillation as distil_mod

    # Single node cluster; inference uses a subset of GPUs on same node
    master_config = MasterConfig.model_construct(
        **{
            "policy": {
                "generation": {
                    "temperature": 1.0,
                    "top_p": 1.0,
                    "top_k": None,
                    "val_temperature": 1.0,
                    "val_top_p": 1.0,
                    "val_top_k": None,
                    "backend": "vllm",
                    "vllm_cfg": {},
                    "refit_transport": refit_transport,
                    "refit_cfg": None,
                    "colocated": {
                        "enabled": False,
                        "resources": {
                            "gpus_per_node": 8,  # inference on 8 GPU
                            "num_nodes": 1,
                        },
                    },
                },
                "automodel_cfg": {
                    "enabled": False,
                },
                "megatron_cfg": {
                    "enabled": offload_policy_before_refit,
                },
                "offload_policy_before_refit": offload_policy_before_refit,
                "offload_optimizer_for_refit": True,
                "model_name": "test-policy",
            },
            "teacher": {
                "model_name": "test-teacher",
                "automodel_cfg": {
                    "enabled": False,
                },
            },
            "loss_fn": DistillationLossConfig(
                kl_type="forward",
                mixed_kl_weight=0.5,
                zero_outside_topk=False,
            ),
            "distillation": DistillationConfig.model_construct(
                seed=42,
                topk_logits_k=64,
                num_prompts_per_step=1,
                max_num_epochs=10,
                max_num_steps=100,
                val_period=0,
                val_at_start=False,
                val_at_end=False,
            ),
            "data": {"shuffle": False},
            "logger": LoggerConfig.model_construct(),
            "checkpointing": CheckpointingConfig.model_construct(),
            "cluster": ClusterConfig(num_nodes=2, gpus_per_node=8),
        }
    )

    tokenizer = MagicMock()
    dataset = MagicMock()
    dataset.__len__ = MagicMock(return_value=1)

    # Skip tokenizer/vocab equality check inside setup
    monkeypatch.setenv("NRL_SKIP_DISTILLATION_TOKENIZER_CHECK", "1")

    ip_port = ("127.0.0.1", 12345)

    class DummyCluster:
        def __init__(self, *args, **kwargs):
            pass

        def world_size(self):
            return 1

        def get_master_address_and_port(self):
            return ip_port

    class DummyPolicy:
        collective_calls = []

        def __init__(self, *args, **kwargs):
            pass

        def prepare_refit_info(self):
            return {}

        def offload_after_refit(self):
            return None

        def init_collective(self, *args, **kwargs):
            self.collective_calls.append((args, kwargs))
            return [MagicMock()]

    class DummyVllmGeneration:
        collective_calls = []

        def __init__(self, *args, **kwargs):
            self.cfg = kwargs["config"]
            self.weight_synchronizer = None

        def finish_generation(self):
            return None

        def prepare_refit_info(self, *args, **kwargs):
            return None

        def init_collective(self, *args, **kwargs):
            self.collective_calls.append((args, kwargs))
            return [MagicMock()]

    with (
        patch.object(distil_mod, "RayVirtualCluster", DummyCluster),
        patch.object(distil_mod, "Logger"),
        patch.object(distil_mod, "CheckpointManager") as mock_ckpt_mgr,
        patch.object(distil_mod, "StatefulDataLoader"),
        patch.object(distil_mod, "Policy", DummyPolicy),
        patch.object(distil_mod, "VllmGeneration", DummyVllmGeneration),
        patch.object(
            distil_mod, "create_weight_synchronizer"
        ) as mock_create_synchronizer,
        patch.object(distil_mod, "build_nemo_gym_actors") as mock_spinup_nemo_gym,
        patch.object(distil_mod, "ray") as mock_ray,
    ):
        mock_ckpt_mgr.return_value.get_latest_checkpoint_path.return_value = None
        mock_ckpt_mgr.return_value.get_resume_paths.return_value = (None, None)
        mock_ray.get = MagicMock(return_value=None)

        # Should not raise
        master_config.env = env_config
        result = distil_mod.setup(master_config, tokenizer, dataset, None)

        # Basic shape check of returned tuple
        assert isinstance(result, tuple)
        assert result[3] is None
        mock_spinup_nemo_gym.assert_not_called()
        if refit_transport == "nixl" or offload_policy_before_refit:
            mock_create_synchronizer.assert_called_once()
            mock_create_synchronizer.return_value.init_communicator.assert_called_once()
            assert not DummyPolicy.collective_calls
            assert not DummyVllmGeneration.collective_calls
        else:
            mock_create_synchronizer.assert_not_called()
            assert DummyPolicy.collective_calls
            assert DummyVllmGeneration.collective_calls


def test_real_quant_distillation_setup_builds_vllm_from_student_config(monkeypatch):
    import nemo_rl.algorithms.distillation as distil_mod
    from nemo_rl.modelopt import utils as modelopt_utils

    events = []
    descriptor = {"quant_method": "modelopt", "quant_algo": "FP8"}

    master_config = MasterConfig.model_construct(
        **{
            "policy": {
                "model_name": "test-student",
                "quant_cfg": "/tmp/modelopt.yaml",
                "offload_policy_before_refit": False,
                "hf_config_overrides": {"architectures": ["TestStudent"]},
                "automodel_cfg": {"enabled": False},
                "megatron_cfg": {
                    "enabled": True,
                    "pipeline_model_parallel_size": 1,
                },
                "generation": {
                    "backend": "vllm",
                    "real_quant": True,
                    "quant_cfg": None,
                    "refit_transport": None,
                    "colocated": {
                        "enabled": True,
                        "resources": {"gpus_per_node": None, "num_nodes": None},
                    },
                    "vllm_cfg": {
                        "async_engine": False,
                        "precision": "bfloat16",
                        "enforce_eager": True,
                        "kv_cache_dtype": "auto",
                    },
                    "vllm_kwargs": {},
                },
            },
            "teacher": {
                "model_name": "test-teacher",
                "automodel_cfg": {"enabled": False},
            },
            "loss_fn": DistillationLossConfig(
                kl_type="forward",
                mixed_kl_weight=0.5,
                zero_outside_topk=False,
            ),
            "distillation": DistillationConfig.model_construct(
                seed=42,
                topk_logits_k=64,
                num_prompts_per_step=1,
                max_num_epochs=1,
                max_num_steps=1,
                val_period=0,
                val_at_start=False,
                val_at_end=False,
            ),
            "data": {"shuffle": False},
            "logger": {},
            "checkpointing": CheckpointingConfig.model_construct(),
            "cluster": ClusterConfig(num_nodes=1, gpus_per_node=2),
        }
    )

    class DummyCluster:
        def __init__(self, *_args, **_kwargs):
            pass

        def world_size(self):
            return 1

    class DummyPolicy:
        def __init__(self, *, name_prefix, **_kwargs):
            self.name_prefix = name_prefix
            self.cfg = _kwargs["config"]
            events.append(name_prefix)

        def get_real_quantization_config(self):
            events.append("config")
            return descriptor

        def offload_after_refit(self):
            if self.name_prefix == "student":
                events.append("offload")

        def prepare_for_training(self):
            events.append("restore")

        def prepare_refit_info(self):
            return {}

    class DummyVllmGeneration:
        weight_synchronizer = None

        def __init__(self, *, config, **_kwargs):
            events.append("vllm")
            assert config["vllm_kwargs"]["hf_overrides"] == {
                "architectures": ["TestStudent"],
                "quantization_config": descriptor,
            }

        def finish_generation(self):
            events.append("finish")

        def prepare_refit_info(self, _state):
            pass

    checkpointer = MagicMock()
    checkpointer.get_latest_checkpoint_path.return_value = None
    checkpointer.get_resume_paths.return_value = (None, None)
    dataloader = MagicMock()
    dataloader.__len__.return_value = 1
    monkeypatch.setenv("NRL_SKIP_DISTILLATION_TOKENIZER_CHECK", "1")
    monkeypatch.setattr(distil_mod, "RayVirtualCluster", DummyCluster)
    monkeypatch.setattr(distil_mod, "Logger", lambda *_a, **_k: MagicMock())
    monkeypatch.setattr(distil_mod, "CheckpointManager", lambda *_a, **_k: checkpointer)
    monkeypatch.setattr(distil_mod, "StatefulDataLoader", lambda *_a, **_k: dataloader)
    monkeypatch.setattr(distil_mod, "Policy", DummyPolicy)
    monkeypatch.setattr(distil_mod, "VllmGeneration", DummyVllmGeneration)
    monkeypatch.setattr(
        modelopt_utils,
        "validate_real_quant_policy_config",
        lambda _config: events.append("validate"),
    )

    dataset = MagicMock()
    dataset.__len__.return_value = 1
    check_generation_compatibility(master_config, entrypoint=EntryPoint.DISTILLATION)
    distil_mod.setup(master_config, MagicMock(), dataset, None)

    assert events[0] == "validate"
    student_start = events.index("student")
    assert events[student_start : student_start + 6] == [
        "student",
        "config",
        "offload",
        "vllm",
        "finish",
        "restore",
    ]


@pytest.mark.parametrize("vllm_start_fails", [False, True])
def test_distillation_setup_nemo_gym_uses_deferred_vllm(monkeypatch, vllm_start_fails):
    import nemo_rl.algorithms.distillation as distil_mod

    nemo_gym_config = {
        "num_gpu_nodes": 1,
        "invalid_tool_call_patterns": ["bad_call"],
        "thinking_tags": ["<think>"],
        "truncate_noncontiguous_episodes": True,
        "config_paths": ["gym.yaml"],
    }

    master_config = MasterConfig.model_construct(
        **{
            "policy": {
                "model_name": "test-policy",
                "tokenizer": {"name": "test-policy", "use_fastokens": False},
                "offload_policy_before_refit": False,
                "offload_optimizer_for_refit": True,
                "generation": {
                    "temperature": 1.0,
                    "top_p": 1.0,
                    "top_k": None,
                    "val_temperature": 1.0,
                    "val_top_p": 1.0,
                    "val_top_k": None,
                    "backend": "vllm",
                    "vllm_kwargs": {},
                    "vllm_cfg": {
                        "async_engine": True,
                        "expose_http_server": True,
                    },
                    "colocated": {
                        "enabled": True,
                    },
                },
                "automodel_cfg": {
                    "enabled": False,
                },
            },
            "teacher": {
                "model_name": "test-teacher",
                "automodel_cfg": {
                    "enabled": False,
                },
            },
            "loss_fn": DistillationLossConfig(
                kl_type="forward",
                mixed_kl_weight=0.5,
                zero_outside_topk=False,
            ),
            "distillation": DistillationConfig.model_construct(
                seed=42,
                topk_logits_k=64,
                num_prompts_per_step=1,
                max_num_epochs=1,
                max_num_steps=1,
                val_period=0,
                val_at_start=False,
                val_at_end=False,
            ),
            "data": {"shuffle": False},
            "env": {
                "should_use_nemo_gym": True,
                "nemo_gym": nemo_gym_config,
            },
            "logger": LoggerConfig.model_construct(),
            "checkpointing": CheckpointingConfig.model_construct(),
            "cluster": ClusterConfig(num_nodes=1, gpus_per_node=1),
        }
    )

    tokenizer = MagicMock()
    dataset = MagicMock()
    dataset.__len__ = MagicMock(return_value=1)
    monkeypatch.setenv("NRL_SKIP_DISTILLATION_TOKENIZER_CHECK", "1")
    nemo_gym_env_before = copy.deepcopy(master_config.env["nemo_gym"])

    created_vllm = []

    class DummyCluster:
        def __init__(self, *args, **kwargs):
            pass

    class DummyPolicy:
        def __init__(self, *args, **kwargs):
            pass

        def offload_after_refit(self):
            return None

        def prepare_refit_info(self):
            return {}

    class DummyVllmGeneration:
        def __init__(self, cluster, config, defer_model_load=False):
            self.cfg = config
            self.defer_model_load = defer_model_load
            self.client_base_urls = ["http://reserved-vllm"]
            # The per-job bearer token the real class generates when the
            # recipe requires one; Gym's model server must receive it.
            self.http_server_api_key = "k"
            self.load_and_start_called = False
            self.finish_generation_called = False
            self.prepare_refit_info_called = False
            created_vllm.append(self)

        def load_and_start(self):
            self.load_and_start_called = True
            if vllm_start_fails:
                raise RuntimeError("vLLM startup failed")

        def finish_generation(self):
            self.finish_generation_called = True

        def prepare_refit_info(self, *args, **kwargs):
            self.prepare_refit_info_called = True

    nemo_gym_actor = MagicMock()

    with (
        patch.object(distil_mod, "RayVirtualCluster", DummyCluster),
        patch.object(distil_mod, "Logger") as mock_logger_cls,
        patch.object(distil_mod, "CheckpointManager") as mock_ckpt_mgr,
        patch.object(distil_mod, "StatefulDataLoader"),
        patch.object(distil_mod, "Policy", DummyPolicy),
        patch.object(distil_mod, "VllmGeneration", DummyVllmGeneration),
        patch.object(
            distil_mod, "build_nemo_gym_actors", return_value=nemo_gym_actor
        ) as mock_spinup_nemo_gym,
        patch.object(distil_mod, "ray") as mock_ray,
    ):
        mock_logger_cls.return_value.base_log_dir = "/tmp/distillation-test-logs"
        mock_ckpt_mgr.return_value.get_latest_checkpoint_path.return_value = None
        mock_ckpt_mgr.return_value.get_resume_paths.return_value = (None, None)
        mock_ray.get_runtime_context.return_value.get_node_id.return_value = "a" * 56
        mock_ray.get.return_value = None

        if vllm_start_fails:
            with pytest.raises(RuntimeError, match="vLLM startup failed"):
                distil_mod.setup(master_config, tokenizer, dataset, None)
        else:
            result = distil_mod.setup(master_config, tokenizer, dataset, None)

    assert created_vllm
    assert created_vllm[0].defer_model_load is True
    assert created_vllm[0].load_and_start_called
    if vllm_start_fails:
        nemo_gym_actor.shutdown.assert_called_once_with()
        return

    assert created_vllm[0].finish_generation_called
    assert created_vllm[0].prepare_refit_info_called
    assert result[2] is created_vllm[0]
    assert result[3] is nemo_gym_actor

    # The gym actor must target the deferred vLLM's servers, and distillation
    # must not require routed experts (it never configures vLLM to emit them).
    # The tokenizer is installed on the actor at spinup, inside the factory,
    # rather than passed per rollout call.
    mock_spinup_nemo_gym.assert_called_once_with(
        master_config.env,
        base_urls=["http://reserved-vllm"],
        model_name="test-policy",
        tokenizer=tokenizer,
        enable_router_replay=False,
        use_fastokens=False,
        policy_api_key="k",
        turn_checkpointing_enabled=False,
    )
    # Building the actor leaves the configured keys alone. setup() adds only the
    # Gym log dir, under this run's log dir.
    assert master_config.env["nemo_gym"] == {
        **nemo_gym_env_before,
        "nemo_gym_log_dir": "/tmp/distillation-test-logs/nemo_gym",
    }


def test_nemo_gym_distillation_runner_uses_setup_actor():
    from examples.nemo_gym import run_distillation_nemo_gym as runner

    master_config = MasterConfig.model_construct(
        policy={
            "tokenizer": {"name": "test-tokenizer"},
            "generation": {"backend": "vllm"},
        },
        teacher={},
        loss_fn={},
        distillation=DistillationConfig(max_val_samples=None),
        data={"train": {}},
        env={"should_use_nemo_gym": True, "nemo_gym": {}},
        logger=LoggerConfig(log_dir="/tmp/logs"),
        checkpointing=CheckpointingConfig.model_construct(enabled=False),
        cluster={},
    )

    tokenizer = MagicMock()
    student_policy = MagicMock()
    teacher_policy = MagicMock()
    student_generation = MagicMock()
    nemo_gym_actor = MagicMock()
    dataloader = MagicMock()
    loss_fn = MagicMock()
    logger = MagicMock()
    checkpointer = MagicMock()
    distillation_state = MagicMock()

    raw_config = master_config.model_dump()
    with (
        patch.object(runner, "register_omegaconf_resolvers"),
        patch.object(
            runner,
            "parse_args",
            return_value=(SimpleNamespace(config="config.yaml"), []),
        ),
        patch.object(runner, "load_config", return_value=raw_config),
        patch.object(runner, "parse_hydra_overrides", side_effect=lambda cfg, _: cfg),
        patch.object(runner, "OmegaConf") as mock_omegaconf,
        patch.object(runner, "validate_config", return_value=master_config) as validate,
        patch.object(runner, "get_next_experiment_dir", return_value="/tmp/logs/exp"),
        patch.object(runner, "get_tokenizer", return_value=tokenizer),
        patch.object(
            runner,
            "configure_generation_config",
            side_effect=lambda cfg, _: cfg,
        ),
        patch.object(runner, "setup_nemo_gym_config"),
        patch.object(runner, "should_use_nemo_gym", return_value=True),
        patch.object(runner, "setup_response_data", return_value=(MagicMock(), None)),
        patch.object(runner, "init_ray"),
        patch.object(runner, "setup") as mock_setup,
        patch.object(runner, "distillation_train") as mock_train,
    ):
        mock_omegaconf.to_container.side_effect = lambda cfg, resolve=True: cfg
        mock_setup.return_value = (
            student_policy,
            teacher_policy,
            student_generation,
            nemo_gym_actor,
            dataloader,
            None,
            loss_fn,
            logger,
            checkpointer,
            distillation_state,
            master_config,
        )

        runner.main()

    validate.assert_called_once_with(
        raw_config, entrypoint=EntryPoint.DISTILLATION, config_type=runner.MasterConfig
    )
    mock_setup.assert_called_once()
    train_args = mock_train.call_args.args
    assert train_args[7] == {"nemo_gym": nemo_gym_actor}
    assert train_args[8] is train_args[7]


def test_noncolocated_inference_requires_explicit_gpus_per_node_multi_node():
    """Test that non-colocated inference requires explicit gpus_per_node when cluster.num_nodes>1."""
    from unittest.mock import MagicMock, patch

    from nemo_rl.algorithms.distillation import setup

    # Create minimal config with non-colocated inference but gpus_per_node=None
    master_config = MasterConfig.model_construct(
        **{
            "policy": {
                "offload_policy_before_refit": False,
                "offload_optimizer_for_refit": True,
                "generation": {
                    "temperature": 1.0,
                    "top_p": 1.0,
                    "top_k": None,
                    "val_temperature": 1.0,
                    "val_top_p": 1.0,
                    "val_top_k": None,
                    "backend": "vllm",
                    "vllm_cfg": {},
                    "colocated": {
                        "enabled": False,  # Non-colocated
                        "resources": {
                            "gpus_per_node": None,  # This should trigger error
                            "num_nodes": 1,  # Use 1 node for inference
                        },
                    },
                },
                "automodel_cfg": {
                    "enabled": False,
                },
            },
            "teacher": {
                "automodel_cfg": {
                    "enabled": False,
                },
            },
            "loss_fn": DistillationLossConfig(
                kl_type="forward",
                mixed_kl_weight=0.5,
                zero_outside_topk=False,
            ),
            "distillation": DistillationConfig.model_construct(
                seed=42,
                topk_logits_k=64,
                max_num_epochs=10,
                max_num_steps=100,
                num_prompts_per_step=1,
                val_period=0,
                val_at_start=False,
                val_at_end=False,
            ),
            "data": {"shuffle": False},
            "logger": LoggerConfig.model_construct(),  # Config extraction requires this key
            "checkpointing": CheckpointingConfig.model_construct(),  # Config extraction requires this key
            "cluster": ClusterConfig(
                num_nodes=2,  # Multi-node
                gpus_per_node=8,
            ),
        }
    )

    tokenizer = MagicMock()
    dataset = MagicMock()
    dataset.__len__ = MagicMock(return_value=10)

    # Mock everything we don't need to test
    with (
        patch("nemo_rl.algorithms.distillation.Logger") as mock_logger,
        patch("nemo_rl.algorithms.distillation.CheckpointManager") as mock_checkpointer,
        patch("nemo_rl.algorithms.distillation.StatefulDataLoader"),
        pytest.raises(
            AssertionError,
            match="policy.generation.colocated.resources.gpus_per_node must be explicitly set",
        ),
    ):
        # Configure mocks to skip checkpoint loading
        mock_checkpointer.return_value.get_latest_checkpoint_path.return_value = None
        setup(master_config, tokenizer, dataset, None)
