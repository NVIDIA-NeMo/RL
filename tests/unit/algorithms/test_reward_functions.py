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

import math

import pytest
import torch
from pydantic import ValidationError

from nemo_rl.algorithms.grpo import (
    GRPOConfig,
    RewardScalingConfig,
    add_grpo_token_loss_masks_and_generation_logprobs,
    scale_rewards,
)
from nemo_rl.algorithms.ppo import PPOConfig
from nemo_rl.algorithms.reward_functions import (
    LengthRewardConfig,
    LoopingRewardConfig,
    RewardShapingConfig,
    apply_reward_shaping,
)
from nemo_rl.data.interfaces import DatumSpec
from nemo_rl.distributed.batched_data_dict import BatchedDataDict
from tests.unit.algorithms.utils import create_mock_batch_with_responses


class TestRewardScalingValidation:
    """Validate active bounds at configuration construction on every path."""

    @pytest.mark.parametrize(
        ("target_min", "target_max"), [(-1.0, 1.0), (1.0, 1.0), (1.0, -1.0)]
    )
    def test_accepts_finite_target_intervals(
        self, target_min: float, target_max: float
    ) -> None:
        config = RewardScalingConfig(
            enabled=True, target_min=target_min, target_max=target_max
        )
        assert (config.target_min, config.target_max) == (target_min, target_max)

    @pytest.mark.parametrize(("source_min", "source_max"), [(1.0, 1.0), (1.0, 0.0)])
    def test_rejects_empty_or_inverted_source_interval(
        self, source_min: float, source_max: float
    ) -> None:
        with pytest.raises(ValidationError, match="reward_scaling.source_min"):
            RewardScalingConfig(
                enabled=True, source_min=source_min, source_max=source_max
            )

    @pytest.mark.parametrize(
        "bound", ["source_min", "source_max", "target_min", "target_max"]
    )
    @pytest.mark.parametrize("value", [math.nan, math.inf, -math.inf])
    def test_rejects_non_finite_bounds(self, bound: str, value: float) -> None:
        with pytest.raises(ValidationError, match="bounds must be finite"):
            RewardScalingConfig(
                enabled=True,
                source_min=value if bound == "source_min" else 0.0,
                source_max=value if bound == "source_max" else 1.0,
                target_min=value if bound == "target_min" else 0.0,
                target_max=value if bound == "target_max" else 1.0,
            )

    def test_ignores_unused_invalid_bounds_when_disabled(self) -> None:
        config = RewardScalingConfig(
            enabled=False,
            source_min=1.0,
            source_max=1.0,
            target_min=math.nan,
            target_max=math.inf,
        )
        assert not config.enabled

    @pytest.mark.parametrize("algorithm_type", [GRPOConfig, PPOConfig])
    @pytest.mark.parametrize(
        "bounds",
        [
            {"source_min": 1.0, "source_max": 1.0},
            {"source_min": 1.0, "source_max": 0.0},
            {"source_min": math.nan},
            {"target_max": math.inf},
        ],
    )
    def test_algorithm_config_rejects_invalid_scaling(
        self,
        algorithm_type: type[GRPOConfig] | type[PPOConfig],
        bounds: dict[str, float],
    ) -> None:
        with pytest.raises(ValidationError) as error:
            algorithm_type(reward_scaling={"enabled": True, **bounds})
        assert error.value.errors()[0]["loc"] == ("reward_scaling",)


class TestRewardShapingValidation:
    """Reject invalid active settings when either algorithm loads its config."""

    @pytest.mark.parametrize("max_response_length", [256, 512, 1024])
    def test_warns_when_the_buffer_covers_the_response_length(
        self, max_response_length: int, recwarn: pytest.WarningsRecorder
    ) -> None:
        LengthRewardConfig(
            enabled=True,
            overlong_buffer_length=512,
            overlong_buffer_penalty=1,
            max_response_length=max_response_length,
        )

        assert len(recwarn) == int(max_response_length <= 512)
        if recwarn:
            message = str(recwarn[0].message)
            assert (
                f"reward_shaping.length_rewards.max_response_length={max_response_length}"
                in message
            )
            assert "reward_shaping.length_rewards.overlong_buffer_length=512" in message

    def test_accepts_a_zero_overlong_penalty(self) -> None:
        RewardShapingConfig(
            enabled=True,
            overlong_buffer_length=512,
            overlong_buffer_penalty=0,
            max_response_length=4096,
        )

    @pytest.mark.parametrize("algorithm_type", [GRPOConfig, PPOConfig])
    @pytest.mark.parametrize(
        ("buffer_length", "penalty", "max_length", "coef"),
        [
            (None, 1.0, 4096, None),
            (512, None, 4096, None),
            (512, 1.0, None, None),
            (0, 1.0, 4096, None),
            (-1, 1.0, 4096, None),
            (512, -1.0, 4096, None),
            (512, math.nan, 4096, None),
            (512, math.inf, 4096, None),
            (512, -math.inf, 4096, None),
            (512, 1.0, 4096, -0.1),
            (512, 1.0, 4096, 1.1),
        ],
    )
    def test_algorithm_reports_the_invalid_shaping_field(
        self,
        algorithm_type: type[GRPOConfig] | type[PPOConfig],
        buffer_length: int | None,
        penalty: float | None,
        max_length: int | None,
        coef: float | None,
    ) -> None:
        # Revalidate an existing model too, including settings mutated after loading.
        shaping = RewardShapingConfig.model_construct(
            length_rewards=LengthRewardConfig.model_construct(
                enabled=True,
                overlong_buffer_length=buffer_length,
                overlong_buffer_penalty=penalty,
                max_response_length=max_length,
                stop_properly_penalty_coef=coef,
            )
        )
        with pytest.raises(ValidationError) as error:
            algorithm_type(reward_shaping=shaping)
        assert error.value.errors()[0]["loc"] == ("reward_shaping", "length_rewards")

    @pytest.mark.parametrize("coef", [0.0, 0.5, 1.0])
    def test_truncation_mode_accepts_ignored_invalid_dapo_settings(
        self, coef: float, recwarn: pytest.WarningsRecorder
    ) -> None:
        LengthRewardConfig(
            enabled=True,
            stop_properly_penalty_coef=coef,
            overlong_buffer_length=0,
            overlong_buffer_penalty=math.nan,
            max_response_length=-1,
        )
        assert not recwarn

    def test_disabled_shaping_accepts_ignored_invalid_settings(
        self, recwarn: pytest.WarningsRecorder
    ) -> None:
        LengthRewardConfig(
            enabled=False,
            overlong_buffer_length=0,
            overlong_buffer_penalty=math.inf,
            max_response_length=-1,
            stop_properly_penalty_coef=-1.0,
        )
        assert not recwarn


def test_reward_scaling_disabled():
    """Test that when reward scaling is disabled, rewards remain unchanged."""
    batch = create_mock_batch_with_responses(
        num_samples=3, response_lengths=[10, 20, 30], initial_rewards=[1.0, 0.5, 0.8]
    )

    original_rewards = batch["total_reward"].clone()
    config = RewardScalingConfig(enabled=False)
    result_batch = scale_rewards(batch, config)
    assert torch.allclose(result_batch["total_reward"], original_rewards)
    assert result_batch is batch  # Should return the same batch object


def test_reward_scaling_base():
    """Test that rewards are linearly scaled from [0.0, 1.0] to [0.0, 0.7]."""
    batch = create_mock_batch_with_responses(
        num_samples=3, response_lengths=[10, 20, 30], initial_rewards=[1.0, 0.5, 0.8]
    )

    config = RewardScalingConfig(
        enabled=True, source_min=0.0, source_max=1.0, target_min=0.0, target_max=0.7
    )

    result_batch = scale_rewards(batch, config)
    # Calculate expected rewards manually
    # Response 0: length=10, initial_reward=1.0, clip_initial_reward=1.0, scaled_reward=0.0 + [(1-0.0)/(1.0-0.0)]*(0.7-0) =  0.7
    # Response 1: length=20, initial_reward=0.5, clip_initial_reward=0.5, scaled_reward=0.0 + [(0.5-0.0)/(1.0-0.0)]*(0.7-0) =  0.35
    # Response 2: length=30, initial_reward=0.8, clip_initial_reward=0.8, scaled_reward=0.0 + [(0.8-0.0)/(1.0-0.0)]*(0.7-0) =  0.56

    expected_rewards = torch.tensor([0.7, 0.35, 0.56])
    assert torch.allclose(result_batch["total_reward"], expected_rewards)
    assert result_batch is batch  # Should return the same batch object


def test_reward_scaling_dapo():
    """Test that verifies binary rewards 0/1 are scaled to -1.0/1.0 respectively used in DAPO algorithm."""
    batch = create_mock_batch_with_responses(
        num_samples=5,
        response_lengths=[10, 20, 30, 40, 50],
        initial_rewards=[1.0, 0.0, 0.0, 1.0, 0.0],
    )

    config = RewardScalingConfig(
        enabled=True, source_min=0.0, source_max=1.0, target_min=-1.0, target_max=1.0
    )

    result_batch = scale_rewards(batch, config)
    expected_rewards = torch.tensor([1.0, -1.0, -1.0, 1.0, -1.0])

    assert torch.allclose(result_batch["total_reward"], expected_rewards)
    assert result_batch is batch  # Should return the same batch object


def test_reward_scaling_clipping():
    """Test that verifies the out-of-range rewards are clipped and scaled to the target range."""
    batch = create_mock_batch_with_responses(
        num_samples=6,
        response_lengths=[10, 20, 30, 40, 50, 60],
        initial_rewards=[-2.8, -0.25, 1.5, 0.5, 2.0, 2.5],
    )

    config = RewardScalingConfig(
        enabled=True, source_min=-2.0, source_max=2.0, target_min=-1.0, target_max=1.0
    )

    result_batch = scale_rewards(batch, config)
    # Calculate expected rewards manually
    # Response 0: initial_reward=-2.8, clip_initial_reward=-2.0, scaled_reward=-1.0 + [(-2.0-(-2.0))/(2.0-(-2.0))]*(1.0-(-1.0)) =  -1.0
    # Response 1: initial_reward=-0.25, clip_initial_reward=-0.25, scaled_reward=-1.0 + [(-0.25-(-2.0))/(2.0-(-2.0))]*(1.0-(-1.0)) =  -0.125
    # Response 2: initial_reward=1.5, clip_initial_reward=1.5, scaled_reward=-1.0 + [(1.5-(-2.0))/(2.0-(-2.0))]*(1.0-(-1.0)) =  0.75
    # Response 3: initial_reward=0.5, clip_initial_reward=0.5, scaled_reward=-1.0 + [(0.5-(-2.0))/(2.0-(-2.0))]*(1.0-(-1.0)) =  0.25
    # Response 4: initial_reward=2.0, clip_initial_reward=2.0, scaled_reward=-1.0 + [(2.0-(-2.0))/(2.0-(-2.0))]*(1.0-(-1.0)) =  1.0
    # Response 5: initial_reward=2.5, clip_initial_reward=2.0, scaled_reward=-1.0 + [(2.0-(-2.0))/(2.0-(-2.0))]*(1.0-(-1.0)) =  1.0

    expected_rewards = torch.tensor([-1.0, -0.125, 0.75, 0.25, 1.0, 1.0])

    assert torch.allclose(result_batch["total_reward"], expected_rewards)
    assert result_batch is batch  # Should return the same batch object


def test_reward_shaping_disabled():
    """Test that when reward shaping is disabled, rewards remain unchanged."""
    # Create batch with various response lengths
    batch = create_mock_batch_with_responses(
        num_samples=3, response_lengths=[10, 20, 30], initial_rewards=[1.0, 0.5, 0.8]
    )

    original_rewards = batch["total_reward"].clone()

    # Disabled reward shaping config
    config = RewardShapingConfig(
        enabled=False,
        overlong_buffer_length=5,
        overlong_buffer_penalty=0.1,
        max_response_length=25,
    )

    # Apply reward shaping
    result_batch = apply_reward_shaping(batch, config)

    # Rewards should remain unchanged
    assert torch.allclose(result_batch["total_reward"], original_rewards)
    assert result_batch is batch  # Should return the same batch object


def test_reward_shaping_no_penalties():
    """Test reward shaping when all responses are within acceptable length."""
    # Create batch where all responses are shorter than expected length
    batch = create_mock_batch_with_responses(
        num_samples=3,
        response_lengths=[10, 15, 18],  # All <= 20 (expected_response_length)
        initial_rewards=[1.0, 0.5, 0.8],
    )

    original_rewards = batch["total_reward"].clone()

    # Config: max_response_length=25, overlong_buffer_length=5 -> expected_response_length=20
    config = RewardShapingConfig(
        enabled=True,
        overlong_buffer_length=5,
        overlong_buffer_penalty=1.0,
        max_response_length=25,
    )

    # Apply reward shaping
    result_batch = apply_reward_shaping(batch, config)

    # Since no responses exceed expected length, rewards should remain unchanged
    assert torch.allclose(result_batch["total_reward"], original_rewards)


def test_reward_shaping_with_penalties():
    """Test reward shaping when responses exceed expected length and receive penalties."""
    # Create batch with responses of varying lengths
    batch = create_mock_batch_with_responses(
        num_samples=4,
        response_lengths=[10, 22, 25, 30],  # expected_response_length = 20
        initial_rewards=[1.0, 0.8, 0.6, 0.4],
    )

    # Config: max_response_length=25, overlong_buffer_length=5 -> expected_response_length=20
    config = RewardShapingConfig(
        enabled=True,
        overlong_buffer_length=5,
        overlong_buffer_penalty=0.5,
        max_response_length=25,
    )

    # Apply reward shaping
    result_batch = apply_reward_shaping(batch, config)

    # Calculate expected rewards manually
    # Response 0: length=10, exceed_length=10-20=-10 (no penalty, reward stays 1.0)
    # Response 1: length=22, exceed_length=22-20=2, penalty=min(-2/5*0.5, 0)=-0.2, reward=0.8-0.2=0.6
    # Response 2: length=25, exceed_length=25-20=5, penalty=min(-5/5*0.5, 0)=-0.5, reward=0.6-0.5=0.1
    # Response 3: length=30, exceed_length=30-20=10, penalty=min(-10/5*0.5, 0)=-1.0, reward=0.4-1.0=-0.6

    expected_rewards = torch.tensor([1.0, 0.6, 0.1, -0.6])
    assert torch.allclose(result_batch["total_reward"], expected_rewards, atol=1e-6)


def test_reward_shaping_preserves_unshaped_reward_overlong():
    """Reward shaping must save the pre-shaping reward so dynamic sampling can
    filter prompt groups on the raw task metric, not on shaped reward whose
    std is corrupted by length-dependent overlong penalties.
    """
    raw_rewards = [0.0, 0.0, 0.0, 0.0]
    batch = create_mock_batch_with_responses(
        num_samples=4,
        response_lengths=[10, 22, 25, 30],
        initial_rewards=raw_rewards,
    )

    config = RewardShapingConfig(
        enabled=True,
        overlong_buffer_length=5,
        overlong_buffer_penalty=0.5,
        max_response_length=25,
    )

    result_batch = apply_reward_shaping(batch, config)

    # Shaped rewards differ across the group due to length-based penalty even
    # though all raw rewards are 0 (i.e. all responses are wrong).
    expected_shaped = torch.tensor([0.0, -0.2, -0.5, -1.0])
    assert torch.allclose(result_batch["total_reward"], expected_shaped, atol=1e-6)

    # The unshaped reward must be retained verbatim.
    assert "unshaped_total_reward" in result_batch
    assert torch.allclose(
        result_batch["unshaped_total_reward"], torch.tensor(raw_rewards)
    )
    # The two tensors must be independent — mutating one must not affect the other.
    assert (
        result_batch["unshaped_total_reward"].data_ptr()
        != result_batch["total_reward"].data_ptr()
    )


def test_reward_shaping_preserves_unshaped_reward_stop_properly():
    """The stop-properly penalty path must also preserve the raw reward."""
    raw_rewards = [1.0, 0.8, 0.6, 0.4]
    batch = create_mock_batch_with_responses(
        num_samples=4,
        response_lengths=[10, 20, 30, 40],
        initial_rewards=raw_rewards,
    )
    batch["truncated"] = torch.tensor([False, True, False, True])

    config = RewardShapingConfig(enabled=True, stop_properly_penalty_coef=0.5)
    result_batch = apply_reward_shaping(batch, config)

    assert "unshaped_total_reward" in result_batch
    assert torch.allclose(
        result_batch["unshaped_total_reward"], torch.tensor(raw_rewards)
    )


def test_only_legacy_length_settings_emit_a_deprecation_warning(
    recwarn: pytest.WarningsRecorder,
) -> None:
    legacy = RewardShapingConfig(enabled=True, stop_properly_penalty_coef=0.5)
    assert legacy.length_rewards.stop_properly_penalty_coef == 0.5
    warning = recwarn.pop(FutureWarning)
    assert "deprecated" in str(warning.message)
    assert "reward_shaping.length_rewards" in str(warning.message)

    RewardShapingConfig(length_rewards=legacy.length_rewards)
    RewardShapingConfig(enabled=False, length_rewards=LengthRewardConfig(enabled=False))
    assert not recwarn


def test_loop_only_overrides_inherited_length_shaping() -> None:
    with pytest.warns(UserWarning, match="length_rewards.enabled overrides"):
        config = RewardShapingConfig(
            enabled=True,
            stop_properly_penalty_coef=0.5,
            overlong_buffer_length=4,
            overlong_buffer_penalty=1.0,
            max_response_length=8,
            combine_stop_properly_and_overlong=True,
            clamp_overlong_penalty=True,
            length_rewards=LengthRewardConfig(enabled=False),
            looping_rewards=LoopingRewardConfig(enabled=True),
        )
    batch = BatchedDataDict(
        total_reward=torch.full((2,), 4.0),
        is_looping=[True, False],
        response_token_lengths=torch.tensor([16, 16]),
        truncated=torch.tensor([True, True]),
    )
    result = apply_reward_shaping(batch, config)
    torch.testing.assert_close(result["total_reward"], torch.tensor([0.0, 4.0]))

    config.length_rewards.enabled = True
    batch["total_reward"] = result["unshaped_total_reward"]
    result = apply_reward_shaping(batch, config)
    torch.testing.assert_close(result["total_reward"], torch.tensor([0.0, 1.0]))


def test_loop_label_cannot_broadcast_across_rewards() -> None:
    config = RewardShapingConfig(looping_rewards=LoopingRewardConfig(enabled=True))
    batch = BatchedDataDict(total_reward=torch.ones(2), is_looping=[True])
    with pytest.raises(ValueError, match="one is_looping label per reward"):
        apply_reward_shaping(batch, config)


@pytest.mark.parametrize("length_mode", ["truncation", "dapo"])
def test_loop_zeroing_composes_with_length_shaping(length_mode: str) -> None:
    batch = create_mock_batch_with_responses(
        num_samples=4,
        response_lengths=[8, 8, 4, 4],
        initial_rewards=[2.0] * 4,
    )
    batch["is_looping"] = [True, False, None, 1]
    batch["truncated"] = torch.tensor([True, True, False, False])
    batch["reward/a"] = torch.full((4,), 3.0)
    batch["verifier_reward"] = torch.full((4,), 2.0)
    batch["sample_mask"] = torch.tensor([1.0, 0.0, 1.0, 1.0])
    batch["token_mask"] = torch.ones(4, 8)
    preserved = {
        key: batch[key].clone()
        for key in ("verifier_reward", "sample_mask", "token_mask", "truncated")
    }
    config = RewardShapingConfig(
        looping_rewards=LoopingRewardConfig(enabled=True),
        length_rewards=LengthRewardConfig(
            enabled=True,
            stop_properly_penalty_coef=0.5 if length_mode == "truncation" else None,
            overlong_buffer_length=4 if length_mode == "dapo" else None,
            overlong_buffer_penalty=1.0 if length_mode == "dapo" else None,
            max_response_length=8 if length_mode == "dapo" else None,
        ),
    )

    result = apply_reward_shaping(batch, config)

    # Both length modes leave reward 1 before zeroing the confirmed loop.
    torch.testing.assert_close(
        result["total_reward"], torch.tensor([0.0, 1.0, 2.0, 2.0])
    )
    torch.testing.assert_close(result["reward/a"], torch.tensor([0.0, 3.0, 3.0, 3.0]))
    torch.testing.assert_close(result["unshaped_total_reward"], torch.full((4,), 2.0))
    for key, value in preserved.items():
        torch.testing.assert_close(result[key], value)
    assert result["is_looping"] == [True, False, None, 1]


def test_reward_shaping_disabled_does_not_save_unshaped_reward():
    """When shaping is disabled, the unshaped_total_reward field should not be added."""
    batch = create_mock_batch_with_responses(
        num_samples=3, response_lengths=[10, 20, 30], initial_rewards=[1.0, 0.5, 0.8]
    )

    config = RewardShapingConfig(
        enabled=False,
        overlong_buffer_length=5,
        overlong_buffer_penalty=0.1,
        max_response_length=25,
    )

    result_batch = apply_reward_shaping(batch, config)
    assert "unshaped_total_reward" not in result_batch


def test_reward_shaping_missing_config_values():
    """Test that missing required DAPO config values raise ValueError."""
    batch = create_mock_batch_with_responses(
        num_samples=1, response_lengths=[20], initial_rewards=[1.0]
    )

    config = RewardShapingConfig(
        enabled=False,
        overlong_buffer_penalty=0.1,
        max_response_length=25,
    )
    config.length_rewards.enabled = True

    with pytest.raises(ValueError, match="DAPO reward shaping is currently supported"):
        apply_reward_shaping(batch, config)

    config.length_rewards.overlong_buffer_length = 5
    config.length_rewards.overlong_buffer_penalty = None

    with pytest.raises(ValueError, match="DAPO reward shaping is currently supported"):
        apply_reward_shaping(batch, config)

    config.length_rewards.overlong_buffer_penalty = 0.1
    config.length_rewards.max_response_length = None

    with pytest.raises(ValueError, match="DAPO reward shaping is currently supported"):
        apply_reward_shaping(batch, config)


def test_reward_shaping_missing_assistant_response():
    """Test that missing assistant response raises assertion error."""
    # Create a batch with only user messages (no assistant responses)
    message_logs = [
        [{"role": "user", "content": "Question", "token_ids": torch.tensor([1, 2, 3])}]
    ]

    batch = BatchedDataDict[DatumSpec](
        {
            "task_name": ["math"],
            "message_log": message_logs,
            "extra_env_info": [{}],
            "loss_multiplier": torch.ones(1),
            "total_reward": torch.tensor([1.0]),
        }
    )

    config = RewardShapingConfig(
        enabled=True,
        overlong_buffer_length=5,
        overlong_buffer_penalty=0.1,
        max_response_length=25,
    )

    with pytest.raises(
        AssertionError, match="Assistant response not found during reward shaping"
    ):
        apply_reward_shaping(batch, config)


def _response_token_lengths(message_logs: list) -> torch.Tensor:
    add_grpo_token_loss_masks_and_generation_logprobs(message_logs)
    return torch.stack(
        [torch.cat([m["token_loss_mask"] for m in log]).sum() for log in message_logs]
    )


@pytest.mark.parametrize("decomposed", [False, True])
def test_reward_shaping_counts_all_assistant_turns(decomposed: bool) -> None:
    """Both input paths count every generated assistant turn."""

    def turn(role: str, n: int) -> dict:
        message = {
            "role": role,
            "content": "",
            "token_ids": torch.zeros(n, dtype=torch.long),
        }
        if role == "assistant":
            message["generation_logprobs"] = torch.zeros(n)
        return message

    message_logs = [
        # Single turn: 15 assistant tokens, within the expected length of 20.
        [turn("user", 5), turn("assistant", 15)],
        # Two turns: 15 + 10 = 25 assistant tokens, 5 over the expected length.
        [
            turn("user", 5),
            turn("assistant", 15),
            turn("environment", 3),
            turn("assistant", 10),
        ],
    ]
    batch = BatchedDataDict(
        {"message_log": message_logs, "total_reward": torch.tensor([1.0, 1.0])}
    )
    if decomposed:
        batch = BatchedDataDict(
            {
                "response_token_lengths": _response_token_lengths(message_logs),
                "total_reward": torch.tensor([1.0, 1.0]),
            }
        )

    config = RewardShapingConfig(
        enabled=True,
        overlong_buffer_length=10,
        overlong_buffer_penalty=1.0,
        max_response_length=30,
    )
    result = apply_reward_shaping(batch, config)

    assert torch.allclose(result["total_reward"], torch.tensor([1.0, 0.5]))


@pytest.mark.parametrize("decomposed", [False, True])
@pytest.mark.parametrize("history_length", [0, 100])
def test_reward_shaping_excludes_prompt_history(
    decomposed: bool, history_length: int
) -> None:
    """A long history or empty assistant placeholder must not penalize 15 new tokens."""
    batch = create_mock_batch_with_responses(1, [15], [1.0])
    batch["message_log"][0][1:1] = [
        {
            "role": "assistant",
            "content": "prompt history",
            "token_ids": torch.zeros(history_length, dtype=torch.long),
        },
        {
            "role": "user",
            "content": "follow-up",
            "token_ids": torch.ones(5, dtype=torch.long),
        },
    ]
    if decomposed:
        batch = BatchedDataDict(
            {
                "response_token_lengths": _response_token_lengths(batch["message_log"]),
                "total_reward": batch["total_reward"],
            }
        )
    result = apply_reward_shaping(
        batch,
        RewardShapingConfig(
            enabled=True,
            max_response_length=30,
            overlong_buffer_length=10,
            overlong_buffer_penalty=1.0,
        ),
    )
    torch.testing.assert_close(result["total_reward"], torch.tensor([1.0]))


def test_reward_shaping_mismatched_lengths():
    """Test that mismatched message_log and rewards lengths raise assertion error."""
    # Create batch with mismatched lengths
    batch = create_mock_batch_with_responses(
        num_samples=2, response_lengths=[10, 20], initial_rewards=[1.0, 0.5]
    )

    # Manually add an extra reward to create mismatch
    batch["total_reward"] = torch.tensor(
        [1.0, 0.5, 0.3]
    )  # 3 rewards but 2 message_logs

    config = RewardShapingConfig(
        enabled=True,
        overlong_buffer_length=5,
        overlong_buffer_penalty=0.1,
        max_response_length=25,
    )

    with pytest.raises(
        AssertionError,
        match="The number of messages in the batch must match the number of rewards",
    ):
        apply_reward_shaping(batch, config)


def test_stop_properly_penalty(capsys):
    """Test stop_properly_penalty_coef scales rewards for truncated samples."""
    batch = create_mock_batch_with_responses(
        num_samples=4,
        response_lengths=[10, 20, 30, 40],
        initial_rewards=[1.0, 0.8, 0.6, 0.4],
    )
    batch["truncated"] = torch.tensor([False, True, False, True])

    config = RewardShapingConfig(enabled=True, stop_properly_penalty_coef=0.5)
    result_batch = apply_reward_shaping(batch, config)

    assert "[WARN]" not in capsys.readouterr().out
    # Non-truncated unchanged, truncated scaled by 0.5
    expected_rewards = torch.tensor([1.0, 0.4, 0.6, 0.2])
    assert torch.allclose(result_batch["total_reward"], expected_rewards, atol=1e-6)


def test_stop_properly_penalty_boundary_coefs():
    """Test boundary values: coef=0 gives zero reward, coef=1 has no effect."""
    # Test coef=0: truncated samples get zero reward
    batch = create_mock_batch_with_responses(
        num_samples=2, response_lengths=[10, 20], initial_rewards=[1.0, 0.5]
    )
    batch["truncated"] = torch.tensor([True, True])

    config = RewardShapingConfig(enabled=True, stop_properly_penalty_coef=0.0)
    result = apply_reward_shaping(batch, config)
    assert torch.allclose(result["total_reward"], torch.tensor([0.0, 0.0]), atol=1e-6)

    # Test coef=1: no penalty applied
    batch["total_reward"] = torch.tensor([1.0, 0.5])
    config.length_rewards.stop_properly_penalty_coef = 1.0
    result = apply_reward_shaping(batch, config)
    assert torch.allclose(result["total_reward"], torch.tensor([1.0, 0.5]), atol=1e-6)


def test_stop_properly_penalty_error_cases():
    """Test error handling for invalid coef and missing truncated field."""
    batch = create_mock_batch_with_responses(
        num_samples=2, response_lengths=[10, 20], initial_rewards=[1.0, 0.5]
    )

    # Missing truncated field
    config = RewardShapingConfig(enabled=True, stop_properly_penalty_coef=0.5)
    with pytest.raises(AssertionError, match="truncated field not found"):
        apply_reward_shaping(batch, config)

    # Invalid coef values
    batch["truncated"] = torch.tensor([False, True])
    config.length_rewards.stop_properly_penalty_coef = -0.1
    with pytest.raises(AssertionError, match="stop_properly_penalty_coef must be in"):
        apply_reward_shaping(batch, config)

    config.length_rewards.stop_properly_penalty_coef = 1.5
    with pytest.raises(AssertionError, match="stop_properly_penalty_coef must be in"):
        apply_reward_shaping(batch, config)


def test_overlong_penalty_is_unbounded_by_default():
    """Multi-turn lengths can pass max_response_length; the default keeps the old penalty."""
    batch = BatchedDataDict(
        total_reward=torch.ones(4),
        response_token_lengths=torch.tensor([3000, 4096, 8192, 16384]),
    )
    config = RewardShapingConfig(
        enabled=True,
        overlong_buffer_length=1024,
        overlong_buffer_penalty=1.0,
        max_response_length=4096,
    )
    result = apply_reward_shaping(batch, config)
    assert torch.allclose(
        result["total_reward"], torch.tensor([1.0, 0.0, -4.0, -12.0]), atol=1e-6
    )


@pytest.mark.parametrize("penalty", [0.5, 1.0, 2.0])
def test_clamp_overlong_penalty_floors_at_the_buffer_penalty(penalty: float):
    batch = BatchedDataDict(
        total_reward=torch.ones(5),
        response_token_lengths=torch.tensor([3000, 3584, 4096, 8192, 16384]),
    )
    config = RewardShapingConfig(
        enabled=True,
        overlong_buffer_length=1024,
        overlong_buffer_penalty=penalty,
        max_response_length=4096,
        clamp_overlong_penalty=True,
    )
    result = apply_reward_shaping(batch, config)
    # Inside the buffer the penalty is unchanged; past max_response_length it stops at -penalty.
    expected = torch.tensor(
        [1.0, 1.0 - 0.5 * penalty, 1.0 - penalty, 1.0 - penalty, 1.0 - penalty]
    )
    assert torch.allclose(result["total_reward"], expected, atol=1e-6)
    assert torch.equal(result["unshaped_total_reward"], torch.ones(5))


def test_combine_stop_properly_and_overlong_applies_both(capsys):
    batch = BatchedDataDict(
        total_reward=torch.ones(4),
        response_token_lengths=torch.tensor([3000, 4096, 8192, 16384]),
        truncated=torch.tensor([False, True, True, True]),
    )
    config = RewardShapingConfig(
        enabled=True,
        overlong_buffer_length=1024,
        overlong_buffer_penalty=1.0,
        max_response_length=4096,
        stop_properly_penalty_coef=0.5,
        combine_stop_properly_and_overlong=True,
        clamp_overlong_penalty=True,
    )
    result = apply_reward_shaping(batch, config)

    assert "[WARN]" not in capsys.readouterr().out
    # Truncated rows are scaled first (1.0 -> 0.5), then the clamped overlong penalty applies.
    expected = torch.tensor([1.0, -0.5, -0.5, -0.5])
    assert torch.allclose(result["total_reward"], expected, atol=1e-6)
    assert torch.equal(result["unshaped_total_reward"], torch.ones(4))


def test_stop_properly_alone_still_ignores_the_overlong_settings(capsys):
    batch = BatchedDataDict(
        total_reward=torch.ones(2),
        response_token_lengths=torch.tensor([3000, 16384]),
        truncated=torch.tensor([False, True]),
    )
    config = RewardShapingConfig(
        enabled=True,
        overlong_buffer_length=1024,
        overlong_buffer_penalty=1.0,
        max_response_length=4096,
        stop_properly_penalty_coef=0.5,
    )
    result = apply_reward_shaping(batch, config)

    assert "[WARN]" in capsys.readouterr().out
    assert torch.allclose(result["total_reward"], torch.tensor([1.0, 0.5]), atol=1e-6)


@pytest.mark.parametrize(
    ("buffer_length", "penalty", "max_length"),
    [(None, 1.0, 4096), (512, None, 4096), (512, 1.0, None), (0, 1.0, 4096)],
)
def test_combine_stop_properly_and_overlong_validates_the_overlong_settings(
    buffer_length: int | None, penalty: float | None, max_length: int | None
):
    with pytest.raises(ValidationError):
        RewardShapingConfig(
            enabled=True,
            overlong_buffer_length=buffer_length,
            overlong_buffer_penalty=penalty,
            max_response_length=max_length,
            stop_properly_penalty_coef=0.5,
            combine_stop_properly_and_overlong=True,
        )


def test_combine_flag_without_stop_properly_coef_is_rejected():
    with pytest.raises(ValidationError, match="needs stop_properly_penalty_coef"):
        RewardShapingConfig(
            enabled=True,
            overlong_buffer_length=512,
            overlong_buffer_penalty=1.0,
            max_response_length=4096,
            combine_stop_properly_and_overlong=True,
        )


def test_clamp_flag_ignored_by_truncation_mode_is_rejected():
    with pytest.raises(ValidationError, match="has no effect"):
        RewardShapingConfig(
            enabled=True,
            overlong_buffer_length=512,
            overlong_buffer_penalty=1.0,
            max_response_length=4096,
            stop_properly_penalty_coef=0.5,
            clamp_overlong_penalty=True,
        )


def test_combine_mode_error_does_not_suggest_the_truncation_penalty():
    with pytest.raises(ValidationError) as error:
        RewardShapingConfig(
            enabled=True,
            stop_properly_penalty_coef=0.5,
            combine_stop_properly_and_overlong=True,
        )
    assert "or set stop_properly_penalty_coef" not in str(error.value)
