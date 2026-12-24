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

from typing import Optional

from pydantic import BaseModel, Field, PositiveInt


class RewardShapingConfig(BaseModel, extra="allow"):
    """Configuration for reward function processing.

    This configuration enables custom reward shaping, currently supporting DAPO-style
    penalties for responses that exceed the maximum response length threshold.
    """

    enabled: bool = False

    # The length of the buffer to penalize responses that exceed the maximum response length threshold.
    # Responses of length greater than overlong_buffer_length + max_response_length will
    # receive the maximum penalty.
    overlong_buffer_length: Optional[PositiveInt] = None

    # The penalty for responses that exceed the maximum response length threshold.
    overlong_buffer_penalty: Optional[float] = Field(default=None, ge=0)

    # The maximum response length threshold. Responses exceeding this length will be penalized.
    max_response_length: Optional[int] = None

    # Stop properly penalty: scale factor for rewards of truncated responses (0-1).
    # When set to 0, truncated responses get zero reward.
    # When set to 1, no penalty is applied (default behavior).
    stop_properly_penalty_coef: Optional[float] = Field(default=None, ge=0, le=1)

    # Floor the DAPO overlong penalty at -overlong_buffer_penalty when the total
    # number of generated assistant tokens exceeds max_response_length. A single
    # long reply or several assistant turns combined can exceed this threshold.
    clamp_overlong_penalty: bool = False

    # Apply the DAPO overlong shaping after the stop properly penalty instead of
    # ignoring the overlong settings when stop_properly_penalty_coef is set.
    combine_stop_properly_and_overlong: bool = False


class RewardScalingConfig(BaseModel, extra="allow"):
    """Configure linear reward scaling with clamping.

    When `enabled` is True, each reward is clamped to the source interval
    [source_min, source_max] and linearly mapped to the target interval
    [target_min, target_max]. Refer to the scale_rewards function for the implementation.
    """

    enabled: bool = False
    source_min: float = 0.0
    source_max: float = 1.0
    target_min: float = 0.0
    target_max: float = 1.0


class RewardPenaltyTokenIdsConfig(BaseModel, extra="allow"):
    """Optional token IDs for reward penalties."""

    unwanted: list[int] | None = None
    think_open: int | None = None
    think_close: int | None = None


class RewardPenaltyConfig(BaseModel, extra="allow"):
    """Reward-zeroing penalties applied to NeMo-Gym rollout results."""

    penalize_duplicated_reasoning: bool = False
    penalize_empty_final_answer: bool = False
    penalize_unwanted_tokens: bool = False
    penalize_malformed_think_tag: bool = False
    # penalize_unwanted_tokens requires token_ids.unwanted. Infer think-tag IDs
    # from the configured tag strings when possible.
    token_ids: Optional[RewardPenaltyTokenIdsConfig] = None

    @property
    def any_enabled(self) -> bool:
        """Return whether any reward penalty is enabled."""
        return (
            self.penalize_duplicated_reasoning
            or self.penalize_empty_final_answer
            or self.penalize_unwanted_tokens
            or self.penalize_malformed_think_tag
        )
