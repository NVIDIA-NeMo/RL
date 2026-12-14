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
import warnings
from collections.abc import Mapping
from typing import Any

import torch
from pydantic import BaseModel, Field, model_validator

from nemo_rl.distributed.batched_data_dict import BatchedDataDict


class LoopingRewardConfig(BaseModel, extra="allow"):
    """Zero learning rewards for confirmed Gym loops when enabled."""

    enabled: bool = False


class LengthRewardConfig(BaseModel, extra="allow"):
    """Apply truncation and DAPO overlong penalties when enabled."""

    enabled: bool = False

    # The length of the buffer to penalize responses that exceed the maximum response length threshold.
    # Responses of length greater than overlong_buffer_length + max_response_length will
    # receive the maximum penalty.
    overlong_buffer_length: int | None = None

    # The penalty for responses that exceed the maximum response length threshold.
    overlong_buffer_penalty: float | None = None

    # The maximum response length threshold. Responses exceeding this length will be penalized.
    max_response_length: int | None = None

    # Stop properly penalty: scale factor for rewards of truncated responses (0-1).
    # When set to 0, truncated responses get zero reward.
    # When set to 1, no penalty is applied (default behavior).
    stop_properly_penalty_coef: float | None = None

    # Floor the DAPO overlong penalty at -overlong_buffer_penalty when the total
    # number of generated assistant tokens exceeds max_response_length. A single
    # long reply or several assistant turns combined can exceed this threshold.
    clamp_overlong_penalty: bool = False

    # Apply the DAPO overlong shaping after the stop properly penalty instead of
    # ignoring the overlong settings when stop_properly_penalty_coef is set.
    combine_stop_properly_and_overlong: bool = False

    @model_validator(mode="after")
    def validate_settings(self) -> "LengthRewardConfig":
        """Validate active shaping parameters before any backend consumes them."""
        if not self.enabled:
            return self

        coef = self.stop_properly_penalty_coef
        if coef is not None:
            if not 0 <= coef <= 1:
                raise ValueError(
                    f"reward_shaping.length_rewards.stop_properly_penalty_coef={coef} must be in "
                    "[0, 1]. It scales a truncated row's reward."
                )
            if not self.combine_stop_properly_and_overlong:
                if self.clamp_overlong_penalty:
                    raise ValueError(
                        "reward_shaping.length_rewards.clamp_overlong_penalty=true has no effect "
                        "while stop_properly_penalty_coef is set and "
                        "combine_stop_properly_and_overlong is false, because the "
                        "overlong penalty is skipped. Set "
                        "combine_stop_properly_and_overlong=true or "
                        "clamp_overlong_penalty=false."
                    )
                return self
        elif self.combine_stop_properly_and_overlong:
            raise ValueError(
                "reward_shaping.length_rewards.combine_stop_properly_and_overlong=true needs "
                "stop_properly_penalty_coef to be set; there is no truncation "
                "penalty to combine with the overlong penalty."
            )

        buffer_length = self.overlong_buffer_length
        buffer_penalty = self.overlong_buffer_penalty
        max_response_length = self.max_response_length
        if (
            buffer_length is None
            or buffer_penalty is None
            or max_response_length is None
        ):
            missing = [
                name
                for name, value in (
                    ("overlong_buffer_length", buffer_length),
                    ("overlong_buffer_penalty", buffer_penalty),
                    ("max_response_length", max_response_length),
                )
                if value is None
            ]
            raise ValueError(
                f"reward_shaping.length_rewards is enabled but {', '.join(missing)} "
                f"{'is' if len(missing) == 1 else 'are'} unset. DAPO overlong "
                "shaping needs all three"
                + (
                    "."
                    if self.combine_stop_properly_and_overlong
                    else ", or set stop_properly_penalty_coef to use the truncation "
                    "penalty instead."
                )
            )

        # The buffer is the divisor; non-positive values crash or invert the penalty.
        if buffer_length <= 0:
            raise ValueError(
                f"reward_shaping.length_rewards.overlong_buffer_length={buffer_length} must be "
                "positive. The overlong penalty divides by it."
            )
        # NaN fails only at consumption, while infinity produces non-finite rewards.
        if not math.isfinite(buffer_penalty) or buffer_penalty < 0:
            raise ValueError(
                f"reward_shaping.length_rewards.overlong_buffer_penalty={buffer_penalty} must be "
                "finite and >= 0. It is subtracted from the reward, so a negative "
                "one rewards overlong responses and a non-finite one makes every "
                "overlong row's reward non-finite."
            )
        if max_response_length <= buffer_length:
            warnings.warn(
                f"reward_shaping.length_rewards.max_response_length={max_response_length} is not "
                f"greater than reward_shaping.length_rewards.overlong_buffer_length={buffer_length}. "
                "The overlong penalty starts at a non-positive response length; "
                "check whether these values were swapped.",
                stacklevel=2,
            )
        return self


class RewardShapingConfig(BaseModel, extra="allow", revalidate_instances="always"):
    """Configure length penalties and loop zeroing independently."""

    length_rewards: LengthRewardConfig = Field(default_factory=LengthRewardConfig)
    looping_rewards: LoopingRewardConfig = Field(default_factory=LoopingRewardConfig)

    @model_validator(mode="before")
    @classmethod
    def _inherit_flat_length_settings(cls, data: Any) -> Any:
        """Use flat recipe settings as defaults for explicit length overrides."""
        if not isinstance(data, Mapping):
            return data
        flat = {
            key: data[key] for key in LengthRewardConfig.model_fields if key in data
        }
        if not flat:
            return data
        nested = data.get("length_rewards", {})
        if isinstance(nested, LengthRewardConfig):
            nested = nested.model_dump(exclude_unset=True)
        if not isinstance(nested, Mapping):
            return data
        # Base recipes mirror flat defaults into length_rewards for Hydra overrides.
        if flat.keys() - nested.keys():
            warnings.warn(
                "Flat length settings under reward_shaping are deprecated. "
                "Move them under reward_shaping.length_rewards, including enabled.",
                FutureWarning,
                stacklevel=2,
            )
        for key in flat.keys() & nested.keys():
            if nested[key] != flat[key]:
                warnings.warn(
                    f"reward_shaping.length_rewards.{key} overrides reward_shaping.{key}.",
                    stacklevel=2,
                )
        return {**data, "length_rewards": {**flat, **nested}}


def apply_reward_shaping(
    batch: BatchedDataDict, cfg: RewardShapingConfig
) -> BatchedDataDict:
    """Apply length adjustments, then zero confirmed loops in learning rewards."""
    if not (cfg.length_rewards.enabled or cfg.looping_rewards.enabled):
        return batch

    # DAPO dynamic sampling filters prompt groups on the raw task metric.
    batch["unshaped_total_reward"] = batch["total_reward"].clone()
    batch = _apply_length_shaping(batch, cfg.length_rewards)
    return _apply_looping_shaping(batch, cfg.looping_rewards)


def _apply_looping_shaping(
    batch: BatchedDataDict, cfg: LoopingRewardConfig
) -> BatchedDataDict:
    """Zero total and component rewards only for confirmed boolean True labels."""
    flags = batch.get("is_looping")
    if not cfg.enabled or flags is None:
        return batch
    if len(flags) != len(batch["total_reward"]):
        raise ValueError("Expected one is_looping label per reward.")
    looping = torch.tensor(
        [flag is True for flag in flags],
        device=batch["total_reward"].device,
        dtype=torch.bool,
    )
    for key in batch:
        if key == "total_reward" or key.startswith("reward/"):
            batch[key] = batch[key].masked_fill(looping.to(batch[key].device), 0)
    return batch


def _apply_length_shaping(
    batch: BatchedDataDict, cfg: LengthRewardConfig
) -> BatchedDataDict:
    """Apply truncation scaling and DAPO overlong shaping (https://arxiv.org/abs/2503.14476)."""
    if not cfg.enabled:
        return batch
    rewards = batch["total_reward"]

    # Apply stop properly penalty if configured
    if cfg.stop_properly_penalty_coef is not None:
        stop_properly_penalty_coef = cfg.stop_properly_penalty_coef
        assert 0 <= stop_properly_penalty_coef <= 1, (
            f"stop_properly_penalty_coef must be in [0, 1], got {stop_properly_penalty_coef}"
        )
        combine = cfg.combine_stop_properly_and_overlong
        # Warn user that DAPO overlong parameters are ignored when stop_properly_penalty_coef is set
        ignored_params = []
        if cfg.overlong_buffer_length is not None:
            ignored_params.append("overlong_buffer_length")
        if cfg.overlong_buffer_penalty is not None:
            ignored_params.append("overlong_buffer_penalty")
        if cfg.max_response_length is not None:
            ignored_params.append("max_response_length")
        if ignored_params and not combine:
            print(
                f"[WARN] stop_properly_penalty_coef is set, so the following DAPO overlong "
                f"parameters are ignored: {', '.join(ignored_params)}. "
                f"Set stop_properly_penalty_coef=null to use DAPO overlong reward shaping instead, "
                f"or combine_stop_properly_and_overlong=true to apply both.",
                flush=True,
            )
        truncated = batch.get("truncated")
        assert truncated is not None, "truncated field not found in batch"
        if isinstance(truncated, list):
            truncated = torch.tensor(truncated, dtype=torch.bool, device=rewards.device)
        else:
            truncated = truncated.to(device=rewards.device)

        num_truncated = truncated.sum().item()
        if num_truncated > 0:
            original_rewards = rewards.clone()
            # For truncated samples, scale the reward by stop_properly_penalty_coef
            rewards = torch.where(
                truncated, rewards * stop_properly_penalty_coef, rewards
            )
            batch["total_reward"] = rewards
            print(
                f"[INFO] stop properly penalty applied: {num_truncated}/{len(truncated)} samples truncated, "
                f"coef={stop_properly_penalty_coef}, "
                f"original_reward_mean={original_rewards[truncated].mean().item():.4f}, "
                f"shaped_reward_mean={rewards[truncated].mean().item():.4f}",
                flush=True,
            )
        else:
            print(
                "[INFO] stop properly penalty: no truncated samples (truncation_rate=0)",
                flush=True,
            )

        if not combine:
            return batch

    # DAPO reward shaping requires overlong_buffer_length, overlong_buffer_penalty, and max_response_length to be set.
    overlong_buffer_length = cfg.overlong_buffer_length
    overlong_buffer_penalty = cfg.overlong_buffer_penalty
    max_response_length = cfg.max_response_length
    if (
        overlong_buffer_length is None
        or overlong_buffer_penalty is None
        or max_response_length is None
    ):
        raise ValueError(
            "Reward function is enabled but only DAPO reward shaping is currently supported. Please ensure overlong_buffer_length, overlong_buffer_penalty, and max_response_length are properly configured."
        )

    assert overlong_buffer_penalty >= 0, f"{overlong_buffer_penalty=} must be >=0"
    # Calculate the expected response length
    expected_response_length = max_response_length - overlong_buffer_length

    # Prefer slim per-sample tensor (data-plane path: message_log lives in
    # TQ, slice carries response_token_lengths). Fall back to scanning
    # message_log for the legacy non-data-plane caller.
    response_token_lengths = batch.get("response_token_lengths")
    if response_token_lengths is not None:
        if isinstance(response_token_lengths, torch.Tensor):
            response_lengths = response_token_lengths.tolist()
        else:
            response_lengths = list(response_token_lengths)
    else:
        # Count all generated assistant turns, excluding prompt history. Measure
        # before loss-mask preparation backfills missing generation_logprobs.
        response_lengths = []
        for message_log in batch["message_log"]:
            assistant_lengths = [
                message["token_ids"].shape[0]
                for message in message_log
                if message["role"] == "assistant" and "generation_logprobs" in message
            ]
            assert assistant_lengths, (
                "Assistant response not found during reward shaping"
            )
            response_lengths.append(sum(assistant_lengths))

    assert len(response_lengths) == len(rewards), (
        "The number of messages in the batch must match the number of rewards"
    )

    updated_rewards = torch.zeros_like(rewards)
    for i, message_response_length in enumerate(response_lengths):
        # Calculate the exceed length and the corresponding reward penalty
        exceed_length = message_response_length - expected_response_length
        overlong_reward = min(
            -exceed_length / overlong_buffer_length * overlong_buffer_penalty, 0
        )
        if cfg.clamp_overlong_penalty:
            overlong_reward = max(overlong_reward, -overlong_buffer_penalty)
        updated_rewards[i] = rewards[i] + overlong_reward

    # Update the rewards in the batch
    batch["total_reward"] = updated_rewards

    return batch
