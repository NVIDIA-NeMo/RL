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

"""GRPO reports the most rollouts one training or validation generate call carries."""

import pytest

from nemo_rl.algorithms.grpo import GRPOConfig
from nemo_rl.config.utils import get_grpo_rollouts_per_generate_call

SINGLE_DATALOADER = {"use_multiple_dataloader": False}


@pytest.mark.parametrize(
    ("grpo", "expected"),
    [
        # Validation is the larger call: 960 prompts x 1 against 32 x 16.
        (
            GRPOConfig(
                num_prompts_per_step=32,
                num_generations_per_prompt=16,
                val_batch_size=960,
                val_num_generations_per_prompt=1,
            ),
            960,
        ),
        # Training is the larger call: 32 x 16 against 64 x 4.
        (
            GRPOConfig(
                num_prompts_per_step=32,
                num_generations_per_prompt=16,
                val_batch_size=64,
                val_num_generations_per_prompt=4,
            ),
            512,
        ),
        # No validation batch size (NeMo-Gym).
        (
            GRPOConfig(
                num_prompts_per_step=32,
                num_generations_per_prompt=16,
                val_batch_size=None,
            ),
            512,
        ),
        # Dynamic sampling draws batch_multiplier times the prompts per call.
        (
            GRPOConfig(
                num_prompts_per_step=32,
                num_generations_per_prompt=16,
                use_dynamic_sampling=True,
                batch_multiplier=1.5,
                val_batch_size=None,
            ),
            768,
        ),
    ],
)
def test_grpo_rollouts_per_generate_call(grpo, expected):
    assert get_grpo_rollouts_per_generate_call(grpo, SINGLE_DATALOADER) == expected


def test_multiple_dataloaders_generate_the_whole_step():
    # Each call carries the whole step; GRPO requires the loader size to divide it.
    grpo = GRPOConfig(
        num_prompts_per_step=16, num_generations_per_prompt=8, val_batch_size=None
    )
    data = {"use_multiple_dataloader": True, "num_prompts_per_dataloader": 8}
    assert get_grpo_rollouts_per_generate_call(grpo, data) == 16 * 8
