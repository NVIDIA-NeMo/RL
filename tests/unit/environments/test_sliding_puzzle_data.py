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

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from nemo_rl.environments.games import sliding_puzzle_data


def _config(*, val_period=0, max_val_samples=256):
    grpo = SimpleNamespace(
        num_prompts_per_step=2,
        num_generations_per_prompt=4,
        max_num_steps=3,
        val_period=val_period,
        val_at_start=False,
        val_at_end=False,
        max_val_samples=max_val_samples,
    )
    return SimpleNamespace(
        grpo=grpo, env={"sliding_puzzle_game": {}}, data={"add_system_prompt": False}
    )


@pytest.fixture
def setup_puzzle_data(monkeypatch):
    """Stand-in for setup_puzzle_data, which would start the env actor."""
    fake = MagicMock(
        return_value=("train_ds", "val_ds", {"t": "train_env"}, {"t": "val_env"})
    )
    monkeypatch.setattr(sliding_puzzle_data, "setup_puzzle_data", fake)
    return fake


def test_validation_without_max_val_samples_fails_before_starting_the_env(
    setup_puzzle_data,
):
    """Puzzles are endless, so a validation pass needs max_val_samples to stop."""
    with pytest.raises(ValueError, match="needs grpo.max_val_samples"):
        sliding_puzzle_data.build_puzzle_data(
            _config(val_period=10, max_val_samples=None), MagicMock()
        )
    setup_puzzle_data.assert_not_called()


def test_validation_builds_a_bounded_split_and_forwards_its_envs(setup_puzzle_data):
    data = sliding_puzzle_data.build_puzzle_data(
        _config(val_period=10, max_val_samples=32), MagicMock()
    )

    assert setup_puzzle_data.call_args.kwargs["val_length"] == 32
    assert setup_puzzle_data.call_args.kwargs["length"] == 2 * 4 * 3
    assert data.train_dataset == "train_ds"
    assert data.val_dataset == "val_ds"
    assert data.task_to_env == {"t": "train_env"}
    assert data.val_task_to_env == {"t": "val_env"}


def test_no_validation_split_when_validation_is_off(setup_puzzle_data):
    """With validation off, max_val_samples may be None and no split is built."""
    data = sliding_puzzle_data.build_puzzle_data(
        _config(val_period=0, max_val_samples=None), MagicMock()
    )

    assert setup_puzzle_data.call_args.kwargs["val_length"] == 0
    assert data.val_dataset is None
