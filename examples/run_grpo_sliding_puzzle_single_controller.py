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

"""Multi-turn GRPO on the sliding puzzle game, driven by the SingleController.

SingleController sibling of run_grpo_sliding_puzzle.py, and an example of a custom
entrypoint: it builds its own dataset and environment and hands them to
run_single_controller instead of building them from the config.
"""

import argparse
import os
import sys

from transformers import PreTrainedTokenizerBase

from nemo_rl.algorithms.single_controller_utils.config import MasterConfig
from nemo_rl.algorithms.single_controller_utils.entrypoint_utils import (
    run_single_controller,
)
from nemo_rl.algorithms.single_controller_utils.setup import CustomTrainingData
from nemo_rl.environments.games.sliding_puzzle_data import setup_puzzle_data

# Drop examples/ from sys.path so examples/nemo_gym/ (no __init__.py) doesn't
# shadow the real nemo_gym package as a namespace package.
current_dir = os.path.dirname(os.path.abspath(__file__))
while current_dir in sys.path:
    sys.path.remove(current_dir)

TASK_NAME = "sliding_puzzle_game"


def parse_args() -> tuple[argparse.Namespace, list[str]]:
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Run sliding puzzle GRPO training via SingleController"
    )
    parser.add_argument(
        "--config", type=str, default=None, help="Path to YAML config file"
    )
    args, overrides = parser.parse_known_args()
    return args, overrides


def build_puzzle_data(
    config: MasterConfig, tokenizer: PreTrainedTokenizerBase
) -> CustomTrainingData:
    """Build the puzzle dataset and environment, sized as run_grpo_sliding_puzzle.py does."""
    ds_length = (
        config.grpo.num_prompts_per_step
        * config.grpo.num_generations_per_prompt
        * config.grpo.max_num_steps
    )
    dataset, val_dataset, task_to_env, _ = setup_puzzle_data(
        tokenizer=tokenizer,
        env_cfg=config.env,
        task_name=TASK_NAME,
        length=ds_length,
        val_length=config.grpo.max_val_samples,
        add_system_prompt=config.data["add_system_prompt"],
    )
    return CustomTrainingData(
        train_dataset=dataset, val_dataset=val_dataset, task_to_env=task_to_env
    )


def main() -> None:
    """Main entry point."""
    args, overrides = parse_args()

    if not args.config:
        args.config = os.path.join(
            os.path.dirname(__file__),
            "configs",
            "grpo_sliding_puzzle_single_controller.yaml",
        )

    run_single_controller(args.config, overrides, build_training_data=build_puzzle_data)


if __name__ == "__main__":
    main()
