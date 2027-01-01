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

"""Prompt data for the sliding puzzle environment: one random puzzle per datum."""

import itertools
import random
from typing import TYPE_CHECKING, Any, Iterator, cast

from torch.utils.data import IterableDataset
from transformers import AutoTokenizer, PreTrainedTokenizerBase

from nemo_rl.data.interfaces import CustomTrainingData, DatumSpec, LLMMessageLogType
from nemo_rl.environments.games.sliding_puzzle import (
    SlidingPuzzleConfig,
    SlidingPuzzleEnv,
    SlidingPuzzleGameLogic,
    SlidingPuzzleMetadata,
)

if TYPE_CHECKING:
    from nemo_rl.algorithms.single_controller_utils.config import MasterConfig

TASK_NAME = "sliding_puzzle_game"


def generate_puzzle_datum(
    tokenizer,
    game_config: SlidingPuzzleConfig,
    max_moves: int,
    task_name: str,
    idx: int,
    add_system_prompt: bool,
) -> DatumSpec:
    """Generates a single sliding puzzle datum (prompt and metadata)."""

    def generate_random_config(max_config: SlidingPuzzleConfig) -> SlidingPuzzleConfig:
        """Generate a random config for the sliding puzzle game."""
        shuffle_moves = random.randint(1, max_config.shuffle_moves)
        if shuffle_moves % 2 == 0:
            shuffle_moves += 1
        return SlidingPuzzleConfig(
            size=random.randint(2, max_config.size),
            shuffle_moves=shuffle_moves,
        )

    puzzle_config = generate_random_config(game_config)
    initial_game_state = SlidingPuzzleGameLogic.generate(puzzle_config)
    initial_render = SlidingPuzzleGameLogic.render(initial_game_state)
    welcome_message = SlidingPuzzleGameLogic.init(initial_game_state)
    puzzle_size = puzzle_config.size
    prompt_instructions = (
        f"{welcome_message}\n\n"
        f"Current Board State:\n{initial_render}\n\n"
        f"Reach the goal state where numbers are ordered 1 through {puzzle_size**2 - 1} "
        f"with the empty space (0) at the bottom right.\n"
        f"Valid actions: 'up', 'down', 'left', 'right', or 'slide row col' (e.g., 'slide 1 2').\n"
        f"After thinking, output your chosen action on a new line starting with '<action></action>' like this:\n<action>your_action</action>"
        f"\nIf you just want to see the board, output <action>view</action>"
        f"\nThink carefully step-by-step before acting.\n"
    )
    initial_prompt_content = tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt_instructions}],
        tokenize=False,
        add_system_prompt=add_system_prompt,
        add_generation_prompt=True,
        add_special_tokens=False,
    ).strip()
    tokenized_prompt = tokenizer(
        initial_prompt_content, return_tensors="pt", add_special_tokens=False
    )["input_ids"][0]
    message_log: LLMMessageLogType = [
        {
            "role": "user",
            "content": initial_prompt_content,
            "token_ids": tokenized_prompt,
        }
    ]
    metadata = SlidingPuzzleMetadata(
        game_state=initial_game_state, num_moves=0, max_moves=max_moves
    )
    datum: DatumSpec = {
        "message_log": message_log,
        "length": len(tokenized_prompt),
        "extra_env_info": cast(dict[str, Any], metadata),
        "loss_multiplier": 1.0,
        "idx": idx,
        "task_name": task_name,
        "stop_strings": ["</action>"],
    }
    return datum


class IterablePuzzleDataset(IterableDataset):
    """An IterableDataset that generates sliding puzzle data indefinitely."""

    def __init__(
        self, tokenizer, game_config, max_moves, task_name, add_system_prompt, length
    ):
        super().__init__()
        self.tokenizer = tokenizer
        self.game_config = game_config
        self.max_moves = max_moves
        self.task_name = task_name
        self.add_system_prompt = add_system_prompt
        self.length = length

    def __iter__(self) -> Iterator[DatumSpec]:
        print("Starting IterablePuzzleDataset (indefinite generation).")
        # Use itertools.count for an infinite index generator
        for i in itertools.count():
            yield generate_puzzle_datum(
                tokenizer=self.tokenizer,
                game_config=self.game_config,
                max_moves=self.max_moves,
                task_name=self.task_name,
                idx=i,
                add_system_prompt=self.add_system_prompt,
            )

    def __len__(self):
        return self.length


def setup_puzzle_data(
    tokenizer: AutoTokenizer,
    env_cfg: dict[str, Any],
    task_name: str,
    length: int,
    val_length: int,
    add_system_prompt: bool,
) -> tuple[IterableDataset, IterableDataset | None, dict, dict]:
    """Sets up the iterable data generator and env map for the sliding puzzle task."""
    print("Setting up Sliding Puzzle iterable data and environment...")
    env_config = env_cfg[task_name]
    game_config = SlidingPuzzleConfig.model_validate(env_config["cfg"]["game_config"])

    print(f"Instantiating environment for task '{task_name}'...")
    env = SlidingPuzzleEnv.options(num_gpus=0).remote(cfg=dict(env_config["cfg"]))
    task_to_env = {task_name: env}
    print(f"Environment '{task_name}' created.")

    print("Creating Sliding Puzzle dataset...")
    training_dataset = IterablePuzzleDataset(
        tokenizer=tokenizer,
        game_config=game_config,
        max_moves=env_config["cfg"]["max_moves"],
        task_name=task_name,
        add_system_prompt=add_system_prompt,
        length=length,
    )
    print("Sliding Puzzle dataset created.")

    validation_dataset = IterablePuzzleDataset(
        tokenizer=tokenizer,
        game_config=game_config,
        max_moves=env_config["cfg"]["max_moves"],
        task_name=task_name,
        add_system_prompt=add_system_prompt,
        length=val_length,
    )
    val_task_to_env = task_to_env

    return training_dataset, validation_dataset, task_to_env, val_task_to_env


def build_puzzle_data(
    config: "MasterConfig", tokenizer: PreTrainedTokenizerBase
) -> CustomTrainingData:
    """Build the puzzle dataset and environment, sized as run_grpo_sliding_puzzle.py does.

    SingleController calls this when the config sets
    ``data.custom_training_data_builder`` to its dotted path.

    Raises:
        ValueError: Validation is enabled without ``grpo.max_val_samples``. Puzzles
            are generated endlessly, so that is the only bound on a validation pass.
    """
    grpo = config.grpo
    validation_enabled = grpo.val_period > 0 or grpo.val_at_start or grpo.val_at_end
    if validation_enabled and grpo.max_val_samples is None:
        raise ValueError(
            "The sliding puzzle generates validation puzzles endlessly, so "
            "validation needs grpo.max_val_samples to bound each pass."
        )
    ds_length = (
        grpo.num_prompts_per_step * grpo.num_generations_per_prompt * grpo.max_num_steps
    )
    dataset, val_dataset, task_to_env, val_task_to_env = setup_puzzle_data(
        tokenizer=tokenizer,
        env_cfg=config.env,
        task_name=TASK_NAME,
        length=ds_length,
        # No validation split is built when validation is off.
        val_length=grpo.max_val_samples if validation_enabled else 0,
        add_system_prompt=config.data["add_system_prompt"],
    )
    return CustomTrainingData(
        train_dataset=dataset,
        val_dataset=val_dataset if validation_enabled else None,
        task_to_env=task_to_env,
        val_task_to_env=val_task_to_env,
    )
