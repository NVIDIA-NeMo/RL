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

"""Scripted DAPO groups through the real controller, TransferQueue and trainer."""

from __future__ import annotations

import asyncio
import copy
import json
import os
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import torch

from examples import run_grpo_single_controller
from nemo_rl.algorithms.single_controller_utils import entrypoint_utils
from nemo_rl.algorithms.single_controller_utils import setup as sc_setup
from nemo_rl.data.interfaces import DatumSpec
from nemo_rl.data_plane.schema import GROUP_ID_TAG, PROMPT_IDX_TAG
from nemo_rl.experience.interfaces import Completion, PromptGroupRecord
from tests.functional._single_controller_hook_utils import append_event

_ACCEPTED = {
    "full": {1, 3, 5, 7, 9, 10, 11, 12, 13, 14},
    "tail": {1, 3, 5, 7, 9, 10, 11, 12, 13},
    "below_floor": {1, 3, 5, 7, 9, 10, 11, 12},
    "empty": set(),
    "budget": set(),
}


class _ScriptedRollout:
    """Return known rewards with repeated prompt text and unequal response lengths."""

    def __init__(
        self, delegate: Any, scenario: str, events_path: Path, response_token: int
    ) -> None:
        self._delegate = delegate
        self.scenario = scenario
        self.events_path = events_path
        self.response_token = response_token

    def __getattr__(self, name: str) -> Any:
        delegate = self.__dict__.get("_delegate")
        if delegate is None:
            raise AttributeError(name)
        return getattr(delegate, name)

    async def run_rollout(self, sample: DatumSpec) -> PromptGroupRecord:
        prompt_idx = sample["idx"]
        accepted = prompt_idx in _ACCEPTED[self.scenario]
        await asyncio.sleep(0.001 * (prompt_idx % 3))
        completions = []
        for generation_idx in range(4):
            length = 3 + (prompt_idx + generation_idx) % 5
            message = {
                "role": "assistant",
                "content": "scripted answer",
                "token_ids": torch.full((length,), self.response_token),
                "generation_logprobs": torch.full((length,), -1.0),
            }
            completions.append(
                Completion(
                    message_log=copy.deepcopy(sample["message_log"]) + [message],
                    env_extras={"mask_sample": generation_idx == 3},
                    truncated=False,
                    reward=float(generation_idx % 2) if accepted else 1.0,
                )
            )
        append_event(
            self.events_path, "generated", prompt_idx=prompt_idx, accepted=accepted
        )
        return PromptGroupRecord(
            prompt_idx=prompt_idx,
            prompt=copy.deepcopy(sample["message_log"]),
            extra_env_info=None,
            metadata={"task_name": "math"},
            completions=completions,
            rollout_metrics={},
            loss_multiplier=1.0,
        )


class _RecordingTrainer:
    """Record successful real trainer dispatches and commits."""

    def __init__(self, delegate: Any, events_path: Path) -> None:
        self._delegate = delegate
        self._events_path = events_path

    def __getattr__(self, name: str) -> Any:
        delegate = self.__dict__.get("_delegate")
        if delegate is None:
            raise AttributeError(name)
        return getattr(delegate, name)

    def train_microbatches_from_meta(
        self, meta: Any, *args: Any, **kwargs: Any
    ) -> None:
        self._delegate.train_microbatches_from_meta(meta, *args, **kwargs)
        append_event(
            self._events_path,
            "dispatch",
            sample_ids=meta.sample_ids,
            prompt_ids=[tag[PROMPT_IDX_TAG] for tag in meta.tags],
            group_ids=[tag[GROUP_ID_TAG] for tag in meta.tags],
        )

    def finish_train_step(self) -> dict[str, Any]:
        result = self._delegate.finish_train_step()
        append_event(
            self._events_path,
            "finish",
            loss=float(result["loss"]),
            grad_norm=float(result["grad_norm"]),
        )
        return result

    def abort_train_step(self) -> None:
        self._delegate.abort_train_step()
        append_event(self._events_path, "abort")


def _scripted_data(tokenizer: Any, *args: Any, **kwargs: Any) -> tuple:
    scenario = os.environ["DAPO_TEST_SCENARIO"]
    tokens = torch.tensor(
        tokenizer.encode("What is one plus one?", add_special_tokens=False)
    )
    samples = [
        DatumSpec(
            idx=prompt_idx,
            message_log=[
                {
                    "role": "user",
                    "content": "What is one plus one?",
                    "token_ids": tokens.clone(),
                }
            ],
            length=len(tokens),
            loss_multiplier=1.0,
            extra_env_info=None,
            task_name="math",
        )
        for prompt_idx in range(30 if scenario == "budget" else 20)
    ]
    return samples, None, {}, {}


_original_setup = entrypoint_utils.setup_single_controller


def _setup_scripted(
    master_config: Any, tokenizer: Any, *args: Any, **kwargs: Any
) -> Any:
    assert master_config.grpo.num_prompts_per_step == 10
    assert master_config.grpo.num_generations_per_prompt == 4
    assert master_config.grpo.max_num_steps == 1
    assert not master_config.data["shuffle"]
    events_path = Path(os.environ["DAPO_TEST_EVENTS"])
    actor_args, timings = _original_setup(master_config, tokenizer, *args, **kwargs)
    actor_args.rollout_manager._impl = _ScriptedRollout(
        actor_args.rollout_manager._impl,
        os.environ["DAPO_TEST_SCENARIO"],
        events_path,
        tokenizer.encode(" answer", add_special_tokens=False)[0],
    )
    actor_args.trainer_handle = _RecordingTrainer(
        actor_args.trainer_handle, events_path
    )
    return actor_args, timings


def check_events() -> None:
    scenario = os.environ["DAPO_TEST_SCENARIO"]
    events = [
        json.loads(line)
        for line in Path(os.environ["DAPO_TEST_EVENTS"]).read_text().splitlines()
    ]
    generated = [event for event in events if event["event"] == "generated"]
    finishes = [event for event in events if event["event"] == "finish"]
    dispatches = [event for event in events if event["event"] == "dispatch"]
    assert any(not event["accepted"] for event in generated), events
    generated_ids = [event["prompt_idx"] for event in generated]
    assert len(generated_ids) == len(set(generated_ids)), generated_ids
    if scenario == "budget":
        assert len(generated) <= 20
        assert not finishes and not dispatches, events
        return
    assert {
        event["prompt_idx"] for event in generated if event["accepted"]
    } == _ACCEPTED[scenario]
    sample_ids = [
        sample_id for event in dispatches for sample_id in event["sample_ids"]
    ]
    assert len(sample_ids) == len(set(sample_ids))
    if scenario in ("full", "tail"):
        assert len(finishes) == len(dispatches) == 1, events
        assert Counter(dispatches[0]["prompt_ids"]) == Counter(
            {prompt_idx: 4 for prompt_idx in _ACCEPTED[scenario]}
        )
        assert len(set(dispatches[0]["group_ids"])) == len(_ACCEPTED[scenario])
        assert not any(event["event"] == "abort" for event in events)
    else:
        assert not finishes, events
        if dispatches:
            assert scenario == "below_floor"
            assert any(event["event"] == "abort" for event in events)


if __name__ == "__main__":
    if sys.argv[1:] == ["--check"]:
        check_events()
    else:
        sc_setup.setup_response_data = _scripted_data
        entrypoint_utils.setup_single_controller = _setup_scripted
        run_grpo_single_controller.main()
        check_events()
