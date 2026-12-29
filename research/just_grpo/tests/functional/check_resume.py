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
"""Compare a resumed Sudoku smoke with an uninterrupted control run."""

import json
import math
import sys
from pathlib import Path

from check_metrics import check
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator


def compare(resumed: Path, control: Path) -> None:
    for run in (resumed, control):
        check(run / "tensorboard")
    for step in range(1, 4):
        filename = f"train_data_step{step}.jsonl"
        actual = [
            json.loads(line) for line in (resumed / filename).read_text().splitlines()
        ]
        expected = [
            json.loads(line) for line in (control / filename).read_text().splitlines()
        ]
        assert len(actual) == len(expected) > 0, filename
        for a, b in zip(actual, expected):
            for key in ("token_ids", "token_loss_mask", "rewards"):
                assert a[key] == b[key], (step, key)

    actual_events = EventAccumulator(str(resumed / "tensorboard")).Reload()
    expected_events = EventAccumulator(str(control / "tensorboard")).Reload()
    for tag in ("train/loss", "train/grad_norm", "train/lr", "train/kl_penalty"):
        actual = {event.step: event.value for event in actual_events.Scalars(tag)}
        expected = {event.step: event.value for event in expected_events.Scalars(tag)}
        assert actual.keys() == expected.keys(), tag
        for step in actual:
            assert math.isclose(
                actual[step], expected[step], rel_tol=1e-5, abs_tol=1e-7
            ), (tag, step, actual[step], expected[step])
    print(
        "PASS: resumed prompts, sampled tokens, rewards, loss, gradients, and LR match control"
    )


if __name__ == "__main__":
    compare(Path(sys.argv[1]), Path(sys.argv[2]))
