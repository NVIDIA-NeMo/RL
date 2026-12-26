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
"""Verify native GRPO TensorBoard metrics from a three-step Sudoku smoke."""

import json
import math
import sys
from pathlib import Path

import yaml
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator


def check(path: Path) -> None:
    events = EventAccumulator(str(path), size_guidance={"scalars": 0}).Reload()

    def values(tag: str) -> dict[int, float]:
        return {point.step: point.value for point in events.Scalars(tag)}

    def train_values(tag: str) -> dict[int, float]:
        metric = values(tag)
        assert set(metric) == {1, 2, 3}, (
            f"{tag} expected steps 1, 2, 3, got {sorted(metric)}"
        )
        assert all(math.isfinite(value) for value in metric.values()), (tag, metric)
        return metric

    rewards = train_values("train/reward")
    gradients = train_values("train/grad_norm")
    gen_kl = train_values("train/gen_kl_error")
    step_times = train_values("timing/train/total_step_time")
    train_values("train/kl_penalty")
    train_values("train/loss")
    assert all(0 <= value <= 1 for value in rewards.values()), rewards
    # The k3 estimate can round just below zero for identical distributions.
    assert all(-1e-7 <= value < 0.05 for value in gen_kl.values()), gen_kl
    # Equal rewards produce zero advantages and can legitimately give no update.
    assert all(value >= 0 for value in gradients.values()), gradients
    assert any(value > 0 for value in gradients.values()), (
        "No nonzero training gradient"
    )
    assert all(value > 0 for value in step_times.values()), step_times
    for tag in ("train/lr", "train/global_valid_toks", "timing/train/policy_training"):
        assert all(value > 0 for value in train_values(tag).values()), tag
    validation = values("validation/accuracy")
    assert 0 in validation and max(rewards) in validation
    assert all(0 <= value <= 1 for value in validation.values())

    config = yaml.safe_load((path.parent / "config.yaml").read_text())
    block_size = config["just_grpo"]["schedule"]["block_size"]
    padding_lengths = set()
    for step in rewards:
        with (path.parent / f"train_data_step{step}.jsonl").open() as samples:
            for line in samples:
                row = json.loads(line)
                for mask, included in zip(
                    row["token_loss_mask"], row["sample_loss_mask"], strict=True
                ):
                    if included and any(mask):
                        # The first response token marks the end of the unpadded prompt.
                        padding_lengths.add((-mask.index(1)) % block_size)
    assert any(padding_lengths), "No training sample required left padding"
    print(f"Required left padding (tokens): {sorted(padding_lengths)}")

    checkpoints = path.parent / "checkpoints"
    status = json.loads((checkpoints / "latest_checkpoint_status.json").read_text())
    assert status["last_checkpoint_step"] == 3, status
    info = json.loads((checkpoints / "step_3" / "training_info.json").read_text())
    assert info["current_step"] == 3, info

    for step in sorted(rewards):
        print(
            f"Step {step}: reward={rewards[step]:.4f} grad_norm={gradients[step]:.4g} "
            f"gen_kl_error={gen_kl[step]:.4g} "
            f"time={step_times[step]:.1f}s"
        )
    print(f"Validation accuracy: {validation}")
    print(
        "PASS: three Sudoku training steps, generation/replay KL, validation and final checkpoint"
    )


if __name__ == "__main__":
    check(Path(sys.argv[1]))
