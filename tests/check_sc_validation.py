# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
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

"""Check a SingleController run's validation schedule and scored completions."""

import argparse
import json
import math
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("logs", type=Path)
    parser.add_argument("metrics", type=Path)
    parser.add_argument("prompts", type=int)
    parser.add_argument("generations", type=int)
    parser.add_argument("steps", type=int, nargs="+")
    parser.add_argument("--checkpoints", type=Path)
    args = parser.parse_args()

    logs = {
        int(path.stem.removeprefix("val_data_step")): path
        for path in args.logs.rglob("val_data_step*.jsonl")
    }
    assert set(logs) == set(args.steps), f"Unexpected validation steps: {sorted(logs)}"
    metrics = json.loads(args.metrics.read_text())
    count = args.prompts * args.generations
    for step in args.steps:
        rows = [json.loads(line) for line in logs[step].read_text().splitlines()]
        assert len(rows) == count, f"Step {step}: expected {count} validation samples"
        rewards = []
        for row in rows:
            messages = row["content"][0]
            assert any(
                message.get("role") == "assistant" and message.get("content")
                for message in messages
            ), f"Step {step}: missing validation reply"
            reward = float(row["rewards"][0])
            assert math.isfinite(reward), f"Step {step}: invalid validation reward"
            rewards.append(reward)
        assert metrics["validation/num_samples"][str(step)] == count
        accuracy = metrics["validation/accuracy"][str(step)]
        assert math.isclose(accuracy, sum(rewards) / count, abs_tol=1e-6)
        if args.generations > 1:
            pass_k = metrics["validation/pass_k"][str(step)]
            passed = sum(
                any(reward > 0 for reward in rewards[i : i + args.generations])
                for i in range(0, count, args.generations)
            )
            assert math.isclose(pass_k, passed / args.prompts, abs_tol=1e-6)
            if args.checkpoints is not None and step > 0:
                info_path = args.checkpoints / f"step_{step}" / "training_info.json"
                info = json.loads(info_path.read_text())
                assert math.isclose(info["val:pass_k"], pass_k, abs_tol=1e-6)

    if args.checkpoints is not None:
        for step in range(1, max(args.steps) + 1):
            if step not in logs:
                info_path = args.checkpoints / f"step_{step}" / "training_info.json"
                assert "val:pass_k" not in json.loads(info_path.read_text())


if __name__ == "__main__":
    main()
