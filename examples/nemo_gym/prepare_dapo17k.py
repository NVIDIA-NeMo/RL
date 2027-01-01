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
"""Export the original DAPO-Math-17k training split for NeMo-Gym's math_with_judge."""

import argparse
import json
from pathlib import Path

from datasets import load_dataset


def prepare_dapo17k(output: Path) -> None:
    train = load_dataset("BytedTsinghua-SIA/DAPO-Math-17k", split="train")
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as f:
        for row in train.select_columns(["prompt", "reward_model"]):
            question = row["prompt"][0]["content"]
            task = {
                "responses_create_params": {
                    "input": [{"role": "user", "content": question}]
                },
                "question": question,
                "expected_answer": row["reward_model"]["ground_truth"],
                "task_source": "math_with_judge_simple_agent",
            }
            f.write(json.dumps(task, ensure_ascii=False, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="Destination JSONL file")
    prepare_dapo17k(parser.parse_args().output)
