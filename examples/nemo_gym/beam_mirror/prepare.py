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


"""Create Gym rows for the two frozen Miles splits from a trusted TB2 catalogue."""

import argparse
import json
from pathlib import Path

SPLIT_PATH = Path(__file__).with_name("mirror-split.json")
SYSTEM = (
    "Fix the described issue in the repository in the current working directory. "
    "Use the bash tool to inspect and edit files, then test your changes. "
    "Do not clone another checkout. Finish with a short summary."
)
BASH = {
    "type": "function",
    "name": "bash",
    "strict": True,
    "description": "Execute a shell command in the task container.",
    "parameters": {
        "type": "object",
        "properties": {"command": {"type": "string", "minLength": 1}},
        "required": ["command"],
        "additionalProperties": False,
    },
}


def membership() -> dict[str, str]:
    split = json.loads(SPLIT_PATH.read_text())
    if [len(split[key]) for key in ("train", "val", "excluded")] != [53, 14, 60]:
        raise ValueError("Unexpected SWE Mirror split sizes")
    ids = split["train"] + split["val"] + split["excluded"]
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate task in frozen SWE Mirror split")
    return {
        task_id: group
        for group, key in (("train", "train"), ("test", "val"))
        for task_id in split[key]
    }


def gym_rows(catalog: dict) -> dict[str, list[dict]]:
    tasks = {t["task_id"]: t for t in catalog["tasks"]}
    expected = membership()
    if len(tasks) != len(catalog["tasks"]) or tasks.keys() != expected.keys():
        raise ValueError("Expected exactly the 67 distinct train and test tasks")
    rows = {"train": [], "test": []}
    for task_id, split in expected.items():
        task = tasks[task_id]
        if task["split"] != split or not task["instruction"].strip():
            raise ValueError(f"Invalid split or instruction for {task_id}")
        rows[split].append(
            {
                "task_source": "mirror_agent",
                "task_id": task_id,
                "responses_create_params": {
                    "input": [
                        {"role": "developer", "content": SYSTEM},
                        {"role": "user", "content": task["instruction"]},
                    ],
                    "parallel_tool_calls": False,
                    "tools": [BASH],
                },
            }
        )
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("catalog", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    rows = gym_rows(json.loads(args.catalog.read_text()))
    args.output.mkdir(parents=True, exist_ok=True)
    for key, filename in [("train", "train.jsonl"), ("test", "heldout.jsonl")]:
        (args.output / filename).write_text(
            "".join(json.dumps(r) + "\n" for r in rows[key])
        )
        print(f"{filename} — {len(rows[key])} tasks")


if __name__ == "__main__":
    main()
