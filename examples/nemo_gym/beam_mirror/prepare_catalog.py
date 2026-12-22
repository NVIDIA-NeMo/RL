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

"""Build the filtered OpenEnv catalog and verifier tree for SWE Mirror."""

import argparse
import hashlib
import json
import re
from pathlib import Path

G_SPLIT = Path(__file__).with_name("mirror-split.json")


def prepare(*, source: Path, destination: Path) -> None:
    """Keep the frozen train and held-out tasks and check the verifier payload."""
    split = json.loads(G_SPLIT.read_text())
    catalog = json.loads((source / "catalog.json").read_text())
    tasks = {task["task_id"]: task for task in catalog["tasks"]}
    members = split["train"] + split["val"] + split["excluded"]
    if (
        len(tasks) != len(catalog["tasks"])
        or len(members) != len(set(members))
        or set(tasks) != set(members)
    ):
        raise ValueError("Expected one catalog entry per frozen Mirror task")

    selected = []
    destination.mkdir(parents=True, exist_ok=False)
    for partition, split_name in (("train", "train"), ("val", "test")):
        for task_id in split[partition]:
            task = tasks[task_id]
            if task["split"] != split_name or not task["instruction"].strip():
                raise ValueError(f"Wrong split or empty instruction for {task_id}")
            if not re.fullmatch(r"\S+@sha256:[0-9a-f]{64}", task["image"]):
                raise ValueError(f"Unpinned Mirror image for {task_id}")
            if not re.fullmatch(r"[0-9a-f]{40}", task["base_commit"]):
                raise ValueError(f"Invalid base commit for {task_id}")
            # Only the trusted server gets the allowlisted verifier files.
            tests = Path("tasks", task_id, "tests")
            (destination / tests).mkdir(parents=True)
            if "test.sh" not in task["verifier_files"]:
                raise ValueError(f"Missing verifier for {task_id}")
            for name, digest in task["verifier_files"].items():
                if Path(name).name != name or name in ("", ".", ".."):
                    raise ValueError(f"Unexpected verifier path for {task_id}")
                payload = (source / tests / name).read_bytes()
                if hashlib.sha256(payload).hexdigest() != digest:
                    raise ValueError(f"Verifier checksum mismatch for {task_id}/{name}")
                (destination / tests / name).write_bytes(payload)
            selected.append(task)

    catalog["tasks"] = selected
    (destination / "catalog.json").write_text(json.dumps(catalog, indent=2) + "\n")
    (destination / "split.json").write_bytes(G_SPLIT.read_bytes())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "source", type=Path, help="OpenEnv Mirror runtime with catalog.json and tasks/"
    )
    parser.add_argument("destination", type=Path, help="New output directory")
    args = parser.parse_args()
    prepare(source=args.source, destination=args.destination)
