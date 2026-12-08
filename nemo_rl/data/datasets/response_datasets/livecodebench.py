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
"""LiveCodeBench code-generation dataset.

By default it loads LiveCodeBench v6: the 131 problems of release v6 with a
contest date from February to May 2025. Each problem's private test cases are
the ground truth. The train split exposes a fixed random half of them as the
reward signal and the validation split exposes all of them, so both splits
hold the same problems and the training tests are a subset of the validation
tests. This is the protocol of the SDPO paper (arXiv:2601.20802, Section 4)
and its reference implementation (github.com/lasgroup/SDPO).
"""

from __future__ import annotations

import base64
import json
import pickle
import random
import re
import zlib
from datetime import date
from typing import Any

from datasets import Dataset
from huggingface_hub import hf_hub_download

from nemo_rl.data.datasets.raw_dataset import RawDataset

# `livecodebench/code_generation_lite` ships one JSONL file per release.
# Datasets >=4.0 dropped support for the repo's loader script, so the file is
# fetched with huggingface_hub and parsed here.
_VERSION_TAG_TO_FILE = {
    "release_v1": "test.jsonl",
    "release_v2": "test2.jsonl",
    "release_v3": "test3.jsonl",
    "release_v4": "test4.jsonl",
    "release_v5": "test5.jsonl",
    "release_v6": "test6.jsonl",
}

_SPLITS = ("train", "validation")
_STARTER_CODE_PROMPTS = ("starter_code", "signature")

# Instruction that opens every prompt; the wording of the reference
# implementation, which states its own time limit.
_CODE_PROMPT_PREAMBLE = (
    "You are a coding expert. You will be given a coding problem, and you "
    "need to write a correct Python program that matches the specification "
    "and passes all tests. The time limit is 1 second. You may start by "
    "outlining your thought process. In the end, please provide the complete "
    "code in a code block enclosed with ``` ```."
)

_SIGNATURE_RE = re.compile(r"def\s+\w+\s*\(.*?\)\s*(?:->\s*[^:]+)?:", re.DOTALL)


def _parse_test_cases(raw: Any) -> list[dict[str, str]]:
    """Decode the test cases of one problem.

    Public tests are a JSON string. Private tests are a JSON string that was
    pickled, zlib-compressed and base64-encoded; this is the dataset's own
    encoding, so loading it unpickles data downloaded from the Hub.

    Raises:
        ValueError: If a non-empty value is in neither encoding.
    """
    if not raw:
        return []
    if isinstance(raw, list):
        return [dict(t) for t in raw]
    try:
        decoded = json.loads(raw)
    except json.JSONDecodeError:
        try:
            decoded = pickle.loads(zlib.decompress(base64.b64decode(raw.encode())))
            if isinstance(decoded, str):
                decoded = json.loads(decoded)
        except Exception as error:
            raise ValueError("Cannot decode LiveCodeBench test cases") from error
    if not isinstance(decoded, list):
        raise ValueError(
            f"LiveCodeBench test cases must be a list, got {type(decoded).__name__}"
        )
    return [dict(t) for t in decoded]


def _contest_day(contest_date: Any) -> date:
    """The calendar day of a row's ``contest_date`` (ISO string or datetime)."""
    if isinstance(contest_date, str):
        return date.fromisoformat(contest_date.split("T")[0])
    if hasattr(contest_date, "date"):
        return contest_date.date()
    if isinstance(contest_date, date):
        return contest_date
    raise ValueError(f"Unsupported contest_date: {contest_date!r}")


def _split_seed(question_id: str, test_split_seed: int) -> int:
    """Per-problem split seed that is stable across processes and runs.

    Python's built-in ``hash()`` is salted per process for strings
    (PYTHONHASHSEED), so it would give a different split on every run and on
    resume. CRC32 of the id and seed is deterministic.
    """
    return zlib.crc32(f"{question_id}:{test_split_seed}".encode("utf-8"))


def _split_tests(
    tests: list[dict[str, str]], seed: int
) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    """Return (training tests, validation tests) for one problem.

    Training gets a random half of the tests (at least one); validation gets
    all of them. The seed is fixed per problem so every loader and run sees
    the same half.
    """
    rng = random.Random(seed)
    indices = list(range(len(tests)))
    rng.shuffle(indices)
    keep = max(1, len(tests) // 2)
    train_idx = sorted(indices[:keep])
    return [tests[i] for i in train_idx], list(tests)


def _infer_function_name(starter_code: str) -> str | None:
    r"""The entry-point method name of a LeetCode-style starter snippet.

    Starters look like ``class Solution:\n    def methodName(self, ...)``.
    Returns None for stdin-style problems, whose starter code is empty.
    """
    match = re.search(r"def\s+(\w+)\s*\(", starter_code or "")
    return match.group(1) if match else None


def _parse_signature(starter_code: str) -> str:
    """The starter code's method signature as a plain function (no ``self``).

    For example ``def maxDifference(s: str) -> int:``.
    """
    match = _SIGNATURE_RE.search(starter_code)
    if match is None:
        raise ValueError(f"No function signature in starter code: {starter_code!r}")
    return re.sub(r"\(\s*self\s*,?\s*", "(", match.group(0), count=1)


def _build_user_prompt(
    question: str, starter_code: str | None, starter_code_prompt: str = "starter_code"
) -> str:
    parts = [_CODE_PROMPT_PREAMBLE, question.strip()]
    if starter_code and starter_code.strip():
        if starter_code_prompt == "signature":
            # Only the method signature, without the `class Solution` wrapper.
            # The grader accepts a bare function as well as Solution().<method>.
            parts.append(
                "Your solution should have the following signature: "
                f"```python\n{_parse_signature(starter_code)}\n```"
            )
        else:
            parts.append(
                f"Use the following starter code:\n\n```python\n{starter_code.strip()}\n```"
            )
    return "\n\n".join(parts)


class LiveCodeBenchDataset(RawDataset):
    """LiveCodeBench problems with their private tests (default: v6, 131 problems).

    Args:
        split: "train" exposes a fixed random half of each problem's private
            tests as the reward signal; "validation" exposes all of them.
        version_tag: Release file to load, e.g. "release_v6".
        test_split_seed: Seed used when choosing each problem's training half.
        starter_code_prompt: How LeetCode-style problems show their interface.
            "starter_code" (default) gives the full `class Solution` starter
            code; "signature" gives only the method signature.
        start_date: First contest day (ISO format) to include.
        end_date: Last contest day (ISO format) to include. The defaults are
            the LiveCodeBench v6 window.
    """

    def __init__(
        self,
        split: str = "train",
        version_tag: str = "release_v6",
        test_split_seed: int = 42,
        starter_code_prompt: str = "starter_code",
        start_date: str = "2025-02-01",
        end_date: str = "2025-05-31",
        **kwargs,
    ) -> None:
        if split not in _SPLITS:
            raise ValueError(f"split must be one of {_SPLITS}, got {split!r}")
        if starter_code_prompt not in _STARTER_CODE_PROMPTS:
            raise ValueError(
                f"starter_code_prompt must be one of {_STARTER_CODE_PROMPTS}, "
                f"got {starter_code_prompt!r}"
            )
        self.task_name = "livecodebench_v6"
        self.split = split
        first_day, last_day = (
            date.fromisoformat(start_date),
            date.fromisoformat(end_date),
        )

        local_path = hf_hub_download(
            repo_id="livecodebench/code_generation_lite",
            filename=_VERSION_TAG_TO_FILE.get(version_tag, version_tag),
            repo_type="dataset",
        )
        with open(local_path, "r") as f:
            rows = [json.loads(line) for line in f if line.strip()]

        records = []
        for row in rows:
            if not first_day <= _contest_day(row["contest_date"]) <= last_day:
                continue

            question_id = str(row["question_id"])
            # Private tests only: the public examples are already shown in the
            # problem statement.
            tests = _parse_test_cases(row.get("private_test_cases"))
            if not tests:
                raise ValueError(
                    f"LiveCodeBench problem {question_id} has no private test cases"
                )
            train_tests, val_tests = _split_tests(
                tests, seed=_split_seed(question_id, test_split_seed)
            )
            starter_code = row.get("starter_code") or ""
            metadata = {
                "tests": train_tests if split == "train" else val_tests,
                "split": split,
                "starter_code": starter_code,
                "function_name": _infer_function_name(starter_code),
                "platform": row.get("platform") or "",
                "question_id": question_id,
            }
            records.append(
                {
                    # The assistant turn is unused; the environment grades
                    # against `metadata`. It keeps the two-message row shape
                    # that single-turn processors expect.
                    "messages": [
                        {
                            "role": "user",
                            "content": _build_user_prompt(
                                row.get("question_content") or "",
                                starter_code,
                                starter_code_prompt,
                            ),
                        },
                        {"role": "assistant", "content": ""},
                    ],
                    "metadata": json.dumps(metadata),
                    "task_name": self.task_name,
                }
            )

        if not records:
            raise ValueError(
                f"No LiveCodeBench problems in version_tag={version_tag} with a "
                f"contest date from {start_date} to {end_date}."
            )
        print(
            f"LiveCodeBench {version_tag}: {len(records)} problems "
            f"({start_date} to {end_date}), split={split}"
        )
        self.dataset = Dataset.from_list(records)
