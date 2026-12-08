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

"""LiveCodeBench dataset for SDPO.

LCBv6 is the Feb 2025 - May 2025 slice of LiveCodeBench (131 problems).
Following the SDPO paper (arXiv:2601.20802, Section 4) and its reference
implementation, each problem's private test cases are the ground truth: a
random 50% subset of them is the training reward signal ("public" tests),
and validation runs all of them. Train and validation expose the same
problems; the training tests are a subset of the validation tests.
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

_LCBV6_START = date(2025, 2, 1)
_LCBV6_END = date(2025, 5, 31)

# `livecodebench/code_generation_lite` ships one cumulative JSONL per release.
# Datasets >=4.0 dropped support for the repo's loader script, so we pull the
# raw file via huggingface_hub and parse JSON ourselves.
_VERSION_TAG_TO_FILE = {
    "release_v1": "test.jsonl",
    "release_v2": "test2.jsonl",
    "release_v3": "test3.jsonl",
    "release_v4": "test4.jsonl",
    "release_v5": "test5.jsonl",
    "release_v6": "test6.jsonl",
}


def _parse_test_cases(raw: Any) -> list[dict[str, str]]:
    """Decode LCB test cases.

    Public tests are a JSON string. Private tests are base64 + zlib + pickle
    of a JSON string (the LCB-Lite encoding — pickle yields a str that itself
    needs json.loads). Lists pass through. Anything else falls back to an
    empty list so a single bad row doesn't kill the loader.
    """
    if not raw:
        return []
    if isinstance(raw, list):
        return [dict(t) for t in raw]
    if isinstance(raw, str):
        try:
            decoded = json.loads(raw)
            if isinstance(decoded, list):
                return [dict(t) for t in decoded]
        except json.JSONDecodeError:
            pass
        try:
            inner = pickle.loads(zlib.decompress(base64.b64decode(raw.encode())))
            if isinstance(inner, str):
                inner = json.loads(inner)
            return [dict(t) for t in inner]
        except (ValueError, zlib.error, pickle.UnpicklingError, json.JSONDecodeError):
            return []
    return []


def _within_lcbv6(contest_date: Any) -> bool:
    if contest_date is None:
        return False
    if isinstance(contest_date, str):
        try:
            d = date.fromisoformat(contest_date.split("T")[0])
        except ValueError:
            return False
    elif hasattr(contest_date, "date"):
        d = contest_date.date()
    elif isinstance(contest_date, date):
        d = contest_date
    else:
        return False
    return _LCBV6_START <= d <= _LCBV6_END


def _split_seed(question_id: str, test_split_seed: int) -> int:
    """Per-problem split seed that is stable across processes and runs.

    Python's built-in ``hash()`` is salted per process for strings
    (PYTHONHASHSEED), so it would give a different 50/50 split on every run
    and on resume. CRC32 of the id and seed is deterministic.
    """
    return zlib.crc32(f"{question_id}:{test_split_seed}".encode("utf-8"))


def _split_tests(
    tests: list[dict[str, str]], seed: int
) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    """Return (training tests, validation tests) for one problem.

    Training gets a random half of the tests (at least one), as in the
    reference implementation's split_tests.py; validation gets all of them.
    The seed is fixed per problem so every loader and run sees the same half.
    """
    rng = random.Random(seed)
    indices = list(range(len(tests)))
    rng.shuffle(indices)
    keep = max(1, len(tests) // 2)
    train_idx = sorted(indices[:keep])
    return [tests[i] for i in train_idx], list(tests)


# Reference CODE_PROMPT (lasgroup/SDPO data/format/prompts.py), verbatim —
# expert framing, all-tests emphasis, time-limit warning, and the code-block
# instruction all shift absolute pass rates.
_CODE_PROMPT_PREAMBLE = (
    "You are a coding expert. You will be given a coding problem, and you "
    "need to write a correct Python program that matches the specification "
    "and passes all tests. The time limit is 1 second. You may start by "
    "outlining your thought process. In the end, please provide the complete "
    "code in a code block enclosed with ``` ```."
)


def _parse_signature(starter_code: str) -> str:
    """The starter code's method signature as a plain function (no ``self``).

    Matches the prompts of the reference dataset (lasgroup/SDPO
    datasets/lcb_v6), e.g. ``def maxDifference(s: str) -> int:``.
    """
    signature = "def " + starter_code.split("def ")[1].split("Input\n")[0].strip()
    return re.sub(r"\(\s*self\s*,?\s*", "(", signature, count=1)


def _build_user_prompt(
    question: str, starter_code: str | None, starter_code_prompt: str = "starter_code"
) -> str:
    parts = [_CODE_PROMPT_PREAMBLE, question.strip()]
    if starter_code and starter_code.strip():
        if starter_code_prompt == "signature":
            # Reference prompt (lasgroup/SDPO data/utils/livecodebench.py):
            # only the method signature, without the `class Solution` wrapper.
            # The harness accepts a bare function as well as Solution().<method>.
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
    """LiveCodeBench v6 (Feb-May 2025, 131 problems).

    Args:
        split: "train" exposes a random half of each problem's private tests
            as the reward signal; "validation" exposes all private tests.
        version_tag: HuggingFace config name. Defaults to "release_v6". Set
            to e.g. "release_latest" to get a newer LCB cut and re-filter on
            contest_date.
        test_split_seed: Seed used when choosing each problem's training half.
        starter_code_prompt: How LeetCode-style problems show their interface.
            "starter_code" (default) gives the full `class Solution` starter
            code; "signature" gives only the method signature, as the SDPO
            reference implementation does.
    """

    def __init__(
        self,
        split: str = "train",
        version_tag: str = "release_v6",
        test_split_seed: int = 42,
        starter_code_prompt: str = "starter_code",
        **kwargs,
    ) -> None:
        if starter_code_prompt not in ("starter_code", "signature"):
            raise ValueError(
                "starter_code_prompt must be 'starter_code' or 'signature', "
                f"got {starter_code_prompt!r}"
            )
        self.task_name = "livecodebench_v6"
        self.split = split

        filename = _VERSION_TAG_TO_FILE.get(version_tag, version_tag)
        local_path = hf_hub_download(
            repo_id="livecodebench/code_generation_lite",
            filename=filename,
            repo_type="dataset",
        )
        with open(local_path, "r") as f:
            raw = [json.loads(line) for line in f if line.strip()]

        records = []
        for row in raw:
            if not _within_lcbv6(row.get("contest_date")):
                continue

            # Private tests only, as in the reference implementation; the
            # public examples are already shown in the problem statement.
            tests = _parse_test_cases(row.get("private_test_cases")) or (
                _parse_test_cases(row.get("public_test_cases"))
            )
            if not tests:
                continue

            qid = str(row.get("question_id") or row.get("question_title") or "")
            train_tests, val_tests = _split_tests(
                tests, seed=_split_seed(qid, test_split_seed)
            )
            tests_for_split = train_tests if split == "train" else val_tests

            metadata = {
                "tests": tests_for_split,
                # Gates the env's dense_train_rewards (train split only).
                "split": "train" if split == "train" else "validation",
                "starter_code": row.get("starter_code") or "",
                "function_name": _infer_function_name(row.get("starter_code") or ""),
                "platform": row.get("platform") or "",
                "question_id": qid,
            }

            user_prompt = _build_user_prompt(
                row.get("question_content") or "",
                row.get("starter_code") or "",
                starter_code_prompt,
            )
            records.append(
                {
                    "messages": [
                        {"role": "user", "content": user_prompt},
                        {"role": "assistant", "content": ""},
                    ],
                    "metadata": json.dumps(metadata),
                    "task_name": self.task_name,
                }
            )

        if not records:
            raise ValueError(
                f"No LCBv6 problems found in livecodebench/code_generation_lite "
                f"version_tag={version_tag} within {_LCBV6_START}..{_LCBV6_END}."
            )

        self.dataset = Dataset.from_list(records)


def _infer_function_name(starter_code: str) -> str | None:
    r"""Pull the entrypoint method name out of an LCB starter snippet.

    LCB LeetCode-style starters look like
    ``class Solution:\n    def methodName(self, ...)``; we want ``methodName``.
    Returns None for stdin-style problems (empty/non-class starter).
    """
    if not starter_code:
        return None
    m = re.search(r"def\s+(\w+)\s*\(", starter_code)
    return m.group(1) if m else None
