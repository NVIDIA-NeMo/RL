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
"""LiveCodeBench dataset and processor, with the Hub download replaced by a local file."""

import base64
import json
import pickle
import zlib

import pytest
import torch

from nemo_rl.data.datasets.response_datasets import livecodebench as lcb
from nemo_rl.data.interfaces import TaskDataSpec
from nemo_rl.data.processors import livecodebench_processor

_STARTER = "class Solution:\n    def maxDifference(self, s: str) -> int:\n        "


def _encode_private(tests):
    return base64.b64encode(zlib.compress(pickle.dumps(json.dumps(tests)))).decode()


def _row(question_id, contest_date, starter_code="", num_tests=4, testtype="stdin"):
    tests = [
        {"input": str(i), "output": str(i * 2), "testtype": testtype}
        for i in range(num_tests)
    ]
    return {
        "question_id": question_id,
        "question_content": f"  Problem {question_id}.  ",
        "contest_date": contest_date,
        "starter_code": starter_code,
        "platform": "leetcode" if starter_code else "atcoder",
        "public_test_cases": json.dumps(tests[:1]),
        "private_test_cases": _encode_private(tests),
    }


@pytest.fixture
def hub_file(tmp_path, monkeypatch):
    """Serve rows from a local JSONL file in place of the Hub download."""

    def serve(rows):
        path = tmp_path / "release.jsonl"
        path.write_text("\n".join(json.dumps(row) for row in rows))
        requested = {}

        def fake_download(repo_id, filename, repo_type):
            requested.update(repo_id=repo_id, filename=filename, repo_type=repo_type)
            return str(path)

        monkeypatch.setattr(lcb, "hf_hub_download", fake_download)
        return requested

    return serve


_ROWS = [
    _row("a1", "2025-01-31T00:00:00"),  # the day before the window
    _row("b2", "2025-02-01T00:00:00"),
    _row("c3", "2025-05-31T00:00:00", starter_code=_STARTER, testtype="functional"),
    _row("d4", "2025-06-01T00:00:00"),  # the day after the window
]


def test_default_window_keeps_february_to_may_2025(hub_file):
    requested = hub_file(_ROWS)
    dataset = lcb.LiveCodeBenchDataset(split="validation")

    assert requested == {
        "repo_id": "livecodebench/code_generation_lite",
        "filename": "test6.jsonl",
        "repo_type": "dataset",
    }
    ids = [json.loads(m)["question_id"] for m in dataset.dataset["metadata"]]
    assert ids == ["b2", "c3"]
    assert dataset.task_name == "livecodebench_v6"


def test_window_and_release_are_configurable(hub_file):
    requested = hub_file(_ROWS)
    dataset = lcb.LiveCodeBenchDataset(
        version_tag="release_v5", start_date="2025-01-01", end_date="2025-01-31"
    )
    assert requested["filename"] == "test5.jsonl"
    assert [json.loads(m)["question_id"] for m in dataset.dataset["metadata"]] == ["a1"]


def test_train_gets_a_fixed_half_of_the_tests_and_validation_all(hub_file):
    hub_file(_ROWS)
    train = [
        json.loads(m)
        for m in lcb.LiveCodeBenchDataset(split="train").dataset["metadata"]
    ]
    again = [
        json.loads(m)
        for m in lcb.LiveCodeBenchDataset(split="train").dataset["metadata"]
    ]
    val = [
        json.loads(m)
        for m in lcb.LiveCodeBenchDataset(split="validation").dataset["metadata"]
    ]

    assert train == again
    for train_meta, val_meta in zip(train, val):
        assert train_meta["split"] == "train" and val_meta["split"] == "validation"
        assert len(train_meta["tests"]) == 2 and len(val_meta["tests"]) == 4
        assert all(test in val_meta["tests"] for test in train_meta["tests"])


def test_metadata_carries_the_entry_point(hub_file):
    hub_file(_ROWS)
    stdin_meta, functional_meta = (
        json.loads(m) for m in lcb.LiveCodeBenchDataset().dataset["metadata"]
    )
    assert stdin_meta["function_name"] is None
    assert stdin_meta["platform"] == "atcoder"
    assert functional_meta["function_name"] == "maxDifference"
    assert functional_meta["starter_code"] == _STARTER


@pytest.mark.parametrize(
    ("starter_code_prompt", "interface"),
    [
        (
            "starter_code",
            f"Use the following starter code:\n\n```python\n{_STARTER.strip()}\n```",
        ),
        (
            "signature",
            "Your solution should have the following signature: "
            "```python\ndef maxDifference(s: str) -> int:\n```",
        ),
    ],
)
def test_prompt_shows_the_interface_in_the_chosen_form(
    hub_file, starter_code_prompt, interface
):
    hub_file(_ROWS)
    dataset = lcb.LiveCodeBenchDataset(starter_code_prompt=starter_code_prompt)
    stdin_prompt, functional_prompt = (
        messages[0]["content"] for messages in dataset.dataset["messages"]
    )

    assert stdin_prompt == f"{lcb._CODE_PROMPT_PREAMBLE}\n\nProblem b2."
    assert functional_prompt == (
        f"{lcb._CODE_PROMPT_PREAMBLE}\n\nProblem c3.\n\n{interface}"
    )


@pytest.mark.parametrize("kwargs", [{"split": "test"}, {"starter_code_prompt": "full"}])
def test_unknown_options_are_rejected(hub_file, kwargs):
    hub_file(_ROWS)
    with pytest.raises(ValueError, match="must be one of"):
        lcb.LiveCodeBenchDataset(**kwargs)


def test_problem_without_private_tests_is_an_error(hub_file):
    row = _row("b2", "2025-03-01T00:00:00")
    row["private_test_cases"] = ""
    hub_file([row])
    with pytest.raises(ValueError, match="b2 has no private test cases"):
        lcb.LiveCodeBenchDataset()


def test_empty_window_is_an_error(hub_file):
    hub_file(_ROWS)
    with pytest.raises(ValueError, match="No LiveCodeBench problems"):
        lcb.LiveCodeBenchDataset(start_date="2030-01-01", end_date="2030-12-31")


def test_parse_test_cases_reads_both_encodings():
    tests = [{"input": "1", "output": "2", "testtype": "stdin"}]
    assert lcb._parse_test_cases(json.dumps(tests)) == tests
    assert lcb._parse_test_cases(_encode_private(tests)) == tests
    assert lcb._parse_test_cases(tests) == tests
    assert lcb._parse_test_cases("") == []
    assert lcb._parse_test_cases(None) == []


@pytest.mark.parametrize("raw", ["not an encoding", json.dumps({"input": "1"})])
def test_parse_test_cases_rejects_what_it_cannot_decode(raw):
    with pytest.raises(ValueError):
        lcb._parse_test_cases(raw)


@pytest.mark.parametrize(
    ("starter_code", "signature"),
    [
        (_STARTER, "def maxDifference(s: str) -> int:"),
        ("class Solution:\n    def f(self) -> int:\n", "def f() -> int:"),
        (
            "class Solution:\n    def g(self, a: List[int],\n          b: int) -> List[int]:\n",
            "def g(a: List[int],\n          b: int) -> List[int]:",
        ),
        ("class Solution:\n    def h(self, x):\n", "def h(x):"),
    ],
)
def test_parse_signature_drops_self(starter_code, signature):
    assert lcb._parse_signature(starter_code) == signature


def test_parse_signature_needs_a_function():
    with pytest.raises(ValueError, match="No function signature"):
        lcb._parse_signature("x = 1")


def test_split_seed_is_stable_across_processes():
    # hash() is salted per process for strings; the split seed must not be.
    assert lcb._split_seed("abc123", 42) == 702143079
    assert lcb._split_seed("abc123", 43) == 1591667441


def test_split_tests_keeps_at_least_one_training_test():
    tests = [{"input": str(i), "output": str(i)} for i in range(10)]
    train, val = lcb._split_tests(tests, seed=lcb._split_seed("abc123", 42))
    assert len(train) == 5 and val == tests
    assert lcb._split_tests(tests[:1], seed=0) == (tests[:1], tests[:1])


class _ChatTokenizer:
    """One token per character; a ChatML-like template."""

    def apply_chat_template(
        self, messages, tokenize=False, add_generation_prompt=True, **kwargs
    ):
        text = "".join(f"<{m['role']}>{m['content']}</{m['role']}>" for m in messages)
        return text + ("<assistant>" if add_generation_prompt else "")

    def __call__(self, text, return_tensors="pt", add_special_tokens=False):
        return {"input_ids": torch.tensor([[ord(c) for c in text]])}


def test_processor_templates_the_prompt_and_forwards_the_metadata(hub_file):
    hub_file(_ROWS)
    row = lcb.LiveCodeBenchDataset(starter_code_prompt="signature").dataset[1]

    datum = livecodebench_processor(
        row, TaskDataSpec(task_name="livecodebench_v6"), _ChatTokenizer(), 100_000, 7
    )

    (message,) = datum["message_log"]
    prompt = row["messages"][0]["content"]
    # The stored content is the chat-templated prompt, as in the other
    # single-turn processors, and matches the token ids.
    assert message["content"] == f"<user>{prompt}</user><assistant>"
    assert "".join(map(chr, message["token_ids"].tolist())) == message["content"]
    assert datum["extra_env_info"] == json.loads(row["metadata"])
    assert datum["extra_env_info"]["function_name"] == "maxDifference"
    assert datum["idx"] == 7 and datum["loss_multiplier"] == 1.0
    assert datum["task_name"] == "livecodebench_v6"
