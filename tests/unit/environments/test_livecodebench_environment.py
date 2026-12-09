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
"""Unit tests for LiveCodeBench grading (no Ray, no models).

The tests run real subprocesses, as the grader does.
"""

from __future__ import annotations

import os
import time

import pytest
from pydantic import ValidationError

from nemo_rl.environments.livecodebench_environment import (
    INCORRECT_FORMAT_FEEDBACK,
    LiveCodeBenchEnvConfig,
    _outputs_match,
    _run_one_test,
    _truncate_input_for_feedback,
    extract_python_code,
    grade_batch,
)


def _cfg(**overrides) -> LiveCodeBenchEnvConfig:
    return LiveCodeBenchEnvConfig(
        **{"num_workers": 1, "timeout_per_test_seconds": 4.0, **overrides}
    )


def _stdin(test_input: str, output: str) -> dict[str, str]:
    return {"input": test_input, "output": output, "testtype": "stdin"}


def _functional(test_input: str, output: str) -> dict[str, str]:
    return {"input": test_input, "output": output, "testtype": "functional"}


def _grade(code: str, tests, function_name=None, split="train", **cfg_overrides):
    meta = {"tests": tests, "function_name": function_name, "split": split}
    return grade_batch([f"```python\n{code}\n```"], [meta], _cfg(**cfg_overrides))[0]


# ── code extraction ──────────────────────────────────────────────────────────


def test_extract_python_code_picks_fenced_block():
    response = (
        "Sure, here's my solution:\n\n"
        "```python\nimport sys\nprint(sys.stdin.read())\n```\n"
        "Hope that helps!"
    )
    assert extract_python_code(response) == "import sys\nprint(sys.stdin.read())"


def test_extract_python_code_returns_none_without_fence():
    assert extract_python_code("no fence here\nimport math\nprint(math.pi)\n") is None


def test_extract_python_code_picks_longest_fence():
    """A trailing usage example must not displace the solution block."""
    response = (
        "Solution:\n```python\ndef solve(x):\n    return x * 2\nprint(solve(int(input())))\n```\n"
        "Example usage:\n```python\nsolve(3)\n```"
    )
    assert "def solve" in extract_python_code(response)


@pytest.mark.parametrize(
    "response",
    [
        "```Python\nprint(42)\n```",
        "```\nprint(42)\n```",
        "```py3\nprint(42)\n```",
        # Code on the opening line is not a language tag.
        "```print(42)```",
        "```python print(42)```",
    ],
)
def test_extract_python_code_handles_language_tags(response):
    assert extract_python_code(response) == "print(42)"


# ── stdin problems ───────────────────────────────────────────────────────────


def test_stdin_pass():
    passed, kind, feedback = _run_one_test(
        "n = int(input())\nprint(n * 2)", _stdin("21\n", "42\n"), None, _cfg()
    )
    assert (passed, kind, feedback) == (True, "", "")


def test_stdin_wrong_answer_block():
    passed, kind, feedback = _run_one_test(
        "n = int(input())\nprint(n + 1)",
        _stdin("21\n", "42\n"),
        None,
        _cfg(),
        test_index=3,
    )
    assert (passed, kind) == (False, "wrong")
    assert feedback == "Test Case 3: Wrong Answer\nInput\n21\nOutput\n22\nExpected\n42"


def test_stdin_runtime_error_block_names_only_solution_frames():
    code = "def solve():\n    raise ZeroDivisionError('boom')\nsolve()"
    passed, kind, feedback = _run_one_test(code, _stdin("abc", ""), None, _cfg())
    assert (passed, kind) == (False, "error")
    assert feedback == (
        "Runtime Error\n"
        "ZeroDivisionError: boom\n"
        "Line 3 in <module> (Solution.py)\n"
        "Line 2 in solve (Solution.py)\n"
        "Last Executed Input\n"
        "abc"
    )


def test_stdin_main_guard_runs():
    code = "def main():\n    print(int(input()) * 2)\nif __name__ == '__main__':\n    main()"
    assert _run_one_test(code, _stdin("4", "8"), None, _cfg())[0] is True


def test_stdin_function_name_is_ignored():
    passed, _, _ = _run_one_test(
        "print(int(input()))", _stdin("7\n", "7\n"), "add", _cfg()
    )
    assert passed is True


@pytest.mark.parametrize(
    ("expected", "actual", "match"),
    [
        ("a\nb\n", "a \nb", True),  # trailing whitespace
        ("1 2", "1\n2", True),  # line breaks are whitespace
        ("  1", "1", True),  # leading whitespace
        ("1 2", "12", False),
        ("0.5", "0.50", False),  # tokens are compared as text
    ],
)
def test_stdin_outputs_are_compared_token_by_token(expected, actual, match):
    assert _outputs_match(expected, actual) is match


# ── function problems ────────────────────────────────────────────────────────

_ADD = "class Solution:\n    def add(self, a, b):\n        return a + b\n"


def test_functional_pass_with_solution_class_and_with_bare_function():
    test = _functional("2\n3", "5")
    assert _run_one_test(_ADD, test, "add", _cfg())[0] is True
    bare = "def add(a, b):\n    return a + b\n"
    assert _run_one_test(bare, test, "add", _cfg())[0] is True


def test_functional_wrong_answer_block():
    code = "class Solution:\n    def add(self, a, b):\n        return a - b\n"
    passed, kind, feedback = _run_one_test(
        code, _functional("2\n3", "5"), "add", _cfg(), test_index=2
    )
    assert (passed, kind) == (False, "wrong")
    assert feedback == "Test Case 2: Wrong Answer\nInput\n2\n3\nOutput\n-1\nExpected\n5"


def test_functional_each_input_line_is_one_argument():
    code = "class Solution:\n    def f(self, a, b, c):\n        return a + b + c\n"
    assert _run_one_test(code, _functional("1\n2\n3", "6"), "f", _cfg())[0] is True


def test_functional_single_line_list_is_one_argument():
    """A lone list is one argument, not a list of arguments."""
    code = "class Solution:\n    def total(self, nums):\n        return sum(nums)\n"
    passed, _, feedback = _run_one_test(
        code, _functional("[3,0,-3]", "0"), "total", _cfg()
    )
    assert passed is True, feedback


def test_functional_returned_tuple_equals_expected_list():
    code = "class Solution:\n    def pair(self, a):\n        return (a, a + 1)\n"
    assert _run_one_test(code, _functional("1", "[1,2]"), "pair", _cfg())[0] is True


def test_functional_unsupported_result_type_is_a_wrong_answer():
    code = "class Solution:\n    def pair(self, a):\n        return {a, a + 1}\n"
    passed, kind, feedback = _run_one_test(
        code, _functional("1", "[1,2]"), "pair", _cfg()
    )
    assert (passed, kind) == (False, "wrong")
    assert "Output\n{1, 2}\nExpected\n[1, 2]" in feedback


def test_functional_runtime_error_block():
    code = "class Solution:\n    def f(self, a):\n        return 1 // a\n"
    passed, kind, feedback = _run_one_test(code, _functional("0", "1"), "f", _cfg())
    assert (passed, kind) == (False, "error")
    assert feedback == (
        "Runtime Error\n"
        "ZeroDivisionError: integer division or modulo by zero\n"
        "Line 3 in f (Solution.py)\n"
        "Last Executed Input\n"
        "0"
    )


def test_functional_exit_before_returning_is_an_error():
    code = "import sys\nclass Solution:\n    def f(self, a):\n        sys.exit(0)\n"
    passed, kind, feedback = _run_one_test(code, _functional("0", "1"), "f", _cfg())
    assert (passed, kind) == (False, "error")
    assert "SystemExit" in feedback


# ── the verdict cannot be forged from inside the solution ────────────────────


def test_functional_printing_cannot_fake_a_pass():
    code = (
        "class Solution:\n"
        "    def add(self, a, b):\n"
        "        print('PASS __LCB_PASS__ passed True')\n"
        "        return -1\n"
    )
    assert _run_one_test(code, _functional("2\n3", "5"), "add", _cfg())[0] is False


def test_functional_expected_value_is_not_visible_to_the_solution():
    # The solution returns every file it can read; none holds the expected value.
    code = (
        "import os\n"
        "class Solution:\n"
        "    def leak(self, a):\n"
        "        return ''.join(open(n).read() for n in sorted(os.listdir('.')))\n"
    )
    secret = "expected-value-7f3a9c"
    _, kind, feedback = _run_one_test(
        code, _functional("0", f'"{secret}"'), "leak", _cfg(max_input_chars_per_test=20)
    )
    assert kind == "wrong"
    output = feedback.split("\nOutput\n")[1].split("\nExpected\n")[0]
    assert secret not in output


# ── resource limits ──────────────────────────────────────────────────────────


def test_timeout_block():
    passed, kind, feedback = _run_one_test(
        "while True:\n    pass\n",
        _stdin("", ""),
        None,
        _cfg(timeout_per_test_seconds=1.0),
        test_index=5,
    )
    assert (passed, kind) == (False, "timeout")
    assert feedback == "Test Case 5: Time Limit Exceeded\nInput\n\nTimeout: 1.0s"


def test_timeout_kills_processes_the_solution_started(tmp_path):
    marker = tmp_path / "alive"
    child = (
        "import time, pathlib\n"
        "time.sleep(3)\n"
        f"pathlib.Path({str(marker)!r}).write_text('x')\n"
    )
    code = (
        "import subprocess, sys, time\n"
        f"subprocess.Popen([sys.executable, '-c', {child!r}])\n"
        "time.sleep(30)\n"
    )
    _, kind, _ = _run_one_test(
        code, _stdin("", ""), None, _cfg(timeout_per_test_seconds=1.0)
    )
    assert kind == "timeout"
    time.sleep(3.5)
    assert not marker.exists()


def test_endless_output_is_cut_off_as_an_error():
    code = "import sys\nwhile True:\n    sys.stdout.write('x' * 65536)\n"
    started = time.monotonic()
    passed, kind, feedback = _run_one_test(code, _stdin("", "1"), None, _cfg())
    assert (passed, kind) == (False, "error")
    assert feedback.startswith("Runtime Error\n")
    # Stopped by the output cap, well before the 4 s timeout.
    assert time.monotonic() - started < 3.0


def test_memory_limit_surfaces_as_memory_error():
    code = "data = bytearray(2 * 1024**3)\nprint(1)"
    passed, kind, feedback = _run_one_test(
        code, _stdin("", "1"), None, _cfg(memory_limit_mb=1024)
    )
    assert (passed, kind) == (False, "error")
    assert "MemoryError" in feedback


def test_typing_names_of_the_shown_signature_need_no_import():
    code = "def f(nums: List[int]) -> int:\n    return sum(nums)"
    passed, kind, feedback = _run_one_test(
        code, _functional("[1, 2, 3]", "6"), "f", _cfg()
    )
    assert (passed, kind, feedback) == (True, "", "")


def test_stdin_solution_can_use_the_prelude_modules():
    code = "d = deque([int(input())])\nprint(math.gcd(d[0], 12))"
    assert _run_one_test(code, _stdin("18\n", "6\n"), None, _cfg())[0] is True


def test_prelude_keeps_the_builtin_three_argument_pow():
    # `from math import *` shadows pow; the prelude restores the built-in.
    code = "print(pow(2, 10, 1000))"
    assert _run_one_test(code, _stdin("", "24\n"), None, _cfg())[0] is True


# ── feedback text ────────────────────────────────────────────────────────────


def test_truncate_input_caps_a_long_single_line_by_chars():
    huge = "[" + ",".join(str(i) for i in range(2000)) + "]"
    out = _truncate_input_for_feedback(huge, max_lines=40, max_chars=800)
    assert len(out) <= 800 + 50
    assert "more chars)" in out


def test_truncate_input_caps_many_lines_by_lines():
    vertical = "\n".join(str(i) for i in range(100))
    out = _truncate_input_for_feedback(vertical, max_lines=8, max_chars=10000)
    assert "more lines)" in out
    assert out.count("\n") <= 8 + 1


def test_huge_input_keeps_output_and_expected_visible():
    big_input = "[" + ",".join(str(i) for i in range(1000)) + "]\n"
    _, _, feedback = _run_one_test(
        "data = input().split()\nprint(0)", _stdin(big_input, "42"), None, _cfg()
    )
    assert "\nOutput\n0\nExpected\n42" in feedback
    assert len(feedback) < 600


# ── grading a response: reward, feedback selection, early exit ───────────────

_DOUBLE_TESTS = [_stdin("1\n", "2\n"), _stdin("5\n", "10\n"), _stdin("0\n", "0\n")]


def test_grade_all_tests_pass():
    assert _grade("print(int(input()) * 2)", _DOUBLE_TESTS) == (
        1.0,
        "All 3 tests passed.",
    )


def test_grade_no_fence_is_incorrect_format():
    meta = {"tests": _DOUBLE_TESTS}
    assert grade_batch(["The answer is doubling."], [meta], _cfg()) == [
        (0.0, INCORRECT_FORMAT_FEEDBACK)
    ]


def test_grade_partial_pass_scores_zero():
    reward, _ = _grade("n = int(input())\nprint(n * 2 if n else 1)", _DOUBLE_TESTS)
    assert reward == 0.0


def test_grade_wrong_answers_shortest_first_and_capped():
    tests = [
        _stdin("100000\n", "200000\n"),
        _stdin("1\n", "2\n"),
        _stdin("22\n", "44\n"),
    ]
    _, feedback = _grade("print(int(input()) + 100)", tests)
    assert feedback.count("Wrong Answer") == 2
    assert "Input\n1\n" in feedback.split("\n\n")[0]


def test_grade_error_replaces_earlier_wrong_answers():
    # Wrong on the first test, crashes on the second: the feedback is the one
    # error block.
    tests = [_stdin("2\n", "9\n"), _stdin("0\n", "9\n"), _stdin("3\n", "9\n")]
    _, feedback = _grade("print(1 // int(input()))", tests)
    assert feedback.count("Runtime Error") == 1
    assert "Wrong Answer" not in feedback


def _count_runs(tmp_path, tests, split, body):
    """Grade a solution that logs each run; return (feedback, number of runs)."""
    log = tmp_path / "runs"
    code = f"open({str(log)!r}, 'a').write('x')\n{body}"
    _, feedback = _grade(code, tests, split=split, timeout_per_test_seconds=1.0)
    return feedback, len(log.read_text())


def test_grade_validation_stops_at_the_first_failure(tmp_path):
    tests = [_stdin(str(i), "-1") for i in range(6)]
    feedback, runs = _count_runs(tmp_path, tests, "validation", "print(input())")
    assert runs == 1
    assert feedback.count("Wrong Answer") == 1


def test_grade_train_runs_all_tests_for_wrong_answers(tmp_path):
    tests = [_stdin(str(i), "-1") for i in range(6)]
    _, runs = _count_runs(tmp_path, tests, "train", "print(input())")
    assert runs == 6


@pytest.mark.parametrize(
    ("body", "kind"),
    [("raise ValueError('x')", "Runtime Error"), ("while True: pass", "Time Limit")],
)
def test_grade_train_stops_after_an_error_or_a_timeout(tmp_path, body, kind):
    tests = [_stdin(str(i), "-1") for i in range(4)]
    feedback, runs = _count_runs(tmp_path, tests, "train", body)
    assert runs == 1
    assert kind in feedback


def test_grade_feedback_is_capped():
    tests = [_stdin("1", "x" * 500), _stdin("2", "y" * 500)]
    _, feedback = _grade("print(0)", tests, max_feedback_chars=100)
    assert feedback.endswith("\n...[truncated]")
    assert len(feedback) == 100 + len("\n...[truncated]")


# ── config ───────────────────────────────────────────────────────────────────


def test_config_rejects_unknown_keys():
    with pytest.raises(ValidationError):
        LiveCodeBenchEnvConfig(num_workers=1, timeout_per_test=2.0)


def test_config_defaults_match_the_recipe_configs():
    import yaml

    repo = os.path.join(os.path.dirname(__file__), "..", "..", "..")
    for name in ("sdpo_livecodebench_8B.yaml", "grpo_livecodebench_8B.yaml"):
        with open(os.path.join(repo, "research", "sdpo", "configs", name)) as f:
            env_cfg = yaml.safe_load(f)["env"]["livecodebench"]
        validated = LiveCodeBenchEnvConfig.model_validate(env_cfg)
        assert validated == LiveCodeBenchEnvConfig(num_workers=env_cfg["num_workers"])
