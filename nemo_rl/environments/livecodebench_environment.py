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
"""Environment that scores Python solutions against LiveCodeBench unit tests.

Each response is graded on its longest fenced code block. Every test runs in
its own subprocess with a wall-clock timeout, a memory limit and a cap on the
size of its output. The reward is 1 when all tests pass and 0 otherwise. The
environment also returns textual feedback: one runtime-error block, one
time-limit block, or the shortest wrong-answer blocks.

The subprocess is not a security sandbox: generated code runs with the
permissions of the grading worker.
"""

from __future__ import annotations

import json
import os
import re
import signal
import subprocess
import sys
import tempfile
from typing import Any, NotRequired, TypedDict

import ray
import torch
from pydantic import BaseModel

from nemo_rl.data.interfaces import LLMMessageLogType
from nemo_rl.distributed.batched_data_dict import BatchedDataDict
from nemo_rl.distributed.virtual_cluster import PY_EXECUTABLES
from nemo_rl.environments.interfaces import EnvironmentInterface, EnvironmentReturn
from nemo_rl.environments.utils import chunk_list_to_workers


class LiveCodeBenchEnvConfig(BaseModel, extra="forbid"):
    num_workers: int
    # Wall-clock limit of one test, including interpreter start-up.
    timeout_per_test_seconds: float = 6.0
    # Address-space limit of the process that runs one test. Importing numpy
    # alone needs more than 1 GB of address space.
    memory_limit_mb: int = 4096
    # Total length of the feedback text of one response.
    max_feedback_chars: int = 2000
    # Number of wrong-answer blocks in the feedback (shortest first).
    max_failed_tests_in_feedback: int = 2
    # Caps on a test input quoted in the feedback, so that one large input
    # cannot push the Output and Expected parts out of the feedback.
    max_input_chars_per_test: int = 250
    max_input_lines_per_test: int = 8


class LiveCodeBenchEnvMetadata(TypedDict):
    tests: list[dict[str, str]]
    # "train" | "validation". Validation needs no feedback, so grading stops
    # at the first failed test there.
    split: NotRequired[str]
    starter_code: NotRequired[str]
    function_name: NotRequired[str]
    platform: NotRequired[str]
    question_id: NotRequired[str]
    environment_output: NotRequired[str]


INCORRECT_FORMAT_FEEDBACK = (
    "Incorrect Format: Put your code inside a ```python ... ``` block."
)

# A fence opens with an optional language tag. The tag must end its line, or
# be a Python tag followed by a space, so that code on the opening line
# ("```print(1)```") is not mistaken for a tag.
_FENCE_RE = re.compile(
    r"```(?:[a-zA-Z0-9_+\-]*[ \t]*\n|(?:python3?|py)[ \t]+)?(.*?)```",
    re.DOTALL | re.IGNORECASE,
)

# File name the solution is compiled under; it appears in its tracebacks.
_SOLUTION_FILENAME = "Solution.py"
_FRAME_RE = re.compile(
    rf'File\s+"{re.escape(_SOLUTION_FILENAME)}",\s+line\s+(\d+),\s+in\s+(\S+)'
)

# Cap on each file the solution writes (stdout, stderr), enforced by the OS.
_MAX_OUTPUT_BYTES = 16 * 1024 * 1024

# Numeric libraries otherwise start one thread per core in every test process.
_SINGLE_THREAD_ENV = {
    "OMP_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
}

# Runs one test inside the subprocess: applies the resource limits, then
# executes the solution. For function problems it calls the entry point and
# writes what it returned to a result file; the expected value never enters
# this process, and the parent does the comparison.
_RUNNER = r"""
import json, resource, sys, traceback

mode, solution_path, memory_bytes, output_bytes = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
resource.setrlimit(resource.RLIMIT_AS, (memory_bytes, memory_bytes))
resource.setrlimit(resource.RLIMIT_FSIZE, (output_bytes, output_bytes))
with open(solution_path) as f:
    code = compile(f.read(), "Solution.py", "exec")
namespace = {"__name__": "__main__"}
# The prelude of the official LiveCodeBench harness (import_string in
# lcb_runner/evaluation/testing_util.py), unchanged. A solution that copies
# the shown `List[int]` signature without importing typing is then not a
# NameError. `from builtins import *` restores the built-in names that the
# star imports before it shadow (math.pow).
PRELUDE = '''\
from string import *
from re import *
from datetime import *
from collections import *
from heapq import *
from bisect import *
from copy import *
from math import *
from random import *
from statistics import *
from itertools import *
from functools import *
from operator import *
from io import *
from sys import *
from json import *
from builtins import *
from typing import *
import string
import re
import datetime
import collections
import heapq
import bisect
import copy
import math
import random
import statistics
import itertools
import functools
import operator
import io
import sys
import json
sys.setrecursionlimit(50000)
'''
exec(PRELUDE, namespace)

if mode == "stdin":
    exec(code, namespace)
    sys.exit(0)

function_name, result_path = sys.argv[5], sys.argv[6]


def to_jsonable(value):
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, (list, tuple)):
        return [to_jsonable(v) for v in value]
    if isinstance(value, dict):
        return {str(k): to_jsonable(v) for k, v in value.items()}
    raise TypeError(type(value).__name__)


# One JSON value per input line is one argument.
args = [json.loads(line) for line in sys.stdin.read().splitlines() if line.strip()]
try:
    exec(code, namespace)
    if "Solution" in namespace:
        target = getattr(namespace["Solution"](), function_name)
    else:
        target = namespace[function_name]
    returned = target(*args)
    try:
        result = {"status": "returned", "value": to_jsonable(returned)}
    except TypeError:
        result = {"status": "unsupported", "repr": repr(returned)[:1000]}
except SystemExit:
    result = {"status": "raised", "traceback": "SystemExit: the solution exited before returning"}
except BaseException:
    result = {"status": "raised", "traceback": traceback.format_exc()}
with open(result_path, "w") as f:
    json.dump(result, f)
"""


def extract_python_code(response: str) -> str | None:
    """Return the longest fenced code block of a model response.

    Taking the longest block keeps a short usage example after the solution
    from being graded instead of it. Returns None when the response has no
    fenced block; the caller grades that as a format failure and runs nothing.
    """
    matches = _FENCE_RE.findall(response)
    if not matches:
        return None
    return max(matches, key=len).strip()


def _truncate_input_for_feedback(text: str, max_lines: int, max_chars: int) -> str:
    """Shorten a test input by lines, then by characters.

    The line cap handles many-line inputs; the character cap handles a single
    very long line, on which the line cap has no effect.
    """
    text = (text or "").rstrip()
    lines = text.splitlines()
    if len(lines) > max_lines:
        head = "\n".join(lines[:max_lines])
        text = f"{head}\n... ({len(lines) - max_lines} more lines)"
    if len(text) > max_chars:
        text = f"{text[:max_chars]}\n... ({len(text) - max_chars} more chars)"
    return text


def _parse_traceback(stderr: str) -> tuple[str, list[str]]:
    """Split a Python traceback into its exception line and solution frames.

    Returns:
        exception_line: e.g. "ZeroDivisionError: division by zero"
        frames: frames inside the solution only, e.g.
            ["Line 9 in <module> (Solution.py)", "Line 4 in solve (Solution.py)"]
    """
    lines = (stderr or "").strip().splitlines()
    frames = [
        f"Line {m.group(1)} in {m.group(2)} ({_SOLUTION_FILENAME})"
        for m in map(_FRAME_RE.search, lines)
        if m
    ]
    exc_line = ""
    for line in reversed(lines):
        if (
            line
            and not line.startswith(" ")
            and not line.lstrip().startswith(("File ", "Traceback ", '"'))
        ):
            exc_line = line.strip()
            break
    if not exc_line:
        exc_line = lines[-1].strip() if lines else "UnknownError:"
    if ":" not in exc_line:
        exc_line += ":"
    return exc_line, frames


def _format_wrong_answer(
    test_index: int, shown_input: str, actual: str, expected: str
) -> str:
    return (
        f"Test Case {test_index}: Wrong Answer\n"
        f"Input\n{shown_input}\n"
        f"Output\n{(actual or '').rstrip() or '<empty>'}\n"
        f"Expected\n{(expected or '').rstrip()}"
    )


def _format_runtime_error(stderr: str, shown_input: str) -> str:
    exc_line, frames = _parse_traceback(stderr)
    return "\n".join(
        ["Runtime Error", exc_line, *frames, "Last Executed Input", shown_input]
    )


def _format_timeout(test_index: int, shown_input: str, timeout: float) -> str:
    return (
        f"Test Case {test_index}: Time Limit Exceeded\n"
        f"Input\n{shown_input}\n"
        f"Timeout: {timeout:.1f}s"
    )


def _outputs_match(expected: str, actual: str) -> bool:
    """Compare program outputs token by token, ignoring all whitespace layout."""
    return (expected or "").split() == (actual or "").split()


def _run_in_subprocess(
    argv: list[str], stdin_path: str, workdir: str, timeout: float
) -> tuple[bool, int | None, str, str]:
    """Run ``argv`` with file-backed stdio and kill its whole process group.

    Output goes to files of bounded size instead of pipes, so a solution that
    prints without end cannot fill the grader's memory.

    Returns:
        (timed_out, returncode, stdout, stderr)
    """
    stdout_path = os.path.join(workdir, "stdout.txt")
    stderr_path = os.path.join(workdir, "stderr.txt")
    with (
        open(stdin_path, "rb") as stdin,
        open(stdout_path, "wb") as stdout,
        open(stderr_path, "wb") as stderr,
    ):
        proc = subprocess.Popen(
            argv,
            stdin=stdin,
            stdout=stdout,
            stderr=stderr,
            cwd=workdir,
            env={**os.environ, **_SINGLE_THREAD_ENV},
            start_new_session=True,
        )
        try:
            returncode: int | None = proc.wait(timeout=timeout)
            timed_out = False
        except subprocess.TimeoutExpired:
            returncode, timed_out = None, True
        finally:
            # Also ends processes the solution started and left behind.
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            proc.wait()

    def read(path: str) -> str:
        with open(path, "rb") as f:
            return f.read(_MAX_OUTPUT_BYTES).decode("utf-8", errors="replace")

    return timed_out, returncode, read(stdout_path), read(stderr_path)


def _run_one_test(
    code: str,
    test: dict[str, str],
    function_name: str | None,
    cfg: LiveCodeBenchEnvConfig,
    test_index: int = 1,
) -> tuple[bool, str, str]:
    """Run a single test against the candidate code.

    Returns:
        (passed, kind, feedback_block) with kind in {"", "error", "timeout",
        "wrong"}; kind and feedback_block are "" when the test passes.
    """
    testtype = (
        test.get("testtype")
        or test.get("type")
        or ("functional" if function_name else "stdin")
    )
    functional = testtype == "functional" and bool(function_name)
    test_input = test.get("input", "")
    test_output = test.get("output", "")
    shown_input = _truncate_input_for_feedback(
        test_input, cfg.max_input_lines_per_test, cfg.max_input_chars_per_test
    )
    timeout = cfg.timeout_per_test_seconds

    with tempfile.TemporaryDirectory() as tmp:
        solution_path = os.path.join(tmp, "solution.py")
        runner_path = os.path.join(tmp, "runner.py")
        stdin_path = os.path.join(tmp, "stdin.txt")
        result_path = os.path.join(tmp, "result.json")
        for path, text in (
            (solution_path, code),
            (runner_path, _RUNNER),
            (stdin_path, test_input),
        ):
            with open(path, "w") as f:
                f.write(text)

        argv = [
            sys.executable,
            runner_path,
            "functional" if functional else "stdin",
            solution_path,
            str(cfg.memory_limit_mb * 1024 * 1024),
            str(_MAX_OUTPUT_BYTES),
        ]
        if functional:
            argv += [str(function_name), result_path]
        timed_out, returncode, stdout, stderr = _run_in_subprocess(
            argv, stdin_path, tmp, timeout
        )
        result: dict[str, Any] | None = None
        if functional and not timed_out:
            try:
                with open(result_path) as f:
                    result = json.load(f)
            except (OSError, ValueError):
                result = None

    if timed_out:
        return False, "timeout", _format_timeout(test_index, shown_input, timeout)

    if returncode == -signal.SIGXFSZ:
        stderr = (
            "OutputLimitExceeded: the solution wrote more than "
            f"{_MAX_OUTPUT_BYTES // (1024 * 1024)} MB"
        )
    if not functional:
        if returncode != 0:
            return False, "error", _format_runtime_error(stderr, shown_input)
        if _outputs_match(test_output, stdout):
            return True, "", ""
        return (
            False,
            "wrong",
            _format_wrong_answer(test_index, shown_input, stdout, test_output),
        )

    if not isinstance(result, dict) or result.get("status") == "raised":
        # No result at all means the process died, e.g. on the memory limit.
        trace = result["traceback"] if isinstance(result, dict) else stderr
        return False, "error", _format_runtime_error(trace, shown_input)

    expected = json.loads(test_output)
    if result.get("status") == "returned":
        # The value went through JSON, so a returned tuple equals a list.
        if result["value"] == expected:
            return True, "", ""
        actual_text = json.dumps(result["value"])
    else:
        # A value JSON cannot represent (a set, an object) is a wrong answer.
        actual_text = str(result.get("repr"))
    return (
        False,
        "wrong",
        _format_wrong_answer(
            test_index, shown_input, actual_text, json.dumps(expected)
        ),
    )


def _grade_response(
    response: str, meta: LiveCodeBenchEnvMetadata, cfg: LiveCodeBenchEnvConfig
) -> tuple[float, str]:
    code = extract_python_code(response)
    if code is None:
        return 0.0, INCORRECT_FORMAT_FEEDBACK
    tests = meta.get("tests", [])
    if not tests:
        return 0.0, "no tests available"

    function_name = meta.get("function_name") or None
    needs_feedback = meta.get("split", "train") == "train"
    failures: list[tuple[str, str]] = []  # (kind, block)
    for i, test in enumerate(tests):
        passed, kind, block = _run_one_test(
            code, test, function_name, cfg, test_index=i + 1
        )
        if passed:
            continue
        failures.append((kind, block))
        # The reward is already 0. Further tests can only change the feedback,
        # and not after an error (it is the whole feedback) or a timeout
        # (every later test would cost the full time limit again).
        if not needs_feedback or kind in ("error", "timeout"):
            break

    if not failures:
        return 1.0, f"All {len(tests)} tests passed."

    # One error block, else one time-limit block, else the shortest
    # wrong-answer blocks: short, prioritized feedback keeps the signal visible.
    blocks = [block for kind, block in failures if kind == "error"][:1]
    if not blocks:
        blocks = [block for kind, block in failures if kind == "timeout"][:1]
    if not blocks:
        blocks = sorted((block for _, block in failures), key=len)[
            : cfg.max_failed_tests_in_feedback
        ]
    feedback = "\n\n".join(blocks)
    if len(feedback) > cfg.max_feedback_chars:
        feedback = feedback[: cfg.max_feedback_chars] + "\n...[truncated]"
    return 0.0, feedback


def grade_batch(
    responses: list[str],
    metadata: list[LiveCodeBenchEnvMetadata],
    cfg: LiveCodeBenchEnvConfig,
) -> list[tuple[float, str]]:
    """Grade responses; returns one (reward, feedback) pair per response."""
    return [
        _grade_response(response, meta, cfg)
        for response, meta in zip(responses, metadata)
    ]


@ray.remote  # pragma: no cover
class LiveCodeBenchWorker:
    """Worker that scores rollouts against LiveCodeBench tests in subprocesses."""

    def grade(
        self,
        responses: list[str],
        metadata: list[LiveCodeBenchEnvMetadata],
        cfg: LiveCodeBenchEnvConfig,
    ) -> list[tuple[float, str]]:
        return grade_batch(responses, metadata, cfg)


@ray.remote(max_restarts=-1, max_task_retries=-1)  # pragma: no cover
class LiveCodeBenchEnvironment(EnvironmentInterface[LiveCodeBenchEnvMetadata]):
    """Run candidate code against LiveCodeBench unit tests."""

    def __init__(self, cfg: LiveCodeBenchEnvConfig | dict[str, Any]):
        # MasterConfig.env is a plain dict, so validate where it is consumed.
        self.cfg = LiveCodeBenchEnvConfig.model_validate(cfg)
        self.num_workers = self.cfg.num_workers
        self.workers = [
            LiveCodeBenchWorker.options(
                runtime_env={"py_executable": PY_EXECUTABLES.SYSTEM}
            ).remote()
            for _ in range(self.num_workers)
        ]

    def step(
        self,
        message_log_batch: list[LLMMessageLogType],
        metadata: list[LiveCodeBenchEnvMetadata],
        return_extracted_answer: bool = False,
    ) -> EnvironmentReturn[LiveCodeBenchEnvMetadata]:
        responses = [
            "".join(
                str(turn["content"])
                for turn in conversation
                if turn["role"] == "assistant"
            )
            for conversation in message_log_batch
        ]

        chunked_responses = chunk_list_to_workers(responses, self.num_workers)
        chunked_metadata = chunk_list_to_workers(list(metadata), self.num_workers)
        futures = [
            self.workers[i].grade.remote(resp_chunk, meta_chunk, self.cfg)
            for i, (resp_chunk, meta_chunk) in enumerate(
                zip(chunked_responses, chunked_metadata)
            )
        ]
        graded = [pair for chunk in ray.get(futures) for pair in chunk]
        feedbacks = [feedback for _, feedback in graded]

        rewards = torch.tensor([reward for reward, _ in graded], dtype=torch.float32)
        new_metadata: list[LiveCodeBenchEnvMetadata] = [
            {**meta, "environment_output": feedback}  # type: ignore[typeddict-item]
            for meta, feedback in zip(metadata, feedbacks)
        ]
        return EnvironmentReturn(
            observations=[
                {"role": "environment", "content": feedback} for feedback in feedbacks
            ],
            metadata=new_metadata,
            next_stop_strings=[None] * len(message_log_batch),
            rewards=rewards,
            terminateds=torch.ones_like(rewards, dtype=torch.bool),
            answers=None,
        )

    def shutdown(self) -> None:
        for worker in self.workers:
            ray.kill(worker)

    def global_post_process_and_metrics(
        self, batch: BatchedDataDict[Any]
    ) -> tuple[BatchedDataDict[Any], dict[str, float | int]]:
        rewards = (
            batch["rewards"] if batch["rewards"].ndim == 1 else batch["rewards"][:, 0]
        )
        rewards = rewards * batch["is_end"]
        metrics = {
            "accuracy": rewards.mean().item(),
            "fraction_of_samples_properly_ended": batch["is_end"].float().mean().item(),
            "num_problems_in_batch": batch["is_end"].shape[0],
            "generation_lengths": batch["generation_lengths"].float().mean().item(),
            "prompt_lengths": batch["prompt_lengths"].float().mean().item(),
        }
        return batch, metrics
