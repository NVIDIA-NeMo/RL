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

import importlib.util
import json
import sys
from pathlib import Path
from unittest.mock import Mock

import pytest

_spec = importlib.util.spec_from_file_location(
    "check_self_review",
    Path(__file__).resolve().parents[2] / ".github/scripts/check_self_review.py",
)
check_self_review = importlib.util.module_from_spec(_spec)
# Its dataclasses resolve string annotations through sys.modules.
sys.modules[_spec.name] = check_self_review
_spec.loader.exec_module(check_self_review)

PR = {"number": 7, "head": {"sha": "a" * 40}, "user": {"login": "author"}}


def test_dispatch_reads_the_pr_from_the_api() -> None:
    gh = Mock()
    gh.call.return_value = PR
    env = {"GITHUB_EVENT_NAME": "workflow_dispatch", "PR_NUMBER": "7"}
    assert check_self_review.load_pr(gh, env) == PR
    gh.call.assert_called_once_with("GET", "/pulls/7")


@pytest.mark.parametrize(
    "event_name", ["pull_request_review", "pull_request_review_comment"]
)
def test_review_events_read_the_pr_from_the_payload(
    tmp_path: Path, event_name: str
) -> None:
    event = tmp_path / "event.json"
    event.write_text(json.dumps({"pull_request": PR}))
    gh = Mock()
    env = {"GITHUB_EVENT_NAME": event_name, "GITHUB_EVENT_PATH": str(event)}
    assert check_self_review.load_pr(gh, env) == PR
    gh.call.assert_not_called()


@pytest.mark.parametrize("number", ["", "0", "7;id", "1" * 19])
def test_dispatch_rejects_a_bad_pr_number_without_echo(number: str) -> None:
    gh = Mock()
    env = {"GITHUB_EVENT_NAME": "workflow_dispatch", "PR_NUMBER": number}
    with pytest.raises(ValueError) as raised:
        check_self_review.load_pr(gh, env)
    assert not number or number not in str(raised.value)
    gh.call.assert_not_called()
