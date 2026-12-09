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
from urllib.error import HTTPError

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location(
    "check_self_review", REPO_ROOT / ".github/scripts/check_self_review.py"
)
check = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = check
_spec.loader.exec_module(check)


@pytest.fixture
def run_check(monkeypatch, tmp_path):
    event_path = tmp_path / "event.json"
    monkeypatch.chdir(REPO_ROOT)
    monkeypatch.setenv("REPO", "example/project")
    monkeypatch.setenv("GITHUB_TOKEN", "test-token")
    monkeypatch.setenv("GITHUB_EVENT_PATH", str(event_path))
    monkeypatch.setenv("GITHUB_RUN_ID", "123")
    monkeypatch.setenv("GITHUB_SERVER_URL", "https://github.com")

    github = Mock(spec=check.GitHub)
    github.repo = "example/project"
    github.pages.return_value = []
    github.threads.return_value = []
    monkeypatch.setattr(check, "GitHub", lambda *_: github)

    def run(event_name, head_repo_id):
        monkeypatch.setenv("GITHUB_EVENT_NAME", event_name)
        event_path.write_text(
            json.dumps(
                {
                    "pull_request": {
                        "number": 17,
                        "user": {"login": "author"},
                        "base": {"sha": "base-sha", "repo": {"id": 1}},
                        "head": {
                            "sha": "head-sha",
                            "repo": None
                            if head_repo_id is None
                            else {"id": head_repo_id},
                        },
                    }
                }
            )
        )
        return check.main()

    return run, github


@pytest.mark.parametrize(
    ("event_name", "head_repo_id"),
    [
        ("pull_request_review", 2),
        ("pull_request_review_comment", 2),
        ("pull_request_review", None),
    ],
)
def test_fork_review_event_does_not_write_status(
    run_check, capsys, event_name, head_repo_id
):
    run, github = run_check
    assert run(event_name, head_repo_id) == 0
    github.call.assert_not_called()
    github.threads.assert_called_once_with(17)
    assert "read-only token" in capsys.readouterr().out


@pytest.mark.parametrize(
    ("event_name", "head_repo_id"),
    [
        ("pull_request_target", 2),
        ("pull_request_review", 1),
        ("pull_request_review_comment", 1),
    ],
)
def test_writable_event_still_posts_the_actual_status(
    run_check, event_name, head_repo_id
):
    run, github = run_check
    assert run(event_name, head_repo_id) == 0
    github.call.assert_called_once()
    method, path, payload = github.call.call_args.args
    assert (method, path) == ("POST", "/statuses/head-sha")
    assert payload["context"] == "Self-review"
    assert payload["state"] == "failure"
    assert payload["description"].startswith("No self-review")
    assert (
        payload["target_url"] == "https://github.com/example/project/actions/runs/123"
    )


def test_fork_review_still_checks_required_skill_revision_bump(run_check, capsys):
    run, github = run_check
    github.pages.side_effect = [[], [{"filename": f"{check.SKILL_DIR}SKILL.md"}]]
    github.call.side_effect = ["3", "3"]

    assert run("pull_request_review", 2) == 1
    assert [call.args[0] for call in github.call.call_args_list] == ["GET", "GET"]
    assert "set it to 4 (base is 3)" in capsys.readouterr().out


def test_writable_event_does_not_hide_unexpected_api_error(run_check):
    run, github = run_check
    github.call.side_effect = HTTPError(
        "https://api.github.com", 403, "Forbidden", {}, None
    )

    with pytest.raises(HTTPError, match="403"):
        run("pull_request_target", 2)
