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

PR = {
    "number": 7,
    "head": {"sha": "a" * 40},
    "base": {"sha": "b" * 40},
    "user": {"login": "author"},
}
POLICY = {
    "allowed_models": {"claude-code": ["claude-opus-5-5"]},
    "effort_order": {"claude-code": ["low", "medium", "high"]},
    "min_effort": "medium",
    "max_revision_lag": 3,
}
SELF_REVIEW = {
    "id": 11,
    "user": {"login": "author"},
    "body": "Two findings, both fixed.\n\n`nemo-rl-review: kind=self harness=claude-code/2.1.330 "
    "model=claude-opus-5-5 effort=high review-pr-team=v0.7.0 reviewed=aaaaaaa`",
    "submitted_at": "2026-12-19T08:00:00Z",
}
RESOLVED_THREADS = {
    "data": {
        "repository": {
            "pullRequest": {
                "reviewThreads": {
                    "pageInfo": {"hasNextPage": False, "endCursor": None},
                    "nodes": [
                        {
                            "isResolved": True,
                            "comments": {
                                "totalCount": 2,
                                "nodes": [{"pullRequestReview": {"databaseId": 11}}],
                            },
                        }
                    ],
                }
            }
        }
    }
}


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


class FakeGitHub(check_self_review.GitHub):
    """The real client with its HTTP call answered from canned API responses."""

    def __init__(self, responses: dict[tuple[str, str], object]):
        """Answer each (method, url) from responses and record every call.

        Args:
            responses: The API response for each (method, url) the check may call.
        """
        super().__init__("NVIDIA-NeMo/RL", "token")
        self.responses = responses
        self.calls: list[tuple[str, str, dict | None]] = []

    def call(self, method: str, url: str, body: dict | None = None, raw: bool = False):
        """Record the call and return its canned response; an unexpected call raises KeyError."""
        self.calls.append((method, url, body))
        return self.responses[(method, url)]


def api_responses(changed_files: list[str], head_revision: str) -> dict:
    """GitHub API answers for PR 7: an accepted self-review whose one thread is resolved.

    Args:
        changed_files: The files the PR changes.
        head_revision: The skill REVISION file at the PR head.

    Returns:
        The response for each (method, url) the check calls.
    """
    revision = f"/contents/{check_self_review.SKILL_DIR}REVISION?ref="
    return {
        ("GET", "/pulls/7"): PR,
        ("GET", "/pulls/7/files?per_page=100&page=1"): [
            {"filename": name} for name in changed_files
        ],
        ("GET", revision + PR["base"]["sha"]): "0.7.0\n",
        ("GET", revision + PR["head"]["sha"]): head_revision,
        ("GET", "/pulls/7/reviews?per_page=100&page=1"): [SELF_REVIEW],
        ("POST", "https://api.github.com/graphql"): RESOLVED_THREADS,
        ("POST", f"/statuses/{PR['head']['sha']}"): {},
    }


def posted_statuses(gh: FakeGitHub) -> list[tuple[str, dict]]:
    """The (url, body) of every commit status the check posted."""
    return [(url, body) for _, url, body in gh.calls if url.startswith("/statuses/")]


@pytest.fixture
def dispatch_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """A workflow_dispatch run for PR 7 on a default-branch checkout, with no event payload.

    Returns:
        A function that runs the check against the given API responses and returns
        (exit code, the fake GitHub client).
    """
    skill = tmp_path / check_self_review.SKILL_DIR
    skill.mkdir(parents=True)
    (skill / "self-review-policy.json").write_text(json.dumps(POLICY))
    (skill / "REVISION").write_text("0.7.0\n")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("GITHUB_EVENT_NAME", "workflow_dispatch")
    monkeypatch.setenv("PR_NUMBER", "7")
    monkeypatch.setenv("REPO", "NVIDIA-NeMo/RL")
    monkeypatch.setenv("GITHUB_TOKEN", "token")
    monkeypatch.setenv("GITHUB_SHA", "d" * 40)
    monkeypatch.delenv("GITHUB_EVENT_PATH", raising=False)

    def run(responses: dict) -> tuple[int, FakeGitHub]:
        gh = FakeGitHub(responses)
        monkeypatch.setattr(check_self_review, "GitHub", lambda repo, token: gh)
        return check_self_review.main(), gh

    return run


def test_dispatch_posts_failure_on_the_api_head_for_a_missing_revision_bump(
    dispatch_run, capsys: pytest.CaptureFixture[str]
) -> None:
    exit_code, gh = dispatch_run(
        api_responses(["skills/review-pr-team/SKILL.md"], head_revision="0.7.0\n")
    )
    assert exit_code == 1
    statuses = posted_statuses(gh)
    assert [url for url, _ in statuses] == [f"/statuses/{PR['head']['sha']}"]
    status = statuses[0][1]
    assert status["context"] == "Self-review"
    assert status["state"] == "failure"
    assert status["description"].startswith(
        "This PR changes skills/review-pr-team/ but skills/review-pr-team/REVISION is 0.7.0"
    )
    assert len(status["description"]) <= 140
    assert "::error title=review-pr-team REVISION::" in capsys.readouterr().out


def test_dispatch_posts_the_self_review_result_when_the_revision_is_bumped(
    dispatch_run,
) -> None:
    exit_code, gh = dispatch_run(
        api_responses(
            ["skills/review-pr-team/SKILL.md", "skills/review-pr-team/REVISION"],
            head_revision="0.7.1\n",
        )
    )
    assert exit_code == 0
    statuses = posted_statuses(gh)
    assert [url for url, _ in statuses] == [f"/statuses/{PR['head']['sha']}"]
    status = statuses[0][1]
    assert (status["state"], status["description"]) == (
        "success",
        "Resolved (1 threads)",
    )
