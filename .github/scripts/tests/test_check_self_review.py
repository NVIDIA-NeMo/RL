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
"""Exercise the read-only PR run and the default-branch status publisher."""

import json
import os
import sys
import unittest
import urllib.error
from pathlib import Path
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import check_self_review as check  # noqa: E402

HEAD = "a" * 40
REPO = "NVIDIA-NeMo/RL"


def http_error(code: int) -> urllib.error.HTTPError:
    return urllib.error.HTTPError("https://api.github.com", code, "error", {}, None)


class SelfReviewTests(unittest.TestCase):
    def setUp(self) -> None:
        self.gh = Mock(spec=check.GitHub, repo=REPO)
        self.gh.open_prs.return_value = [42]
        self.pr = {
            "number": 42,
            "state": "open",
            "head": {"sha": HEAD, "repo": {"full_name": "author/RL"}},
            "user": {"login": "author"},
        }
        self.gh.call.return_value = self.pr
        self.gh.pages.return_value = []
        self.gh.threads.return_value = []
        self.enterContext(patch("builtins.print"))
        self.enterContext(patch.dict(os.environ, MEMBERS_TOKEN="members"))
        self.lookup = self.enterContext(
            patch.object(check.GitHub, "call", autospec=True)
        )
        self.lookup.return_value = {"state": "active"}

    def status(self) -> dict:
        check.publish(self.gh, HEAD)
        method, path, body = self.gh.call.call_args.args
        self.assertEqual(
            (method, path, body["context"]),
            ("POST", f"/statuses/{HEAD}", "Self-review"),
        )
        return body

    def test_member_needs_review_regardless_of_fork(self) -> None:
        for repo in ("author/RL", REPO):
            with self.subTest(repo=repo):
                self.pr["head"]["repo"]["full_name"] = repo
                self.assertEqual(self.status()["state"], "failure")
                client, method, url = self.lookup.call_args.args
                self.assertEqual(client.token, "members")
                self.assertEqual(
                    (method, url),
                    (
                        "GET",
                        "https://api.github.com/orgs/NVIDIA-NeMo/memberships/author",
                    ),
                )

    def test_external_passes_without_reading_reviews(self) -> None:
        self.lookup.side_effect = [http_error(404), {"state": "pending"}]
        for repo in ("author/RL", REPO):
            with self.subTest(repo=repo):
                self.pr["head"]["repo"]["full_name"] = repo
                self.assertEqual(self.status()["state"], "success")
        self.gh.pages.assert_not_called()
        self.gh.threads.assert_not_called()

    def test_member_must_answer_and_resolve_threads(self) -> None:
        self.gh.pages.return_value = [
            {
                "id": 7,
                "user": self.pr["user"],
                "body": "nemo-rl-review: kind=self harness=codex model=test effort=high review-pr-team=v1.0.0",
            }
        ]
        policy = {
            "allowed_models": {"codex": ["test"]},
            "effort_order": {"codex": ["high"]},
            "min_effort": "high",
            "max_revision_lag": 0,
        }
        with (
            patch.object(
                Path, "read_text", side_effect=[json.dumps(policy), "1.0.0"] * 2
            ),
            patch.object(Path, "exists", return_value=True),
        ):
            self.gh.threads.return_value = [check.Thread(True, 1, 7)]
            self.assertEqual(self.status()["state"], "failure")
            self.gh.threads.return_value = [check.Thread(True, 2, 7)]
            self.assertEqual(self.status()["state"], "success")

    def test_shared_commit_cannot_bypass_member_failure(self) -> None:
        self.gh.open_prs.return_value = [41, 42]
        self.gh.call.side_effect = [
            self.pr | {"number": 41, "user": {"login": "external"}},
            self.pr,
            None,
        ]
        self.lookup.side_effect = [http_error(404), {"state": "active"}]
        status = self.status()
        self.assertEqual(status["state"], "failure")
        self.assertIn("#42", status["description"])

    def test_missing_permission_does_not_exempt_author(self) -> None:
        self.lookup.side_effect = http_error(403)
        with self.assertRaises(urllib.error.HTTPError):
            check.publish(self.gh, HEAD)
        self.assertEqual(self.gh.call.call_args.args[2]["state"], "error")

    def test_missing_broker_token_cannot_fall_back_to_public_membership(self) -> None:
        with patch.dict(os.environ, MEMBERS_TOKEN=""), self.assertRaises(RuntimeError):
            check.publish(self.gh, HEAD)
        self.lookup.assert_not_called()
        self.assertEqual(self.gh.call.call_args.args[2]["state"], "error")

    def test_fork_workflow_run_uses_triggering_head(self) -> None:
        event = {"workflow_run": {"head_sha": HEAD, "pull_requests": []}}
        with (
            patch.dict(
                os.environ,
                REPO=REPO,
                GITHUB_TOKEN="repo",
                GITHUB_EVENT_NAME="workflow_run",
                GITHUB_EVENT_PATH="event.json",
                GITHUB_SHA="b" * 40,
            ),
            patch.object(Path, "read_text", return_value=json.dumps(event)),
            patch.object(check, "publish") as publish,
        ):
            self.assertEqual(check.main(), 0)
        self.assertEqual(publish.call_args.args[1], HEAD)

    def test_stale_run_cannot_write(self) -> None:
        self.pr["head"]["sha"] = "b" * 40
        check.publish(self.gh, HEAD)
        self.gh.call.assert_called_once_with("GET", "/pulls/42")
        self.lookup.assert_not_called()

    def test_fork_head_found_on_later_page(self) -> None:
        self.lookup.side_effect = [
            {
                "data": {
                    "repository": {
                        "pullRequests": {
                            "nodes": [{"number": i, "headRefOid": sha}],
                            "pageInfo": {"endCursor": "next", "hasNextPage": i == 1},
                        }
                    }
                }
            }
            for i, sha in [(1, "b" * 40), (42, HEAD)]
        ]
        self.assertEqual(check.GitHub(REPO, "repo").open_prs(HEAD), [42])
        self.assertEqual(self.lookup.call_args.args[3]["variables"]["cursor"], "next")

    def test_revision_still_required_without_write_access(self) -> None:
        self.pr["base"] = {"sha": "b" * 40}
        self.gh.pages.return_value = [{"filename": "skills/testing/SKILL.md"}]
        self.gh.call.return_value = "1.0.0"
        self.assertEqual(check.check_revision(self.gh, self.pr), 1)
        self.assertTrue(all(c.args[0] == "GET" for c in self.gh.call.call_args_list))
        self.lookup.assert_not_called()
