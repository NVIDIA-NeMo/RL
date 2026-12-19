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

    def test_fork_review_cannot_supply_a_previous_head(self) -> None:
        run = {
            "event": "pull_request_review",
            "head_sha": HEAD,
            "pull_requests": [],
            "display_title": "Self-review PR 42 from " + "b" * 40,
        }
        self.assertEqual(check.event_heads(run), [HEAD])

    def test_member_leaves_shared_commit(self) -> None:
        new_head = "b" * 40
        run = {
            "event": "pull_request_target",
            "head_sha": new_head,
            "display_title": f"Self-review PR 42 from {HEAD}",
        }
        member = self.pr | {"head": {"sha": new_head}}
        external = self.pr | {"number": 41, "user": {"login": "external"}}
        self.gh.open_prs.side_effect = lambda head: [42] if head == new_head else [41]
        self.gh.call.side_effect = [member, None, external, None]
        self.lookup.side_effect = [{"state": "active"}, http_error(404)]
        for head in check.event_heads(run):
            check.publish(self.gh, head)
        self.assertEqual(
            [
                (c.args[1], c.args[2]["state"])
                for c in self.gh.call.call_args_list
                if c.args[0] == "POST"
            ],
            [(f"/statuses/{new_head}", "failure"), (f"/statuses/{HEAD}", "success")],
        )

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

    def test_thread_pages_keep_the_pr_and_decode_the_first_review(self) -> None:
        requests = []

        def page(client: check.GitHub, method: str, url: str, body: dict) -> dict:
            variables = body["variables"]
            cursor = variables.get("cursor")
            requests.append((variables["number"], cursor))
            self.assertLessEqual(len(requests), 2)
            first = len(requests) == 1
            thread = {
                "isResolved": not first,
                "comments": {
                    "totalCount": 1 if first else 3,
                    "nodes": [{"pullRequestReview": {"databaseId": 7 if first else 9}}],
                },
            }
            connection = {
                "pageInfo": {"hasNextPage": first, "endCursor": "next"},
                "nodes": [thread],
            }
            return {
                "data": {"repository": {"pullRequest": {"reviewThreads": connection}}}
            }

        self.lookup.side_effect = page
        self.assertEqual(
            check.GitHub(REPO, "repo").threads(42),
            [check.Thread(False, 1, 7), check.Thread(True, 3, 9)],
        )
        self.assertEqual(requests, [(42, None), (42, "next")])

    def test_revision_still_required_without_write_access(self) -> None:
        self.pr["base"] = {"sha": "b" * 40}
        self.gh.pages.return_value = [{"filename": "skills/testing/SKILL.md"}]
        self.gh.call.return_value = "1.0.0"
        self.assertEqual(check.check_revision(self.gh, self.pr), 1)
        self.assertTrue(all(c.args[0] == "GET" for c in self.gh.call.call_args_list))
        self.lookup.assert_not_called()
