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
"""CPU-only policy and API-boundary tests for the approval gate."""

from __future__ import annotations

import importlib.util
import json
import os
import tempfile
import unittest
from pathlib import Path
from typing import Any
from unittest.mock import Mock, patch

SCRIPT = Path(__file__).resolve().parents[1] / "approve_when_fixed_gate.py"
SPEC = importlib.util.spec_from_file_location("approve_when_fixed_gate", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
GATE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(GATE)
HEAD = "a" * 40
OLD_HEAD = "b" * 40


def session_row(**changes: Any) -> dict[str, Any]:
    row = {
        "id": 10,
        "app": {"id": 4220094, "slug": "nemo-autobot-upstream"},
        "name": "Autobot approve-when-fixed approval #42",
        "head_sha": HEAD,
        "status": "completed",
        "conclusion": "success",
        "output": {"title": "session: complete"},
    }
    row.update(changes)
    return row


def pull_request(
    *, head: str = HEAD, held: bool = True, number: int = 42
) -> dict[str, Any]:
    return {
        "number": number,
        "state": "open",
        "head": {"sha": head},
        "labels": [{"name": "approve-when-fixed"}] if held else [],
    }


class EvaluationTests(unittest.TestCase):
    def state(self, rows: list[dict[str, Any]], *, held: bool = True) -> str:
        return GATE.evaluate(
            number=42,
            head=HEAD,
            labels={"approve-when-fixed"} if held else set(),
            rows=rows,
        )[0]

    def test_unlabeled_succeeds_without_a_row(self) -> None:
        self.assertEqual(self.state([], held=False), "success")

    def test_unlabeled_succeeds_despite_a_failed_row(self) -> None:
        self.assertEqual(
            self.state([session_row(conclusion="failure")], held=False), "success"
        )

    def test_labeled_missing_row_is_pending(self) -> None:
        self.assertEqual(self.state([]), "pending")

    def test_labeled_success_opens_gate(self) -> None:
        self.assertEqual(self.state([session_row()]), "success")

    def test_non_success_conclusions_stay_pending(self) -> None:
        for conclusion in (
            None,
            "failure",
            "cancelled",
            "neutral",
            "skipped",
            "timed_out",
        ):
            with self.subTest(conclusion=conclusion):
                self.assertEqual(
                    self.state([session_row(conclusion=conclusion)]), "pending"
                )

    def test_in_progress_never_succeeds(self) -> None:
        self.assertEqual(
            self.state([session_row(status="in_progress", conclusion=None)]), "pending"
        )

    def test_title_is_not_a_success_conclusion(self) -> None:
        self.assertEqual(
            self.state(
                [
                    session_row(
                        conclusion="failure", output={"title": "session: complete"}
                    )
                ]
            ),
            "pending",
        )

    def test_old_head_and_other_pr_do_not_open_gate(self) -> None:
        self.assertEqual(
            self.state(
                [
                    session_row(head_sha=OLD_HEAD),
                    session_row(name="Autobot approve-when-fixed approval #43"),
                ]
            ),
            "pending",
        )

    def test_exact_app_and_name_are_required(self) -> None:
        for changes in (
            {"app": {"id": 1, "slug": "nemo-autobot-upstream"}},
            {"app": {"id": 4220094, "slug": "another-app"}},
            {"name": "Autobot approve-when-fixed approval #42 extra"},
            {"name": "Autobot approve-when-fixed approval #042"},
            {"name": "session: complete"},
        ):
            with self.subTest(changes=changes):
                self.assertEqual(self.state([session_row(**changes)]), "pending")

    def test_newest_row_wins_regardless_of_response_order(self) -> None:
        old = session_row(id=9)
        new = session_row(id=10, status="in_progress", conclusion=None)
        self.assertEqual(self.state([old, new]), "pending")
        self.assertEqual(self.state([new, old]), "pending")

    def test_newer_run_wins_when_older_run_completes_later(self) -> None:
        old = session_row(id=9, completed_at="2026-12-03T00:00:00Z")
        new = session_row(
            id=10,
            completed_at="2026-12-02T00:00:00Z",
            conclusion="failure",
        )
        self.assertEqual(self.state([old, new]), "pending")

    def test_successful_replacement_opens_gate(self) -> None:
        self.assertEqual(
            self.state([session_row(id=9, conclusion="failure"), session_row(id=10)]),
            "success",
        )


class ApiTests(unittest.TestCase):
    def test_rows_paginate_all_attempts(self) -> None:
        gh = GATE.GitHub(repo="owner/repo", credential="unused")
        page = [session_row(id=index) for index in range(100)]
        with patch.object(
            gh,
            "call",
            side_effect=[{"check_runs": page}, {"check_runs": [session_row(id=101)]}],
        ) as call:
            self.assertEqual(len(gh.rows(HEAD)), 101)
        self.assertEqual(call.call_count, 2)
        self.assertIn("filter=all&per_page=100&page=2", call.call_args.args[1])

    def test_posts_on_explicit_head(self) -> None:
        gh = GATE.GitHub(repo="owner/repo", credential="unused")
        with patch.object(gh, "call") as call:
            gh.post(
                head=HEAD,
                state="pending",
                description="waiting",
                run_url="https://example.com/run",
            )
        self.assertEqual(call.call_args.args[1], f"/statuses/{HEAD}")
        self.assertEqual(
            call.call_args.args[2]["context"], "approve-when-fixed approval gate"
        )

    def client(self, prs: list[dict[str, Any]] | None = None) -> Mock:
        gh = Mock()
        gh.open_prs.return_value = [pull_request()] if prs is None else prs
        gh.rows.return_value = [session_row()]
        return gh

    def refresh(self, gh: Mock, head: str = HEAD) -> None:
        GATE.refresh(gh, head=head, run_url="https://example.com/run")

    def test_invalidates_before_any_reads(self) -> None:
        gh = self.client()
        self.refresh(gh)
        self.assertEqual(gh.method_calls[0].kwargs["state"], "pending")
        self.assertEqual(gh.post.call_args.kwargs["head"], HEAD)
        self.assertEqual(gh.post.call_args.kwargs["state"], "success")

    def test_stale_payload_never_writes_live_head(self) -> None:
        gh = self.client()
        self.refresh(gh, OLD_HEAD)
        self.assertTrue(
            all(call.kwargs["head"] == OLD_HEAD for call in gh.post.call_args_list)
        )
        gh.rows.assert_not_called()

    def test_closed_pr_is_not_an_active_hold(self) -> None:
        gh = self.client([{**pull_request(), "state": "closed"}])
        self.refresh(gh)
        gh.rows.assert_not_called()
        self.assertEqual(gh.post.call_args.kwargs["state"], "success")

    def test_check_read_failure_leaves_pending(self) -> None:
        gh = self.client()
        gh.rows.side_effect = OSError("API unavailable")
        with self.assertRaises(OSError):
            self.refresh(gh)
        self.assertEqual(gh.post.call_count, 1)
        self.assertEqual(gh.post.call_args.kwargs["state"], "pending")

    def test_first_or_second_pr_read_failure_leaves_pending(self) -> None:
        for responses in (
            [OSError("unavailable")],
            [[pull_request()], OSError("unavailable")],
        ):
            with self.subTest(responses=responses):
                gh = self.client()
                gh.open_prs.side_effect = responses
                with self.assertRaises(OSError):
                    self.refresh(gh)
                self.assertEqual(gh.post.call_count, 1)
                self.assertEqual(gh.post.call_args.kwargs["state"], "pending")

    def test_initial_write_failure_propagates_without_reading(self) -> None:
        gh = self.client()
        gh.post.side_effect = OSError("write unavailable")
        with self.assertRaises(OSError):
            self.refresh(gh)
        gh.open_prs.assert_not_called()
        self.assertEqual(gh.post.call_count, 1)

    def test_final_write_failure_propagates_after_pending(self) -> None:
        gh = self.client()
        gh.post.side_effect = [None, OSError("write unavailable")]
        with self.assertRaises(OSError):
            self.refresh(gh)
        self.assertEqual(gh.post.call_args_list[0].kwargs["state"], "pending")

    def test_head_or_label_change_prevents_a_stale_success(self) -> None:
        for current in (pull_request(head=OLD_HEAD), pull_request(held=False)):
            with self.subTest(current=current):
                gh = self.client()
                gh.open_prs.side_effect = [[pull_request()], [current]]
                with self.assertRaises(RuntimeError):
                    self.refresh(gh)
                self.assertEqual(gh.post.call_count, 1)
                self.assertEqual(gh.post.call_args.kwargs["state"], "pending")

    def test_label_removal_opens_gate_without_reading_rows(self) -> None:
        gh = self.client([pull_request(held=False)])
        self.refresh(gh)
        gh.rows.assert_not_called()
        self.assertEqual(gh.post.call_args.kwargs["state"], "success")

    def test_shared_head_unheld_pr_cannot_release_other_hold(self) -> None:
        for prs in (
            [pull_request(), pull_request(number=43, held=False)],
            [pull_request(number=43, held=False), pull_request()],
        ):
            gh = self.client(prs)
            gh.rows.return_value = []
            self.refresh(gh)
            self.assertEqual(gh.post.call_args.kwargs["state"], "pending")

    def test_shared_head_needs_success_for_each_held_pr(self) -> None:
        for prs in (
            [pull_request(), pull_request(number=43)],
            [pull_request(number=43), pull_request()],
        ):
            gh = self.client(prs)
            self.refresh(gh)
            self.assertEqual(gh.post.call_args.kwargs["state"], "pending")
            gh.rows.return_value = [
                session_row(),
                session_row(id=11, name="Autobot approve-when-fixed approval #43"),
            ]
            self.refresh(gh)
            self.assertEqual(gh.post.call_args.kwargs["state"], "success")

    def test_new_generation_is_rechecked_before_success(self) -> None:
        gh = self.client()
        gh.rows.side_effect = [
            [session_row()],
            [session_row(), session_row(id=11, status="in_progress", conclusion=None)],
        ]
        self.refresh(gh)
        self.assertEqual(gh.post.call_args.kwargs["state"], "pending")

    def test_new_pr_hold_in_snapshot_prevents_success(self) -> None:
        gh = self.client()
        gh.open_prs.side_effect = [
            [pull_request()],
            [pull_request(), pull_request(number=43)],
        ]
        with self.assertRaises(RuntimeError):
            self.refresh(gh)
        self.assertEqual(gh.post.call_count, 1)

    def test_open_prs_paginate(self) -> None:
        gh = GATE.GitHub(repo="owner/repo", credential="unused")
        with patch.object(
            gh,
            "call",
            side_effect=[
                [pull_request(number=i) for i in range(100)],
                [pull_request(number=101)],
            ],
        ) as call:
            self.assertEqual(len(gh.open_prs()), 101)
        self.assertIn("state=open&per_page=100&page=2", call.call_args.args[1])

    def test_reconciliation_does_not_repost_unchanged_success_or_pending(self) -> None:
        for state, rows in (("success", [session_row()]), ("pending", [])):
            gh = self.client()
            gh.rows.return_value = rows
            gh.state.return_value = state
            GATE.refresh(
                gh, head=HEAD, run_url="https://example.com/run", if_changed=True
            )
            gh.post.assert_not_called()

    def test_reconciliation_closes_stale_success(self) -> None:
        gh = self.client()
        gh.rows.return_value = []
        gh.state.return_value = "success"
        GATE.refresh(gh, head=HEAD, run_url="https://example.com/run", if_changed=True)
        self.assertEqual(gh.post.call_args.kwargs["state"], "pending")

    def test_latest_gate_state_lookup_paginates_contexts(self) -> None:
        gh = GATE.GitHub(repo="owner/repo", credential="unused")
        with patch.object(
            gh,
            "call",
            side_effect=[
                {
                    "statuses": [
                        {"context": f"check-{i}", "state": "success"}
                        for i in range(100)
                    ]
                },
                {"statuses": [{"context": GATE.CONTEXT, "state": "pending"}]},
            ],
        ) as call:
            self.assertEqual(gh.state(HEAD), "pending")
        self.assertIn("page=2", call.call_args.args[1])

    def test_absent_gate_state_is_not_success(self) -> None:
        gh = GATE.GitHub(repo="owner/repo", credential="unused")
        with patch.object(gh, "call", return_value={"statuses": []}):
            self.assertIsNone(gh.state(HEAD))


class RoutingTests(unittest.TestCase):
    def test_fork_check_without_pr_list_uses_immutable_head(self) -> None:
        gh = Mock()
        self.assertEqual(
            GATE.event_heads(
                "check_run", {"check_run": session_row(pull_requests=[])}, gh
            ),
            [HEAD],
        )
        gh.open_prs.assert_not_called()

    def test_untrusted_row_event_is_ignored_before_api_access(self) -> None:
        gh = Mock()
        self.assertEqual(
            GATE.event_heads(
                "check_run",
                {"check_run": session_row(app={"id": 1, "slug": "another-app"})},
                gh,
            ),
            [],
        )
        gh.open_prs.assert_not_called()

    def test_pr_payload_head_is_not_replaced_by_live_head(self) -> None:
        gh = Mock()
        gh.open_prs.return_value = [pull_request(head=HEAD)]
        self.assertEqual(
            GATE.event_heads(
                "pull_request_target", {"pull_request": pull_request(head=OLD_HEAD)}, gh
            ),
            [OLD_HEAD],
        )
        gh.open_prs.assert_not_called()

    def test_schedule_and_manual_refresh_cover_distinct_open_heads(self) -> None:
        gh = Mock()
        gh.open_prs.return_value = [
            pull_request(),
            pull_request(number=43),
            pull_request(number=44, head=OLD_HEAD),
        ]
        for event in ("schedule", "workflow_dispatch"):
            self.assertEqual(GATE.event_heads(event, {}, gh), [HEAD, OLD_HEAD])

    def test_invalid_event_head_fails(self) -> None:
        with self.assertRaises(ValueError):
            GATE.event_heads(
                "pull_request_target",
                {"pull_request": pull_request(head="invalid")},
                Mock(),
            )

    def test_prepare_writes_only_validated_json_heads(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            event = Path(directory) / "event.json"
            output = Path(directory) / "output"
            event.write_text(json.dumps({"pull_request": pull_request()}))
            with (
                patch.dict(
                    os.environ,
                    {
                        "GITHUB_EVENT_PATH": str(event),
                        "GITHUB_EVENT_NAME": "pull_request_target",
                        "GITHUB_OUTPUT": str(output),
                        "REPO": "owner/repo",
                        "GITHUB_TOKEN": "unused",
                    },
                ),
                patch("sys.argv", ["gate", "--heads"]),
            ):
                self.assertEqual(GATE.main(), 0)
            self.assertEqual(output.read_text(), f'heads=["{HEAD}"]\n')

    def test_workflow_trust_and_serialization_boundaries(self) -> None:
        root = SCRIPT.parents[2]
        workflow = (root / ".github/workflows/approve-when-fixed-gate.yml").read_text()
        self.assertEqual(
            workflow.count("ref: ${{ github.event.repository.default_branch }}"), 2
        )
        self.assertIn("group: approve-when-fixed-gate-${{ matrix.head }}", workflow)
        self.assertIn("cancel-in-progress: false", workflow)
        self.assertIn("schedule:", workflow)
        self.assertIn("workflow_dispatch:", workflow)
        self.assertIn(
            "RECONCILE: ${{ github.event_name == 'schedule' || github.event_name == 'workflow_dispatch' }}",
            workflow,
        )
        self.assertIn('--head "$HEAD" --if-changed', workflow)
        self.assertNotIn("github.event.pull_request.head.sha", workflow)
        tests = (root / ".github/workflows/approve-when-fixed-tests.yml").read_text()
        self.assertIn("contents: read", tests)
        self.assertNotIn("statuses: write", tests)
        self.assertNotIn("pull_request_target", tests)


if __name__ == "__main__":
    unittest.main()
