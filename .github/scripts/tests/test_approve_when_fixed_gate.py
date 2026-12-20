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
import random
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
SEEDS = tuple(range(8))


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


def gate_node(
    *,
    head: str = HEAD,
    commit: str | None = None,
    gate: str | None = "SUCCESS",
    labels: tuple[str, ...] = (),
) -> dict[str, Any]:
    context = {"state": gate} if gate is not None else None
    return {
        "headRefOid": head,
        "labels": {"nodes": [{"name": name} for name in labels]},
        "commits": {
            "nodes": [
                {"commit": {"oid": commit or head, "status": {"context": context}}}
            ]
        },
    }


def sweep_pr(
    *, head: str = HEAD, gate: str | None = "success", held: bool = False
) -> dict[str, Any]:
    return {
        "head": head,
        "labels": {"approve-when-fixed"} if held else set(),
        "gate": gate,
    }


class FakeRepo:
    """Serve one status store to every job and count each status write."""

    def __init__(
        self,
        prs: list[dict[str, Any]],
        rows: dict[str, list[dict[str, Any]]],
        gates: dict[str, str],
    ) -> None:
        self.prs = prs
        self.check_rows = rows
        self.gates = dict(gates)
        self.posts = 0

    def open_prs(self) -> list[dict[str, Any]]:
        return self.prs

    def open_pr_gates(self) -> list[dict[str, Any]]:
        return [
            sweep_pr(
                head=pr["head"]["sha"],
                gate=self.gates.get(pr["head"]["sha"]),
                held=bool(pr["labels"]),
            )
            for pr in self.prs
        ]

    def rows(self, head: str) -> list[dict[str, Any]]:
        return self.check_rows.get(head, [])

    def state(self, head: str) -> str | None:
        return self.gates.get(head)

    def post(self, *, head: str, state: str, description: str, run_url: str) -> None:
        self.gates[head] = state
        self.posts += 1

    def scheduled_run(self, rng: random.Random) -> list[str]:
        """Replay one scheduled run: prepare, then each change-only matrix job."""
        heads = GATE.event_heads("schedule", {}, self, rng=rng)
        for head in heads:
            GATE.refresh(
                self, head=head, run_url="https://example.com/run", if_changed=True
            )
        return heads


def held_repo(count: int) -> tuple[FakeRepo, list[str]]:
    """Hold ``count`` PRs whose sessions succeeded, gates posted in head order."""
    heads = [f"{index:040x}" for index in range(count)]
    repo = FakeRepo(
        [pull_request(head=head, number=100 + i) for i, head in enumerate(heads)],
        {
            head: [
                session_row(
                    head_sha=head,
                    name=f"Autobot approve-when-fixed approval #{100 + i}",
                )
            ]
            for i, head in enumerate(heads)
        },
        dict.fromkeys(heads, "success"),
    )
    return repo, heads


def start_session(repo: FakeRepo, heads: list[str], index: int) -> str:
    """Start a newer session generation, which makes the posted success stale."""
    repo.check_rows[heads[index]].append(
        session_row(
            id=11,
            head_sha=heads[index],
            name=f"Autobot approve-when-fixed approval #{100 + index}",
            status="in_progress",
            conclusion=None,
        )
    )
    return heads[index]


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


class SweepTests(unittest.TestCase):
    def test_gate_facts_flatten_the_head_gate(self) -> None:
        self.assertEqual(
            GATE.gate_facts(gate_node(gate="PENDING", labels=("approve-when-fixed",))),
            {"head": HEAD, "labels": {"approve-when-fixed"}, "gate": "pending"},
        )

    def test_missing_or_foreign_gate_is_absent(self) -> None:
        no_statuses = gate_node()
        no_statuses["commits"]["nodes"][0]["commit"]["status"] = None
        no_commits = gate_node()
        no_commits["commits"]["nodes"] = []
        for node in (
            no_statuses,
            no_commits,
            gate_node(gate=None),
            gate_node(commit=OLD_HEAD),
        ):
            with self.subTest(node=node):
                self.assertIsNone(GATE.gate_facts(node)["gate"])

    def sweep(self, prs: list[dict[str, Any]], seed: int = 0) -> list[str]:
        return GATE.sweep_heads(prs, limit=16, rng=random.Random(seed))

    def test_unheld_successful_head_is_skipped(self) -> None:
        self.assertEqual(self.sweep([sweep_pr()]), [])

    def test_unheld_head_without_success_is_selected(self) -> None:
        for gate in (None, "pending", "failure", "error"):
            with self.subTest(gate=gate):
                self.assertEqual(self.sweep([sweep_pr(gate=gate)]), [HEAD])

    def test_held_head_is_selected_even_when_successful(self) -> None:
        self.assertEqual(self.sweep([sweep_pr(held=True)]), [HEAD])

    def test_shared_head_is_selected_once(self) -> None:
        for prs in (
            [sweep_pr(), sweep_pr(held=True)],
            [sweep_pr(held=True), sweep_pr(held=True)],
            [sweep_pr(held=True, gate=None), sweep_pr(gate=None)],
        ):
            with self.subTest(prs=prs):
                self.assertEqual(self.sweep(prs), [HEAD])

    def test_small_eligible_set_is_returned_whole(self) -> None:
        heads = [f"{index:040x}" for index in range(5)]
        prs = [sweep_pr(head=head, gate=None) for head in heads]
        for seed in SEEDS:
            with self.subTest(seed=seed):
                self.assertEqual(sorted(self.sweep(prs, seed)), heads)

    def test_held_heads_fill_the_window_first(self) -> None:
        held = [f"{index:040x}" for index in range(3)]
        rest = [f"{index:040x}" for index in range(100, 130)]
        prs = [sweep_pr(head=head, held=True) for head in held]
        prs += [sweep_pr(head=head, gate=None) for head in rest]
        for seed in SEEDS:
            with self.subTest(seed=seed):
                window = self.sweep(prs, seed)
                self.assertEqual(len(set(window)), 16)
                self.assertEqual(set(window[:3]), set(held))
                self.assertTrue(set(window[3:]) <= set(rest))

    def test_holds_leave_a_reserve_for_unheld_heads(self) -> None:
        held = [f"{index:040x}" for index in range(20)]
        rest = [f"{index:040x}" for index in range(100, 110)]
        for unheld, expected in ((1, 1), (2, 2), (10, 4)):
            prs = [sweep_pr(head=head, held=True) for head in held]
            prs += [sweep_pr(head=head, gate=None) for head in rest[:unheld]]
            for seed in SEEDS:
                with self.subTest(unheld=unheld, seed=seed):
                    window = self.sweep(prs, seed)
                    self.assertEqual(len(set(window)), 16)
                    self.assertEqual(len(set(window) & set(rest)), expected)

    def test_unused_reserve_goes_back_to_holds(self) -> None:
        held = [f"{index:040x}" for index in range(17)]
        prs = [sweep_pr(head=head, held=True) for head in held]
        for seed in SEEDS:
            with self.subTest(seed=seed):
                window = self.sweep(prs, seed)
                self.assertEqual(len(set(window)), 16)
                self.assertTrue(set(window) <= set(held))

    def test_draws_repeat_per_seed_and_vary_across_seeds(self) -> None:
        prs = [sweep_pr(head=f"{index:040x}", gate=None) for index in range(40)]
        self.assertEqual(self.sweep(prs, 3), self.sweep(prs, 3))
        self.assertGreater(len({tuple(self.sweep(prs, seed)) for seed in SEEDS}), 1)

    def test_open_pr_gates_paginate_with_cursor(self) -> None:
        gh = GATE.GitHub(repo="owner/repo", credential="unused")
        pages = [
            {"hasNextPage": True, "endCursor": "next"},
            {"hasNextPage": False, "endCursor": None},
        ]
        with patch.object(
            gh,
            "graphql",
            side_effect=[
                {
                    "repository": {
                        "pullRequests": {"pageInfo": page, "nodes": [gate_node()]}
                    }
                }
                for page in pages
            ],
        ) as graphql:
            self.assertEqual(len(gh.open_pr_gates()), 2)
        first, second = (call.args[1] for call in graphql.call_args_list)
        self.assertEqual(
            first,
            {
                "owner": "owner",
                "name": "repo",
                "context": "approve-when-fixed approval gate",
                "cursor": None,
            },
        )
        self.assertEqual(second["cursor"], "next")

    def test_graphql_errors_fail_the_selection(self) -> None:
        gh = GATE.GitHub(repo="owner/repo", credential="unused")
        response = Mock()
        response.__enter__ = Mock(return_value=response)
        response.__exit__ = Mock(return_value=False)
        response.read.return_value = json.dumps(
            {"data": {"repository": None}, "errors": [{"type": "FORBIDDEN"}]}
        ).encode()
        with patch.object(GATE.urllib.request, "urlopen", return_value=response):
            with self.assertRaises(RuntimeError):
                gh.graphql("query", {})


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

    def test_pr_event_head_is_not_replaced_by_live_head(self) -> None:
        gh = Mock()
        gh.pull.return_value = pull_request(head=HEAD)
        gh.open_prs.return_value = [pull_request(head=HEAD)]
        self.assertEqual(
            GATE.event_heads(
                "workflow_dispatch", {}, gh, pr_number=42, head_sha=OLD_HEAD
            ),
            [OLD_HEAD],
        )
        gh.pull.assert_called_once_with(42)
        gh.open_prs.assert_not_called()

    def test_pr_event_without_head_uses_the_pr_head(self) -> None:
        gh = Mock()
        gh.pull.return_value = pull_request(head=OLD_HEAD)
        self.assertEqual(
            GATE.event_heads("workflow_dispatch", {}, gh, pr_number=42), [OLD_HEAD]
        )
        gh.open_prs.assert_not_called()

    def test_dispatch_inputs_are_validated_without_echo(self) -> None:
        self.assertEqual(GATE.dispatch_inputs({}), (None, ""))
        self.assertEqual(
            GATE.dispatch_inputs({"PR_NUMBER": "42", "HEAD_SHA": HEAD}), (42, HEAD)
        )
        for env in (
            {"PR_NUMBER": "0"},
            {"PR_NUMBER": "42; rm -rf /"},
            {"PR_NUMBER": "1" * 19},
            {"PR_NUMBER": "42", "HEAD_SHA": "A" * 40},
            {"PR_NUMBER": "42", "HEAD_SHA": HEAD[:39]},
        ):
            with self.subTest(env=env):
                with self.assertRaises(ValueError) as raised:
                    GATE.dispatch_inputs(env)
                for value in env.values():
                    self.assertNotIn(value, str(raised.exception))

    def test_manual_refresh_covers_distinct_open_heads(self) -> None:
        gh = Mock()
        gh.open_prs.return_value = [
            pull_request(),
            pull_request(number=43),
            pull_request(number=44, head=OLD_HEAD),
        ]
        self.assertEqual(
            GATE.event_heads("workflow_dispatch", {}, gh), [HEAD, OLD_HEAD]
        )
        gh.open_pr_gates.assert_not_called()

    def test_manual_refresh_still_rejects_more_than_256_heads(self) -> None:
        gh = Mock()
        gh.open_prs.return_value = [
            pull_request(head=f"{index:040x}", number=index) for index in range(257)
        ]
        with self.assertRaises(ValueError):
            GATE.event_heads("workflow_dispatch", {}, gh)

    def test_schedule_selects_only_heads_needing_reconciliation(self) -> None:
        gh = Mock()
        gh.open_pr_gates.return_value = [
            GATE.gate_facts(gate_node()),
            GATE.gate_facts(gate_node(head=OLD_HEAD, gate=None)),
        ]
        self.assertEqual(GATE.event_heads("schedule", {}, gh), [OLD_HEAD])
        gh.open_prs.assert_not_called()

    def test_schedule_drains_a_large_backlog_instead_of_failing(self) -> None:
        gh = Mock()
        gh.open_pr_gates.return_value = [
            GATE.gate_facts(gate_node(head=f"{index:040x}", gate=None))
            for index in range(934)
        ]
        heads = GATE.event_heads("schedule", {}, gh)
        self.assertEqual(len(heads), GATE.SWEEP_LIMIT)
        self.assertLessEqual(GATE.SWEEP_LIMIT, 256)

    def test_default_schedule_draw_takes_a_fresh_seed_per_run(self) -> None:
        gh = Mock()
        gh.open_pr_gates.return_value = [
            sweep_pr(head=f"{index:040x}", held=True) for index in range(17)
        ]
        with patch.object(
            GATE.os, "urandom", side_effect=[bytes(16), bytes([1]) * 16]
        ) as urandom:
            first = GATE.event_heads("schedule", {}, gh)
            second = GATE.event_heads("schedule", {}, gh)
        self.assertEqual(urandom.call_count, 2)
        self.assertNotEqual(set(first), set(second))

    def test_invalid_event_head_fails(self) -> None:
        gh = Mock()
        gh.pull.return_value = pull_request(head="invalid")
        with self.assertRaises(ValueError):
            GATE.event_heads("workflow_dispatch", {}, gh, pr_number=42)

    def test_event_paths_never_draw_from_the_sweep_rng(self) -> None:
        rng = Mock()
        gh = Mock()
        gh.pull.return_value = pull_request()
        gh.open_prs.return_value = [pull_request()]
        for event_name, event, pr_number in (
            ("workflow_dispatch", {}, 42),
            ("check_run", {"check_run": session_row()}, None),
            ("workflow_dispatch", {}, None),
        ):
            with self.subTest(event_name=event_name, pr_number=pr_number):
                self.assertEqual(
                    GATE.event_heads(
                        event_name, event, gh, pr_number=pr_number, rng=rng
                    ),
                    [HEAD],
                )
        self.assertEqual(rng.mock_calls, [])
        gh.open_pr_gates.assert_not_called()

    def test_stale_hold_is_repaired_within_10_runs(self) -> None:
        for seed in SEEDS:
            for index in range(17):
                with self.subTest(seed=seed, index=index):
                    repo, heads = held_repo(17)
                    stale = start_session(repo, heads, index)
                    rng = random.Random(seed)
                    for _ in range(10):
                        repo.scheduled_run(rng)
                        if repo.state(stale) == "pending":
                            break
                    self.assertEqual(repo.state(stale), "pending")
                    self.assertEqual(
                        [head for head in heads if repo.state(head) != "success"],
                        [stale],
                    )

    def test_unheld_stale_head_is_repaired_among_20_holds(self) -> None:
        unheld = "f" * 40
        for seed in SEEDS:
            with self.subTest(seed=seed):
                repo, heads = held_repo(20)
                repo.prs.append(pull_request(head=unheld, number=300, held=False))
                repo.gates[unheld] = "pending"
                rng = random.Random(seed)
                for _ in range(10):
                    repo.scheduled_run(rng)
                    if repo.state(unheld) == "success":
                        break
                self.assertEqual(repo.state(unheld), "success")
                self.assertEqual(
                    {head: repo.state(head) for head in heads},
                    dict.fromkeys(heads, "success"),
                )

    def test_32_held_heads_are_all_visited_within_20_runs(self) -> None:
        for seed in SEEDS:
            with self.subTest(seed=seed):
                repo, heads = held_repo(32)
                rng = random.Random(seed)
                visited: set[str] = set()
                for _ in range(20):
                    visited.update(repo.scheduled_run(rng))
                self.assertEqual(visited, set(heads))

    def test_500_runs_post_no_unchanged_gate(self) -> None:
        repo, heads = held_repo(17)
        repo.prs.append(pull_request(head="f" * 40, number=300, held=False))
        repo.gates["f" * 40] = "success"
        rng = random.Random(0)
        for _ in range(500):
            repo.scheduled_run(rng)
        self.assertEqual(repo.posts, 0)
        stale = start_session(repo, heads, 0)
        for _ in range(10):
            repo.scheduled_run(rng)
        self.assertEqual(repo.state(stale), "pending")
        self.assertEqual(repo.posts, 2)

    def test_backlog_drains_while_holds_go_first(self) -> None:
        for seed in SEEDS:
            with self.subTest(seed=seed):
                repo, held = held_repo(3)
                stale = start_session(repo, held, 2)
                backlog = [f"{index:040x}" for index in range(100, 140)]
                repo.prs += [
                    pull_request(head=head, number=200 + i, held=False)
                    for i, head in enumerate(backlog)
                ]
                rng = random.Random(seed)
                self.assertEqual(set(repo.scheduled_run(rng)[:3]), set(held))
                self.assertEqual(repo.state(stale), "pending")
                for _ in range(3):
                    repo.scheduled_run(rng)
                self.assertEqual(
                    {head: repo.state(head) for head in backlog},
                    dict.fromkeys(backlog, "success"),
                )
                self.assertEqual(set(repo.scheduled_run(rng)), set(held))

    def prepare(self, inputs: dict[str, str]) -> tuple[int, str, Mock]:
        """Run the prepare step for a dispatch; return its exit code, output and PR read."""
        with tempfile.TemporaryDirectory() as directory:
            event = Path(directory) / "event.json"
            output = Path(directory) / "output"
            event.write_text(json.dumps({"inputs": inputs}))
            output.touch()
            with (
                patch.dict(
                    os.environ,
                    {
                        "GITHUB_EVENT_PATH": str(event),
                        "GITHUB_EVENT_NAME": "workflow_dispatch",
                        "GITHUB_OUTPUT": str(output),
                        "REPO": "owner/repo",
                        "GITHUB_TOKEN": "unused",
                        "PR_NUMBER": inputs.get("pr_number", ""),
                        "HEAD_SHA": inputs.get("head_sha", ""),
                    },
                ),
                patch("sys.argv", ["gate", "--heads"]),
                patch.object(
                    GATE.GitHub, "pull", return_value=pull_request(head=OLD_HEAD)
                ) as pull,
            ):
                code = GATE.main()
            return code, output.read_text(), pull

    def test_prepare_writes_only_validated_json_heads(self) -> None:
        code, output, pull = self.prepare(
            {"pr_number": "42", "action": "synchronize", "head_sha": HEAD}
        )
        self.assertEqual(code, 0)
        self.assertEqual(output, f'heads=["{HEAD}"]\n')
        pull.assert_called_once_with(42)

    def test_prepare_rejects_invalid_inputs_before_any_read(self) -> None:
        for inputs in (
            {"pr_number": "42abc", "head_sha": HEAD},
            {"pr_number": "42", "head_sha": "$(id)"},
        ):
            with self.subTest(inputs=inputs):
                with patch("builtins.print") as printed:
                    code, output, pull = self.prepare(inputs)
                self.assertEqual(code, 1)
                self.assertEqual(output, "")
                pull.assert_not_called()
                message = printed.call_args.args[0]
                self.assertTrue(message.startswith("::error::"))
                for value in inputs.values():
                    self.assertNotIn(value, message)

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
        self.assertIn("pull-requests: read\n  statuses: read\n", workflow)
        self.assertIn(
            "RECONCILE: ${{ github.event_name == 'schedule' || (github.event_name == 'workflow_dispatch' && !inputs.pr_number) }}",
            workflow,
        )
        self.assertIn('--head "$HEAD" --if-changed', workflow)
        self.assertIn("PR_NUMBER: ${{ inputs.pr_number }}", workflow)
        self.assertIn("HEAD_SHA: ${{ inputs.head_sha }}", workflow)
        self.assertNotIn("github.event.pull_request", workflow)
        self.assertNotIn("pull_request_target", workflow)
        tests = (root / ".github/workflows/approve-when-fixed-tests.yml").read_text()
        self.assertIn("contents: read", tests)
        self.assertNotIn("statuses: write", tests)
        self.assertNotIn("pull_request_target", tests)


if __name__ == "__main__":
    unittest.main()
