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
"""Publish the approval gate on the live PR head using default-branch policy."""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import sys
import urllib.request
from collections.abc import Mapping
from pathlib import Path
from typing import Any

CONTEXT = "approve-when-fixed approval gate"
HOLD_LABEL = "approve-when-fixed"
APP_ID = 4220094
APP_SLUG = "nemo-autobot-upstream"
ROW_NAME = re.compile(r"Autobot approve-when-fixed approval #([1-9][0-9]*)")
SWEEP_LIMIT = 16
SWEEP_RESERVE = 4
SWEEP_QUERY = """
query($owner: String!, $name: String!, $context: String!, $cursor: String) {
  repository(owner: $owner, name: $name) {
    pullRequests(states: OPEN, first: 100, after: $cursor) {
      pageInfo { hasNextPage endCursor }
      nodes {
        headRefOid
        labels(first: 100) { nodes { name } }
        commits(last: 1) {
          nodes { commit { oid status { context(name: $context) { state } } } }
        }
      }
    }
  }
}
"""


def is_session_row(row: dict[str, Any]) -> bool:
    """Match the public producer identity and its complete session-row name."""
    return (
        row["app"]["id"] == APP_ID
        and row["app"]["slug"] == APP_SLUG
        and ROW_NAME.fullmatch(row["name"]) is not None
    )


def evaluate(
    *, number: int, head: str, labels: set[str], rows: list[dict[str, Any]]
) -> tuple[str, str]:
    """Require the newest matching current-head session row to succeed."""
    if HOLD_LABEL not in labels:
        return "success", "No approve-when-fixed hold"
    matching = [
        row
        for row in rows
        if is_session_row(row)
        and row["name"] == f"Autobot approve-when-fixed approval #{number}"
        and row["head_sha"] == head
    ]
    if not matching:
        return "pending", "Waiting for the approve-when-fixed session"
    # Check-run responses have no created_at; IDs order run creation, not updates.
    newest = max(matching, key=lambda row: row["id"])
    if newest["status"] == "completed" and newest["conclusion"] == "success":
        return "success", "The approve-when-fixed session is complete"
    return "pending", "Waiting for the approve-when-fixed session to succeed"


class GitHub:
    """Read public PR facts and write only the explicit head's commit status."""

    def __init__(self, *, repo: str, credential: str) -> None:
        self.repo = repo
        self.credential = credential

    def call(self, method: str, path: str, body: dict[str, Any] | None = None) -> Any:
        """Call the repository API with a finite network deadline."""
        request = urllib.request.Request(
            f"https://api.github.com/repos/{self.repo}{path}",
            method=method,
            data=json.dumps(body).encode() if body is not None else None,
            headers={
                "Authorization": f"Bearer {self.credential}",
                "Accept": "application/vnd.github+json",
                "X-GitHub-Api-Version": "2022-11-28",
            },
        )
        with urllib.request.urlopen(request, timeout=30) as response:
            return json.load(response)

    def graphql(self, query: str, variables: dict[str, Any]) -> Any:
        """Run one read-only GraphQL query and fail on any reported error."""
        request = urllib.request.Request(
            "https://api.github.com/graphql",
            method="POST",
            data=json.dumps({"query": query, "variables": variables}).encode(),
            headers={"Authorization": f"Bearer {self.credential}"},
        )
        with urllib.request.urlopen(request, timeout=30) as response:
            result = json.load(response)
        if result.get("errors"):
            raise RuntimeError(f"GraphQL query failed: {result['errors']}")
        return result["data"]

    def open_pr_gates(self) -> list[dict[str, Any]]:
        """Read every open PR head with its labels and latest gate state."""
        owner, name = self.repo.split("/")
        result = []
        cursor = None
        while True:
            page = self.graphql(
                SWEEP_QUERY,
                {"owner": owner, "name": name, "context": CONTEXT, "cursor": cursor},
            )["repository"]["pullRequests"]
            result.extend(gate_facts(pr) for pr in page["nodes"])
            if not page["pageInfo"]["hasNextPage"]:
                return result
            cursor = page["pageInfo"]["endCursor"]

    def rows(self, head: str) -> list[dict[str, Any]]:
        """Read all attempts, including older runs sharing the same name."""
        result = []
        page = 1
        while True:
            batch = self.call(
                "GET",
                f"/commits/{head}/check-runs?filter=all&per_page=100&page={page}",
            )["check_runs"]
            result.extend(batch)
            if len(batch) < 100:
                return result
            page += 1

    def pull(self, number: int) -> dict[str, Any]:
        """Read one PR named by a dispatched pull request event."""
        return self.call("GET", f"/pulls/{number}")

    def open_prs(self) -> list[dict[str, Any]]:
        """Read every open PR so a shared commit status covers every hold."""
        result = []
        page = 1
        while True:
            batch = self.call("GET", f"/pulls?state=open&per_page=100&page={page}")
            result.extend(batch)
            if len(batch) < 100:
                return result
            page += 1

    def state(self, head: str) -> str | None:
        """Read the latest gate state without consuming the status-write quota."""
        page = 1
        while True:
            batch = self.call(
                "GET", f"/commits/{head}/status?per_page=100&page={page}"
            )["statuses"]
            for status in batch:
                if status["context"] == CONTEXT:
                    return status["state"]
            if len(batch) < 100:
                return None
            page += 1

    def post(self, *, head: str, state: str, description: str, run_url: str) -> None:
        """Attach the named status to the PR head, never the job's base SHA."""
        self.call(
            "POST",
            f"/statuses/{head}",
            {
                "state": state,
                "context": CONTEXT,
                "description": description,
                "target_url": run_url,
            },
        )


def gate_facts(pr: dict[str, Any]) -> dict[str, Any]:
    """Flatten one GraphQL PR node; a gate read from another commit counts as absent."""
    gate = None
    for node in pr["commits"]["nodes"]:
        commit = node["commit"]
        context = (commit["status"] or {}).get("context")
        if context is not None and commit["oid"] == pr["headRefOid"]:
            gate = context["state"].lower()
    return {
        "head": pr["headRefOid"],
        "labels": {label["name"] for label in pr["labels"]["nodes"]},
        "gate": gate,
    }


def sweep_heads(
    prs: list[dict[str, Any]], *, limit: int, rng: random.Random
) -> list[str]:
    """Sample held and stale heads at random, reserving slots for unheld repairs."""
    held = sorted({pr["head"] for pr in prs if HOLD_LABEL in pr["labels"]})
    rest = sorted(
        {pr["head"] for pr in prs if pr["gate"] != "success"}.difference(held)
    )
    rng.shuffle(held)
    rng.shuffle(rest)
    held_slots = min(len(held), limit - min(SWEEP_RESERVE, len(rest)))
    return held[:held_slots] + rest[: limit - held_slots]


def holds(prs: list[dict[str, Any]], head: str) -> dict[int, set[str]]:
    """Capture each open PR on this SHA and its approval-hold membership."""
    return {
        pr["number"]: {HOLD_LABEL}
        if any(label["name"] == HOLD_LABEL for label in pr["labels"])
        else set()
        for pr in prs
        if pr["state"] == "open" and pr["head"]["sha"] == head
    }


def shared_state(
    *, head: str, snapshot: dict[int, set[str]], rows: list[dict[str, Any]]
) -> tuple[str, str]:
    """Require every PR sharing the commit to release its own hold."""
    for number, labels in snapshot.items():
        state, _ = evaluate(number=number, head=head, labels=labels, rows=rows)
        if state != "success":
            return "pending", f"Waiting for the approve-when-fixed session on #{number}"
    return "success", "All approve-when-fixed holds on this head are released"


def refresh(gh: GitHub, *, head: str, run_url: str, if_changed: bool = False) -> None:
    """Invalidate before reads, then reconcile all PRs on the immutable head."""
    if if_changed:
        snapshot = holds(gh.open_prs(), head)
        rows = gh.rows(head) if any(snapshot.values()) else []
        expected, _ = shared_state(head=head, snapshot=snapshot, rows=rows)
        if gh.state(head) == expected:
            return
    gh.post(
        head=head,
        state="pending",
        description="Checking approve-when-fixed holds",
        run_url=run_url,
    )
    snapshot = holds(gh.open_prs(), head)
    rows = gh.rows(head) if any(snapshot.values()) else []
    current = holds(gh.open_prs(), head)
    if current != snapshot:
        raise RuntimeError(
            "The PR holds changed during evaluation; a later refresh will retry"
        )
    state, description = shared_state(head=head, snapshot=current, rows=rows)
    if state == "success" and any(current.values()):
        # Recheck generations before success; creation and publication are asynchronous.
        state, description = shared_state(
            head=head, snapshot=current, rows=gh.rows(head)
        )
    gh.post(head=head, state=state, description=description, run_url=run_url)
    print(f"{head}: {CONTEXT}: {state}: {description}")


def dispatch_inputs(env: Mapping[str, str]) -> tuple[int | None, str]:
    """Validate the optional pr_number and head_sha inputs; errors never echo a value."""
    number = env.get("PR_NUMBER", "")
    head = env.get("HEAD_SHA", "")
    if number and re.fullmatch(r"[1-9][0-9]{0,17}", number) is None:
        raise ValueError("Input pr_number must be a pull request number.")
    if head and re.fullmatch(r"[0-9a-f]{40}", head) is None:
        raise ValueError("Input head_sha must be a full 40-character commit SHA.")
    return (int(number) if number else None), head


def event_heads(
    event_name: str,
    event: dict[str, Any],
    gh: GitHub,
    *,
    pr_number: int | None = None,
    head_sha: str = "",
    rng: random.Random | None = None,
) -> list[str]:
    """Route events without retargeting an old event to a different head.

    A dispatch with ``pr_number`` is a pull request event: it refreshes the
    event's ``head_sha``, or the PR's current head when the event names none.
    Only the scheduled sweep uses ``rng``; without one it draws a fresh seed
    from ``os.urandom``.
    """
    if event_name == "workflow_dispatch" and pr_number is not None:
        pr = gh.pull(pr_number)
        heads = [head_sha or pr["head"]["sha"]]
    elif event_name == "check_run":
        row = event["check_run"]
        heads = [row["head_sha"]] if is_session_row(row) else []
    elif event_name == "schedule":
        heads = sweep_heads(
            gh.open_pr_gates(),
            limit=SWEEP_LIMIT,
            rng=rng or random.Random(os.urandom(16)),
        )
    elif event_name == "workflow_dispatch":
        heads = sorted({pr["head"]["sha"] for pr in gh.open_prs()})
    else:
        raise ValueError(f"Unsupported event: {event_name}")
    if any(re.fullmatch(r"[0-9a-f]{40}", head) is None for head in heads):
        raise ValueError("Invalid PR head")
    if len(heads) > 256:
        raise ValueError("More than 256 distinct PR heads require reconciliation")
    return heads


def main() -> int:
    """Prepare event heads or reconcile one head under its job concurrency lock."""
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--heads", action="store_true")
    group.add_argument("--head")
    parser.add_argument("--if-changed", action="store_true")
    args = parser.parse_args()
    gh = GitHub(repo=os.environ["REPO"], credential=os.environ["GITHUB_TOKEN"])
    if args.heads:
        try:
            pr_number, head_sha = dispatch_inputs(os.environ)
        except ValueError as err:
            print(f"::error::{err}")
            return 1
        event = json.loads(Path(os.environ["GITHUB_EVENT_PATH"]).read_text())
        heads = event_heads(
            os.environ["GITHUB_EVENT_NAME"],
            event,
            gh,
            pr_number=pr_number,
            head_sha=head_sha,
        )
        with Path(os.environ["GITHUB_OUTPUT"]).open("a") as output:
            output.write(f"heads={json.dumps(heads)}\n")
        return 0
    if re.fullmatch(r"[0-9a-f]{40}", args.head) is None:
        raise ValueError("Invalid PR head")
    run_url = f"{os.environ['GITHUB_SERVER_URL']}/{gh.repo}/actions/runs/{os.environ['GITHUB_RUN_ID']}"
    refresh(gh, head=args.head, run_url=run_url, if_changed=args.if_changed)
    return 0


if __name__ == "__main__":
    sys.exit(main())
