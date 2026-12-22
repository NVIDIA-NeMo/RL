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
"""Check the PR author's self-review and post it as the `Self-review` commit status.

States (shown in the status description):
  No self-review           the author has not published a review made by review-pr-team
  Self-review found without the review-pr-team footer
                           the author has a non-empty review but none with a kind=self footer
                           (empty-body reviews, which thread replies create, don't count)
  Not accepted: <reason>   the review's footer names a harness/model/effort or skill
                           revision that skills/review-pr-team/self-review-policy.json rejects
  Not resolved: N of M     some self-review threads have no reply or are not resolved
  Resolved (M threads)     every self-review thread has a reply and is resolved

The footer is the last line in the review body that starts with `nemo-rl-review:` (backticks
around it are ignored), followed by space-separated key=value pairs, for example
kind=self harness=claude-code/2.1.330 model=claude-opus-5-5 effort=medium review-pr-team=v2
reviewed=3672697. Only reviews by the PR author with kind=self count.

A PR that changes skills/review-pr-team/, skills/contributing/ or skills/testing/ without bumping
skills/review-pr-team/REVISION (MAJOR.MINOR.PATCH) by one step gets a failing status that names
the problem instead, and the job fails.

The pure functions (parse_marker, not_accepted_reason, evaluate, revision_bump_problem) have no
GitHub dependency so other CI systems can reuse them; `main` is the GitHub Actions entry point.
A workflow_dispatch run reads the PR named by PR_NUMBER from the API; a review event reads it
from the event payload. Standard library only.
"""

from __future__ import annotations

import json
import os
import re
import sys
import urllib.error
import urllib.request
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

CONTEXT = "Self-review"
STATUS_DESCRIPTION_MAX = 140
PR_NUMBER = re.compile(r"[1-9][0-9]{0,17}")
SKILL_DIR = "skills/review-pr-team/"
# Folders the review reads; a change to any of them bumps SKILL_DIR/REVISION.
REVISION_DIRS = (SKILL_DIR, "skills/contributing/", "skills/testing/")
_FOOTER = re.compile(r"^[ \t`]*nemo-rl-review:[ \t]*(.*?)[ \t`]*$", re.M)
_REVISION = re.compile(r"v(\d+(?:\.\d+\.\d+)?)")


def parse_version(text: str | None) -> tuple[int, int, int] | None:
    """REVISION as (major, minor, patch); an old bare integer N reads as 0.N.0."""
    parts = (text or "").strip().split(".")
    if not all(p.isdigit() for p in parts) or len(parts) not in (1, 3):
        return None
    nums = [int(p) for p in parts]
    return (0, nums[0], 0) if len(nums) == 1 else (nums[0], nums[1], nums[2])


def _fmt(v: tuple[int, int, int]) -> str:
    return ".".join(map(str, v))


@dataclass
class Review:
    id: int
    author: str
    body: str
    submitted_at: str


@dataclass
class Thread:
    is_resolved: bool
    comment_count: int
    first_review_id: int | None  # The review the thread's first comment belongs to.


def parse_marker(body: str) -> dict[str, str] | None:
    """Return the key=value fields of the last `nemo-rl-review:` footer line in body."""
    found = _FOOTER.findall(body or "")
    if not found:
        return None
    return dict(part.split("=", 1) for part in found[-1].split() if "=" in part)


def not_accepted_reason(
    marker: dict[str, str], policy: dict, main_rev: tuple[int, int, int]
) -> str | None:
    """Why this self-review's footer is rejected, or None if it is accepted."""
    harness = marker.get("harness", "").split("/", 1)[0]
    models = policy["allowed_models"].get(harness)
    if models is None:
        return f"harness {harness or 'unknown'} is not allowed"
    model = marker.get("model", "unknown")
    if model not in models:
        return f"model {model} is not allowed"
    order = policy["effort_order"][harness]
    effort = marker.get("effort", "unknown")
    if effort not in order or order.index(effort) < order.index(policy["min_effort"]):
        return f"effort {effort} is below {policy['min_effort']}"
    match = _REVISION.fullmatch(marker.get("review-pr-team", ""))
    if not match:
        return "no skill revision in the footer"
    rev = parse_version(match.group(1))
    # Patch bumps never age a review; max_revision_lag counts minor versions.
    too_old = rev[0] < main_rev[0] or (
        rev[0] == main_rev[0] and main_rev[1] - rev[1] > policy["max_revision_lag"]
    )
    if too_old:
        return (
            f"review-pr-team v{_fmt(rev)} is too old (main is v{_fmt(main_rev)}); "
            "update the skill"
        )
    return None


def evaluate(
    *,
    pr_number: int,
    author: str,
    reviews: list[Review],
    threads: list[Thread],
    policy: dict,
    main_rev: tuple[int, int, int],
) -> tuple[str, str]:
    """Return (commit status state, description) for the author's self-review."""
    own = [
        r
        for r in reviews
        if r.author == author and (parse_marker(r.body) or {}).get("kind") == "self"
    ]
    if not own:
        if any(r.author == author and r.body.strip() for r in reviews):
            return (
                "failure",
                "Self-review found without the review-pr-team footer — rerun "
                f"/review-pr-team {pr_number} in a fresh Claude Code, Codex or Devin session",
            )
        return (
            "failure",
            f"No self-review — run /review-pr-team {pr_number} in a fresh Claude Code, Codex or Devin session",
        )
    latest = max(own, key=lambda r: r.submitted_at)
    reason = not_accepted_reason(parse_marker(latest.body), policy, main_rev)
    if reason:
        return "failure", f"Not accepted: {reason}"[:STATUS_DESCRIPTION_MAX]
    ids = {r.id for r in own}
    mine = [t for t in threads if t.first_review_id in ids]
    open_ = [t for t in mine if not t.is_resolved or t.comment_count < 2]
    if open_:
        return (
            "failure",
            f"Not resolved: {len(open_)} of {len(mine)} threads open or unanswered",
        )
    return "success", f"Resolved ({len(mine)} threads)"


def revision_bump_problem(
    changed_files: list[str],
    base_rev: tuple[int, int, int] | None,
    head_rev: tuple[int, int, int] | None,
) -> str | None:
    """A PR that changes a folder the review reads must bump REVISION by exactly one step."""
    touched = sorted(
        {d for d in REVISION_DIRS for f in changed_files if f.startswith(d)}
    )
    if not touched:
        return None
    base = base_rev or (0, 0, 0)
    major, minor, patch = base
    steps = [(major, minor, patch + 1), (major, minor + 1, 0), (major + 1, 0, 0)]
    if head_rev in steps:
        return None
    return (
        f"This PR changes {', '.join(touched)} but {SKILL_DIR}REVISION is "
        f"{_fmt(head_rev) if head_rev else 'missing or unreadable'}; set it to one of "
        f"{', '.join(map(_fmt, steps))} (base is {_fmt(base)}; see Skill revision in "
        f"{SKILL_DIR}SKILL.md for which)."
    )


class GitHub:
    def __init__(self, repo: str, token: str):
        self.repo = repo
        self.token = token

    def call(self, method: str, url: str, body: dict | None = None, raw: bool = False):
        if not url.startswith("https://"):
            url = f"https://api.github.com/repos/{self.repo}{url}"
        req = urllib.request.Request(
            url,
            method=method,
            data=json.dumps(body).encode() if body is not None else None,
            headers={
                "Authorization": f"Bearer {self.token}",
                "Accept": "application/vnd.github.raw"
                if raw
                else "application/vnd.github+json",
            },
        )
        with urllib.request.urlopen(req) as resp:
            data = resp.read()
        if raw:
            return data.decode()
        return json.loads(data) if data else None

    def pages(self, path: str) -> list:
        out, page = [], 1
        while True:
            sep = "&" if "?" in path else "?"
            batch = self.call("GET", f"{path}{sep}per_page=100&page={page}")
            out += batch
            if len(batch) < 100:
                return out
            page += 1

    def threads(self, number: int) -> list[Thread]:
        owner, name = self.repo.split("/")
        query = """query($owner:String!,$name:String!,$number:Int!,$cursor:String){
          repository(owner:$owner,name:$name){pullRequest(number:$number){
          reviewThreads(first:100,after:$cursor){pageInfo{hasNextPage endCursor}
          nodes{isResolved comments(first:1){totalCount nodes{pullRequestReview{databaseId}}}}}}}}"""
        out, cursor = [], None
        while True:
            data = self.call(
                "POST",
                "https://api.github.com/graphql",
                {
                    "query": query,
                    "variables": {
                        "owner": owner,
                        "name": name,
                        "number": number,
                        "cursor": cursor,
                    },
                },
            )
            conn = data["data"]["repository"]["pullRequest"]["reviewThreads"]
            for n in conn["nodes"]:
                first = n["comments"]["nodes"]
                review = (first[0].get("pullRequestReview") or {}) if first else {}
                out.append(
                    Thread(
                        n["isResolved"],
                        n["comments"]["totalCount"],
                        review.get("databaseId"),
                    )
                )
            if not conn["pageInfo"]["hasNextPage"]:
                return out
            cursor = conn["pageInfo"]["endCursor"]


def _read_rev(text: str | None) -> tuple[int, int, int] | None:
    return parse_version(text)


def _rev_at(gh: GitHub, ref: str) -> tuple[int, int, int] | None:
    """The skill REVISION at a commit, read as data; None when the file doesn't exist there."""
    try:
        return _read_rev(
            gh.call("GET", f"/contents/{SKILL_DIR}REVISION?ref={ref}", raw=True)
        )
    except urllib.error.HTTPError as err:
        if err.code != 404:
            raise
        return None


def load_pr(gh: GitHub, env: Mapping[str, str]) -> dict:
    """The PR to check: from the API for a dispatch, else from the review event's payload."""
    if env.get("GITHUB_EVENT_NAME") != "workflow_dispatch":
        return json.loads(Path(env["GITHUB_EVENT_PATH"]).read_text())["pull_request"]
    number = env.get("PR_NUMBER", "")
    if not PR_NUMBER.fullmatch(number):
        raise ValueError("Input pr_number must be a pull request number.")
    return gh.call("GET", f"/pulls/{number}")


def _revision_problem(gh: GitHub, number: int, base: str, head: str) -> str | None:
    """Check that the PR bumps the skill REVISION when it changes a folder the review reads.

    Args:
        gh: GitHub client for the repository.
        number: The pull request number.
        base: The PR's base commit SHA.
        head: The PR's head commit SHA.

    Returns:
        What is wrong with the PR's REVISION, or None when the bump is right or not needed.
    """
    changed = [f["filename"] for f in gh.pages(f"/pulls/{number}/files")]
    base_rev = head_rev = None
    if any(f.startswith(REVISION_DIRS) for f in changed):
        base_rev = _rev_at(gh, base)
        head_rev = _rev_at(gh, head)
    return revision_bump_problem(changed, base_rev, head_rev)


def _self_review_status(gh: GitHub, number: int, author: str) -> tuple[str, str]:
    """Evaluate the PR author's self-review against the checked-out policy and REVISION.

    Args:
        gh: GitHub client for the repository.
        number: The pull request number.
        author: The login of the PR author.

    Returns:
        The (commit status state, description) that `evaluate` gives for the PR.
    """
    policy = json.loads(Path(SKILL_DIR, "self-review-policy.json").read_text())
    main_rev_path = Path(SKILL_DIR, "REVISION")
    main_rev = _read_rev(
        main_rev_path.read_text() if main_rev_path.exists() else None
    ) or (0, 0, 0)
    reviews = [
        Review(
            r["id"],
            (r.get("user") or {}).get("login", ""),
            r.get("body") or "",
            r.get("submitted_at") or "",
        )
        for r in gh.pages(f"/pulls/{number}/reviews")
    ]
    return evaluate(
        pr_number=number,
        author=author,
        reviews=reviews,
        threads=gh.threads(number),
        policy=policy,
        main_rev=main_rev,
    )


def main() -> int:
    """Post the `Self-review` status on the PR head; a wrong REVISION bump posts failure.

    Returns:
        The exit code: 1 for an invalid pr_number input or a wrong REVISION bump, else 0.
    """
    gh = GitHub(os.environ["REPO"], os.environ["GITHUB_TOKEN"])
    try:
        pr = load_pr(gh, os.environ)
    except ValueError as err:
        print(f"::error::{err}")
        return 1
    number, head, author = pr["number"], pr["head"]["sha"], pr["user"]["login"]
    problem = _revision_problem(gh, number, pr["base"]["sha"], head)
    if problem:
        state, description = "failure", problem[:STATUS_DESCRIPTION_MAX]
    else:
        state, description = _self_review_status(gh, number, author)
    run_url = f"{os.environ.get('GITHUB_SERVER_URL', 'https://github.com')}/{gh.repo}/actions/runs/{os.environ.get('GITHUB_RUN_ID', '')}"
    gh.call(
        "POST",
        f"/statuses/{head}",
        {
            "state": state,
            "description": description,
            "context": CONTEXT,
            "target_url": run_url,
        },
    )
    print(f"{CONTEXT}: {state} — {description}")
    if problem:
        print(f"::error title=review-pr-team REVISION::{problem}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
