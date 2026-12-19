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

Only NVIDIA-NeMo members need a self-review. Other authors get a passing status.

Member results (shown in the status description):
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

Also fails the job when a PR changes skills/review-pr-team/, skills/contributing/ or
skills/testing/ without bumping skills/review-pr-team/REVISION (MAJOR.MINOR.PATCH) by one step.

The pure functions (parse_marker, not_accepted_reason, evaluate, revision_bump_problem) have no
GitHub dependency so other CI systems can reuse them; `main` is the GitHub Actions entry point.
Standard library only.
"""

from __future__ import annotations

import json
import os
import re
import sys
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path

CONTEXT = "Self-review"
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
        return "failure", f"Not accepted: {reason}"[:140]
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

    def graphql_nodes(self, query: str, *, number: int | None = None) -> list[dict]:
        owner, name = self.repo.split("/")
        variables: dict[str, str | int] = {"owner": owner, "name": name}
        if number is not None:
            variables["number"] = number
        nodes = []
        while True:
            data = self.call(
                "POST",
                "https://api.github.com/graphql",
                {"query": query, "variables": variables},
            )
            if data.get("errors"):
                raise RuntimeError("GitHub could not return complete pull request data")
            repo = data["data"]["repository"]
            conn = (
                repo["pullRequests"]
                if number is None
                else repo["pullRequest"]["reviewThreads"]
            )
            nodes.extend(conn["nodes"])
            if not conn["pageInfo"]["hasNextPage"]:
                return nodes
            variables["cursor"] = conn["pageInfo"]["endCursor"]

    def open_prs(self, head: str) -> list[int]:
        # Both workflow_run.pull_requests and the commit's associated PRs can omit forks.
        query = """query($owner:String!,$name:String!,$cursor:String){
          repository(owner:$owner,name:$name){pullRequests(first:100,states:OPEN,after:$cursor){
          pageInfo{hasNextPage endCursor} nodes{number headRefOid}}}}"""
        return [
            pr["number"] for pr in self.graphql_nodes(query) if pr["headRefOid"] == head
        ]

    def threads(self, number: int) -> list[Thread]:
        query = """query($owner:String!,$name:String!,$number:Int!,$cursor:String){
          repository(owner:$owner,name:$name){pullRequest(number:$number){
          reviewThreads(first:100,after:$cursor){pageInfo{hasNextPage endCursor}
          nodes{isResolved comments(first:1){totalCount nodes{pullRequestReview{databaseId}}}}}}}}"""
        out = []
        for n in self.graphql_nodes(query, number=number):
            first = n["comments"]["nodes"]
            review = (first[0].get("pullRequestReview") or {}) if first else {}
            out.append(
                Thread(
                    n["isResolved"],
                    n["comments"]["totalCount"],
                    review.get("databaseId"),
                )
            )
        return out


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


def check_revision(gh: GitHub, pr: dict) -> int:
    number, head = pr["number"], pr["head"]["sha"]
    changed = [f["filename"] for f in gh.pages(f"/pulls/{number}/files")]
    base_rev = head_rev = None
    if any(f.startswith(REVISION_DIRS) for f in changed):
        base_rev = _rev_at(gh, pr["base"]["sha"])
        head_rev = _rev_at(gh, head)
    problem = revision_bump_problem(changed, base_rev, head_rev)
    if problem:
        print(f"::error title=review-pr-team REVISION::{problem}")
        return 1
    return 0


def is_member(gh: GitHub, author: str) -> bool:
    """Use the broker's members:read token so private memberships count too."""
    if not gh.token:
        raise RuntimeError("Missing organization membership token")
    login = urllib.parse.quote(author, safe="")
    try:
        membership = gh.call(
            "GET", f"https://api.github.com/orgs/NVIDIA-NeMo/memberships/{login}"
        )
    except urllib.error.HTTPError as err:
        if err.code != 404:
            raise
        return False
    if membership["state"] not in ("active", "pending"):
        raise ValueError("Unknown organization membership state")
    return membership["state"] == "active"


def review_status(gh: GitHub, pr: dict) -> tuple[str, str]:
    number, author = pr["number"], pr["user"]["login"]
    if not is_member(GitHub(gh.repo, os.environ["MEMBERS_TOKEN"]), author):
        return "success", "Self-review is optional for external contributors"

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


def post_status(gh: GitHub, head: str, *, state: str, description: str) -> None:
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


def head_status(gh: GitHub, head: str) -> tuple[str, str] | None:
    # An exempt PR must never clear another PR's failure on the same commit.
    numbers = gh.open_prs(head)
    result = None
    for number in numbers:
        pr = gh.call("GET", f"/pulls/{number}")
        if pr["state"] != "open" or pr["head"]["sha"] != head:
            continue
        state, description = review_status(gh, pr)
        if state == "failure":
            if len(numbers) > 1:
                description = f"PR #{number}: {description}"[:140]
            return state, description
        result = state, description
    if result and len(numbers) > 1:
        return "success", "All PRs sharing this commit meet the self-review policy"
    return result


def publish(gh: GitHub, head: str) -> None:
    if not re.fullmatch(r"[0-9a-f]{40}", head):
        raise ValueError("Expected a commit SHA")
    try:
        result = head_status(gh, head)
    except (urllib.error.URLError, TimeoutError, RuntimeError, ValueError, KeyError):
        post_status(
            gh,
            head,
            state="error",
            description="Could not verify self-review. See run logs.",
        )
        raise
    if result is None:
        print("No open PR still points to this commit")
        return
    state, description = result
    post_status(gh, head, state=state, description=description)


def event_heads(run: dict) -> list[str]:
    """Refresh both commits when a push moves a PR off a shared head."""
    head = run["head_sha"]
    if not re.fullmatch(r"[0-9a-f]{40}", head):
        raise ValueError("Expected a commit SHA")
    if run["event"] == "pull_request_target":
        previous = re.fullmatch(
            r"Self-review PR [0-9]+ from ([0-9a-f]{40})", run["display_title"]
        )
        if previous and previous[1] != head:
            return [head, previous[1]]
    return [head]


def main() -> int:
    event = json.loads(Path(os.environ["GITHUB_EVENT_PATH"]).read_text())
    if sys.argv[1:] == ["--heads"]:
        heads = event_heads(event["workflow_run"])
        with open(os.environ["GITHUB_OUTPUT"], "a") as output:
            print(f"heads={json.dumps(heads)}", file=output)
        return 0

    gh = GitHub(os.environ["REPO"], os.environ["GITHUB_TOKEN"])
    if os.environ["GITHUB_EVENT_NAME"] == "workflow_run":
        head = os.environ["HEAD"]
        if head not in event_heads(event["workflow_run"]):
            raise ValueError("Commit does not belong to this workflow run")
        publish(gh, head)
        return 0
    return check_revision(gh, event["pull_request"])


if __name__ == "__main__":
    sys.exit(main())
