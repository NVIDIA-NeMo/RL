# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

"""Verify credential boundaries at RL workflow call sites."""

import json
import os
import re
import subprocess
from collections.abc import Iterator
from pathlib import Path

import pytest
import yaml

GITHUB = Path(__file__).resolve().parents[2] / ".github"
TEMPLATES = "NVIDIA-NeMo/FW-CI-templates/.github/workflows"
ROSTER = "NVIDIA_MANAGEMENT_ORG_PAT"
DISPATCH = "NVSKILLS_CI_DISPATCH_TOKEN"
EXCEPTIONS = {
    "community-bot.yml": (
        "community-bot",
        f"{TEMPLATES}/_community_bot.yml",
        {"BOT_KEY": "BOT_KEY"},
    ),
    "cicd-main.yml": (
        "org-member-pre-flight",
        f"{TEMPLATES}/_cicd_preflight.yml",
        {ROSTER: ROSTER},
    ),
    "cicd-approve-test-queue.yml": (
        "approve-test-queue",
        f"{TEMPLATES}/_test_approval_queue.yml",
        {ROSTER: ROSTER, "PAT": "PAT"},
    ),
    "validate-codeowners-membership.yml": (
        "validate-codeowners-membership",
        f"{TEMPLATES}/_validate_codeowners_membership.yml",
        {"ROSTER_TOKEN": ROSTER},
    ),
    "request-nvskills-ci.yml": (
        "request",
        "NVIDIA/skills/.github/workflows/team-request.yml",
        {DISPATCH: DISPATCH},
    ),
}
SECRET_ACCESS = re.compile(
    r"""\bsecrets\b(?:\s*\.\s*(\w+)|\s*\[\s*['"](\w+)['"]\s*\])?""", re.IGNORECASE
)


def _load(path: Path) -> dict:
    """Read workflow keys and GitHub expression strings without YAML boolean coercion."""
    return yaml.load(path.read_text(), Loader=yaml.BaseLoader)


def _restricted_credentials(node: dict | list | str) -> Iterator[str]:
    """Find bulk secret access and credentials reserved for an explicit call site."""
    if isinstance(node, dict):
        if node.get("secrets") == "inherit":
            yield "secrets: inherit"
        for value in node.values():
            yield from _restricted_credentials(value)
    elif isinstance(node, list):
        for value in node:
            yield from _restricted_credentials(value)
    elif isinstance(node, str):
        for expression in re.findall(r"\$\{\{(.*?)\}\}", node, flags=re.DOTALL):
            for match in SECRET_ACCESS.finditer(expression):
                name = (match[1] or match[2] or "").upper()
                if not name:
                    yield "unqualified or dynamic secrets reference"
                elif (
                    "PAT" in name.split("_")
                    or "PERSONAL_ACCESS_TOKEN" in name
                    or name
                    in {
                        DISPATCH,
                        "BOT_KEY",
                        "PR_APP_PRIVATE_KEY",
                        "PR_AUTOMATION_SIGNING_KEY",
                    }
                ):
                    yield name


def test_external_credentials_are_scoped_to_their_callers() -> None:
    """Limit the legacy App and external credentials to their designated calls."""
    workflows = GITHUB / "workflows"
    definitions = {path: _load(path) for path in workflows.glob("*.y*ml")}
    for filename, (job_id, callee, bindings) in EXCEPTIONS.items():
        path = workflows / filename
        definition = definitions[path]
        jobs = definition["jobs"]
        job = jobs[job_id]
        assert job["uses"].split("@")[0] == callee
        remaining = job["secrets"].copy()
        for parameter, secret in bindings.items():
            assert remaining.pop(parameter) == "${{ secrets." + secret + " }}"
        definitions[path] = {
            **definition,
            "jobs": {**jobs, job_id: {**job, "secrets": remaining}},
        }
    definitions.update(
        {path: _load(path) for path in (GITHUB / "actions").rglob("action.y*ml")}
    )
    violations = [
        f"{path.name}: {error}"
        for path, doc in definitions.items()
        for error in _restricted_credentials(doc)
    ]
    assert not violations, "\n".join(violations)


def test_community_bot_preserves_project_intake() -> None:
    """Preserve RL's issue and comment intake, membership checks and direct project write."""
    workflow = _load(GITHUB / "workflows/community-bot.yml")
    assert workflow["on"] == {
        "issues": {"types": ["opened", "edited", "reopened", "closed", "deleted"]},
        "issue_comment": {"types": ["created", "edited", "deleted"]},
    }
    job = workflow["jobs"]["community-bot"]
    assert job["uses"] == (
        f"{TEMPLATES}/_community_bot.yml@98ea77e930f3e1b0f97a1ce5255e12c407e9d0d4"
    )
    assert job["with"] == {
        "community_project_id": "${{ vars.COMMUNITY_PROJECT_ID }}",
        "app-id": "${{ vars.BOT_ID }}",
    }
    assert job["secrets"] == {"BOT_KEY": "${{ secrets.BOT_KEY }}"}


def test_guardwords_uses_only_the_deploy_key_after_mirror_verification() -> None:
    """Require the scanner to use the head commit verified against the PR metadata."""
    workflow = _load(GITHUB / "workflows/guardwords-check.yml")
    assert workflow["on"] == {"push": {"branches": ["pull-request/[0-9]+"]}}
    source = workflow["jobs"]["pr_info"]
    assert source["outputs"]["head_sha"] == "${{ github.sha }}"
    (verify,) = [
        step for step in source["steps"] if "PR_HEAD_SHA" in step.get("env", {})
    ]
    assert (
        verify["env"]["PR_HEAD_SHA"]
        == "${{ fromJSON(steps.pr.outputs.pr-info).head.sha }}"
    )
    assert verify["run"].strip() == 'test "$PR_HEAD_SHA" = "$GITHUB_SHA"'
    assert "if" not in verify and "continue-on-error" not in verify
    scan = workflow["jobs"]["guardwords-check"]
    assert scan["needs"] == "pr_info"
    assert "if" not in scan
    assert scan["uses"].split("@")[0] == f"{TEMPLATES}/_guardwords_check.yml"
    assert scan["with"]["head-sha"] == "${{ needs.pr_info.outputs.head_sha }}"
    assert scan["secrets"] == {
        "GUARDWORDS_DEPLOY_KEY": "${{ secrets.GUARDWORDS_DEPLOY_KEY }}"
    }


def test_reviewer_operations_use_the_pr_app() -> None:
    """Start team requests from mirror CI and keep signing keys in pr-automation."""
    workflow = _load(GITHUB / "workflows/suggest-reviewers.yml")
    ci = _load(GITHUB / "workflows/cicd-main.yml")
    assert workflow["on"] == {
        "workflow_run": {
            "workflows": [ci["name"]],
            "types": ["in_progress"],
            "branches": ["pull-request/**"],
        }
    }
    requests = workflow["jobs"]["suggest-reviewers"]
    assert requests["if"] == "github.event.workflow_run.event == 'push'"
    membership = _load(GITHUB / "workflows/validate-codeowners-membership.yml")["jobs"][
        "validate-codeowners-membership"
    ]
    assert requests["with"] == membership["with"] == {"protected-pr-app": "true"}
    alerts = {"SLACK_TEAM_CHANNEL_WEBHOOK": "${{ secrets.SLACK_TEAM_CHANNEL_WEBHOOK }}"}
    assert requests["secrets"] == alerts
    assert membership["secrets"] == {
        **alerts,
        "ROSTER_TOKEN": "${{ secrets.NVIDIA_MANAGEMENT_ORG_PAT }}",
    }


def test_release_jobs_get_the_release_key_from_the_protected_environment() -> None:
    """Keep the release App key out of caller bindings and all publishing jobs in rl-release."""
    release = _load(GITHUB / "workflows/release.yaml")["jobs"]
    freeze = _load(GITHUB / "workflows/release-freeze.yml")["jobs"]["code-freeze"]
    for job in (freeze, release["bump"], release["finalize"]):
        assert job["with"]["release-environment"] == "rl-release"
        assert "RELEASE_APP_PRIVATE_KEY" not in job.get("secrets", {})
    assert freeze["with"]["freeze-source-branch"] == "main"
    docs = _load(GITHUB / "workflows/release-docs.yml")["jobs"]["publish-docs"]
    assert docs["environment"]["name"] == "rl-release"


def test_docs_publishers_forward_only_named_production_credentials() -> None:
    """Keep both documentation callers in sync with the credentials used by the publisher."""
    workflows = GITHUB / "workflows"
    docs = _load(workflows / "release-docs.yml")
    publish = docs["jobs"]["publish-docs"]
    assert publish["if"] == "${{ !inputs.dry-run }}"
    declared = set(docs["on"]["workflow_call"]["secrets"])
    action_inputs = publish["steps"][0]["with"].values()
    consumed = {
        match[1]
        for value in action_inputs
        if (match := re.fullmatch(r"\$\{\{ secrets\.(\w+) \}\}", value))
    }
    assert len(consumed) == 8
    assert declared == consumed
    nightly = _load(workflows / "release-nightly-docs.yml")["jobs"]["call-release-docs"]
    release = _load(workflows / "release.yaml")["jobs"]["docs"]
    assert (
        nightly["if"]
        == "github.repository == 'NVIDIA-NeMo/RL' && github.ref == 'refs/heads/main'"
    )
    assert nightly["secrets"] == {
        name: "${{ secrets." + name + " }}" for name in declared
    }
    assert release["secrets"] == {
        name: "${{ github.event_name == 'workflow_dispatch' && !inputs.dry-run && secrets."
        + name
        + " || '' }}"
        for name in declared
    }


def _run_retry_step(tmp_path: Path, name: str, **env: str) -> str:
    """Run a workflow shell step against the fixture comment pages and queue state."""
    workflow = _load(GITHUB / "workflows/merge-queue-retry.yml")
    retry = workflow["jobs"]["requeue-pr"]
    steps = {step["name"]: step for step in retry["steps"]}
    environment = {
        **os.environ,
        **retry["env"],
        "REQUEUE_MUTATION": steps["Requeue Pull Request"]["env"]["REQUEUE_MUTATION"],
        "FIXTURE": str(tmp_path),
        "GITHUB_OUTPUT": str(tmp_path / "outputs"),
        "GITHUB_REPOSITORY": "fixture/rl",
        "GITHUB_RUN_ID": "10001",
        "PR_NUMBER": "1",
        "PR_HEAD_SHA": "a" * 40,
        "PR_NODE_ID": "PR_fixture",
        "DEQUEUE_ID": "RMQE_timeout",
        "RETRY_COUNT": "3",
        **env,
    }
    fixture_api = """
      gh() {
        case "$*" in
          "api --paginate repos/fixture/rl/issues/1/comments?per_page=100") jq -c '.[]' "$FIXTURE/pages.json" ;;
          "api repos/fixture/rl/issues/1/comments --input - --silent") cat ;;
          "api graphql -f id=$PR_NODE_ID -f query=$QUEUE_QUERY") cat "$FIXTURE/queue.json" ;;
          "api graphql -f id=$PR_NODE_ID -f head=$PR_HEAD_SHA -f query=$REQUEUE_MUTATION")
            echo enqueue >> "$FIXTURE/mutations"
            cat "$FIXTURE/enqueue.json" ;;
          *) return 2 ;;
        esac
      }
    """
    return subprocess.check_output(
        ["bash", "-euo", "pipefail", "-c", fixture_api + steps[name]["run"]],
        env=environment,
        text=True,
    ).strip()


def test_merge_queue_retries_use_authenticated_paginated_records(
    tmp_path: Path,
) -> None:
    """Accept only original App records, count each run once and enforce the budget."""

    def record(comment_id: int, user: int, app: int, body: str) -> dict:
        """Build an unedited issue comment with independent author and GitHub App identities."""
        return {
            "id": comment_id,
            "user": {"id": user},
            "performed_via_github_app": {"id": app},
            "created_at": "2026-11-01",
            "updated_at": "2026-11-01",
            "body": body,
        }

    new_text = json.loads(_run_retry_step(tmp_path, "Add retry comment"))["body"]
    legacy_text = "🔄 Auto-retry attempt {}: PR was removed from merge queue, automatically requeuing..."
    pages = [
        [record(1, 220789390, 1605575, legacy_text.format(2))],
        [
            record(2, 220789390, 1605575, legacy_text.format(3)),
            record(3, 999, 5919753, new_text),
            record(4, 361102006, 999, new_text),
            record(5, 361102006, 5919753, legacy_text.format(1)),
            record(6, 220789390, 1605575, "Quoted: " + legacy_text.format(1)),
            record(7, 361102006, 5919753, new_text.replace(":v1 ", ":v2 ")),
            record(8, 361102006, 5919753, new_text) | {"updated_at": "2026-11-02"},
        ],
    ]
    data = tmp_path / "pages.json"
    data.write_text(json.dumps(pages))
    read = "Read authenticated retry records"
    assert _run_retry_step(tmp_path, read) == "action=retry\nretry_count=3"

    pages[1].append(record(9, 361102006, 5919753, new_text))
    data.write_text(json.dumps(pages))
    assert _run_retry_step(tmp_path, read) == "action=resume"
    assert _run_retry_step(tmp_path, read, DEQUEUE_ID="later") == "action=superseded"
    assert _run_retry_step(tmp_path, read, GITHUB_RUN_ID="10002") == "action=superseded"
    assert (
        _run_retry_step(tmp_path, read, GITHUB_RUN_ID="10002", DEQUEUE_ID="later")
        == "action=limit"
    )


def test_retry_recovers_a_failed_enqueue_and_respects_later_transitions(
    tmp_path: Path,
) -> None:
    """Resume the reserved attempt and leave later queue, removal and head changes intact."""
    retry = _load(GITHUB / "workflows/merge-queue-retry.yml")["jobs"]["requeue-pr"]
    steps = {step["name"]: step for step in retry["steps"]}
    assert retry["concurrency"] == {
        "group": "merge-queue-retry-${{ github.event.pull_request.number }}",
        "cancel-in-progress": "false",
    }
    assert (
        steps["Read authenticated retry records"]["if"]
        == "steps.timeout.outputs.dequeue_id != 'none'"
    )
    assert (
        steps["Add retry comment"]["if"]
        == "steps.check_retry.outputs.action == 'retry'"
    )
    enqueue = "Requeue Pull Request"
    assert (
        steps[enqueue]["if"]
        == "steps.check_retry.outputs.action == 'retry' || steps.check_retry.outputs.action == 'resume'"
    )
    assert "expectedHeadOid: $head" in steps[enqueue]["env"]["REQUEUE_MUTATION"]
    timeout = {"id": "RMQE_timeout", "reason": "checks_timed_out"}
    node = {
        "state": "OPEN",
        "headRefOid": "a" * 40,
        "mergeQueueEntry": None,
        "timelineItems": {"nodes": [timeout]},
    }
    queue = tmp_path / "queue.json"
    queue.write_text(json.dumps({"data": {"node": node}}))
    identify = "Identify the timed-out queue entry"
    assert _run_retry_step(tmp_path, identify) == "dequeue_id=RMQE_timeout"

    comments = tmp_path / "pages.json"
    comments.write_text("[[]]")
    read = "Read authenticated retry records"
    assert _run_retry_step(tmp_path, read) == "action=retry\nretry_count=1"
    announcement = json.loads(
        _run_retry_step(tmp_path, "Add retry comment", RETRY_COUNT="1")
    )
    comment = {
        **announcement,
        "user": {"id": 361102006},
        "performed_via_github_app": {"id": 5919753},
        "created_at": "2026-11-01",
        "updated_at": "2026-11-01",
    }
    comments.write_text(json.dumps([[comment]]))
    response = tmp_path / "enqueue.json"
    response.write_text('{"data":{"enqueuePullRequest":null}}')
    with pytest.raises(subprocess.CalledProcessError):
        _run_retry_step(tmp_path, enqueue)
    assert _run_retry_step(tmp_path, read) == "action=resume"
    response.write_text(
        '{"data":{"enqueuePullRequest":{"mergeQueueEntry":{"id":"MQE_success"}}}}'
    )
    assert _run_retry_step(tmp_path, enqueue) == "MQE_success"

    for transition in (
        {"mergeQueueEntry": {"id": "MQE_success"}},
        {"timelineItems": {"nodes": [{"id": "RMQE_manual", "reason": "manual"}]}},
        {"timelineItems": {"nodes": [{}]}},
        {"headRefOid": "b" * 40},
        {"state": "CLOSED"},
    ):
        queue.write_text(json.dumps({"data": {"node": node | transition}}))
        assert _run_retry_step(tmp_path, identify) == "dequeue_id=none"
        assert _run_retry_step(tmp_path, enqueue) == ""

    later = node | {"timelineItems": {"nodes": [timeout | {"id": "RMQE_later"}]}}
    queue.write_text(json.dumps({"data": {"node": later}}))
    assert _run_retry_step(tmp_path, enqueue) == ""
    assert (
        _run_retry_step(tmp_path, read, DEQUEUE_ID="RMQE_later") == "action=superseded"
    )
    assert (tmp_path / "mutations").read_text().splitlines() == ["enqueue", "enqueue"]
