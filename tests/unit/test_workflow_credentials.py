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
REVIEWER_KEY = "PR_AUTOMATION_SIGNING_KEY"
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
    "suggest-reviewers.yml": (
        "suggest-reviewers",
        f"{TEMPLATES}/_suggest_reviewers.yml",
        {REVIEWER_KEY: REVIEWER_KEY},
    ),
    "validate-codeowners-membership.yml": (
        "validate-codeowners-membership",
        f"{TEMPLATES}/_validate_codeowners_membership.yml",
        {"ROSTER_TOKEN": ROSTER, REVIEWER_KEY: REVIEWER_KEY},
    ),
    "request-nvskills-ci.yml": (
        "request",
        "NVIDIA/skills/.github/workflows/team-request.yml",
        {DISPATCH: DISPATCH},
    ),
}
LEGACY_RELEASE_CALLS = {
    ("release.yaml", "release"): (
        f"{TEMPLATES}/_release_library.yml@d98ebd557712eeff155f3ab8e411abab629f4b0c",
        "inherit",
    ),
    ("release-nightly-docs.yml", "call-release-docs"): (
        "./.github/workflows/release-docs.yml",
        "inherit",
    ),
    ("release-freeze.yml", "code-freeze"): (
        f"{TEMPLATES}/_code_freeze.yml@fb3b45eed8585aafae60297464a004eb209fc95a",
        {
            "SLACK_WEBHOOK": "${{ secrets.SLACK_RELEASE_ENDPOINT }}",
            "SLACK_WEBHOOK_ADMIN": "${{ secrets.SLACK_WEBHOOK_ADMIN }}",
            "BOT_KEY": "${{ secrets.BOT_KEY }}",
        },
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
    for (filename, job_id), (callee, bindings) in LEGACY_RELEASE_CALLS.items():
        workflow = definitions.get(workflows / filename, {})
        job = workflow.get("jobs", {}).get(job_id, {})
        if job.get("uses") == callee and job.get("secrets") == bindings:
            del job["secrets"]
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


def test_existing_container_callers_may_pass_the_optional_secret_without_using_it() -> (
    None
):
    """Use the contents-read job token for the build even when an old caller supplies a PAT."""
    workflow = _load(GITHUB / "workflows/_build_container.yml")
    assert (
        workflow["on"]["workflow_call"]["secrets"]["APPTAINER_GITHUB_TOKEN"]["required"]
        == "false"
    )
    assert workflow["permissions"] == {"contents": "read"}
    jobs = json.dumps(workflow["jobs"])
    assert "secrets.APPTAINER_GITHUB_TOKEN" not in jobs
    assert "APPTAINER_GITHUB_TOKEN=${{ github.token }}" in jobs
    callers = _load(GITHUB / "workflows/cicd-main.yml")["jobs"]
    assert all(
        "secrets" not in callers[name]
        for name in ("build-container", "build-container-gb200")
    )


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
            "types": ["requested"],
            "branches": ["pull-request/[0-9]+"],
        }
    }
    assert "concurrency" not in workflow
    assert workflow["permissions"] == {}
    route = workflow["jobs"]["route-reviewers"]
    assert "concurrency" not in route
    assert route["if"] == "github.event.workflow_run.event == 'push'"
    assert route["permissions"] == {"contents": "read", "pull-requests": "read"}
    assert route["outputs"] == {
        "protected-handoff": "${{ steps.route.outputs.protected-handoff }}"
    }
    requests = workflow["jobs"]["suggest-reviewers"]
    template_pin = requests["uses"].rsplit("@", 1)[1]
    assert route["steps"] == [
        {
            "id": "route",
            "uses": (
                "NVIDIA-NeMo/FW-CI-templates/.github/actions/verify-review-context@"
                + template_pin
            ),
            "with": {"operation": "reviewer-handoff"},
        }
    ]
    assert requests["needs"] == "route-reviewers"
    assert requests["if"] == "needs.route-reviewers.outputs.protected-handoff == 'true'"
    assert requests["permissions"] == {"contents": "read", "pull-requests": "write"}
    assert requests["concurrency"] == {
        "group": "${{ github.workflow }}-refs/heads/${{ github.event.workflow_run.head_branch }}",
        "cancel-in-progress": "true",
    }
    membership = _load(GITHUB / "workflows/validate-codeowners-membership.yml")["jobs"][
        "validate-codeowners-membership"
    ]
    assert requests["with"] == {
        "protected-pr-app": "true",
        "use-mirror-codeowners": "true",
    }
    assert membership["with"] == {"protected-pr-app": "true"}
    reviewer_secrets = {
        REVIEWER_KEY: "${{ secrets.PR_AUTOMATION_SIGNING_KEY }}",
        "SLACK_TEAM_CHANNEL_WEBHOOK": "${{ secrets.SLACK_TEAM_CHANNEL_WEBHOOK }}",
    }
    assert requests["secrets"] == reviewer_secrets
    assert membership["secrets"] == {
        **reviewer_secrets,
        "ROSTER_TOKEN": "${{ secrets.NVIDIA_MANAGEMENT_ORG_PAT }}",
    }


@pytest.mark.parametrize(
    ("filename", "job", "inputs"),
    [
        (
            "semantic-pull-request.yml",
            "semantic-pull-request",
            {"max-title-length": "80"},
        ),
        ("copyright-check.yml", "copyright-check", {"full-tree": "true"}),
        (
            "cicd-main.yml",
            "sphinx-build",
            {"fetch-depth": "1", "linkcheck-attempts": "1"},
        ),
    ],
)
def test_shared_workflows_preserve_rl_check_inputs(
    filename: str, job: str, inputs: dict[str, str]
) -> None:
    """Keep the existing title, copyright and documentation checks on a shared template update."""
    assert _load(GITHUB / "workflows" / filename)["jobs"][job]["with"] == inputs


def test_queue_retry_receives_only_eligible_same_repository_events() -> None:
    """Keep fork and Dependabot signing unavailable on the trusted dequeue event."""
    workflow = _load(GITHUB / "workflows/merge-queue-retry.yml")
    retry = workflow["jobs"]["requeue-pr"]
    assert workflow["on"] == {"pull_request_target": {"types": ["dequeued"]}}
    assert workflow["permissions"] == {}
    assert (
        retry["if"]
        == "github.repository == 'NVIDIA-NeMo/RL' && github.ref == 'refs/heads/main'"
    )
    assert retry["environment"] == {
        "name": "${{ github.event.pull_request.head.repo.id == github.event.repository.id "
        "&& github.actor != 'dependabot[bot]' && 'rl-release' || 'public' }}",
        "deployment": "false",
    }
    gate, mint, count, announce, enqueue, exhausted, failed = retry["steps"]
    assert gate["env"] == {
        "HEAD_REPOSITORY_ID": "${{ github.event.pull_request.head.repo.id }}",
        "APP_ID": "${{ vars.RELEASE_APP_ID }}",
    }
    for source, actor, passed in [
        ("42", "collaborator", True),
        ("100", "collaborator", False),
        ("", "collaborator", False),
        ("42", "dependabot[bot]", False),
    ]:
        outcome = subprocess.run(
            ["bash", "-eu", "-c", gate["run"]],
            env={
                "HEAD_REPOSITORY_ID": source,
                "GITHUB_REPOSITORY_ID": "42",
                "GITHUB_ACTOR": actor,
                "APP_ID": "5919753",
            },
        )
        assert (outcome.returncode == 0) == passed
    assert mint["uses"].startswith("actions/create-github-app-token@")
    assert mint["with"] == {
        "app-id": "${{ vars.RELEASE_APP_ID }}",
        "private-key": "${{ secrets.RELEASE_APP_PRIVATE_KEY }}",
        "permission-contents": "write",
        "permission-pull-requests": "write",
    }
    assert count["if"] == "github.event.reason == 'CI_TIMEOUT'"
    assert (
        announce["if"]
        == enqueue["if"]
        == "steps.check_retry.outputs.should_retry == 'true'"
    )
    assert exhausted["if"] == "steps.check_retry.outputs.should_retry == 'false'"
    assert failed["if"] == "failure() && steps.generate_token.outputs.token != ''"


@pytest.mark.parametrize(("matches", "expected"), [(0, "1"), (2, "3"), (3, None)])
def test_queue_retry_keeps_original_comment_count(
    tmp_path: Path, matches: int, expected: str | None
) -> None:
    """Count every matching first-page comment and stop after three native retries."""
    (tmp_path / "comments").write_text(
        json.dumps(
            [{"body": "ordinary comment"}]
            + [{"body": "fixture Auto-retry attempt", "user": {"login": "someone"}}]
            * matches
        )
    )
    read = """
      gh() {
        [[ $# == 4 && "$1" == api && "$2" == repos/fixture/rl/issues/17/comments && "$3" == --jq ]] || return 42
        jq -r "$4" "$FIXTURE/comments"
      }
    """
    job = _load(GITHUB / "workflows/merge-queue-retry.yml")["jobs"]["requeue-pr"]
    step = next(step for step in job["steps"] if step.get("id") == "check_retry")
    output = tmp_path / "output"
    subprocess.run(
        ["bash", "-euo", "pipefail", "-c", read + step["run"]],
        check=True,
        env={
            **os.environ,
            "FIXTURE": str(tmp_path),
            "GITHUB_OUTPUT": str(output),
            "GITHUB_REPOSITORY": "fixture/rl",
            "PR_NUMBER": "17",
        },
    )
    assert output.read_text().splitlines() == (
        ["should_retry=false"]
        if expected is None
        else ["should_retry=true", f"retry_count={expected}"]
    )
