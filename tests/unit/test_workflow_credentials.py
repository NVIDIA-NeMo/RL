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
MEMBERSHIP_ROUTE = "needs.select-credential.outputs.protected"
MEMBERSHIP_SECRETS = {
    REVIEWER_KEY: "${{ secrets.PR_AUTOMATION_SIGNING_KEY }}",
    "ROSTER_TOKEN": "${{ "
    + MEMBERSHIP_ROUTE
    + " == 'true' && secrets.NVIDIA_MANAGEMENT_ORG_PAT || '' }}",
    ROSTER: "${{ "
    + MEMBERSHIP_ROUTE
    + " == 'false' && secrets.NVIDIA_MANAGEMENT_ORG_PAT || '' }}",
}
EXCEPTIONS = {
    "community-bot.yml": (
        "community-bot",
        f"{TEMPLATES}/_community_bot.yml",
        {"BOT_KEY": "${{ secrets.BOT_KEY }}"},
    ),
    "cicd-main.yml": (
        "org-member-pre-flight",
        f"{TEMPLATES}/_cicd_preflight.yml",
        {ROSTER: "${{ secrets.NVIDIA_MANAGEMENT_ORG_PAT }}"},
    ),
    "cicd-approve-test-queue.yml": (
        "approve-test-queue",
        f"{TEMPLATES}/_test_approval_queue.yml",
        {
            ROSTER: "${{ secrets.NVIDIA_MANAGEMENT_ORG_PAT }}",
            "PAT": "${{ secrets.PAT }}",
        },
    ),
    "suggest-reviewers.yml": (
        "suggest-reviewers",
        f"{TEMPLATES}/_suggest_reviewers.yml",
        {REVIEWER_KEY: "${{ secrets.PR_AUTOMATION_SIGNING_KEY }}"},
    ),
    "validate-codeowners-membership.yml": (
        "validate-codeowners-membership",
        f"{TEMPLATES}/_validate_codeowners_membership.yml",
        MEMBERSHIP_SECRETS,
    ),
    "request-nvskills-ci.yml": (
        "request",
        "NVIDIA/skills/.github/workflows/team-request.yml",
        {DISPATCH: "${{ secrets.NVSKILLS_CI_DISPATCH_TOKEN }}"},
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
    retry = definitions.get(workflows / "merge-queue-retry.yml", {})
    if retry.get("on") == {"pull_request": {"types": ["dequeued"]}}:
        for step in retry.get("jobs", {}).get("requeue-pr", {}).get("steps", []):
            if (
                step.get("id") == "generate_token"
                and step.get("uses")
                == "actions/create-github-app-token@d72941d797fd3113feb6b93fd0dec494b13a2547"
                and step.get("with")
                == {
                    "app-id": "${{ vars.BOT_ID }}",
                    "private-key": "${{ secrets.BOT_KEY }}",
                }
            ):
                del step["with"]["private-key"]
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
        for parameter, expression in bindings.items():
            assert remaining.pop(parameter) == expression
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
    """Use the job token for downloads even when an old caller supplies a PAT."""
    workflow = _load(GITHUB / "workflows/_build_container.yml")
    assert (
        workflow["on"]["workflow_call"]["secrets"]["APPTAINER_GITHUB_TOKEN"]["required"]
        == "false"
    )
    jobs = json.dumps(workflow["jobs"])
    assert "secrets.APPTAINER_GITHUB_TOKEN" not in jobs
    assert "APPTAINER_GITHUB_TOKEN=${{ github.token }}" in jobs
    callers = _load(GITHUB / "workflows/cicd-main.yml")["jobs"]
    assert all(
        "secrets" not in callers[name]
        for name in ("build-container", "build-container-gb200")
    )


@pytest.mark.parametrize("caller_name", ["build-container", "build-container-gb200"])
def test_container_job_can_read_checkout_and_merged_pr_cache_refs(
    caller_name: str,
) -> None:
    """Require checkout and merged PR reads at both ends of the reusable build."""
    caller = _load(GITHUB / "workflows/cicd-main.yml")["jobs"][caller_name]
    assert caller["uses"] == "./.github/workflows/_build_container.yml"
    workflow = _load(GITHUB / "workflows/_build_container.yml")
    build_job = workflow["jobs"]["build"]
    permissions = {"contents": "read", "pull-requests": "read"}
    assert caller["permissions"] == permissions
    assert build_job.get("permissions", workflow["permissions"]) == permissions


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
    assert membership["needs"] == "select-credential"
    assert membership["with"] == {
        "protected-pr-app": "${{ " + MEMBERSHIP_ROUTE + " == 'true' }}",
    }
    reviewer_secrets = {
        REVIEWER_KEY: "${{ secrets.PR_AUTOMATION_SIGNING_KEY }}",
        "SLACK_TEAM_CHANNEL_WEBHOOK": "${{ secrets.SLACK_TEAM_CHANNEL_WEBHOOK }}",
    }
    assert requests["secrets"] == reviewer_secrets
    assert membership["secrets"] == {
        **MEMBERSHIP_SECRETS,
        "SLACK_TEAM_CHANNEL_WEBHOOK": reviewer_secrets["SLACK_TEAM_CHANNEL_WEBHOOK"],
    }


@pytest.mark.parametrize(
    ("event", "ref", "protected"),
    [
        ("schedule", "refs/heads/main", "true"),
        ("workflow_dispatch", "refs/heads/main", "true"),
        ("workflow_dispatch", "refs/heads/r0.8.0", "false"),
        ("workflow_dispatch", "refs/heads/MAIN", "false"),
        ("workflow_dispatch", "refs/tags/v0.8.0", "false"),
        ("workflow_dispatch", "refs/tags/main", "false"),
        ("schedule", "refs/heads/feature", None),
        ("workflow_dispatch", "refs/pull/1/merge", None),
        ("push", "refs/heads/main", None),
    ],
)
def test_membership_credentials_follow_the_native_dispatch_ref(
    tmp_path: Path, event: str, ref: str, protected: str | None
) -> None:
    """Only default-branch runs can use the PR App; manual branches and tags retain their roster check."""
    workflow = _load(GITHUB / "workflows/validate-codeowners-membership.yml")
    assert workflow["on"] == {
        "schedule": [{"cron": "0 13 * * *"}],
        "workflow_dispatch": "",
    }
    route = workflow["jobs"]["select-credential"]
    assert (
        route["permissions"] == {}
        and "environment" not in route
        and "secrets" not in route
    )
    assert route["outputs"] == {"protected": "${{ steps.select.outputs.protected }}"}
    (step,) = route["steps"]
    assert step["id"] == "select" and step["shell"] == "bash"
    output = tmp_path / "output"
    process = subprocess.run(
        ["bash", "-euo", "pipefail", "-c", step["run"]],
        env={
            "GITHUB_EVENT_NAME": event,
            "GITHUB_REF": ref,
            "GITHUB_OUTPUT": str(output),
        },
        capture_output=True,
    )
    if protected is None:
        assert process.returncode != 0 and not output.exists()
    else:
        assert (
            process.returncode == 0 and output.read_text() == f"protected={protected}\n"
        )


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
