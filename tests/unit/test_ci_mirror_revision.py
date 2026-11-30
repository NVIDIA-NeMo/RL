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

"""Exercise CI's tested revision selection against immutable GitHub snapshots."""

import json
import os
import subprocess
from pathlib import Path

import pytest
import yaml

WORKFLOW = Path(__file__).resolve().parents[2] / ".github/workflows/cicd-main.yml"
BASE = "a" * 40
HEAD = "b" * 40
MERGE = "c" * 40
PR = {
    "number": 42,
    "base": {"ref": "r0.8.0", "sha": BASE},
    "head": {"ref": "fix", "sha": HEAD, "label": "contributor:fix"},
    "merge_commit_sha": MERGE,
    "labels": [{"name": "CI:L0"}, {"name": "Skip CICD"}],
}


def resolve_revision(
    tmp_path: Path,
    *,
    ref: str,
    pr: dict | None,
    parents: tuple[str, ...] = (BASE, HEAD),
    live_base: str = BASE,
    live_head: str = HEAD,
    merge: str | None = MERGE,
    state: str = "OPEN",
) -> tuple[int, dict[str, str]]:
    """Run the workflow step with a local GitHub response and a deterministic non-mirror parent."""
    jobs = yaml.safe_load(WORKFLOW.read_text())["jobs"]
    step = next(
        item
        for item in jobs["pre-flight"]["steps"]
        if item.get("id") == "base-head-ref"
    )
    gh = tmp_path / "gh"
    gh.write_text(
        '#!/bin/sh\nset -eu\n[ "$#" = 12 ] && [ "$1 $2" = "api graphql" ]'
        ' && [ "$4 $6 $8" = "owner=NVIDIA-NeMo repo=RL number=42" ]'
        ' && [ "${10}" = "query=$MERGE_QUERY" ] && [ "${11}" = "--jq" ] || exit 1\n'
        'printf "%s\\n" "$PR_RESPONSE" | jq -c "${12}"\n'
    )
    gh.chmod(0o755)
    git = tmp_path / "git"
    git.write_text(
        '#!/bin/sh\n[ "$*" = "rev-parse HEAD~1" ] || exit 1\necho "$BASE_SHA"\n'
    )
    git.chmod(0o755)
    output = tmp_path / "output"
    output.touch()
    result = subprocess.run(
        ["bash", "-e", "-c", step["run"]],
        env={
            **os.environ,
            "PATH": f"{tmp_path}:{os.environ['PATH']}",
            "PR_INFO_JSON": json.dumps(pr) if pr else "",
            "GITHUB_REF": f"refs/heads/{ref}",
            "GITHUB_REF_NAME": ref,
            "GITHUB_SHA": HEAD,
            "GITHUB_REPOSITORY": "NVIDIA-NeMo/RL",
            "GITHUB_OUTPUT": str(output),
            "BASE_SHA": BASE,
            "MERGE_QUERY": step["env"]["MERGE_QUERY"],
            "PR_RESPONSE": json.dumps(
                {
                    "data": {
                        "repository": {
                            "pullRequest": {
                                "state": state,
                                "headRefName": PR["head"]["ref"],
                                "headRefOid": live_head,
                                "baseRefName": PR["base"]["ref"],
                                "baseRef": {"target": {"oid": live_base}},
                                "potentialMergeCommit": {
                                    "oid": merge,
                                    "parents": {
                                        "nodes": [{"oid": oid} for oid in parents]
                                    },
                                }
                                if merge
                                else None,
                            }
                        }
                    }
                }
            ),
        },
        check=False,
    )
    return result.returncode, dict(
        line.split("=", 1) for line in output.read_text().splitlines()
    )


def test_mirror_uses_the_verified_merge_and_release_scope(tmp_path: Path) -> None:
    """Return the merge for testing and the matching head and base for PR checks."""
    status, outputs = resolve_revision(tmp_path, ref="pull-request/42", pr=PR)
    assert status == 0
    assert (
        outputs["head_sha"],
        outputs["base_sha"],
        outputs["test_sha"],
    ) == (
        HEAD,
        BASE,
        MERGE,
    )
    assert outputs["cache_scope"] == "r0.8.0"
    assert outputs["ci_label"] == "CI:L0"
    assert outputs["has_skip_cicd"] == "true"


@pytest.mark.parametrize(
    ("pr", "parents"),
    [
        (None, (BASE, HEAD)),
        ({**PR, "number": 43}, (BASE, HEAD)),
        ({**PR, "head": {**PR["head"], "sha": MERGE}}, (BASE, HEAD)),
        ({**PR, "base": {**PR["base"], "sha": ""}}, (BASE, HEAD)),
        (PR, (BASE,)),
        (PR, (BASE, HEAD, MERGE)),
        (PR, (MERGE, HEAD)),
        (PR, (BASE, MERGE)),
    ],
)
def test_stale_or_missing_merge_produces_no_outputs(
    tmp_path: Path, pr: dict | None, parents: tuple[str, ...]
) -> None:
    """Fail before exporting revision, cache routing or CI label outputs."""
    status, outputs = resolve_revision(
        tmp_path, ref="pull-request/42", pr=pr, parents=parents
    )
    assert status != 0
    assert outputs == {}


def test_changed_files_keep_snapshot_while_test_merge_uses_live_base(
    tmp_path: Path,
) -> None:
    """A newly advanced protected base changes the test merge without changing the original diff."""
    advanced_base = "d" * 40
    status, outputs = resolve_revision(
        tmp_path,
        ref="pull-request/42",
        pr={**PR, "merge_commit_sha": None},
        live_base=advanced_base,
        parents=(advanced_base, HEAD),
    )
    assert status == 0
    assert (outputs["base_sha"], outputs["head_sha"], outputs["test_sha"]) == (
        BASE,
        HEAD,
        MERGE,
    )


@pytest.mark.parametrize(
    "overrides", [{"live_head": MERGE}, {"merge": None}, {"state": "CLOSED"}]
)
def test_stale_or_unavailable_live_pr_stops_before_outputs(
    tmp_path: Path, overrides: dict
) -> None:
    """A historic REST snapshot cannot authorize a missing or different live merge."""
    status, outputs = resolve_revision(
        tmp_path, ref="pull-request/42", pr=PR, **overrides
    )
    assert status != 0
    assert outputs == {}


@pytest.mark.parametrize(
    ("ref", "scope"),
    [("main", ""), ("r0.8.0", "r0.8.0"), ("gh-readonly-queue/main/pr-42", "")],
)
def test_nonmirror_uses_event_commit(tmp_path: Path, ref: str, scope: str) -> None:
    """Keep branch and merge queue revisions on the event commit."""
    status, outputs = resolve_revision(tmp_path, ref=ref, pr=None)
    assert status == 0
    assert (
        outputs["head_sha"],
        outputs["test_sha"],
        outputs["cache_scope"],
    ) == (
        HEAD,
        HEAD,
        scope,
    )
