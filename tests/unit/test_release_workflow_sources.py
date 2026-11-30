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

"""Exercise release and documentation source validation against local GitHub fixtures."""

import json
import os
import subprocess
from pathlib import Path

import pytest
import yaml

WORKFLOWS = Path(__file__).resolve().parents[2] / ".github/workflows"
SOURCE_SHA = "a" * 40
BRANCH_HEAD = "b" * 40
API = "repos/NVIDIA-NeMo/RL"


def _run_guard(
    tmp_path: Path, *, workflow: str, job: str, step: str, env: dict[str, str]
) -> subprocess.CompletedProcess[str]:
    """Run the named workflow step with a local, read-only GitHub API fixture."""
    config = yaml.load((WORKFLOWS / workflow).read_text(), Loader=yaml.BaseLoader)
    script = next(s["run"] for s in config["jobs"][job]["steps"] if s["name"] == step)
    return subprocess.run(
        ["bash", "-eu", "-o", "pipefail"],
        input=script,
        text=True,
        capture_output=True,
        cwd=tmp_path,
        env={
            "PATH": f"{tmp_path}{os.pathsep}{os.environ['PATH']}",
            "GITHUB_REPOSITORY": "NVIDIA-NeMo/RL",
            "GITHUB_REF": "refs/heads/main",
            "GITHUB_EVENT_NAME": "workflow_dispatch",
            "GITHUB_OUTPUT": str(tmp_path / "output"),
            **env,
        },
    )


@pytest.fixture
def github_api(tmp_path: Path) -> Path:
    """Serve the fixture response for each requested endpoint and apply its jq filter."""
    gh = tmp_path / "gh"
    gh.write_text(
        "#!/bin/bash\n"
        "set -eu -o pipefail\n"
        '[[ "$1" == api ]]\n'
        "shift\n"
        'if [[ "$1" == --paginate ]]; then shift; fi\n'
        '[[ "$#" == 3 && "$2" == --jq ]]\n'
        """jq -ce --arg path "$1" '.[$path] // error("unexpected endpoint: " + $path)' api.json | jq -r "$3"\n"""
    )
    gh.chmod(0o755)
    return tmp_path


@pytest.mark.parametrize(
    ("env", "protected", "status", "error"),
    [
        ({}, True, "ahead", ""),
        ({"GITHUB_REF": "refs/heads/topic"}, True, "identical", "Dispatch the release"),
        ({"GITHUB_REPOSITORY": "fork/RL"}, True, "identical", "Dispatch the release"),
        ({"TARGET_BRANCH": "topic"}, True, "ahead", "Select main or a protected"),
        ({}, False, "ahead", "must be a protected branch"),
        ({}, True, "behind", "must belong to the target branch"),
        ({"RELEASE_SHA": "abcdef"}, True, "identical", "must be a full commit SHA"),
        ({"GITHUB_EVENT_NAME": "push", "TARGET_BRANCH": ""}, False, "diverged", ""),
    ],
)
def test_release_source(
    github_api: Path, env: dict[str, str], protected: bool, status: str, error: str
) -> None:
    """Require a protected target containing the dispatched release commit."""
    endpoints = {
        f"{API}/branches/r1.2.3": {
            "protected": protected,
            "commit": {"sha": BRANCH_HEAD},
        },
        f"{API}/compare/{SOURCE_SHA}...{BRANCH_HEAD}?per_page=1": {"status": status},
    }
    (github_api / "api.json").write_text(json.dumps(endpoints))
    result = _run_guard(
        github_api,
        workflow="release.yaml",
        job="validate-inputs",
        step="Verify the release source",
        env={"RELEASE_SHA": SOURCE_SHA, "TARGET_BRANCH": "r1.2.3", **env},
    )
    assert result.returncode == int(bool(error)), result.stderr
    if error:
        assert error in result.stdout


@pytest.mark.parametrize(
    ("env", "protected_branch", "status", "error"),
    [
        ({}, "r1.2.3", "ahead", ""),
        ({"GITHUB_EVENT_NAME": "schedule"}, "main", "identical", ""),
        ({"GITHUB_EVENT_NAME": "push"}, "main", "ahead", "main branch dispatch"),
        ({"GITHUB_REF": "refs/heads/topic"}, "main", "ahead", "main branch dispatch"),
        ({"GITHUB_REPOSITORY": "fork/RL"}, "main", "ahead", "main branch dispatch"),
        ({}, "feature", "ahead", "must belong to main"),
        ({}, "main", "diverged", "must belong to main"),
        ({"DOCS_VERSION": "one/two"}, "main", "ahead", "must be one directory name"),
        ({"DRY_RUN": "true", "GITHUB_EVENT_NAME": "push"}, "feature", "diverged", ""),
    ],
)
def test_docs_source(
    github_api: Path,
    env: dict[str, str],
    protected_branch: str,
    status: str,
    error: str,
) -> None:
    """Resolve the tag and version, and publish only a permitted source."""
    endpoints = {
        f"{API}/commits/refs%2Ftags%2Fv1.2.3": {"sha": SOURCE_SHA},
        f"{API}/branches?protected=true&per_page=100": [
            {"name": protected_branch, "commit": {"sha": BRANCH_HEAD}}
        ],
        f"{API}/compare/{SOURCE_SHA}...{BRANCH_HEAD}?per_page=1": {"status": status},
    }
    (github_api / "api.json").write_text(json.dumps(endpoints))
    output = github_api / "output"
    output.touch()
    result = _run_guard(
        github_api,
        workflow="release-docs.yml",
        job="source",
        step="Resolve the documentation source",
        env={
            "DOCS_REF": SOURCE_SHA if error else "v1.2.3",
            "DOCS_VERSION": "",
            "DRY_RUN": "false",
            **env,
        },
    )
    assert result.returncode == int(bool(error)), result.stderr
    if error:
        assert error in result.stdout
        assert output.read_text() == ""
    else:
        assert output.read_text() == f"sha={SOURCE_SHA}\nversion=1.2.3\n"
