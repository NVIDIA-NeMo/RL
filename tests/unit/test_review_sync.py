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

import importlib.util
import subprocess
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location(
    "review_sync", REPO_ROOT / "skills/review-skills-sync/review_sync.py"
)
sync = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(sync)


def _git(repo, *args):
    subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True)


@pytest.fixture
def upstream(tmp_path, monkeypatch):
    """A repo whose origin/main has two review-pr-team files, and a local copy of the skills."""
    repo = tmp_path / "repo"
    skill = repo / "skills" / "review-pr-team"
    (skill / "references").mkdir(parents=True)
    (skill / "SKILL.md").write_text("rule one\n")
    (skill / "references" / "new.md").write_text("rule two\n")
    _git(repo, "init", "-q")
    _git(repo, "add", "-A")
    _git(
        repo, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "-m", "base"
    )
    _git(repo, "update-ref", "refs/remotes/origin/main", "HEAD")

    local = tmp_path / "local"
    (local / "review-pr-team").mkdir(parents=True)
    (local / "review-pr-team" / "SKILL.md").write_text("rule one\n")
    monkeypatch.setattr(sync, "LOCAL_ROOT", local)
    monkeypatch.setattr(sync, "NOT_TAKEN", tmp_path / "memory" / ".not-taken.txt")
    return repo


def test_missing_counts_a_missing_file(upstream, capsys):
    # Local lacks references/new.md, which upstream has.
    assert sync.missing(upstream) == 1
    out = capsys.readouterr().out
    assert "MISSING FILE  review-pr-team/references/new.md" in out
    assert "NONE MISSING" not in out


def test_missing_accept_records_the_file_and_creates_the_folder(upstream, capsys):
    assert sync.missing(upstream, accept=True) == 0
    assert sync.NOT_TAKEN.read_text() == "review-pr-team/references/new.md\t*\n"
    capsys.readouterr()
    assert sync.missing(upstream) == 0
    assert "NONE MISSING" in capsys.readouterr().out


def test_plan_rejects_unknown_base(upstream, tmp_path):
    out = tmp_path / "out"
    with pytest.raises(SystemExit):
        sync.plan(upstream, "deadbeef", out)
    assert not (out / "merged").exists()
