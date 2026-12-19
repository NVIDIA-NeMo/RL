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
from datetime import datetime, timezone
from pathlib import Path

import pytest

_spec = importlib.util.spec_from_file_location(
    "ci_label", Path(__file__).resolve().parents[2] / ".github/scripts/ci_label.py"
)
ci_label = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ci_label)


@pytest.mark.parametrize(
    ("files", "label"),
    [
        (["docs/guides/grpo.md", "README.md"], "CI:docs"),
        (["skills/cicd/SKILL.md", ".github/autobot/review-config.yml"], "CI:docs"),
        ([".github/PULL_REQUEST_TEMPLATE.md"], "CI:docs"),
        (["nemo_rl/algorithms/grpo.py", "docs/guides/grpo.md"], "CI:Lfast"),
        (["examples/configs/grpo_math_1B.yaml"], "CI:Lfast"),
        ([".github/workflows/cherry-pick-release-commit.yml"], "CI:docs"),
        ([".github/workflows/pr-description-check.yml"], "CI:docs"),
        ([".github/scripts/ci_label.py"], "CI:docs"),
        ([".github/workflows/cicd-main.yml"], "CI:Lfast"),
        ([".github/workflows/_build_container.yml"], "CI:Lfast"),
        ([".github/actions/test-template/action.yml"], "CI:Lfast"),
        ([".github/scripts/plan-tests.sh"], "CI:Lfast"),
        (["uv.lock", "docs/x.md"], "CI:L1"),
        (["3rdparty/Gym-workspace/Gym"], "CI:L1"),
        (["docker/Dockerfile"], "CI:L1"),
        (["docker/install_mooncake.sh"], "CI:L1"),
        (["docker/prune_uv_cache.py"], "CI:L1"),
        (["docker/dynamo/install.sh"], "CI:L1"),
        (["docker/README.md"], "CI:docs"),
        (
            [
                "fern/versions/nightly/pages/guides/grpo.md",
                "fern/versions/nightly.yml",
            ],
            "CI:docs",
        ),
        (["fern/versions/nightly/pages/assets/minimax/curve.png"], "CI:docs"),
        (["fern/legacy-api-fragments.js"], "CI:Lfast"),
        (["fern/docs.yml"], "CI:Lfast"),
        (["fern/versions/nightly.yml", "nemo_rl/algorithms/grpo.py"], "CI:Lfast"),
        (["fern/versions/nightly.yml", "uv.lock"], "CI:L1"),
        ([], "CI:Lfast"),
    ],
)
def test_pick_label(files: list[str], label: str) -> None:
    assert ci_label.pick_label(files)[0] == label


def test_bot_sets_pick_when_no_label() -> None:
    plan = ci_label.decide(pick="CI:Lfast", pick_changed=False, labels={})
    assert (plan.add, plan.remove, plan.reverted) == (["CI:Lfast"], [], [])


def test_non_maintainer_label_is_replaced_and_reported() -> None:
    plan = ci_label.decide(
        pick="CI:Lfast", pick_changed=False, labels={"CI:docs": ("someone", False)}
    )
    assert (plan.add, plan.remove, plan.reverted) == (
        ["CI:Lfast"],
        ["CI:docs"],
        [("CI:docs", "someone")],
    )


def test_maintainer_label_kept_while_pick_unchanged() -> None:
    plan = ci_label.decide(
        pick="CI:Lfast", pick_changed=False, labels={"CI:L1": ("terrykong", True)}
    )
    assert (plan.add, plan.remove, plan.reverted) == ([], [], [])


def test_maintainer_label_dropped_when_push_changes_pick() -> None:
    plan = ci_label.decide(
        pick="CI:L1", pick_changed=True, labels={"CI:docs": ("terrykong", True)}
    )
    assert (plan.add, plan.remove, plan.reverted) == (["CI:L1"], ["CI:docs"], [])


def test_bot_label_updates_silently() -> None:
    plan = ci_label.decide(
        pick="CI:L1", pick_changed=True, labels={"CI:Lfast": ("bot", False)}
    )
    assert (plan.add, plan.remove, plan.reverted) == (["CI:L1"], ["CI:Lfast"], [])


def test_existing_pick_label_is_left_alone() -> None:
    plan = ci_label.decide(
        pick="CI:Lfast", pick_changed=False, labels={"CI:Lfast": ("someone", False)}
    )
    assert (plan.add, plan.remove, plan.reverted) == ([], [], [])


def test_extra_labels_reduced_to_one() -> None:
    labels = {"CI:Lfast": ("bot", False), "CI:L1": ("someone", False)}
    plan = ci_label.decide(pick="CI:Lfast", pick_changed=False, labels=labels)
    assert (plan.add, plan.remove, plan.reverted) == (
        [],
        ["CI:L1"],
        [("CI:L1", "someone")],
    )


@pytest.mark.parametrize(
    ("maintainer", "pick_changed", "removed", "reported"),
    [
        (False, False, True, True),
        (False, True, True, True),
        (True, False, False, False),
        (True, True, True, False),
    ],
)
def test_skip_cicd_only_for_maintainers_until_pick_changes(
    maintainer: bool, pick_changed: bool, removed: bool, reported: bool
) -> None:
    labels = {"CI:Lfast": ("bot", False), "Skip CICD": ("someone", maintainer)}
    plan = ci_label.decide(pick="CI:Lfast", pick_changed=pick_changed, labels=labels)
    assert ("Skip CICD" in plan.remove) is removed
    assert (("Skip CICD", "someone") in plan.reverted) is reported


def test_newest_maintainer_label_wins() -> None:
    labels = {"CI:L1": ("terrykong", True), "CI:L0": ("terrykong", True)}
    plan = ci_label.decide(pick="CI:Lfast", pick_changed=False, labels=labels)
    assert (plan.kept, plan.add, plan.remove, plan.reverted) == (
        "CI:L0",
        [],
        ["CI:L1"],
        [],
    )


def test_newer_non_maintainer_label_does_not_displace_override() -> None:
    labels = {"CI:L1": ("terrykong", True), "CI:L0": ("someone", False)}
    plan = ci_label.decide(pick="CI:Lfast", pick_changed=False, labels=labels)
    assert (plan.kept, plan.remove, plan.reverted) == (
        "CI:L1",
        ["CI:L0"],
        [("CI:L0", "someone")],
    )


def test_label_set_after_push_survives_pick_change() -> None:
    labels = {"CI:L0": ("terrykong", True), "Skip CICD": ("terrykong", True)}
    plan = ci_label.decide(
        pick="CI:L1",
        pick_changed=True,
        labels=labels,
        set_after_push=frozenset({"CI:L0", "Skip CICD"}),
    )
    assert (plan.kept, plan.add, plan.remove) == ("CI:L0", [], [])


def test_label_set_before_push_expires_on_pick_change() -> None:
    labels = {"CI:docs": ("terrykong", True), "CI:L0": ("terrykong", True)}
    plan = ci_label.decide(
        pick="CI:L1",
        pick_changed=True,
        labels=labels,
        set_after_push=frozenset({"CI:L0"}),
    )
    assert (plan.kept, plan.add, plan.remove) == ("CI:L0", [], ["CI:docs"])


def test_comment_names_removed_label_without_mention() -> None:
    body = ci_label.comment_body(
        label="CI:Lfast",
        pick="CI:Lfast",
        reason="default",
        reverted=[("CI:docs", "someone")],
    )
    assert body.startswith(ci_label.COMMENT_MARKER)
    assert "`CI:docs` added by `someone`" in body
    assert "@" not in body


def test_comment_shows_kept_override_not_pick() -> None:
    labels = {"CI:L1": ("terrykong", True), "Skip CICD": ("someone", False)}
    plan = ci_label.decide(pick="CI:Lfast", pick_changed=False, labels=labels)
    body = ci_label.comment_body(
        label=plan.kept, pick="CI:Lfast", reason="default", reverted=plan.reverted
    )
    assert "**CI label:** `CI:L1`, set by a maintainer" in body
    assert "set automatically" not in body


def test_read_dispatch_takes_a_synchronize_event() -> None:
    dispatch = ci_label.read_dispatch(
        {
            "PR_NUMBER": "42",
            "ACTION": "synchronize",
            "BEFORE_SHA": "a" * 40,
            "PUSHED_AT": "2026-12-18T09:00:00Z",
        }
    )
    assert dispatch == ci_label.Dispatch(
        42, "synchronize", "a" * 40, datetime(2026, 12, 18, 9, tzinfo=timezone.utc)
    )


def test_read_dispatch_leaves_push_inputs_empty_for_other_events() -> None:
    dispatch = ci_label.read_dispatch(
        {"PR_NUMBER": "7", "ACTION": "labeled", "BEFORE_SHA": "", "PUSHED_AT": ""}
    )
    assert dispatch == ci_label.Dispatch(7, "labeled")


@pytest.mark.parametrize(
    "env",
    [
        {},
        {"PR_NUMBER": "07"},
        {"PR_NUMBER": "7 && id"},
        {"PR_NUMBER": "1" * 19},
        {"PR_NUMBER": "7", "BEFORE_SHA": "abc123"},
        {"PR_NUMBER": "7", "PUSHED_AT": "yesterday"},
        {"PR_NUMBER": "7", "PUSHED_AT": "2026-12-18T09:00:00"},
    ],
)
def test_read_dispatch_rejects_bad_inputs_without_echo(env: dict[str, str]) -> None:
    with pytest.raises(ValueError) as raised:
        ci_label.read_dispatch(env)
    assert all(value not in str(raised.value) for value in env.values())


LABEL_SET_AT = "2026-12-18T09:00:30Z"


def run_main(monkeypatch: pytest.MonkeyPatch, env: dict[str, str]) -> list[tuple]:
    """Run `main` for PR #7, whose push moves the pick from CI:docs to CI:L1.

    A maintainer set CI:L0 at LABEL_SET_AT; the PR was last updated an hour later.
    Returns the write calls.
    """
    base, before = "b" * 40, "a" * 40
    reads = {
        "/pulls/7": {
            "number": 7,
            "base": {"sha": base},
            "updated_at": "2026-12-18T10:00:00Z",
        },
        f"/compare/{base}...{before}": {"files": [{"filename": "docs/x.md"}]},
    }
    pages = {
        "/pulls/7/files": [{"filename": "uv.lock"}],
        "/issues/7/labels": [{"name": "CI:L0"}],
        "/issues/7/events": [
            {
                "event": "labeled",
                "label": {"name": "CI:L0"},
                "actor": {"login": "maintainer"},
                "created_at": LABEL_SET_AT,
            }
        ],
    }
    writes = []

    def call(self, method: str, path: str, body: dict | None = None):
        if method == "GET":
            return reads[path]
        writes.append((method, path, body))

    monkeypatch.setattr(ci_label.GitHub, "call", call)
    monkeypatch.setattr(ci_label.GitHub, "pages", lambda self, path: pages[path])
    monkeypatch.setattr(ci_label.GitHub, "is_maintainer", lambda self, login: True)
    for name in ("BEFORE_SHA", "PUSHED_AT"):
        monkeypatch.delenv(name, raising=False)
    env = {"REPO": "o/r", "GITHUB_TOKEN": "unused", "BEFORE_SHA": before, **env}
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    assert ci_label.main() == 0
    return writes


@pytest.mark.parametrize(
    ("pushed_at", "kept"),
    [
        ("2026-12-18T09:00:00Z", True),
        ("2026-12-18T09:01:00Z", False),
        ("", False),
    ],
)
def test_push_time_input_decides_if_a_maintainer_label_survives(
    monkeypatch: pytest.MonkeyPatch, pushed_at: str, kept: bool
) -> None:
    writes = run_main(
        monkeypatch,
        {"PR_NUMBER": "7", "ACTION": "synchronize", "PUSHED_AT": pushed_at},
    )
    expired = [
        ("DELETE", "/issues/7/labels/CI%3AL0", None),
        ("POST", "/issues/7/labels", {"labels": ["CI:L1"]}),
    ]
    assert writes == ([] if kept else expired)


def test_bad_input_fails_before_any_api_call(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(ci_label, "GitHub", None)
    monkeypatch.setenv("PR_NUMBER", "7; id")
    assert ci_label.main() == 1
    out = capsys.readouterr().out
    assert out.startswith("::error::Input pr_number")
    assert "7; id" not in out
