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

"""Which code each change runs on which vLLM, and the check that applies them all."""

import re

import nemo_rl_vllm_plugin
import pytest
from nemo_rl_vllm_plugin import check
from nemo_rl_vllm_plugin.versions import (
    Change,
    UnsupportedVllmError,
    has_upper_bound,
    implementation,
    matching_ranges,
)
from packaging.specifiers import SpecifierSet
from packaging.version import Version


def _v033() -> None:
    pass


def _v034() -> None:
    pass


SPLIT = Change(
    "a change vLLM fixed in 0.35",
    by_vllm={">=0.33,<0.34": _v033, ">=0.34,<0.35": _v034, ">=0.35": None},
)


@pytest.mark.parametrize(
    "installed, expected",
    [
        ("0.33.0", _v033),
        ("0.33.0+cu130", _v033),  # a local build tag
        ("0.33.1.dev5+g69d5add74", _v033),  # a fork between releases
        ("0.34.2", _v034),
        ("0.35.0", None),  # vLLM fixed it: nothing to apply
        ("0.40.1", None),
    ],
)
def test_implementation_picks_the_range_the_version_is_in(installed, expected):
    assert implementation(SPLIT, installed) is expected


@pytest.mark.parametrize("installed", ["0.32.9", "0.33.0rc1", "0.0.1.dev1+g69d5add74"])
def test_implementation_refuses_a_vllm_no_range_covers(installed):
    """Before the first range, a release candidate of it, and a build without git tags."""
    with pytest.raises(UnsupportedVllmError, match=f"not vLLM {re.escape(installed)}"):
        implementation(SPLIT, installed)


def test_overlapping_ranges_are_an_error():
    change = Change("overlap", by_vllm={">=0.33,<0.35": _v033, ">=0.34,<0.36": _v034})
    with pytest.raises(RuntimeError, match="more than one range"):
        implementation(change, "0.34.0")


def test_feature_is_on_only_when_its_env_var_is_set(monkeypatch):
    feature = Change("feature", by_vllm={">=0.33,<0.34": _v033}, env="NRL_TEST_FEATURE")
    monkeypatch.delenv("NRL_TEST_FEATURE", raising=False)
    assert not feature.enabled()
    monkeypatch.setenv("NRL_TEST_FEATURE", "0")
    assert not feature.enabled()
    monkeypatch.setenv("NRL_TEST_FEATURE", "1")
    assert feature.enabled()
    assert Change("fix", by_vllm={}).enabled()


def test_a_when_test_narrows_a_feature(monkeypatch):
    applies = []
    feature = Change(
        "part of a feature",
        by_vllm={">=0.33,<0.34": _v033},
        env="NRL_TEST_FEATURE",
        when=lambda: bool(applies),
    )
    monkeypatch.setenv("NRL_TEST_FEATURE", "1")
    assert not feature.enabled()
    applies.append(True)
    assert feature.enabled()
    monkeypatch.delenv("NRL_TEST_FEATURE")
    assert not feature.enabled()  # the env var still has to be set


def _probes(change: Change) -> list[Version]:
    """Every version a range of ``change`` starts or ends at, and the builds next to it."""
    bounds = {Version(s.version) for spec in change.by_vllm for s in SpecifierSet(spec)}
    return sorted(
        {
            Version(text)
            for bound in bounds
            for text in (
                str(bound),
                f"{bound}.post1",
                f"{bound.major}.{bound.minor}.{bound.micro + 1}.dev3",
            )
        }
    )


@pytest.mark.parametrize("change", nemo_rl_vllm_plugin.changes(), ids=lambda c: c.name)
def test_every_change_has_sound_ranges(change):
    """Each range parses; a range with code stops at some release, because later vLLM is
    untested; and no version is in two ranges."""
    for spec, code in change.by_vllm.items():
        SpecifierSet(spec)
        if code is not None:
            assert has_upper_bound(spec), (
                f"{change.name}: {spec!r} needs an upper bound"
            )
    for probe in _probes(change):
        assert len(matching_ranges(change, str(probe))) <= 1, (change.name, probe)


def _boom() -> None:
    raise RuntimeError("vLLM changed")


def test_check_reports_every_change(monkeypatch, capsys):
    fakes = [
        Change("works", by_vllm={">=0.33,<0.34": _v033}),
        Change("fixed upstream", by_vllm={">=0.33": None}),
        Change("breaks", by_vllm={">=0.33,<0.34": _boom}),
        Change("runtime only", by_vllm={">=0.33,<0.34": _v033}, at_startup=False),
        Change("only old vLLM", by_vllm={">=0.30,<0.33": _v033}),
        Change("feature off", by_vllm={">=0.33,<0.34": _v033}, env="NRL_TEST_OFF"),
    ]
    monkeypatch.setattr(check, "changes", lambda: fakes)
    monkeypatch.setattr(check, "installed_vllm", lambda: "0.34.0")
    monkeypatch.delenv("NRL_TEST_OFF", raising=False)

    results = {name: result for name, _, result in check.run("0.33.0")}

    assert results["works"] == "OK"
    assert results["fixed upstream"].startswith("NOT NEEDED")
    assert results["breaks"].startswith("FAILED: vLLM changed")
    assert results["runtime only"].startswith("NOT APPLIED HERE")
    assert results["only old vLLM"].startswith("NO RANGE")
    assert results["feature off"] == "OK", "the check applies features too"
    assert check.main(["--as", "0.33.0"]) == 1
    assert (
        "vLLM 0.34.0 installed; code picked for vLLM 0.33.0" in capsys.readouterr().out
    )
