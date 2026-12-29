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

"""Guards on dependency pins and exclusions declared in the root project.

`megatron-energon` reaches us transitively as
nemo-rl[mcore] -> megatron-bridge[te,ssm] -> megatron-core[dev,mlm] -> megatron-energon,
and the `mcore` extra floors it higher than Megatron-LM does. Bumping the
Megatron-Bridge submodule moves the Megatron-LM pointer underneath us, so these tests
fail the moment upstream's own pin changes and the floor needs a second look.
"""

import re
import tomllib
from pathlib import Path

import pytest
from packaging.requirements import Requirement
from packaging.specifiers import SpecifierSet
from packaging.utils import canonicalize_name
from packaging.version import Version

REPO_ROOT = Path(__file__).parents[2]
MEGATRON_LM_PYPROJECT = (
    REPO_ROOT
    / "3rdparty/Megatron-Bridge-workspace/Megatron-Bridge/3rdparty/Megatron-LM/pyproject.toml"
)

# What Megatron-LM's `dev` extra pins today. If a Megatron-Bridge bump moves this,
# re-check the megatron-energon floor in our `mcore` extra and update this constant in
# the same commit.
MEGATRON_LM_ENERGON_SPEC = "~=7.0"


def _requirement(pyproject: Path, extra: str, name: str) -> Requirement:
    """The lone requirement for `name` in `pyproject`'s `extra` optional-dependency list."""
    project = tomllib.loads(pyproject.read_text())["project"]
    deps = project["optional-dependencies"][extra]
    matches = [
        req
        for req in map(Requirement, deps)
        if canonicalize_name(req.name) == canonicalize_name(name)
    ]
    assert len(matches) == 1, (
        f"expected exactly one {name} requirement in [{extra}] of {pyproject}, got {matches}"
    )
    return matches[0]


def _bounds(spec: SpecifierSet) -> tuple[Version, Version]:
    """Inclusive lower and exclusive upper bound of a lone `~=X.Y[.Z]` specifier."""
    specifiers = list(spec)
    assert len(specifiers) == 1 and specifiers[0].operator == "~=", (
        f"expected a single compatible-release pin, got '{spec}'"
    )
    release = Version(specifiers[0].version).release
    prefix = release[:-1]  # `~=X.Y` implies `<X+1`; `~=X.Y.Z` implies `<X.Y+1`
    upper = prefix[:-1] + (prefix[-1] + 1,)
    return Version(specifiers[0].version), Version(
        ".".join(str(part) for part in upper)
    )


@pytest.fixture(scope="module")
def megatron_lm_energon() -> Requirement:
    if not MEGATRON_LM_PYPROJECT.exists():
        pytest.skip(
            f"{MEGATRON_LM_PYPROJECT} missing; run `git submodule update --init --recursive`"
        )
    return _requirement(MEGATRON_LM_PYPROJECT, "dev", "megatron-energon")


def test_megatron_lm_energon_pin_is_unchanged(megatron_lm_energon: Requirement) -> None:
    assert str(megatron_lm_energon.specifier) == MEGATRON_LM_ENERGON_SPEC, (
        f"Megatron-LM now pins megatron-energon '{megatron_lm_energon.specifier}', not "
        f"'{MEGATRON_LM_ENERGON_SPEC}'. Re-check the megatron-energon floor in the `mcore` "
        f"extra of pyproject.toml against the new range, then update "
        f"MEGATRON_LM_ENERGON_SPEC here in the same commit."
    )


def test_mcore_energon_floor_is_within_megatron_lm_range(
    megatron_lm_energon: Requirement,
) -> None:
    ours = _requirement(REPO_ROOT / "pyproject.toml", "mcore", "megatron-energon")
    our_low, our_high = _bounds(ours.specifier)
    their_low, their_high = _bounds(megatron_lm_energon.specifier)
    assert our_low >= their_low and our_high <= their_high, (
        f"the `mcore` extra pins megatron-energon '{ours.specifier}', which is not a subset "
        f"of Megatron-LM's '{megatron_lm_energon.specifier}'. Our pin only exists to raise "
        f"the floor; widening it past upstream either makes `uv lock` unsatisfiable or "
        f"silently has no effect."
    )


def test_transformer_engine_metadata_matches_megatron_lm() -> None:
    def te(path: Path) -> list[dict]:
        metadata = tomllib.loads(path.read_text())["tool"]["uv"]["dependency-metadata"]
        return [m for m in metadata if m["name"] == "transformer-engine"]

    assert te(REPO_ROOT / "pyproject.toml") == te(MEGATRON_LM_PYPROJECT), (
        "Re-copy Megatron-LM's transformer-engine dependency-metadata into pyproject.toml"
    )


# Every lock NeMo RL ships: the root's and each backend project's (packages/<backend>).
LOCKFILES = ["uv.lock", "packages/vllm/uv.lock"]


@pytest.mark.parametrize("lockfile", LOCKFILES)
@pytest.mark.parametrize("package", ["av", "opencv-python-headless", "pynvvideocodec"])
def test_royalty_sensitive_codecs_are_excluded(package: str, lockfile: str) -> None:
    """Each lock's own pyproject.toml excludes the codec, and the lock never resolves it.

    uv records an override in the lock only while something still requires the package
    (pynvvideocodec, for one, only reaches us through vLLM), so the declaration is
    checked in pyproject.toml and any recorded override must carry the same marker.
    """
    canonical_name = canonicalize_name(package)
    pyproject = (REPO_ROOT / lockfile).with_name("pyproject.toml")
    declared = [
        Requirement(override)
        for override in tomllib.loads(pyproject.read_text())["tool"]["uv"][
            "override-dependencies"
        ]
        if isinstance(override, str)
        and canonicalize_name(Requirement(override).name) == canonical_name
    ]
    assert len(declared) == 1, (
        f"expected exactly one override for {package} in {pyproject.relative_to(REPO_ROOT)}"
    )
    assert str(declared[0].marker) == 'sys_platform == "never"'

    lock = tomllib.loads((REPO_ROOT / lockfile).read_text())
    recorded = [
        override
        for override in lock["manifest"].get("overrides", [])
        if "name" in override and canonicalize_name(override["name"]) == canonical_name
    ]
    assert all(o.get("marker") == "sys_platform == 'never'" for o in recorded), recorded
    assert all(
        canonicalize_name(locked_package["name"]) != canonical_name
        for locked_package in lock["package"]
    ), f"{package} must not be resolved in {lockfile}"


@pytest.mark.parametrize(
    "dockerfile", ["docker/Dockerfile", "docker/Dockerfile.ngc_pytorch"]
)
def test_required_uv_version_matches_dockerfile(dockerfile: str) -> None:
    required = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text())["tool"]["uv"][
        "required-version"
    ]
    specifiers = list(SpecifierSet(required))
    assert len(specifiers) == 1 and specifiers[0].operator == "==", (
        f"expected a single exact uv pin in pyproject.toml, got '{required}'"
    )
    installed = re.findall(
        r"^ARG\s+UV_VERSION=([^\s#]+)",
        (REPO_ROOT / dockerfile).read_text(),
        re.MULTILINE,
    )
    assert installed == [specifiers[0].version], (
        f"{dockerfile} installs uv {installed} but pyproject.toml requires '{required}'. "
        f"Set both to the same version and run `uv lock` with it in the same commit."
    )


def test_install_docs_name_the_required_uv_version() -> None:
    required = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text())["tool"]["uv"][
        "required-version"
    ]
    version = required.removeprefix("==")
    docs = (REPO_ROOT / "docs/about/installation.md").read_text()
    assert f"astral.sh/uv/{version}/install.sh" in docs and f"uv=={version}" in docs, (
        f"docs/about/installation.md must install uv {version}, the version "
        f"pyproject.toml requires"
    )


def test_torch_split_shims_are_still_needed() -> None:
    """Trip-wire: both shims exist only while an inference extra pins torch below 2.13."""
    pinned = [
        Version(
            next(
                iter(
                    _requirement(REPO_ROOT / "pyproject.toml", extra, "torch").specifier
                )
            ).version
        )
        for extra in ("sglang", "trtllm")
    ]
    assert any(version < Version("2.13") for version in pinned), (
        "no extra pins torch below 2.13 any more; remove both torch-split shims:\n"
        "1. nemo_rl/utils/cuda_ipc.py, plus its call sites in "
        "nemo_rl/models/policy/utils.py and "
        "nemo_rl/models/generation/sglang/utils/train_utils.py\n"
        "2. _has_no_named_dims and its conjunct in _physical_keys "
        "(nemo_rl/data_plane/adapters/tq_mooncake_checkpoint.py) - drop the "
        "check outright; the pre-2.13 `names` comparison cannot be restored"
    )


def test_trtllm_rl_workarounds_are_still_needed() -> None:
    """Trip-wire: these workarounds were written against TensorRT-LLM v1.4.0rc6."""
    with open(REPO_ROOT / "3rdparty/TensorRT-LLM-workspace/pyproject.toml", "rb") as f:
        ref = tomllib.load(f)["tool"]["trtllm"]["ref"]
    expected_ref = (
        "1921d69f852a4cae110b7414739a24e1d5f8d818"  # pragma: allowlist secret
    )
    assert ref == expected_ref, (
        "TensorRT-LLM ref moved; re-check each workaround and update this ref:\n"
        "1. requires_kv_cache_manager_v1 and the in-flight update checks in "
        "nemo_rl/config/validation/incompatible_checks/generation.py: drop once "
        "NVIDIA/TensorRT-LLM#20095 is in the new ref (#5662)\n"
        "2. the glmMegakernel.cu CUDART_VERSION guard in tools/build-custom-trtllm.sh"
    )


def test_backend_projects_require_the_root_uv_version() -> None:
    """A backend project is locked by the same uv as the root, or its lock drifts."""

    def required(pyproject: Path) -> str:
        return tomllib.loads(pyproject.read_text())["tool"]["uv"]["required-version"]

    root = required(REPO_ROOT / "pyproject.toml")
    for project in sorted((REPO_ROOT / "packages").glob("*/pyproject.toml")):
        assert required(project) == root, (
            f"{project.relative_to(REPO_ROOT)} requires uv '{required(project)}', but the "
            f"root requires '{root}'"
        )


@pytest.mark.parametrize("key", ["override-dependencies", "constraint-dependencies"])
def test_backend_projects_mirror_root_uv_tables(key: str) -> None:
    """A path dependency does not inherit [tool.uv] tables, so a backend project repeats
    the root's overrides and constraints; a CVE floor added to the root alone would
    never reach that project's worker venvs."""

    def table(pyproject: Path) -> list[str]:
        return tomllib.loads(pyproject.read_text())["tool"]["uv"][key]

    root = table(REPO_ROOT / "pyproject.toml")
    for project in sorted((REPO_ROOT / "packages").glob("*/pyproject.toml")):
        assert table(project) == root, (
            f"{project.relative_to(REPO_ROOT)} [tool.uv] {key} differs from the root's; "
            "copy the root's table into it and re-lock that project"
        )


@pytest.mark.parametrize("package", ["ray"])
def test_backend_locks_pin_the_drivers_version(package: str) -> None:
    """The locks resolve on their own, and a driver/worker Ray mismatch fails at worker
    start, so every lock must resolve the same version."""

    def versions(lockfile: str) -> set[str]:
        with (REPO_ROOT / lockfile).open("rb") as f:
            entries = tomllib.load(f).get("package", [])
        return {
            entry["version"]
            for entry in entries
            if canonicalize_name(entry["name"]) == canonicalize_name(package)
        }

    pinned = {lockfile: versions(lockfile) for lockfile in LOCKFILES}
    assert all(len(found) == 1 for found in pinned.values()), pinned
    assert len(set().union(*pinned.values())) == 1, (
        f"{package} resolves differently across locks: {pinned}; re-lock with "
        f"`uv lock --upgrade-package {package}` in each project"
    )
