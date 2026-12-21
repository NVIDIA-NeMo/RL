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
"""Guards on ACTOR_ENVIRONMENTS, the actor -> uv extras table.

docker/Dockerfile runs nemo_rl/distributed/actor_environments.py as a script from
the dependency layer to decide which venvs to pre-build, and the runtime registry
imports the same dict. These tests keep the two readers honest.
"""

import ast
import hashlib
import importlib.util
import os
import subprocess
import sys
from pathlib import Path

import pytest

from nemo_rl.distributed.actor_environments import (
    ACTOR_ENVIRONMENTS,
    VLLM_PROJECT,
    UvProject,
    _build_stage,
    sync_flags,
)
from nemo_rl.distributed.ray_actor_environment_registry import (
    ACTOR_ENVIRONMENT_REGISTRY,
    actor_py_executable,
)
from nemo_rl.distributed.virtual_cluster import (
    PY_EXECUTABLES,
    git_root,
    uv_py_executable,
)
from nemo_rl.models.policy.utils import POLICY_WORKER_OVERRIDES

MODULE_PATH = Path(git_root) / "nemo_rl" / "distributed" / "actor_environments.py"

# Read straight from the environment: since #4020 the flag is applied inside
# PY_EXECUTABLES and uv_py_executable, so there is no module constant to import.
USE_SYSTEM_EXECUTABLE = os.environ.get("NEMO_RL_PY_EXECUTABLES_SYSTEM", "0") == "1"


@pytest.mark.parametrize("actor_fqn", sorted(ACTOR_ENVIRONMENTS))
def test_actor_extras_is_none_or_a_list_of_str(actor_fqn):
    """Each value is None, a list of strings, or a UvProject with string extras.

    This deliberately does NOT re-check that the extras are declared in
    pyproject.toml. Importing this module imports the registry, which runs
    _reject_undeclared_extras() at import time, so an undeclared extra raises
    during collection and no assertion here is ever reached. A type error is
    different: ("mcore",) is a tuple of a real extra, so the import-time check --
    which only does set arithmetic -- passes it, and this is what catches it.
    """
    extras = ACTOR_ENVIRONMENTS[actor_fqn]
    if extras is None:
        return
    if isinstance(extras, UvProject):
        assert isinstance(extras.extras, tuple), actor_fqn
        assert all(isinstance(e, str) for e in extras.extras), actor_fqn
        return
    assert isinstance(extras, list) and all(isinstance(e, str) for e in extras), (
        f"{actor_fqn}: value must be None or a list of extras, got {extras!r}"
    )


@pytest.mark.parametrize("actor_fqn", sorted(ACTOR_ENVIRONMENTS))
def test_actor_module_exists(actor_fqn):
    """The FQN still points at a module that exists.

    Parsed, not imported: most of these pull in vllm or megatron.
    """
    module_name, _, class_name = actor_fqn.rpartition(".")
    path = Path(git_root) / (module_name.replace(".", "/") + ".py")
    if not path.exists():
        path = Path(git_root) / module_name.replace(".", "/") / "__init__.py"
    assert path.exists(), f"{actor_fqn}: no module file for {module_name}"

    defined = set()
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            defined.add(node.name)
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            defined.update(a.asname or a.name.split(".")[-1] for a in node.names)
    assert class_name in defined, f"{actor_fqn}: {class_name} not defined in {path}"


@pytest.mark.parametrize("default_cls", sorted(POLICY_WORKER_OVERRIDES))
def test_policy_worker_override_names_registered_actors(default_cls):
    """Both sides of each override must be registered actor FQNs."""
    assert default_cls in ACTOR_ENVIRONMENTS
    assert POLICY_WORKER_OVERRIDES[default_cls] in ACTOR_ENVIRONMENTS


@pytest.mark.skipif(
    USE_SYSTEM_EXECUTABLE,
    reason="NEMO_RL_PY_EXECUTABLES_SYSTEM=1 puts every actor on the driver interpreter",
)
def test_registry_matches_py_executables():
    """The generated py_executable is the string the worker actually needs."""
    expected = {
        UvProject(VLLM_PROJECT): PY_EXECUTABLES.VLLM,
        UvProject(VLLM_PROJECT, ("nemo_gym",)): PY_EXECUTABLES.VLLM_GYM,
        UvProject(VLLM_PROJECT, ("modelopt",)): PY_EXECUTABLES.MODELOPT_VLLM,
        ("sglang",): PY_EXECUTABLES.SGLANG,
        ("automodel",): PY_EXECUTABLES.AUTOMODEL,
        ("mcore",): PY_EXECUTABLES.MCORE,
        ("trtllm",): PY_EXECUTABLES.TRTLLM,
        ("nemo_gym",): PY_EXECUTABLES.NEMO_GYM,
    }
    for actor_fqn, extras in ACTOR_ENVIRONMENTS.items():
        got = ACTOR_ENVIRONMENT_REGISTRY[actor_fqn]
        if extras is None:
            assert got == PY_EXECUTABLES.SYSTEM, actor_fqn
        elif isinstance(extras, UvProject):
            assert got == expected[extras], actor_fqn
        else:
            assert got == expected.get(tuple(extras), uv_py_executable(extras)), (
                actor_fqn
            )


def test_every_extras_py_executable_is_wired_to_an_actor():
    """A PY_EXECUTABLES constant naming extras must be used by some actor.

    This branch builds ACTOR_ENVIRONMENT_REGISTRY from ACTOR_ENVIRONMENTS instead of
    the literal dict main keeps in ray_actor_environment_registry.py. When main changes
    which extras an actor needs -- as #4009 did, moving the vLLM workers onto
    PY_EXECUTABLES.VLLM_GYM so token capture can import nemo_gym -- a rebase drops the
    literal dict and the change is silently lost. A new constant that no actor uses is
    the signature of exactly that miss.

    PY_EXECUTABLES.BASE is excluded: it names no extra and is not an actor environment.
    """
    used = {actor_py_executable(env) for env in ACTOR_ENVIRONMENTS.values()}
    unused = []
    for name in sorted(n for n in dir(PY_EXECUTABLES) if n.isupper()):
        value = getattr(PY_EXECUTABLES, name)
        if "--extra" not in value and VLLM_PROJECT not in value:
            continue
        if value not in used:
            unused.append(name)
    assert not unused, (
        f"PY_EXECUTABLES {unused} name extras but no actor in ACTOR_ENVIRONMENTS uses "
        "them. Either an actor's extras were not carried over from "
        "nemo_rl/distributed/ray_actor_environment_registry.py on main, or the "
        "constant is dead and should be deleted."
    )


def test_actor_environments_module_is_stdlib_only():
    """docker/Dockerfile runs this module from the dependency layer.

    Only pyproject.toml, uv.lock and a couple of nemo_rl files exist there, so an
    import of anything else -- especially anything from nemo_rl -- breaks the image
    build in its most expensive layer.
    """
    stdlib = set(sys.stdlib_module_names) | {"__future__"}
    tree = ast.parse(MODULE_PATH.read_text())
    for node in ast.walk(tree):
        roots = []
        if isinstance(node, ast.Import):
            roots = [a.name.split(".")[0] for a in node.names]
        elif isinstance(node, ast.ImportFrom):
            roots = [(node.module or "").split(".")[0]]
        for root in roots:
            assert root in stdlib, (
                f"{MODULE_PATH.name} imports {root!r}, which is not in the standard "
                "library. This module must stay dependency-free -- docker/Dockerfile "
                "runs it from a layer where only pyproject.toml and uv.lock exist."
            )


def test_script_rejects_a_typo_instead_of_printing_nothing():
    """A mistyped stage or skip extra must fail, not emit an empty list.

    The Dockerfile pipes this into a loop, so silently printing zero rows would
    build zero venvs. `test -s` catches that in the deps layer, but the guard is
    what makes the failure say which word was wrong.
    """
    for argv in (["badstage"], ["all", "notanextra"]):
        proc = subprocess.run(
            [sys.executable, str(MODULE_PATH), *argv],
            capture_output=True,
            text=True,
            cwd=git_root,
        )
        assert proc.returncode == 2, f"{argv} should be rejected, got {proc.returncode}"
        assert not proc.stdout.strip(), f"{argv} printed rows despite being invalid"


def test_registry_import_rejects_an_undeclared_extra(monkeypatch):
    """A typo'd extra must fail while IMPORTING the registry, not at venv creation.

    On the image-build path `prefetch_venvs.py` catches the per-actor error and
    exits 0, so without this guard a typo ships a green image missing one venv.
    Importing the module fresh is the point -- calling the check directly would
    still pass if nothing invoked it at import.
    """
    import nemo_rl.distributed.actor_environments as table

    registry_path = (
        Path(git_root) / "nemo_rl" / "distributed" / "ray_actor_environment_registry.py"
    )

    def _import_registry_fresh(name):
        spec = importlib.util.spec_from_file_location(name, registry_path)
        spec.loader.exec_module(importlib.util.module_from_spec(spec))

    _import_registry_fresh("_registry_clean")  # real table: must not raise

    monkeypatch.setattr(
        table,
        "ACTOR_ENVIRONMENTS",
        {
            **table.ACTOR_ENVIRONMENTS,
            "nemo_rl.fake.Worker": ["definitely_not_an_extra"],
        },
    )
    with pytest.raises(ValueError, match="definitely_not_an_extra"):
        _import_registry_fresh("_registry_typo")


def test_script_emits_the_stage_and_extra_flags_each_actor_needs():
    """The script lists exactly the venvs the runtime expects, with the right columns.

    The Dockerfile builds each venv from all three columns. Column 3 is what
    `uv sync $extras` consumes, and column 2 is what the deps layer branches on to
    leave the TRT-LLM venv base-only until its wheel exists. Comparing the whole
    dict covers the actor list too, since dict equality requires the same keys.
    """
    proc = subprocess.run(
        [sys.executable, str(MODULE_PATH), "all"],
        capture_output=True,
        text=True,
        check=True,
        cwd=git_root,
    )
    rows = {
        line.split("\t")[0]: line.split("\t")[1:]
        for line in proc.stdout.splitlines()
        if line.strip()
    }
    expected = {
        fqn: [_build_stage(extras), sync_flags(extras)]
        for fqn, extras in ACTOR_ENVIRONMENTS.items()
        if extras is not None
    }
    assert rows == expected
    assert (
        rows[
            "nemo_rl.models.generation.trtllm.trtllm_worker_async.TrtllmAsyncGenerationWorker"
        ][0]
        == "trtllm"
    )


def test_fingerprint_covers_the_actor_table():
    """Editing an actor's extras must invalidate the container fingerprint.

    Venvs at NEMO_RL_VENV_DIR are reused rather than rebuilt, and nothing prunes
    them (the base sync runs --inexact and `uv run` is inexact by default). So a
    changed extras list has to trip _check_container_fingerprint(), which is what
    tells the user to set NRL_FORCE_REBUILD_VENVS=true.
    """
    spec = importlib.util.spec_from_file_location(
        "_gen_fingerprint", Path(git_root) / "tools" / "generate_fingerprint.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    fingerprint = module.generate_fingerprint()
    assert "nemo_rl/distributed/actor_environments.py" in fingerprint, (
        "tools/generate_fingerprint.py must hash the actor -> extras table, or a "
        "changed actor environment leaves a stale venv with no warning"
    )
    # Check the value is this file's hash, not merely present and non-empty --
    # pointing the entry at some other file passes the weaker check.
    assert (
        fingerprint["nemo_rl/distributed/actor_environments.py"]
        == hashlib.md5(MODULE_PATH.read_bytes()).hexdigest()
    )


def test_script_skips_by_extra_not_by_name():
    """SKIP_VLLM_BUILD must drop actors that need vllm even without 'vllm' in the name."""
    proc = subprocess.run(
        [sys.executable, str(MODULE_PATH), "all", "vllm"],
        capture_output=True,
        text=True,
        check=True,
        cwd=git_root,
    )
    listed = {line.split("\t")[0] for line in proc.stdout.splitlines() if line.strip()}
    assert "nemo_rl.algorithms.async_utils.AsyncTrajectoryCollector" not in listed
    assert (
        "nemo_rl.models.policy.workers.megatron_policy_worker.MegatronPolicyWorker"
        in listed
    )


def test_vllm_actors_build_from_the_vllm_project():
    """Every actor that runs vLLM gets its venv from packages/vllm, not a root extra.

    The Dockerfile syncs that venv in a layer without the nemo_rl source, so its flags
    leave the path-dependent nemo-rl out the way the root sync leaves out the project.
    """
    vllm_actors = {
        fqn: env
        for fqn, env in ACTOR_ENVIRONMENTS.items()
        if isinstance(env, UvProject) and env.path == VLLM_PROJECT
    }
    async_worker = (
        "nemo_rl.models.generation.vllm.vllm_worker_async.VllmAsyncGenerationWorker"
    )
    assert async_worker in vllm_actors
    for fqn, env in ACTOR_ENVIRONMENTS.items():
        assert not (isinstance(env, list) and "vllm" in env), fqn
    worker = vllm_actors[async_worker]
    assert sync_flags(worker) == (
        "--directory packages/vllm --no-install-package nemo-rl --extra nemo_gym"
    )


def test_script_skips_a_backend_project_by_its_name():
    """SKIP_VLLM_BUILD drops every actor built from packages/vllm."""
    proc = subprocess.run(
        [sys.executable, str(MODULE_PATH), "all", "vllm"],
        capture_output=True,
        text=True,
        check=True,
        cwd=git_root,
    )
    listed = {line.split("\t")[0] for line in proc.stdout.splitlines() if line.strip()}
    for fqn, env in ACTOR_ENVIRONMENTS.items():
        if isinstance(env, UvProject) and env.backend == "vllm":
            assert fqn not in listed, fqn


def test_registry_import_rejects_a_missing_project_or_extra(monkeypatch):
    """A UvProject must name an existing project and extras it declares."""
    import nemo_rl.distributed.actor_environments as table

    registry_path = (
        Path(git_root) / "nemo_rl" / "distributed" / "ray_actor_environment_registry.py"
    )

    def _import_registry_fresh(name):
        spec = importlib.util.spec_from_file_location(name, registry_path)
        spec.loader.exec_module(importlib.util.module_from_spec(spec))

    for environment, match in (
        (UvProject("packages/not_a_backend"), "has no pyproject.toml"),
        (UvProject(VLLM_PROJECT, ("not_an_extra",)), "not_an_extra"),
    ):
        monkeypatch.setattr(
            table,
            "ACTOR_ENVIRONMENTS",
            {**table.ACTOR_ENVIRONMENTS, "nemo_rl.fake.Worker": environment},
        )
        with pytest.raises(ValueError, match=match):
            _import_registry_fresh("_registry_bad_project")


def test_fingerprint_covers_backend_projects():
    """A backend project's own lock must invalidate pre-built venvs like the root's."""
    script = Path(git_root) / "tools" / "generate_fingerprint.py"
    spec = importlib.util.spec_from_file_location("_gen_fingerprint_projects", script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    fingerprint = module.generate_fingerprint()
    for name in ("pyproject.toml", "uv.lock"):
        path = Path(git_root) / VLLM_PROJECT / name
        assert fingerprint[f"{VLLM_PROJECT}/{name}"] == (
            hashlib.md5(path.read_bytes()).hexdigest()
        )
