# Copyright (c) 2025, NVIDIA CORPORATION.  All rights reserved.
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
import logging
import os
import shlex
import shutil
import subprocess
import time
from functools import lru_cache
from pathlib import Path
from threading import Lock

import ray
from ray.util import placement_group

dir_path = os.path.dirname(os.path.abspath(__file__))
git_root = os.path.abspath(os.path.join(dir_path, "../.."))
DEFAULT_VENV_DIR = os.path.join(git_root, "venvs")

logger = logging.getLogger(__name__)

# Driver-side state: Ray may dispatch repeated builds to different workers.
G_BUILT_VENVS: dict[tuple[str, str, frozenset[str]], str] = {}
G_VENV_BUILD_LOCKS: dict[tuple[str, str, frozenset[str]], Lock] = {}
G_VENV_CACHE_LOCK = Lock()


def uv_lock_flag() -> str:
    """Return ``--frozen`` when ``UV_FROZEN`` is truthy, else ``--locked``."""
    return (
        "--frozen"
        if os.environ.get("UV_FROZEN", "").strip().lower() in {"1", "true", "yes", "on"}
        else "--locked"
    )


def driver_env_for_workers() -> dict[str, str]:
    """Return a copy of os.environ without the names listed in NRL_WORKER_ENV_EXCLUDE."""
    excluded = {
        name.strip() for name in os.environ.get("NRL_WORKER_ENV_EXCLUDE", "").split(",")
    }
    return {k: v for k, v in os.environ.items() if k not in excluded}


def add_hf_modules_cache_to_pythonpath(env_vars: dict[str, str]) -> dict[str, str]:
    """Make Hugging Face ``trust_remote_code`` modules importable by Ray actors."""
    result = env_vars.copy()
    modules_cache = result.get("HF_MODULES_CACHE")
    if modules_cache is None:
        try:
            from transformers.utils import HF_MODULES_CACHE
        except ImportError:
            return result
        modules_cache = HF_MODULES_CACHE
        result["HF_MODULES_CACHE"] = modules_cache

    pythonpath = result.get("PYTHONPATH", "")
    path_entries = pythonpath.split(os.pathsep) if pythonpath else []
    if modules_cache not in path_entries:
        result["PYTHONPATH"] = os.pathsep.join([modules_cache, *path_entries])
    return result


@lru_cache(maxsize=None)
def create_local_venv(
    py_executable: str, venv_name: str, force_rebuild: bool = False
) -> str:
    """Create a virtual environment using uv and execute a command within it.

    The output can be used as a py_executable for a Ray worker assuming the worker
    nodes also have access to the same file system as the head node.

    This function is cached to avoid multiple calls to uv to create the same venv,
    which avoids duplicate logging.

    Args:
        py_executable (str): Command to run with the virtual environment (e.g., "uv run --frozen")
        venv_name (str): Name of the virtual environment (e.g., "foobar.Worker")
        force_rebuild (bool): If True, force rebuild the venv even if it already exists

    Returns:
        str: Path to the python executable in the created virtual environment
    """
    # A single token that is an executable file is already an interpreter, not a
    # command line to run under uv -- there is nothing to build.
    parts = shlex.split(py_executable)
    if len(parts) == 1 and os.path.isfile(parts[0]) and os.access(parts[0], os.X_OK):
        logger.warning(
            f"{py_executable} is an interpreter, not a uv command, so no venv was built "
            f"for {venv_name}; using it as-is (NEMO_RL_PY_EXECUTABLES_SYSTEM=1 sets every "
            "PY_EXECUTABLES entry to sys.executable)."
        )
        return py_executable

    # This directory is where virtual environments will be installed
    # It is local to the driver process but should be visible to all worker nodes
    # If this directory is not accessible from worker nodes (e.g., on a distributed
    # cluster with non-shared filesystems), you may encounter errors when workers
    # try to access the virtual environments
    #
    # You can override this location by setting the NEMO_RL_VENV_DIR environment variable

    NEMO_RL_VENV_DIR = os.path.normpath(
        os.environ.get("NEMO_RL_VENV_DIR", DEFAULT_VENV_DIR)
    )
    logger.info(f"NEMO_RL_VENV_DIR is set to {NEMO_RL_VENV_DIR}.")

    # Create the venv directory if it doesn't exist
    os.makedirs(NEMO_RL_VENV_DIR, exist_ok=True)

    # Full path to the virtual environment
    venv_path = os.path.join(NEMO_RL_VENV_DIR, venv_name)

    # Force rebuild if requested
    if force_rebuild and os.path.exists(venv_path):
        logger.info(f"Force rebuilding venv at {venv_path}")
        shutil.rmtree(venv_path)

    logger.info(f"Creating new venv at {venv_path}")

    # Resolve the interpreter version the project is pinned to (.python-version
    # at the git root). The venv is created by a Ray actor whose cwd is *not*
    # the git root, so `uv venv` cannot discover the pin on its own and would
    # silently fall back to whatever system interpreter it finds (e.g. 3.12).
    # That mismatch makes uv re-resolve dependencies for the wrong Python and
    # can pull in different package versions than the base venv -- most notably
    # a different `ray`, which then fails Ray worker startup across nodes with
    # "connect() got an unexpected keyword argument". Pin the version explicitly
    # so every per-actor venv matches the driver/base venv.
    python_version_file = os.path.join(git_root, ".python-version")
    pinned_python_version = ""
    if os.path.exists(python_version_file):
        with open(python_version_file) as f:
            pinned_python_version = f.read().strip()

    # Create the virtual environment
    uv_venv_cmd = ["uv", "venv", "--allow-existing"]
    if pinned_python_version:
        uv_venv_cmd += ["--python", pinned_python_version]
    uv_venv_cmd.append(venv_path)
    subprocess.run(uv_venv_cmd, check=True)

    # Execute the command with the virtual environment
    env = os.environ.copy()
    # NOTE: UV_PROJECT_ENVIRONMENT is appropriate here only b/c there should only be
    #  one call to this in the driver. It is not safe to use this in a multi-process
    #  context.
    #  https://docs.astral.sh/uv/concepts/projects/config/#project-environment-path

    env["UV_PROJECT_ENVIRONMENT"] = venv_path

    # Split the py_executable into command and arguments
    exec_cmd = shlex.split(py_executable)
    # Command doesn't matter, since `uv` syncs the environment no matter the command.
    exec_cmd.extend(["echo", f"Finished creating venv {venv_path}"])

    # Run uv sync first to ensure build requirements are set (for --no-build-isolation packages).
    # --inexact: this base-set sync must not prune extras out of a venv that was
    # pre-materialized in the image; pruning and re-adding hardlinked packages would copy
    # them up into the image's final layer.
    subprocess.run(
        ["uv", "sync", uv_lock_flag(), "--inexact", "--directory", git_root],
        env=env,
        check=True,
    )
    subprocess.run(exec_cmd, env=env, check=True)

    # Return the path to the python executable in the virtual environment
    python_path = os.path.join(venv_path, "bin", "python")
    return python_path


# Ray-based helper to create a virtual environment on each Ray node
@ray.remote(num_cpus=1)  # pragma: no cover
def _env_builder(
    py_executable: str, venv_name: str, node_idx: int, force_rebuild: bool = False
):
    # Check if another node is already building
    NEMO_RL_VENV_DIR = os.path.normpath(
        os.environ.get("NEMO_RL_VENV_DIR", DEFAULT_VENV_DIR)
    )
    venv_path = Path(NEMO_RL_VENV_DIR) / venv_name
    python_path = venv_path / "bin" / "python"
    started_file = venv_path / "STARTED_ENV_BUILDER"

    # Skip early return if force_rebuild is True
    if not force_rebuild and python_path.exists():
        logger.info(f"Using existing venv at {venv_path}")
        return str(python_path)

    # Sleep to stagger node startup
    time.sleep(1 * node_idx)

    if started_file.exists():
        # Another node is already building, wait for completion
        logger.info(
            f"Node {node_idx}: Another node is building {venv_name}, skipping..."
        )
        # Wait for the venv to be ready (check for python executable)
        python_path = venv_path / "bin" / "python"
        while not python_path.exists():
            time.sleep(1)
        return str(python_path)

    # Create the venv directory if needed
    venv_path.mkdir(parents=True, exist_ok=True)

    # Touch the started file to signal we're building
    started_file.touch()
    try:
        # Create the virtual environment on this node
        return create_local_venv(py_executable, venv_name, force_rebuild=force_rebuild)
    finally:
        # Clean up the started file
        if started_file.exists():
            started_file.unlink()


def create_local_venv_on_each_node(py_executable: str, venv_name: str) -> str:
    """Prepare a venv once per driver for a Python command, path and node set.

    Args:
        py_executable (str): Command to run with the virtual environment
        venv_name (str): Name of the virtual environment

    Returns:
        str: Path to the python executable in the created virtual environment
    """
    # Skip nodes with 0 CPUs (e.g. unschedulable head nodes) — including them
    # makes the STRICT_SPREAD placement group infeasible.
    nodes = [
        n
        for n in ray.nodes()
        if n.get("Alive", False) and n.get("Resources", {}).get("CPU", 0) > 0
    ]
    venv_dir = os.path.abspath(os.environ.get("NEMO_RL_VENV_DIR", DEFAULT_VENV_DIR))
    key = (
        py_executable,
        os.path.normpath(os.path.join(venv_dir, venv_name)),
        frozenset(node["NodeID"] for node in nodes),
    )
    with G_VENV_CACHE_LOCK:
        build_lock = G_VENV_BUILD_LOCKS.setdefault(key, Lock())
    with build_lock:
        if key in G_BUILT_VENVS:
            return G_BUILT_VENVS[key]
        num_nodes = len(nodes)
        # Reserve one CPU on each node using a STRICT_SPREAD placement group
        bundles = [{"CPU": 1} for _ in range(num_nodes)]
        pg = placement_group(bundles=bundles, strategy="STRICT_SPREAD")
        try:
            ray.get(pg.ready())
            force_rebuild = (
                os.environ.get("NRL_FORCE_REBUILD_VENVS", "false").lower() == "true"
            )
            # Launch one actor per node
            actors = [
                _env_builder.options(placement_group=pg).remote(
                    py_executable, venv_name, i, force_rebuild
                )
                for i, _ in enumerate(nodes)
            ]
            # Ensure setup runs on each node
            paths = ray.get(actors)
            # Normalize paths to handle double slashes and other path inconsistencies
            normalized_paths = [os.path.normpath(p) for p in paths]
            assert len(set(normalized_paths)) == 1, (
                f"All nodes should have the same venv, but got: {set(normalized_paths)}"
            )
        finally:
            # Clean up the placement group even if setup fails
            ray.util.remove_placement_group(pg)
        # Never rebuild a prepared environment while actors may be using it.
        G_BUILT_VENVS[key] = paths[0]
        # Return the common venv Python path
        return paths[0]


def make_actor_runtime_env(
    actor_class_fqn: str,
    *,
    extra_env_vars: dict[str, str] | None = None,
) -> dict:
    """Build a Ray ``runtime_env`` for one of our registered actors.

    Resolves the actor's tier-specific py_executable via the registry,
    materializes a per-node venv when uv-managed, and packages it with
    ``VIRTUAL_ENV`` / ``UV_PROJECT_ENVIRONMENT`` env vars so workers see
    the same interpreter as the driver. Additional actor-specific environment
    variables can be supplied via ``extra_env_vars``.

    Used by ReplayBuffer and AsyncTrajectoryCollector
    — two actors that need the VLLM tier's venv on every node. Also
    used by the SGLang router and SGLang generation engines (SGLANG tier).
    """
    # Local import — venvs.py is dep-light; the registry imports
    # PY_EXECUTABLES which transitively pulls heavier deps.
    from nemo_rl.distributed.ray_actor_environment_registry import (
        get_actor_python_env,
    )

    py_exec = get_actor_python_env(actor_class_fqn)
    if py_exec.startswith("uv"):
        py_exec = create_local_venv_on_each_node(py_exec, actor_class_fqn)
    venv = os.path.dirname(os.path.dirname(py_exec))  # strip bin/python
    env_vars = add_hf_modules_cache_to_pythonpath(
        {
            **driver_env_for_workers(),
            "VIRTUAL_ENV": venv,
            "UV_PROJECT_ENVIRONMENT": venv,
        }
    )
    if extra_env_vars:
        env_vars.update(extra_env_vars)
    return {
        "py_executable": py_exec,
        "env_vars": env_vars,
    }
