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

import tomllib
from pathlib import Path

from nemo_rl.distributed.actor_environments import ACTOR_ENVIRONMENTS, UvProject
from nemo_rl.distributed.virtual_cluster import (
    PY_EXECUTABLES,
    git_root,
    uv_project_py_executable,
    uv_py_executable,
)

# Actor FQN -> the py_executable its workers launch under: root extras, or a
# backend's own uv project (UvProject). The table is
# nemo_rl.distributed.actor_environments, which docker/Dockerfile also reads to
# pre-build one venv per actor into the image.
#
# NEMO_RL_PY_EXECUTABLES_SYSTEM=1 is not checked here. PY_EXECUTABLES and
# uv_py_executable both already return the driver's interpreter when it is set,
# so there is one place that knows about the flag rather than two.


def actor_py_executable(environment: list[str] | UvProject | None) -> str:
    """The py_executable an ACTOR_ENVIRONMENTS entry launches its workers under."""
    if environment is None:
        return PY_EXECUTABLES.SYSTEM
    if isinstance(environment, UvProject):
        return uv_project_py_executable(environment.path, environment.extras)
    return uv_py_executable(environment)


ACTOR_ENVIRONMENT_REGISTRY: dict[str, str] = {
    actor_fqn: actor_py_executable(environment)
    for actor_fqn, environment in ACTOR_ENVIRONMENTS.items()
}


def _reject_undeclared_extras() -> None:
    """Fail at import if an actor names an extra or a uv project that does not exist.

    Without this a typo like "mcore2" builds a valid-looking
    ``uv run --locked --extra mcore2 ...`` and only fails when that actor first
    launches -- and during an image build not even then, because
    nemo_rl/utils/prefetch_venvs.py catches the per-actor error and exits 0.
    The check lives here rather than in actor_environments.py because that module
    must stay dependency-free: docker/Dockerfile runs it from a layer where the
    rest of the source tree does not exist.
    """
    for actor_fqn, environment in ACTOR_ENVIRONMENTS.items():
        if environment is None:
            continue
        if isinstance(environment, UvProject):
            pyproject = Path(git_root) / environment.path / "pyproject.toml"
            if not pyproject.is_file():
                raise ValueError(
                    f"{actor_fqn!r} in nemo_rl/distributed/actor_environments.py "
                    f"names the uv project {environment.path!r}, which has no "
                    "pyproject.toml"
                )
            extras: tuple[str, ...] | list[str] = environment.extras
        else:
            pyproject = Path(git_root) / "pyproject.toml"
            extras = environment
        unknown = set(extras) - _declared_extras(pyproject)
        if unknown:
            relative = pyproject.relative_to(git_root)
            raise ValueError(
                f"{actor_fqn!r} in nemo_rl/distributed/actor_environments.py names "
                f"extras {sorted(unknown)} that are not in "
                f"[project.optional-dependencies] of {relative}"
            )


def _declared_extras(pyproject: Path) -> set[str]:
    with open(pyproject, "rb") as f:
        return set(tomllib.load(f)["project"].get("optional-dependencies", {}))


_reject_undeclared_extras()


def get_actor_python_env(actor_class_fqn: str) -> str:
    if actor_class_fqn in ACTOR_ENVIRONMENT_REGISTRY:
        return ACTOR_ENVIRONMENT_REGISTRY[actor_class_fqn]
    else:
        raise ValueError(
            f"No actor environment registered for {actor_class_fqn}. "
            f"You're attempting to create an actor ({actor_class_fqn}) "
            "without specifying a python environment for it. Please either "
            "add the actor to ACTOR_ENVIRONMENTS in nemo_rl/distributed/actor_environments.py, "
            "register it at runtime with ACTOR_ENVIRONMENT_REGISTRY[fqn] = <py_executable> "
            "(the path for workers defined outside this repo), "
            "or pass a py_executable to the RayWorkerBuilder. If you're unsure about which "
            "environment to use, a good default is PY_EXECUTABLES.SYSTEM for ray actors that "
            "don't have special dependencies. If you do have special dependencies (say, you're "
            "adding a new generation framework or training backend), you'll need to specify the "
            "appropriate environment. See uv.md for more details."
        )
