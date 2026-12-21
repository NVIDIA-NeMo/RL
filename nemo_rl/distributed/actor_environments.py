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
"""Which uv environment each Ray actor needs. The single source of truth.

An actor runs on the driver's interpreter (``None``), in a venv of root
``pyproject.toml`` extras (a list), or in a venv of a backend's own uv project
(``UvProject``, e.g. ``packages/vllm``), whose ``pyproject.toml`` and ``uv.lock``
pin that backend independently of the root lock.

Two readers:

* ``nemo_rl.distributed.ray_actor_environment_registry`` imports
  ``ACTOR_ENVIRONMENTS`` and turns it into ``py_executable`` strings at runtime.
* ``docker/Dockerfile`` runs this file **as a script** to list the venvs it must
  pre-build, so the image ships one venv per actor.

DO NOT IMPORT ANYTHING FROM ``nemo_rl`` HERE, AND KEEP IT STDLIB-ONLY.
The Dockerfile runs this from the dependency layer, where ``pyproject.toml``,
``uv.lock`` and a handful of standalone files exist, but the rest of the
``nemo_rl`` package does not (see the ``COPY`` directives in
``docker/Dockerfile``). Running it as a script rather than importing it is what
keeps ``nemo_rl/__init__.py`` -- which is copied in, and does real work at import
-- from executing there. An import added here breaks the image build in its most
expensive layer.
``tests/unit/distributed/test_actor_environments.py`` enforces this.
"""

# Keeps the annotations below from being evaluated at runtime, so this module also
# runs under interpreters older than the one the image pins.
from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import PurePosixPath


@dataclass(frozen=True)
class UvProject:
    """A venv built from a backend's own uv project instead of root extras.

    Args:
        path: The project directory, relative to the repository root.
        extras: Extras of that project to add.
    """

    path: str
    extras: tuple[str, ...] = ()

    @property
    def backend(self) -> str:
        """Name the Dockerfile's SKIP_<BACKEND>_BUILD flags use for this project."""
        return PurePosixPath(self.path).name


VLLM_PROJECT = "packages/vllm"

NEMO_GYM_ACTOR_FQN = "nemo_rl.environments.nemo_gym.NemoGym"
ROLLOUT_REASSEMBLER_ACTOR_FQN = (
    "nemo_rl.experience.rollout_reassembler_actor.RolloutReassemblerActor"
)

# Actor fully-qualified name -> the uv environment its virtual environment needs.
# ``None`` means the actor runs on the driver's interpreter and gets no venv. A list
# names extras of the root pyproject.toml, which must exist in its
# ``[project.optional-dependencies]``; a ``UvProject``'s extras must exist in that
# project's pyproject.toml.
ACTOR_ENVIRONMENTS: dict[str, list[str] | UvProject | None] = {
    # vLLM workers always get nemo_gym. Token capture (token_capture.enabled)
    # imports nemo_gym inside the worker, and worker venvs are cached by actor class
    # name -- a venv prebuilt without it is reused as-is, so the extras have to
    # be fixed here rather than swapped in at runtime.
    "nemo_rl.models.generation.vllm.vllm_worker.VllmGenerationWorker": UvProject(
        VLLM_PROJECT, ("nemo_gym",)
    ),
    "nemo_rl.models.generation.vllm.vllm_worker_async.VllmAsyncGenerationWorker": (
        UvProject(VLLM_PROJECT, ("nemo_gym",))
    ),
    "nemo_rl.models.generation.sglang.sglang_worker.SGLangGenerationWorker": ["sglang"],
    "nemo_rl.models.policy.workers.automodel_policy_worker.AutomodelPolicyWorker": [
        "automodel"
    ],
    "nemo_rl.models.value.workers.automodel_value_worker.AutomodelValueWorker": [
        "automodel"
    ],
    # MegatronPolicyWorker also gets nemo_gym: Megatron token capture
    # (token_capture.enabled with backend=megatron) imports nemo_gym inside the
    # worker process via TQMegatronTokenStager / TQMegatronPromptPreparer, and the
    # cached venv is reused as-is, so the extra has to be fixed here. The SFT
    # worker subclasses MegatronPolicyWorker and must resolve to the same venv
    # (tests/unit/data/test_energon_sft_v2.py); the value worker never hosts
    # capture and stays on plain "mcore".
    "nemo_rl.models.policy.workers.megatron_policy_worker.MegatronPolicyWorker": [
        "mcore",
        "nemo_gym",
    ],
    "nemo_rl.models.value.workers.megatron_value_worker.MegatronValueWorker": ["mcore"],
    "nemo_rl.data.energon.sft_worker.SFTMegatronPolicyWorker": [
        "mcore",
        "nemo_gym",
    ],
    "nemo_rl.models.generation.trtllm.trtllm_worker_async.TrtllmAsyncGenerationWorker": [
        "trtllm"
    ],
    "nemo_rl.environments.math_environment.MathEnvironment": None,
    "nemo_rl.environments.math_environment.MathMultiRewardEnvironment": None,
    "nemo_rl.environments.vlm_environment.VLMEnvironment": None,
    "nemo_rl.environments.code_environment.CodeEnvironment": None,
    "nemo_rl.environments.reward_model_environment.RewardModelEnvironment": None,
    "nemo_rl.environments.code_jaccard_environment.CodeJaccardEnvironment": None,
    "nemo_rl.environments.games.sliding_puzzle.SlidingPuzzleEnv": None,
    # AsyncTrajectoryCollector needs the vLLM environment to handle exceptions
    # from VllmGenerationWorker.
    "nemo_rl.algorithms.async_utils.AsyncTrajectoryCollector": UvProject(VLLM_PROJECT),
    # ReplayBuffer needs the vLLM environment to handle trajectory data from
    # VllmGenerationWorker.
    "nemo_rl.algorithms.async_utils.ReplayBuffer": UvProject(VLLM_PROJECT),
    # Captured rollout finalization imports Gym's staging/rebuild package.
    ROLLOUT_REASSEMBLER_ACTOR_FQN: ["nemo_gym"],
    # transfer_queue + mooncake are core dependencies: no extra venv.
    "nemo_rl.data_plane.mooncake_storage_unit.MooncakeStorageUnit": None,
    "nemo_rl.environments.tools.retriever.RAGEnvironment": None,
    NEMO_GYM_ACTOR_FQN: ["nemo_gym"],
    # ModelOpt quantization-aware workers
    "nemo_rl.modelopt.models.generation.vllm_quant_worker.VllmQuantGenerationWorker": (
        UvProject(VLLM_PROJECT, ("modelopt",))
    ),
    "nemo_rl.modelopt.models.generation.vllm_quant_worker.VllmQuantAsyncGenerationWorker": (
        UvProject(VLLM_PROJECT, ("modelopt",))
    ),
    "nemo_rl.modelopt.models.policy.workers.automodel_quant_policy_worker.AutomodelQuantPolicyWorker": [
        "modelopt",
        "automodel",
    ],
    "nemo_rl.modelopt.models.policy.workers.megatron_quant_policy_worker.MegatronQuantPolicyWorker": [
        "modelopt",
        "mcore",
    ],
}


def _build_stage(environment: list[str] | UvProject) -> str:
    """Which image layer can finish this venv.

    The tensorrt_llm wheel is only built in the TRT-LLM layer, so those venvs get
    their third-party packages in two steps; everything else finishes in the
    dependency layer.
    """
    if isinstance(environment, UvProject):
        return "deps"
    return "trtllm" if "trtllm" in environment else "deps"


def _skip_names(environment: list[str] | UvProject) -> set[str]:
    """Names a SKIP_<NAME>_BUILD flag can drop this venv by."""
    if isinstance(environment, UvProject):
        return {environment.backend, *environment.extras}
    return set(environment)


def sync_flags(environment: list[str] | UvProject) -> str:
    """The ``uv sync`` flags that build this venv's third-party packages.

    A backend project depends on nemo-rl by path; its source is not in the
    Dockerfile's dependency layer, so that sync leaves it out like the root's own
    project, and the release stage installs it.
    """
    extras = environment.extras if isinstance(environment, UvProject) else environment
    flags = " ".join(f"--extra {extra}" for extra in extras)
    if isinstance(environment, UvProject):
        project = f"--directory {environment.path} --no-install-package nemo-rl"
        return f"{project} {flags}".rstrip()
    return flags


def main(argv: list[str]) -> int:
    r"""Print "<actor FQN>\t<stage>\t<uv sync flags>" for uv-managed actors.

    Usage: actor_environments.py [<stage>] [<skip extra> ...]

    ``<stage>`` is "deps" or "trtllm" (omit for all). Any extras listed after it
    are skipped, which is how the Dockerfile honors SKIP_VLLM_BUILD and friends; a
    backend project is skipped by its directory name (``vllm`` for packages/vllm).
    Filtering on the declared environment -- rather than on a substring of the actor
    name -- is what makes SKIP_VLLM_BUILD also skip actors like
    AsyncTrajectoryCollector, whose name contains no "vllm".
    """
    stage = argv[1] if len(argv) > 1 and argv[1] != "all" else None
    if stage not in (None, "deps", "trtllm"):
        print(f"unknown stage: {stage!r}", file=sys.stderr)
        return 2
    skip = set(argv[2:])
    known = {
        name
        for environment in ACTOR_ENVIRONMENTS.values()
        if environment is not None
        for name in _skip_names(environment)
    }
    unknown = skip - known
    if unknown:
        print(f"unknown extras: {sorted(unknown)}", file=sys.stderr)
        return 2
    for actor_fqn, environment in sorted(ACTOR_ENVIRONMENTS.items()):
        if environment is None or skip & _skip_names(environment):
            continue
        actor_stage = _build_stage(environment)
        if stage is not None and actor_stage != stage:
            continue
        print(actor_fqn, actor_stage, sync_flags(environment), sep="\t")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
