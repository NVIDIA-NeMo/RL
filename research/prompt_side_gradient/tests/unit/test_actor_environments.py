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

import shlex
from pathlib import Path

from prompt_side_gradient.actor_environments import (
    POLICY_WORKER,
    register_actor_environments,
)

from nemo_rl.distributed.ray_actor_environment_registry import (
    ACTOR_ENVIRONMENT_REGISTRY,
)
from nemo_rl.distributed.virtual_cluster import PY_EXECUTABLES


def test_policy_worker_selects_research_project(monkeypatch):
    monkeypatch.delenv("NEMO_RL_PY_EXECUTABLES_SYSTEM", raising=False)
    monkeypatch.setitem(ACTOR_ENVIRONMENT_REGISTRY, POLICY_WORKER, "previous")
    register_actor_environments()
    project = Path(__file__).resolve().parents[2]
    assert shlex.split(ACTOR_ENVIRONMENT_REGISTRY[POLICY_WORKER]) == [
        "uv",
        "run",
        "--locked",
        "--directory",
        str(project),
    ]


def test_policy_worker_respects_system_interpreter(monkeypatch):
    monkeypatch.setenv("NEMO_RL_PY_EXECUTABLES_SYSTEM", "1")
    monkeypatch.setitem(ACTOR_ENVIRONMENT_REGISTRY, POLICY_WORKER, "previous")
    register_actor_environments()
    assert ACTOR_ENVIRONMENT_REGISTRY[POLICY_WORKER] == PY_EXECUTABLES.SYSTEM
