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

import runpy
from collections.abc import Callable
from pathlib import Path
from typing import Any

GYM_ROOT = Path(__file__).resolve().parents[2] / "3rdparty/Gym-workspace/Gym"


def load_legacy_identity_contract(
    task_id: str,
) -> tuple[Callable[..., dict[str, Any]], dict[str, Any]]:
    """Load Gym's stdlib-only resolver and give every legacy field a valid value."""
    trajectory = runpy.run_path(
        str(GYM_ROOT / "responses_api_agents/osworld_agent/trajectory.py")
    )
    fields = {
        *trajectory["_CALLER_IDENTITY_FIELDS"],
        "context_compaction_contract_version",
    }
    values = {
        "context_compaction_contract_version": 2,
        "context_compaction_rollout_id": "stale-legacy-rollout",
        "context_compaction_group_id": "stale-legacy-group",
        "context_compaction_task_id": task_id,
        "context_compaction_rollout_index": 0,
        "context_compaction_attempt_index": 0,
    }
    return trajectory["resolve_trajectory_identity"], {
        field: values[field] for field in sorted(fields)
    }
