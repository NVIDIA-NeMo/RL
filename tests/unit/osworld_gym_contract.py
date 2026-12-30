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
from dataclasses import asdict
from pathlib import Path
from typing import Any
from unittest.mock import patch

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


def scored_context_stop(*, policy: str, score: float) -> dict[str, Any]:
    """Run the pinned Gym adapter and response builder without a desktop or server."""
    # Only the Gym test lane installs the agent's dependencies.
    from nemo_gym.core import NeMoGymResponseCreateParamsNonStreaming
    from responses_api_agents.osworld_agent.adapter_agents import (
        NemotronV3NanoOmniAgent,
    )
    from responses_api_agents.osworld_agent.app import (
        OSWorldRunRequest,
        _build_response,
    )
    from responses_api_agents.osworld_agent.client import _episode_end_kind
    from responses_api_agents.osworld_agent.reward_modes import reward_from_score
    from responses_api_agents.osworld_agent.rollout_outcome import (
        RolloutOutcomeFacts,
        classify_rollout_outcome,
    )

    agent = NemotronV3NanoOmniAgent(
        model="policy",
        max_steps=10,
        context_overflow_policy="stop",
        unterminated_episode_policy=policy,
    )
    overflow = ValueError(
        "Error code: 400 - This model's maximum context length is 64000 tokens"
    )
    with patch.object(agent, "call_llm", side_effect=overflow):
        text, actions, info = agent.predict("Click.", {"screenshot": b"first"})
    terminal = actions[0] if actions else None
    outcome = classify_rollout_outcome(
        RolloutOutcomeFacts(
            evaluation_completed=True,
            terminal_action=terminal,
            policy_stop_reason=info.get("agent_outcome"),
        )
    )
    return _build_response(
        OSWorldRunRequest(
            responses_create_params=NeMoGymResponseCreateParamsNonStreaming(input=[]),
            verifier_metadata={"task_id": "desktop"},
        ),
        {
            **asdict(outcome),
            "score": score,
            "reward": reward_from_score("binary", score, terminal),
            "episode_end": _episode_end_kind(terminal, info.get("forced_terminal")),
            "steps": [
                {
                    "step": 0,
                    "model_text": text,
                    "actions": actions,
                    "info": {"agent": info},
                }
            ],
        },
        "policy",
        1.0,
        0.9,
    ).model_dump(mode="json")
