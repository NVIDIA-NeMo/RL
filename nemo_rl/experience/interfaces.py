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

from dataclasses import dataclass
from typing import Any, Optional

from nemo_rl.data.interfaces import LLMMessageLogType, VLMMessageLogType

NEMO_GYM_TASK_INDEX_KEY = "_ng_task_index"
NEMO_GYM_GROUP_ID_KEY = "_ng_group_id"
NEMO_GYM_GROUP_ATTEMPT_KEY = "_ng_group_attempt"
NEMO_GYM_ROLLOUT_INDEX_KEY = "_ng_rollout_index"
# Names owned by Gym (MODEL_SAMPLING_KEY_NAME, MODEL_SAMPLING_HEADER, MODEL_SAMPLING_NULL), copied because their
# readers cannot import nemo_gym: the driver and vLLM-only actors set the row key, and the vLLM chat route also
# serves workers built without nemo_gym (the ModelOpt workers). A test checks they still match.
NEMO_GYM_MODEL_SAMPLING_KEY = "_ng_model_sampling"
NEMO_GYM_MODEL_SAMPLING_HEADER = "x-ng-sampling"
NEMO_GYM_MODEL_SAMPLING_NULL = "null"
# Gym's verify-response field that names why a sample failed.
FAILURE_KIND = "failure_kind"
# Gym's MODEL_FAULT_KINDS minus the model-call kinds; test_default_policy_failure_kinds_follow_gyms_shared_kind_list checks it.
# https://github.com/NVIDIA-NeMo/Gym/blob/main/nemo_gym/core/failure_kinds.py
DEFAULT_POLICY_FAILURE_KINDS = (
    "agent_timeout",
    "agent_command_not_allowed",
    "agent_limit",
    "agent_invalid_output",
    "model_context_limit",
)
# Gym's SKIP_TOKEN_CAPTURE_KEY_NAME, copied because the driver runs without nemo_gym;
# a test checks they still match. True on a rollout RL does not train on (a
# validation rollout), so Gym captures none of its model calls.
NEMO_GYM_SKIP_TOKEN_CAPTURE_KEY = "_ng_skip_token_capture"
NEXT_NEMO_GYM_TASK_INDEX_KEY = "next_ng_task_index"
# Unconsumed suffix of a gap-fill dataloader batch, carried in the async
# collector's rollouts state so a checkpoint cannot strand yielded prompts.
PENDING_PROMPTS_KEY = "pending_prompt_batch"
# Frontier-aligned async checkpoint metadata (rollouts.pt). The frontier key
# holds the checkpoint cut — the resume filter threshold — and the base is
# the ordinal the saved dataloader snapshot resumes yielding from. Together
# they let a resume regenerate every unaccounted prompt instead of skipping
# it.
FRONTIER_ORDINAL_KEY = "frontier_ordinal"
RESUME_BASE_ORDINAL_KEY = "resume_base_ordinal"
# Post-restore replay-buffer metadata: ordinals of the retained prompt groups,
# reported after age/step filtering so the collector can regenerate the rest.
RETAINED_TASK_INDICES_KEY = "retained_task_indices"
# Ordinals already trained but at or above the checkpoint cut (rollouts.pt).
# The resume folds them into the covered set so the re-yielded window drops
# them instead of training them a second time.
TRAINED_TASK_INDICES_KEY = "trained_task_indices"


def nemo_gym_model_sampling(
    *,
    temperature: float,
    top_p: float,
    max_output_tokens: int,
    endpoint_key: str | None,
) -> dict[str, Any]:
    """Build a row's ``_ng_model_sampling``: what Gym applies to the trained agent's model calls.

    ``endpoint_key`` is the row's prompt group when
    ``dynamo_cfg.frontend_args.prompt_group_affinity_ttl_secs`` is set: Gym then
    sends every call that carries it to one Dynamo frontend. None leaves Gym
    picking a frontend or engine per rollout.
    """
    sampling: dict[str, Any] = {
        "temperature": temperature,
        "top_p": top_p,
        "max_output_tokens": max_output_tokens,
    }
    if endpoint_key is not None:
        sampling["endpoint_key"] = endpoint_key
    return sampling


@dataclass
class Completion:
    """A single generated completion for one prompt."""

    message_log: LLMMessageLogType | VLMMessageLogType
    env_extras: Optional[dict[str, Any]]
    truncated: bool
    reward: float
    # The environment's reward before effort shaping and reward penalties, which
    # dynamic sampling filters on. ``None`` means nothing rewrote ``reward``.
    reward_original: Optional[float] = None


@dataclass
class PromptGroupRecord:
    """All completions for a single prompt, with prompt-level metadata."""

    prompt_idx: int
    prompt: LLMMessageLogType | VLMMessageLogType
    extra_env_info: Optional[dict[str, Any]]
    metadata: dict[str, Any]
    completions: list["Completion"]
    rollout_metrics: dict[str, Any]
    loss_multiplier: float = 1.0
