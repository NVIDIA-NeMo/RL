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
import asyncio
import copy
import errno
import json
import logging
import math
import os
import secrets
import shutil
import signal
import subprocess
import sys
import threading
import urllib.parse
import urllib.request
from collections import Counter
from collections.abc import AsyncGenerator, Awaitable, Collection, Iterator, Mapping
from dataclasses import dataclass, field, replace
from functools import lru_cache
from pathlib import Path
from time import monotonic, sleep
from typing import (
    TYPE_CHECKING,
    Any,
    Dict,
    List,
    NotRequired,
    Optional,
    Protocol,
    Self,
    TypedDict,
)

import ray
import torch
from nemo.lens.resources.attributes import (
    OTEL_RESOURCE_ATTRIBUTES_ENV,
    extend_otel_resource_attributes,
)
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator
from ray.exceptions import RayError, RayTaskError
from ray.util.placement_group import (
    PlacementGroup,
    placement_group,
    remove_placement_group,
)
from ray.util.scheduling_strategies import (
    NodeAffinitySchedulingStrategy,
    PlacementGroupSchedulingStrategy,
)
from transformers import PreTrainedTokenizerBase

from nemo_rl.data.interfaces import NemoGymSourceIdentity
from nemo_rl.data.multimodal_utils import (
    ROLLOUT_MATCHED_MEDIA_KEY,
    WIRE_MULTIMODAL_FIELDS,
    PackedTensor,
    attach_image_model_inputs_to_message,
    extract_input_media_sources_from_responses_messages,
    image_size_from_source,
    media_sources_equal,
    uses_image_placeholder,
)
from nemo_rl.data_plane.schema import MASK_SAMPLE
from nemo_rl.distributed.actor_environments import NEMO_GYM_ACTOR_FQN
from nemo_rl.distributed.virtual_cluster import (
    DEFAULT_GYM_PORT_RANGE_HIGH,
    DEFAULT_GYM_PORT_RANGE_LOW,
    _get_free_port_local,
    _get_node_ip_local,
)
from nemo_rl.environments.gym_checkpoint_adapter import (
    GymCheckpointAdapter,
    GymCheckpointCommitSummary,
    GymCheckpointEpisode,
    GymCheckpointInstance,
    GymCheckpointPrepareSummary,
)
from nemo_rl.environments.interfaces import EnvironmentInterface
from nemo_rl.environments.nemo_gym_multi_harness import (
    HARNESS_RESULT_KEY,
    MULTI_HARNESS_CONFIG_KEY,
    EnvironmentServerInfo,
    MultiHarnessConfig,
    MultiHarnessRoutes,
    describe_environment_server,
    parse_multi_harness,
    resolve_multi_harness,
)
from nemo_rl.environments.nemo_gym_multimodal import (
    _has_image_before_first_trainable_output,
    _index_per_turn_images,
    _is_trainable_output_item,
    _without_initial_media_sources,
    normalize_media_in_examples,
)
from nemo_rl.environments.nemo_gym_shards import (
    DEFAULT_PLACEMENT_STRATEGY,
    GYM_LOG_DIR_KEY,
    SHARDING_CONFIG_KEYS,
    ShardConfigError,
    ShardPlan,
    ShardSetupError,
    ShardSpec,
    apply_shard_log_dir,
    apply_shard_overlay,
    build_environment_server_routes,
    build_route_shard_map,
    parse_shard_plan,
)
from nemo_rl.environments.nemo_gym_task import (
    get_nemo_gym_attribution_key,
    get_nemo_gym_task_input,
    is_nemo_gym_task,
)
from nemo_rl.environments.nemotron_utils import (
    RolloutGeometryUnderdetermined,
    count_image_placeholder_runs,
    predicted_static_image_num_tokens,
    supports_image_placeholder_run_parity,
)
from nemo_rl.environments.utils import (
    DEFAULT_ENV_SHUTDOWN_TIMEOUT_SECONDS,
    shutdown_environments,
)
from nemo_rl.experience.failures import (
    GymAdmissionClosed,
    GymRowFailure,
    GymTerminalEpisodeFailure,
    GymTransportError,
    RolloutDataFailure,
    http_status_is_infra,
)
from nemo_rl.experience.interfaces import (
    NEMO_GYM_GROUP_ATTEMPT_KEY,
    NEMO_GYM_GROUP_ID_KEY,
    NEMO_GYM_ROLLOUT_INDEX_KEY,
    NEMO_GYM_SKIP_TOKEN_CAPTURE_KEY,
)
from nemo_rl.experience.mask_sample_rules import (
    copy_rule_fields,
    parse_mask_sample_rules,
)
from nemo_rl.experience.reward_penalties import scored_text_checks
from nemo_rl.models.generation.dynamo.config import (
    dynamo_enabled,
)
from nemo_rl.models.generation.interfaces import (
    resolve_routed_experts_dtype_name_for_model,
    should_use_async_rollouts,
)
from nemo_rl.models.generation.score_centering import (
    build_score_centering_request_overrides,
)
from nemo_rl.models.generation.vllm.config import enable_vllm_turn_priority
from nemo_rl.models.policy import PolicyConfig, TokenizerConfig
from nemo_rl.telemetry.instrumentation import (
    accepts_trace_context,
    is_span_group_enabled,
    streaming_umbrella_span,
)
from nemo_rl.telemetry.setup import (
    get_telemetry_handle,
    init_telemetry_worker,
    instrument_aiohttp_client,
    job_resource_attributes,
    rl_telemetry_config,
    shutdown_telemetry,
)
from nemo_rl.telemetry.span_groups import RLSpanGroup
from nemo_rl.utils.config import warn_if_config_path_overridden
from nemo_rl.utils.routed_experts_codec import (
    decode_routed_experts,
    slice_routed_experts,
)
from nemo_rl.utils.timer import Timer
from nemo_rl.utils.venvs import make_actor_runtime_env

if TYPE_CHECKING:
    from nemo_gym.rollouts import LoopingAssessmentStats, LoopingAssessor

logger = logging.getLogger(__name__)

NEMO_GYM_GRACEFUL_SHUTDOWN_TIMEOUT_S = 120
# How long the Gym servers get to exit, from the SIGINT NemoGym.shutdown() sends
# them, before whatever is still running is killed. At the end of a run
# shutdown_environments() gives the whole actor shutdown
# DEFAULT_ENV_SHUTDOWN_TIMEOUT_SECONDS and then kills the actor. Gym's own
# shutdown runs inside this window; the rest of the budget is for the kills and
# the telemetry flush that follow.
NEMO_GYM_LEFTOVER_SERVER_TIMEOUT_S = DEFAULT_ENV_SHUTDOWN_TIMEOUT_SECONDS / 2

# The server-type keys Gym nests under a top-level config entry. Gym's
# constant is private (nemo_gym.discovery._SERVER_GROUP_KEYS), and the literal
# list also appears in global_config.py, config_types.py, and cli/env.py.
GYM_SERVER_TYPE_KEYS = (
    "responses_api_agents",
    "responses_api_models",
    "resources_servers",
    "environment_servers",
)

# Shard name used when the job is unsharded, so a single actor and a sharded
# set have the same shape and callers need only one code path.
DEFAULT_SHARD_NAME = "nemo_gym"

# Logical CPUs reserved per shard bundle. This is a scheduling reservation, not
# a limit: it decides whether a node can host a shard and steers Ray away from
# stacking other CPU work there. Gym's subprocesses are not metered against it,
# so a shard can use more than it reserves. Override per shard for known-heavy
# stacks (e.g. code_gen and its sandbox pool).
DEFAULT_SHARD_CPUS = 8

# Waiting for STRICT_SPREAD bundles. Failing here means the allocation has
# fewer usable nodes than the plan needs, which is worth reporting quickly.
DEFAULT_SHARD_PG_READY_TIMEOUT_SECONDS = 180.0

# Waiting for a shard to finish _spinup. Generous because a node that has never
# run Gym builds every server's venv first; with venvs baked into the image
# this is far shorter.
DEFAULT_SHARD_SPINUP_TIMEOUT_SECONDS = 1800.0
DEFAULT_SHARD_DRAIN_TIMEOUT_SECONDS = NEMO_GYM_GRACEFUL_SHUTDOWN_TIMEOUT_S

# Kept local so the Gym actor does not depend on model-config dtype resolution.
# Must cover every name resolve_routed_experts_dtype can produce.
_ROUTED_EXPERTS_DTYPES = {
    "int8": torch.int8,
    "int16": torch.int16,
    "int32": torch.int32,
}

DEFAULT_INVALID_TOOL_CALL_PATTERNS = [
    "<tool_call>",
    "</tool_call>",
    "<function_call>",
    "</function_call>",
]
DEFAULT_THINKING_TAGS = ["<think>", "</think>"]


def _normalize_gym_validity(result: dict) -> dict:
    """Project Forest verifier masks into the existing downstream masking contract."""
    normalized = dict(result)
    config = dict(result.get("instance_config") or {})
    config["mask_sample"] = bool(result.get("mask_sample") or config.get("mask_sample"))
    normalized["instance_config"] = config
    return normalized


def _count_structured_response_tokens(
    tokenizer: PreTrainedTokenizerBase,
    *,
    reasoning_text: str,
    answer_text: str,
) -> tuple[int, int] | None:
    """Count tokens in Gym-extracted reasoning and answer text."""
    reasoning_text = reasoning_text.strip()
    answer_text = answer_text.strip()
    if not reasoning_text and not answer_text:
        return None
    return (
        len(tokenizer.encode(reasoning_text, add_special_tokens=False))
        if reasoning_text
        else 0,
        len(tokenizer.encode(answer_text, add_special_tokens=False))
        if answer_text
        else 0,
    )


def _require_resolved_agent_refs(nemo_gym_examples: list[dict]) -> None:
    """Require Gym to resolve real agent references for flat rows.

    For flat rows, ``run_examples`` resolves ``task_source`` to ``agent_ref``
    in place before it returns. Materialized tasks use taskset attribution instead.
    Unguarded, a flat row
    that was not resolved surfaces as ``KeyError: 'agent_ref'`` inside a Ray TaskError
    inside an ExceptionGroup, forty lines from anything that names the cause.

    The cause worth naming is a version skew rather than a bad row. ``task_source`` routing
    is new: an older Gym has no resolver, so a dataset prepared with a current Gym -- which
    strips ``agent_ref`` and stamps ``task_source`` instead -- arrives unroutable. That
    happens when the Gym actor's venv is older than the checkout that prepared the data,
    which is what ``NRL_FORCE_REBUILD_VENVS=true`` exists to correct.
    """
    unresolved = [
        index
        for index, row in enumerate(nemo_gym_examples)
        if not is_nemo_gym_task(row) and not (row.get("agent_ref") or {}).get("name")
    ]
    if not unresolved:
        return
    task_sources = sorted(
        {
            source
            for index in unresolved
            if (source := nemo_gym_examples[index].get("task_source")) is not None
        }
    )
    raise RuntimeError(
        f"{len(unresolved)} of {len(nemo_gym_examples)} rollout rows have no agent_ref "
        "after run_examples(), so Gym cannot route them and neither can this actor. "
        + (
            f"They carry task_source {task_sources}, which a current Gym resolves and an "
            "older one ignores -- the Gym in this actor's venv is most likely older than "
            "the checkout that prepared the data. Rebuild the actor venvs "
            "(NRL_FORCE_REBUILD_VENVS=true) so both come from the same Gym."
            if task_sources
            else "They carry no task_source either, so nothing can route them: the "
            "dataset was prepared without routing information."
        )
    )


class NemoGymPostprocessConfig(BaseModel):
    """NeMo-RL postprocessing options nested under ``env.nemo_gym``."""

    model_config = ConfigDict(extra="allow")

    invalid_tool_call_patterns: list[str] | None = None
    thinking_tags: list[str] | None = None
    truncate_noncontiguous_episodes: bool = False
    assess_looping: bool = False
    looping_workers: int | None = Field(default=None, ge=1)


def validate_looping_reward_safeguard(env: dict[str, Any], *, enabled: bool) -> None:
    """Require diagnostic labels on every Gym shard before objective zeroing."""
    if not enabled:
        return
    if not env.get("should_use_nemo_gym"):
        raise ValueError(
            "zero_looping_rewards requires NeMo Gym with assess_looping=true"
        )
    gym_config = env["nemo_gym"]
    plan = parse_shard_plan(gym_config)
    configs = (
        [apply_shard_overlay(gym_config, plan, shard) for shard in plan.shards]
        if plan is not None
        else [gym_config]
    )
    if not all(
        NemoGymPostprocessConfig.model_validate(config).assess_looping
        for config in configs
    ):
        raise ValueError(
            "zero_looping_rewards requires env.nemo_gym.assess_looping=true on every shard"
        )


def _prepare_materialized_nemo_gym_rows(
    rows: list[dict],
    environment_server_routes: Mapping[str, str],
    multi_harness: MultiHarnessRoutes | None = None,
) -> None:
    """Resolve materialized task destinations and episode IDs.

    Gym's in-memory collector expects the destination on materialized task rows.
    It constructs the episode request itself. RL attributes these rows to their
    taskset without inspecting the Environment Server's agents.
    """
    # Gym is an optional worker dependency, unavailable in the training driver.
    from nemo_gym.episode_types import TaskId
    from nemo_gym.rollout_correlation import maybe_rollout_id_from_run_body

    for row in rows:
        if not is_nemo_gym_task(row):
            continue
        TaskId.model_validate(row["task_id"])
        server_name = get_nemo_gym_route_name(
            row, environment_server_routes, multi_harness
        )
        row["_ng_environment_server"] = server_name
        if maybe_rollout_id_from_run_body(row) is None:
            # Sync training and validation carry RL group coordinates instead
            # of Gym task indices. Include the retry attempt without using
            # Gym's reserved '-a<N>' suffix.
            row[_NG_ROLLOUT_ID_BODY_KEY] = (
                f"{row[NEMO_GYM_GROUP_ID_KEY]}-g{row[NEMO_GYM_ROLLOUT_INDEX_KEY]}"
                f"-t{row[NEMO_GYM_GROUP_ATTEMPT_KEY]}"
            )


def _require_nemo_gym_response_without_capture(
    row: dict, result: Any, *, token_capture_enabled: bool
) -> None:
    if not token_capture_enabled and not (
        isinstance(result, Mapping) and isinstance(result.get("response"), Mapping)
    ):
        raise GymTerminalEpisodeFailure(
            f"NeMo-Gym taskset {row['task_id']['taskset']!r} from Environment Server "
            f"{row['_ng_environment_server']!r} returned a result without a response. "
            "Training with this result requires token_capture.enabled: true."
        )


def _normalize_nemo_gym_episode_result(
    row: dict,
    reply: Any,
    *,
    token_capture_enabled: bool = False,
    skip_postprocess: bool = False,
) -> dict:
    """Validate an episode reply and retain its training result and IDs.

    Replies to flat rows and successful flat compatibility-server replies are
    opaque and must not be unwrapped just because a verifier returns a field
    called ``result``. Reported episode failures are exceptions, never scored rollouts.
    Validation skips the response requirement for reconstructing training tokens.
    """
    if not is_nemo_gym_task(row):
        return reply

    # Compatibility servers can accept episode requests but return flat results.
    # Match Gym's collector: the request and response must both use episodes.
    if not (
        isinstance(reply, Mapping)
        and isinstance(reply.get("episode_id"), Mapping)
        and isinstance(reply.get("task_id"), Mapping)
        and ("result" in reply or "failure" in reply)
    ):
        # single_agent_turn_legacy reports episode failures in a flat HTTP 200 body.
        # Other failure classes, such as judge_failed, mark a scored result.
        if (
            isinstance(reply, Mapping)
            and reply.get("_ng_failure_class") == "environment_server_failed"
        ):
            detail = (
                f"NeMo-Gym task {row['task_id']} failed: "
                f"{reply.get('_ng_failure_message')}"
            )
            if reply.get("_ng_failure_stage"):
                detail += f" (stage={reply['_ng_failure_stage']})"
            if reply.get("_ng_failure_terminal"):
                raise GymTerminalEpisodeFailure(detail)
            raise GymTransportError(detail)
        if not skip_postprocess:
            _require_nemo_gym_response_without_capture(
                row, reply, token_capture_enabled=token_capture_enabled
            )
        return reply

    # Gym is only installed in the rollout worker's optional environment.
    from nemo_gym.episode_types import BaseEpisodeResponse, EpisodeFailure
    from nemo_gym.rollout_correlation import maybe_rollout_id_from_run_body

    # Environment protocols may extend EpisodeFailure (single_agent_turn adds
    # partial_response). Validate the common contract without rejecting those
    # protocol-specific diagnostics.
    failure_payload = reply.get("failure")
    envelope = reply
    if isinstance(failure_payload, Mapping):
        envelope = {
            **reply,
            "failure": {
                key: value
                for key, value in failure_payload.items()
                if key in EpisodeFailure.model_fields
            },
        }
    response = BaseEpisodeResponse[dict[str, Any]].model_validate(envelope)
    expected_capture_key = maybe_rollout_id_from_run_body(row)
    if response.task_id.model_dump() != row["task_id"]:
        raise RolloutDataFailure("NeMo-Gym episode reply has a mismatched task_id")
    if response.episode_id.capture_key != expected_capture_key:
        raise RolloutDataFailure("NeMo-Gym episode reply has a mismatched episode_id")
    if response.failure is not None:
        failure = response.failure
        detail = (
            f"NeMo-Gym episode {response.episode_id.model_dump()} for task "
            f"{row['task_id']} failed: {failure.failure_reason}"
        )
        if failure.stage:
            detail += f" (stage={failure.stage})"
        if failure.terminal:
            raise GymTerminalEpisodeFailure(detail)
        raise GymTransportError(detail)

    result = response.result
    assert result is not None  # BaseEpisodeResponse enforces result XOR failure.
    reward = result.get("reward")
    if (
        not isinstance(reward, (int, float))
        or isinstance(reward, bool)
        or not math.isfinite(reward)
    ):
        raise RolloutDataFailure(
            "NeMo-Gym episode training results must contain a finite scalar reward"
        )
    if not skip_postprocess:
        _require_nemo_gym_response_without_capture(
            row, result, token_capture_enabled=token_capture_enabled
        )
    return {
        **result,
        "_ng_episode_id": response.episode_id.model_dump(),
        "_ng_task_id": response.task_id.model_dump(),
        "_ng_environment_server": row["_ng_environment_server"],
    }


class NemoGymCompatibleConfig(Protocol):
    """Configuration fields required to select the NeMo Gym rollout path."""

    @property
    def env(self) -> dict[str, Any]: ...

    @property
    def policy(self) -> PolicyConfig: ...


class ExternalServiceReadinessTargetConfig(BaseModel, extra="allow"):
    """Health endpoint and required backend count for one external service.

    ``url`` must be a ``vllm_pool_lb`` ``/health`` endpoint; see
    ``_probe_external_service`` for the reply it expects. A plain vLLM
    ``/health`` returns no backend counts and never reads as ready.
    """

    name: str = Field(min_length=1)
    url: str
    expected_backends: int = Field(gt=0)

    @field_validator("url")
    @classmethod
    def validate_url(cls, url: str) -> str:
        """Require an absolute HTTP(S) health endpoint."""
        parsed = urllib.parse.urlparse(url)
        if parsed.scheme not in {"http", "https"} or not parsed.netloc:
            raise ValueError("url must be an absolute HTTP(S) URL")
        return url


class ExternalServiceReadinessConfig(BaseModel, extra="allow"):
    """Startup gate for external services used by NeMo Gym rollouts."""

    services: list[ExternalServiceReadinessTargetConfig] = Field(min_length=1)
    timeout_seconds: float = Field(gt=0)
    poll_interval_seconds: float = Field(gt=0)
    request_timeout_seconds: float = Field(gt=0)

    @model_validator(mode="after")
    def validate_unique_service_names(self) -> Self:
        """Reject ambiguous duplicate service labels in diagnostics."""
        names = [service.name for service in self.services]
        if len(names) != len(set(names)):
            raise ValueError("external readiness service names must be unique")
        return self


def should_use_nemo_gym(master_config: NemoGymCompatibleConfig) -> bool:
    """Determine whether NeMo Gym should handle rollouts and validation."""
    should_use_gym = bool(master_config.env.get("should_use_nemo_gym"))
    if not should_use_gym:
        return False

    generation_config = master_config.policy["generation"]
    assert should_use_async_rollouts(generation_config), (
        "❌ Error: In order to use NeMo-Gym, you must use a generation "
        "backend with `async_engine: true`!"
    )

    if generation_config["backend"] == "vllm":
        should_expose_http_server = generation_config.get("vllm_cfg", {}).get(
            "expose_http_server"
        )
    elif generation_config["backend"] == "megatron":
        should_expose_http_server = generation_config.get(
            "mcore_generation_config", {}
        ).get("expose_http_server")
    elif generation_config["backend"] == "trtllm":
        should_expose_http_server = generation_config.get("trtllm_cfg", {}).get(
            "expose_http_server"
        )
    else:
        should_expose_http_server = False
    assert should_expose_http_server, (
        "In order to use NeMo-Gym, you must expose the generation server via "
        "`expose_http_server: true`!"
    )

    return True


def reject_turn_priority_without_nemo_gym(
    master_config: NemoGymCompatibleConfig,
) -> None:
    """Refuse ``prioritize_later_turns`` when NeMo Gym does not run the rollouts.

    Only Gym's policy model server sends a per-call priority; NeMo RL's own
    rollouts send none, so every request would get 0 and the switch would do nothing.
    """
    generation_config = master_config.policy["generation"]
    if not (generation_config.get("vllm_cfg") or {}).get("prioritize_later_turns"):
        return
    if not should_use_nemo_gym(master_config):
        raise ValueError(
            "policy.generation.vllm_cfg.prioritize_later_turns requires NeMo-Gym "
            "rollouts (env.should_use_nemo_gym=true). Set it to false, or set "
            "policy.generation.vllm_kwargs.scheduling_policy=priority on its own."
        )


def set_nemo_gym_log_dir(env_config: dict[str, Any], log_dir: str) -> None:
    """Point NeMo Gym's server logs at ``<log_dir>/nemo_gym``.

    Gym writes server log files only when ``nemo_gym_log_dir`` is set, so call
    this before building the Gym actors. Any configured value is replaced, with
    a warning, so the Gym logs stay with the rest of this run's logs.

    The path is made absolute here, on the driver. Gym resolves a relative path
    against the Gym actor's working directory, which is the raylet's and differs
    from the driver's when the driver attaches to a cluster started elsewhere.

    Args:
        env_config: The ``env`` section of the master config; updated in place.
        log_dir: This run's log directory.
    """
    nemo_gym_config = env_config.setdefault("nemo_gym", {})
    nemo_gym_log_dir = os.path.abspath(os.path.join(log_dir, "nemo_gym"))
    warn_if_config_path_overridden(
        f"env.nemo_gym.{GYM_LOG_DIR_KEY}",
        configured=nemo_gym_config.get(GYM_LOG_DIR_KEY),
        effective=nemo_gym_log_dir,
        reason="NeMo Gym server logs always go under this run's log directory",
    )
    nemo_gym_config[GYM_LOG_DIR_KEY] = nemo_gym_log_dir


def _has_nan_generation_logprobs(result: dict) -> bool:
    """Return whether a postprocessed rollout contains NaN policy logprobs."""
    return any(
        message.get("generation_logprobs") is not None
        and torch.isnan(message["generation_logprobs"]).any()
        for message in result["message_log"]
    )


def _typed_gym_failure(error: Exception) -> Optional[Exception]:
    """Map a NeMo-Gym HTTP failure onto a typed, PICKLABLE failure, or None if not one.

    Classification has to happen here, on the raising side, because ``run_rollouts`` runs
    inside the ``NemoGym`` Ray actor and the exception must survive the actor boundary to
    reach the retry policy on the driver.

    It does not survive. aiohttp's ``raise_for_status`` passes ``headers=self.headers``,
    and those are a ``CIMultiDictProxy``, which cloudpickle cannot serialize -- so Ray
    drops the cause and the driver receives a bare ``RayTaskError`` with no type and no
    ``.status``. Every gym HTTP failure then classified DATA, capping the gym path at
    ``max_data_attempts_per_prompt`` (2) and leaving ``max_attempts_per_prompt`` (5)
    unreachable on the very path whose dead-endpoint scenario motivates it. Two things
    made that the dominant case rather than a corner: Gym's middleware turns inner-server
    failures into 500 -- exactly the status the INFRA branch is for -- and its transport
    layer retries disconnects in an uncapped loop, so those never arrive at all.

    ``GymTransportError`` and ``RolloutDataFailure`` take a single str, so they pickle
    cleanly and ``classify_rollout_failure``'s explicit-class fast path wins on the far
    side.

    Returns None when the exception carries no HTTP status, leaving the caller to
    re-raise it untouched.
    """
    status = getattr(error, "status", None)
    if not isinstance(status, int):
        return None
    detail = f"NeMo-Gym /run failed with HTTP {status}: {error}"
    if http_status_is_infra(status):
        return GymTransportError(detail)
    return RolloutDataFailure(detail)


def _gym_error_code(response_body: object) -> Optional[str]:
    """Return the ``error.code`` of a Gym control-plane error body, if it has one."""
    if not isinstance(response_body, str):
        return None
    try:
        payload = json.loads(response_body)
    except json.JSONDecodeError:
        return None
    error = payload.get("error") if isinstance(payload, Mapping) else None
    code = error.get("code") if isinstance(error, Mapping) else None
    return code if isinstance(code, str) else None


def _gym_failure_row_error(
    row: Mapping[str, Any], result: Mapping[str, Any]
) -> Optional[Exception]:
    """Map one Gym sidecar failure row onto the typed failure its ``/run`` raised.

    ``run_examples(route_failures_to_sidecar=True)`` resolves a failed ``/run`` to its
    row plus ``_ng_failure_*`` fields instead of an exception that carries no row. That
    is what lets an ``admission_closed`` refusal name the row it refused while the rest
    of the batch keeps streaming. An environment server's failed episode is data when
    Gym marks it terminal and is re-sent otherwise. Every other failure maps to what
    :func:`_typed_gym_failure` returns for the same error status, and one without an
    error status, including a reply whose body broke off, is transport-shaped unless
    the reply arrived but was not JSON.

    Only Gym's no-rollout classes are failures. A row that ran can carry a class
    too, such as the ``judge_failed`` row Gym's judge failsafe scores zero and masks;
    it is post-processed like any other.

    Returns None for a row that ran.
    """
    # Checked before the imports: every streamed row lands here, and NeMo-Gym is an
    # optional extra that rows which ran must not need.
    if "_ng_failure_class" not in result:
        return None
    from nemo_gym._checkpoint.errors import AdmissionClosedError

    # Gym's own set, private but part of the row format this already reads, so a
    # class Gym adds there is not mistaken for a row that ran.
    from nemo_gym.rollout_collection import (
        _NO_RESULT_FAILURE_CLASSES,
        ENVIRONMENT_SERVER_FAILURE_CLASS,
        NG_FAILURE_CLASS_KEY,
        NG_TERMINAL_KEY,
    )

    if result[NG_FAILURE_CLASS_KEY] not in _NO_RESULT_FAILURE_CLASSES:
        return None
    status = result.get("_ng_failure_http_status")
    body = result.get("_ng_failure_response_body")
    message = result.get("_ng_failure_message")
    if status == 409 and _gym_error_code(body) == AdmissionClosedError.code:
        return GymAdmissionClosed(
            f"NeMo-Gym refused /run while a checkpoint has admission closed: {body}",
            row["_rowidx"],
        )
    if result[NG_FAILURE_CLASS_KEY] == ENVIRONMENT_SERVER_FAILURE_CLASS:
        detail = f"NeMo-Gym environment server failed the episode: {message}"
        if result.get(NG_TERMINAL_KEY):
            if is_nemo_gym_task(row):
                return GymTerminalEpisodeFailure(detail)
            return RolloutDataFailure(detail)
        return GymTransportError(detail)
    # Gym stamps the reply's own status when only its body failed, so a 200
    # here is a transport failure, not a data one.
    if isinstance(status, int) and status >= 400:
        detail = f"NeMo-Gym /run failed with HTTP {status}: {message}"
        if http_status_is_infra(status):
            return GymTransportError(detail)
        return RolloutDataFailure(detail)
    failure_type = result.get("_ng_failure_type")
    detail = f"NeMo-Gym /run failed without an HTTP reply ({failure_type}): {message}"
    if failure_type == "JSONDecodeError":
        return RolloutDataFailure(detail)
    return GymTransportError(detail)


def get_nemo_gym_uv_cache_dir() -> str | None:
    """Return the uv cache directory inside a container, or None outside one.

    Inside a container (NRL_CONTAINER=1), returns the uv cache location so Gym
    stores its caches in the expected shared path. Returns None outside a
    container, meaning the caller should omit this arg and let Gym create the
    cache locally (the default when you may not be able to write to /opt).
    """
    if not os.environ.get("NRL_CONTAINER"):
        return None
    return subprocess.check_output(["uv", "cache", "dir"]).decode().strip()


def get_nemo_gym_venv_dir() -> str | None:
    """Return the NeMo Gym venv directory from NEMO_GYM_VENV_DIR, or None.

    Returns the value of NEMO_GYM_VENV_DIR if set, otherwise None. When None
    the caller should omit this arg and let Gym create venvs locally (the
    default when a container is not used since you may not be able to write
    to /opt).
    """
    return os.environ.get("NEMO_GYM_VENV_DIR")


@dataclass(frozen=True, kw_only=True)
class GymLoopingWorkload:
    """Training workload and CPU budget for one Gym assessment replica."""

    inflight_prompt_groups: int
    generations_per_prompt: int
    replicas: int = 1
    assessment_cpus: int | None = None

    def validate(self, workers: int) -> None:
        """Reject assessment pools too small for the nominal training workload."""
        nominal_responses = (
            math.ceil(self.inflight_prompt_groups / self.replicas)
            * self.generations_per_prompt
        )
        if nominal_responses > 256 * workers:
            raise ValueError(
                f"{nominal_responses} nominal in-flight responses per Gym replica "
                f"exceed 256 responses per looping worker ({workers} workers). "
                "Increase looping_workers or shard replicas, or reduce the workload."
            )
        if self.assessment_cpus is not None and workers > self.assessment_cpus:
            raise ValueError(
                f"looping_workers={workers} exceeds the Gym actor CPU budget "
                f"({self.assessment_cpus}). Increase actor_cpus or reduce looping_workers."
            )


class NemoGymConfig(TypedDict):
    model_name: str
    base_urls: List[str]
    assess_looping: NotRequired[bool]
    looping_workers: NotRequired[int | None]
    looping_workload: NotRequired[GymLoopingWorkload]
    # The bearer token the generation server requires on its OpenAI routes, handed
    # to the Gym model server as policy_api_key. None when the server checks none.
    policy_api_key: NotRequired[Optional[str]]
    initial_global_config_dict: Dict[str, Any]
    # Port range for Gym HTTP servers (head server + subprocess servers).
    # Defaults to DEFAULT_GYM_PORT_RANGE_LOW/HIGH (5000-5999) from
    # nemo_rl.distributed.virtual_cluster.  See the port layout there.
    port_range_low: NotRequired[int]
    port_range_high: NotRequired[int]
    invalid_tool_call_patterns: NotRequired[
        List[str] | None
    ]  # Substrings in assistant text content that indicate an invalid tool call
    thinking_tags: NotRequired[
        List[str] | None
    ]  # Thinking tags to check for malformed usage
    require_routed_experts: NotRequired[
        bool
    ]  # Require Gym output items to carry R3 routed_experts
    routed_experts_dtype: NotRequired[
        str
    ]  # Carry dtype name for routed_experts tensors ("int8"/"int16"/"int32"), resolved from the model's expert count
    # Forwarded from policy.tokenizer.use_fastokens so rollout actors patch their
    # tokenizer consistently with the driver. Defaults to off when absent.
    use_fastokens: NotRequired[bool]
    # Optional startup gate for externally served Gym dependencies. The actor
    # starts local Gym services first, then waits for every target before it
    # exposes its rollout collection helper to the training driver.
    external_service_readiness: NotRequired[ExternalServiceReadinessConfig | None]
    # Multimodal fields (populated by `setup_nemo_gym_config` when VLM is enabled).
    tokenizer_config: NotRequired[
        Optional[TokenizerConfig]
    ]  # For processor reconstruction inside the actor
    pad_dynamic_image_shapes: NotRequired[
        bool
    ]  # Preserve heterogeneous shapes for native-resolution patchification
    # Opt-in recovery for token-prefix discontinuities in multi-turn rollouts.
    # The default is supplied by NemoGymPostprocessConfig.
    truncate_noncontiguous_episodes: bool
    # Ledger-authoritative token capture (token_capture.enabled): the dumped
    # TokenCaptureConfig. Turns on external staging in Gym's policy model
    # server, switches run_rollouts to receipt mode, and assembles receipts
    # from the manifest control route. None/absent = legacy token-echo path.
    token_capture: NotRequired[Dict[str, Any] | None]
    # Dotted fields of env.mask_sample_rules, derived by the actor builder. Forest
    # results keep them beside the top-level scalars so the rules still match.
    mask_sample_rule_fields: NotRequired[tuple[str, ...]]
    # Internal checkpoint topology. These are derived by the actor builder,
    # never read from user YAML.
    checkpoint_instance: GymCheckpointInstance
    turn_checkpointing_enabled: bool


# Gym control-plane server name (the model server hosting the ledger) and the
# opaque run-body key rollout ids ride on (Gym's ROLLOUT_ID_KEY_NAME): the
# agent derives the id from the run body and stamps /ng-rollout/<id> on every
# model call, so the TQ sample id IS the capture key end to end.
_POLICY_SERVER_NAME = "policy_model"
_NG_ROLLOUT_ID_BODY_KEY = "_ng_rollout_id"
_TOKEN_CAPTURE_CONTROL_PREFIX = "/training-token-capture/control"
_TOKEN_CAPTURE_CONTROL_ENV = "NEMO_GYM_TOKEN_CAPTURE_CONTROL_TOKEN"
# How long a terminal manifest read waits for an in-flight capture call to
# resolve, and the poll interval. The bound must cover one full generation
# (the engine finishes a disconnected call before its ledger row lands).
_CAPTURE_DRAIN_TIMEOUT_S = 300.0
_CAPTURE_DRAIN_POLL_S = 5.0


def _mask_undrained_receipt(receipt: dict) -> dict:
    """Mask incomplete capture without claiming its pending writes stopped.

    The seal accepts poisoned receipts with pending IDs and excludes those
    IDs from cleanup. A timeout or failure row is not a write acknowledgement.
    """
    if receipt.get("pending_call_ids"):
        receipt.update(
            capture_poisoned=True,
            failure_reason=receipt.get("failure_reason") or "capture_incomplete",
        )
    return receipt


# The generation server's bearer token travels to Gym's servers the same way as
# the token-capture secret: as an environment interpolation each server
# resolves in its own process, never as a value in the serialized config.
_POLICY_API_KEY_ENV = "NEMO_RL_POLICY_API_KEY"


def _reject_queued_environment_servers(global_config: Mapping[str, Any]) -> None:
    """Refuse turn recovery behind an environment server that queues episodes.

    With ``max_concurrent_episodes`` set, a request beyond the limit waits for a
    slot before it claims checkpoint state, so Gym's checkpoint does not report
    it. A checkpoint parks the running episodes, which keep their slots, so the
    queued request cannot start and every snapshot times out waiting for it.
    """
    queued = sorted(
        f"{instance}={server_type}"
        for instance, entry in global_config.items()
        if isinstance(entry, Mapping)
        for server_type, server_config in (
            entry.get("environment_servers") or {}
        ).items()
        if isinstance(server_config, Mapping)
        and server_config.get("max_concurrent_episodes") is not None
    )
    if queued:
        raise ValueError(
            "rollout_recovery.target_level='turn' or 'prefix' does not support "
            f"environment servers with max_concurrent_episodes set: {queued}; "
            "set it to null or use 'sibling'"
        )


def validate_rewritten_history_compaction(
    gym: Mapping[str, Any], *, config_path: str = "env.nemo_gym"
) -> None:
    """Reject explicit compaction overrides incompatible with the rewrite guard."""
    for entry_name, entry in gym.items():
        if not isinstance(entry, Mapping):
            continue
        agents = entry.get("responses_api_agents")
        if agents is None:
            continue
        for agent_name, agent in agents.items():
            path = f"{config_path}.{entry_name}.responses_api_agents.{agent_name}"
            conflicts = []
            if (
                agent_name == "browsecomp_agent"
                and agent.get("keep_rounds") is not None
            ):
                conflicts.append(f"{path}.keep_rounds")
            history = agent.get("context_history")
            if (
                history is not None
                and history.get("enabled")
                and (history.get("policy") or {}).get("type") != "identity"
            ):
                conflicts.append(f"{path}.context_history.enabled")
            if conflicts:
                raise ValueError(
                    "token_capture.forest.invalidate_rewritten_history conflicts "
                    f"with explicitly enabled context compaction: {', '.join(conflicts)}. "
                    "Disable context compaction, or explicitly set "
                    "context_history.policy.type=identity."
                )


def _external_staging_backend(token_capture: Dict[str, Any]) -> str:
    """Map the setup-derived generation backend to Gym's capture backend."""
    generation_backend = token_capture.get("generation_backend")
    if generation_backend == "vllm":
        return "vllm_worker"
    if generation_backend == "megatron":
        return "megatron_worker"
    if generation_backend == "dynamo":
        return "dynamo_worker"
    raise ValueError(
        "token_capture.enabled requires setup-derived generation_backend to be "
        f"'vllm', 'megatron' or 'dynamo'; got {generation_backend!r}"
    )


def extract_external_service_readiness(
    nemo_gym_dict: dict[str, Any],
) -> ExternalServiceReadinessConfig | None:
    """Remove and validate NeMo-RL's external readiness block from Gym config."""
    readiness_dict = nemo_gym_dict.pop("external_service_readiness", None)
    if readiness_dict is None:
        return None
    return ExternalServiceReadinessConfig.model_validate(readiness_dict)


def _probe_external_service(
    service: ExternalServiceReadinessTargetConfig,
    *,
    request_timeout_seconds: float,
) -> str | None:
    """Return a readiness problem for one service, or None when it is ready.

    The URL must be a ``vllm_pool_lb`` ``/health`` endpoint. This reads the
    ``status``, ``healthy_backends`` and ``total_backends`` fields returned by
    ``LoadBalancer.handle_health`` in ``tools/external_gym_vllm/vllm_pool_lb.py``.
    """
    try:
        with urllib.request.urlopen(
            service.url, timeout=request_timeout_seconds
        ) as response:
            status_code = response.status
            response_body = response.read()
    except OSError as error:
        return f"request failed: {error}"

    if status_code != 200:
        return f"HTTP {status_code}"

    try:
        payload = json.loads(response_body)
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        return f"invalid JSON response: {error}"
    if not isinstance(payload, dict):
        return f"expected a JSON object, got {type(payload).__name__}"

    status = payload.get("status")
    healthy_backends = payload.get("healthy_backends")
    total_backends = payload.get("total_backends")
    if (
        not isinstance(healthy_backends, int)
        or isinstance(healthy_backends, bool)
        or not isinstance(total_backends, int)
        or isinstance(total_backends, bool)
    ):
        return (
            "health response must contain integer healthy_backends and total_backends"
        )
    if (
        status != "ok"
        or healthy_backends < service.expected_backends
        or total_backends < service.expected_backends
    ):
        return (
            f"status={status!r}, healthy_backends={healthy_backends}, "
            f"total_backends={total_backends}, "
            f"expected_backends={service.expected_backends}"
        )
    return None


def _wait_for_external_services(
    config: ExternalServiceReadinessConfig | None,
) -> None:
    """Wait for all external Gym dependencies under one shared deadline."""
    if config is None:
        return

    deadline = monotonic() + config.timeout_seconds
    previous_problems: dict[str, str] = {}
    while True:
        problems: dict[str, str] = {}
        for service in config.services:
            remaining_seconds = deadline - monotonic()
            if remaining_seconds <= 0:
                problems[service.name] = "startup deadline expired before probe"
                continue
            problem = _probe_external_service(
                service,
                request_timeout_seconds=min(
                    config.request_timeout_seconds, remaining_seconds
                ),
            )
            if problem is not None:
                problems[service.name] = problem

        if not problems:
            print(
                "All external NeMo-Gym services are ready: "
                + ", ".join(service.name for service in config.services)
            )
            return

        if problems != previous_problems:
            print(
                "Waiting for external NeMo-Gym services: "
                + "; ".join(f"{name}: {problem}" for name, problem in problems.items())
            )
            previous_problems = problems

        remaining_seconds = deadline - monotonic()
        if remaining_seconds > 0:
            sleep(min(config.poll_interval_seconds, remaining_seconds))
            remaining_seconds = deadline - monotonic()
        # Raise now rather than next round: a round that starts at the
        # deadline cannot probe, and would overwrite these observations.
        if remaining_seconds <= 0:
            details = "; ".join(
                f"{name}: {problem}" for name, problem in problems.items()
            )
            raise TimeoutError(
                "Timed out waiting for external NeMo-Gym services after "
                f"{config.timeout_seconds:g}s. Last observations: {details}"
            )


def _detect_invalid_tool_call_and_malformed_thinking(
    output_item_dict: dict[str, Any],
    invalid_tool_call_patterns: list[str] | None = None,
    thinking_tags: list[str] | None = None,
) -> tuple[bool, bool]:
    """Flag a NeMo-Gym output item as an invalid tool call / malformed thinking.

    Inspects the final output item of a model turn. For a final *content*
    message, any thinking tag is malformed (thinking should never leak into the
    answer); for a *reasoning* summary, only a repeated tag (count > 1) is
    malformed (a single pair is expected). A textual tool-call pattern in either
    indicates an invalid (unexecuted) tool call.

    Returns:
        (is_invalid_tool_call, has_malformed_thinking).
    """
    invalid_tool_call_patterns = (
        invalid_tool_call_patterns or DEFAULT_INVALID_TOOL_CALL_PATTERNS
    )
    thinking_tags = thinking_tags or DEFAULT_THINKING_TAGS

    content = output_item_dict.get("content")
    is_output_message = (
        isinstance(content, list)
        and bool(content)
        and isinstance(content[0], dict)
        and isinstance(content[0].get("text"), str)
    )
    # NeMo-Gym only attaches generation_token_ids to the last output item of a
    # model call (see vllm_model/app.py postprocess_chat_response). So this item
    # is guaranteed to be the final thing the model produced for this turn.
    # If it's a reasoning item, the model output only reasoning (no content/tool calls).
    summary = output_item_dict.get("summary")
    is_reasoning_message = (
        output_item_dict.get("type") == "reasoning"
        and isinstance(summary, list)
        and bool(summary)
        and isinstance(summary[0], dict)
        and isinstance(summary[0].get("text"), str)
    )

    is_invalid_tool_call = False
    has_malformed_thinking = False
    if is_output_message:
        assistant_message_content = output_item_dict["content"][0]["text"]
        if any(
            pattern in assistant_message_content
            for pattern in invalid_tool_call_patterns
        ):
            is_invalid_tool_call = True
        if any(tag in assistant_message_content for tag in thinking_tags):
            has_malformed_thinking = True
    elif is_reasoning_message:
        assistant_message_content = output_item_dict["summary"][0]["text"]
        if any(
            pattern in assistant_message_content
            for pattern in invalid_tool_call_patterns
        ):
            is_invalid_tool_call = True
        if any(assistant_message_content.count(tag) > 1 for tag in thinking_tags):
            has_malformed_thinking = True

    return is_invalid_tool_call, has_malformed_thinking


def get_pad_dynamic_image_shapes(env_config: Mapping[str, Any]) -> bool:
    """Return nemo_gym's pad_dynamic_image_shapes from an env config, or False.

    Takes ``master_config.env`` rather than the whole config: interpreting
    NeMo-Gym settings belongs with the environment, and callers outside it only
    need the resolved boolean.

    The NemoGym actor reads the same key from its own config for the per-turn
    attach. The initial-payload attach runs in the driver instead, so it has to
    be read here and passed down, or multi-image prompts would be processed
    under different rules on the two paths.
    """
    nemo_gym_config = env_config.get("nemo_gym") if env_config else None
    if not nemo_gym_config:
        return False
    return bool(nemo_gym_config.get("pad_dynamic_image_shapes"))


def _remove_capture_dir(token_capture: Optional[Mapping[str, Any]]) -> None:
    """Remove this actor's capture ledgers unless token_capture.capture_dir_cleanup is off.

    Nothing reads the ledgers once the actor's servers have stopped,
    because a checkpoint commit has already copied the ledger rows it needs.
    Without this, the node's disk keeps every run's ledgers.
    Only this actor's own directory is removed.
    The run's directory and the layers between it and the actor's directory
    are removed by the last actor on the node to empty them.
    """
    if not token_capture or not token_capture["capture_dir_cleanup"]:
        return
    instance_dir = Path(token_capture["capture_dir"])
    run_dir = Path(token_capture["capture_root"])
    if not instance_dir.exists():
        # Shutdown already ran, or Gym never created the directory.
        return
    shutil.rmtree(
        instance_dir,
        onexc=lambda _fn, path, exc: print(
            f"Failed to remove token capture path {path}: {exc}"
        ),
    )
    for parent in instance_dir.parents:
        if not parent.is_relative_to(run_dir):
            break
        try:
            parent.rmdir()
        except OSError:
            # Another actor on this node still has ledgers here,
            # or the directory is already gone.
            break


def _shut_down_gym_servers(run_helper: Any) -> None:
    """Interrupt Gym's servers, run ``RunHelper.shutdown()``, then stop what is left.

    With ``nemo_gym_log_dir`` set, Gym launches each server as
    ``set -o pipefail; (<server command>) 2>&1 | tee -a <log>`` under bash, and
    ``RunHelper.shutdown()`` signals only that bash process. The server never
    sees the signal, so Gym waits out its one-second grace period on each
    command in turn, then kills the bash process and leaves the server running.
    Ten such servers use up the DEFAULT_ENV_SHUTDOWN_TIMEOUT_SECONDS that
    shutdown_environments() gives this actor at the end of a run, and the actor
    is killed with its servers still up. Ray's process-group cleanup, on by
    default since Ray 2.57, then kills them without a graceful shutdown. Where it
    is off they keep running, along with any placement group they hold as Ray
    drivers, such as a local vLLM judge's GPUs.

    So the servers are interrupted first: every process below a command Gym
    launched, except ``tee``, which exits at EOF and so still logs the servers'
    shutdown. Each command then exits as soon as its server has, and Gym's
    waits return at once. The commands themselves are left for Gym to signal:
    without ``nemo_gym_log_dir`` a command is the server, and a second SIGINT
    makes uvicorn skip the application's shutdown. Whatever is still running
    once Gym's shutdown has returned, or failed, is interrupted if Gym did not
    get to it, given until NEMO_GYM_LEFTOVER_SERVER_TIMEOUT_S after the first
    SIGINT, and then killed.

    A command that has already exited is skipped. Gym's ``poll()``, which
    NemoGym.health_check() runs, reaps a command that died, so its pid may have
    gone to an unrelated process since.

    Args:
        run_helper: The Gym ``RunHelper`` that started the servers.
    """
    # Deferred: psutil comes with nemo_gym, which only the Gym actor's venv is
    # guaranteed to have.
    import psutil

    # Gym has no public accessor for the processes it launched.
    # TODO: switch to a public RunHelper accessor once Gym provides one.
    commands: list[psutil.Process] = []
    for popen in run_helper._processes.values():
        # Skip a command that has exited: once reaped, its pid may be reused.
        if popen.poll() is not None:
            continue
        try:
            commands.append(psutil.Process(popen.pid))
        except psutil.NoSuchProcess:
            continue

    # Everything below the commands: the servers, their own children, and tee.
    # One pass over the process table, as Process.children() makes its own on
    # every call, which adds up to seconds with dozens of servers on a busy node.
    descendants: list[psutil.Process] = []
    if commands:
        children_by_ppid: dict[int, list[psutil.Process]] = {}
        for process in psutil.process_iter(["ppid"]):
            children_by_ppid.setdefault(process.info["ppid"], []).append(process)
        pending = [command.pid for command in commands]
        while pending:
            for child in children_by_ppid.get(pending.pop(), []):
                descendants.append(child)
                pending.append(child.pid)

    for process in descendants:
        try:
            if process.name() != "tee":
                process.send_signal(signal.SIGINT)
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
    deadline = monotonic() + NEMO_GYM_LEFTOVER_SERVER_TIMEOUT_S
    try:
        run_helper.shutdown()
    finally:
        # Still running only if RunHelper.shutdown() failed before stopping them.
        for command in commands:
            try:
                command.send_signal(signal.SIGINT)
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                continue
        for process in commands + descendants:
            try:
                if process.is_running():
                    process.wait(timeout=max(0.0, deadline - monotonic()))
            except psutil.TimeoutExpired:
                try:
                    process.kill()
                except (psutil.NoSuchProcess, psutil.AccessDenied):
                    continue
            except OSError as error:
                # psutil 7.2.2 waits with pidfd_open(), which fails with EINVAL
                # rather than ESRCH for a process that is gone while its pid is
                # still held, e.g. as its session's ID (giampaolo/psutil#2715,
                # fixed after 7.2.2). A process that is gone needs nothing more.
                if error.errno != errno.EINVAL:
                    raise


def _publish_gym_resource_identity() -> None:
    """Add this actor's job attributes to OTEL_RESOURCE_ATTRIBUTES; existing values win."""
    os.environ[OTEL_RESOURCE_ATTRIBUTES_ENV] = extend_otel_resource_attributes(
        os.environ.get(OTEL_RESOURCE_ATTRIBUTES_ENV),
        defaults=job_resource_attributes(),
    )


# Fail fast rather than restart. The servers this actor owns are started in
# _spinup, which Ray does not re-run after a restart, so a restarted actor is
# permanently broken: _require_spinup() rejects every later rollout call, and
# the caller never sees the RayActorError it is waiting for.
@ray.remote(max_restarts=0, max_task_retries=0)  # pragma: no cover
class NemoGym(EnvironmentInterface):
    """This environment class isn't really used for training. It's really meant as an integration wrapper around NeMo-Gym that hooks into the existing NeMo RL resource management via ray. So there is still one source of truth for resource management in NeMo RL."""

    def __init__(self, cfg: NemoGymConfig):
        # Import ahead of init_telemetry_worker so lens sees Gym's span groups when
        # it validates the spec. Guarded because NemoGym is also constructed without
        # the optional nemo_gym extra (unit tests), and the early import only avoids
        # a cosmetic lens warning; a genuine missing dep inside nemo_gym.telemetry
        # still raises.
        try:
            import nemo_gym.telemetry  # noqa: F401
        except ModuleNotFoundError as exc:
            if (exc.name or "").split(".")[0] != "nemo_gym":
                raise

        # Named explicitly: built from the environment registry rather than
        # by RayWorkerGroup, so nothing sets NRL_WORKER_GROUP for it.
        init_telemetry_worker(worker_group="nemo_gym")
        # Before _spinup: the instrumentor patches the session class, so a
        # session built earlier is not traced.
        if is_span_group_enabled(RLSpanGroup.PER_PROMPT):
            instrument_aiohttp_client()
        self.cfg = cfg
        capture_config = cfg.get("token_capture")
        self._forest_training = bool(
            capture_config and capture_config["forest"]["enabled"]
        )
        if self._forest_training and not capture_config.get("enabled"):
            raise ValueError("forest training requires external token capture")
        # Setup passes the schema-resolved config; defaults live on that schema.
        self._selection_policy = (
            capture_config["forest"]["selection_policy"]
            if self._forest_training
            else None
        )
        self._max_rows_per_rollout = (
            capture_config["forest"]["max_rows_per_rollout"]
            if capture_config and self._forest_training
            else None
        )
        # Populated by _spinup. Declared here so a restarted actor -- Ray recreates it
        # through __init__, which does not start the Gym servers -- reports what
        # actually happened instead of an AttributeError from deep inside a rollout.
        self.rh: Any = None
        self.rch: Any = None
        self.head_server_config: Any = None
        self.node_ip: Optional[str] = None
        self.head_server_port: Optional[int] = None
        self._checkpoint_adapter: Optional[GymCheckpointAdapter] = None
        self._server_client: Any = None
        self._control_headers: Dict[str, str] = {}
        self._control_timeout_s = 60.0
        self._environment_server_routes: dict[str, str] | None = None
        # Installed by set_multi_harness_routes after the driver has matched
        # env.nemo_gym.multi_harness to the servers of every actor.
        self._multi_harness: MultiHarnessRoutes | None = None
        # Installed by set_tokenizer at spinup, not passed per rollout call. Declared
        # here rather than in _spinup so a second spinup cannot wipe an installed
        # tokenizer and then report that set_tokenizer was never called.
        self._tokenizer: Optional[PreTrainedTokenizerBase] = None
        # Gym is optional on the driver; its text worker belongs to this actor.
        self._looping_assessor: "LoopingAssessor | None" = None
        # _spinup replaces this from cfg. Keep restarted/unspun actors internally
        # complete so diagnostics and focused tests do not fail with AttributeError.
        self._token_capture_enabled = False
        self._pad_dynamic_image_shapes = bool(cfg.get("pad_dynamic_image_shapes"))
        # Reconstruct the processor inside the actor (rather than serializing it
        # per rollout call) for full-trajectory multimodal postprocessing.
        self._processor: Optional[Any] = None
        tokenizer_config = cfg.get("tokenizer_config")
        if tokenizer_config:
            from nemo_rl.algorithms.utils import get_tokenizer

            self._processor = get_tokenizer(tokenizer_config, get_processor=True)
            # attach_image_model_inputs_to_message assumes a placeholder-style
            # processor (imgs_sizes / num_frames reconstruction + pad_to_max_shape
            # PackedTensor build). A non-placeholder VLM would silently produce
            # wrong multimodal tensors — fail at actor construction instead.
            assert uses_image_placeholder(self._processor), (
                "NemoGym multimodal path assumes a placeholder-style processor "
                "(see _PLACEHOLDER_STYLE_PROCESSOR_NAMES in nemo_rl/data/multimodal_utils.py); "
                f"got {type(self._processor).__name__}. Update "
                "attach_image_model_inputs_to_message before enabling."
            )

    def _require_spinup(self) -> None:
        """Raise a diagnosable error if this instance never ran :meth:`_spinup`."""
        if self.rh is None:
            raise RuntimeError(
                "NeMo-Gym actor has no running servers: _spinup() was never called on "
                "this instance. Ray recreates a restarted actor through __init__ only, "
                "so an actor that died and came back reaches this state and cannot "
                "serve rollouts until it is spun up again."
            )

    async def health_check(self) -> None:
        """Raise if the Gym head server or any subprocess server has died.

        Thin wrapper over NeMo-Gym's own ``RunHelper.poll``, which is what ``gym env
        start`` calls every 60s from ``run_forever``. NeMo-RL only calls ``rh.start``,
        so without this the check Gym already implements never runs and a dead tool
        server surfaces as unexplained rollout timeouts instead of a named process.

        Run the synchronous poll in a worker thread so this probe does not block
        concurrent rollouts on the actor's event loop.
        """
        self._require_spinup()
        await asyncio.to_thread(self.rh.poll)

    def _get_looping_assessor(self) -> "LoopingAssessor":
        """Resolve the shared Gym options and keep a single assessor per replica."""
        if self._looping_assessor is None:
            # Gym is installed in the rollout actor's environment.
            from nemo_gym.rollouts import LoopingAssessmentConfig, LoopingAssessor

            options: dict[str, object] = {"assess_looping": True}
            if (workers := self.cfg.get("looping_workers")) is not None:
                options["looping_workers"] = workers
            config = LoopingAssessmentConfig.model_validate(options)
            if (workload := self.cfg.get("looping_workload")) is not None:
                workload.validate(config.looping_workers)
            self._looping_assessor = LoopingAssessor(max_workers=config.looping_workers)
        return self._looping_assessor

    def drain_looping_assessment_stats(self) -> "LoopingAssessmentStats | None":
        """Take the assessments completed since the last step report."""
        if self._looping_assessor is None:
            return None
        # Keep the optional Gym dependency inside the rollout actor.
        from nemo_gym.rollouts import LoopingAssessmentStats

        stats = self._looping_assessor.stats
        self._looping_assessor.stats = LoopingAssessmentStats()
        return stats

    def merge_looping_assessment_stats(
        self, *snapshots: "LoopingAssessmentStats | None"
    ) -> tuple[dict[str, int | float], str] | None:
        """Merge replica snapshots for an operational assessment report."""
        # Gym is available in the rollout actor that merges the Ray results.
        from nemo_gym.rollouts import LoopingAssessmentStats

        merged = LoopingAssessmentStats()
        for stats in snapshots:
            if stats is not None:
                merged.merge(stats)
        if not merged.outcomes:
            return None
        return merged.metrics(), merged.summary()

    def _spinup(self) -> None:
        """Start the NeMo-Gym head server and rollout collection helper.

        Deferred from __init__ so the actor can be created cheaply (and
        scheduled onto reserved nodes) and spun up explicitly once the vLLM
        server URLs are available, overlapping with vLLM model loading.
        """
        if self.cfg.get("assess_looping"):
            self._get_looping_assessor()
        self._environment_server_routes = None
        self.node_ip = _get_node_ip_local()
        _gym_port_low = self.cfg.get("port_range_low", DEFAULT_GYM_PORT_RANGE_LOW)
        _gym_port_high = self.cfg.get("port_range_high", DEFAULT_GYM_PORT_RANGE_HIGH)
        self.head_server_port = _get_free_port_local(_gym_port_low, _gym_port_high)

        from nemo_gym.cli import GlobalConfigDictParserConfig, RunHelper
        from nemo_gym.config import MODEL_CALL_SAMPLING_BLOCK
        from nemo_gym.global_config import get_global_config_dict
        from nemo_gym.rollout_collection import RolloutCollectionHelper
        from nemo_gym.server_utils import (
            HEAD_SERVER_KEY_NAME,
            BaseServerConfig,
            ServerClient,
        )
        from omegaconf import DictConfig

        RELATIVE_PATH = "nemo_rl/environments/nemo_gym.py"
        assert __file__.endswith(RELATIVE_PATH)

        # Make a shallow copy so that NeMo-RL-side keys we pop or add below
        # do not mutate the caller's config dict (config.env["nemo_gym"]).
        initial_global_config_dict = dict(
            self.cfg.get("initial_global_config_dict") or {}
        )
        # Strip NeMo-RL-only training knobs that must not be forwarded to the
        # NeMo-Gym server (same pattern as the pops in run_grpo_nemo_gym.py).
        initial_global_config_dict.pop("effort_levels", None)
        initial_global_config_dict.pop("pad_dynamic_image_shapes", None)
        initial_global_config_dict.pop(MULTI_HARNESS_CONFIG_KEY, None)
        # Policy information
        initial_global_config_dict["policy_model_name"] = self.cfg["model_name"]
        # Gym requires a nonempty bearer token; env references keep real keys out of
        # private config. The head's public config masks the reference by default.
        if self.cfg.get("policy_api_key"):
            os.environ[_POLICY_API_KEY_ENV] = self.cfg["policy_api_key"]
            initial_global_config_dict["policy_api_key"] = (
                f"${{oc.env:{_POLICY_API_KEY_ENV}}}"
            )
        else:
            initial_global_config_dict["policy_api_key"] = "dummy_key"
        initial_global_config_dict["policy_base_url"] = self.cfg["base_urls"]
        # In multinode runs, Gym-managed service configs must advertise a real node IP
        # rather than falling back to localhost, or remote workers will connect to
        # their own loopback interface instead of the actor-hosted service.
        initial_global_config_dict.setdefault("default_host", self.node_ip)

        # Gym turns this block into NEMO_GYM_OTEL_* and adds nemo-lens to each
        # server venv. Merge, not setdefault: Gym's `enabled` defaults to false,
        # so the user's keys go last and an explicit `enabled: false` still wins.
        telemetry_handle = get_telemetry_handle()
        if telemetry_handle is not None and telemetry_handle.is_exporting:
            from nemo_gym.telemetry.setup import TELEMETRY_KEY_NAME

            rl = rl_telemetry_config()
            initial_global_config_dict[TELEMETRY_KEY_NAME] = {
                "enabled": True,
                "run_id": rl.run_id,
                "exporter": rl.exporter,
                "traces_enabled": rl.traces_enabled,
                "metrics_enabled": rl.metrics_enabled,
                **(initial_global_config_dict.get(TELEMETRY_KEY_NAME) or {}),
            }
            _publish_gym_resource_identity()

        _gym_port_low = self.cfg.get("port_range_low", DEFAULT_GYM_PORT_RANGE_LOW)
        _gym_port_high = self.cfg.get("port_range_high", DEFAULT_GYM_PORT_RANGE_HIGH)
        if (
            _gym_port_low < DEFAULT_GYM_PORT_RANGE_LOW
            or _gym_port_high > DEFAULT_GYM_PORT_RANGE_HIGH
        ):
            print(
                f"WARNING: Gym port range {_gym_port_low}-{_gym_port_high} is outside "
                f"the default {DEFAULT_GYM_PORT_RANGE_LOW}-{DEFAULT_GYM_PORT_RANGE_HIGH}. "
                f"Check the port layout in virtual_cluster.py for conflicts."
            )
        initial_global_config_dict["port_range_low"] = _gym_port_low
        initial_global_config_dict["port_range_high"] = _gym_port_high

        initial_global_config_dict.setdefault(
            "global_aiohttp_connector_limit_per_host", 16_384
        )
        initial_global_config_dict.setdefault("global_aiohttp_connector_limit", 65_536)
        print(
            f"""Set global_aiohttp_connector_limit_per_host={initial_global_config_dict["global_aiohttp_connector_limit_per_host"]} and global_aiohttp_connector_limit={initial_global_config_dict["global_aiohttp_connector_limit"]}.
Depending on your data shape, you may want to change these values."""
        )

        # Get Ray head node address if Ray is initialized
        assert ray.is_initialized(), (
            "Ray must be initialized before using NeMo-Gym environment"
        )
        ray_context = ray.get_runtime_context()
        assert ray_context.gcs_address, "Ray must have a GCS address"

        initial_global_config_dict["ray_head_node_address"] = ray_context.gcs_address
        print(f"Ray head node address: {ray_context.gcs_address}")

        # Head server
        initial_global_config_dict[HEAD_SERVER_KEY_NAME] = {
            # Remote NeMo-Gym processes need a routable address, not 0.0.0.0.
            "host": self.node_ip,
            "port": self.head_server_port,
        }

        # Gym applies each row's _ng_model_sampling to these servers' calls and
        # refuses one without them: policy_model, servers that _copy it, and any
        # the recipe lists. Resources servers keep their own sampling.
        sampling_block = dict(
            initial_global_config_dict.get(MODEL_CALL_SAMPLING_BLOCK) or {}
        )
        required = [_POLICY_SERVER_NAME] + [
            name
            for name, block in initial_global_config_dict.items()
            if isinstance(block, Mapping) and block.get("_copy") == _POLICY_SERVER_NAME
        ]
        for name in sampling_block.get("required_model_servers") or []:
            if name not in required:
                required.append(name)
        initial_global_config_dict[MODEL_CALL_SAMPLING_BLOCK] = {
            **sampling_block,
            "required_model_servers": required,
        }
        policy_model_server = (
            (initial_global_config_dict.get(_POLICY_SERVER_NAME) or {})
            .get("responses_api_models", {})
            .get("vllm_model", {})
        )
        if policy_model_server.get("sampling_overrides"):
            raise ValueError(
                f"env.nemo_gym.{_POLICY_SERVER_NAME} sets sampling_overrides, but the "
                "agent NeMo-RL trains samples with policy.generation: temperature and "
                "top_p, val_temperature and val_top_p for validation, and "
                "max_new_tokens. Remove sampling_overrides; to pin an untrained "
                "agent such as a judge, give it a model server of its own."
            )

        # Ledger-authoritative token capture: enable external staging in the
        # policy model server (via the policy_model global-config override
        # block the env yamls already use) and disable the legacy token echo.
        token_capture = self.cfg.get("token_capture") or None
        self._token_capture_enabled = bool(
            token_capture and token_capture.get("enabled")
        )
        self._server_client = None
        self._checkpoint_adapter = None
        self._control_headers = {}
        self._control_timeout_s = 60.0
        if self._token_capture_enabled:
            assert token_capture is not None
            policy_overrides = (
                initial_global_config_dict.setdefault("policy_model", {})
                .setdefault("responses_api_models", {})
                .setdefault("vllm_model", {})
            )
            policy_overrides["return_token_id_information"] = False
            if (
                _external_staging_backend(token_capture)
                in ("vllm_worker", "dynamo_worker")
                and token_capture.get("top_logprobs", 0) > 0
            ):
                policy_overrides.setdefault("sampling_overrides", {}).update(
                    build_score_centering_request_overrides(
                        num_candidates=token_capture["top_logprobs"]
                    )
                )
            capture_dir = os.path.abspath(token_capture["capture_dir"])
            initial_global_config_dict["token_id_capture"] = {
                "enabled": True,
                "all_agents": True,
                "rebuild_response": False,
                "dir": capture_dir,
                # The lineage store is process-shared and doubles as the
                # per-rollout capture ledger. Every uvicorn worker builds its
                # own handle over the same root, so token-in ancestry remains
                # valid when consecutive calls land on different workers.
                "lineage_store": ("nemo_gym.token_id_capture.lineage:FileLineageStore"),
                "lineage_store_kwargs": {"root": os.path.join(capture_dir, "lineage")},
                "external_staging": True,
                "external_staging_backend": _external_staging_backend(token_capture),
                "parent_resolution": "source_history"
                if self._forest_training
                else "fingerprint",
                "control_auth_token_env": _TOKEN_CAPTURE_CONTROL_ENV,
            }
            if (
                self._forest_training
                and _external_staging_backend(token_capture) == "vllm_worker"
            ):
                initial_global_config_dict["token_id_capture"][
                    "allow_system_suffix"
                ] = True
            # Gym resolves the credential inside each serving process. Keep
            # only the variable name in serialized config and inherit the
            # secret through the server process environment.
            os.environ[_TOKEN_CAPTURE_CONTROL_ENV] = token_capture["control_auth_token"]
            self._control_headers = {
                "Authorization": f"Bearer {token_capture['control_auth_token']}"
            }
            self._control_timeout_s = float(
                token_capture.get("control_timeout_s") or 60.0
            )

        self.rh = RunHelper()
        self.rh.start(
            global_config_dict_parser_config=GlobalConfigDictParserConfig(
                dotenv_path=Path(__file__.removesuffix(RELATIVE_PATH)).absolute()
                / "nemo_gym_env.yaml",
                initial_global_config_dict=DictConfig(initial_global_config_dict),
                skip_load_from_cli=True,
            )
        )

        try:
            _wait_for_external_services(self.cfg.get("external_service_readiness"))
        except TimeoutError:
            # RunHelper.start() has already spawned local Gym services. Do not
            # leave them behind when an external dependency misses its deadline.
            # Clear the handle first, as shutdown() does: the caller's teardown
            # calls shutdown() next, and RunHelper.shutdown() is not idempotent.
            rh, self.rh = self.rh, None
            rh.shutdown()
            raise

        # Gym moves the head server to a fresh port when its bind fails; follow it.
        self.head_server_port = get_global_config_dict()[HEAD_SERVER_KEY_NAME]["port"]

        # Setup for rollout collection
        self.head_server_config = BaseServerConfig(
            host=self.node_ip,
            port=self.head_server_port,
        )
        # Resolve once before dispatch: synchronous config loads during each
        # rollout can block receipt delivery past its deadline. This helper is
        # bound to this deployment and replaced on every startup.
        rollout_client = ServerClient.load_from_global_config(self.head_server_config)

        class DeploymentRolloutCollectionHelper(RolloutCollectionHelper):
            def setup_server_client(
                self, head_server_config: BaseServerConfig | None = None
            ) -> ServerClient:
                if head_server_config not in (None, rollout_client.head_server_config):
                    raise ValueError(
                        "Rollout helper belongs to a different Gym deployment"
                    )
                return rollout_client

        self.rch = DeploymentRolloutCollectionHelper()

    def set_tokenizer(self, tokenizer: PreTrainedTokenizerBase) -> None:
        """Install the tokenizer run_rollouts postprocesses with.

        Called once per actor at spinup. It used to be a run_rollouts argument,
        which meant Ray deserialized a tokenizer per prompt on this actor's
        task-execution thread. That thread holds the GIL, so it blocked the
        actor's event loop and no rollout could issue its first HTTP request
        until its own copy finished loading.

        The cost is not marginal. A tokenizer of this shape measured 7.45 MB on
        the wire, 286 ms to serialize and 1052 ms to deserialize, so a
        SingleController recipe admitting ~1000 prompts per step spends roughly
        18 minutes deserializing a single admission burst, against a step that
        should take minutes. Runs on that shape stalled without completing a
        rollout.

        Measured on one CPU node with 1024 concurrent calls against one actor:
        153 of 1024 prompts finished in 300 s passing the tokenizer per call,
        versus all 1024 in 16 s holding it here. Passing an ObjectRef instead
        does not help -- Ray caches the object buffer, not the deserialized
        value, so it still pays per task.
        """
        self._tokenizer = tokenizer

    # ── ledger control plane (token-capture mode) ───────────────────────────

    def _control_client(self):
        """Gym ServerClient resolving servers by name from the head server."""
        if self._server_client is None:
            from nemo_gym.server_utils import ServerClient

            self._server_client = ServerClient.load_from_global_config(
                self.head_server_config
            )
        return self._server_client

    async def initialize_checkpoint_adapter(self) -> None:
        """Discover this actor's Gym v2 checkpoint participants once."""
        self._require_spinup()
        if not self.cfg["turn_checkpointing_enabled"]:
            raise RuntimeError("Gym checkpoint coordination is not enabled")
        if self._checkpoint_adapter is None:
            _reject_queued_environment_servers(
                self._control_client().global_config_dict
            )
            self._checkpoint_adapter = GymCheckpointAdapter(
                instance=self.cfg["checkpoint_instance"],
                client=self._control_client(),
                auth_token=self.cfg["initial_global_config_dict"]["checkpoint"][
                    "control_auth_token"
                ],
            )
        await self._checkpoint_adapter.discover()

    def _require_checkpoint_adapter(self) -> GymCheckpointAdapter:
        """Return the discovered actor-local adapter or fail before coordination."""
        if self._checkpoint_adapter is None:
            raise RuntimeError("Gym checkpoint adapter has not been initialized")
        return self._checkpoint_adapter

    async def checkpoint_prepare(
        self,
        checkpoint_id: str,
        *,
        deadline_ts: float,
    ) -> GymCheckpointPrepareSummary:
        """Park this actor's Gym deployment at one recoverable boundary."""
        result = await self._require_checkpoint_adapter().prepare(
            checkpoint_id,
            deadline_ts=deadline_ts,
        )
        return GymCheckpointPrepareSummary.from_result(result)

    async def checkpoint_restart_only_servers(self) -> list[str]:
        """Return this actor's Gym participants whose rollouts start over after a crash."""
        return await self._require_checkpoint_adapter().restart_only_servers()

    async def checkpoint_renew(
        self,
        checkpoint_id: str,
        *,
        deadline_ts: float,
    ) -> None:
        """Extend this actor's active Gym checkpoint lease."""
        await self._require_checkpoint_adapter().renew(
            checkpoint_id,
            deadline_ts=deadline_ts,
        )

    async def checkpoint_retire(
        self,
        checkpoint_id: str,
        episodes: tuple[GymCheckpointEpisode, ...],
        *,
        deadline_ts: float,
    ) -> None:
        """Retire selected episode attempts from this Gym deployment."""
        await self._require_checkpoint_adapter().retire(
            checkpoint_id,
            episodes,
            deadline_ts=deadline_ts,
        )

    async def checkpoint_forget(
        self,
        checkpoint_id: str,
        rollout_ids: tuple[str, ...],
        *,
        deadline_ts: float,
    ) -> None:
        """Stop refusing these finished rollouts' retired attempts."""
        await self._require_checkpoint_adapter().forget(
            checkpoint_id,
            rollout_ids,
            deadline_ts=deadline_ts,
        )

    async def checkpoint_release(
        self,
        checkpoint_id: str,
        kept: tuple[str, ...],
        *,
        deadline_ts: float,
    ) -> dict[str, str]:
        """Delete external state, such as sandbox snapshots, no kept checkpoint uses."""
        return await self._require_checkpoint_adapter().release(
            checkpoint_id,
            kept,
            deadline_ts=deadline_ts,
        )

    async def checkpoint_commit(
        self,
        checkpoint_id: str,
        checkpoint_root: str,
        episodes: tuple[GymCheckpointEpisode, ...],
        *,
        deadline_ts: float,
    ) -> GymCheckpointCommitSummary:
        """Persist this actor's selected episode state under ``checkpoint_root``."""
        return await self._require_checkpoint_adapter().commit(
            checkpoint_id,
            checkpoint_root,
            episodes,
            deadline_ts=deadline_ts,
        )

    async def checkpoint_restore(
        self,
        checkpoint_id: str,
        checkpoint_root: str,
        episodes: tuple[GymCheckpointEpisode, ...],
        *,
        participants: tuple[str, ...],
        source_checkpoint_id: str,
        deadline_ts: float,
    ) -> None:
        """Restore and validate this actor's state from ``checkpoint_root``."""
        await self._require_checkpoint_adapter().restore(
            checkpoint_id,
            checkpoint_root,
            episodes,
            participants=participants,
            source_checkpoint_id=source_checkpoint_id,
            deadline_ts=deadline_ts,
        )

    async def checkpoint_resume(
        self,
        checkpoint_id: str,
        *,
        deadline_ts: float,
    ) -> None:
        """Release this actor's Gym participants after commit or abort."""
        await self._require_checkpoint_adapter().resume(
            checkpoint_id,
            deadline_ts=deadline_ts,
        )

    async def _control(self, method: str, path: str, **kwargs: Any) -> dict:
        headers = {**kwargs.pop("headers", {}), **self._control_headers}
        try:
            response = await asyncio.wait_for(
                self._control_client().request(
                    server_name=_POLICY_SERVER_NAME,
                    url_path=path,
                    method=method,
                    headers=headers,
                    **kwargs,
                ),
                timeout=self._control_timeout_s,
            )
        except asyncio.TimeoutError:
            raise RuntimeError(
                f"ledger control call {method} {path} exceeded "
                f"{self._control_timeout_s}s (control plane unreachable or stalled)"
            ) from None
        if response.status != 200:
            raise RuntimeError(
                f"ledger control call {method} {path} failed: "
                f"HTTP {response.status} {await response.text()}"
            )
        return await response.json()

    def list_entries(self) -> Dict[str, List[str]]:
        """Report which config entries this actor actually spawned.

        Returns ``{entry_name: [server_type_keys]}`` read from Gym's *resolved*
        config, so entries that arrived via ``config_paths`` are included. The
        config NeMo RL passed in is not a substitute: it still holds
        ``config_paths`` as file paths and none of the entries they expand
        into, so reading it would miss every agent and judge loaded from a
        path.

        Entries whose server config has no ``entrypoint`` are omitted because
        Gym does not start a process for them.

        Callers compare these names across actors to build the agent->shard map
        and to catch an entry duplicated across shards; an unsharded job's
        coverage check (``validate_dataset_agent_coverage``) reads them as the
        entries a dataset row may name. Names are all that is interpreted; what
        an entry *means* is Gym's business.
        """
        if self.rh is None:
            raise RuntimeError(
                "list_entries() needs a running Gym stack; call _spinup() first."
            )

        from nemo_gym.global_config import get_global_config_dict
        from omegaconf import DictConfig

        resolved = get_global_config_dict()
        entries: Dict[str, List[str]] = {}
        for name, entry in resolved.items():
            if not isinstance(entry, (dict, DictConfig)):
                continue
            # Fixed key order so the map is stable across actors and runs.
            types = []
            for key in GYM_SERVER_TYPE_KEYS:
                server_group = entry.get(key)
                if not isinstance(server_group, (dict, DictConfig)):
                    continue
                if any(
                    isinstance(server, (dict, DictConfig)) and "entrypoint" in server
                    for server in server_group.values()
                ):
                    types.append(key)
            if types:
                entries[str(name)] = types
        return entries

    def refused_failure_kinds(self, kinds: List[str]) -> Dict[str, str]:
        """Map each name Gym's ``require_failure_kind`` refuses to Gym's reason."""
        from nemo_gym.core.failure_kinds import require_failure_kind

        refused: Dict[str, str] = {}
        for kind in kinds:
            try:
                require_failure_kind(kind)
            except ValueError as error:
                refused[kind] = str(error)
        return refused

    def list_environment_server_routes(self) -> dict[str, str]:
        """Cache Gym's merged taskset routes without inspecting agent internals.

        Shared maps can name servers hosted by other actors. The driver checks
        destinations against all actors after startup.
        """
        if self.rh is None:
            raise RuntimeError(
                "list_environment_server_routes() needs a running Gym stack; "
                "call _spinup() first."
            )
        if self._environment_server_routes is not None:
            return dict(self._environment_server_routes)

        # Gym is installed only in the actor's runtime environment.
        from nemo_gym.global_config import get_global_config_dict

        resolved = get_global_config_dict()
        routes = resolved.get("environment_server_routes")
        if routes is None:
            routes = {}
        if not isinstance(routes, Mapping) or not all(
            isinstance(taskset, str)
            and taskset
            and isinstance(server_name, str)
            and server_name
            for taskset, server_name in routes.items()
        ):
            raise ShardConfigError(
                "environment_server_routes must map non-empty taskset names "
                "to non-empty Environment Server names."
            )
        self._environment_server_routes = dict(routes)
        return dict(self._environment_server_routes)

    def _selected_harness(self, row: Mapping[str, Any]) -> str | None:
        """Name the agent a multi-harness taskset's row runs on, or None."""
        if self._multi_harness is None or not is_nemo_gym_task(row):
            return None
        taskset = _get_materialized_taskset(row)
        if not self._multi_harness.covers(taskset):
            return None
        return self._multi_harness.select(
            taskset, row.get(NEMO_GYM_GROUP_ID_KEY)
        ).harness

    def describe_environment_servers(
        self, server_names: list[str]
    ) -> dict[str, EnvironmentServerInfo]:
        """Describe each named Environment Server this actor's Gym config has.

        The driver matches env.nemo_gym.multi_harness to the servers of every
        shard, so each actor reports only the servers its own config resolved.
        """
        if self.rh is None:
            raise RuntimeError(
                "describe_environment_servers() needs a running Gym stack; "
                "call _spinup() first."
            )

        # Gym is installed only in the actor's runtime environment.
        from nemo_gym.global_config import get_global_config_dict

        resolved = get_global_config_dict()
        descriptions: dict[str, EnvironmentServerInfo] = {}
        for name in server_names:
            description = describe_environment_server(name, resolved)
            if description is not None:
                descriptions[name] = description
        return descriptions

    def set_multi_harness_routes(self, routes: MultiHarnessRoutes) -> None:
        """Install the multi-harness routes the driver resolved at startup."""
        self._multi_harness = routes

    @accepts_trace_context
    async def run_rollouts(
        self,
        nemo_gym_examples: list[dict],
        timer_prefix: str,
        deduplicate_multimodal_data: bool = False,
        per_prompt: bool = False,
        *,
        skip_postprocess: bool = False,
    ) -> AsyncGenerator[
        tuple[int, dict | None, dict, dict | None] | GymAdmissionClosed | GymRowFailure,
        None,
    ]:
        """Stream postprocessed rollouts as NeMo-Gym tasks complete.

        A thin span-opening wrapper over :meth:`_stream_rollouts`, which holds
        the logic. Split so the span covers the whole stream without indenting
        the body under a ``with``.

        The decorator parents this batch to the caller's span, and everything
        below inherits it -- including the HTTP requests Gym's own client
        makes, which are instrumented at the library level (see
        :func:`instrument_aiohttp_client`) and read the ambient context rather
        than anything passed here.

        An umbrella span either way, so it carries no ``rl.bucket``: several
        of these are in flight at once, and their durations would sum past the
        wall clock they happened in.

        Args:
            skip_postprocess: Return scored Gym responses without training postprocessing.
            per_prompt: Whether the caller dispatches this once per prompt.
                Decided by the caller because ``in_per_prompt_scope`` reads a
                ``ContextVar`` in the calling process, and this is a separate
                Ray actor. On the single-controller path a step issues one of
                these per prompt, so the span belongs in ``per_prompt`` rather
                than ``per_step``, whose count is meant to scale with steps.

        Yields:
            One ``(rowidx, resolved_agent_ref, result, timing_metrics)`` tuple
            per completed task, in completion order rather than input order.
            In capture mode, completion includes receipt checks; ready siblings
            can be yielded while another rollout drains pending captures.
            Materialized tasks have no resolved agent reference; ``result``
            carries their taskset in ``attribution_key`` instead.
            ``rowidx`` echoes back the ``_rowidx`` the caller stamped on the
            example, which is how the caller maps a result to its slot.
            ``timing_metrics`` is ``None`` on every tuple but the last, which
            carries the batch totals. A row Gym refused because a checkpoint
            had admission closed is yielded as a ``GymAdmissionClosed``
            naming its ``rowidx`` instead of a tuple, and a row whose ``/run``
            failed as a ``GymRowFailure``, so the other rows keep streaming.
        """
        attributes = {"rl.gym.batch_size": len(nemo_gym_examples)}
        # Two branches rather than a group variable, so the drift test can read
        # the group/helper pairing at the call site.
        if per_prompt:
            span = streaming_umbrella_span(
                RLSpanGroup.U_PER_PROMPT, "rl.gym.run_rollouts", **attributes
            )
        else:
            span = streaming_umbrella_span(
                RLSpanGroup.U_ROLLOUT, "rl.gym.run_rollouts", **attributes
            )
        with span as activate:
            inner = self._stream_rollouts(
                nemo_gym_examples,
                timer_prefix,
                deduplicate_multimodal_data,
                skip_postprocess=skip_postprocess,
            )
            try:
                while True:
                    with activate():
                        try:
                            item = await inner.__anext__()
                        except StopAsyncIteration:
                            return
                    yield item
            finally:
                await inner.aclose()

    async def _stream_rollouts(
        self,
        nemo_gym_examples: list[dict],
        timer_prefix: str,
        deduplicate_multimodal_data: bool = False,
        *,
        skip_postprocess: bool = False,
    ) -> AsyncGenerator[
        tuple[int, dict | None, dict, dict | None] | GymAdmissionClosed | GymRowFailure,
        None,
    ]:
        """Body of :meth:`run_rollouts`; see there for the tracing wrapper."""
        self._require_spinup()
        if not nemo_gym_examples:
            raise ValueError("NeMo-Gym rollout batch must not be empty")
        if self._tokenizer is None:
            raise RuntimeError(
                "NemoGym.set_tokenizer must be called before run_rollouts"
            )
        tokenizer = self._tokenizer

        from nemo_rl.utils.fastokens import maybe_patch_fastokens

        maybe_patch_fastokens(bool(self.cfg.get("use_fastokens")))

        # Normalize local media before shipping requests to vLLM. Helper is a no-op
        # for text-only rows and already-qualified URLs.
        # Megatron's HTTP backend consumes the same normalized Responses payload.
        normalize_media_in_examples(nemo_gym_examples)

        if any(is_nemo_gym_task(row) for row in nemo_gym_examples):
            _prepare_materialized_nemo_gym_rows(
                nemo_gym_examples,
                self.list_environment_server_routes(),
                self._multi_harness,
            )

        timer = Timer()
        timer.start("_run_rollouts_total")
        # Sidecar mode resolves a failed /run to its row rather than an exception
        # that names no row; see _gym_failure_row_error.
        nemo_gym_result_iterator = self.rch.run_examples(
            examples=nemo_gym_examples,
            head_server_config=self.head_server_config,
            **({"retry_requests": False} if self._forest_training else {}),
            route_failures_to_sidecar=True,
            enrich_results=False,
        )
        # Gym resolves task_source to agent_ref synchronously in run_examples().
        # Build the counter afterward so completion rows use the resolved identity.
        _require_resolved_agent_refs(nemo_gym_examples)
        counts_left: Counter[str | None] = Counter(
            get_nemo_gym_attribution_key(row) for row in nemo_gym_examples
        )

        num_results = 0

        def finish_row(attribution_key: str | None) -> Optional[dict[str, Any]]:
            """Count one resolved row; return the ``/run`` timing on its last."""
            nonlocal num_results
            num_results += 1
            counts_left[attribution_key] -= 1
            if counts_left[attribution_key] <= 0:
                counts_left.pop(attribution_key)
            if num_results % 10 == 0 and counts_left:
                top_left = counts_left.most_common(5)
                top_left_str = "\n".join(
                    f"{index + 1}. {name}: {count}"
                    for index, (name, count) in enumerate(top_left)
                )
                print(
                    "Top 5 NeMo Gym tasksets or agents left in this rollout batch: "
                    f"{top_left_str}",
                    file=sys.stderr,
                )
            if num_results != len(nemo_gym_examples):
                return None
            timer.stop("_run_rollouts_total")
            timing_metrics = timer.get_timing_metrics("sum")
            total_time = timing_metrics.pop("_run_rollouts_total")
            # A run whose every row was refused post-processed nothing.
            postprocess_time = timing_metrics.get(f"{timer_prefix}/postprocess_results")
            if postprocess_time is not None:
                timing_metrics[f"{timer_prefix}/postprocess_results_pct"] = (
                    100 * postprocess_time / total_time
                )
            return timing_metrics

        async def await_gym_result(
            task: Awaitable[tuple[dict, dict]],
        ) -> tuple[dict, dict | Exception]:
            try:
                nemo_gym_row, nemo_gym_result = await task
            except Exception as error:
                if hasattr(error, "response_content"):
                    print(
                        "EXCEPTION RESULT",
                        error.response_content,
                        file=sys.stderr,
                    )
                typed = _typed_gym_failure(error)
                if typed is not None:
                    # `from None`, deliberately: chaining the original would put the
                    # unpicklable exception back on the wire as __cause__ and undo
                    # the whole point. The status and message are already in `detail`.
                    raise typed from None
                raise
            failure = _gym_failure_row_error(nemo_gym_row, nemo_gym_result)
            if failure is None:
                try:
                    result = _normalize_nemo_gym_episode_result(
                        nemo_gym_row,
                        nemo_gym_result,
                        token_capture_enabled=capture_mode,
                        skip_postprocess=skip_postprocess,
                    )
                except (GymTransportError, RolloutDataFailure) as error:
                    return nemo_gym_row, error
                if self.cfg.get("assess_looping"):
                    result["is_looping"] = await self._get_looping_assessor().assess(
                        result.get("response")
                    )
                # Label the result for metrics; the row sent to Gym names only the server.
                if is_nemo_gym_task(nemo_gym_row):
                    harness = self._selected_harness(nemo_gym_row)
                    if harness is not None:
                        result[HARNESS_RESULT_KEY] = harness
                return nemo_gym_row, result
            if not isinstance(failure, GymAdmissionClosed):
                # A refusal is expected while a checkpoint is open; only a real
                # failure is worth its body on stderr.
                print(
                    "EXCEPTION RESULT",
                    nemo_gym_result.get("_ng_failure_response_body"),
                    file=sys.stderr,
                )
            # Returned, not raised: the other rows' /runs keep going in Gym, so
            # they keep streaming, and the caller unwinds this one row.
            return nemo_gym_row, failure

        capture_mode = (
            self._forest_training or self._token_capture_enabled
        ) and not skip_postprocess
        active_postprocessors = 0

        async def finish_capture(
            task: Awaitable[tuple[dict, dict]],
        ) -> tuple[dict, dict]:
            nonlocal active_postprocessors
            row, result = await task
            if isinstance(result, Exception):
                return row, result
            if row.get(NEMO_GYM_SKIP_TOKEN_CAPTURE_KEY) is True:
                # RL skipped capture for this rollout (validation): no manifest to read.
                return row, self._skipped_capture_result(row, result)
            # Measure wall time with any receipt in flight, not the sum of
            # overlapping drain waits (which could exceed the batch duration).
            if active_postprocessors == 0:
                timer.start(f"{timer_prefix}/postprocess_results")
            active_postprocessors += 1
            try:
                return row, await self._postprocess_receipt_mode(row, result)
            finally:
                active_postprocessors -= 1
                if active_postprocessors == 0:
                    timer.stop(f"{timer_prefix}/postprocess_results")

        capture_tasks: list[asyncio.Task[tuple[dict, dict]]] = []
        try:
            result_iterator: Iterator[Awaitable[tuple[dict, dict]]] = (
                await_gym_result(task) for task in nemo_gym_result_iterator
            )
            if capture_mode:
                # The batch already bounds the number of dispatched rollouts.
                # Give each receipt its own wait so one drain cannot hold its
                # ready siblings behind it in this stream.
                for task in result_iterator:
                    capture_tasks.append(asyncio.create_task(finish_capture(task)))
                result_iterator = asyncio.as_completed(capture_tasks)
            for task in result_iterator:
                with timer.time(label=f"{timer_prefix}/await_results"):
                    nemo_gym_row, nemo_rl_result = await task
                attribution_key = get_nemo_gym_attribution_key(nemo_gym_row)
                if isinstance(nemo_rl_result, GymAdmissionClosed):
                    yield GymAdmissionClosed(
                        nemo_rl_result.detail,
                        nemo_rl_result.rowidx,
                        finish_row(attribution_key),
                    )
                    continue
                if isinstance(nemo_rl_result, Exception):
                    yield GymRowFailure(
                        nemo_gym_row["_rowidx"],
                        nemo_rl_result,
                        finish_row(attribution_key),
                    )
                    continue
                if skip_postprocess:
                    nemo_rl_result = self._skipped_capture_result(
                        nemo_gym_row, nemo_rl_result
                    )
                elif not capture_mode:
                    with timer.time(label=f"{timer_prefix}/postprocess_results"):
                        nemo_rl_result = self._postprocess_nemo_gym_to_nemo_rl_result(
                            nemo_gym_row,
                            nemo_rl_result,
                            tokenizer,
                            include_initial_multimodal_data=not deduplicate_multimodal_data,
                        )
                        if _has_nan_generation_logprobs(nemo_rl_result):
                            raise RuntimeError("Generation logprobs contain NaN")
                timing_metrics = finish_row(attribution_key)
                nemo_rl_result["attribution_key"] = attribution_key

                # task_source is resolved to agent_ref inside this Ray actor, after
                # the caller's row was serialized. Return the resolved ref explicitly
                # so the caller can hydrate its own row copy before postprocessing.
                yield (
                    nemo_gym_row["_rowidx"],
                    None
                    if is_nemo_gym_task(nemo_gym_row)
                    else nemo_gym_row["agent_ref"],
                    nemo_rl_result,
                    timing_metrics,
                )
        finally:
            for task in capture_tasks:
                task.cancel()
            if capture_tasks:
                await asyncio.gather(*capture_tasks, return_exceptions=True)
            if capture_tasks or skip_postprocess:
                # Older Gym returns a plain iterator; newer versions expose
                # client-task cleanup. Neither acknowledges server-side writes.
                close = getattr(nemo_gym_result_iterator, "aclose", None)
                if close is not None:
                    await close()

    async def _drained_manifest(self, rollout_id: str) -> dict:
        """Fetch the terminal ledger manifest, draining in-flight capture calls.

        Ending a session at its budget can leave its final call still
        executing: the streaming dispatch makes one non-streaming engine
        call, so the client's disconnect is not observed until the
        synthesized stream is written, and the engine call runs to
        completion after the harness declared the rollout terminal. Such a
        call is an intent with no commit and no failure row, and a receipt
        that still carries it must be masked. Poll until outstanding calls
        resolve, a failure is recorded for each, or the drain budget lapses.
        Preserve pending IDs even when a failure ends the wait: the worker
        may still stage data, so those IDs cannot transfer to cleanup.
        """
        deadline = monotonic() + _CAPTURE_DRAIN_TIMEOUT_S
        # Close before the first snapshot: an empty pending set alone does not
        # prevent a queued request from starting after finalization/cleanup.
        method, operation = (
            ("POST", "close-admission")
            if self._forest_training
            else ("GET", "manifest")
        )
        while True:
            manifest = await self._control(
                method,
                f"{_TOKEN_CAPTURE_CONTROL_PREFIX}/rollouts/{rollout_id}/{operation}",
            )
            method, operation = "GET", "manifest"
            failed = {
                failure.get("model_call_id")
                for failure in manifest.get("failures") or []
            }
            unresolved = [
                call_id
                for call_id in manifest.get("pending_call_ids") or []
                if call_id not in failed
            ]
            if not unresolved:
                return manifest
            if monotonic() >= deadline:
                print(
                    f"capture drain for {rollout_id} timed out; "
                    f"unresolved calls: {unresolved}",
                    flush=True,
                )
                return manifest
            await asyncio.sleep(_CAPTURE_DRAIN_POLL_S)

    @staticmethod
    def _skipped_capture_result(nemo_gym_row: dict, nemo_gym_result: dict) -> dict:
        """Return a skipped rollout's Gym result with no tokens and ``receipt=None``.

        Gym captured none of its model calls, so there is no manifest to read.
        SingleController validation reads the reward from ``full_result``.
        """
        return {
            "message_log": [],
            "input_message_log": [],
            "full_result": nemo_gym_result,
            "rollout_id": nemo_gym_row.get(_NG_ROLLOUT_ID_BODY_KEY),
            "receipt": None,
        }

    async def _postprocess_receipt_mode(
        self, nemo_gym_row: dict, nemo_gym_result: dict
    ) -> dict:
        """Fetch the ledger manifest and assemble the receipt locally.

        The legacy token walk (and its contiguity assert) does not run: the
        capture ledger owns lineage, output items carry no token arrays, and
        the canonical row is rebuilt by the finalizer from staged deltas. The
        Ray return carries only the receipt (~100 B/call) beside the
        agent-level result.
        """
        assert isinstance(nemo_gym_result, dict), (
            f"Hit a non-successful response when querying NeMo Gym for rollouts: {nemo_gym_result}"
        )
        if self._forest_training:
            return await self._postprocess_captured_history(
                nemo_gym_row, _normalize_gym_validity(nemo_gym_result)
            )
        if is_nemo_gym_task(nemo_gym_row):
            from nemo_gym.rollout_correlation import maybe_rollout_id_from_run_body

            # Episode replies were matched to this request identity during normalization.
            rollout_id = maybe_rollout_id_from_run_body(nemo_gym_row)
            assert rollout_id is not None
        else:
            rollout_id = nemo_gym_row[_NG_ROLLOUT_ID_BODY_KEY]
        # Gym's TERMINAL_RESPONSE_ID_KEY: the served response envelope id the
        # harness kept (``response.id``), not the logical-request header.
        terminal_response_id = nemo_gym_result.get("terminal_response_id")
        if not (isinstance(terminal_response_id, str) and terminal_response_id):
            # A harness that reports no terminal id still gets its manifest
            # fetched; receipt assembly attributes the terminal from the
            # scored response, falling back to heuristic selection.
            terminal_response_id = None
        scored_response = nemo_gym_result.get("response")
        if not isinstance(scored_response, dict):
            scored_response = None
        receipt = None
        try:
            manifest = await self._drained_manifest(rollout_id)
            receipt = _mask_undrained_receipt(
                self._assemble_receipt(
                    rollout_id,
                    manifest,
                    terminal_response_id=terminal_response_id,
                    scored_response=scored_response,
                    reward=float(nemo_gym_result.get("reward") or 0.0),
                )
            )
        except (RuntimeError, OSError) as error:
            # An unfetchable manifest finalizes as a placeholder row.
            print(f"manifest({rollout_id}) fetch failed: {error}", flush=True)
        return {
            "message_log": [],
            "input_message_log": [],
            "full_result": nemo_gym_result,
            "rollout_id": rollout_id,
            "receipt": receipt,
            "scored_text_checks": scored_text_checks(nemo_gym_result),
        }

    async def _postprocess_captured_history(self, row: dict, result: dict) -> dict:
        """Select capture paths while retaining the scored terminal's identity."""
        # Optional Gym dependencies remain confined to the Gym adapter.
        from nemo_gym.rollout_correlation import maybe_rollout_id_from_run_body
        from nemo_gym.token_id_capture import UNCOMMITTED_CALL_REASON
        from nemo_gym.token_id_capture.staging.records import RolloutManifest

        from nemo_rl.environments.call_selection import (
            LENGTH_FINISH_REASONS,
            TerminalNotIdentified,
            resolve_scored_terminal,
            resolve_selection_policy,
        )
        from nemo_rl.experience.rollout_reassembler import (
            ActionOutputFlags,
            RolloutSelection,
        )

        owner = maybe_rollout_id_from_run_body(row)
        assert owner is not None
        reward = result.get("reward")
        if (
            isinstance(reward, bool)
            or not isinstance(reward, (int, float))
            or not math.isfinite(reward)
        ):
            raise ValueError(
                "Captured history requires an explicit finite verifier reward"
            )
        manifest = await self._drained_manifest(owner)
        parsed = RolloutManifest.model_validate(manifest)
        if parsed.capture_key != owner:
            raise ValueError("Capture manifest belongs to another dispatched attempt")
        by_call = {r.model_call_id: r for r in parsed.records}
        # Cancellation can follow a durable commit. Only that settled failure
        # may reach selection; pending writes and missing custody still mask.
        capture_failed = bool(
            parsed.pending_call_ids
            or any(
                f.reason != UNCOMMITTED_CALL_REASON or f.model_call_id not in by_call
                for f in parsed.failures
            )
        )
        selected = []
        terminal_response_id = None
        terminal_failure = None
        if not capture_failed:
            try:
                assert self._selection_policy is not None
                select = resolve_selection_policy(self._selection_policy)
                selected, terminal_response_id = select(
                    [r.model_copy(deep=True) for r in parsed.records], result
                )
                selected_call_ids = {r.model_call_id for r in selected}
                if not selected or len(selected_call_ids) != len(selected):
                    raise ValueError("Selection must contain unique captured calls")
                if any(by_call.get(r.model_call_id) != r for r in selected):
                    raise ValueError(
                        "Selection must contain unchanged records from this attempt"
                    )
                if terminal_response_id not in {r.response_id for r in selected}:
                    raise ValueError("Selection must identify its scored terminal")
                if any(f.model_call_id in selected_call_ids for f in parsed.failures):
                    capture_failed = True
                    selected = []
            except TerminalNotIdentified as error:
                # Mask the owner rather than fail the run; reported per step.
                print(f"⚠️ Rollout {owner!r} masked: {error}", file=sys.stderr)
                terminal_failure = str(error)
            except ValueError as error:
                raise ValueError(f"Rollout {owner!r}: {error}") from error
        if any(r.response_status is None for r in selected):
            raise ValueError("Selected capture is missing completion metadata")
        if any(
            r.response_status == "incomplete" and not r.finish_reason for r in selected
        ):
            raise ValueError("Incomplete capture is missing its finish reason")
        if any(
            r.last_output_item is None
            and (
                r.response_status == "completed"
                or (
                    r.response_status == "incomplete"
                    and r.finish_reason in LENGTH_FINISH_REASONS
                )
            )
            for r in selected
        ):
            raise ValueError("Selected capture is missing output validation evidence")
        truncated = any(r.finish_reason in LENGTH_FINISH_REASONS for r in selected)
        receipt = self._assemble_receipt(
            owner,
            manifest,
            terminal_response_id=terminal_response_id,
            reward=float(reward),
        )
        selected_call_ids = {r.model_call_id for r in selected}
        if selected:
            # The receipt sees the selection's terminal as declared; record the
            # stage that actually named it when the policy chose the same call.
            try:
                named, terminal_selection, attribution_reason = resolve_scored_terminal(
                    list(parsed.records), result
                )
            except ValueError:
                pass
            else:
                if named.response_id == terminal_response_id:
                    receipt.update(
                        terminal_selection=terminal_selection,
                        terminal_attribution_reason=attribution_reason or None,
                    )
        if capture_failed:
            receipt.update(capture_poisoned=True, failure_reason="capture_incomplete")
        elif terminal_failure is not None:
            receipt.update(
                capture_poisoned=True,
                failure_reason="terminal_not_identified",
                # No call was scored; drop any call _assemble_receipt named.
                terminal_model_call_id=None,
                terminal_selection=(
                    "declared" if result.get("terminal_response_id") else "heuristic"
                ),
                terminal_attribution_reason=terminal_failure,
            )
        elif any(
            r.response_status in ("failed", "unknown")
            or (
                r.response_status == "incomplete"
                and r.finish_reason not in LENGTH_FINISH_REASONS
            )
            for r in selected
        ):
            receipt.update(
                capture_poisoned=True, failure_reason="logical_execution_failure"
            )
        elif any(
            r.parent_call_id is not None and r.parent_call_id not in selected_call_ids
            for r in selected
        ):
            # Preserve selection membership; reject this owner before row planning.
            receipt.update(capture_poisoned=True, failure_reason="selection_not_closed")
        selection = RolloutSelection(
            response_ids=tuple(r.response_id for r in selected),
            action_flags=tuple(
                ActionOutputFlags(
                    *_detect_invalid_tool_call_and_malformed_thinking(
                        r.last_output_item or {},
                        invalid_tool_call_patterns=self.cfg.get(
                            "invalid_tool_call_patterns"
                        ),
                        thinking_tags=self.cfg.get("thinking_tags"),
                    )
                )
                for r in selected
            ),
            truncated=truncated,
            max_rows_per_rollout=self._max_rows_per_rollout,
        )
        full_result: dict[str, Any] = {
            key: value
            for key, value in result.items()
            if isinstance(value, (str, int, float, bool))
            or key in ("_ng_episode_id", "_ng_task_id", "is_looping")
        }
        full_result["instance_config"] = {
            "mask_sample": result["instance_config"]["mask_sample"]
        }
        # env.mask_sample_rules may read nested fields the filter above drops.
        rule_fields = self.cfg.get("mask_sample_rule_fields")
        if rule_fields:
            copy_rule_fields(result, full_result, rule_fields)
        return {
            "message_log": [],
            "input_message_log": [],
            "full_result": full_result,
            "rollout_id": owner,
            "receipt": receipt,
            "logical_selection": selection,
            "truncated": truncated,
            # full_result drops the response; its text checks are taken here.
            "scored_text_checks": scored_text_checks(result),
        }

    @staticmethod
    def _assemble_receipt(
        rollout_id: str,
        manifest: dict,
        *,
        terminal_response_id: Optional[str],
        scored_response: Optional[dict] = None,
        reward: float,
    ) -> dict:
        """Build the token-free RolloutReceipt payload from a ledger manifest.

        ``terminal_response_id`` is the served response envelope id the
        harness reports for the completion it kept (Gym's
        ``terminal_response_id`` result key), forwarded to ``resolve_terminal``
        as ``declared_response_id``. It is not the logical-request header.

        Terminal selection is staged, fail-closed at every stage:

        1. Witness attribution (``resolve_terminal``): the declared response
           id (``terminal_response_id``), the scored response's
           envelope id, and its content fingerprints each independently name
           a manifest row through ``CallRecord.response_id`` and the recorded
           fingerprints. Agreeing witnesses attribute; a declared id that
           matches no row masks and never falls back; disagreeing witnesses
           attribute nothing.
        2. Heuristic fallback (``select_terminal_call``): with no witness,
           the manifest's explicit parent links infer the terminal
           (fail-closed: ambiguity masks).

        The receipt records the resolving stage in ``terminal_selection``
        (``declared``/``response_id``/``content``/``heuristic`` — failed
        selections stamp the last stage attempted; ``None`` when no stage ran
        because a manifest row failed to parse) and the witness trail in
        ``terminal_attribution_reason``. A row that fails ``CallRecord``
        validation masks the rollout (``invalid_manifest_row``) and is
        dropped from the shipped manifest, so the finalizer can still
        enumerate and clean the rows that did parse. Retry duplicates are dead-branch
        rows: they stay in the manifest (their staged rows are fetched,
        verified, and cleaned) but never join the terminal chain —
        ``verify_and_linearize`` tolerates rows unreferenced by the terminal
        chain.

        Poisoning is fail-closed with one carve-out. A call with a failure
        row whose reason is in Gym's ``UNSERVED_CALL_FAILURE_REASONS``, and
        no other failure row, returned no completion the inference engine
        generated. Its row is either ``engine_refused_request`` (the engine
        refused the request and the Model Server passed the refusal on to
        the agent) or ``request_finished_without_staged_coordinates`` (the
        request finished without worker commit coordinates, e.g. a call
        cancelled mid-flight when the harness ends the session at its
        budget, or a context-window refusal that the Model Server answered
        with an empty completion of its own). Such a call can never be a
        lineage parent (it has no committed ledger row, or the agent never
        received its completion), so its row is structurally off-chain and
        does not poison; if the *terminal* request itself died this way, the
        missing-terminal-row check below still masks the rollout. Every
        other failure reason (for example ``worker_capture_failed``,
        ``invalid_worker_commit_coordinates``, or ``unresolved_parent``; a
        reason-less failure row poisons as ``capture_failed``) marks a call
        whose completion WAS served — a hole in the chain — and poisons.

        Pending IDs remain authoritative even beside a failure row: a
        worker may still write or its acknowledgement may have been lost.
        The caller masks such receipts; sealing excludes unresolved writes
        from cleanup ownership.
        """
        # Deferred: nemo_gym is an optional extra absent in non-gym runs.
        from nemo_gym.token_id_capture import UNSERVED_CALL_FAILURE_REASONS
        from nemo_gym.token_id_capture.staging import resolve_terminal
        from nemo_gym.token_id_capture.staging.records import CallRecord
        from nemo_gym.token_id_capture.staging.terminal import select_terminal_call

        records = [dict(record) for record in manifest.get("records") or []]
        failures = list(manifest.get("failures") or [])
        deduped: dict[str, dict] = {}
        for record in records:
            deduped.setdefault(str(record.get("model_call_id")), record)
        terminal_record = None
        selection_reason = None
        attribution_reason = None
        terminal_selection = None
        # Validate row by row so one malformed row masks the rollout without
        # taking the good rows' staging keys with it: the finalizer re-runs
        # RolloutReceipt validation and would otherwise reject the whole
        # receipt as invalid_receipt with no keys to clean.
        parsed_records: list[CallRecord] = []
        valid_rows: list[dict] = []
        for record in deduped.values():
            try:
                parsed_records.append(CallRecord.model_validate(record))
            except ValueError:
                selection_reason = "invalid_manifest_row"
            else:
                valid_rows.append(record)
        if selection_reason is None:
            attribution = resolve_terminal(
                parsed_records,
                scored_response,
                declared_response_id=terminal_response_id,
            )
            attribution_reason = attribution.reason or None
            if attribution.attributed:
                terminal_selection = attribution.method
                terminal_record = deduped[attribution.model_call_id]
            elif terminal_response_id is not None:
                # A declaration is authoritative: a declared id the ledger
                # cannot confirm masks and never falls back to the heuristic.
                terminal_selection = "declared"
                selection_reason = None
            else:
                terminal_selection = "heuristic"
                selection = select_terminal_call(parsed_records)
                if selection.terminal_model_call_id is not None:
                    terminal_record = deduped[selection.terminal_model_call_id]
                else:
                    selection_reason = selection.reason
        poisoning_failures = [
            failure
            for failure in failures
            if str(failure.get("reason") or "") not in UNSERVED_CALL_FAILURE_REASONS
        ]
        failure_reason = None
        if poisoning_failures:
            failure_reason = str(
                poisoning_failures[0].get("reason") or "capture_failed"
            )
        elif terminal_record is None:
            failure_reason = selection_reason or "missing_terminal_row"
        return {
            "capture_key": rollout_id,
            "reward": reward,
            "attempted_call_ids": manifest.get("attempted_call_ids", []),
            "pending_call_ids": manifest.get("pending_call_ids", []),
            "terminal_model_call_id": (
                terminal_record.get("model_call_id")
                if terminal_record is not None
                else None
            ),
            "manifest": valid_rows,
            "capture_poisoned": failure_reason is not None,
            "failure_reason": failure_reason,
            "terminal_selection": terminal_selection,
            "terminal_attribution_reason": attribution_reason,
        }

    def _postprocess_nemo_gym_to_nemo_rl_result(
        self,
        nemo_gym_row: dict,
        nemo_gym_result: dict,
        tokenizer: PreTrainedTokenizerBase,
        *,
        include_initial_multimodal_data: bool = True,
    ) -> dict:
        assert isinstance(nemo_gym_result, dict), (
            f"Hit a non-successful response when querying NeMo Gym for rollouts: {nemo_gym_result}"
        )

        processor = getattr(self, "_processor", None)
        response = nemo_gym_result["response"]
        result_input = nemo_gym_result["responses_create_params"].get("input", [])
        request_input = (
            get_nemo_gym_task_input(nemo_gym_row)
            .get("responses_create_params", {})
            .get("input")
        )
        raw_input = (
            request_input
            if isinstance(request_input, list) and request_input
            else result_input
        )
        initial_input = response.get("agent_input")
        if not isinstance(initial_input, list) or not initial_input:
            initial_input = raw_input

        seed_obs = response.get("seed_obs")
        media_messages = (
            seed_obs if isinstance(seed_obs, list) and seed_obs else initial_input
        )
        raw_initial_sources = extract_input_media_sources_from_responses_messages(
            raw_input
        )
        agent_initial_sources = extract_input_media_sources_from_responses_messages(
            initial_input
        )
        returned_media_sources = extract_input_media_sources_from_responses_messages(
            media_messages
        )
        first_turn_has_additional_images = (
            processor is not None
            and _has_image_before_first_trainable_output(response["output"])
        )
        initial_media_matches_raw_input = (
            bool(raw_initial_sources)
            and len(agent_initial_sources) == len(raw_initial_sources)
            and all(
                media_sources_equal(agent_source, raw_source)
                for agent_source, raw_source in zip(
                    agent_initial_sources, raw_initial_sources
                )
            )
        )
        returned_media_matches_raw_input = len(returned_media_sources) == len(
            raw_initial_sources
        ) and all(
            media_sources_equal(returned_source, raw_source)
            for returned_source, raw_source in zip(
                returned_media_sources, raw_initial_sources
            )
        )
        initial_multimodal_data_omitted = (
            not include_initial_multimodal_data
            and initial_media_matches_raw_input
            and returned_media_matches_raw_input
            # A tool image before the first model response shares the first
            # trainable turn with the initial media. Keep that initial media in
            # the actor payload so rollout-budget repair covers the complete
            # ordered image set rather than marking a tool-only subset as
            # authoritative.
            and not first_turn_has_additional_images
        )
        raw_initial_image_sources = [
            source
            for media_type, source in raw_initial_sources
            if media_type == "image"
        ]
        parity_processor = (
            processor
            if processor is not None
            and supports_image_placeholder_run_parity(processor)
            else None
        )
        # Dedup omission is only safe when the statically-budgeted tensors the
        # driver pre-attached provably match the rollout's per-image expansion.
        # vLLM sizes image tiles per request, so budget-bound rows must instead
        # be attached here using the rollout token counts.
        if (
            initial_multimodal_data_omitted
            and parity_processor is not None
            and raw_initial_image_sources
            and len(raw_initial_image_sources) == len(raw_initial_sources)
        ):
            first_trainable_item = next(
                (
                    item
                    for item in response["output"]
                    if _is_trainable_output_item(item)
                ),
                None,
            )
            predicted = predicted_static_image_num_tokens(
                parity_processor,
                [
                    image_size_from_source(source)
                    for source in raw_initial_image_sources
                ],
            )
            first_turn_runs = (
                count_image_placeholder_runs(
                    first_trainable_item["prompt_token_ids"], parity_processor
                )
                if first_trainable_item is not None
                else []
            )
            if (
                predicted is None
                or len(first_turn_runs) < len(predicted)
                or first_turn_runs[: len(predicted)] != predicted
            ):
                initial_multimodal_data_omitted = False
        if initial_multimodal_data_omitted:
            media_messages, _ = _without_initial_media_sources(
                media_messages, raw_initial_sources
            )
        per_turn_images = (
            _index_per_turn_images(
                response["output"],
                input_messages=media_messages,
            )
            if processor is not None
            else []
        )
        turn_idx = 0

        nemo_rl_message_log = []
        # If a rollout's exact tiling cannot be reconstructed, remove all media
        # from that sample and mask its loss rather than training on mismatched
        # pixels and placeholder tokens.
        media_geometry_failed = False
        seen_token_ids: List[int] = []
        batch_decode_items = []
        nemo_gym_result["noncontiguous_truncated"] = False
        reasoning_text = nemo_gym_result.get("reasoning_text")
        answer_text = nemo_gym_result.get("answer_text")
        response_token_counts = None
        if isinstance(reasoning_text, str) and isinstance(answer_text, str):
            response_token_counts = _count_structured_response_tokens(
                tokenizer,
                reasoning_text=reasoning_text,
                answer_text=answer_text,
            )
            nemo_gym_result.pop("reasoning_text")
            nemo_gym_result.pop("answer_text")
        for output_item_dict in nemo_gym_result["response"]["output"]:
            # Nemo RL really only has two types of messages: assistant and not assistant since that is all that it is concerned with (i.e. to train or not to train)
            # Here we map all the trainable messages to assistant and all the non-trainable messages to user.
            # Eventually we can maybe be smarter about this, but this is functional for now.

            # Note that NeMo-Gym will only return token ids on "assistant" messages and not other message types.
            # Also skip if generation_token_ids is present but empty, e.g. all-EOS generation stripped to [] — torch.tensor([]) defaults to float32 and breaks batch dtype consistency.
            if not _is_trainable_output_item(output_item_dict):
                continue

            is_contiguous = (
                seen_token_ids
                == output_item_dict["prompt_token_ids"][: len(seen_token_ids)]
            )
            if not is_contiguous and self.cfg["truncate_noncontiguous_episodes"]:
                print(
                    "[nemo_gym] WARNING: non-contiguous turn; truncating episode "
                    f"at {len(nemo_rl_message_log)} messages "
                    f"(seen={len(seen_token_ids)} tokens); dropping corrupted tail."
                )
                nemo_gym_result["noncontiguous_truncated"] = True
                break
            assert is_contiguous, f"""Non-contiguous messages found! This may be a tokenization issue where certain tokens are combined when messages are concatenated, or it may be due to part of the chat history being truncated (like if super long history is truncated or if reasoning is stripped out).
Seen token IDs: {seen_token_ids}
Output prompt token IDs: {output_item_dict["prompt_token_ids"]}
output prompt token ids till seen: {output_item_dict["prompt_token_ids"][: len(seen_token_ids)]}
"""

            prompt_token_ids = output_item_dict.pop("prompt_token_ids")
            generation_token_ids = output_item_dict.pop("generation_token_ids")
            generation_log_probs = output_item_dict.pop("generation_log_probs")
            routed_experts_raw = output_item_dict.pop("routed_experts", None)
            new_prompt_token_ids = prompt_token_ids[len(seen_token_ids) :]

            routed_experts = None
            if routed_experts_raw is not None:
                routed_experts_dtype = _ROUTED_EXPERTS_DTYPES[
                    self.cfg.get("routed_experts_dtype", "int16")
                ]
                routed_experts = decode_routed_experts(
                    routed_experts_raw, dtype=routed_experts_dtype
                )
                if routed_experts.dim() != 3:
                    raise ValueError(
                        "NeMo Gym returned routed_experts with invalid shape. "
                        "Expected [tokens, num_moe_layers, topk], got "
                        f"{tuple(routed_experts.shape)}."
                    )
                expected_tokens = len(prompt_token_ids) + len(generation_token_ids)
                if routed_experts.shape[0] < expected_tokens:
                    raise ValueError(
                        "NeMo Gym returned too few routed_experts rows for a "
                        "trainable output item: "
                        f"routes={routed_experts.shape[0]}, expected_at_least="
                        f"{expected_tokens}."
                    )
            elif self.cfg.get("require_routed_experts", False):
                # Routes can be legitimately unrecoverable on the echo path
                # (e.g. a context-overflow rollout whose only persisted
                # completion record is the gate's synthetic empty response).
                # Leave the message routeless: backfill_missing_routed_experts
                # sentinel-fills it at flatten and Megatron self-routes those
                # tokens; total absence across a batch still fails loudly at
                # the rollout actor's ROUTED_EXPERTS_FIELD guard.
                print(
                    "router_replay: trainable Gym output item without "
                    "routed_experts — falling back to the missing-route "
                    "sentinel for this message "
                    f"[item_idx={len(nemo_rl_message_log) // 2}, "
                    f"item_type={output_item_dict.get('type')!r}, "
                    f"n_prompt={len(prompt_token_ids)}, "
                    f"n_gen={len(generation_token_ids)}]",
                    flush=True,
                )

            # The next prompt prefill supplies the real route for the previous
            # turn's final token, whose decode route was padded.
            if routed_experts is not None and seen_token_ids:
                previous_routes = nemo_rl_message_log[-1].get("routed_experts")
                if isinstance(previous_routes, torch.Tensor):
                    previous_routes[-1] = routed_experts[len(seen_token_ids) - 1]

            prompt_start = len(seen_token_ids)
            prompt_end = len(prompt_token_ids)
            generation_start = prompt_end
            generation_end = prompt_end + len(generation_token_ids)

            user_message = {
                "role": "user",
                "content": "",
                "token_ids": torch.tensor(new_prompt_token_ids),
            }
            if routed_experts is not None:
                user_message["routed_experts"] = slice_routed_experts(
                    routed_experts, prompt_start, prompt_end
                )
            nemo_rl_message_log.append(user_message)

            if processor is not None and not media_geometry_failed:
                images_this_turn = (
                    per_turn_images[turn_idx] if turn_idx < len(per_turn_images) else []
                )
                expected_num_tokens: list[int] | None = None
                if images_this_turn and parity_processor is not None:
                    turn_runs = count_image_placeholder_runs(
                        new_prompt_token_ids, parity_processor
                    )
                    omitted_leading_runs = (
                        len(raw_initial_image_sources)
                        if initial_multimodal_data_omitted and turn_idx == 0
                        else 0
                    )
                    if len(turn_runs) != omitted_leading_runs + len(images_this_turn):
                        raise ValueError(
                            f"Rollout/image mismatch on NeMo Gym turn {turn_idx}: "
                            f"the prompt delta contains {len(turn_runs)} image "
                            f"placeholder runs but {len(images_this_turn)} images "
                            f"were collected for this turn (plus "
                            f"{omitted_leading_runs} deduplicated initial images). "
                            "Refusing to train on misaligned media."
                        )
                    expected_num_tokens = turn_runs[omitted_leading_runs:]
                try:
                    attach_image_model_inputs_to_message(
                        user_message,
                        images=images_this_turn,
                        processor=processor,
                        # Some tests call this method unbound with lightweight
                        # stand-ins, so preserve the defaulted attribute lookup.
                        pad_dynamic_image_shapes=getattr(
                            self, "_pad_dynamic_image_shapes", False
                        ),
                        expected_num_tokens_per_image=expected_num_tokens,
                    )
                except RolloutGeometryUnderdetermined as exc:
                    media_geometry_failed = True
                    print(
                        "[NemoGym] Dropping media and masking sample: "
                        f"turn {turn_idx}: {exc}"
                    )
            # Valid tool calls go through the structured API (tool_calls field) and get
            # executed by NeMo-Gym. If tool call patterns appear in the text content instead,
            # the call was invalid and never executed — flag it so training can penalize it.
            is_invalid_tool_call, has_malformed_thinking = (
                _detect_invalid_tool_call_and_malformed_thinking(
                    output_item_dict,
                    invalid_tool_call_patterns=self.cfg.get(
                        "invalid_tool_call_patterns"
                    ),
                    thinking_tags=self.cfg.get("thinking_tags"),
                )
            )

            assistant_message = {
                "role": "assistant",
                "content": "",
                "token_ids": torch.tensor(generation_token_ids),
                "generation_logprobs": torch.tensor(generation_log_probs),
                "is_invalid_tool_call": is_invalid_tool_call,
                "has_malformed_thinking": has_malformed_thinking,
            }
            if routed_experts is not None:
                assistant_message["routed_experts"] = slice_routed_experts(
                    routed_experts, generation_start, generation_end
                )
            nemo_rl_message_log.append(assistant_message)
            # Release the full decoded turn before decoding the next one.
            del routed_experts, routed_experts_raw

            seen_token_ids.extend(new_prompt_token_ids)
            seen_token_ids.extend(generation_token_ids)

            # We pop to remove larger tensors from logging.
            batch_decode_items.append(
                (output_item_dict, prompt_token_ids, generation_token_ids)
            )
            turn_idx += 1

        if batch_decode_items:
            prompt_strs = tokenizer.batch_decode(
                [item[1] for item in batch_decode_items]
            )
            generation_strs = tokenizer.batch_decode(
                [item[2] for item in batch_decode_items]
            )

            for (output_item_dict, _, _), prompt_str, generation_str in zip(
                batch_decode_items, prompt_strs, generation_strs
            ):
                output_item_dict["prompt_str"] = prompt_str
                output_item_dict["generation_str"] = generation_str

        if not nemo_rl_message_log:
            input_messages = nemo_gym_result["responses_create_params"]["input"]
            try:
                prompt_token_ids = tokenizer.apply_chat_template(
                    input_messages, tokenize=True
                )
                prompt_len_str = f"{len(prompt_token_ids)} tokens"
            except Exception as e:
                prompt_len_str = (
                    f"<unknown — apply_chat_template failed: {type(e).__name__}: {e}>"
                )
            output_item_types = [
                o.get("type") for o in nemo_gym_result["response"]["output"]
            ]
            raise ValueError(
                f"NeMo Gym returned a result with no generation data. "
                f"Possible causes: (1) the prompt for the first turn already exceeds the vLLM max_model_len, "
                f"so vLLM rejected the request before any tokens could be generated; "
                f"(2) all response output items were reasoning/tool-call items with no assistant generation.\n"
                f"  Prompt length: {prompt_len_str}.\n"
                f"  response.output item types ({len(output_item_types)} items): {output_item_types}.\n"
                f"  → If (1): increase `policy.max_total_sequence_length` and `policy.generation.vllm_cfg.max_model_len` "
                f"above the prompt length above.\n"
                f"  → If (2): inspect why no assistant content was produced for this rollout."
            )

        if initial_multimodal_data_omitted:
            for container, key in (
                (nemo_gym_result["responses_create_params"], "input"),
                (response, "agent_input"),
                (response, "seed_obs"),
            ):
                if key in container:
                    container[key], _ = _without_initial_media_sources(
                        container[key], raw_initial_sources
                    )

        if media_geometry_failed:
            for message in nemo_rl_message_log:
                if message.get("role") != "user":
                    continue
                for key in [
                    key
                    for key, value in message.items()
                    if isinstance(value, PackedTensor) or key in WIRE_MULTIMODAL_FIELDS
                ]:
                    del message[key]
                message[ROLLOUT_MATCHED_MEDIA_KEY] = True
            instance_config = nemo_gym_result.get("instance_config")
            if not isinstance(instance_config, dict):
                instance_config = {}
                nemo_gym_result["instance_config"] = instance_config
            instance_config[MASK_SAMPLE] = True

        result: dict[str, Any] = {
            "message_log": nemo_rl_message_log,
            "input_message_log": nemo_rl_message_log[:1],
            "full_result": nemo_gym_result,
            "token_extraction_valid": response_token_counts is not None,
        }
        (
            result["reasoning_token_count"],
            result["response_token_count"],
        ) = response_token_counts or (None, None)
        if not include_initial_multimodal_data:
            result["_initial_multimodal_data_omitted"] = initial_multimodal_data_omitted
        return result

    def shutdown(self) -> None:
        """Stop the Gym servers. Safe to call more than once, and before spinup.

        Teardown runs in a finally block and may be requested more than once.
        RunHelper.shutdown() is not idempotent, so the handle is cleared before
        it is used. A failure therefore cannot leave a live handle that a later
        cleanup attempt invokes again.

        The servers are interrupted before RunHelper.shutdown() runs, and
        whatever it leaves running is stopped too; see _shut_down_gym_servers.
        """
        try:
            if self._looping_assessor is not None:
                self._looping_assessor.close()
                self._looping_assessor = None
            rh, self.rh = self.rh, None
            if rh is not None:
                _shut_down_gym_servers(rh)
        finally:
            # Ray reaps this actor, so no atexit handler runs: whatever the span
            # processor is still holding is dropped unless it is flushed here.
            shutdown_telemetry()
        # After the flush: removing a long run's ledgers can outlast the shutdown timeout.
        # getattr: tests build actors with __new__ and set only rh.
        _remove_capture_dir(getattr(self, "cfg", {}).get("token_capture"))

    def step(self, message_log_batch, metadata):
        # This is not used since NeMo-Gym will handle the rollouts entirely.
        raise NotImplementedError

    def global_post_process_and_metrics(self, batch):
        # Similar to the step function, this is not used.
        raise NotImplementedError


def extract_reward_components(nemo_gym_result: dict) -> Dict[str, float] | None:
    """Return per-component rewards from a NeMo Gym verify result, or None.

    Single-reward NeMo Gym environments return only a scalar ``reward``. Multi-reward
    environments additionally return ``reward_components``: a mapping of
    component-name -> score. These are surfaced as ``reward/<name>`` batch keys and
    consumed by GDPO (see ``nemo_rl.algorithms.advantage_estimator.GDPOAdvantageEstimator``).

    Returns ``None`` when the environment is single-reward (no ``reward_components``),
    so callers fall back to the scalar ``reward`` path unchanged.
    """
    components = nemo_gym_result.get("reward_components")
    if not components:
        return None
    return {str(name): float(score) for name, score in components.items()}


def build_reward_component_columns(
    component_dicts: List[Dict[str, float] | None],
) -> Dict[str, torch.Tensor]:
    """Build ``reward/<name>`` batch columns from per-sample reward-component dicts.

    Takes the union of component names across the batch in sorted (deterministic) order
    and, for each, emits a ``reward/<name>`` tensor with one entry per sample. A
    component absent on a given sample is filled with ``0.0`` so every column covers all
    samples (the per-prompt baseline requires each component present for all responses).

    Keys are prefixed ``reward/`` so they are exactly what
    ``nemo_rl.algorithms.utils.get_gdpo_reward_component_keys`` selects (it matches
    ``startswith("reward/")`` and sorts by name); the name carries the component identity,
    so no positional index is needed. Returns an empty dict when no sample has components.
    """
    component_names = sorted(
        {name for c in component_dicts if c is not None for name in c}
    )
    return {
        f"reward/{name}": torch.tensor(
            [c[name] if c is not None and name in c else 0.0 for c in component_dicts]
        )
        for name in component_names
    }


def validate_reward_components_match_scalar(nemo_gym_results: List[dict]) -> None:
    """Assert each multi-reward result sets ``reward == sum(reward_components)``.

    A multi-reward verifier must set the scalar ``reward`` to the sum of its
    ``reward_components`` so single-reward (GRPO) consumers and GDPO read the same
    aggregate. We keep the verifier's scalar ``reward`` as ``total_reward`` rather than
    silently overwriting it with the component sum, so a verifier that violates this
    contract must be surfaced here instead of masked.

    Raises ``ValueError`` on the first violating result. A no-op for single-reward
    results (those without ``reward_components``).
    """
    for idx, result in enumerate(nemo_gym_results):
        components = extract_reward_components(result)
        if components is None:
            continue
        scalar_reward = float(result["reward"])
        component_sum = sum(components.values())
        if not math.isclose(scalar_reward, component_sum, rel_tol=1e-5, abs_tol=1e-6):
            raise ValueError(
                f"NeMo Gym verify result {idx} has reward={scalar_reward} but its "
                f"reward_components sum to {component_sum} ({components}). A multi-reward "
                "verifier must set reward = sum(reward_components.values()) so single-reward "
                "(GRPO) consumers and GDPO read the same aggregate."
            )


########################################
# Global config utils
########################################


def setup_nemo_gym_config(config, tokenizer) -> None:
    # Validate before starting any workers. Capture preserves the generated
    # media tensors but does not make the dynamic tiler honor this option.
    for section in ("default", "train", "validation"):
        datasets = config.data.get(section)
        if datasets is None:
            continue
        for dataset in datasets if isinstance(datasets, list) else [datasets]:
            if dataset.get("image_max_num_tiles") is not None:
                raise ValueError(
                    f"data.{section}.image_max_num_tiles is not supported by "
                    "NeMo Gym, with or without token capture. Remove this "
                    "setting; per-dataset image tile caps are not implemented."
                )

    generation_config = config.policy["generation"]

    # Enable the backend's OpenAI-compatible server.
    if generation_config["backend"] == "vllm":
        generation_config["vllm_cfg"]["async_engine"] = True
        generation_config["vllm_cfg"]["expose_http_server"] = True
        if generation_config["vllm_cfg"].get("prioritize_later_turns"):
            enable_vllm_turn_priority(generation_config)
            # Each actor applies it to its own composed config (_apply_turn_priority).
            config.env.setdefault("nemo_gym", {})["turn_priority"] = True
    elif generation_config["backend"] == "megatron":
        # Megatron Inference is always async; should_use_async_rollouts rejects
        # an explicit mcore_generation_config.async_engine key.
        generation_config["mcore_generation_config"]["expose_http_server"] = True
    elif generation_config["backend"] == "trtllm":
        # Must stay in sync with should_use_nemo_gym, which reads
        # trtllm_cfg.expose_http_server to decide Gym owns the rollouts. Under
        # disaggregation the server is also what the disagg frontend reaches
        # each engine on, so there is no non-HTTP Gym path for this backend.
        generation_config["trtllm_cfg"]["async_engine"] = True
        generation_config["trtllm_cfg"]["expose_http_server"] = True
    else:
        raise ValueError(
            "NeMo-Gym setup supports vllm, megatron, or trtllm "
            f"generation; got {generation_config['backend']!r}"
        )

    # Stop strings or token ids are not supported
    generation_config["stop_strings"] = None
    generation_config["stop_token_ids"] = None

    if dynamo_enabled(generation_config):
        # Gym's policy model calls the Dynamo frontend in Gym's Dynamo dialect.
        # Each actor applies it to its own composed config (_apply_dynamo_dialect),
        # so it never becomes a policy_model overlay that a shard must claim.
        config.env.setdefault("nemo_gym", {})["dynamo_dialect"] = True

    # For VLM runs, plumb the tokenizer config into the gym env config so the
    # NemoGym actor can reconstruct the processor inside itself (needed for
    # multi-turn multimodal postprocessing).
    if config.policy.get("is_vlm"):
        env_cfg = config.env.setdefault("nemo_gym", {})
        env_cfg.setdefault("tokenizer_config", dict(config.policy["tokenizer"]))


def build_nemo_gym_config(
    env_configs: dict[str, Any],
    *,
    base_urls: list[str],
    model_name: str,
    enable_router_replay: bool,
    use_fastokens: bool,
    turn_checkpointing_enabled: bool,
    generation_prefix_cuts_enabled: bool = False,
    token_capture: Optional[dict[str, Any]] = None,
    policy_api_key: Optional[str] = None,
) -> NemoGymConfig:
    """Build the ``NemoGymConfig`` for a single, unsharded NeMo-Gym actor.

    Splits ``env_configs["nemo_gym"]`` into the NeMo-RL-side fields the actor
    reads directly and the remainder, which is forwarded verbatim as NeMo-Gym's
    initial global config.

    Args:
        env_configs: The master_config.env mapping; env_configs["nemo_gym"] supplies
            the Gym global config plus NeMo-RL detection knobs (invalid_tool_call_patterns,
            thinking_tags, truncate_noncontiguous_episodes, num_gpu_nodes).
        base_urls: Per-DP-rank OpenAI-compatible server base URLs from the generation backend.
        model_name: Served model name the Gym rollouts should target.
        enable_router_replay: Sets ``require_routed_experts`` and selects the
            routed-experts carry dtype ("int8"/"int16"/"int32") for the model.
        use_fastokens: Forwarded from ``policy.tokenizer.use_fastokens`` so the
            actor patches its tokenizer the same way the driver does.
        turn_checkpointing_enabled: Install Gym v2 checkpoint participants and
            validate their discovery during actor startup.
        generation_prefix_cuts_enabled: Let Gym cut active model calls at a
            checkpoint so a restore resumes them from their decoded prefix.
            Requires ``turn_checkpointing_enabled``.
        policy_api_key: The bearer token the generation server requires on its
            OpenAI routes (VllmGeneration.http_server_api_key), or None when it
            checks none.

    Returns:
        A ``NemoGymConfig`` with NeMo-RL fields at the top level and the
        remaining ``env_configs["nemo_gym"]`` keys under
        ``initial_global_config_dict``. The caller's ``env_configs`` is not mutated.

    Raises:
        ShardConfigError: The config is sharded. One config cannot describe
            several shards; use :func:`build_nemo_gym_actors`.
    """
    nemo_gym_dict = dict(env_configs["nemo_gym"])

    shard_plan = parse_shard_plan(nemo_gym_dict)
    if shard_plan is not None:
        raise ShardConfigError(
            f"env.nemo_gym.shards defines {len(shard_plan.shards)} shards "
            f"({', '.join(s.name for s in shard_plan.shards)}), so it does not "
            f"describe a single actor. Use build_nemo_gym_actors() instead."
        )

    return _build_gym_actor_config(
        nemo_gym_dict,
        base_urls=base_urls,
        model_name=model_name,
        enable_router_replay=enable_router_replay,
        use_fastokens=use_fastokens,
        checkpoint_instance=GymCheckpointInstance(
            shard_name=DEFAULT_SHARD_NAME,
            replica_index=0,
        ),
        turn_checkpointing_enabled=turn_checkpointing_enabled,
        generation_prefix_cuts_enabled=generation_prefix_cuts_enabled,
        mask_sample_rule_fields=_mask_sample_rule_fields(env_configs),
        token_capture=token_capture,
        policy_api_key=policy_api_key,
    )


def _mask_sample_rule_fields(env_configs: Mapping[str, Any]) -> tuple[str, ...]:
    return tuple(rule.field for rule in parse_mask_sample_rules(env_configs))


def _apply_dynamo_dialect(nemo_gym_dict: dict[str, Any], *, frontends: int) -> None:
    """Point Gym's `policy_model` server in one NemoGym actor's config at the Dynamo frontend.

    The frontend takes token data in nvext instead of vLLM's request extensions.
    With more than one frontend, Gym moves a failing frontend's sessions to the others.
    Applied to the actor's composed config (a shard's overrides included), so
    settings the user wrote there win. Sets ``policy_model`` on ``nemo_gym_dict``
    in place, so pass a per-actor copy; the nested policy_model levels are
    copied, so dicts shared with the user's config are not mutated.
    """
    policy_model = dict(nemo_gym_dict.get("policy_model") or {})
    models = dict(policy_model.get("responses_api_models") or {})
    vllm_model = dict(models.get("vllm_model") or {})
    # Gym puts the keys of both blocks on every request as top-level fields.
    for block in ("extra_body", "sampling_overrides"):
        fields = vllm_model.get(block) or {}
        if "bad_words" in fields:
            raise ValueError(
                f"vllm_model.{block}.bad_words is not supported with "
                "policy.generation.dynamo=true: the Dynamo frontend answers every "
                "request carrying it with HTTP 400."
            )
    vllm_model["dynamo_frontend"] = True
    # The frontend reads `reasoning` as another name for `reasoning_content` and
    # refuses an echoed assistant turn that carries both, Gym's default.
    vllm_model.setdefault("reasoning_field", "reasoning_content")
    if frontends > 1:
        # Nothing restarts a dead frontend, and Gym retries a refused connection
        # without limit by default: the calls of its sessions would never return.
        vllm_model.setdefault("route_around_failing_endpoints", True)
        vllm_model.setdefault("endpoint_connection_retry_timeout_s", 60.0)
    models["vllm_model"] = vllm_model
    policy_model["responses_api_models"] = models
    nemo_gym_dict["policy_model"] = policy_model


def _apply_turn_priority(nemo_gym_dict: dict[str, Any]) -> None:
    """Have Gym's `policy_model` server in one NemoGym actor's config send each call's vLLM priority.

    Set for ``policy.generation.vllm_cfg.prioritize_later_turns``, whose engine
    runs the priority scheduling policy. Sets ``policy_model`` on
    ``nemo_gym_dict`` in place, so pass a per-actor copy; the nested
    policy_model levels are copied, so dicts shared with the user's config are
    not mutated.
    """
    policy_model = dict(nemo_gym_dict.get("policy_model") or {})
    models = dict(policy_model.get("responses_api_models") or {})
    vllm_model = dict(models.get("vllm_model") or {})
    if vllm_model.get("priority_by_turn") is False:
        raise ValueError(
            "policy.generation.vllm_cfg.prioritize_later_turns turns on Gym's "
            "vllm_model.priority_by_turn, but env.nemo_gym.policy_model sets it to "
            "false. Remove one of the two."
        )
    if "priority" in (vllm_model.get("extra_body") or {}):
        raise ValueError(
            "policy.generation.vllm_cfg.prioritize_later_turns sends each model "
            "call's priority from its turn, but env.nemo_gym.policy_model's "
            "vllm_model.extra_body sets one priority for every call. Remove "
            "extra_body.priority."
        )
    vllm_model["priority_by_turn"] = True
    models["vllm_model"] = vllm_model
    policy_model["responses_api_models"] = models
    nemo_gym_dict["policy_model"] = policy_model


def _build_gym_actor_config(
    nemo_gym_dict: dict[str, Any],
    *,
    base_urls: list[str],
    model_name: str,
    enable_router_replay: bool,
    use_fastokens: bool,
    checkpoint_instance: GymCheckpointInstance,
    turn_checkpointing_enabled: bool,
    generation_prefix_cuts_enabled: bool,
    mask_sample_rule_fields: tuple[str, ...],
    token_capture: Optional[dict[str, Any]] = None,
    policy_api_key: Optional[str] = None,
    checkpoint_state_root: Optional[str] = None,
) -> NemoGymConfig:
    """Turn one already-resolved Gym config mapping into a ``NemoGymConfig``.

    Shared by the unsharded path and by each shard, so every actor gets the
    same treatment of NeMo-RL-side keys regardless of how it was composed.
    With ``turn_checkpointing_enabled``, a ``checkpoint_state_root`` gives this
    instance its ``checkpoint.state_dir`` under it.
    """
    postprocess_cfg = NemoGymPostprocessConfig.model_validate(nemo_gym_dict)
    nemo_gym_dict = {
        key: value
        for key, value in nemo_gym_dict.items()
        if key not in NemoGymPostprocessConfig.model_fields
    }
    if postprocess_cfg.truncate_noncontiguous_episodes:
        if enable_router_replay:
            raise ValueError(
                "truncate_noncontiguous_episodes is not compatible with router replay: "
                "the next contiguous prompt is required to repair the retained prefix's "
                "final route."
            )
        if token_capture and token_capture.get("enabled"):
            raise ValueError(
                "truncate_noncontiguous_episodes is not compatible with "
                "token_capture.enabled: receipt mode bypasses the legacy token-prefix "
                "check, so it cannot truncate non-contiguous episodes."
            )

    # NeMo-RL-only keys are consumed here and must never reach Gym: the merged
    # config is serialized into every Gym child process, and unrecognized
    # dict-shaped top-level keys are parsed as server instance configs.
    for key in SHARDING_CONFIG_KEYS:
        nemo_gym_dict.pop(key, None)

    # NeMo-RL-side detection knobs are top-level NemoGymConfig fields
    # (where the detector reads them), not part of Gym's global config.
    tokenizer_config = nemo_gym_dict.pop("tokenizer_config", None)
    # The driver resolves the multi-harness routes and sends them to each actor
    # once it has started (see _install_multi_harness_routes).
    nemo_gym_dict.pop(MULTI_HARNESS_CONFIG_KEY, None)
    if nemo_gym_dict.pop("dynamo_dialect", False):
        _apply_dynamo_dialect(nemo_gym_dict, frontends=len(base_urls))
    if nemo_gym_dict.pop("turn_priority", False):
        _apply_turn_priority(nemo_gym_dict)
    external_service_readiness = extract_external_service_readiness(nemo_gym_dict)
    port_range = {
        key: value
        for key in ("port_range_low", "port_range_high")
        if (value := nemo_gym_dict.pop(key, None)) is not None
    }
    # Same treatment for the multimodal knobs: NemoGymConfig declares them as
    # top-level fields, so populate them here instead of leaving the actor to
    # read them back out of Gym's global config dict.
    multimodal_flags: dict[str, bool] = {}
    for _flag in ("pad_dynamic_image_shapes",):
        _value = nemo_gym_dict.pop(_flag, None)
        if _value is not None:
            multimodal_flags[_flag] = bool(_value)

    # Pass prebuilt cache + venv dirs through the global config so the gym reuses
    # image-baked venvs instead of rebuilding them.
    uv_cache_dir = get_nemo_gym_uv_cache_dir()
    if uv_cache_dir is not None:
        nemo_gym_dict.setdefault("uv_cache_dir", uv_cache_dir)
    uv_venv_dir = get_nemo_gym_venv_dir()
    if uv_venv_dir is not None:
        nemo_gym_dict.setdefault("uv_venv_dir", uv_venv_dir)

    routed_experts_dtype = (
        resolve_routed_experts_dtype_name_for_model(model_name)
        if enable_router_replay
        else "int16"
    )

    instance_token_capture = None
    if token_capture is not None:
        instance_token_capture = dict(token_capture)
        if instance_token_capture.get("enabled"):
            capture_root = instance_token_capture.get("capture_dir")
            if not isinstance(capture_root, str) or not capture_root:
                raise ValueError(
                    "enabled token capture requires a non-empty capture_dir before "
                    "building NeMo-Gym actors"
                )
            instance_token_capture["capture_dir"] = str(
                checkpoint_instance.live_capture_dir(capture_root)
            )
            # The actor removes its directory on shutdown.
            # It needs the run's root to clean up the layers above its own.
            instance_token_capture["capture_root"] = capture_root

    if turn_checkpointing_enabled:
        if instance_token_capture is None or not instance_token_capture.get("enabled"):
            raise ValueError(
                "Gym checkpoint coordination requires token capture to be enabled"
            )
        # Gym serves its global config unauthenticated, so checkpoint control
        # gets a credential of its own rather than the token-capture one.
        nemo_gym_dict["checkpoint"] = {
            "enabled": True,
            "control_auth_token": secrets.token_hex(32),
            # RL renews the lease at least every 10s while Gym is parked, so a
            # lost resume should reopen Gym after a few missed renewals, not
            # after Gym's 600s default.
            "lease_grace_seconds": 3.0
            * float(instance_token_capture.get("control_timeout_s") or 60.0),
        }
        if checkpoint_state_root is not None:
            # Required by Gym servers that checkpoint sandboxes.
            nemo_gym_dict["checkpoint"]["state_dir"] = str(
                checkpoint_instance.state_dir(checkpoint_state_root)
            )
        # The copy above is shallow; keep the caller's policy_model untouched.
        nemo_gym_dict["policy_model"] = copy.deepcopy(
            nemo_gym_dict.get("policy_model", {})
        )
        policy_overrides = (
            nemo_gym_dict.setdefault("policy_model", {})
            .setdefault("responses_api_models", {})
            .setdefault("vllm_model", {})
        )
        policy_overrides["checkpoint"] = {"policy": True}
        if generation_prefix_cuts_enabled:
            policy_overrides["checkpoint"]["generation_cuts"] = True

    return NemoGymConfig(
        model_name=model_name,
        base_urls=base_urls,
        policy_api_key=policy_api_key,
        invalid_tool_call_patterns=postprocess_cfg.invalid_tool_call_patterns,
        thinking_tags=postprocess_cfg.thinking_tags,
        assess_looping=postprocess_cfg.assess_looping,
        looping_workers=postprocess_cfg.looping_workers,
        tokenizer_config=tokenizer_config,
        require_routed_experts=enable_router_replay,
        routed_experts_dtype=routed_experts_dtype,
        use_fastokens=use_fastokens,
        truncate_noncontiguous_episodes=postprocess_cfg.truncate_noncontiguous_episodes,
        external_service_readiness=external_service_readiness,
        initial_global_config_dict=nemo_gym_dict,
        token_capture=instance_token_capture,
        mask_sample_rule_fields=mask_sample_rule_fields,
        checkpoint_instance=checkpoint_instance,
        turn_checkpointing_enabled=turn_checkpointing_enabled,
        **port_range,
        **multimodal_flags,
    )


def _get_materialized_taskset(row: Mapping[str, Any]) -> str:
    taskset = row["task_id"].get("taskset")
    if not isinstance(taskset, str) or not taskset:
        raise ValueError(
            "A NeMo-Gym materialized task must have a non-empty task_id.taskset"
        )
    return taskset


def get_nemo_gym_route_name(
    row: Mapping[str, Any],
    environment_server_routes: Mapping[str, str] | None = None,
    multi_harness: MultiHarnessRoutes | None = None,
) -> str:
    """Resolve a materialized task row or flat row to its Gym server entry name.

    A taskset in ``multi_harness`` routes by the row's prompt-group ID, so all
    rows of one group resolve to the same harness's Environment Server. Setup
    refuses a taskset that is also in ``environment_server_routes``.
    """
    if is_nemo_gym_task(row):
        taskset = _get_materialized_taskset(row)
        if multi_harness is not None and multi_harness.covers(taskset):
            return multi_harness.select(
                taskset, row.get(NEMO_GYM_GROUP_ID_KEY)
            ).environment_server
        if (
            environment_server_routes is None
            or taskset not in environment_server_routes
        ):
            raise ValueError(
                f"No environment server route is configured for taskset {taskset!r}. "
                "Set env.nemo_gym.environment_server_routes or include it in a "
                "Gym config file."
            )
        return environment_server_routes[taskset]

    agent_ref = row.get("agent_ref")
    if isinstance(agent_ref, Mapping):
        agent_name = agent_ref.get("name")
        if isinstance(agent_name, str) and agent_name:
            return agent_name

    task_source = row.get("task_source")
    if isinstance(task_source, str) and task_source:
        return task_source

    raise ValueError(
        "A NeMo-Gym row must contain task_id.taskset and task_input, "
        "or a non-empty agent_ref.name or task_source"
    )


@dataclass
class NemoGymShardSet:
    """The live actors behind one NeMo-Gym stack, sharded or not.

    An unsharded job is the one-shard, one-replica case, so callers do not need
    a separate code path for it.

    Attributes:
        handles: Shard name to its replica handles, in replica order.
        route_to_shard: Agent or task-source entry name to the shard hosting
            it, including Environment Server entries for materialized task rows.
            Empty when unsharded, where every row goes to the only actor.
        environment_server_routes: Taskset names to Environment Server
            names, read from the actors' resolved Gym configuration.
        multi_harness: Each multi-harness taskset's servers, one chosen per
            prompt group, or None.
        placement_group: The STRICT_SPREAD group pinning shards to distinct
            nodes, or None when unsharded.
    """

    handles: Dict[str, List[ray.actor.ActorHandle]]
    route_to_shard: Dict[str, str] = field(default_factory=dict)
    environment_server_routes: Dict[str, str] = field(default_factory=dict)
    multi_harness: Optional[MultiHarnessRoutes] = None
    placement_group: Optional[PlacementGroup] = None
    looping_shards: set[str] = field(default_factory=set)
    _next_replica: Dict[str, int] = field(default_factory=dict, repr=False)
    _replica_lock: threading.Lock = field(
        default_factory=threading.Lock,
        repr=False,
        compare=False,
    )

    def __getstate__(self) -> dict[str, Any]:
        state = self.__dict__.copy()
        state.pop("_replica_lock", None)
        return state

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.__dict__.update(state)
        self._replica_lock = threading.Lock()

    @property
    def is_sharded(self) -> bool:
        return self.placement_group is not None

    @property
    def all_handles(self) -> List[Any]:
        return [handle for replicas in self.handles.values() for handle in replicas]

    @property
    def checkpoint_handles(self) -> Dict[str, Any]:
        """Map every stable checkpoint instance ID to its actor handle."""
        return {
            GymCheckpointInstance(shard_name, replica).instance_id: handle
            for shard_name, replicas in self.handles.items()
            for replica, handle in enumerate(replicas)
        }

    @property
    def hosted_routes(self) -> frozenset[str]:
        """Agent, task-source, and Environment Server names this set can route to."""
        return frozenset(self.route_to_shard)

    def shard_for_route(self, route_name: str) -> str:
        """Name the shard hosting an agent or task source.

        Unsharded jobs have one actor and no map, so every route resolves to it;
        nothing was discovered because nothing could have conflicted.

        Raises:
            ShardSetupError: No shard hosts the route, so its rows have nowhere
                to go.
        """
        if not self.route_to_shard:
            return next(iter(self.handles))
        try:
            return self.route_to_shard[route_name]
        except KeyError:
            raise ShardSetupError(
                f"No NeMo-Gym shard hosts route '{route_name}'. Hosted routes: "
                f"{sorted(self.route_to_shard)}."
            ) from None

    def pick_handle(self, route_name: str) -> Any:
        """Choose the actor instance to serve a route's next prompt group.

        The shard is fixed by the data; the replica rotates round-robin. Round
        robin is deterministic and easy to reason about, which matters more
        than adaptivity here: within a synchronous step there is no completion
        feedback to adapt on, so an even split is the best available policy.
        A least-in-flight policy would require callers to release a lease when
        each dispatch completes. That lifecycle is intentionally outside this
        round-robin implementation.
        """
        shard_name = self.shard_for_route(route_name)
        replicas = self.handles[shard_name]
        if len(replicas) == 1:
            return replicas[0]
        with self._replica_lock:
            index = self._next_replica.get(shard_name, 0)
            self._next_replica[shard_name] = (index + 1) % len(replicas)
        return replicas[index]

    def pick_handle_for_group(self, rows: list[dict]) -> Any:
        """Validate one prompt group's routes and select its Gym actor.

        A bare actor resolves tasksets from its own Gym config. The driver
        still validates row routing fields and rejects mixed-route groups.
        """
        resolve_in_actor = (
            len(self.all_handles) == 1
            and not self.environment_server_routes
            and not self.route_to_shard
        )
        routes = {
            ("taskset", _get_materialized_taskset(row))
            if resolve_in_actor and is_nemo_gym_task(row)
            else (
                "server",
                get_nemo_gym_route_name(
                    row, self.environment_server_routes, self.multi_harness
                ),
            )
            for row in rows
        }
        if len(routes) != 1:
            raise ValueError(
                f"NeMo-Gym prompt group mixes routes {sorted(routes)}. "
                "A group must reference exactly one route."
            )
        if resolve_in_actor:
            return self.sole_handle()
        return self.pick_handle(next(iter(routes))[1])

    def instance_label(self, handle: Any) -> str:
        """Name one actor, for error messages and metric keys.

        A shard with one replica is named by the shard alone, so the common
        case reads as it did before replicas existed; a replicated shard adds
        the replica index. This is the same rule the per-shard log directories
        follow, so a metric and its logs carry the same name.
        """
        for shard_name, replicas in self.handles.items():
            for index, replica in enumerate(replicas):
                if replica is handle:
                    return shard_name if len(replicas) == 1 else f"{shard_name}/{index}"
        raise ShardSetupError("Handle does not belong to this NeMo-Gym shard set")

    def checkpoint_instance_for_handle(self, handle: Any) -> GymCheckpointInstance:
        """Return the durable checkpoint identity of an actor handle."""
        for shard_name, replicas in self.handles.items():
            for replica, candidate in enumerate(replicas):
                if candidate is handle:
                    return GymCheckpointInstance(shard_name, replica)
        raise ShardSetupError("Handle does not belong to this NeMo-Gym shard set")

    def handle_for_checkpoint_instance(self, instance_id: str) -> Any:
        """Resolve a persisted checkpoint instance ID back to its actor handle."""
        try:
            return self.checkpoint_handles[instance_id]
        except KeyError:
            raise ShardSetupError(
                f"No NeMo-Gym actor has checkpoint instance {instance_id!r}; "
                f"available={sorted(self.checkpoint_handles)!r}"
            ) from None

    def sole_handle(self) -> Any:
        """The only actor, for callers that predate routing.

        Raises:
            ShardSetupError: There is more than one actor, so picking one would
                silently drop the rest.
        """
        handles = self.all_handles
        if len(handles) != 1:
            raise ShardSetupError(
                f"Expected a single NeMo-Gym actor but this set has "
                f"{len(handles)} across shards {sorted(self.handles)}. The "
                f"caller needs the shard-aware rollout router."
            )
        return handles[0]

    def shutdown(
        self,
        *,
        timeout: float | None = NEMO_GYM_GRACEFUL_SHUTDOWN_TIMEOUT_S,
        force_kill: bool = True,
    ) -> None:
        """Stop every actor, then release the bundles they were pinned to."""
        handles = self.all_handles
        try:
            shutdown_environments(
                {
                    f"nemo_gym[{shard}][{replica}]": handle
                    for shard, replicas in self.handles.items()
                    for replica, handle in enumerate(replicas)
                },
                timeout=timeout,
            )
        except Exception as error:
            print(f"Failed to shut down NeMo-Gym actors: {error}")
        if force_kill:
            for handle in handles:
                try:
                    ray.kill(handle)
                except Exception as error:
                    print(f"Failed to kill NeMo-Gym actor after shutdown: {error}")
        if self.placement_group is not None:
            try:
                remove_placement_group(self.placement_group)
            except Exception as error:
                print(f"Failed to release the NeMo-Gym placement group: {error}")
            self.placement_group = None

    async def check_health(self, timeout_s: float) -> list[str]:
        """Ask every actor of the set whether its Gym servers are alive.

        The actors are asked concurrently and each call has its own timeout. The check
        therefore takes at most ``timeout_s`` however many actors stay silent, and an
        actor that fails or stays silent does not keep the others from being asked.

        Args:
            timeout_s: Seconds each actor has to answer.

        Returns:
            One message per actor that raised or did not answer in time, in the order of
            ``all_handles``. Each message names the actor by its instance label. The
            list is empty when every actor answered without raising.
        """

        async def check_actor(actor: Any) -> str | None:
            """Return the problem found on one actor, or None when it is healthy."""
            label = self.instance_label(actor)
            try:
                await asyncio.wait_for(actor.health_check.remote(), timeout=timeout_s)
            except asyncio.TimeoutError:
                return (
                    f"environment 'nemo_gym' instance {label!r} did not answer its "
                    f"health check within {timeout_s}s"
                )
            except Exception as error:
                reason = str(error)
                if isinstance(error, RayTaskError) and isinstance(
                    error.cause, BaseException
                ):
                    # Ray's text is the remote traceback, and Gym's poll() error ends
                    # with up to 64 KiB of the dead server's output. Keep one line.
                    reason = str(error.cause).partition("\n")[0]
                return (
                    f"environment 'nemo_gym' instance {label!r} reported unhealthy: "
                    f"{reason}"
                )
            return None

        results = await asyncio.gather(
            *(check_actor(actor) for actor in self.all_handles)
        )
        return [problem for problem in results if problem is not None]


def _shard_instances(plan: ShardPlan) -> List[tuple[ShardSpec, int]]:
    """Expand shards into one (shard, replica_index) entry per actor."""
    return [
        (shard, replica) for shard in plan.shards for replica in range(shard.replicas)
    ]


def as_nemo_gym_shard_set(environment: Any) -> NemoGymShardSet:
    """Read the NeMo-Gym entry of ``task_to_env`` as a shard set either way.

    Call sites that predate sharding put a bare actor handle there. Rather than
    make every one of them build a set first, treat a lone handle as the
    one-shard, one-replica case it already is, so the routing path is identical
    whether or not the job is sharded.
    """
    if isinstance(environment, NemoGymShardSet):
        return environment
    return NemoGymShardSet(handles={DEFAULT_SHARD_NAME: [environment]})


def report_looping_assessment_stats(
    task_to_env: Mapping[str, EnvironmentInterface],
) -> None:
    """Log worker diagnostics independently of the training step's rollout cohort."""
    environment = task_to_env.get("nemo_gym")
    if isinstance(environment, NemoGymShardSet):
        actors = [
            actor
            for shard_name, replicas in environment.handles.items()
            if shard_name in environment.looping_shards
            for actor in replicas
        ]
    elif isinstance(environment, ray.actor.ActorHandle):
        actors = [environment]
    else:
        return
    if not actors:
        return

    try:
        snapshots = [actor.drain_looping_assessment_stats.remote() for actor in actors]
        # Ray resolves the snapshot refs on a Gym actor, which owns the optional dependency.
        report = ray.get(
            actors[0].merge_looping_assessment_stats.remote(*snapshots), timeout=5.0
        )
    except RayError:
        logger.warning(
            "Could not collect Gym looping assessment diagnostics.",
            exc_info=True,
        )
        return
    if report is None:
        return
    metrics, summary = report
    print(summary, flush=True)
    print(
        f"Looping assessment diagnostics: {json.dumps(metrics, sort_keys=True)}",
        flush=True,
    )


def build_nemo_gym_actors(
    env_configs: dict[str, Any],
    *,
    base_urls: list[str],
    model_name: str,
    tokenizer: PreTrainedTokenizerBase,
    enable_router_replay: bool,
    use_fastokens: bool,
    turn_checkpointing_enabled: bool,
    generation_prefix_cuts_enabled: bool = False,
    token_capture: Optional[dict[str, Any]] = None,
    policy_api_key: Optional[str] = None,
    looping_workload: GymLoopingWorkload | None = None,
    pg_ready_timeout: float = DEFAULT_SHARD_PG_READY_TIMEOUT_SECONDS,
    spinup_timeout: float = DEFAULT_SHARD_SPINUP_TIMEOUT_SECONDS,
    checkpoint_state_root: Optional[str] = None,
) -> NemoGymShardSet:
    """Create and spin up every NeMo-Gym actor this job needs.

    Without ``shards`` this makes exactly one actor, scheduled as before. With
    ``shards`` it makes one actor per replica, each pinned by a STRICT_SPREAD
    placement group to a distinct node, each holding its own complete Gym
    stack. Actors are spun up concurrently, so the wall-clock cost is roughly
    the slowest shard rather than the sum.

    Args:
        tokenizer: Installed on every actor once it is up, rather than passed
            per rollout call. See ``NemoGym.set_tokenizer`` for why.
        turn_checkpointing_enabled: Install and discover one Gym v2 checkpoint
            coordinator per actor without triggering checkpoint saves.
        generation_prefix_cuts_enabled: Let Gym cut active model calls at a
            checkpoint so a restore resumes them from their decoded prefix.
            Requires ``turn_checkpointing_enabled``.
        checkpoint_state_root: An absolute directory that belongs to this run
            and its restarts. With ``turn_checkpointing_enabled``, each actor's
            Gym servers record under it the external state their checkpoints
            keep, such as sandbox snapshots, which Gym servers that checkpoint
            sandboxes require.

    Returns:
        A :class:`NemoGymShardSet` whose actors are all running and validated.

    Raises:
        ShardSetupError: The bundles could not be placed, a shard failed to
            start, or the shards' entries did not pass the startup checks. Any
            actors already created are torn down first.
    """
    nemo_gym_dict = dict(env_configs["nemo_gym"])
    plan = parse_shard_plan(nemo_gym_dict)
    mask_sample_rule_fields = _mask_sample_rule_fields(env_configs)
    # Checked before any actor starts; servers are matched to agents after.
    multi_harness = parse_multi_harness(nemo_gym_dict.get(MULTI_HARNESS_CONFIG_KEY))

    if plan is None:
        return _build_single_gym_actor(
            nemo_gym_dict,
            base_urls=base_urls,
            model_name=model_name,
            tokenizer=tokenizer,
            enable_router_replay=enable_router_replay,
            use_fastokens=use_fastokens,
            turn_checkpointing_enabled=turn_checkpointing_enabled,
            generation_prefix_cuts_enabled=generation_prefix_cuts_enabled,
            mask_sample_rule_fields=mask_sample_rule_fields,
            token_capture=token_capture,
            policy_api_key=policy_api_key,
            looping_workload=looping_workload,
            multi_harness=multi_harness,
            checkpoint_state_root=checkpoint_state_root,
        )

    return _build_sharded_gym_actors(
        nemo_gym_dict,
        plan,
        base_urls=base_urls,
        model_name=model_name,
        tokenizer=tokenizer,
        enable_router_replay=enable_router_replay,
        use_fastokens=use_fastokens,
        turn_checkpointing_enabled=turn_checkpointing_enabled,
        generation_prefix_cuts_enabled=generation_prefix_cuts_enabled,
        mask_sample_rule_fields=mask_sample_rule_fields,
        token_capture=token_capture,
        policy_api_key=policy_api_key,
        looping_workload=looping_workload,
        pg_ready_timeout=pg_ready_timeout,
        spinup_timeout=spinup_timeout,
        multi_harness=multi_harness,
        checkpoint_state_root=checkpoint_state_root,
    )


def _build_single_gym_actor(
    nemo_gym_dict: dict[str, Any],
    *,
    base_urls: list[str],
    model_name: str,
    tokenizer: PreTrainedTokenizerBase,
    enable_router_replay: bool,
    use_fastokens: bool,
    turn_checkpointing_enabled: bool,
    generation_prefix_cuts_enabled: bool,
    mask_sample_rule_fields: tuple[str, ...],
    token_capture: Optional[dict[str, Any]],
    policy_api_key: Optional[str] = None,
    looping_workload: GymLoopingWorkload | None = None,
    multi_harness: MultiHarnessConfig | None = None,
    checkpoint_state_root: Optional[str] = None,
) -> NemoGymShardSet:
    """Start one actor and read its resolved taskset routes."""
    actor_config = _build_gym_actor_config(
        nemo_gym_dict,
        base_urls=base_urls,
        model_name=model_name,
        enable_router_replay=enable_router_replay,
        use_fastokens=use_fastokens,
        checkpoint_instance=GymCheckpointInstance(
            shard_name=DEFAULT_SHARD_NAME,
            replica_index=0,
        ),
        turn_checkpointing_enabled=turn_checkpointing_enabled,
        generation_prefix_cuts_enabled=generation_prefix_cuts_enabled,
        mask_sample_rule_fields=mask_sample_rule_fields,
        token_capture=token_capture,
        policy_api_key=policy_api_key,
        checkpoint_state_root=checkpoint_state_root,
    )

    actor_options: dict[str, Any] = {
        "runtime_env": make_actor_runtime_env(NEMO_GYM_ACTOR_FQN)
    }
    if nemo_gym_dict.get("num_gpu_nodes", 0):
        actor_options["scheduling_strategy"] = NodeAffinitySchedulingStrategy(
            node_id=ray.get_runtime_context().get_node_id(),
            soft=True,
        )

    if looping_workload is not None:
        actor_config["looping_workload"] = looping_workload
    actor = NemoGym.options(**actor_options).remote(actor_config)
    shard_set = NemoGymShardSet(
        handles={DEFAULT_SHARD_NAME: [actor]},
        looping_shards={DEFAULT_SHARD_NAME}
        if actor_config.get("assess_looping")
        else set(),
    )
    try:
        ray.get(actor._spinup.remote())
        _, routes = ray.get(
            [
                actor.set_tokenizer.remote(tokenizer),
                actor.list_environment_server_routes.remote(),
            ]
        )
        if turn_checkpointing_enabled:
            ray.get(actor.initialize_checkpoint_adapter.remote())
        if routes or multi_harness is not None:
            entries_by_shard = {
                DEFAULT_SHARD_NAME: ray.get(actor.list_entries.remote())
            }
            if routes:
                shard_set.environment_server_routes = build_environment_server_routes(
                    {DEFAULT_SHARD_NAME: routes}, entries_by_shard
                )
            if multi_harness is not None:
                shard_set.multi_harness = _install_multi_harness_routes(
                    shard_set, multi_harness, entries_by_shard, routes
                )
    except BaseException:
        shard_set.shutdown(
            timeout=NEMO_GYM_GRACEFUL_SHUTDOWN_TIMEOUT_S,
            force_kill=True,
        )
        raise
    return shard_set


def _build_sharded_gym_actors(
    nemo_gym_dict: dict[str, Any],
    plan: ShardPlan,
    *,
    base_urls: list[str],
    model_name: str,
    tokenizer: PreTrainedTokenizerBase,
    enable_router_replay: bool,
    use_fastokens: bool,
    turn_checkpointing_enabled: bool,
    generation_prefix_cuts_enabled: bool,
    mask_sample_rule_fields: tuple[str, ...],
    token_capture: Optional[dict[str, Any]],
    policy_api_key: Optional[str] = None,
    looping_workload: GymLoopingWorkload | None = None,
    pg_ready_timeout: float,
    spinup_timeout: float,
    multi_harness: MultiHarnessConfig | None = None,
    checkpoint_state_root: Optional[str] = None,
) -> NemoGymShardSet:
    instances = _shard_instances(plan)

    # num_gpu_nodes normally pins the single actor to the driver node. Under
    # sharding that is the opposite of what we want, so the placement group
    # wins; num_gpu_nodes keeps its other job of sizing the allocation.
    if nemo_gym_dict.get("num_gpu_nodes", 0):
        print(
            "env.nemo_gym.shards is set, so the num_gpu_nodes affinity hint is "
            f"superseded by {plan.placement_strategy} placement across "
            f"{len(instances)} bundles."
        )
    if plan.placement_strategy != DEFAULT_PLACEMENT_STRATEGY:
        print(
            f"env.nemo_gym.placement_strategy is {plan.placement_strategy}, not "
            f"{DEFAULT_PLACEMENT_STRATEGY}, so shards may share a node and the "
            f"per-node capacity isolation sharding exists for does not hold."
        )
    base_gym_dict = {
        key: value
        for key, value in nemo_gym_dict.items()
        if key not in SHARDING_CONFIG_KEYS
    }
    # One merge per shard; replicas are identical stamps of it apart from the
    # log directory, so they must not re-run the merge.
    merged_by_shard = {
        shard.name: apply_shard_overlay(base_gym_dict, plan, shard)
        for shard in plan.shards
    }
    forest = token_capture.get("forest") if token_capture is not None else None
    if (
        forest is not None
        and forest["enabled"]
        and forest["invalidate_rewritten_history"]
    ):
        for shard_name, merged in merged_by_shard.items():
            validate_rewritten_history_compaction(
                merged, config_path=f"env.nemo_gym.shards[{shard_name!r}]"
            )
    # The driver resolves one set of multi-harness routes for all shards, so a
    # shard's override of the block would be ignored. Refuse it instead.
    for shard_name, merged in merged_by_shard.items():
        if parse_multi_harness(merged.get(MULTI_HARNESS_CONFIG_KEY)) != multi_harness:
            raise ShardConfigError(
                f"Shard {shard_name!r} overrides env.nemo_gym.multi_harness; every "
                "shard must use the shared block."
            )

    # This may create a temporary all-node placement group while materializing
    # the actor venv. Finish it before the shard group reserves those CPUs.
    actor_runtime_env = make_actor_runtime_env(NEMO_GYM_ACTOR_FQN)

    pg = placement_group(
        bundles=[
            {
                "CPU": float(
                    shard.actor_cpus
                    if shard.actor_cpus is not None
                    else DEFAULT_SHARD_CPUS
                )
            }
            for shard, _ in instances
        ],
        strategy=plan.placement_strategy,
    )
    try:
        ray.get(pg.ready(), timeout=pg_ready_timeout)
    except BaseException as error:
        remove_placement_group(pg)
        raise ShardSetupError(
            f"Could not place {len(instances)} NeMo-Gym shard instances with "
            f"strategy {plan.placement_strategy} within {pg_ready_timeout}s. "
            f"Every instance needs the requested CPUs free, and "
            f"{DEFAULT_PLACEMENT_STRATEGY} needs them on distinct nodes; the "
            f"allocation may be too small or its nodes too busy."
        ) from error

    shard_set = NemoGymShardSet(handles={}, placement_group=pg)
    try:
        for bundle_index, (shard, replica) in enumerate(instances):
            instance_gym_dict = apply_shard_log_dir(
                merged_by_shard[shard.name],
                shard.name,
                replica_index=replica if shard.replicas > 1 else None,
            )
            actor_config = _build_gym_actor_config(
                instance_gym_dict,
                base_urls=base_urls,
                model_name=model_name,
                enable_router_replay=enable_router_replay,
                use_fastokens=use_fastokens,
                checkpoint_instance=GymCheckpointInstance(
                    shard_name=shard.name,
                    replica_index=replica,
                ),
                turn_checkpointing_enabled=turn_checkpointing_enabled,
                generation_prefix_cuts_enabled=generation_prefix_cuts_enabled,
                mask_sample_rule_fields=mask_sample_rule_fields,
                checkpoint_state_root=checkpoint_state_root,
                token_capture=token_capture,
                policy_api_key=policy_api_key,
            )
            if looping_workload is not None:
                actor_config["looping_workload"] = replace(
                    looping_workload,
                    replicas=shard.replicas,
                    assessment_cpus=(
                        shard.actor_cpus
                        if shard.actor_cpus is not None
                        else DEFAULT_SHARD_CPUS
                    ),
                )
            actor = NemoGym.options(
                runtime_env=actor_runtime_env,
                scheduling_strategy=PlacementGroupSchedulingStrategy(
                    placement_group=pg,
                    placement_group_bundle_index=bundle_index,
                ),
            ).remote(actor_config)
            if actor_config.get("assess_looping"):
                shard_set.looping_shards.add(shard.name)
            shard_set.handles.setdefault(shard.name, []).append(actor)

        _spinup_shards_concurrently(
            shard_set,
            spinup_timeout,
            tokenizer=tokenizer,
            turn_checkpointing_enabled=turn_checkpointing_enabled,
        )
        (
            shard_set.route_to_shard,
            shard_set.environment_server_routes,
            shard_set.multi_harness,
        ) = _discover_shard_routes(shard_set, plan, multi_harness)
    except BaseException:
        # A ray.get timeout does not cancel the actor-side work, so a
        # half-started stack would keep running with nothing left to stop it.
        shard_set.shutdown(
            timeout=NEMO_GYM_GRACEFUL_SHUTDOWN_TIMEOUT_S,
            force_kill=True,
        )
        raise

    print(f"NeMo-Gym shard map (route -> shard): {shard_set.route_to_shard}")
    return shard_set


def _spinup_shards_concurrently(
    shard_set: NemoGymShardSet,
    spinup_timeout: float,
    *,
    tokenizer: PreTrainedTokenizerBase,
    turn_checkpointing_enabled: bool = False,
) -> None:
    """Start every shard at once, naming the shard behind any failure.

    Config faults surface inside ``_spinup`` -- a server ref pointing at an
    entry that is missing from *this* shard's slice raises Gym's
    ``ServerRefNotFoundError`` there. Gym names the entry and field but has no
    concept of a shard, so the shard name is added here.

    The tokenizer install, and with turn checkpointing each replica's
    discovery of its own Gym checkpoint deployment, are a second pass rather
    than calls queued behind each ``_spinup``. Queuing them up front would mean
    waiting on them to learn the spinup failed, which loses the message above.
    Both passes share the one startup deadline.
    """
    instance_handles = [
        (shard_name, replica, handle)
        for shard_name, replicas in shard_set.handles.items()
        for replica, handle in enumerate(replicas)
    ]
    deadline = monotonic() + spinup_timeout

    pending = [
        (shard_name, replica, handle._spinup.remote())
        for shard_name, replica, handle in instance_handles
    ]
    for shard_name, replica, reference in pending:
        try:
            ray.get(reference, timeout=max(0.0, deadline - monotonic()))
        except BaseException as error:
            # A timed-out ray.get does not cancel actor work. Let every startup
            # task briefly try to leave RunHelper.start() before teardown.
            # A permanently wedged startup must not defeat the startup timeout.
            drain_deadline = monotonic() + DEFAULT_SHARD_DRAIN_TIMEOUT_SECONDS
            for _, _, pending_reference in pending:
                try:
                    ray.get(
                        pending_reference,
                        timeout=max(0.0, drain_deadline - monotonic()),
                    )
                except Exception:
                    pass
            raise ShardSetupError(
                f"NeMo-Gym shard '{shard_name}' (replica {replica}) failed to "
                f"start. A reference to an entry that is not in this shard's "
                f"config_paths is the usual cause: {error}"
            ) from error

    # Each actor runs its calls in order, so discovery follows its own install.
    setup_calls = []
    for shard_name, replica, handle in instance_handles:
        setup_calls.append(
            (
                shard_name,
                replica,
                "did not accept the tokenizer",
                handle.set_tokenizer.remote(tokenizer),
            )
        )
        if turn_checkpointing_enabled:
            setup_calls.append(
                (
                    shard_name,
                    replica,
                    "could not discover its Gym v2 checkpoint participants",
                    handle.initialize_checkpoint_adapter.remote(),
                )
            )
    for shard_name, replica, failure, reference in setup_calls:
        remaining = max(0.0, deadline - monotonic())
        try:
            ray.get(reference, timeout=remaining)
        except BaseException as error:
            if remaining <= 0.0:
                raise ShardSetupError(
                    f"NeMo-Gym shards used the whole {spinup_timeout}s startup "
                    f"budget before every replica finished setting up. Raise "
                    f"env.nemo_gym.spinup_timeout, or bake the Gym venvs into "
                    f"the image so a cold node starts faster."
                ) from error
            raise ShardSetupError(
                f"NeMo-Gym shard '{shard_name}' (replica {replica}) {failure}: {error}"
            ) from error


def _discover_shard_routes(
    shard_set: NemoGymShardSet,
    plan: ShardPlan,
    multi_harness: MultiHarnessConfig | None = None,
) -> tuple[Dict[str, str], Dict[str, str], MultiHarnessRoutes | None]:
    """Ask one replica per shard what it spawned, then build routing metadata.

    Replicas of a shard are stamped from one merge, so they host identical
    entries and only the first needs to be asked.

    Returns:
        Routable Gym entry names to hosting shard names, taskset names to
        Environment Server entry names, and the resolved multi-harness routes
        (None without a ``multi_harness`` block), in that order.
    """
    entries_by_shard = {
        shard.name: ray.get(shard_set.handles[shard.name][0].list_entries.remote())
        for shard in plan.shards
    }
    routes_by_shard = {
        shard.name: ray.get(
            shard_set.handles[shard.name][0].list_environment_server_routes.remote()
        )
        for shard in plan.shards
    }
    environment_server_routes = build_environment_server_routes(
        routes_by_shard, entries_by_shard
    )
    route_to_shard = build_route_shard_map(
        entries_by_shard,
        plan.allowed_duplicate_entries,
        environment_server_routes=environment_server_routes,
        multi_harness_servers=multi_harness.servers if multi_harness else (),
    )
    multi_harness_routes = (
        _install_multi_harness_routes(
            shard_set, multi_harness, entries_by_shard, environment_server_routes
        )
        if multi_harness is not None
        else None
    )
    return route_to_shard, environment_server_routes, multi_harness_routes


def _install_multi_harness_routes(
    shard_set: NemoGymShardSet,
    multi_harness: MultiHarnessConfig,
    entries_by_shard: Mapping[str, Mapping[str, list[str]]],
    environment_server_routes: Mapping[str, str],
) -> MultiHarnessRoutes:
    """Match each listed server to the agent it runs and send the routes to every actor.

    A taskset is routed by ``environment_server_routes`` or by
    ``multi_harness.routes``, never both. Each listed server must run in
    exactly one shard; its replicas are fine. The shard's first actor
    describes the server from its own Gym config, so the match sees the
    servers of every shard.

    Raises:
        ShardConfigError: A taskset is in both route settings.
        ShardSetupError: A listed server is not running, or runs in several shards.
        ValueError: A taskset's servers would run or score it inconsistently.
    """
    doubly_routed = sorted(multi_harness.tasksets & set(environment_server_routes))
    if doubly_routed:
        raise ShardConfigError(
            f"Tasksets {doubly_routed} are in both environment_server_routes and "
            "env.nemo_gym.multi_harness.routes. Route each taskset with one of them."
        )
    owners = {
        server: [
            shard_name
            for shard_name, entries in entries_by_shard.items()
            if "environment_servers" in entries.get(server, [])
        ]
        for server in sorted(multi_harness.servers)
    }
    missing = sorted(server for server, shards in owners.items() if not shards)
    if missing:
        raise ShardSetupError(
            "env.nemo_gym.multi_harness.routes lists names that are not "
            f"Environment Servers any Gym actor runs: {missing}."
        )
    duplicated = {
        server: shards for server, shards in owners.items() if len(shards) > 1
    }
    if duplicated:
        raise ShardSetupError(
            "Each Environment Server in env.nemo_gym.multi_harness.routes must run "
            f"in exactly one shard; found {duplicated}."
        )
    descriptions: dict[str, EnvironmentServerInfo] = {}
    for shard_name in entries_by_shard:
        hosted = [server for server, shards in owners.items() if shards == [shard_name]]
        if hosted:
            descriptions.update(
                ray.get(
                    shard_set.handles[shard_name][
                        0
                    ].describe_environment_servers.remote(hosted)
                )
            )
    routes = resolve_multi_harness(multi_harness, descriptions)
    ray.get(
        [
            handle.set_multi_harness_routes.remote(routes)
            for handle in shard_set.all_handles
        ]
    )
    return routes


def spinup_nemo_gym_actor(
    env_configs: dict[str, Any],
    *,
    base_urls: list[str],
    model_name: str,
    tokenizer: PreTrainedTokenizerBase,
    enable_router_replay: bool,
    use_fastokens: bool,
    turn_checkpointing_enabled: bool,
    token_capture: Optional[dict[str, Any]] = None,
    policy_api_key: Optional[str] = None,
) -> Any:
    """Spin up a single NeMo-Gym actor against the given generation server URLs.

    When ``env_configs["nemo_gym"]["num_gpu_nodes"] > 0``, the actor is
    scheduled with soft NodeAffinity to the caller's Ray node so its colocated
    GPU resources land where the caller expects.

    Args:
        tokenizer: Installed on the actor once, here, rather than passed per
            rollout call. See ``NemoGym.set_tokenizer`` for why that
            distinction is the difference between a working run and a stalled
            one.
        token_capture: Dumped ``TokenCaptureConfig`` when ledger-authoritative
            token capture is enabled, else ``None``. Forwarded to
            ``build_nemo_gym_config``.
        turn_checkpointing_enabled: Install and discover Gym v2 checkpoint
            participants. This helper still returns one unsharded actor.
        policy_api_key: The bearer token the generation server requires on its
            OpenAI routes (VllmGeneration.http_server_api_key), or None when it
            checks none.

    Returns:
        The spun-up ``NemoGym`` Ray actor handle (``_spinup`` already awaited).

    Raises:
        ShardConfigError: The config is sharded. Callers that dispatch to a
            single handle cannot serve several shards; they need the router.
    """
    plan = parse_shard_plan(dict(env_configs["nemo_gym"]))
    if plan is not None:
        raise ShardConfigError(
            f"env.nemo_gym.shards defines {len(plan.shards)} shards "
            f"({', '.join(shard.name for shard in plan.shards)}), but this "
            f"entrypoint dispatches rollouts to one actor handle. Shard-aware "
            f"rollout routing is not wired up yet."
        )

    return build_nemo_gym_actors(
        env_configs,
        base_urls=base_urls,
        model_name=model_name,
        tokenizer=tokenizer,
        enable_router_replay=enable_router_replay,
        use_fastokens=use_fastokens,
        turn_checkpointing_enabled=turn_checkpointing_enabled,
        token_capture=token_capture,
        policy_api_key=policy_api_key,
    ).sole_handle()


def collect_dataset_agent_names(datasets: Mapping[str, Any]) -> dict[str, set[str]]:
    """Map each split to the route names its rows reference; needs no shard.

    A split this scan cannot resolve, such as one with taskset rows, whose
    routes only the running Gym stack knows, is left for the coverage check.
    """
    agent_names: dict[str, set[str]] = {}
    for split, dataset in datasets.items():
        try:
            agent_names[split] = _iter_dataset_agent_names(dataset)
        except ValueError:
            continue
    return agent_names


def validate_policy_failure_kinds(
    shard_set: NemoGymShardSet, kinds: Collection[str]
) -> None:
    """Fail at setup on a ``grpo.policy_failure_kinds`` name that Gym does not register.

    The driver runs without the ``nemo_gym`` extra, so one actor checks the names.
    """
    refused = ray.get(
        shard_set.all_handles[0].refused_failure_kinds.remote(sorted(kinds))
    )
    if refused:
        raise ValueError(f"grpo.policy_failure_kinds has names Gym refuses: {refused}")


def validate_dataset_agent_coverage(
    shard_set: NemoGymShardSet,
    datasets: Mapping[str, Any],
    agent_names: Optional[Mapping[str, set[str]]] = None,
) -> None:
    """Fail at setup if any row names a route no shard hosts.

    Flat rows name an ``agent_ref`` or ``task_source``. Materialized task rows
    name a ``task_id.taskset`` mapped to an Environment Server.
    Without this scan, a rare route can sit unseen for hours of training before
    its first dispatch fails.

    A sharded job checks against the route map built at setup. An unsharded
    job has one actor and no route map, so it asks that actor which entries
    its resolved Gym config spawned and keeps the routable ones: agents,
    resources servers, and selected environment servers, as the sharded route
    map does.
    Model servers are not routes.

    Args:
        shard_set: The running actors. A sharded set carries the route map
            built at setup; an unsharded set is asked for its entries here.
        datasets: Split name to dataset, for the error message. ``None`` values
            and datasets without gym rows are skipped.
        agent_names: ``collect_dataset_agent_names`` of these datasets, if
            already scanned. Splits it lacks are scanned here.

    Raises:
        ShardSetupError: A split references routes no shard hosts.
    """
    if shard_set.is_sharded:
        hosted = shard_set.hosted_routes
    else:
        # The same filter the sharded route map applies; with one shard its
        # duplicate checks are vacuous, so only the routable-type rule remains.
        entries = ray.get(shard_set.all_handles[0].list_entries.remote())
        hosted = frozenset(
            build_route_shard_map(
                {DEFAULT_SHARD_NAME: entries},
                environment_server_routes=shard_set.environment_server_routes,
                multi_harness_servers=(
                    shard_set.multi_harness.servers if shard_set.multi_harness else ()
                ),
            )
        )
    for split, dataset in datasets.items():
        if agent_names is not None and split in agent_names:
            referenced = agent_names[split]
        else:
            try:
                referenced = _iter_dataset_agent_names(
                    dataset,
                    shard_set.environment_server_routes,
                    shard_set.multi_harness,
                )
            except ValueError as error:
                raise ShardSetupError(
                    f"The {split} dataset failed NeMo-Gym validation: {error}"
                ) from error
        unhosted = sorted(referenced - hosted)
        if unhosted:
            raise ShardSetupError(
                f"The {split} dataset references routes that no shard hosts: "
                f"{unhosted}. Hosted routes: {sorted(hosted)}."
            )


def _iter_dataset_agent_names(
    dataset: Any,
    environment_server_routes: Mapping[str, str] | None = None,
    multi_harness: MultiHarnessRoutes | None = None,
) -> set[str]:
    """Collect the Gym entry names a dataset's rows reference.

    A row of a multi-harness taskset references every server its groups can be
    sent to.
    A stable source file is scanned once and its names cached; a custom or
    changed source falls back to scanning the loaded rows.
    """
    if dataset is None:
        return set()
    if isinstance(dataset, Mapping):
        return set().union(
            *(
                _iter_dataset_agent_names(
                    nested,
                    environment_server_routes,
                    multi_harness,
                )
                for nested in dataset.values()
            )
        )
    agent_name_sources = getattr(dataset, "agent_name_sources", None)
    if agent_name_sources is not None:
        source_agent_names: set[str] = set()
        for source in agent_name_sources:
            routes_cache_key = (
                tuple(sorted(environment_server_routes.items()))
                if environment_server_routes is not None
                else ()
            )
            names = _load_agent_names_from_source(
                source,
                routes_cache_key,
                multi_harness,
            )
            if names is None:
                break
            source_agent_names.update(names)
        else:
            return source_agent_names

    # AllTaskProcessedDataset wraps the raw rows; a plain sequence is also fine.
    rows = getattr(dataset, "dataset", dataset)

    names: set[str] = set()
    for row in rows:
        extra_env_info = row.get("extra_env_info") if hasattr(row, "get") else None
        if isinstance(extra_env_info, str):
            extra_env_info = json.loads(extra_env_info)
        names.update(
            _get_route_names(
                extra_env_info,
                environment_server_routes,
                multi_harness,
            )
        )
    return names


@lru_cache(maxsize=128)
def _load_agent_names_from_source(
    source: NemoGymSourceIdentity,
    environment_server_routes: tuple[tuple[str, str], ...] = (),
    multi_harness: MultiHarnessRoutes | None = None,
) -> frozenset[str] | None:
    """Read a stable Gym source once per route mapping."""
    try:
        source_stat = os.stat(source.path)
        if not source.matches(source_stat):
            return None

        names: set[str] = set()
        routes = dict(environment_server_routes)
        with open(source.path) as source_file:
            for raw_row in source_file:
                names.update(
                    _get_route_names(
                        json.loads(raw_row),
                        routes,
                        multi_harness,
                    )
                )

        source_stat_after_read = os.stat(source.path)
        if not source.matches(source_stat_after_read):
            return None
    except (OSError, json.JSONDecodeError):
        return None
    return frozenset(names)


def _get_route_names(
    row: object,
    environment_server_routes: Mapping[str, str] | None = None,
    multi_harness: MultiHarnessRoutes | None = None,
) -> tuple[str, ...]:
    """Name every Gym entry a dataset row can be dispatched to."""
    if multi_harness is not None and isinstance(row, dict) and is_nemo_gym_task(row):
        taskset = _get_materialized_taskset(row)
        if multi_harness.covers(taskset):
            return multi_harness.servers_for(taskset)
    agent_name = _get_agent_name(row, environment_server_routes)
    return () if agent_name is None else (agent_name,)


def _get_agent_name(
    row: object,
    environment_server_routes: Mapping[str, str] | None = None,
) -> str | None:
    if not isinstance(row, dict):
        return None
    if is_nemo_gym_task(row):
        return get_nemo_gym_route_name(row, environment_server_routes)
    agent_ref = row.get("agent_ref")
    if isinstance(agent_ref, dict) and agent_ref.get("name"):
        return str(agent_ref["name"])
    task_source = row.get("task_source")
    if isinstance(task_source, str) and task_source:
        return task_source
    return None
