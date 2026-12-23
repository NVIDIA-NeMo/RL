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
"""Shared reward calculations and logging for verified capture rows.

Capture observations retain each valid row's final reward until its group is
consumed, allowing exact pooled medians, histograms and agent reward logging.
Optional full-result JSON is retained only when full-result logging is enabled.
"""

from __future__ import annotations

import json
import statistics
from collections.abc import Callable, Container, Iterable, Sequence
from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING, Any

from nemo_rl.environments.call_selection import flatten_transition_snapshots
from nemo_rl.environments.nemo_gym_task import get_nemo_gym_task_input
from nemo_rl.experience.metric_utils import calculate_single_metric
from nemo_rl.utils.length_penalty import LengthPenaltyConfig, LengthPenaltyInput

if TYPE_CHECKING:
    from nemo_rl.algorithms.grpo import RewardPenaltyConfig
    from nemo_rl.experience.rollouts import EffortLevelsConfig
    from nemo_rl.models.generation.openai_server_utils import ThinkTagIds


def has_duplicated_reasoning(output_items: list[dict[str, Any]]) -> bool:
    """Detect nonempty reasoning copied into immediately adjacent content."""
    for item1, item2 in zip(output_items, output_items[1:]):
        if item1.get("type") != "reasoning":
            continue
        summary = item1.get("summary", [])
        if not summary or "text" not in summary[0]:
            continue
        reasoning_text = summary[0]["text"].strip()
        content = item2.get("content", "")
        if isinstance(content, list) and content and "text" in content[0]:
            chat_text = content[0]["text"].strip()
        elif isinstance(content, str):
            chat_text = content.strip()
        else:
            continue
        if reasoning_text and chat_text and reasoning_text == chat_text:
            return True
    return False


def has_empty_final_answer(output_items: list[dict[str, Any]]) -> bool:
    """Detect missing supported final content, except a final function call."""
    # Skip if the last output item is a function_call — it is legit for model to
    # produce reasoning and then a function_call as the last output item in PivotRL
    if output_items and output_items[-1].get("type") == "function_call":
        return False
    final_answer_text = None
    for item in reversed(output_items):
        # Skip items without content (function_call, function_call_output, etc.)
        if "content" not in item:
            continue
        content = item["content"]
        if isinstance(content, list) and content and "text" in content[0]:
            final_answer_text = content[0]["text"].strip()
            break
        elif isinstance(content, str):
            final_answer_text = content.strip()
            break
    return final_answer_text is None or final_answer_text == ""


def effort_shaping_enabled(config: EffortLevelsConfig | None) -> bool:
    """Return whether the configured low-effort adjustment is active."""
    return config is not None and config.low_weight > 0 and bool(config.low_string)


def is_low_effort(row: dict[str, Any], config: EffortLevelsConfig) -> bool:
    """Classify the original rollout input using the standard last-user rule."""
    task_input = get_nemo_gym_task_input(row)
    prompt = next(
        (
            msg["content"]
            for msg in reversed(task_input["responses_create_params"]["input"])
            if msg.get("role") == "user" and "content" in msg
        ),
        "",
    )
    return config.low_string in prompt


def shape_effort_reward(
    reward: float, *, length: int, config: EffortLevelsConfig
) -> tuple[float, float]:
    """Return shaped reward and length term, preserving negative reward semantics."""
    length_reward = min(1.0, config.low_weight * (1.0 - length / config.low_ub))
    return (
        reward
        + reward * max(length_reward, 0.0)
        + config.low_penalty * min(length_reward, 0.0),
        length_reward,
    )


def has_unwanted_tokens(
    generations: Iterable[Container[int]], unwanted_ids: Sequence[int]
) -> bool:
    """Check full generated sequences, including their terminal tokens."""
    return any(
        token in generation for generation in generations for token in unwanted_ids
    )


def has_malformed_think_tag(
    carry: Sequence[int],
    generation: Sequence[int],
    *,
    think_tag_ids: tuple[int, int] | None,
    thinking_tags: Sequence[str],
    decode: Callable[[Sequence[int]], str],
    template_closed: bool = False,
) -> bool:
    """Check one captured turn using the tag rules from ``apply_reward_penalties``.

    With tag IDs, balanced prompt tags allow no generated tags and one unmatched
    open requires one close. Other imbalances fail. Decoding also catches tags
    spelled with ordinary tokens.

    Args:
        carry: New prompt tokens for this turn.
        generation: Tokens sampled on this turn.
        think_tag_ids: Single-token opening and closing IDs, when available.
        thinking_tags: Opening and closing strings for the decoded check.
        decode: Converts the sampled tokens to text.
        template_closed: Only capture can count a template close once for this
            length-limited turn after verifying it in the next prompt.
    """
    if think_tag_ids is not None:
        think_open, think_close = think_tag_ids
        prompt_open, prompt_close = carry.count(think_open), carry.count(think_close)
        if prompt_open == prompt_close:
            expected = (0, 0)
        elif prompt_open == prompt_close + 1:
            expected = (0, 1)
        else:
            return True
        closes = generation.count(think_close) + int(template_closed)
        if (generation.count(think_open), closes) != expected:
            return True
    text = decode(generation)
    return (
        thinking_tags[0] in text
        or text.count(thinking_tags[1]) + int(template_closed) > 1
    )


@dataclass(frozen=True)
class RewardChecks:
    """Scored-text and original-prompt checks saved with a rollout attempt."""

    duplicated_reasoning: bool
    empty_final_answer: bool
    low_effort: bool
    length_penalty: LengthPenaltyInput | None = None


@dataclass(frozen=True)
class CapturePenalty:
    """One supported penalty's configuration, counter and logging contract."""

    name: str
    flag: str
    metric: str
    enabled: Callable[[RewardPenaltyConfig], bool]
    text_match: Callable[[RewardChecks], bool] | None


CAPTURE_PENALTIES = (
    CapturePenalty(
        "duplicated_reasoning",
        "penalize_duplicated_reasoning",
        "reasoning_equal_to_final_answer_rate",
        lambda config: config.penalize_duplicated_reasoning,
        lambda checks: checks.duplicated_reasoning,
    ),
    CapturePenalty(
        "empty_final_answer",
        "penalize_empty_final_answer",
        "empty_final_answer_rate",
        lambda config: config.penalize_empty_final_answer,
        lambda checks: checks.empty_final_answer,
    ),
    CapturePenalty(
        "unwanted_token",
        "penalize_unwanted_tokens",
        "unwanted_token_rate",
        lambda config: config.penalize_unwanted_tokens,
        None,
    ),
    CapturePenalty(
        "malformed_think_tag",
        "penalize_malformed_think_tag",
        "malformed_think_tag_rate",
        lambda config: config.penalize_malformed_think_tag,
        None,
    ),
)


@dataclass(frozen=True)
class EffortRewardSettings:
    """Active effort parameters that affect saved reward interpretation."""

    low_weight: float
    low_penalty: float
    low_ub: int
    low_string: str


@dataclass(frozen=True)
class LengthRewardSettings:
    """Checkpoint projection of grpo.length_penalty.

    Mirrors how effort is stored: the reward-affecting rules only, excluding the
    logging-only ``verbose`` flag, so a logging change does not block resume.
    ``rules`` is the config's ``exclude_unset`` dump, so an omitted agent-override
    field keeps its inherited value rather than this model's default.
    """

    rules: dict[str, Any]

    @classmethod
    def from_configs(
        cls, length_penalty: LengthPenaltyConfig | None
    ) -> LengthRewardSettings | None:
        """Project live length-penalty config to its checkpoint settings."""
        if length_penalty is None:
            return None
        rules = length_penalty.model_dump(mode="json", exclude_unset=True)
        rules.pop("verbose", None)
        return cls(rules)


@dataclass(frozen=True)
class CaptureRewardSettings:
    """Semantic checkpoint identity; user-config extras are never persisted."""

    enabled_penalties: tuple[str, ...]
    unwanted_tokens: tuple[int, ...]
    effort: EffortRewardSettings | None
    # Malformed-think-tag rules, None while that penalty is off. IDs are the
    # configured ones (None = inferred from the tokenizer, which is fixed per run).
    think_tag_ids: tuple[int | None, int | None] | None
    thinking_tags: tuple[str, ...] | None
    length_penalty: LengthRewardSettings | None = None
    # token_capture.forest.penalty_scope, None unless Forest runs a token penalty.
    forest_penalty_scope: str | None = None

    @classmethod
    def from_configs(
        cls,
        penalties: RewardPenaltyConfig,
        effort: EffortLevelsConfig | None,
        thinking_tags: Sequence[str] | None,
        length_penalty: LengthPenaltyConfig | None = None,
        *,
        forest_penalty_scope: str | None = None,
    ) -> CaptureRewardSettings:
        """Build the capture reward rules saved for checkpoint compatibility.

        Args:
            penalties: Configured token and text reward penalties.
            effort: Optional low-effort shaping configuration.
            thinking_tags: Resolved tag strings for the malformed-think-tag penalty.
            length_penalty: Optional group length-adjustment configuration.
            forest_penalty_scope: Forest's penalty scope, or None without Forest.

        Returns:
            Capture reward settings to persist and compare when restoring a run.
        """
        unwanted: tuple[int, ...] = ()
        if penalties.penalize_unwanted_tokens:
            assert penalties.token_ids is not None
            assert penalties.token_ids.unwanted is not None
            unwanted = tuple(sorted(set(penalties.token_ids.unwanted)))
        think_tag_ids = None
        if penalties.penalize_malformed_think_tag:
            if not thinking_tags:
                raise ValueError(
                    "penalize_malformed_think_tag requires resolved thinking_tags"
                )
            ids = penalties.token_ids
            think_tag_ids = (
                (ids.think_open, ids.think_close) if ids is not None else (None, None)
            )
        length_settings = LengthRewardSettings.from_configs(length_penalty)
        token_checks = any(
            spec.text_match is None and spec.enabled(penalties)
            for spec in CAPTURE_PENALTIES
        )
        return cls(
            tuple(spec.flag for spec in CAPTURE_PENALTIES if spec.enabled(penalties)),
            unwanted,
            EffortRewardSettings(
                effort.low_weight, effort.low_penalty, effort.low_ub, effort.low_string
            )
            if effort is not None and effort_shaping_enabled(effort)
            else None,
            think_tag_ids,
            tuple(thinking_tags)
            if penalties.penalize_malformed_think_tag and thinking_tags
            else None,
            length_settings,
            forest_penalty_scope if token_checks else None,
        )

    def to_state(self) -> dict[str, Any]:
        """Serialize capture reward rules to their checkpoint representation.

        Returns:
            A versioned dictionary containing the saved reward settings.
        """
        penalties: dict[str, Any] = {flag: True for flag in self.enabled_penalties}
        token_ids: dict[str, Any] = {}
        if self.unwanted_tokens:
            token_ids["unwanted"] = list(self.unwanted_tokens)
        if self.think_tag_ids is not None:
            token_ids["think_open"], token_ids["think_close"] = self.think_tag_ids
        if token_ids:
            penalties["token_ids"] = token_ids
        if self.thinking_tags is not None:
            penalties["thinking_tags"] = list(self.thinking_tags)
        state: dict[str, Any] = {
            "version": 2,
            "penalties": penalties,
            "effort": asdict(self.effort) if self.effort is not None else None,
            "length_penalty": asdict(self.length_penalty)
            if self.length_penalty is not None
            else None,
        }
        if self.forest_penalty_scope is not None:
            state["forest_penalty_scope"] = self.forest_penalty_scope
        return state

    @classmethod
    def from_state(cls, value: object) -> CaptureRewardSettings:
        """Validate saved reward rules while accepting version-1 checkpoints.

        Args:
            value: A versioned capture reward-settings dictionary.

        Returns:
            Restored and validated capture reward settings.
        """
        # Config modules import this module for the shared calculations.
        from nemo_rl.algorithms.grpo import RewardPenaltyConfig
        from nemo_rl.experience.rollouts import EffortLevelsConfig

        required = {"version", "penalties", "effort"}
        if not isinstance(value, dict) or not required <= set(value) <= required | {
            "length_penalty",
            "forest_penalty_scope",
        }:
            raise ValueError("invalid capture reward_settings record")
        if type(value["version"]) is not int or value["version"] not in (1, 2):
            raise ValueError(
                f"unsupported capture reward_settings version={value['version']!r}"
            )
        penalties = RewardPenaltyConfig.model_validate(value["penalties"])
        if penalties.penalize_unwanted_tokens and (
            penalties.token_ids is None or not penalties.token_ids.unwanted
        ):
            raise ValueError(
                "reward_penalties.token_ids.unwanted must be set when "
                "reward_penalties.penalize_unwanted_tokens is true."
            )
        effort = (
            EffortLevelsConfig.model_validate(value["effort"])
            if value["effort"] is not None
            else None
        )
        # An extra field on RewardPenaltyConfig; absent unless the think-tag
        # penalty was on, where from_configs rejects its absence.
        thinking_tags = value["penalties"].get("thinking_tags")
        expected = required | ({"length_penalty"} if value["version"] == 2 else set())
        if set(value) - {"forest_penalty_scope"} != expected:
            raise ValueError("invalid capture reward_settings fields for version")
        length_penalty = None
        saved_length = value.get("length_penalty")
        if saved_length is not None:
            if (
                not isinstance(saved_length, dict)
                or set(saved_length) != {"rules"}
                or not isinstance(saved_length["rules"], dict)
            ):
                raise ValueError("invalid length penalty reward settings")
            length_penalty = LengthPenaltyConfig.model_validate(saved_length["rules"])
        # Absent when no Forest token penalty ran.
        scope = value.get("forest_penalty_scope")
        if scope not in (None, "scored_segment", "all_segments"):
            raise ValueError(f"invalid forest_penalty_scope={scope!r}")
        settings = cls.from_configs(
            penalties,
            effort,
            thinking_tags,
            length_penalty,
            forest_penalty_scope=scope,
        )
        if settings.forest_penalty_scope != scope:
            raise ValueError("forest_penalty_scope saved without a token penalty")
        return settings

    def require_compatible(self, current: CaptureRewardSettings) -> None:
        """Reject changed reward rules with actionable field names."""
        differences = []
        # Both are the reward-only projection (logging excluded), so a verbose-only
        # change compares equal and does not block resume.
        if self.length_penalty != current.length_penalty:
            differences.append("grpo.length_penalty")
        for spec in CAPTURE_PENALTIES:
            if (spec.flag in self.enabled_penalties) != (
                spec.flag in current.enabled_penalties
            ):
                differences.append(f"reward_penalties.{spec.flag}")
        if self.unwanted_tokens != current.unwanted_tokens:
            differences.append("reward_penalties.token_ids.unwanted")
        if self.think_tag_ids != current.think_tag_ids:
            differences.append("reward_penalties.token_ids.think_open/think_close")
        if self.thinking_tags != current.thinking_tags:
            differences.append("env.nemo_gym.thinking_tags")
        if self.forest_penalty_scope != current.forest_penalty_scope:
            differences.append("token_capture.forest.penalty_scope")
        if self.effort != current.effort:
            if self.effort is None or current.effort is None:
                # No enabled flag: shaping is off when the block disables it.
                differences.append("env.nemo_gym.effort_levels")
            else:
                previous = asdict(self.effort)
                for name, value in asdict(current.effort).items():
                    if value != previous[name]:
                        differences.append(f"env.nemo_gym.effort_levels.{name}")
        if differences:
            raise ValueError(
                "capture reward settings differ from the checkpoint: "
                + ", ".join(differences)
            )


@dataclass(frozen=True)
class RewardLogContext:
    """Attribution and optional full-result table data, without raw reward.

    ``agent_name`` retains its checkpoint field name and holds the metric
    namespace: the taskset for materialized tasks (``<taskset>/<agent>`` in a
    multi-harness taskset) or the resolved agent name for flat rows.
    """

    agent_name: str
    full_result_json: str | None

    def __post_init__(self) -> None:
        if not isinstance(self.agent_name, str) or not self.agent_name:
            raise ValueError("reward log agent_name must be a nonempty string")
        if self.full_result_json is not None:
            if not isinstance(self.full_result_json, str) or not isinstance(
                json.loads(self.full_result_json), dict
            ):
                raise ValueError("reward log full_result_json must encode an object")


@dataclass(frozen=True)
class FinalizedReward:
    """A valid finalized sample's reward, retained until group consumption."""

    sample_id: str
    rollout_id: str
    reward: float
    log_context: RewardLogContext | None

    def __post_init__(self) -> None:
        if not all(
            isinstance(value, str) and value
            for value in (self.sample_id, self.rollout_id)
        ):
            raise ValueError("finalized reward identifiers must be nonempty strings")
        if type(self.reward) not in (int, float):
            raise ValueError("finalized reward must be numeric")

    @classmethod
    def from_state(cls, value: object) -> FinalizedReward:
        """Validate checkpoint observations before using them for metrics."""
        if not isinstance(value, dict) or set(value) != {
            "sample_id",
            "rollout_id",
            "reward",
            "log_context",
        }:
            raise ValueError("invalid finalized reward observation")
        raw_context = value["log_context"]
        context = parse_reward_log_context(raw_context)
        return cls(value["sample_id"], value["rollout_id"], value["reward"], context)


def parse_reward_log_context(value: object) -> RewardLogContext | None:
    """Validate the optional log context stored with an unfinished attempt."""
    if value is None:
        return None
    if not isinstance(value, dict) or set(value) != {"agent_name", "full_result_json"}:
        raise ValueError("invalid reward log context")
    return RewardLogContext(value["agent_name"], value["full_result_json"])


def scored_text_checks(result: dict[str, Any]) -> tuple[bool, bool]:
    """Duplicated-reasoning and empty-final-answer checks on the scored response."""
    response = result.get("response")
    output = response.get("output", []) if isinstance(response, dict) else []
    if isinstance(response, dict) and response.get("contains_transitions"):
        output = flatten_transition_snapshots(output)
    return has_duplicated_reasoning(output), has_empty_final_answer(output)


def compute_reward_checks(
    row: dict[str, Any],
    effort_config: EffortLevelsConfig | None,
    text_checks: tuple[bool, bool],
) -> RewardChecks:
    """Combine the scored-response text checks with the prompt's effort check."""
    duplicated, empty = text_checks
    return RewardChecks(
        duplicated,
        empty,
        is_low_effort(row, effort_config)
        if effort_shaping_enabled(effort_config) and effort_config is not None
        else False,
    )


def finalize_capture_reward(
    reward: float,
    *,
    checks: RewardChecks | None,
    penalty_config: RewardPenaltyConfig | None,
    effort_config: EffortLevelsConfig | None,
    token_ids: list[int],
    link_spans: list[tuple[str, int, int]],
    cutoff_call_ids: frozenset[str] = frozenset(),
    thinking_markers: ThinkTagIds | None = None,
    decode: Callable[[Sequence[int]], str] | None = None,
    thinking_tags: Sequence[str] | None = None,
) -> tuple[float, dict[str, int], dict[str, float]]:
    """Shape, then penalize. Token IDs and spans must already be verified by Gym.

    Token-scoped penalties walk the verified (carry, generation) spans, the
    capture-path equivalent of the echo path's (user, assistant) message pairs.
    The malformed-think-tag check needs ``decode`` and the resolved
    ``thinking_tags``; the echo path's message-level ``has_malformed_thinking``
    flag has no capture source and is not consulted.
    """
    counts = {spec.name: 0 for spec in CAPTURE_PENALTIES}
    metrics: dict[str, float] = {}
    shaping = effort_shaping_enabled(effort_config)
    text_checks = penalty_config is not None and any(
        spec.text_match is not None and spec.enabled(penalty_config)
        for spec in CAPTURE_PENALTIES
    )
    if (shaping or text_checks) and checks is None:
        raise ValueError("missing_reward_checks")
    if shaping:
        assert effort_config is not None and checks is not None
        length = link_spans[-1][2]
        bucket = "low" if checks.low_effort else "high"
        metrics[f"finalize/effort/{bucket}/{length}"] = 1.0
        if checks.low_effort:
            reward, length_reward = shape_effort_reward(
                reward, length=length, config=effort_config
            )
            metrics["finalize/effort/length_reward_sum"] = length_reward
            metrics["finalize/effort/reward_sum"] = reward
    if penalty_config is not None:
        if checks is not None:
            for spec in CAPTURE_PENALTIES:
                if spec.text_match is not None:
                    counts[spec.name] = int(
                        spec.enabled(penalty_config) and spec.text_match(checks)
                    )
        counts.update(
            capture_token_penalty_counts(
                penalty_config,
                token_ids=token_ids,
                link_spans=link_spans,
                cutoff_call_ids=cutoff_call_ids,
                thinking_markers=thinking_markers,
                decode=decode,
                thinking_tags=thinking_tags,
            )
        )
    return (0.0 if any(counts.values()) else reward), counts, metrics


def capture_token_penalty_counts(
    penalty_config: RewardPenaltyConfig,
    *,
    token_ids: list[int],
    link_spans: list[tuple[str, int, int]],
    cutoff_call_ids: frozenset[str] = frozenset(),
    thinking_markers: ThinkTagIds | None = None,
    decode: Callable[[Sequence[int]], str] | None = None,
    thinking_tags: Sequence[str] | None = None,
) -> dict[str, int]:
    """Count token-level penalties over the generated spans of one captured row.

    Text penalties are rollout-scoped and read the final result instead. The
    malformed-think-tag check needs ``decode`` and the open/close ``thinking_tags``.
    """
    counts: dict[str, int] = {}
    unwanted_ids: list[int] | None = None
    if penalty_config.penalize_unwanted_tokens:
        assert penalty_config.token_ids is not None
        unwanted_ids = penalty_config.token_ids.unwanted
        assert unwanted_ids is not None
        counts["unwanted_token"] = 0
    think_tag_ids: tuple[int, int] | None = None
    if penalty_config.penalize_malformed_think_tag:
        if decode is None or thinking_tags is None or len(thinking_tags) < 2:
            raise RuntimeError(
                "penalize_malformed_think_tag needs decode and open/close "
                "thinking_tags; the finalizer was built without them"
            )
        think_ids = penalty_config.token_ids
        if (
            think_ids is not None
            and think_ids.think_open is not None
            and think_ids.think_close is not None
        ):
            think_tag_ids = (think_ids.think_open, think_ids.think_close)
        counts["malformed_think_tag"] = 0
    offset = 0
    previous_template_close = False
    for i, (call_id, carry, generated) in enumerate(link_spans):
        start = offset + carry
        end = start + generated
        generation = token_ids[start:end]
        if unwanted_ids is not None and has_unwanted_tokens(
            (generation,), unwanted_ids
        ):
            counts["unwanted_token"] = 1
        if "malformed_think_tag" in counts and not counts["malformed_think_tag"]:
            assert decode is not None and thinking_tags is not None
            # The splice puts a missing close at the start of the next verified
            # prompt. Only the tag check attributes it to the preceding generation.
            template_closed = (
                call_id in cutoff_call_ids
                and thinking_markers is not None
                and thinking_markers.turn_end is not None
                and think_tag_ids == (thinking_markers.open, thinking_markers.close)
                and generated > 0
                and i + 1 < len(link_spans)
                and link_spans[i + 1][1] >= 2
                and link_spans[i + 1][2] > 0
                and token_ids[end : end + 2]
                == [thinking_markers.close, thinking_markers.turn_end]
            )
            counts["malformed_think_tag"] = int(
                has_malformed_think_tag(
                    token_ids[offset + int(previous_template_close) : start],
                    generation,
                    think_tag_ids=think_tag_ids,
                    thinking_tags=thinking_tags,
                    decode=decode,
                    template_closed=template_closed,
                )
            )
            previous_template_close = template_closed
        offset = end
    return counts


CAPTURE_PENALTY_METRICS = {spec.name: spec.metric for spec in CAPTURE_PENALTIES}


# Per-group finalizer counts of captured calls (``<key>[/<agent>]``) and of the
# calls that started a new chain by Gym's root_reason (``<key>/<reason>[/<agent>]``).
# pool_capture_root_metrics turns them into step rates.
CAPTURE_CALL_COUNT = "finalize/capture_call_count"
CAPTURE_ROOT_COUNT = "finalize/capture_root_count"


def pool_capture_root_metrics(metrics: dict[str, list[float]]) -> dict[str, float]:
    """Pool per-group chain-start counts into rates over the step's captured calls.

    A rate divides by the captured calls of its own scope (all, or one agent's).
    Every reason seen in the step is reported for every agent with calls, as zero
    when the agent had none.
    """
    calls: dict[str, float] = {}
    roots: dict[tuple[str, str], float] = {}
    for name, values in metrics.items():
        if name == CAPTURE_CALL_COUNT or name.startswith(f"{CAPTURE_CALL_COUNT}/"):
            calls[name.removeprefix(CAPTURE_CALL_COUNT).removeprefix("/")] = sum(values)
        elif name.startswith(f"{CAPTURE_ROOT_COUNT}/"):
            reason, _, scope = name.removeprefix(f"{CAPTURE_ROOT_COUNT}/").partition(
                "/"
            )
            roots[(reason, scope)] = sum(values)
    reasons = sorted({reason for reason, _ in roots})
    result: dict[str, float] = {}
    for scope, count in calls.items():
        if not count:
            continue
        prefix = f"{scope}/" if scope else ""
        for reason in reasons:
            started = roots.get((reason, scope), 0.0)
            result[f"{prefix}capture_root_count/{reason}"] = started
            result[f"{prefix}capture_root_rate/{reason}"] = started / count
    return result


def aggregate_capture_reward_metrics(
    metrics: dict[str, list[float]],
    observations: Sequence[FinalizedReward],
) -> dict[str, Any]:
    """Pool per-group finalizer counts and per-row rewards over valid rows.

    ``metrics`` holds the per-group finalizer metrics of the consumed groups;
    ``observations`` holds one retained reward per valid row of those groups.
    Rates are computed over valid rows, never averaged across groups.
    """
    count = len(observations)
    if not count:
        return {}
    result: dict[str, Any] = {"finalize/reward_count": float(count)}
    for name, values in metrics.items():
        if name.startswith("finalize/length_penalty/") and name.endswith("_sum"):
            result[name.removeprefix("finalize/").removesuffix("_sum")] = (
                sum(values) / count
            )
    # finalize/penalty_count/*: summed over groups, then divided by valid rows.
    for category, metric in CAPTURE_PENALTY_METRICS.items():
        key = f"finalize/penalty_count/{category}"
        if key in metrics:
            result[key] = sum(metrics[key])
            result[metric] = result[key] / count
    result.update(
        calculate_single_metric(
            [row.reward for row in observations], count, "total_reward"
        )
    )
    agent_rewards: dict[str, list[float]] = {}
    for row in observations:
        if row.log_context is not None:
            agent_rewards.setdefault(row.log_context.agent_name, []).append(row.reward)
    for agent_name, values in agent_rewards.items():
        result.update(
            calculate_single_metric(values, len(values), f"{agent_name}/reward")
        )
    # finalize/truncated_count: pooled the same way into the termination rates.
    if "finalize/truncated_count" in metrics:
        truncated = sum(metrics["finalize/truncated_count"])
        result["truncation_rate"] = truncated / count
        result["natural_termination_rate"] = (count - truncated) / count
        for agent_name, values in agent_rewards.items():
            key = f"finalize/truncated_count/{agent_name}"
            if key in metrics:
                result[f"{agent_name}/truncation_rate"] = sum(metrics[key]) / len(
                    values
                )
    # finalize/effort/*: per-length row counts, expanded back to per-row lengths.
    for bucket in ("low", "high"):
        lengths = [
            int(name.rsplit("/", 1)[1])
            for name, values in metrics.items()
            if name.startswith(f"finalize/effort/{bucket}/")
            for _ in range(int(sum(values)))
        ]
        if lengths:
            result[f"mean_length_{bucket}"] = statistics.fmean(lengths)
            result[f"median_length_{bucket}"] = float(statistics.median(lengths))
            if bucket == "low":
                result["mean_length_reward_low"] = sum(
                    metrics["finalize/effort/length_reward_sum"]
                ) / len(lengths)
                result["mean_reward_low"] = sum(
                    metrics["finalize/effort/reward_sum"]
                ) / len(lengths)
    return result


def capture_reward_result_tables(
    observations: Sequence[FinalizedReward],
) -> dict[str, list[list[str]]]:
    """Build the existing agent full-result table rows using final rewards."""
    tables: dict[str, list[list[str]]] = {}
    for row in observations:
        context = row.log_context
        if context is None or context.full_result_json is None:
            continue
        result = json.loads(context.full_result_json)
        result.update(
            reward=row.reward, ng_rollout_id=row.rollout_id, sample_id=row.sample_id
        )
        tables.setdefault(f"{context.agent_name}/full_result", []).append(
            [json.dumps(result, separators=(",", ":"))]
        )
    return tables
