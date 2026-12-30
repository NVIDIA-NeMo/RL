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
"""Controller-side ``mask_sample`` rules evaluated on the Gym ``/run`` response.

Environments can already ask GRPO to drop a sample from the loss by setting
``instance_config.mask_sample`` in their response. Many environments never
do, even when the response says the sample is not a clean policy outcome
(the verifier did not finish, the agent harness was cut off). These rules let
the RL side derive that flag from fields the response already carries, with
no environment change::

    env:
      mask_sample_rules:
        - name: eval_incomplete        # verifier timed out / errored -> reward is not a policy signal
          field: evaluation_completed
          equals: false
        - name: harness_unfinished     # agent harness hit sandbox_timeout or an exec error
          field: opencode_finished
          equals: false

A rule matches when the dotted ``field`` exists in the rollout's Gym response
and equals ``equals`` (type-strict for booleans, so ``false`` does not match
``0``). A match sets the same ``instance_config.mask_sample`` flag an
environment would, so everything downstream is unchanged: the finalizer's
``mask_sample`` column, the advantage stage's ``final_sample_mask`` and
``train/num_mask_sample_filtered``; ``grpo.masked_reward_policy`` decides
whether the row's reward still votes in its group baseline. A missing
field never matches.

Two metric families are logged under ``train/mask_rules/``:

* per group, averaged over the groups trained in the step:
  ``<name>_rate`` and ``any_rate``;
* per step, over every rollout generated since the previous step, including
  groups that are filtered or retried: ``<name>_count``, ``<name>_frac``,
  ``any_count``, ``any_frac`` and ``rollouts_seen``, plus ``<name>_reward_mean``,
  the mean reward of the rollouts the rule matched.

The rules run after the ``env.should_mask_flagged_samples`` gate: that gate
drops the environment's own (possibly too coarse) flags, while these rules
are explicit operator choices and are honored regardless. An empty list, the
default, leaves every code path exactly as before.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from dataclasses import field as dataclass_field
from typing import Any, Union

from pydantic import (
    BaseModel,
    Field,
    StrictBool,
    StrictFloat,
    StrictInt,
    StrictStr,
    TypeAdapter,
    field_validator,
    model_validator,
)

ENV_MASK_SAMPLE_RULES_KEY = "mask_sample_rules"


@dataclass
class MaskRuleStepStats:
    counts: dict[str, int] = dataclass_field(default_factory=dict)
    reward_sums: dict[str, float] = dataclass_field(default_factory=dict)
    any_count: int = 0
    rollouts_seen: int = 0


class MaskSampleRule(BaseModel, extra="forbid", frozen=True):
    """Mask a sample when ``field`` in the Gym response equals ``equals``."""

    # Dotted path into the Gym response.
    field: StrictStr
    # Strict, so ``false`` stays a bool and ``0`` an int (see ``_matches``).
    equals: Union[StrictBool, StrictInt, StrictFloat, StrictStr, None]
    # Defaults to ``field`` with "." replaced by "_".
    name: StrictStr = Field(min_length=1)

    @model_validator(mode="before")
    @classmethod
    def _default_name(cls, data: Any) -> Any:
        if (
            isinstance(data, Mapping)
            and data.get("name") is None
            and isinstance(data.get("field"), str)
        ):
            return {**data, "name": data["field"].replace(".", "_")}
        return data

    @field_validator("field")
    @classmethod
    def _check_dotted_path(cls, field: str) -> str:
        if not field.strip() or field != field.strip():
            raise ValueError("field must be a non-empty dotted path")
        return field

    @property
    def metric_key(self) -> str:
        return f"mask_rules/{self.name}_rate"


_MASK_SAMPLE_RULES_ADAPTER = TypeAdapter(tuple[MaskSampleRule, ...])


def parse_mask_sample_rules(
    env_config: Mapping[str, Any] | None,
) -> tuple[MaskSampleRule, ...]:
    """Read ``env.mask_sample_rules``; absent, ``None`` or ``[]`` means no rules."""
    raw = (env_config or {}).get(ENV_MASK_SAMPLE_RULES_KEY)
    if raw is None:
        return ()
    rules = _MASK_SAMPLE_RULES_ADAPTER.validate_python(raw)
    names = [rule.name for rule in rules]
    if len(set(names)) != len(names):
        raise ValueError(
            f"env.{ENV_MASK_SAMPLE_RULES_KEY} has duplicate rule names: {names}"
        )
    return rules


def _lookup(result: Mapping[str, Any], dotted: str) -> tuple[bool, Any]:
    """Follow a dotted path through nested mappings; (found, value)."""
    node: Any = result
    for part in dotted.split("."):
        if not isinstance(node, Mapping) or part not in node:
            return False, None
        node = node[part]
    return True, node


def _matches(value: Any, equals: Any) -> bool:
    # Type-strict for booleans: `equals: false` must not match a 0 or an empty string.
    if isinstance(value, bool) or isinstance(equals, bool):
        return isinstance(value, bool) and isinstance(equals, bool) and value == equals
    return value == equals


def matching_rules(
    full_result: Mapping[str, Any], rules: Sequence[MaskSampleRule]
) -> list[str]:
    """Names of the rules the Gym response satisfies (no mutation)."""
    matched: list[str] = []
    for rule in rules:
        found, value = _lookup(full_result, rule.field)
        if found and _matches(value, rule.equals):
            matched.append(rule.name)
    return matched


def copy_rule_fields(
    source: Mapping[str, Any], target: dict[str, Any], fields: Sequence[str]
) -> None:
    """Copy the scalar at each dotted ``field`` of ``source`` into ``target``.

    The nesting is kept, so ``matching_rules`` gives the same answer on
    ``target`` as on ``source``. A missing or non-scalar value is skipped:
    ``equals`` is a scalar, so no rule can match it.
    """
    for field in fields:
        found, value = _lookup(source, field)
        if not found or not isinstance(value, (bool, int, float, str, type(None))):
            continue
        *parents, leaf = field.split(".")
        node = target
        for part in parents:
            node = node.setdefault(part, {})
        node[leaf] = value


def aggregate_mask_rule_metrics(
    stats: MaskRuleStepStats, rules: Sequence[MaskSampleRule]
) -> dict[str, float]:
    """Step-level rule metrics, logged by the controller under ``train/``.

    ``mask_rules/rollouts_seen``, and per rule ``mask_rules/<name>_count``,
    ``mask_rules/<name>_frac`` (of rollouts seen) and ``mask_rules/<name>_reward_mean``
    (when it matched), plus ``mask_rules/any_count`` / ``mask_rules/any_frac``.
    Empty when no rules are configured or no rollout was seen.
    """
    if not rules or stats.rollouts_seen <= 0:
        return {}
    out: dict[str, float] = {"mask_rules/rollouts_seen": float(stats.rollouts_seen)}
    for rule in rules:
        count = stats.counts.get(rule.name, 0)
        out[f"mask_rules/{rule.name}_count"] = float(count)
        out[f"mask_rules/{rule.name}_frac"] = count / stats.rollouts_seen
        if count and rule.name in stats.reward_sums:
            out[f"mask_rules/{rule.name}_reward_mean"] = (
                stats.reward_sums[rule.name] / count
            )
    out["mask_rules/any_count"] = float(stats.any_count)
    out["mask_rules/any_frac"] = stats.any_count / stats.rollouts_seen
    return out


def calculate_mask_rule_metrics(
    counts: Mapping[str, int],
    rules: Sequence[MaskSampleRule],
    num_results: int,
    *,
    any_count: int = 0,
) -> dict[str, float]:
    """Per-group rule metrics attached to the group's rollout_metrics.

    ``mask_rules/<name>_rate`` for every configured rule (0.0 when unmatched) and
    ``mask_rules/any_rate`` (rows masked by at least one rule).
    """
    if not rules or num_results <= 0:
        return {}
    out: dict[str, float] = {}
    for rule in rules:
        count = counts.get(rule.name, 0)
        out[rule.metric_key] = count / num_results
    out["mask_rules/any_rate"] = any_count / num_results
    return out
