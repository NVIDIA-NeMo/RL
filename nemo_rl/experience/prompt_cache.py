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


"""Full-group revisit decisions and reward estimates for repeated dataset prompts."""

from __future__ import annotations

import math
import random
from collections.abc import Sequence
from dataclasses import astuple, dataclass, field, replace
from typing import Annotated, Any, Self

from pydantic import BaseModel, Field, PositiveInt, model_validator

Probability = Annotated[float, Field(ge=0, le=1, allow_inf_nan=False)]
PromptKey = tuple[str | None, int]


class PromptCacheConfig(BaseModel, extra="forbid"):
    """Piecewise-linear probability of generating another complete group."""

    namespace: str = "default"
    min_observed_groups: PositiveInt = 1
    probability_curve: tuple[tuple[Probability, Probability], ...] = (
        (0.0, 1.0),
        (0.8125, 1.0),
        (0.875, 0.25),
        (1.0, 0.05),
    )

    @model_validator(mode="after")
    def _validate_curve(self) -> Self:
        points = self.probability_curve
        if not points or points[0][0] != 0 or points[-1][0] != 1:
            raise ValueError("probability_curve must cover pass rates from 0 to 1")
        if any(a[0] >= b[0] for a, b in zip(points, points[1:])):
            raise ValueError("probability_curve pass rates must be strictly increasing")
        return self

    def rerun_probability(self, pass_rate: float) -> float:
        points = self.probability_curve
        for (x0, p0), (x1, p1) in zip(points, points[1:]):
            if pass_rate == x1:
                return p1
            if pass_rate < x1:
                return p0 + (p1 - p0) * (pass_rate - x0) / (x1 - x0)
        return points[-1][1]


@dataclass(frozen=True)
class Observation:
    groups: int
    policy_version: int
    pass_rate: float
    reward: float
    length: float


@dataclass
class VisitTotals:
    fresh: int = 0
    cached: int = 0
    fresh_reward: float = 0.0
    cached_reward: float = 0.0
    fresh_length: float = 0.0
    cached_length: float = 0.0

    def record(self, observation: Observation, *, cached: bool) -> None:
        if cached:
            self.cached += 1
            self.cached_reward += observation.reward
            self.cached_length += observation.length
        else:
            self.fresh += 1
            self.fresh_reward += observation.reward
            self.fresh_length += observation.length

    def metrics(self) -> dict[str, float]:
        n = self.fresh + self.cached
        result: dict[str, float] = {
            "fresh_groups": self.fresh,
            "cached_groups": self.cached,
        }
        if n:
            result.update(
                cache_hit_fraction=self.cached / n,
                estimated_reward=(self.fresh_reward + self.cached_reward) / n,
                estimated_length=(self.fresh_length + self.cached_length) / n,
            )
        if self.fresh:
            result["fresh_reward"] = self.fresh_reward / self.fresh
        return result


@dataclass
class PromptCache:
    config: PromptCacheConfig
    rng: random.Random
    history: dict[PromptKey, Observation] = field(default_factory=dict)
    window: VisitTotals = field(default_factory=VisitTotals)
    total: VisitTotals = field(default_factory=VisitTotals)

    # A tracked, filtered group stays replayable until the controller releases its
    # ledger entry. A checkpoint in that interval must omit its observation.
    _pending_filtered: dict[str, tuple[PromptKey, Observation]] = field(
        default_factory=dict
    )

    # Used to recognize complete passes with no possible generation on unbounded loaders.
    deterministic_hits: int = 0

    def __post_init__(self) -> None:
        self._initial_rng_state = self.rng.getstate()

    def should_generate(self, key: PromptKey) -> bool:
        prior = self.history.get(key)
        if prior is None or prior.groups < self.config.min_observed_groups:
            return True
        probability = self.config.rerun_probability(prior.pass_rate)
        if probability == 1 or (probability > 0 and self.rng.random() < probability):
            return True
        if probability == 0:
            self.deterministic_hits += 1
        self.window.record(prior, cached=True)
        self.total.record(prior, cached=True)
        return False

    def observe(
        self,
        key: PromptKey,
        *,
        version: int,
        expected: int,
        raw: Sequence[float],
        rewards: Sequence[float],
        mean_length: float | None,
        masked: bool,
        pending_filtered_group: str | None = None,
    ) -> None:
        """Learn only from complete, unmasked groups with binary original grades."""
        if (
            masked
            or expected == 0
            or len(raw) != expected
            or len(rewards) != expected
            or any(r not in (0, 1) for r in raw)
            or not all(map(math.isfinite, rewards))
            or mean_length is None
            or not math.isfinite(mean_length)
            or mean_length < 0
        ):
            return
        observation = Observation(
            1, version, sum(raw) / expected, sum(rewards) / expected, mean_length
        )
        if pending_filtered_group is None:
            self._record_fresh(key, observation)
        else:
            self._pending_filtered[pending_filtered_group] = (key, observation)

    def commit_filtered(self, group_id: str) -> None:
        pending = self._pending_filtered.pop(group_id, None)
        if pending is not None:
            self._record_fresh(*pending)

    def _record_fresh(self, key: PromptKey, observation: Observation) -> None:
        self.window.record(observation, cached=False)
        self.total.record(observation, cached=False)
        previous = self.history.get(key)
        if previous is not None:
            # An older rollout can finish after a revisit under newer weights.
            latest = (
                previous
                if previous.policy_version > observation.policy_version
                else observation
            )
            observation = replace(latest, groups=previous.groups + 1)
        self.history[key] = observation

    def log_window(self) -> dict[str, float]:
        metrics = self.window.metrics()
        metrics.update({f"running_{k}": v for k, v in self.total.metrics().items()})
        self.window = VisitTotals()
        return {f"prompt_cache/{k}": v for k, v in metrics.items()}

    def state_dict(self) -> dict[str, Any]:
        return {
            "namespace": self.config.namespace,
            "history": {key: astuple(obs) for key, obs in self.history.items()},
            "rng": self.rng.getstate(),
            "window": astuple(self.window),
            "total": astuple(self.total),
        }

    def load_state_dict(self, state: dict[str, Any] | None) -> None:
        self._pending_filtered.clear()
        self.deterministic_hits = 0
        if state is None or state["namespace"] != self.config.namespace:
            self.history.clear()
            self.window = VisitTotals()
            self.total = VisitTotals()
            self.rng.setstate(self._initial_rng_state)
            return
        self.history = {key: Observation(*row) for key, row in state["history"].items()}
        self.rng.setstate(state["rng"])
        self.window = VisitTotals(*state["window"])
        self.total = VisitTotals(*state["total"])
