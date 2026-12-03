# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Measure restart batch length against recent committed GRPO updates."""

import math
import statistics
from collections import Counter
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Annotated, TypeGuard

from pydantic import BaseModel, Field, NonNegativeInt, PositiveInt

from nemo_rl.data_plane.schema import GROUP_ID_TAG, ROLLOUT_METRICS

if TYPE_CHECKING:
    from nemo_rl.data_plane import KVBatchMeta


class RestartBatchGuardConfig(BaseModel, extra="forbid"):
    """Thresholds for measuring and optionally discarding early restart batches."""

    history_steps: Annotated[int, Field(ge=2)] = 8
    candidate_batches: PositiveInt = 3
    short_stddevs: Annotated[float, Field(gt=0, allow_inf_nan=False)] = 2.0
    long_stddevs: Annotated[float, Field(gt=0, allow_inf_nan=False)] = 2.0
    min_short_fraction: Annotated[float, Field(ge=0, le=1)] = 0.30
    min_long_fraction: Annotated[float, Field(ge=0, allow_inf_nan=False)] = 0.30
    discard_short: bool = False
    discard_long: bool = False
    max_discards: NonNegativeInt = 1


def rollout_histogram(meta: "KVBatchMeta", name: str) -> list[float]:
    """Collect a rollout histogram across the selected prompt groups."""
    return [
        value
        for group in meta.extra_info.get(ROLLOUT_METRICS, [])
        for value in group.get(f"{name}/histogram", [])
    ]


def _valid_length(value: object) -> TypeGuard[int | float]:
    return isinstance(value, (int, float)) and math.isfinite(value) and value >= 0


@dataclass
class CandidateLengths:
    rows: int = 0
    lengths: list[int] = field(default_factory=list)
    origins: Counter[str] = field(default_factory=Counter)
    route_lengths: dict[str, list[int]] = field(default_factory=dict)

    def add(self, meta: "KVBatchMeta", restored: dict[str, str] | None) -> None:
        tags = meta.tags or []
        row_count = len(meta.sample_ids)
        lengths = [row.get("generated_length") for row in tags]
        if tags and "is_execution_padding" in tags[0]:
            # Forest stores several training segments per logical completion. The
            # rollout histogram contains one length per owner, excluding padding.
            row_count = len(
                {
                    row["logical_rollout_id"]
                    for row in tags
                    if not row["is_execution_padding"]
                }
            )
            lengths = []
        self.rows += row_count
        if len(lengths) != row_count or any(x is None for x in lengths):
            histogram = rollout_histogram(meta, "gen_tokens_per_sample")
            if len(histogram) == row_count:
                lengths = histogram
        self.lengths.extend(int(x) for x in lengths if _valid_length(x) and int(x) == x)
        suffix = "/gen_tokens_per_sample/histogram"
        for group in meta.extra_info.get(ROLLOUT_METRICS, []):
            for name, values in group.items():
                if name.endswith(suffix):
                    self.route_lengths.setdefault(name.removesuffix(suffix), []).extend(
                        values
                    )
        if restored is not None:
            ids = {
                row[GROUP_ID_TAG] for row in tags if row.get(GROUP_ID_TAG) is not None
            }
            self.origins.update(restored.get(key, "fresh") for key in ids)

    def median(self) -> int | None:
        # Match the nearest-rank p50 of the consumed-generation-length diagnostic.
        if self.rows and len(self.lengths) == self.rows:
            return statistics.median_low(self.lengths)
        return None


@dataclass(frozen=True)
class RestartBatchDecision:
    discard: bool
    history_median: int | None
    metrics: dict[str, float]


@dataclass
class RestartBatchGuard:
    config: RestartBatchGuardConfig
    history: list[int | None]
    restarting: bool
    frozen: list[int | None] = field(init=False)
    attempts: int = 0
    discards: int = 0

    def __post_init__(self) -> None:
        self.frozen = self.history[-self.config.history_steps :]

    @property
    def in_window(self) -> bool:
        return self.restarting and self.attempts < self.config.candidate_batches

    def evaluate(self, batch: CandidateLengths, *, full: bool) -> RestartBatchDecision:
        """Score one candidate against the frozen baseline, then advance its ordinal."""
        median = batch.median()
        cfg = self.config
        window = self.in_window
        reference = self.frozen if window else self.history[-cfg.history_steps :]
        known = [value for value in reference if value is not None]
        self.attempts += int(window)
        metrics = {
            "in_restart_window": float(window),
            "candidate": float(self.attempts if window else 0),
            "rows": float(batch.rows),
            "known_lengths": float(len(batch.lengths)),
            "full_batch": float(full),
            "baseline_steps": float(len(known)),
            "short_flag": 0.0,
            "long_flag": 0.0,
            "scored": 0.0,
        }
        if median is not None:
            metrics["p50_tokens"] = float(median)
        discard = False
        if len(known) == cfg.history_steps:
            logs = [math.log1p(x) for x in known]
            center = statistics.fmean(logs)
            baseline = math.expm1(center)
            scale = statistics.stdev(logs)
            metrics.update(baseline_tokens=baseline, baseline_log_std=scale)
            if full and median is not None and baseline > 0 and scale > 0:
                score = (math.log1p(median) - center) / scale
                change = median / baseline - 1
                short = score < -cfg.short_stddevs and change <= -cfg.min_short_fraction
                long = score > cfg.long_stddevs and change >= cfg.min_long_fraction
                discard = (
                    window
                    and self.discards < cfg.max_discards
                    and ((short and cfg.discard_short) or (long and cfg.discard_long))
                )
                metrics.update(
                    scored=1.0,
                    z_score=score,
                    fractional_change=change,
                    short_flag=float(short),
                    long_flag=float(long),
                )
        self.discards += int(discard)
        metrics.update(
            discarded=float(discard), discards_this_restart=float(self.discards)
        )
        for route, lengths in batch.route_lengths.items():
            if lengths and all(map(_valid_length, lengths)):
                metrics[f"route/{route}/p50_tokens"] = statistics.median_low(lengths)
                metrics[f"route/{route}/rows"] = float(len(lengths))
        if window:
            for origin in ("restored_ready", "restored_unfinished", "fresh"):
                metrics[f"groups/{origin}"] = float(batch.origins[origin])
        return RestartBatchDecision(discard, median if full else None, metrics)

    def committed(self, median: int | None) -> None:
        self.history.append(median)
        del self.history[: -self.config.history_steps]
