# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Opt-in checkpoint detail spans and low-cardinality workload metrics.

Synchronous thread CPU measures execution, not time waiting for the GIL.
Asynchronous phases report wall time only: their event-loop thread also runs
unrelated coroutines. Nested and concurrent phases must not be summed.
"""

from __future__ import annotations

import functools
import inspect
import time
from collections import Counter
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from typing import Any, Literal, ParamSpec, TypeVar, cast, get_args

from nemo_rl.telemetry.instrumentation import is_span_group_enabled, umbrella_span
from nemo_rl.telemetry.setup import get_telemetry_handle
from nemo_rl.telemetry.span_groups import RLSpanGroup

P = ParamSpec("P")
R = TypeVar("R")
INSTANCE_ATTR = "rl.checkpoint.instance_id"
OPERATION_ATTR = "rl.checkpoint.control_operation"
_PHASE_ATTR = "rl.checkpoint.phase"
_OUTCOME_ATTR = "rl.checkpoint.outcome"
_REASON_ATTR = "rl.checkpoint.reason"

# The reasons ``PrefixRecovery._failed_ack`` tallies. Its ``reason`` parameter
# takes this type, so a new reason cannot silently be counted as ``other``.
PrefixCutFailureReason = Literal[
    "uncuttable_request",
    "observation_error",
    "missing_output_limit",
    "zero_generated_tokens",
    "incomplete_utf8_boundary",
    "routed_experts_unavailable",
    "sampler_topk_unavailable",
    "cut_error",
    "control_deadline",
    "no_capture_or_completed_state",
    "completed_not_staged",
    "completed_missing_output_limit",
    "completed_missing_finish_reason",
]
_FAILURE_REASONS: frozenset[str] = frozenset(get_args(PrefixCutFailureReason))


def checkpoint_details_enabled() -> bool:
    """Whether this process exports the explicitly selected detail group."""
    if not is_span_group_enabled(RLSpanGroup.CHECKPOINT_DETAIL):
        return False
    handle = get_telemetry_handle()
    return handle is not None and handle.is_exporting


def _record(values: Mapping[str, float], attributes: Mapping[str, str]) -> None:
    # Deferred: metrics imports this module's callers while registering owners.
    from nemo_rl.telemetry.metrics import (
        RL_METRIC_GROUP,
        ensure_metric_group_registered,
        warn_once,
    )

    try:
        handle = get_telemetry_handle()
        if handle is None or not ensure_metric_group_registered():
            return
        from nemo.lens.instruments import record_metrics

        record_metrics(handle.meter, RL_METRIC_GROUP, values, attributes=attributes)
    except Exception:
        # An instrumentation failure must not turn a durable cut into a failure.
        warn_once("checkpoint_detail", "could not record checkpoint detail metrics")


@contextmanager
def checkpoint_phase(
    phase: str,
    *,
    thread_cpu: bool = False,
    generator_step: bool = False,
    instance_id: str | None = None,
    operation: str | None = None,
) -> Iterator[None]:
    """Time one bounded phase; instance identity is trace-only."""
    if not checkpoint_details_enabled():
        yield
        return
    started = time.perf_counter()
    cpu = time.thread_time() if thread_cpu else None
    outcome = "completed"
    attributes = {_PHASE_ATTR: phase}
    if operation is not None:
        attributes[OPERATION_ATTR] = operation
    span_attributes: dict[str, Any] = dict(attributes)
    if instance_id is not None:
        span_attributes[INSTANCE_ATTR] = instance_id
    completion: StopIteration | None = None
    with umbrella_span(
        RLSpanGroup.U_CHECKPOINT_DETAIL,
        f"rl.checkpoint.detail.{phase}",
        **span_attributes,
    ):
        try:
            yield
        except StopIteration as error:
            # A cut generator returning its receipt is successful work.
            if not generator_step:
                outcome = "failed"
                raise
            completion = error
        except BaseException:
            outcome = "failed"
            raise
        finally:
            values = {"checkpoint_detail_wall_seconds": time.perf_counter() - started}
            if cpu is not None:
                values["checkpoint_detail_thread_cpu_seconds"] = (
                    time.thread_time() - cpu
                )
            # Record with the phase still current, so exemplars link to this
            # operation rather than to its parent or an unrelated root.
            _record(values, {**attributes, _OUTCOME_ATTR: outcome})
    if completion is not None:
        raise completion


def checkpoint_timed(phase: str) -> Callable[[Callable[P, R]], Callable[P, R]]:
    """Time sync/async functions without timing an await as exclusive CPU work."""

    def decorate(function: Callable[P, R]) -> Callable[P, R]:
        if inspect.iscoroutinefunction(function):

            @functools.wraps(function)
            async def async_wrapper(*args: P.args, **kwargs: P.kwargs) -> Any:
                with checkpoint_phase(phase):
                    return await function(*args, **kwargs)

            return cast(Callable[P, R], async_wrapper)

        @functools.wraps(function)
        def sync_wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
            with checkpoint_phase(phase, thread_cpu=True):
                return function(*args, **kwargs)

        return sync_wrapper

    return decorate


def record_checkpoint_queue_wait(queued_at: float) -> None:
    """Observe admission-to-first-prepare latency, not a pure scheduler/GIL wait."""
    if checkpoint_details_enabled():
        _record(
            {"checkpoint_detail_wall_seconds": time.perf_counter() - queued_at},
            {_PHASE_ATTR: "prefix.queue", _OUTCOME_ATTR: "completed"},
        )


def record_prefix_batch(
    records: Sequence[Any],
    attachments: Sequence[Mapping[str, Any] | None],
    *,
    payload_bytes: int,
) -> None:
    """Record prepared delta positions, including first-chunk prompt positions.

    Payload bytes are the pipeline's existing reservation estimate, not measured
    wire traffic. Route bytes use tensor metadata only, never read tensor data.
    These are prepared/attempted rows, not durable acknowledgements.
    """
    if not checkpoint_details_enabled():
        return
    route_bytes = 0
    for attachment in attachments:
        if (
            attachment is not None
            and (routes := attachment.get("routed_experts")) is not None
        ):
            route_bytes += routes.numel() * routes.element_size()
    _record(
        {
            "checkpoint_detail_rows": len(records),
            "checkpoint_detail_delta_positions": sum(
                len(row.token_ids_delta) for row in records
            ),
            "checkpoint_detail_payload_bytes": payload_bytes,
            "checkpoint_detail_route_bytes": route_bytes,
        },
        {_PHASE_ATTR: "prefix.prepared"},
    )


def record_prefix_inventory(
    acknowledgements: Sequence[Any], failures: Mapping[str, int]
) -> None:
    """Count final call dispositions and failure reasons once per uncached receipt."""
    if not checkpoint_details_enabled():
        return
    categories = Counter(
        "durable_prefix" if ack.disposition == "durable_prefix" else "durable_failure"
        for ack in acknowledgements
    )
    for category, count in categories.items():
        _record(
            {"checkpoint_detail_calls": count},
            {
                _PHASE_ATTR: "prefix.receipt",
                _OUTCOME_ATTR: category,
            },
        )
    _record(
        {
            "checkpoint_detail_cumulative_tokens": sum(
                ack.prefix_token_count
                for ack in acknowledgements
                if ack.disposition == "durable_prefix"
            )
        },
        {_PHASE_ATTR: "prefix.receipt"},
    )
    reasons: Counter[str] = Counter()
    for reason, count in failures.items():
        reasons[reason if reason in _FAILURE_REASONS else "other"] += count
    for reason, count in reasons.items():
        _record({"checkpoint_detail_failed_calls": count}, {_REASON_ATTR: reason})
