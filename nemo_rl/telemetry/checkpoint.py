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
from typing import Any, ParamSpec, TypeVar, cast

from nemo_rl.algorithms.metric_utils import (
    PREFIX_CUT_FAILURE_REASONS,
    PrefixCutFailureReason,
)
from nemo_rl.telemetry.instrumentation import is_span_group_enabled, umbrella_span
from nemo_rl.telemetry.metrics import (
    RL_CHECKPOINT_DETAIL_CALLS_METRIC,
    RL_CHECKPOINT_DETAIL_CUMULATIVE_TOKENS_METRIC,
    RL_CHECKPOINT_DETAIL_DELTA_POSITIONS_METRIC,
    RL_CHECKPOINT_DETAIL_DURATION_METRIC,
    RL_CHECKPOINT_DETAIL_ESTIMATED_PAYLOAD_METRIC,
    RL_CHECKPOINT_DETAIL_FAILED_CALLS_METRIC,
    RL_CHECKPOINT_DETAIL_PREPARED_ROWS_METRIC,
    RL_CHECKPOINT_DETAIL_ROUTE_BYTES_METRIC,
    RL_CHECKPOINT_DETAIL_THREAD_CPU_METRIC,
    RL_CHECKPOINT_OUTCOME_ATTR,
    RL_CHECKPOINT_PHASE_ATTR,
    RL_CHECKPOINT_REASON_ATTR,
    record_rl_metrics,
    warn_once,
)
from nemo_rl.telemetry.setup import get_telemetry_handle
from nemo_rl.telemetry.span_groups import RLSpanGroup
from nemo_rl.telemetry.vocabulary import registry_key

P = ParamSpec("P")
R = TypeVar("R")
INSTANCE_ATTR = "rl.checkpoint.instance_id"
CHECKPOINT_ID_ATTR = "rl.checkpoint.id"
OPERATION_ATTR = "rl.checkpoint.control_operation"
_DURATION_KEY = registry_key(RL_CHECKPOINT_DETAIL_DURATION_METRIC)
_THREAD_CPU_KEY = registry_key(RL_CHECKPOINT_DETAIL_THREAD_CPU_METRIC)
_PREPARED_ROWS_KEY = registry_key(RL_CHECKPOINT_DETAIL_PREPARED_ROWS_METRIC)
_DELTA_POSITIONS_KEY = registry_key(RL_CHECKPOINT_DETAIL_DELTA_POSITIONS_METRIC)
_CUMULATIVE_TOKENS_KEY = registry_key(RL_CHECKPOINT_DETAIL_CUMULATIVE_TOKENS_METRIC)
_ESTIMATED_PAYLOAD_KEY = registry_key(RL_CHECKPOINT_DETAIL_ESTIMATED_PAYLOAD_METRIC)
_ROUTE_BYTES_KEY = registry_key(RL_CHECKPOINT_DETAIL_ROUTE_BYTES_METRIC)
_CALLS_KEY = registry_key(RL_CHECKPOINT_DETAIL_CALLS_METRIC)
_FAILED_CALLS_KEY = registry_key(RL_CHECKPOINT_DETAIL_FAILED_CALLS_METRIC)

_FAILURE_REASONS: frozenset[str] = frozenset(PREFIX_CUT_FAILURE_REASONS)


def checkpoint_details_enabled() -> bool:
    """Whether this process exports the explicitly selected detail group."""
    if not is_span_group_enabled(RLSpanGroup.CHECKPOINT_DETAIL):
        return False
    handle = get_telemetry_handle()
    return handle is not None and handle.is_exporting


def _record(values: Mapping[str, float], attributes: Mapping[str, str]) -> None:
    try:
        record_rl_metrics(values, attributes)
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
    checkpoint_id: str | None = None,
    operation: str | None = None,
) -> Iterator[None]:
    """Time one bounded checkpoint phase as a span plus detail metrics.

    A no-op unless the ``checkpoint_detail`` group is enabled and exporting.

    Args:
        phase: Phase name; the span is ``rl.checkpoint.detail.<phase>`` and the
            metric points carry it as ``rl.checkpoint.phase``.
        thread_cpu: Also record ``thread_cpu`` for this thread. Only for
            synchronous phases; an event-loop thread runs other coroutines.
        generator_step: The block advances a generator, so ``StopIteration``
            (the generator returning) counts as ``completed``, not ``failed``.
        instance_id: Gym instance, set on the span only, never a metric label.
        checkpoint_id: Checkpoint the phase belongs to, set on the span only,
            never a metric label.
        operation: Control operation, recorded as
            ``rl.checkpoint.control_operation``.
    """
    if not checkpoint_details_enabled():
        yield
        return
    started = time.perf_counter()
    cpu = time.thread_time() if thread_cpu else None
    outcome = "completed"
    attributes = {RL_CHECKPOINT_PHASE_ATTR: phase}
    if operation is not None:
        attributes[OPERATION_ATTR] = operation
    span_attributes: dict[str, Any] = dict(attributes)
    if instance_id is not None:
        span_attributes[INSTANCE_ATTR] = instance_id
    if checkpoint_id is not None:
        span_attributes[CHECKPOINT_ID_ATTR] = checkpoint_id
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
            values = {_DURATION_KEY: time.perf_counter() - started}
            if cpu is not None:
                values[_THREAD_CPU_KEY] = time.thread_time() - cpu
            # Record with the phase still current, so exemplars link to this
            # operation rather than to its parent or an unrelated root.
            _record(values, {**attributes, RL_CHECKPOINT_OUTCOME_ATTR: outcome})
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
            {_DURATION_KEY: time.perf_counter() - queued_at},
            {
                RL_CHECKPOINT_PHASE_ATTR: "prefix.queue",
                RL_CHECKPOINT_OUTCOME_ATTR: "completed",
            },
        )


def record_prefix_batch(
    *, rows: int, delta_positions: int, payload_bytes: int, route_bytes: int
) -> None:
    """Record one prepared write's size, counted by the pipeline that built it.

    These are prepared/attempted rows, not durable acknowledgements.

    Args:
        rows: Rows in the write.
        delta_positions: New token positions in those rows, including
            first-chunk prompt positions.
        payload_bytes: The pipeline's payload reservation estimate, not
            measured wire traffic.
        route_bytes: Route attachment bytes, from tensor metadata only.
    """
    if not checkpoint_details_enabled():
        return
    _record(
        {
            _PREPARED_ROWS_KEY: rows,
            _DELTA_POSITIONS_KEY: delta_positions,
            _ESTIMATED_PAYLOAD_KEY: payload_bytes,
            _ROUTE_BYTES_KEY: route_bytes,
        },
        {RL_CHECKPOINT_PHASE_ATTR: "prefix.prepared"},
    )


def record_prefix_inventory(
    acknowledgements: Sequence[Any], failures: Mapping[PrefixCutFailureReason, int]
) -> None:
    """Count final call dispositions and failure reasons once per uncached receipt.

    Args:
        acknowledgements: The receipt's per-call acknowledgements; a
            ``durable_prefix`` one adds its ``prefix_token_count`` to
            ``cumulative_tokens``.
        failures: Uncut calls by reason. A reason outside
            ``PrefixCutFailureReason`` is counted as ``other``.
    """
    if not checkpoint_details_enabled():
        return
    categories = Counter(
        "durable_prefix" if ack.disposition == "durable_prefix" else "durable_failure"
        for ack in acknowledgements
    )
    for category, count in categories.items():
        _record(
            {_CALLS_KEY: count},
            {
                RL_CHECKPOINT_PHASE_ATTR: "prefix.receipt",
                RL_CHECKPOINT_OUTCOME_ATTR: category,
            },
        )
    _record(
        {
            _CUMULATIVE_TOKENS_KEY: sum(
                ack.prefix_token_count
                for ack in acknowledgements
                if ack.disposition == "durable_prefix"
            )
        },
        {RL_CHECKPOINT_PHASE_ATTR: "prefix.receipt"},
    )
    reasons: Counter[str] = Counter()
    for reason, count in failures.items():
        reasons[reason if reason in _FAILURE_REASONS else "other"] += count
    for reason, count in reasons.items():
        _record({_FAILED_CALLS_KEY: count}, {RL_CHECKPOINT_REASON_ATTR: reason})
