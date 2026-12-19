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

"""Helpers for the opt-in ``checkpoint_detail`` spans.

The spans themselves are opened with :func:`umbrella_span` and
:func:`umbrella_trace_fn`; nested and concurrent phases must not be summed.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from typing import Any

from opentelemetry import trace

from nemo_rl.telemetry.instrumentation import (
    is_span_group_enabled,
    safe_set_span_attributes,
    umbrella_span,
)
from nemo_rl.telemetry.setup import get_telemetry_handle
from nemo_rl.telemetry.span_groups import RLSpanGroup

# Span-only identities; never metric labels.
INSTANCE_ATTR = "rl.checkpoint.instance_id"
CHECKPOINT_ID_ATTR = "rl.checkpoint.id"
OPERATION_ATTR = "rl.checkpoint.control_operation"
# Prefix-cut workload, on the prefix pipeline's spans.
QUEUE_SECONDS_ATTR = "rl.checkpoint.queue_seconds"
ROWS_ATTR = "rl.checkpoint.rows"
DELTA_POSITIONS_ATTR = "rl.checkpoint.delta_positions"
ESTIMATED_PAYLOAD_BYTES_ATTR = "rl.checkpoint.estimated_payload_bytes"
ROUTE_BYTES_ATTR = "rl.checkpoint.route_bytes"
UNCUT_ATTR_PREFIX = "rl.checkpoint.uncut."
WRITER_ATTR_PREFIX = "rl.checkpoint.writer."


def checkpoint_details_enabled() -> bool:
    """Whether this process exports the explicitly selected detail group."""
    if not is_span_group_enabled(RLSpanGroup.CHECKPOINT_DETAIL):
        return False
    handle = get_telemetry_handle()
    return handle is not None and handle.is_exporting


@contextmanager
def generator_step_span(name: str, **attributes: Any) -> Iterator[Any]:
    """A detail span over one generator advance, yielding the span or ``None``.

    The generator returning (``StopIteration``) is the cut finishing, so the
    span ends normally rather than as an error.
    """
    completion: StopIteration | None = None
    with umbrella_span(RLSpanGroup.U_CHECKPOINT_DETAIL, name, **attributes) as span:
        try:
            yield span
        except StopIteration as error:
            completion = error
    if completion is not None:
        raise completion


def record_uncut_reasons(uncut: Mapping[str, int]) -> None:
    """Put a cut's uncut calls, by reason, on the step span that finished it."""
    if not uncut or not checkpoint_details_enabled():
        return
    safe_set_span_attributes(
        trace.get_current_span(),
        {f"{UNCUT_ATTR_PREFIX}{reason}": count for reason, count in uncut.items()},
    )


def record_writer_seconds(seconds: Mapping[str, float]) -> None:
    """Put the slowest prefix writer's step seconds on the current write span."""
    if not seconds or not checkpoint_details_enabled():
        return
    safe_set_span_attributes(
        trace.get_current_span(),
        {
            f"{WRITER_ATTR_PREFIX}{step}_seconds": value
            for step, value in seconds.items()
        },
    )
