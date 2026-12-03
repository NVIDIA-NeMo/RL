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

"""Checkpoint detail export, gating, workload semantics and failure behavior."""

import asyncio
import sys
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from nemo_rl.telemetry import checkpoint
from nemo_rl.telemetry import metrics as metrics_module
from nemo_rl.telemetry import setup as setup_mod
from nemo_rl.telemetry.span_groups import RLSpanGroup, register_span_groups


@pytest.fixture
def export(monkeypatch):
    from nemo.lens import NemoLensConfig, setup_telemetry
    from opentelemetry.sdk.metrics.export import InMemoryMetricReader
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import (
        InMemorySpanExporter,
    )

    register_span_groups()
    reader, spans = InMemoryMetricReader(), InMemorySpanExporter()
    handle = setup_telemetry(
        NemoLensConfig(
            enabled=True, span_groups="checkpoint_detail", exporter="console"
        ),
        metric_reader=reader,
        span_exporter=spans,
    )
    monkeypatch.setattr(setup_mod, "_TELEMETRY_HANDLE", handle)

    def read():
        return {
            metric.name: metric
            for resource in reader.get_metrics_data().resource_metrics
            for scope in resource.scope_metrics
            for metric in scope.metrics
        }

    return read, spans


def test_disabled_group_does_not_read_clocks_or_workload(monkeypatch):
    monkeypatch.setattr(checkpoint, "is_span_group_enabled", lambda group: False)
    clock = MagicMock(side_effect=AssertionError("disabled clock"))
    monkeypatch.setattr(checkpoint.time, "perf_counter", clock)
    monkeypatch.setattr(checkpoint.time, "thread_time", clock)
    with checkpoint.checkpoint_phase("prefix.prepare", thread_cpu=True):
        pass
    checkpoint.record_prefix_batch(
        rows=1, delta_positions=1, payload_bytes=0, route_bytes=0
    )
    checkpoint.record_prefix_inventory(None, None)
    assert not clock.mock_calls


def test_missing_handle_is_noop(monkeypatch):
    monkeypatch.setattr(checkpoint, "is_span_group_enabled", lambda group: True)
    assert not checkpoint.checkpoint_details_enabled()
    with checkpoint.checkpoint_phase("prefix.prepare"):
        pass


def test_sync_wall_cpu_and_trace_only_identity(export, monkeypatch):
    read, spans = export
    wall, cpu = iter([10.0, 13.0]), iter([1.0, 1.5])
    monkeypatch.setattr(checkpoint.time, "perf_counter", lambda: next(wall))
    monkeypatch.setattr(checkpoint.time, "thread_time", lambda: next(cpu))
    with checkpoint.checkpoint_phase(
        "prefix.prepare",
        thread_cpu=True,
        instance_id="replica-7",
    ):
        pass
    metrics = read()
    assert metrics["rl.checkpoint.detail.duration"].data.data_points[0].sum == 3.0
    assert metrics["rl.checkpoint.detail.thread_cpu"].data.data_points[0].sum == 0.5
    for metric in metrics.values():
        for point in metric.data.data_points:
            assert checkpoint.INSTANCE_ATTR not in point.attributes
            assert "checkpoint_id" not in point.attributes
    from opentelemetry import trace

    trace.get_tracer_provider().force_flush()
    span = spans.get_finished_spans()[0]
    assert span.attributes[checkpoint.INSTANCE_ATTR] == "replica-7"
    assert "rl.bucket" not in span.attributes


def test_failure_is_measured_without_changing_exception(export):
    read, _ = export
    error = ValueError("original cut failure")
    with pytest.raises(ValueError) as captured:
        with checkpoint.checkpoint_phase("prefix.encode", thread_cpu=True):
            raise error
    assert captured.value is error
    point = read()["rl.checkpoint.detail.duration"].data.data_points[0]
    assert point.attributes["rl.checkpoint.outcome"] == "failed"


def test_async_duration_omits_exclusive_cpu(export):
    read, _ = export

    @checkpoint.checkpoint_timed("gym.prepare")
    async def prepare(value):
        await asyncio.sleep(0)
        return value

    assert asyncio.run(prepare(17)) == 17
    metrics = read()
    assert metrics["rl.checkpoint.detail.duration"].data.data_points[0].count == 1
    assert "rl.checkpoint.detail.thread_cpu" not in metrics


@pytest.mark.parametrize(
    "generator_step,expected", [(True, "completed"), (False, "failed")]
)
def test_generator_return_is_not_reported_as_failed_work(
    export, generator_step, expected
):
    read, spans = export
    with pytest.raises(StopIteration) as result:
        with checkpoint.checkpoint_phase(
            "prefix.prepare", generator_step=generator_step
        ):
            raise StopIteration("receipt")
    assert result.value.value == "receipt"
    point = read()["rl.checkpoint.detail.duration"].data.data_points[0]
    assert point.attributes["rl.checkpoint.outcome"] == expected
    from opentelemetry import trace

    trace.get_tracer_provider().force_flush()
    assert (
        spans.get_finished_spans()[0].status.status_code.name != "ERROR"
    ) == generator_step


def test_sync_decorator_preserves_result_and_metadata(export):
    read, _ = export

    @checkpoint.checkpoint_timed("prefix.encode")
    def encode(value):
        """A public callable."""
        return value + 1

    assert encode(2) == 3
    assert encode.__name__ == "encode"
    assert encode.__doc__ == "A public callable."
    assert read()["rl.checkpoint.detail.thread_cpu"].data.data_points[0].count == 1


def test_prefix_batch_records_the_pipeline_counts(export):
    read, _ = export
    checkpoint.record_prefix_batch(
        rows=2, delta_positions=4, payload_bytes=1024, route_bytes=80
    )
    metrics = read()
    expected = {
        "prepared_rows": 2,
        "delta_positions": 4,
        "estimated_payload": 1024,
        "route_bytes": 80,
    }
    for name, value in expected.items():
        point = metrics[f"rl.checkpoint.detail.{name}"].data.data_points[0]
        assert point.value == value
        assert point.attributes["rl.checkpoint.phase"] == "prefix.prepared"


def test_inventory_separates_durable_calls_and_bounded_failure_reasons(export):
    read, _ = export
    checkpoint.record_prefix_inventory(
        [
            SimpleNamespace(disposition="durable_prefix", prefix_token_count=8000),
            SimpleNamespace(disposition="durable_failure", prefix_token_count=None),
        ],
        {
            "control_deadline": 1,
            "incomplete_utf8_boundary": 3,
            "unknown request-id secret": 2,
        },
    )
    metrics = read()
    assert (
        metrics["rl.checkpoint.detail.cumulative_tokens"].data.data_points[0].value
        == 8000
    )
    failures = metrics["rl.checkpoint.detail.failed_calls"].data.data_points
    assert {p.attributes["rl.checkpoint.reason"]: p.value for p in failures} == {
        "control_deadline": 1,
        "incomplete_utf8_boundary": 3,
        "other": 2,
    }


def test_queue_wait_is_wall_only(export, monkeypatch):
    read, _ = export
    monkeypatch.setattr(checkpoint.time, "perf_counter", lambda: 9.0)
    checkpoint.record_checkpoint_queue_wait(4.0)
    metrics = read()
    point = metrics["rl.checkpoint.detail.duration"].data.data_points[0]
    assert point.sum == 5.0
    assert point.attributes["rl.checkpoint.phase"] == "prefix.queue"
    assert "rl.checkpoint.detail.thread_cpu" not in metrics


def test_metrics_failure_cannot_fail_a_cut(export, monkeypatch):
    monkeypatch.setattr(
        metrics_module,
        "ensure_metric_group_registered",
        MagicMock(side_effect=RuntimeError("backend failed")),
    )
    with checkpoint.checkpoint_phase("prefix.prepare", thread_cpu=True):
        pass


def test_metrics_are_recorded_under_the_phase_context(export, monkeypatch):
    from opentelemetry import trace

    _, spans = export
    recorded = []
    monkeypatch.setattr(
        checkpoint,
        "_record",
        lambda *args: recorded.append(
            trace.get_current_span().get_span_context().span_id
        ),
    )
    with checkpoint.checkpoint_phase("prefix.prepare"):
        pass
    trace.get_tracer_provider().force_flush()
    assert recorded == [spans.get_finished_spans()[0].context.span_id]


def test_prefix_writer_shutdown_flushes_after_a_detail_metric(export, monkeypatch):
    """The writer never imports host_memory; shutdown must not import it late."""
    from nemo_rl.data_plane.prefix_writer_actor import PrefixWriterActor

    with checkpoint.checkpoint_phase("writer.backend_put", thread_cpu=True):
        pass
    monkeypatch.delitem(sys.modules, "nemo_rl.telemetry.host_memory", raising=False)

    # Skips __init__, which builds a data-plane client; shutdown needs none.
    PrefixWriterActor.__new__(PrefixWriterActor).shutdown()

    assert setup_mod.get_telemetry_handle() is None
    assert "nemo_rl.telemetry.host_memory" not in sys.modules


@pytest.mark.nemo_gym
def test_a_cut_is_one_trace_and_counts_its_workload(export):
    from opentelemetry import trace

    # Deferred: a Gym-lane helper; the default lane never runs this test.
    from tests.unit.models.generation.test_vllm_token_capture_hosting import (
        _batch_worker_fixture,
    )

    read, spans = export
    recovery, _, _, inventory = _batch_worker_fixture([2, 3])
    try:
        receipt = asyncio.run(recovery.run_cut(inventory))
        assert all(ack.disposition == "durable_prefix" for ack in receipt.prefixes)
    finally:
        recovery.shutdown()

    trace.get_tracer_provider().force_flush()
    detail = [
        span
        for span in spans.get_finished_spans()
        if span.name.startswith("rl.checkpoint.detail.prefix.")
    ]
    (cut,) = [s for s in detail if s.name == "rl.checkpoint.detail.prefix.cut"]
    assert cut.attributes[checkpoint.CHECKPOINT_ID_ATTR] == inventory.checkpoint_id
    names = {span.name.removeprefix("rl.checkpoint.detail.") for span in detail}
    assert {"prefix.prepare", "prefix.write", "prefix.settle"} <= names
    # Pipeline threads start with an empty context; each phase must reattach
    # the cut's.
    assert {span.context.trace_id for span in detail} == {cut.context.trace_id}
    assert all(span.status.status_code.name != "ERROR" for span in detail)

    metrics = read()
    durations = metrics["rl.checkpoint.detail.duration"].data.data_points
    assert not [
        point
        for point in durations
        if point.attributes.get("rl.checkpoint.outcome") == "failed"
    ]
    assert checkpoint.CHECKPOINT_ID_ATTR not in {
        key for point in durations for key in point.attributes
    }
    assert any(
        point.attributes["rl.checkpoint.phase"] == "prefix.queue" for point in durations
    )

    def total(name):
        points = metrics[f"rl.checkpoint.detail.{name}"].data.data_points
        return sum(point.value for point in points)

    assert total("prepared_rows") == 2
    calls = {
        point.attributes["rl.checkpoint.outcome"]: point.value
        for point in metrics["rl.checkpoint.detail.calls"].data.data_points
    }
    assert calls == {"durable_prefix": 2}
    assert total("cumulative_tokens") == 5


def test_exporting_run_without_the_group_emits_no_detail(monkeypatch):
    """The common production case: Lens exports the default groups only."""
    from nemo.lens import NemoLensConfig, setup_telemetry
    from opentelemetry import trace
    from opentelemetry.sdk.metrics.export import InMemoryMetricReader
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import (
        InMemorySpanExporter,
    )

    register_span_groups()
    reader, spans = InMemoryMetricReader(), InMemorySpanExporter()
    handle = setup_telemetry(
        NemoLensConfig(enabled=True, span_groups="default", exporter="console"),
        metric_reader=reader,
        span_exporter=spans,
    )
    monkeypatch.setattr(setup_mod, "_TELEMETRY_HANDLE", handle)
    assert handle.is_exporting

    assert not checkpoint.checkpoint_details_enabled()

    @checkpoint.checkpoint_timed("gym.prepare")
    async def prepare():
        return 1

    @checkpoint.checkpoint_timed("prefix.encode")
    def encode():
        return 2

    with checkpoint.checkpoint_phase(
        "control.reply", operation="prepare", instance_id="tools/0"
    ):
        assert asyncio.run(prepare()) == 1
        assert encode() == 2
    checkpoint.record_checkpoint_queue_wait(0.0)
    checkpoint.record_prefix_batch(
        rows=1, delta_positions=1, payload_bytes=8, route_bytes=0
    )
    checkpoint.record_prefix_inventory(
        [SimpleNamespace(disposition="durable_prefix", prefix_token_count=1)],
        {"cut_error": 1},
    )

    trace.get_tracer_provider().force_flush()
    assert not [
        span.name
        for span in spans.get_finished_spans()
        if span.name.startswith("rl.checkpoint.detail.")
    ]
    data = reader.get_metrics_data()
    names = {
        metric.name
        for resource in (data.resource_metrics if data else [])
        for scope in resource.scope_metrics
        for metric in scope.metrics
    }
    assert not {name for name in names if name.startswith("rl.checkpoint.detail.")}


def test_opt_in_detail_group_is_not_added_to_default():
    """span-groups.md: absent from default and per_step, included in all."""
    assert RLSpanGroup.CHECKPOINT_DETAIL not in RLSpanGroup.resolve("default")
    assert RLSpanGroup.CHECKPOINT_DETAIL not in RLSpanGroup.resolve("per_step")
    assert RLSpanGroup.CHECKPOINT_DETAIL in RLSpanGroup.resolve("all")
    assert RLSpanGroup.CHECKPOINT_DETAIL in RLSpanGroup.resolve(
        "default,checkpoint_detail"
    )
