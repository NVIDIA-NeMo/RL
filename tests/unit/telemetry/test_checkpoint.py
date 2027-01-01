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

"""Checkpoint detail spans: gating, generator steps, cut traces and attributes."""

import asyncio

import pytest

from nemo_rl.telemetry import checkpoint
from nemo_rl.telemetry import setup as setup_mod
from nemo_rl.telemetry.instrumentation import umbrella_span, umbrella_trace_fn
from nemo_rl.telemetry.span_groups import RLSpanGroup, register_span_groups


def _export(monkeypatch, span_groups: str):
    from nemo.lens import NemoLensConfig, setup_telemetry
    from opentelemetry.sdk.metrics.export import InMemoryMetricReader
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import (
        InMemorySpanExporter,
    )

    register_span_groups()
    spans = InMemorySpanExporter()
    handle = setup_telemetry(
        NemoLensConfig(enabled=True, span_groups=span_groups, exporter="console"),
        metric_reader=InMemoryMetricReader(),
        span_exporter=spans,
    )
    monkeypatch.setattr(setup_mod, "_TELEMETRY_HANDLE", handle)
    return spans


def _finished(spans):
    from opentelemetry import trace

    trace.get_tracer_provider().force_flush()
    return spans.get_finished_spans()


@pytest.fixture
def export(monkeypatch):
    return _export(monkeypatch, "checkpoint_detail")


def test_missing_handle_is_noop(monkeypatch):
    monkeypatch.setattr(checkpoint, "is_span_group_enabled", lambda group: True)
    assert not checkpoint.checkpoint_details_enabled()


@pytest.mark.parametrize("error", [StopIteration("receipt"), RuntimeError("boom")])
def test_only_a_real_failure_marks_a_generator_step_failed(export, error):
    """A generator returning is the cut finishing, not a failure."""
    with pytest.raises(type(error)) as raised:
        with checkpoint.generator_step_span("rl.checkpoint.detail.prefix.prepare"):
            raise error
    assert raised.value is error
    (span,) = _finished(export)
    failed = span.status.status_code.name == "ERROR"
    assert failed is isinstance(error, RuntimeError)


def test_uncut_reasons_go_on_the_step_span(export):
    with umbrella_span(
        RLSpanGroup.U_CHECKPOINT_DETAIL, "rl.checkpoint.detail.prefix.settle"
    ):
        checkpoint.record_uncut_reasons({"control_deadline": 1, "cut_error": 2})
    with umbrella_span(
        RLSpanGroup.U_CHECKPOINT_DETAIL, "rl.checkpoint.detail.prefix.prepare"
    ):
        checkpoint.record_uncut_reasons({})
    settle, prepare = _finished(export)
    assert settle.attributes["rl.checkpoint.uncut.control_deadline"] == 1
    assert settle.attributes["rl.checkpoint.uncut.cut_error"] == 2
    assert not any(
        key.startswith(checkpoint.UNCUT_ATTR_PREFIX) for key in prepare.attributes
    )


def test_writer_seconds_go_on_the_write_span(export):
    with umbrella_span(
        RLSpanGroup.U_CHECKPOINT_DETAIL, "rl.checkpoint.detail.prefix.write"
    ):
        checkpoint.record_writer_seconds({"reconstruct": 0.5, "write": 1.0})
    (span,) = _finished(export)
    assert span.attributes["rl.checkpoint.writer.reconstruct_seconds"] == 0.5
    assert span.attributes["rl.checkpoint.writer.write_seconds"] == 1.0


@pytest.mark.nemo_gym
def test_a_cut_is_one_trace_with_its_workload_on_the_spans(export):
    # Deferred: a Gym-lane helper; the default lane never runs this test.
    from tests.unit.models.generation.test_vllm_token_capture_hosting import (
        _batch_worker_fixture,
    )

    recovery, _, _, inventory = _batch_worker_fixture([2, 3])
    try:
        receipt = asyncio.run(recovery.run_cut(inventory))
        assert all(ack.disposition == "durable_prefix" for ack in receipt.prefixes)
    finally:
        recovery.shutdown()

    detail = [
        span
        for span in _finished(export)
        if span.name.startswith("rl.checkpoint.detail.prefix.")
    ]
    by_name = {}
    for span in detail:
        by_name.setdefault(span.name.removeprefix("rl.checkpoint.detail."), []).append(
            span
        )
    (cut,) = by_name["prefix.cut"]
    assert cut.attributes[checkpoint.CHECKPOINT_ID_ATTR] == inventory.checkpoint_id
    assert {"prefix.prepare", "prefix.write", "prefix.settle"} <= by_name.keys()
    # Pipeline threads start with an empty context; each phase must reattach
    # the cut's.
    assert {span.context.trace_id for span in detail} == {cut.context.trace_id}
    assert all(span.status.status_code.name != "ERROR" for span in detail)
    # Queue time is recorded once, on the cut's first preparation.
    queued = [
        span.attributes[checkpoint.QUEUE_SECONDS_ATTR]
        for span in by_name["prefix.prepare"]
        if checkpoint.QUEUE_SECONDS_ATTR in span.attributes
    ]
    assert len(queued) == 1 and queued[0] >= 0
    writes = by_name["prefix.write"]
    assert sum(span.attributes[checkpoint.ROWS_ATTR] for span in writes) == 2
    for span in writes:
        assert span.attributes[checkpoint.DELTA_POSITIONS_ATTR] > 0
        assert span.attributes[checkpoint.ESTIMATED_PAYLOAD_BYTES_ATTR] > 0
        assert span.attributes[checkpoint.ROUTE_BYTES_ATTR] == 0


@pytest.mark.nemo_gym
def test_replies_carry_their_operation_and_instance(export):
    """With the metrics gone, these are the only way to filter replies."""
    # Deferred: Gym-lane fakes; the default lane never runs this test.
    from tests.unit.environments.gym_checkpoint_fakes import (
        FakeGymActor,
        gym_coordinator,
    )

    coordinator = gym_coordinator(FakeGymActor(), FakeGymActor())

    async def exercise() -> None:
        async with coordinator.prepared("save-1"):
            pass

    asyncio.run(exercise())

    replies = [
        span
        for span in _finished(export)
        if span.name == "rl.checkpoint.detail.control.reply"
    ]
    seen = {
        (
            span.attributes[checkpoint.OPERATION_ATTR],
            span.attributes[checkpoint.INSTANCE_ATTR],
        )
        for span in replies
    }
    assert seen == {
        (operation, instance)
        for operation in ("prepare", "renew", "resume")
        for instance in coordinator.instance_ids
    }


def test_exporting_run_without_the_group_emits_no_detail(monkeypatch):
    """The common production case: Lens exports the default groups only."""
    spans = _export(monkeypatch, "default")
    assert setup_mod.get_telemetry_handle().is_exporting
    assert not checkpoint.checkpoint_details_enabled()

    @umbrella_trace_fn(
        RLSpanGroup.U_CHECKPOINT_DETAIL, "rl.checkpoint.detail.gym.prepare"
    )
    async def prepare():
        return 1

    @umbrella_trace_fn(
        RLSpanGroup.U_CHECKPOINT_DETAIL, "rl.checkpoint.detail.writer.put"
    )
    def put():
        return 2

    with umbrella_span(
        RLSpanGroup.U_CHECKPOINT_DETAIL,
        "rl.checkpoint.detail.control.reply",
        **{checkpoint.OPERATION_ATTR: "prepare", checkpoint.INSTANCE_ATTR: "tools/0"},
    ):
        assert asyncio.run(prepare()) == 1
        assert put() == 2
        with checkpoint.generator_step_span("rl.checkpoint.detail.prefix.prepare"):
            checkpoint.record_uncut_reasons({"cut_error": 1})

    assert not [
        span.name
        for span in _finished(spans)
        if span.name.startswith("rl.checkpoint.detail.")
    ]


def test_opt_in_detail_group_is_not_added_to_default():
    """span-groups.md: absent from default and per_step, included in all."""
    assert RLSpanGroup.CHECKPOINT_DETAIL not in RLSpanGroup.resolve("default")
    assert RLSpanGroup.CHECKPOINT_DETAIL not in RLSpanGroup.resolve("per_step")
    assert RLSpanGroup.CHECKPOINT_DETAIL in RLSpanGroup.resolve("all")
    assert RLSpanGroup.CHECKPOINT_DETAIL in RLSpanGroup.resolve(
        "default,checkpoint_detail"
    )
