# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for the job-config capture (what reaches lens, and what must not)."""

import builtins
from types import SimpleNamespace

import pytest
from opentelemetry import trace
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import (
    SimpleSpanProcessor,
    SpanExporter,
    SpanExportResult,
)
from pydantic import BaseModel

from nemo_rl.telemetry.setup import (
    _plain_config,
    emit_job_config,
)

PREFIX = "nv.dl.job.config."

_AUTOMODEL = {"tensor_parallel_size": 1, "pipeline_parallel_size": 1}
_MEGATRON = {
    "enabled": True,
    "tensor_model_parallel_size": 4,
    "pipeline_model_parallel_size": 2,
}


def _master_config(megatron_enabled=True, **extra):
    """A MasterConfig-shaped dict carrying both backend blocks, as configs do."""
    megatron = dict(_MEGATRON, enabled=megatron_enabled)
    return {
        "policy": {
            "model_name": "org/Model-1B",
            "megatron_cfg": megatron,
            "automodel_cfg": dict(_AUTOMODEL),
        },
        "telemetry": {"enabled": True, "exporter": "console"},
        **extra,
    }


class _Recorder(SpanExporter):
    def __init__(self):
        self.spans = []

    def export(self, spans):
        self.spans.extend(spans)
        return SpanExportResult.SUCCESS

    def shutdown(self):
        pass

    def force_flush(self, timeout_millis=0):
        return True

    def events(self):
        return [event for span in self.spans for event in span.events]

    def event_attributes(self):
        events = self.events()
        assert len(events) >= 1, events
        merged = {}
        for event in events:
            merged.update(dict(event.attributes))
        return merged


@pytest.fixture
def recorder():
    """A default TracerProvider (128-attribute-per-event limit, no env override)."""
    exporter = _Recorder()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    trace.set_tracer_provider(provider)
    yield exporter
    provider.shutdown()


class TestWhatIsLeftOut:
    """Both exclusions are the reason this module exists; see its docstring."""

    def test_the_disabled_automodel_block_is_dropped(self):
        config = _plain_config(_master_config(megatron_enabled=True))
        assert "megatron_cfg" in config["policy"]
        assert "automodel_cfg" not in config["policy"]

    def test_the_disabled_megatron_block_is_dropped(self):
        """dpo.yaml ships a disabled megatron_cfg saying tp 2 beside the tp 1 it uses."""
        config = _plain_config(_master_config(megatron_enabled=False))
        assert "automodel_cfg" in config["policy"]
        assert "megatron_cfg" not in config["policy"]

    def test_a_policy_with_one_backend_is_left_alone(self):
        config = _plain_config({"policy": {"automodel_cfg": dict(_AUTOMODEL)}})
        assert config["policy"]["automodel_cfg"] == _AUTOMODEL

    def test_a_policy_that_is_not_a_mapping_is_left_alone(self):
        config = _plain_config({"policy": "org/Model-1B"})
        assert config["policy"] == "org/Model-1B"

    def test_the_telemetry_block_is_dropped(self):
        assert "telemetry" not in _plain_config(_master_config())

    def test_the_caller_s_config_is_not_mutated(self):
        """The driver goes on to run with this object; the capture only reads it."""
        original = _master_config(megatron_enabled=True)
        _plain_config(original)
        assert "automodel_cfg" in original["policy"]
        assert "telemetry" in original


class TestConfigShapes:
    def test_a_pydantic_master_config_is_dumped(self):
        class Policy(BaseModel):
            model_name: str = "org/Model-1B"

        class Master(BaseModel):
            policy: Policy = Policy()
            telemetry: dict = {"enabled": True}

        config = _plain_config(Master())
        assert config["policy"]["model_name"] == "org/Model-1B"
        assert "telemetry" not in config

    def test_a_namespace_master_config_is_read(self):
        config = _plain_config(
            SimpleNamespace(policy={"model_name": "m"}, telemetry=None)
        )
        assert config == {"policy": {"model_name": "m"}}


class TestEmission:
    def test_the_event_carries_the_enabled_backend_only(self, recorder):
        assert emit_job_config(_master_config(megatron_enabled=True)) is True

        attributes = recorder.event_attributes()
        assert attributes[f"{PREFIX}policy.model_name"] == "org/Model-1B"
        assert (
            attributes[f"{PREFIX}policy.megatron_cfg.tensor_model_parallel_size"] == 4
        )
        assert not [key for key in attributes if "automodel_cfg" in key]
        assert not [key for key in attributes if key.startswith(f"{PREFIX}telemetry")]

    def test_a_real_sized_config_is_chunked_under_the_default_sdk_limit(self, recorder):
        """A large config is split across multiple span events with no attribute loss."""
        config = _master_config(
            grpo={f"knob_{index:03d}": index for index in range(300)},
        )
        assert emit_job_config(config) is True

        events = recorder.events()
        assert len(events) == 3
        for event in events:
            attrs = dict(event.attributes)
            assert attrs["nv.dl.job.config.truncated"] is False
            assert attrs["nv.dl.job.config.dropped_count"] == 0
            assert len(attrs) <= 128

        merged = recorder.event_attributes()
        for index in range(300):
            assert merged[f"{PREFIX}grpo.knob_{index:03d}"] == index

    def test_a_broken_config_is_reported_and_does_not_raise(self, recorder, caplog):
        """Telemetry must never be the reason a training run dies."""

        class Hostile:
            def model_dump(self, **kwargs):
                raise RuntimeError("no")

        assert emit_job_config(Hostile()) is False
        assert "could not read the run config" in caplog.text

    def test_nothing_is_emitted_when_no_provider_is_installed(self):
        assert emit_job_config(_master_config()) is False

    def test_a_lens_without_the_capture_api_degrades_quietly(
        self, recorder, monkeypatch
    ):
        """The pinned lens predates this until the pin is bumped, and that is fine."""
        real_import = builtins.__import__

        def _no_capture_api(name, *args, **kwargs):
            module = real_import(name, *args, **kwargs)
            if name == "nemo.lens":
                raise ImportError("cannot import name 'emit_job_config_event'")
            return module

        monkeypatch.setattr(builtins, "__import__", _no_capture_api)

        assert emit_job_config(_master_config()) is False
        assert not recorder.spans


class TestInitTelemetryDriverWiring:
    def test_calls_emit_job_config_when_exporting(self, monkeypatch):
        from nemo_rl.telemetry import setup as setup_mod

        called = []
        fake_handle = SimpleNamespace(is_exporting=True, shutdown=lambda **kw: None)
        monkeypatch.setenv("NEMO_RL_OTEL_ENABLED", "true")
        monkeypatch.setattr("nemo.lens.setup_telemetry", lambda *a, **kw: fake_handle)
        monkeypatch.setattr(
            setup_mod, "emit_job_config", lambda cfg: called.append(cfg) or True
        )
        monkeypatch.setattr(
            "nemo_rl.telemetry.host_metrics.start_host_memory_monitoring",
            lambda *a, **kw: None,
        )

        cfg = _master_config()
        setup_mod.init_telemetry_driver(cfg, algorithm="grpo")
        assert called == [cfg]

    def test_skips_emit_job_config_when_not_exporting(self, monkeypatch):
        from nemo_rl.telemetry import setup as setup_mod

        called = []
        fake_handle = SimpleNamespace(is_exporting=False, shutdown=lambda **kw: None)
        monkeypatch.setenv("NEMO_RL_OTEL_ENABLED", "true")
        monkeypatch.setattr("nemo.lens.setup_telemetry", lambda *a, **kw: fake_handle)
        monkeypatch.setattr(
            setup_mod, "emit_job_config", lambda cfg: called.append(cfg) or True
        )

        cfg = _master_config()
        setup_mod.init_telemetry_driver(cfg, algorithm="grpo")
        assert called == []
