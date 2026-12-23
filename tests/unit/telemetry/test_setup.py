# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for the telemetry setup module (driver init, resource attrs, digging)."""

import builtins
import logging
import os
import sys
import threading
from types import SimpleNamespace

import pytest
from nemo.lens import derive_nv_dl_run_uuid

from nemo_rl.telemetry.config import TelemetryConfig
from nemo_rl.telemetry.setup import (
    _build_resource_attributes,
    _dig,
    _otlp_endpoint_configured,
    _process_attributes,
    _training_config_attributes,
    _worker_resource_attributes,
    get_telemetry_handle,
    init_telemetry_driver,
    init_telemetry_worker,
    instrument_aiohttp_client,
    shutdown_telemetry,
    telemetry_enabled_in_env,
    traced_worker_init,
    vllm_native_tracing_requested,
)


class _FakeMasterConfig:
    def __init__(self, telemetry=None, policy=None):
        self.telemetry = telemetry
        self.policy = policy or {
            "model_name": "org/Model-1B",
            "precision": "bfloat16",
            "megatron_cfg": {
                "enabled": True,
                "tensor_model_parallel_size": 2,
                "pipeline_model_parallel_size": 1,
            },
        }


def test_dig_handles_dicts_objects_and_missing():
    assert _dig({"a": {"b": 7}}, "a", "b") == 7
    assert _dig({"a": {}}, "a", "missing") is None
    assert _dig(None, "a") is None

    class Node:
        x = {"y": 9}

    assert _dig(Node(), "x", "y") == 9


def test_build_resource_attributes():
    attrs = _build_resource_attributes(_FakeMasterConfig(), "grpo")
    assert attrs["rl.algorithm"] == "grpo"
    assert attrs["rl.model"] == "org/Model-1B"
    assert attrs["nemo.precision"] == "bfloat16"
    assert attrs["nv.dl.topology.size.tp"] == 2
    assert attrs["nv.dl.topology.size.pp"] == 1


def test_campaign_stage_is_tagged_on_driver_and_worker():
    """Both paths, because a resource is per process and neither sees the other.

    A backend collecting several stages of one model's lifecycle selects the RL
    stage on this attribute, so a process that omits it drops out of that view
    entirely -- and the driver and the workers reach lens through two separate
    builders, so tagging only one leaves half a run unselectable.
    """
    assert (
        _build_resource_attributes(_FakeMasterConfig(), "grpo")["nv.dl.campaign.stage"]
        == "RL"
    )
    assert _worker_resource_attributes(None, None)["nv.dl.campaign.stage"] == "RL"


def test_build_resource_attributes_automodel_tp_pp():
    cfg = _FakeMasterConfig(
        policy={
            "model_name": "org/Model-1B",
            "precision": "bfloat16",
            "automodel_cfg": {
                "enabled": True,
                "tensor_parallel_size": 4,
                "pipeline_parallel_size": 2,
            },
        }
    )
    attrs = _build_resource_attributes(cfg, "grpo")
    assert attrs["nv.dl.topology.size.tp"] == 4
    assert attrs["nv.dl.topology.size.pp"] == 2


def test_the_disabled_backends_settings_are_never_reported():
    """Every example config carries both backend blocks fully populated.

    ``dpo.yaml`` is the live case: a disabled ``megatron_cfg`` saying tp 2 and
    optimizer adam, beside the Automodel tp 1 and AdamW the run really uses.
    Reading whichever value is non-empty picks the disabled block, and the
    result is wrong rather than missing -- a plausible topology nobody ran.
    """
    cfg = _FakeMasterConfig(
        policy={
            "automodel_cfg": {"enabled": True, "tensor_parallel_size": 1},
            "optimizer": {"name": "torch.optim.AdamW"},
            "megatron_cfg": {
                "enabled": False,
                "tensor_model_parallel_size": 2,
                "pipeline_model_parallel_size": 4,
                "activation_checkpointing": True,
                "recompute_granularity": "full",
                "optimizer": {"optimizer": "adam"},
            },
        }
    )
    attrs = _build_resource_attributes(cfg, "dpo")
    assert attrs["nv.dl.topology.size.tp"] == 1
    assert attrs["nv.dl.training.config.optimizer"] == "torch.optim.AdamW"
    # Neither the disabled Megatron PP size nor its recompute granularity leaks in.
    assert "nv.dl.topology.size.pp" not in attrs
    assert "nv.dl.training.config.recompute_granularity" not in attrs


def test_the_data_parallel_size_is_not_reported():
    """Though lens defines ``nv.dl.topology.size.dp``.

    RL configures no dp size, so it could only come from dividing the cluster's
    GPU count by the model-parallel sizes, and that assumes the policy owns
    every GPU in the cluster. A reward model with its own resources
    (``grpo_rm_1B.yaml``), distillation teachers, expert parallelism and
    non-colocated generation each leave the policy fewer, and the division is
    too high rather than failing. No attribute beats a plausible wrong one.
    """
    cfg = _FakeMasterConfig()
    cfg.cluster = {"num_nodes": 2, "gpus_per_node": 8}
    assert "nv.dl.topology.size.dp" not in _build_resource_attributes(cfg, "grpo")


def test_parallelism_sizes_use_the_resource_scoped_spelling():
    """``nv.dl.topology.size.*``, not the ``dl.tensor_parallel.*`` family.

    Both spell the same quantity, and nothing on lens's side picks between
    them: ``normalize_resource_attributes`` runs only over the attributes lens
    derives from ``OTEL_RESOURCE_ATTRIBUTES``, while the ``resource_attributes``
    handed in from here are merged as they are, so either spelling would arrive
    intact. The convention is that the topology keys are the resource-scoped
    spelling and ``dl.*`` the span and metric one, which makes getting it right
    entirely this function's job -- hence the test.
    """
    attrs = _build_resource_attributes(_FakeMasterConfig(), "grpo")
    assert "dl.tensor_parallel.size" not in attrs
    assert "dl.pipeline_parallel.size" not in attrs
    assert attrs["nv.dl.topology.size.tp"] == 2


def test_training_target_drops_a_non_positive_step_count():
    """``rm`` spells "train for one epoch" as ``max_num_steps: -1``.

    Emitting that verbatim would read downstream as a configured target of -1
    iterations, which is worse than having no target attribute at all.
    """
    attrs = _training_config_attributes({"rm": {"max_num_steps": -1}}, "rm")
    assert "nv.dl.training.target.train_iters" not in attrs

    attrs = _training_config_attributes({"rm": {"max_num_steps": 150}}, "rm")
    assert attrs["nv.dl.training.target.train_iters"] == 150


def test_training_config_reads_either_backends_optimizer_spelling():
    # megatron names the algorithm and keeps it in its own block, automodel
    # names the class and keeps it in the policy's.
    megatron = {
        "policy": {
            "megatron_cfg": {"enabled": True, "optimizer": {"optimizer": "adam"}}
        }
    }
    automodel = {"policy": {"optimizer": {"name": "torch.optim.AdamW"}}}
    key = "nv.dl.training.config.optimizer"
    assert _training_config_attributes(megatron, "grpo")[key] == "adam"
    assert _training_config_attributes(automodel, "grpo")[key] == "torch.optim.AdamW"


def test_recompute_granularity_is_reported_only_when_recompute_is_on():
    # Megatron ignores the granularity without activation checkpointing, so
    # reporting it would describe recompute that is not happening.
    key = "nv.dl.training.config.recompute_granularity"
    off = {
        "policy": {
            "megatron_cfg": {
                "enabled": True,
                "activation_checkpointing": False,
                "recompute_granularity": "full",
            }
        }
    }
    assert key not in _training_config_attributes(off, "grpo")

    on = {
        "policy": {
            "megatron_cfg": {
                "enabled": True,
                "activation_checkpointing": True,
                "recompute_granularity": "full",
            }
        }
    }
    assert _training_config_attributes(on, "grpo")[key] == "full"


def test_process_attributes_report_the_local_rank_when_the_launcher_set_one(
    monkeypatch,
):
    """``RayWorkerGroup`` exports ``LOCAL_RANK`` beside ``RANK``.

    It is the worker's bundle index in its placement group, which is node-local
    only when each node has one of its own. The driver owns no device, so a
    process without the variable reports no local rank rather than defaulting
    to zero and claiming one.
    """
    monkeypatch.setenv("LOCAL_RANK", "3")
    assert _process_attributes(rank=11, world_size=16)["nv.dl.local_rank"] == 3

    monkeypatch.delenv("LOCAL_RANK")
    assert "nv.dl.local_rank" not in _process_attributes(rank=0, world_size=1)


def test_process_attributes_name_the_provider_and_the_run(monkeypatch):
    """``nv.dl.run.uuid`` is lens's derived uuid5, not the raw run id.

    The raw id is already reported as ``nemo.run.id``. A backend grouping RL
    runs with Megatron ones joins on the derived value, so publishing the run
    id under this key would look populated and match nothing.
    """
    monkeypatch.delenv("LOCAL_RANK", raising=False)
    attrs = _process_attributes(rank=0, world_size=1, run_id="job-7")
    assert attrs["nv.dl.provider.name"] == "nemo-rl"
    assert attrs["nv.dl.run.uuid"] == derive_nv_dl_run_uuid(run_id="job-7")
    assert attrs["nv.dl.run.uuid"] != "job-7"
    assert "nv.dl.run.uuid" not in _process_attributes(rank=0, world_size=1)


def test_init_driver_returns_none_when_disabled():
    handle = init_telemetry_driver(
        _FakeMasterConfig(TelemetryConfig(enabled=False)), "grpo"
    )
    assert handle is None
    assert get_telemetry_handle() is None


def test_init_driver_returns_none_when_no_telemetry_block(monkeypatch):
    # An absent block now applies the default (enabled), so this only stays off
    # because no endpoint is configured and the guard turns it back off -- the
    # endpoint has to be cleared for the test to pin that, not a stray collector
    # in the developer's shell.
    _no_otlp_endpoint(monkeypatch)
    handle = init_telemetry_driver(_FakeMasterConfig(telemetry=None), "grpo")
    assert handle is None


def _no_otlp_endpoint(monkeypatch):
    # Not cleared by the autouse fixture, and a developer with a collector in
    # their shell would otherwise skip the branch under test.
    for name in (
        "OTEL_EXPORTER_OTLP_ENDPOINT",
        "OTEL_EXPORTER_OTLP_TRACES_ENDPOINT",
        "OTEL_EXPORTER_OTLP_METRICS_ENDPOINT",
        "OTEL_EXPORTER_OTLP_LOGS_ENDPOINT",
    ):
        monkeypatch.delenv(name, raising=False)


def test_otlp_endpoint_counts_the_signal_specific_vars(monkeypatch):
    """The SDK prefers the signal-specific vars, so either one counts as wired."""
    _no_otlp_endpoint(monkeypatch)
    assert _otlp_endpoint_configured() is False
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_TRACES_ENDPOINT", "http://collector:4318")
    assert _otlp_endpoint_configured() is True
    # Whitespace is not an endpoint.
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_TRACES_ENDPOINT", "   ")
    assert _otlp_endpoint_configured() is False


def test_init_driver_stays_off_when_nothing_configured_an_endpoint(monkeypatch, caplog):
    """``enabled`` defaults true, so this is what a run that never asked gets.

    Without the check the SDK would fall back to ``http://localhost:4317`` and
    every such run would pay a retry per batch plus a blocked shutdown flush.
    """
    _no_otlp_endpoint(monkeypatch)
    with caplog.at_level(logging.INFO, logger="nemo_rl.telemetry.setup"):
        handle = init_telemetry_driver(_FakeMasterConfig(TelemetryConfig()), "grpo")
    assert handle is None
    assert get_telemetry_handle() is None
    assert "no OTLP endpoint configured" in caplog.text
    # Workers rebuild from the environment and cannot repeat the check, so the
    # verdict has to travel with them.
    assert os.environ["NEMO_RL_OTEL_ENABLED"] == "0"
    assert telemetry_enabled_in_env() is False


def test_init_driver_skips_the_endpoint_check_for_the_console_exporter(
    monkeypatch, caplog
):
    """``console`` needs no endpoint, so the guard never fires for it.

    The guard is ``config.enabled and config.exporter == "otlp" and not
    _otlp_endpoint_configured()``; with ``console`` the middle clause is false,
    so the endpoint check is skipped and nothing is warned. (The explicit-opt-in
    path itself is covered by the next test, which uses the ``otlp`` exporter.)
    """
    pytest.importorskip("nemo.lens")

    def _fake_setup_telemetry(config, **kwargs):
        return SimpleNamespace(is_exporting=True, tracer=None)

    monkeypatch.setattr("nemo.lens.setup_telemetry", _fake_setup_telemetry)
    _no_otlp_endpoint(monkeypatch)
    cfg = TelemetryConfig(enabled=True, exporter="console")
    with caplog.at_level(logging.WARNING, logger="nemo_rl.telemetry.setup"):
        handle = init_telemetry_driver(_FakeMasterConfig(cfg), "grpo")
    assert handle is not None
    # console needs no endpoint, so there is nothing to warn about either.
    assert "no OTLP endpoint" not in caplog.text


def test_init_driver_warns_when_an_explicit_otlp_opt_in_has_no_endpoint(
    monkeypatch, caplog
):
    # Fake the lens exporter so the honoured opt-in does not build a real OTLP
    # exporter against the SDK fallback (http://localhost:4317) and then block
    # the autouse shutdown flush -- the very failure this guard exists to avoid.
    pytest.importorskip("nemo.lens")

    def _fake_setup_telemetry(config, **kwargs):
        return SimpleNamespace(is_exporting=True, tracer=None)

    monkeypatch.setattr("nemo.lens.setup_telemetry", _fake_setup_telemetry)
    _no_otlp_endpoint(monkeypatch)
    cfg = TelemetryConfig(enabled=True)
    with caplog.at_level(logging.WARNING, logger="nemo_rl.telemetry.setup"):
        handle = init_telemetry_driver(_FakeMasterConfig(cfg), "grpo")
    assert handle is not None, "an explicit opt-in is honoured, not overridden"
    assert "no OTLP endpoint is set" in caplog.text


def test_init_driver_exports_by_default_once_an_endpoint_exists(monkeypatch):
    """The point of the default: a configured cluster needs no telemetry YAML."""
    # Fake the lens exporter: the endpoint var is only there to clear the guard,
    # and it points at an unresolvable host, so a real exporter would retry per
    # batch and block the shutdown flush. What this test pins is the env the
    # driver projects (enabled + span groups), not a live export.
    pytest.importorskip("nemo.lens")

    def _fake_setup_telemetry(config, **kwargs):
        return SimpleNamespace(is_exporting=True, tracer=None)

    monkeypatch.setattr("nemo.lens.setup_telemetry", _fake_setup_telemetry)
    _no_otlp_endpoint(monkeypatch)
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_ENDPOINT", "http://collector:4318")
    handle = init_telemetry_driver(_FakeMasterConfig(TelemetryConfig()), "grpo")
    assert handle is not None
    assert os.environ["NEMO_RL_OTEL_ENABLED"] == "1"
    assert os.environ["NEMO_RL_OTEL_SPAN_GROUPS"] == "per_step"


def test_init_driver_instruments_the_no_block_path_once_an_endpoint_exists(monkeypatch):
    """The headline case: an absent ``telemetry:`` block is instrumented as-is.

    The whole point of the default is that a run on a cluster that already
    exports ``OTEL_EXPORTER_OTLP_*`` needs no telemetry YAML at all. That is the
    ``telemetry=None`` path, which never builds a config object, so the default
    has to be applied there too -- otherwise lens's own ``from_env`` default
    (off) wins and the headline silently does not hold.
    """
    pytest.importorskip("nemo.lens")

    def _fake_setup_telemetry(config, **kwargs):
        return SimpleNamespace(is_exporting=True, tracer=None)

    monkeypatch.setattr("nemo.lens.setup_telemetry", _fake_setup_telemetry)
    _no_otlp_endpoint(monkeypatch)
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_ENDPOINT", "http://collector:4318")
    handle = init_telemetry_driver(_FakeMasterConfig(telemetry=None), "grpo")
    assert handle is not None
    assert os.environ["NEMO_RL_OTEL_ENABLED"] == "1"
    assert os.environ["NEMO_RL_OTEL_SPAN_GROUPS"] == "per_step"


def test_init_worker_returns_none_when_disabled():
    # No NEMO_RL_OTEL_ENABLED / NEMO_LENS_ENABLED — every actor takes this path.
    handle = init_telemetry_worker()
    assert handle is None
    assert get_telemetry_handle() is None


def test_config_has_no_rank_filtering_fields():
    """Rank filtering left with lens; the config must not imply it still works.

    Lens deleted its export-strategy registry and rank-aware sampler, so a
    ``telemetry.export_strategy`` in a YAML now reaches nothing. ``extra="allow"``
    means such a key is silently accepted rather than rejected, which is exactly
    how a field that quietly does nothing survives -- so the guard is here
    instead.
    """
    fields = set(TelemetryConfig.model_fields)
    assert not fields & {
        "export_strategy",
        "export_rank",
        "export_sample_rate",
        "sampler_enabled",
    }


def test_init_driver_warns_about_an_unknown_span_group_without_raising(caplog):
    """A typo has to be reported, but must not end the run.

    Lens returns an unrecognised spec entry as ``pending`` rather than raising,
    because a registry is per-process while a spec is job-wide. NeMo-RL registers
    everything it emits at import, so on the driver a pending entry really is a
    typo -- and the user would otherwise get silence and an empty trace.

    The warning is lens's, emitted from ``set_span_group_spec`` during
    ``setup_telemetry``; this module deliberately does not add one of its own.
    Captured without naming a logger so the assertion survives lens moving it.
    """
    pytest.importorskip("nemo.lens")
    config = SimpleNamespace(
        telemetry=TelemetryConfig(
            enabled=True, exporter="console", span_groups="per_stp"
        )
    )
    with caplog.at_level(logging.WARNING):
        handle = init_telemetry_driver(config, algorithm="grpo")

    assert handle is not None
    assert "per_stp" in caplog.text


def test_init_driver_does_not_warn_for_a_valid_spec(caplog):
    pytest.importorskip("nemo.lens")
    cfg = TelemetryConfig(enabled=True, exporter="console", span_groups="per_step")
    with caplog.at_level(logging.WARNING):
        assert init_telemetry_driver(_FakeMasterConfig(cfg), "grpo") is not None

    # The pending branch of lens's warning names the spec it could not resolve.
    assert "per_step" not in caplog.text


def test_init_driver_tags_itself_as_rank_zero_of_one(monkeypatch):
    """Lens has no rank of its own, so the driver has to state one.

    It is a singleton rather than a member of a group, and rank 0 of 1 is both
    the honest description and what silences lens's warning about a process that
    cannot be identified by rank downstream.
    """
    pytest.importorskip("nemo.lens")
    from nemo.lens.semconv import NV_DL_RANK, NV_DL_WORLD_SIZE

    captured = {}

    def _fake_setup_telemetry(config, **kwargs):
        captured.update(kwargs.get("resource_attributes") or {})
        return SimpleNamespace(is_exporting=True, tracer=None)

    monkeypatch.setattr("nemo.lens.setup_telemetry", _fake_setup_telemetry)
    cfg = TelemetryConfig(enabled=True, exporter="console")

    assert init_telemetry_driver(_FakeMasterConfig(cfg), "grpo") is not None
    assert captured[NV_DL_RANK] == 0
    assert captured[NV_DL_WORLD_SIZE] == 1
    # The run-identifying attributes still have to survive the merge.
    assert captured["rl.algorithm"] == "grpo"


def test_init_driver_publishes_default_service_name_to_env():
    # Workers rebuild their config from the environment, so a service name only
    # assigned on the config object would leave them defaulting to lens's
    # "nemo" and split one run across two services.
    pytest.importorskip("nemo.lens")
    # Empty rather than the field default, so _config_to_env skips it and only
    # the branch under test can populate the env var.
    cfg = TelemetryConfig(enabled=True, exporter="console", service_name="")
    handle = init_telemetry_driver(_FakeMasterConfig(cfg), "grpo")
    assert handle is not None
    assert os.environ["OTEL_SERVICE_NAME"] == "nemo-rl"


def test_init_driver_keeps_user_service_name(monkeypatch):
    pytest.importorskip("nemo.lens")
    monkeypatch.setenv("OTEL_SERVICE_NAME", "my-service")
    handle = init_telemetry_driver(
        _FakeMasterConfig(TelemetryConfig(enabled=True, exporter="console")), "grpo"
    )
    assert handle is not None
    assert os.environ["OTEL_SERVICE_NAME"] == "my-service"


def test_init_driver_publishes_env_even_when_telemetry_is_disabled():
    """``_config_to_env`` runs before the ``enabled`` early return.

    Deliberate -- the env is the only channel to a Ray worker, so it must not
    depend on which branch the driver took. It is also why anything reading
    these variables has to check the master switch itself; see
    :func:`telemetry_enabled_in_env`.
    """
    cfg = TelemetryConfig(enabled=False, span_groups="per_step")

    assert init_telemetry_driver(_FakeMasterConfig(cfg), "grpo") is None

    assert os.environ["NEMO_RL_OTEL_SPAN_GROUPS"] == "per_step"
    assert not telemetry_enabled_in_env()


def test_vllm_native_tracing_needs_the_master_switch(monkeypatch):
    # The field is exported regardless of `enabled`, so reading it alone would
    # leave per-request vLLM tracing on for a run that turned telemetry off.
    monkeypatch.setenv("NEMO_RL_OTEL_VLLM_NATIVE_TRACING", "1")
    monkeypatch.setenv("NEMO_RL_OTEL_ENABLED", "0")

    assert vllm_native_tracing_requested()
    assert not telemetry_enabled_in_env()

    monkeypatch.setenv("NEMO_RL_OTEL_ENABLED", "1")
    assert telemetry_enabled_in_env()


def test_worker_resource_attributes_carries_worker_group(monkeypatch):
    monkeypatch.setenv("NRL_WORKER_GROUP", "vllm_policy")
    assert _worker_resource_attributes(None, None) == {
        "nv.dl.campaign.stage": "RL",
        "rl.worker_group": "vllm_policy",
    }


def test_worker_resource_attributes_without_group_env():
    # Workers not created by RayWorkerGroup simply omit the attribute.
    assert _worker_resource_attributes(None, None) == {"nv.dl.campaign.stage": "RL"}


def test_worker_resource_attributes_explicit_extra_wins(monkeypatch):
    monkeypatch.setenv("NRL_WORKER_GROUP", "lm_policy")
    attrs = _worker_resource_attributes(None, {"rl.worker_group": "override", "k": 1})
    assert attrs == {
        "nv.dl.campaign.stage": "RL",
        "rl.worker_group": "override",
        "k": 1,
    }


def test_init_worker_sets_worker_group_attribute(monkeypatch):
    pytest.importorskip("nemo.lens")
    captured = {}

    def _fake_setup_telemetry(config, **kwargs):
        captured.update(kwargs)
        return SimpleNamespace(is_exporting=True)

    monkeypatch.setattr("nemo.lens.setup_telemetry", _fake_setup_telemetry)
    monkeypatch.setenv("NEMO_RL_OTEL_ENABLED", "1")
    monkeypatch.setenv("NRL_WORKER_GROUP", "vllm_policy")
    monkeypatch.setenv("RANK", "3")
    monkeypatch.setenv("WORLD_SIZE", "8")

    handle = init_telemetry_worker()
    assert handle is not None
    # Rank reaches lens as a resource attribute now, alongside the group name:
    # RANK is group-local, so the two are only useful together. Checked by
    # subset rather than by whole-dict equality, because the rest of what a
    # worker reports depends on its environment -- the nv.dl.software.* versions
    # are absent without torch, and nv.dl.local_rank without a launcher.
    assert (
        captured["resource_attributes"].items()
        >= {
            "nv.dl.campaign.stage": "RL",
            "rl.worker_group": "vllm_policy",
            "nv.dl.rank": 3,
            "nv.dl.world_size": 8,
        }.items()
    )


def test_init_worker_explicit_rank_overrides_env(monkeypatch):
    """Singleton actors pass their own rank instead of reading the env.

    The trajectory collector's runtime_env is a copy of the driver's
    environment, so a ``RANK`` inherited from the launcher would otherwise
    decide whether the collector exports.
    """
    pytest.importorskip("nemo.lens")
    captured = {}

    def _fake_setup_telemetry(config, **kwargs):
        captured.update(kwargs)
        return SimpleNamespace(is_exporting=True)

    monkeypatch.setattr("nemo.lens.setup_telemetry", _fake_setup_telemetry)
    monkeypatch.setenv("NEMO_RL_OTEL_ENABLED", "1")
    monkeypatch.setenv("RANK", "5")
    monkeypatch.setenv("WORLD_SIZE", "8")

    assert init_telemetry_worker(rank=0, world_size=1) is not None
    assert captured["resource_attributes"]["nv.dl.rank"] == 0
    assert captured["resource_attributes"]["nv.dl.world_size"] == 1


def test_every_worker_that_gets_here_exports(monkeypatch):
    """No rank is filtered out any more, so every initialised worker exports.

    Lens dropped both of its rank filters. A worker that would previously have
    been muted by ``export_rank`` or a low sample rate now exports and labels
    itself with ``nv.dl.rank`` instead, leaving the narrowing to the collector.
    """
    pytest.importorskip("nemo.lens")
    monkeypatch.setenv("NEMO_RL_OTEL_ENABLED", "1")
    monkeypatch.setenv("NEMO_RL_OTEL_EXPORTER", "console")

    handle = init_telemetry_worker(rank=7, world_size=8)
    assert handle is not None
    assert handle.is_exporting


def test_init_worker_records_a_ranked_worker_by_rank(monkeypatch):
    """The rank label is the only thing that makes one worker's spans findable.

    With no rank filtering left, a fleet exports as one undifferentiated stream
    unless every process says which rank it is -- so this attribute is what
    replaced the export strategy, not a nice-to-have.
    """
    pytest.importorskip("nemo.lens")
    captured = {}

    def _fake_setup_telemetry(config, **kwargs):
        captured.update(kwargs)
        return SimpleNamespace(is_exporting=True)

    monkeypatch.setattr("nemo.lens.setup_telemetry", _fake_setup_telemetry)
    monkeypatch.setenv("NEMO_RL_OTEL_ENABLED", "1")

    assert init_telemetry_worker(rank=2, world_size=8) is not None
    assert captured["resource_attributes"]["nv.dl.rank"] == 2
    assert captured["resource_attributes"]["nv.dl.world_size"] == 8


def test_init_worker_survives_a_failing_setup(monkeypatch, caplog):
    # A worker must not take a training run down over optional observability,
    # but the reason has to reach the log or the run is silently half-traced.
    pytest.importorskip("nemo.lens")

    def _boom(config, **kwargs):
        raise ImportError("OpenTelemetry SDK is required for telemetry export")

    monkeypatch.setattr("nemo.lens.setup_telemetry", _boom)
    monkeypatch.setenv("NEMO_RL_OTEL_ENABLED", "1")

    with caplog.at_level(logging.WARNING):
        assert init_telemetry_worker() is None
    assert "OpenTelemetry SDK is required" in caplog.text


def test_init_worker_stays_quiet_when_telemetry_is_disabled(monkeypatch, caplog):
    # Nothing to warn about: the user did not ask for telemetry.
    pytest.importorskip("nemo.lens")
    monkeypatch.delenv("NEMO_RL_OTEL_ENABLED", raising=False)
    monkeypatch.delenv("NEMO_LENS_ENABLED", raising=False)

    with caplog.at_level(logging.WARNING):
        assert init_telemetry_worker() is None
    assert caplog.text == ""


def test_init_worker_never_raises_on_setup_failure(monkeypatch):
    # A worker must not fail a training run over optional observability.
    pytest.importorskip("nemo.lens")

    def _boom(config, **kwargs):
        raise ValueError("unknown exporter 'typo'")

    monkeypatch.setattr("nemo.lens.setup_telemetry", _boom)
    monkeypatch.setenv("NEMO_RL_OTEL_ENABLED", "1")

    assert init_telemetry_worker() is None
    assert get_telemetry_handle() is None


def test_init_driver_enabled_is_idempotent():
    pytest.importorskip("nemo.lens")
    cfg = TelemetryConfig(enabled=True, span_groups="default", exporter="console")
    handle1 = init_telemetry_driver(_FakeMasterConfig(cfg), "grpo")
    assert handle1 is not None
    assert handle1.is_exporting
    assert get_telemetry_handle() is handle1
    # Second call must not re-init or raise; returns the same handle.
    handle2 = init_telemetry_driver(
        _FakeMasterConfig(TelemetryConfig(enabled=True)), "grpo"
    )
    assert handle2 is handle1


def test_init_driver_ignores_a_stale_rank_filtering_key(monkeypatch):
    """An old YAML must keep working, not fail on a key that no longer exists.

    ``export_strategy`` and friends were real fields until lens removed the
    machinery behind them, so configs in the wild still carry them.
    ``extra="allow"`` is what lets those parse, and ``_config_to_env`` only
    projects fields the map names -- so a leftover key reaches nothing rather
    than being pushed at lens, which would now reject it.
    """
    pytest.importorskip("nemo.lens")
    monkeypatch.delenv("NEMO_RL_OTEL_EXPORT_STRATEGY", raising=False)
    cfg = TelemetryConfig(
        enabled=True,
        exporter="console",
        export_strategy="single_rank",
        export_rank=3,
    )
    handle = init_telemetry_driver(_FakeMasterConfig(cfg), "grpo")
    assert handle is not None
    assert handle.is_exporting
    assert "NEMO_RL_OTEL_EXPORT_STRATEGY" not in os.environ


def test_shutdown_is_a_noop_without_telemetry():
    # The common case by far: every run with no `telemetry:` block reaches the
    # driver's `finally` and each actor's shutdown hook with no handle.
    import nemo_rl.telemetry.setup as setup_mod

    setup_mod._TELEMETRY_HANDLE = None
    shutdown_telemetry()


def test_shutdown_clears_the_handle_so_a_second_call_cannot_reach_a_dead_provider():
    # Both the driver's `finally` and the worker shutdown hooks call this, and
    # flushing an already-shut-down provider is what logs "Already shutdown".
    import nemo_rl.telemetry.setup as setup_mod

    calls = []
    setup_mod._TELEMETRY_HANDLE = SimpleNamespace(
        shutdown=lambda timeout_ms: calls.append(timeout_ms)
    )

    shutdown_telemetry(timeout_ms=1234)
    shutdown_telemetry(timeout_ms=1234)

    assert calls == [1234]
    assert get_telemetry_handle() is None


def test_shutdown_swallows_a_failing_flush():
    # It runs in a `finally`, so raising here would replace whatever exception
    # actually ended the run -- and still has to clear the handle.
    import nemo_rl.telemetry.setup as setup_mod

    def _boom(timeout_ms):
        raise RuntimeError("exporter is gone")

    setup_mod._TELEMETRY_HANDLE = SimpleNamespace(shutdown=_boom)

    shutdown_telemetry()

    assert get_telemetry_handle() is None


def test_a_hanging_flush_is_abandoned_at_the_deadline(caplog):
    """The timeout has to be enforced here, because nothing below enforces it.

    ``TelemetryHandle.shutdown`` forwards ``timeout_ms`` to the SDK's
    ``force_flush``, which accepts the argument and drains the queue anyway, and
    the ``provider.shutdown()`` calls after it take no timeout at all. Measured
    against an unreachable collector, 3k buffered spans took 36s under a 5s
    budget -- long enough to blow the 15s ``ray.get`` in async GRPO's
    ``_flush_collector_telemetry`` and get the collector killed, losing the
    spans that call exists to save.
    """
    import time

    import nemo_rl.telemetry.setup as setup_mod

    started = threading.Event()

    def _hang(timeout_ms):
        started.set()
        time.sleep(10)

    setup_mod._TELEMETRY_HANDLE = SimpleNamespace(shutdown=_hang)

    with caplog.at_level(logging.WARNING):
        t0 = time.monotonic()
        shutdown_telemetry(timeout_ms=200)
        elapsed = time.monotonic() - t0

    assert started.is_set(), "the flush never ran"
    # Generous upper bound: the point is that it returns on the budget rather
    # than on the 10s flush, not that the join is precise.
    assert elapsed < 3.0, f"waited {elapsed:.1f}s for a 200ms budget"
    assert "abandoned" in caplog.text
    assert get_telemetry_handle() is None


def test_shutdown_closes_the_span_group_gate():
    """A span opened after shutdown is built at full cost and then discarded.

    The processor is down, so the span goes nowhere and the SDK logs a line per
    span on the way. Ordering keeps this from happening today, but by convention
    rather than enforcement.
    """
    from nemo.lens.state import is_span_group_enabled, set_enabled_span_groups

    import nemo_rl.telemetry.setup as setup_mod
    from nemo_rl.telemetry.span_groups import RLSpanGroup

    set_enabled_span_groups(frozenset({RLSpanGroup.GENERATION}))
    assert is_span_group_enabled(RLSpanGroup.GENERATION)

    setup_mod._TELEMETRY_HANDLE = SimpleNamespace(shutdown=lambda timeout_ms: None)
    shutdown_telemetry()

    assert not is_span_group_enabled(RLSpanGroup.GENERATION)


def test_a_traced_worker_init_runs_the_constructor_with_telemetry_off(monkeypatch):
    """Telemetry off is the common case, and must be transparent.

    A worker constructor builds the model; wrapping it must not change what it
    does, what it returns, or -- since ``nemo.lens`` may be absent -- reach the
    span imports at all.
    """
    monkeypatch.setenv("NEMO_RL_OTEL_ENABLED", "0")
    calls = []

    class Worker:
        @traced_worker_init("rl.policy.load_model", **{"rl.backend": "megatron"})
        def __init__(self, name):
            calls.append(name)
            self.name = name

    worker = Worker("policy")

    assert worker.name == "policy"
    assert calls == ["policy"]


def test_a_traced_worker_init_initialises_telemetry_before_the_body(monkeypatch):
    """The span cannot open before the provider exists.

    A worker calls init_telemetry_worker() a few lines into __init__, which is
    too late for a decorator to have opened a span, so the decorator hoists it.
    """
    order = []

    def _fake_init():
        order.append("telemetry")
        return None  # disabled: the body still has to run

    monkeypatch.setattr("nemo_rl.telemetry.setup.init_telemetry_worker", _fake_init)

    class Worker:
        @traced_worker_init("rl.value.load_model")
        def __init__(self):
            order.append("body")

    Worker()

    assert order == ["telemetry", "body"]


def test_a_traced_worker_init_preserves_the_wrapped_signature():
    class Worker:
        @traced_worker_init("rl.policy.load_model")
        def __init__(self, a, b=2):
            """Build the model."""
            self.total = a + b

    assert Worker.__init__.__doc__ == "Build the model."
    assert Worker(1).total == 3
    assert Worker(1, b=5).total == 6


@pytest.fixture
def _uninstrumented_aiohttp(monkeypatch):
    """Reset the module-level latch so each test sees a fresh process."""
    monkeypatch.setattr("nemo_rl.telemetry.setup._AIOHTTP_INSTRUMENTED", False)


def test_aiohttp_is_not_instrumented_when_telemetry_is_off(
    monkeypatch, _uninstrumented_aiohttp
):
    """No handle means no providers, so patching the client library buys nothing."""
    monkeypatch.setattr("nemo_rl.telemetry.setup.get_telemetry_handle", lambda: None)

    assert instrument_aiohttp_client() is False


def test_aiohttp_instrumentation_is_reported_and_latched(
    monkeypatch, _uninstrumented_aiohttp
):
    calls = []
    monkeypatch.setattr(
        "nemo_rl.telemetry.setup.get_telemetry_handle", lambda: SimpleNamespace()
    )
    monkeypatch.setattr(
        "nemo.lens.contrib.aiohttp.instrument_aiohttp_client",
        lambda: calls.append("patched"),
    )

    assert instrument_aiohttp_client() is True
    # Latched: the upstream instrumentor warns and skips on re-entry, and an
    # actor Ray restarts would otherwise log that on a healthy path.
    assert instrument_aiohttp_client() is True
    assert calls == ["patched"]


def test_a_missing_aiohttp_extra_warns_once_and_degrades(
    monkeypatch, caplog, _uninstrumented_aiohttp
):
    """Losing the Gym leg of a trace is not a reason to fail a rollout."""
    monkeypatch.setattr(
        "nemo_rl.telemetry.setup.get_telemetry_handle", lambda: SimpleNamespace()
    )
    monkeypatch.delitem(sys.modules, "nemo.lens.contrib.aiohttp", raising=False)
    real_import = builtins.__import__

    def _no_aiohttp_extra(name, *args, **kwargs):
        if name == "nemo.lens.contrib.aiohttp":
            raise ImportError("No module named 'opentelemetry.instrumentation.aiohttp'")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _no_aiohttp_extra)

    with caplog.at_level(logging.WARNING):
        assert instrument_aiohttp_client() is False
    assert "nemo-lens[aiohttp]" in caplog.text
