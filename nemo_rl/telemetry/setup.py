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

"""Process-global nemo-lens telemetry lifecycle for NeMo-RL.

Two entry points, mirroring Megatron's ``global_vars._set_telemetry`` /
``get_telemetry_handle`` pattern but adapted to NeMo-RL's Ray driver + worker process
model:

* :func:`init_telemetry_driver` — called once on the driver, **before**
  ``init_ray()``. It reads the ``telemetry:`` config block, exports the settings
  as ``NEMO_RL_OTEL_*`` env vars so every Ray worker inherits them, and sets up
  the driver's own telemetry (the training loop and the metrics logger run
  here, so the driver always exports).
* :func:`init_telemetry_worker` — called once inside each Ray actor process,
  from the worker's ``__init__`` (policy, value and vLLM generation workers).
  It reads the propagated env and sets up that worker's telemetry, then
  :func:`shutdown_telemetry` flushes it from the worker's ``shutdown``.
  ``__init__`` rather than ``post_init``, because some ``post_init`` fan-outs
  run on only one rank per parallel group, while OTel providers have to be set
  up in *every* actor process.

nemo-lens is a base dependency, so ``telemetry.enabled`` is the only switch:
when it is false the init functions return ``None`` and every instrumentation
site is a ~0-cost no-op. Lens imports stay function-local to keep the cost off
the import path of modules that never emit anything.
"""

from __future__ import annotations

import functools
import importlib.metadata
import logging
import os
import threading
import uuid
from typing import TYPE_CHECKING, Any, Callable, Optional, TypeVar, cast

# The one nemo_rl import at module scope: vocabulary imports nothing from
# nemo_rl, so it cannot close a cycle with the modules that import this one.
from nemo_rl.telemetry.config import TelemetryConfig
from nemo_rl.telemetry.vocabulary import WORKER_GROUP_ENV

if TYPE_CHECKING:
    from nemo.lens import NemoLensConfig, TelemetryHandle

logger = logging.getLogger(__name__)

_F = TypeVar("_F", bound=Callable[..., Any])

# Process-global handle. One per process (driver or Ray actor); ``None`` when
# lens is absent or telemetry is disabled.
_TELEMETRY_HANDLE: Optional["TelemetryHandle"] = None
_TELEMETRY_INITIALISED = False

# Env-var prefix for NeMo-RL. ``NemoLensConfig.from_env`` reads
# ``NEMO_RL_OTEL_<KEY>`` first, then falls back to ``NEMO_LENS_<KEY>``.
_OTEL_PREFIX = "NEMO_RL_OTEL"
_OTEL_FALLBACK_PREFIX = "NEMO_LENS"
_RUN_ID_ENV = f"{_OTEL_PREFIX}_RUN_ID"

# Reported as ``nv.dl.provider.name``: which training framework produced this
# telemetry, for a backend collecting several of them. Spelled like the default
# service name, but separate from it -- a user is free to rename the service.
_PROVIDER_NAME = "nemo-rl"

# Which stage of a model's lifecycle (pretrain -> SFT -> RL) produced this
# telemetry. A backend collecting several NeMo products selects a stage on this
# rather than on service names, which differ per launcher. Seeded into both the
# driver and the worker attributes, since a resource is per process and neither
# path sees the other's.
#
# Not in lens semconv at the pinned rev, so the key and its vocabulary are
# ours. Derived from the algorithm rather than fixed: this package runs
# supervised fine-tuning and reward-model training too, and tagging those RL
# makes a backend filtering on stage=SFT miss them.
_CAMPAIGN_STAGE_ATTR = "nv.dl.campaign.stage"
_DEFAULT_CAMPAIGN_STAGE = "RL"
_CAMPAIGN_STAGE_BY_ALGORITHM = {
    "sft": "SFT",
    "sft_v2": "SFT",
    # Its own stage: a reward model is a separate artifact, not a step in the
    # policy's lifecycle, so folding it into RL would make the RL stage cover
    # two different models.
    "rm": "RM",
    # DPO stays RL: it is preference alignment of the policy itself, the same
    # stage GRPO and PPO occupy, arrived at without rollouts.
}
# Written by the driver, read by workers, which see no algorithm of their own.
_CAMPAIGN_STAGE_ENV = f"{_OTEL_PREFIX}_CAMPAIGN_STAGE"


def _campaign_stage(algorithm: str) -> str:
    """Lifecycle stage for *algorithm*; :data:`_DEFAULT_CAMPAIGN_STAGE` if unknown."""
    return _CAMPAIGN_STAGE_BY_ALGORITHM.get(algorithm, _DEFAULT_CAMPAIGN_STAGE)


# TelemetryConfig field -> NEMO_RL_OTEL_* env var. ``service_name`` maps to the
# standard ``OTEL_SERVICE_NAME`` (lens reads it directly, unprefixed).
_ENV_FIELD_MAP = {
    "enabled": f"{_OTEL_PREFIX}_ENABLED",
    "span_groups": f"{_OTEL_PREFIX}_SPAN_GROUPS",
    "traces_enabled": f"{_OTEL_PREFIX}_TRACES_ENABLED",
    "metrics_enabled": f"{_OTEL_PREFIX}_METRICS_ENABLED",
    "logs_enabled": f"{_OTEL_PREFIX}_LOGS_ENABLED",
    "exporter": f"{_OTEL_PREFIX}_EXPORTER",
    # RL-owned flag consumed by the vLLM generation worker (not a lens field).
    "vllm_native_tracing": f"{_OTEL_PREFIX}_VLLM_NATIVE_TRACING",
}

# Standard-OTel env var that also propagates to workers via the Ray runtime_env.
_SERVICE_NAME_ENV = "OTEL_SERVICE_NAME"

# Any one of these pointing somewhere is enough to call the run "wired up". The
# signal-specific vars are included because the OTel SDK prefers them over the
# generic one, so a run can be configured with only
# ``OTEL_EXPORTER_OTLP_TRACES_ENDPOINT`` set.
_OTLP_ENDPOINT_ENVS = (
    "OTEL_EXPORTER_OTLP_ENDPOINT",
    "OTEL_EXPORTER_OTLP_TRACES_ENDPOINT",
    "OTEL_EXPORTER_OTLP_METRICS_ENDPOINT",
    "OTEL_EXPORTER_OTLP_LOGS_ENDPOINT",
)


def _otlp_endpoint_configured() -> bool:
    """Whether an OTLP endpoint was configured for this run.

    ``telemetry.enabled`` defaults to true, so this is what keeps that default
    honest. Nothing downstream checks reachability -- lens sets
    ``is_exporting`` from ``enabled`` alone, and the OTel SDK falls back to
    ``http://localhost:4317`` -- so a default-on run with no collector would
    export into a refused connection, retry per batch, and then block the
    shutdown flush until it times out, on every run that never asked for
    telemetry. An unset endpoint is the one case we can read as "not
    configured" without a network call.

    Only consulted for the OTLP exporter: ``console`` writes to stdout and needs
    no endpoint.
    """
    return any(os.environ.get(name, "").strip() for name in _OTLP_ENDPOINT_ENVS)


def _is_env_truthy(name: str) -> bool:
    """Return True if env var ``name`` is set to a truthy value."""
    return os.environ.get(name, "").strip().lower() in ("1", "true", "yes", "on")


def telemetry_enabled_in_env() -> bool:
    """Whether ``telemetry.enabled`` reached this process as truthy.

    Exists for instrumentation that never asks for a handle: vLLM's native
    tracing runs on vLLM's own exporter, so :func:`get_telemetry_handle` would not
    gate it and the master switch would not reach it. Reads the environment
    rather than a config object because that is the only channel a worker
    process has.
    """
    return _is_env_truthy(f"{_OTEL_PREFIX}_ENABLED") or _is_env_truthy(
        f"{_OTEL_FALLBACK_PREFIX}_ENABLED"
    )


def vllm_native_tracing_requested() -> bool:
    """Whether ``telemetry.vllm_native_tracing`` reached this process as truthy.

    Callers must also honour :func:`telemetry_enabled_in_env`; this reports only
    the one field.
    """
    return _is_env_truthy(f"{_OTEL_PREFIX}_VLLM_NATIVE_TRACING")


def _config_to_env(tel: Any) -> None:
    """Translate a ``TelemetryConfig`` into ``NEMO_RL_OTEL_*`` env vars.

    Uses ``os.environ.setdefault`` so raw env vars always win over YAML. Runs on
    the driver before ``init_ray()``, so the resulting environment is snapshotted
    into the Ray ``runtime_env`` and inherited by every worker process.
    """
    for field, env_name in _ENV_FIELD_MAP.items():
        value = getattr(tel, field, None)
        if value is None:
            continue
        if isinstance(value, bool):
            os.environ.setdefault(env_name, "1" if value else "0")
        else:
            os.environ.setdefault(env_name, str(value))

    service_name = getattr(tel, "service_name", None)
    if service_name:
        os.environ.setdefault(_SERVICE_NAME_ENV, str(service_name))


def _dig(obj: Any, *path: str) -> Any:
    """Best-effort nested lookup that works for both dicts and objects.

    Returns ``None`` as soon as any level is missing. Used to pull resource
    attributes out of a ``MasterConfig`` whose nested nodes may be pydantic
    models (attribute access) or TypedDict-derived dicts (key access).
    """
    cur = obj
    for key in path:
        if cur is None:
            return None
        cur = cur.get(key) if isinstance(cur, dict) else getattr(cur, key, None)
    return cur


def _build_resource_attributes(
    master_config: Any,
    algorithm: str,
) -> dict:
    """Build process-lifetime resource attributes (Jaeger "Process" tags).

    Only stable-for-the-run values belong here (algorithm, model, precision,
    parallelism, batch and optimizer settings). Per-step values are span tags;
    time-series values are metrics.

    Driver-only, all of it: a worker is handed the propagated environment rather
    than the ``MasterConfig``, so nothing here is reachable from one.
    Best-effort: a missing key simply omits that attribute — never raises.
    Process identity comes from :func:`_process_attributes`, which the callers
    merge in.
    """
    from nemo_rl.telemetry.instrumentation import RL_ALGORITHM

    attrs: dict[str, Any] = {
        _CAMPAIGN_STAGE_ATTR: _campaign_stage(algorithm),
        RL_ALGORITHM: algorithm,
    }

    model = _dig(master_config, "policy", "model_name")
    if model:
        attrs["rl.model"] = model

    precision = _dig(master_config, "policy", "precision")
    if precision:
        attrs["nemo.precision"] = precision

    attrs.update(_topology_attributes(master_config))
    attrs.update(_training_config_attributes(master_config, algorithm))
    return attrs


def _megatron_enabled(master_config: Any) -> bool:
    """Whether the policy trains on Megatron rather than Automodel.

    Every example config carries both backend blocks fully populated, and only
    the enabled one describes the run. So the other's values have to be ignored
    rather than read as a fallback: ``dpo.yaml`` ships a disabled
    ``megatron_cfg`` saying tp 2 beside the Automodel tp 1 it actually uses.
    """
    return bool(_dig(master_config, "policy", "megatron_cfg", "enabled"))


def _topology_attributes(master_config: Any) -> dict[str, Any]:
    """Parallelism sizes, under lens's resource-scoped topology keys.

    ``nv.dl.topology.size.*`` rather than the ``dl.tensor_parallel.size``
    family, as a naming convention and nothing more: the former is the
    resource-scoped spelling of a parallelism size, the latter the span and
    metric spelling of the same quantity. Nothing enforces it from lens's side.
    ``normalize_resource_attributes`` runs only over the attributes lens
    derives from ``OTEL_RESOURCE_ATTRIBUTES`` (providers.py), while the
    ``resource_attributes`` handed in from here are merged as they are, so
    either spelling would arrive intact and untyped. Getting it right is on
    this function.

    Read from the enabled backend alone, under that backend's own spelling: the
    two disagree on names as well as values.

    No ``nv.dl.topology.size.dp``, though lens defines it. RL configures no
    data-parallel size, so it could only be derived from the cluster's GPU
    count, and that assumes the policy owns every one of them. A reward model,
    distillation teachers, expert parallelism and non-colocated generation each
    break the assumption in a way that reports a dp too high rather than
    failing, so there is nothing to report instead of a plausible wrong number.
    """
    from nemo.lens.semconv import NV_DL_TOPOLOGY_SIZE_PP, NV_DL_TOPOLOGY_SIZE_TP

    if _megatron_enabled(master_config):
        tp = _dig(master_config, "policy", "megatron_cfg", "tensor_model_parallel_size")
        pp = _dig(
            master_config, "policy", "megatron_cfg", "pipeline_model_parallel_size"
        )
    else:
        # Only the current spelling: ``check_outdated_config`` rejects a config
        # still saying ``dtensor_cfg`` before a run reaches here.
        tp = _dig(master_config, "policy", "automodel_cfg", "tensor_parallel_size")
        pp = _dig(master_config, "policy", "automodel_cfg", "pipeline_parallel_size")

    attrs: dict[str, Any] = {}
    if tp:
        attrs[NV_DL_TOPOLOGY_SIZE_TP] = tp
    if pp:
        attrs[NV_DL_TOPOLOGY_SIZE_PP] = pp
    return attrs


def _training_config_attributes(master_config: Any, algorithm: str) -> dict[str, Any]:
    """Batch, sequence and optimizer settings, plus the configured step target.

    These are the knobs a reader compares two runs on, and lens types them so
    that a backend can select on them numerically. All best-effort.
    """
    from nemo.lens.semconv import (
        NV_DL_TRAINING_CONFIG_GLOBAL_BATCH_SIZE,
        NV_DL_TRAINING_CONFIG_MICRO_BATCH_SIZE,
        NV_DL_TRAINING_CONFIG_OPTIMIZER,
        NV_DL_TRAINING_CONFIG_RECOMPUTE_GRANULARITY,
        NV_DL_TRAINING_CONFIG_SEQUENCE_LENGTH,
        NV_DL_TRAINING_TARGET_TRAIN_ITERS,
    )

    attrs: dict[str, Any] = {}
    for key, path in (
        (NV_DL_TRAINING_CONFIG_GLOBAL_BATCH_SIZE, ("train_global_batch_size",)),
        (NV_DL_TRAINING_CONFIG_MICRO_BATCH_SIZE, ("train_micro_batch_size",)),
        (NV_DL_TRAINING_CONFIG_SEQUENCE_LENGTH, ("max_total_sequence_length",)),
    ):
        value = _dig(master_config, "policy", *path)
        if value:
            attrs[key] = value

    # Each backend keeps its optimizer somewhere else and spells it differently:
    # megatron names the algorithm ("adam") inside its own block, Automodel
    # names the class ("torch.optim.AdamW") in the policy's. Reading whichever
    # is non-empty would report the disabled backend's answer.
    if _megatron_enabled(master_config):
        optimizer = _dig(
            master_config, "policy", "megatron_cfg", "optimizer", "optimizer"
        )
        # Gated on activation checkpointing because megatron ignores the
        # granularity without it, so reporting it would describe recompute that
        # is not happening.
        if _dig(master_config, "policy", "megatron_cfg", "activation_checkpointing"):
            granularity = _dig(
                master_config, "policy", "megatron_cfg", "recompute_granularity"
            )
            if granularity:
                attrs[NV_DL_TRAINING_CONFIG_RECOMPUTE_GRANULARITY] = granularity
    else:
        optimizer = _dig(master_config, "policy", "optimizer", "name")
    if optimizer:
        attrs[NV_DL_TRAINING_CONFIG_OPTIMIZER] = optimizer

    # By algorithm name, with no table of which section each entry point keeps
    # its settings in: one that does not match a section simply reports no
    # target. Non-positive values are dropped too -- ``rm`` spells "train for
    # one epoch" as ``max_num_steps: -1``, which downstream would otherwise read
    # as a target of -1 iterations.
    max_num_steps = _dig(master_config, algorithm, "max_num_steps")
    if isinstance(max_num_steps, int) and max_num_steps > 0:
        attrs[NV_DL_TRAINING_TARGET_TRAIN_ITERS] = max_num_steps
    return attrs


def _software_versions() -> dict[str, Any]:
    """Library versions as actually loaded in this process.

    The lockfile says what was meant to be installed; these say what the run
    actually has, which is the pair worth comparing when a run regresses after
    an image rebuild. Torch and what it was built against are read from the
    imported module, transformer-engine from its distribution metadata -- see
    below for why that one is not imported. Every lookup is optional: CUDA and
    NCCL are absent from a CPU-only build, and transformer-engine is not
    installed for every backend.
    """
    from nemo.lens.semconv import (
        NV_DL_SOFTWARE_CUDA,
        NV_DL_SOFTWARE_NCCL,
        NV_DL_SOFTWARE_TORCH,
        NV_DL_SOFTWARE_TRANSFORMER_ENGINE,
    )

    attrs: dict[str, Any] = {}
    try:
        import torch
    except ImportError:
        return attrs

    attrs[NV_DL_SOFTWARE_TORCH] = str(torch.__version__)
    if torch.version.cuda:
        attrs[NV_DL_SOFTWARE_CUDA] = str(torch.version.cuda)

    # Deliberately broad: the NCCL version is read out of the loaded extension,
    # which raises differently depending on how torch was built, and no spelling
    # of that failure is worth risking the driver's setup over.
    try:
        nccl_version = torch.cuda.nccl.version()
    except Exception:
        pass
    else:
        attrs[NV_DL_SOFTWARE_NCCL] = ".".join(str(part) for part in nccl_version)

    # Metadata, not import: importing transformer-engine is slow and can raise
    # OSError.
    try:
        te_version = importlib.metadata.version("transformer-engine")
    except importlib.metadata.PackageNotFoundError:
        pass
    else:
        attrs[NV_DL_SOFTWARE_TRANSFORMER_ENGINE] = te_version
    return attrs


def _process_attributes(rank: int, world_size: int, run_id: str = "") -> dict[str, Any]:
    """Resource attributes identifying this process and the stack it loaded.

    Lens has no notion of rank: it neither filters nor samples on one, so every
    process that sets up telemetry exports. Rank is recorded as a resource
    attribute instead, which is what makes a single rank's spans selectable
    afterwards -- filter on ``nv.dl.rank`` in the collector. There is no
    per-rank switch to reach for instead: ``telemetry.enabled`` is one
    job-wide value every worker inherits through the Ray ``runtime_env``.

    Passing rank at all is what keeps that filter available; lens warns when
    ``nv.dl.rank`` is missing, because without it a process cannot be told
    apart from its peers downstream. ``nv.dl.local_rank`` adds the worker's
    bundle index within its placement group, which ``RayWorkerGroup`` exports
    as ``LOCAL_RANK``. That is node-local only when each node has its own
    placement group: a generation backend that spans nodes asks for a single
    unified one instead -- SGLang always, vLLM, TRT-LLM and Megatron when
    their parallelism crosses nodes -- and the index then runs across every
    node in the group. Nor is it a physical device index, since Ray gives each
    worker its own ``CUDA_VISIBLE_DEVICES``.

    Called by both entry points, since a resource is per process and neither
    path sees the other's.
    """
    from nemo.lens import derive_nv_dl_run_uuid
    from nemo.lens.semconv import (
        NV_DL_LOCAL_RANK,
        NV_DL_PROVIDER_NAME,
        NV_DL_RANK,
        NV_DL_RUN_UUID,
        NV_DL_WORLD_SIZE,
    )

    attrs: dict[str, Any] = {
        NV_DL_RANK: rank,
        NV_DL_WORLD_SIZE: world_size,
        NV_DL_PROVIDER_NAME: _PROVIDER_NAME,
    }
    # Exported next to RANK by ``RayWorkerGroup``; absent on the driver, which
    # owns no device.
    local_rank = os.environ.get("LOCAL_RANK", "").strip()
    if local_rank.isdigit():
        attrs[NV_DL_LOCAL_RANK] = int(local_rank)
    # uuid5 of the run id, not the raw id: backends join RL and Megatron runs
    # on it.
    run_uuid = derive_nv_dl_run_uuid(run_id=run_id) if run_id else None
    if run_uuid:
        attrs[NV_DL_RUN_UUID] = run_uuid
    attrs.update(_software_versions())
    return attrs


def init_telemetry_driver(
    master_config: Any,
    algorithm: str,
) -> Optional["TelemetryHandle"]:
    """Initialise driver-side telemetry (call once, before ``init_ray()``).

    Reads ``master_config.telemetry``, exports the resolved settings as
    ``NEMO_RL_OTEL_*`` env vars (so workers inherit them), and sets up the
    driver's OTel providers. The driver always exports (it hosts the training
    loop and the metrics logger).

    Returns the :class:`TelemetryHandle`, or ``None`` if telemetry is disabled.
    Idempotent.
    """
    global _TELEMETRY_HANDLE, _TELEMETRY_INITIALISED
    if _TELEMETRY_INITIALISED:
        return _TELEMETRY_HANDLE

    # Before building the config below, so the settings reach workers through
    # the environment even on the paths that return early here.
    tel = getattr(master_config, "telemetry", None)
    # Read before _config_to_env, whose setdefault writes the YAML value into
    # this same variable and would make every run look like an env opt-in.
    _enabled_set_in_env = bool(
        os.environ.get(_ENV_FIELD_MAP["enabled"], "").strip()
        or os.environ.get(f"{_OTEL_FALLBACK_PREFIX}_ENABLED", "").strip()
    )
    # An absent ``telemetry:`` block is the headline case: a run on a cluster
    # that already exports OTEL_EXPORTER_OTLP_* should be instrumented with no
    # YAML at all. The ``enabled``/``span_groups`` defaults live on the model,
    # so they only take effect once one is built -- project a default here so
    # the no-block path matches an empty ``telemetry: {}``. model_fields_set is
    # empty on this default, so it is not treated as an explicit opt-in: the
    # endpoint guard below still turns telemetry back off (silently) when no
    # endpoint is configured.
    if tel is None:
        tel = TelemetryConfig()
    _config_to_env(tel)
    # Projected here for the same reason, and because a worker has no algorithm
    # of its own to derive the stage from.
    os.environ.setdefault(_CAMPAIGN_STAGE_ENV, _campaign_stage(algorithm))

    from nemo.lens import NemoLensConfig, setup_telemetry

    # Imported for the side effect: this is what registers RL's groups with
    # lens, and setup_telemetry below resolves span_groups against them.
    from nemo_rl.telemetry import span_groups as _rl_span_groups  # noqa: F401

    config = NemoLensConfig.from_env(
        prefix=_OTEL_PREFIX,
        fallback_prefix=_OTEL_FALLBACK_PREFIX,
    )

    # ``enabled`` defaults to true, so a run that never mentioned telemetry
    # reaches here switched on. Exporting into an endpoint nobody configured
    # costs that run a retry per batch and a blocked shutdown flush, so the
    # default yields -- but an explicit opt-in is honoured and merely warned
    # about, because silently ignoring it is the worse failure.
    if config.enabled and config.exporter == "otlp" and not _otlp_endpoint_configured():
        asked_for_it = _enabled_set_in_env or (
            tel is not None and "enabled" in getattr(tel, "model_fields_set", ())
        )
        if asked_for_it:
            logger.warning(
                "nemo-lens: telemetry is enabled but no OTLP endpoint is set. "
                "Export will target the SDK default (http://localhost:4317) and "
                "likely fail. Set OTEL_EXPORTER_OTLP_ENDPOINT, or "
                "telemetry.exporter=console to print spans instead."
            )
        else:
            config.enabled = False
            # Propagated so workers reach the same verdict: they rebuild their
            # config from this environment and cannot see the endpoint check.
            os.environ[_ENV_FIELD_MAP["enabled"]] = "0"
            logger.info(
                "nemo-lens: no OTLP endpoint configured; telemetry stays off. "
                "Set OTEL_EXPORTER_OTLP_ENDPOINT to export, or "
                "telemetry.enabled=true to override this check."
            )

    if not config.enabled:
        _TELEMETRY_INITIALISED = True
        return None

    # A friendly default service name if the user set nothing. Exported like
    # run_id below, not just assigned: workers rebuild their config from the
    # environment, and lens falls back to "nemo" when this is unset — which
    # would file one run's spans under two different service names.
    if not os.environ.get(_SERVICE_NAME_ENV, "").strip():
        config.service_name = "nemo-rl"
        os.environ[_SERVICE_NAME_ENV] = config.service_name

    # One run_id shared by the driver and every worker. Written to the env
    # before init_ray() so workers inherit it and correlate to the same trace.
    if not config.run_id:
        run_id = os.environ.get("SLURM_JOB_ID", "").strip() or uuid.uuid4().hex[:12]
        os.environ[_RUN_ID_ENV] = run_id
        config.run_id = run_id

    # lens itself warns about an unresolvable span_groups entry.
    resource_attrs = _build_resource_attributes(master_config, algorithm)
    # The driver is a singleton, not a member of a distributed group. Rank 0 of
    # 1 is the honest description, and stating it silences lens's warning about
    # a process that cannot be identified by rank downstream.
    resource_attrs.update(
        _process_attributes(rank=0, world_size=1, run_id=config.run_id)
    )

    handle = setup_telemetry(config, resource_attributes=resource_attrs)
    # Only now, past everything that can raise: setting the guard earlier would
    # turn a retry after a failed setup into a silent None instead of the same
    # error. Lens leaves its own guard clear on that path, so a retry is safe.
    _TELEMETRY_INITIALISED = True
    _TELEMETRY_HANDLE = handle

    if config.logs_enabled and handle.is_exporting:
        # Unguarded: the user asked for logs, so failing to install the bridge
        # should be loud rather than a warning followed by silently no logs.
        from nemo.lens.logging_bridge import setup_logging_bridge

        setup_logging_bridge()

    if handle.is_exporting:
        # Deferred to break the cycle: host_memory reads get_telemetry_handle
        # from this module.
        from nemo_rl.telemetry.host_memory import (
            FALLBACK_COLLECTION_INTERVAL,
            start_host_memory_monitoring,
        )

        # Here, not in ``Logger``: the worker-group map is a module global, and
        # the driver is the process that builds almost every group. Almost --
        # ``RewardModelEnvironment`` builds its ``Policy`` in its own actor, so
        # its hosts report ``rl.worker_groups="none"``; see metrics.md.
        #
        # Not gated on monitor_gpus: that decides what reaches W&B, not OTel.
        # The fallback covers the entry points with no logger block at all.
        interval = _dig(
            master_config, "logger", "gpu_monitoring", "collection_interval"
        )
        start_host_memory_monitoring(
            collection_interval=interval
            if interval is not None
            else FALLBACK_COLLECTION_INTERVAL
        )

    # Every resolved field, not just the headline ones: the env projection uses
    # setdefault, so a stray NEMO_RL_OTEL_* in the shell silently overrides the
    # YAML. Logging what was actually resolved keeps "how was this run
    # configured" answerable from the run's own log either way.
    resolved = ", ".join(
        f"{field}={getattr(config, field)!r}"
        for field in _ENV_FIELD_MAP
        if hasattr(config, field)
    )
    logger.info(
        "nemo-lens telemetry initialised (algorithm=%s, exporting=%s, run_id=%s, "
        "service_name=%s, %s)",
        algorithm,
        handle.is_exporting,
        config.run_id,
        config.service_name,
        resolved,
    )
    return handle


#: Resource key naming which worker group a process belongs to. Written only
#: here; callers pass ``worker_group=`` rather than the key.
_WORKER_GROUP_ATTR = "rl.worker_group"


def _worker_resource_attributes(
    worker_group: Optional[str],
    extra: Optional[dict[str, Any]],
) -> dict[str, Any]:
    """Build resource attributes identifying this worker process.

    ``RANK`` is group-local — the policy group and the generation group each
    number their workers from zero — so ``nv.dl.rank`` alone cannot tell their
    spans apart. :data:`_WORKER_GROUP_ATTR` carries the group's ``name_prefix``
    (``lm_policy``, ``vllm_policy``, ...), which ``RayWorkerGroup`` exports as
    ``NRL_WORKER_GROUP``. An explicit *worker_group* wins over the environment,
    for the actors built outside ``RayWorkerGroup``, which nothing sets it for.
    Explicit ``extra`` attributes win over both.
    """
    attrs: dict[str, Any] = {
        _CAMPAIGN_STAGE_ATTR: os.environ.get(_CAMPAIGN_STAGE_ENV, "").strip()
        or _DEFAULT_CAMPAIGN_STAGE
    }
    group = worker_group or os.environ.get(WORKER_GROUP_ENV, "").strip()
    if group:
        attrs[_WORKER_GROUP_ATTR] = group
    if extra:
        attrs.update(extra)
    return attrs


def rl_telemetry_config() -> "NemoLensConfig":
    """NeMo-RL's telemetry settings, as the driver exported them to the env."""
    from nemo.lens import NemoLensConfig

    return NemoLensConfig.from_env(
        prefix=_OTEL_PREFIX, fallback_prefix=_OTEL_FALLBACK_PREFIX
    )


def job_resource_attributes() -> dict[str, str]:
    """Job-level attributes a child process RL spawns cannot set for itself.

    The campaign stage and run uuid, so the child's spans correlate to this run;
    everything per-process is left for the child to determine.
    """
    from nemo.lens import derive_nv_dl_run_uuid
    from nemo.lens.semconv import NV_DL_RUN_UUID

    attrs: dict[str, str] = {
        _CAMPAIGN_STAGE_ATTR: os.environ.get(_CAMPAIGN_STAGE_ENV, "").strip()
        or _DEFAULT_CAMPAIGN_STAGE,
    }
    if run_id := rl_telemetry_config().run_id:
        attrs[NV_DL_RUN_UUID] = derive_nv_dl_run_uuid(run_id=run_id)
    return attrs


def init_telemetry_worker(
    rank: Optional[int] = None,
    world_size: Optional[int] = None,
    worker_group: Optional[str] = None,
    resource_attributes: Optional[dict[str, Any]] = None,
) -> Optional["TelemetryHandle"]:
    """Initialise telemetry inside a Ray actor (call once per worker process).

    Reads the ``NEMO_RL_OTEL_*`` env propagated from the driver via the Ray
    ``runtime_env``. ``rank`` / ``world_size`` default to the ``RANK`` /
    ``WORLD_SIZE`` env vars the worker was launched with, and are recorded as
    ``nv.dl.rank`` / ``nv.dl.world_size`` resource attributes.

    Every worker that gets here exports, and ``telemetry.enabled`` is
    job-wide, so it cannot keep some ranks quiet while others export.
    Narrowing down is a downstream decision: filter on ``nv.dl.rank`` in the
    collector.

    Args:
        rank: This process's rank. Defaults to the ``RANK`` env var.
        world_size: Size of this process's group. Defaults to ``WORLD_SIZE``.
        resource_attributes: Extra resource attributes for this process.

    Never raises: a worker must not fail a training run over optional
    observability. The driver resolves the same config before any worker
    starts, so a misconfiguration is already reported once, from the one
    process whose log the user is reading — rather than once per worker.

    Returns the :class:`TelemetryHandle`, or ``None`` if telemetry is disabled
    or setup failed. Idempotent per process.
    """
    global _TELEMETRY_HANDLE, _TELEMETRY_INITIALISED
    if _TELEMETRY_INITIALISED:
        return _TELEMETRY_HANDLE
    _TELEMETRY_INITIALISED = True

    if not telemetry_enabled_in_env():
        return None

    # Deliberately broad: everything from here on is best-effort, so that a bad
    # exporter endpoint or a malformed RANK cannot take a training worker down.
    try:
        from nemo.lens import NemoLensConfig, setup_telemetry

        # Imported for the side effect: registers NeMo-RL's span groups, which
        # the spec in the config below resolves against.
        import nemo_rl.telemetry.span_groups  # noqa: F401

        if rank is None:
            rank = int(os.environ.get("RANK", "0"))
        if world_size is None:
            world_size = int(os.environ.get("WORLD_SIZE", "1"))

        config = NemoLensConfig.from_env(
            prefix=_OTEL_PREFIX,
            fallback_prefix=_OTEL_FALLBACK_PREFIX,
        )
        if not config.enabled:
            return None

        attrs = _worker_resource_attributes(worker_group, resource_attributes)
        attrs.update(
            _process_attributes(rank=rank, world_size=world_size, run_id=config.run_id)
        )

        handle = setup_telemetry(config, resource_attributes=attrs)
        logger.info(
            "nemo-lens worker telemetry initialised (group=%s, rank=%s/%s, exporting=%s)",
            os.environ.get(WORKER_GROUP_ENV, "?"),
            rank,
            world_size,
            handle.is_exporting,
        )
    except Exception:
        logger.warning(
            "nemo-lens: worker telemetry setup failed; continuing without it",
            exc_info=True,
        )
        return None
    else:
        _TELEMETRY_HANDLE = handle
        return handle


#: Set once ``instrument_aiohttp_client`` has patched the client, so a second
#: call is a no-op. The upstream instrumentor warns and skips on re-entry, and
#: an actor that spins up more than once would otherwise log that warning on a
#: path where nothing is wrong.
_AIOHTTP_INSTRUMENTED = False


def instrument_aiohttp_client() -> bool:
    """Make outgoing ``aiohttp`` requests carry the caller's trace context.

    The NeMo-Gym rollout path leaves this process over HTTP from inside Gym's
    own client, so there is no request NeMo-RL can add a header to. Patching the
    client library instead means every request Gym makes is stamped with a W3C
    ``traceparent`` taken from the ambient context, which is what lets a Gym
    server running :func:`nemo.lens.contrib.fastapi.instrument_fastapi` continue
    the trace rather than start one.

    Call after worker telemetry is up and before any ``ClientSession`` exists --
    the instrumentor patches the class, so sessions built earlier keep the
    unpatched behaviour.

    Returns:
        Whether the client is instrumented. ``False`` when telemetry is off, or
        when the optional dependency is missing -- neither is fatal, because
        losing the Gym half of a trace is not a reason to fail a rollout.
    """
    global _AIOHTTP_INSTRUMENTED
    if _AIOHTTP_INSTRUMENTED:
        return True
    if get_telemetry_handle() is None:
        return False
    try:
        from nemo.lens.contrib.aiohttp import instrument_aiohttp_client as _instrument

        _instrument()
    except ImportError:
        # nemo-lens[aiohttp] pulls this in, so it is present in a normal
        # install. Reachable when lens is pinned without the extra.
        logger.warning(
            "nemo-lens: aiohttp instrumentation unavailable, so NeMo-Gym HTTP "
            "calls will start their own traces; install nemo-lens[aiohttp]",
        )
        return False
    except Exception:
        logger.warning(
            "nemo-lens: aiohttp instrumentation failed; continuing without it",
            exc_info=True,
        )
        return False
    else:
        _AIOHTTP_INSTRUMENTED = True
        return True


def traced_worker_init(span_name: str, **attributes: Any) -> Callable[[_F], _F]:
    """Decorate a worker ``__init__`` so its model load lands in a span.

    Training workers build and shard the model inside ``__init__``, which on a
    large checkpoint is the longest single phase of a run's startup. Without
    this the time is real but unattributed: the driver's ``rl.setup.workers``
    span covers it as one block, and nothing says what the worker was doing.

    Initialises worker telemetry before the body runs. A worker normally calls
    :func:`init_telemetry_worker` itself a few lines into ``__init__``, but a
    span cannot open before its provider exists, so the decorator hoists that
    call ahead of the constructor; the body's own call then returns the handle
    already made, being idempotent per process.

    A ``None`` handle -- telemetry off, or its setup failed -- runs the
    constructor untouched. That is also what keeps this safe when ``nemo.lens``
    is absent: the span imports below are reached only once a handle exists,
    which cannot happen without lens, so an install without it neither imports
    nor pays for any of this.

    The span belongs to the ``model_init`` umbrella and so carries no
    ``rl.bucket``: it is startup rather than a phase of a training step, and
    the goodput rollup measures steps.
    """

    def decorate(fn: _F) -> _F:
        @functools.wraps(fn)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            if init_telemetry_worker() is None:
                return fn(*args, **kwargs)

            from nemo_rl.telemetry.instrumentation import umbrella_span
            from nemo_rl.telemetry.span_groups import RLSpanGroup

            with umbrella_span(RLSpanGroup.U_MODEL_INIT, span_name, **attributes):
                return fn(*args, **kwargs)

        return cast(_F, wrapper)

    return decorate


def get_telemetry_handle() -> Optional["TelemetryHandle"]:
    """Return the process-global telemetry handle (``None`` if uninitialised).

    Named for the handle rather than the telemetry because callers reach through
    it -- ``.tracer``, ``.meter``, ``.is_exporting`` -- rather than using the
    return value as a value.
    """
    return _TELEMETRY_HANDLE


def shutdown_telemetry(timeout_ms: int = 5000) -> None:
    """Flush and shut down telemetry providers, returning within *timeout_ms*.

    Call on the driver at job end, and in each Ray actor's ``shutdown``: span
    and metric processors buffer in the background, so an actor that exits
    without flushing silently drops whatever it had not exported yet. A no-op
    when this process never initialised telemetry.

    The budget is enforced here rather than passed down, because nothing below
    honours it. ``TelemetryHandle.shutdown`` forwards ``timeout_ms`` to
    ``force_flush(timeout_millis=...)``, and the SDK's ``BatchProcessor``
    accepts that argument and then drains the whole queue regardless; the
    ``provider.shutdown()`` calls that follow take no timeout at all and fall
    back to the SDK's own 30s. Four unbounded calls in total. Against an
    unreachable collector each buffered batch is retried with exponential
    backoff, so the cost scales with the queue: 3k spans took 36s under a 5s
    budget when measured.

    That mattered because callers size their own timeouts on this one --
    ``_flush_collector_telemetry`` in async GRPO allows 15s for a 3s quiesce
    plus "its 5s export", then ``ray.kill``s the collector when the budget
    blows, dropping the last rollout spans the flush exists to save.

    So: run the flush on a daemon thread and stop waiting at the deadline. A
    flush that overruns is abandoned rather than joined, which loses the same
    spans an unreachable collector was going to lose anyway, and being a daemon
    it never holds up process exit.
    """
    # Deferred to break the cycle: host_memory reads get_telemetry_handle from
    # this module.
    from nemo_rl.telemetry.host_memory import stop_host_memory_monitoring

    # Called before the early return below, and before the flush: the monitor
    # records through the providers this is about to shut down, so leaving it
    # sampling would have it writing into a closed meter for a whole interval.

    stop_host_memory_monitoring()

    global _TELEMETRY_HANDLE
    handle = _TELEMETRY_HANDLE
    if handle is None:
        return
    # Cleared before the flush, not after: a second caller should return at once
    # rather than queue behind an export that is already overrunning, and the
    # handle's own _shutdown_done guards the underlying providers.
    _TELEMETRY_HANDLE = None

    def _flush() -> None:
        try:
            handle.shutdown(timeout_ms=timeout_ms)
        except Exception:
            logger.warning("nemo-lens: error during telemetry shutdown", exc_info=True)

    flusher = threading.Thread(target=_flush, name="nemo-lens-shutdown", daemon=True)
    flusher.start()
    flusher.join(timeout_ms / 1000)
    if flusher.is_alive():
        logger.warning(
            "nemo-lens: telemetry flush exceeded %dms and was abandoned; "
            "buffered spans and metrics may be lost. Usually means the OTLP "
            "endpoint is unreachable.",
            timeout_ms,
        )

    # Spans opened after this point would be built at full cost and then dropped
    # by the shut-down processor, which also logs per span. Nothing should be
    # emitting this late, but the paths that could are ordered by convention
    # rather than enforcement, so close the gate instead of relying on it.
    try:
        from nemo.lens.state import set_enabled_span_groups

        set_enabled_span_groups(frozenset())
    except (ImportError, AttributeError):
        logger.warning("nemo-lens: could not clear enabled span groups", exc_info=True)
