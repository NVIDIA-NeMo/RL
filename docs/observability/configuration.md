# Configuration

Telemetry is configured by the `telemetry:` block of your run config. Keep it there: a run's telemetry settings should be recoverable from the file that describes the run, not from whatever happened to be in a shell.

Two things do belong in the environment, because they describe *where* you are running rather than *what* you are measuring: the standard [`OTEL_EXPORTER_OTLP_*`](#standard-otel-sdk-variables) endpoint/protocol/headers, and `OTEL_SERVICE_NAME`.

## The `telemetry:` config block

`telemetry:` is an optional top-level field of every algorithm's `MasterConfig`. It is **documented here, not baked into the exemplar configs** — add it to your own run config.

```yaml
telemetry:
  enabled: true               # master switch; when false, every site is a ~0-cost no-op
  service_name: nemo-rl       # service.name reported to the backend
  span_groups: per_step       # preset (default | per_step | all) or a comma-separated group list
  traces_enabled: true        # emit trace spans
  metrics_enabled: true       # emit the rl.* metric instruments
  logs_enabled: false         # bridge Python logging to OTel logs (trace-correlated)
  exporter: otlp              # otlp | console
  vllm_native_tracing: false  # opt in to vLLM's own OTLP tracing (gRPC by default, one span per request — see vllm-tracing.md)
```

The defaults above are the field defaults of `TelemetryConfig` (`nemo_rl/telemetry/config.py`). The endpoint, headers, and protocol are **not** in this block — they come from the standard `OTEL_EXPORTER_OTLP_*` env vars (see below).

### Default on, but only where there is somewhere to send it

`enabled` defaults to true, so a run on a cluster whose `OTEL_EXPORTER_OTLP_*` environment is already set is instrumented without any `telemetry:` block at all — which is the point, since the block is not in the exemplar configs.

That default is paired with a check in `init_telemetry_driver`: if the exporter is `otlp` and **none** of `OTEL_EXPORTER_OTLP_ENDPOINT`, `..._TRACES_ENDPOINT`, `..._METRICS_ENDPOINT`, or `..._LOGS_ENDPOINT` is set, telemetry turns itself back off and logs one line saying so. Without it the SDK would fall back to `http://localhost:4317` and a laptop or CI run that never asked for telemetry would pay a connection retry per batch and then block on the shutdown flush until it timed out.

Writing `enabled: true` yourself (or setting `NEMO_RL_OTEL_ENABLED`) is read as an explicit opt-in: the run is initialised regardless, and a missing endpoint is a warning rather than a veto. `exporter: console` needs no endpoint and is never affected. The verdict is projected into `NEMO_RL_OTEL_ENABLED` so workers, which cannot repeat the check, reach the same conclusion.

`span_groups` defaults to `per_step` because the `step` group is what makes a run legible — without it nothing covers the step itself and a per-step goodput breakdown has no denominator. Every group in that preset emits a bounded number of spans per step, so volume tracks step count rather than dataset size. Drop to `default` for run-level spans only.

Every process that enables telemetry exports — driver, workers, and singleton actors alike. There is no rank-filtering setting; see [Which ranks export](#which-ranks-export).

`service_name` maps onto the standard `OTEL_SERVICE_NAME` (lens reads it unprefixed), so setting either works.

For the full config model, field semantics, and validation rules, see [lens: configuration](https://github.com/NVIDIA-NeMo/Lens).

### How the settings reach the workers

Ray actors do not inherit the driver's Python objects, so on the driver `init_telemetry_driver` projects the block into `NEMO_RL_OTEL_*` environment variables *before* `init_ray()`; the resulting environment is snapshotted into the Ray `runtime_env` and every worker rebuilds the same config from it.

These variables are a transport, not a second configuration interface. They are listed here so that a `NEMO_RL_OTEL_*` name in a log or a `ps` output is recognisable, and because two of them have no `telemetry:` equivalent:

| Variable | Meaning |
|---|---|
| `NEMO_RL_OTEL_RUN_ID` | Correlates the driver and every worker to one run. Generated from `SLURM_JOB_ID` or a random hex string when unset. |
| `NEMO_RL_OTEL_USER_ID` | Optional user/team label, read by lens. |

The projection uses `os.environ.setdefault`, so a variable already present in the environment wins over the YAML value. That is deliberate for the two above, which a job scheduler supplies. For every other setting, prefer the config: a NeMo-RL toggle set in a shell leaves no trace of who set it or why, and splits a run's configuration between a file and an environment with nothing recording which half came from where. The resolved settings are logged once at init for exactly this reason, and a hydra-style `++telemetry.<field>=<value>` override covers the one-off case without leaving the config record.

## Standard OTel SDK variables

Endpoint, protocol, and headers are honoured by the OTel SDK directly:

| Variable | Example |
|---|---|
| `OTEL_SERVICE_NAME` | `nemo-rl` |
| `OTEL_EXPORTER_OTLP_ENDPOINT` | `http://localhost:4317` |
| `OTEL_EXPORTER_OTLP_PROTOCOL` | `grpc` or `http/protobuf` |
| `OTEL_EXPORTER_OTLP_HEADERS` | `<header>=<value>,<header>=<value>` (e.g. auth headers your backend requires) |

Pick the protocol to match your backend: a local collector or Jaeger typically speaks gRPC on `:4317`; a direct-to-SaaS OTLP endpoint typically speaks `http/protobuf` on `:443`. See [Observability Stack](observability-stack.md).

## Which ranks export

**Every process that enables telemetry exports.** nemo-lens has no notion of rank: it does not select among ranks and does not sample by rank, so NeMo-RL has no `export_strategy`, `export_rank`, `export_sample_rate`, or `sampler_enabled` setting. Each process instead labels itself, and narrowing the fleet down is a decision you make with those labels:

- **Filter in the collector.** Every span and metric carries `nv.dl.rank` and `nv.dl.world_size` as resource attributes. Drop or keep whichever ranks you want in an OpenTelemetry Collector processor — the collector is also the only place that sees the whole fleet at once, which is where a policy about it belongs.
- **There is no per-rank switch.** `telemetry.enabled` is one job-wide value that every worker inherits through the Ray `runtime_env`, so it cannot keep some ranks quiet while others export. Filter on `nv.dl.rank` in the collector instead. Setting it false does disable the whole job cheaply — a process with telemetry off gets an empty span-group set, so `is_span_group_enabled()` is `False` everywhere and no span objects are created at all.

`RANK` is **group-local**: the policy group and the generation group each number their workers from zero, so `nv.dl.rank` is only unambiguous together with the `rl.worker_group` attribute that names which group it belongs to. Filter on the pair.

If you previously set `export_strategy` or one of its companions, the key still parses — `TelemetryConfig` allows extra keys — but it no longer does anything. It is not projected into the worker environment either, so nothing downstream reads it.

## Run identification

Every run gets an id that flows to all backends as the **`nemo.run.id`** resource attribute, shared by the driver and every worker. Note the spelling: `run_id` is the config field you set, `nemo.run.id` is the attribute key lens emits and the one your backend indexes.

**Priority order:**

1. `NEMO_RL_OTEL_RUN_ID` (explicit, highest priority).
2. `SLURM_JOB_ID` (auto-detected on SLURM clusters).
3. Auto-generated 12-character hex id (fallback).

The run id is written to the environment on the driver **before** `init_ray()`, so every worker inherits the same value and correlates to the same run. This is also how vLLM's native spans are correlated back to the RL run — see [vLLM Tracing](vllm-tracing.md).

Filter by `nemo.run.id` in your backend to isolate a specific run.

## Resource attributes

Each process sets stable-for-the-run values on its OTel `Resource` — `init_telemetry_driver` on the driver, `init_telemetry_worker` in each Ray actor — so they appear on every span/metric as backend "Process" tags:

| Attribute | Source |
|---|---|
| `nemo.run.id` | the run id resolved above (`NEMO_RL_OTEL_RUN_ID` / `SLURM_JOB_ID` / generated). Emitted by lens from the `run_id` config field — see [Run identification](#run-identification) |
| `nv.dl.campaign.stage` | the lifecycle stage this run occupies: `SFT` for `sft` and `sft_v2`, `RM` for `rm`, `RL` for everything else including DPO. Set by every NeMo-RL process, driver and worker, so a backend collecting several stages of a model's lifecycle (pretrain → SFT → RL) can select one stage without matching on service names |
| `rl.algorithm` | the `algorithm="<algo>"` passed to `init_telemetry_driver` |
| `rl.model` | `policy.model_name` |
| `nemo.precision` | `policy.precision` |
| `nv.dl.provider.name` | always the literal `nemo-rl`: which training framework produced the telemetry, for a backend collecting several. Separate from the service name, which a user may rename |
| `nv.dl.run.uuid` | lens's `derive_nv_dl_run_uuid` over the run id — a uuid5, not the raw id, which is reported separately as `nemo.run.id`. A backend joining RL runs to Megatron ones groups on the derived value, so the raw id under this key would match nothing |
| `nv.dl.topology.size.tp` | TP size, read from whichever backend `policy.megatron_cfg.enabled` selects. Every config carries both blocks populated and only the live one is read, so a disabled `megatron_cfg` never contributes |
| `nv.dl.topology.size.pp` | PP size, read from whichever backend is enabled (`megatron_cfg.pipeline_model_parallel_size` or `automodel_cfg.pipeline_parallel_size`) |
| `nv.dl.training.config.global_batch_size` | `policy.train_global_batch_size` |
| `nv.dl.training.config.micro_batch_size` | `policy.train_micro_batch_size` |
| `nv.dl.training.config.sequence_length` | `policy.max_total_sequence_length` |
| `nv.dl.training.config.optimizer` | on Megatron `policy.megatron_cfg.optimizer.optimizer` (`adam`), otherwise `policy.optimizer.name` (`torch.optim.AdamW`) — the backends both spell it and store it differently, and only the enabled one is read |
| `nv.dl.training.config.recompute_granularity` | Megatron runs only: `policy.megatron_cfg.recompute_granularity`, and only when `activation_checkpointing` is on. Megatron ignores the granularity otherwise, so reporting it would describe recompute that is not happening |
| `nv.dl.training.target.train_iters` | `<algo>.max_num_steps`, when positive. This is the configured cap, not a prediction: many configs set a placeholder (`grpo_math_1B` uses `1000000` with `max_num_epochs: 1`) and stop earlier on epochs. Looked up by algorithm name, so an entry point that keeps its settings under a differently named section reports no target at all — `sft_v2` reads `master_config.sft`, and omits this. `rm` spells "train for one epoch" as `-1`, which is omitted rather than reported as a target |
| `nv.dl.software.torch`, `.cuda`, `.nccl` | versions as loaded in the process that opened the span, not as pinned in the lockfile — they are per process, so filter on `rl.worker_group` to read one backend's versions. CUDA and NCCL are omitted on a CPU-only build. SGLang and TRT-LLM workers do not report versions yet |
| `nv.dl.software.transformer_engine` | the installed distribution's version, read from package metadata rather than by importing it — importing transformer-engine loads its PyTorch extension in every process that sets up telemetry. Omitted when it is not installed, which is every process except Megatron and Automodel workers: its absence on a driver, controller or vLLM span does not mean the run lacked TE |
| `nv.dl.rank`, `nv.dl.world_size` | this process's rank and group size (`RANK` / `WORLD_SIZE`, or `0` / `1` for the driver and singleton actors) |
| `nv.dl.local_rank` | worker processes only: `LOCAL_RANK`, which `RayWorkerGroup` exports beside `RANK` as the worker's bundle index in its placement group. Node-local only when each node has its own placement group — a generation backend spanning nodes requests a single unified one (SGLang always; vLLM, TRT-LLM and Megatron when their parallelism crosses nodes) and the index then runs across nodes. Not a physical device index either, since Ray gives each worker its own `CUDA_VISIBLE_DEVICES` |
| `rl.worker_group` | worker processes only: the worker group's `name_prefix` (`lm_policy`, `vllm_policy`, ...), from `NRL_WORKER_GROUP`. The `NemoGym` actor reports the literal `nemo_gym` — it is built from the environment registry rather than by `RayWorkerGroup`, so nothing sets the env var for it |

The config-derived rows are driver-only: a worker is handed the propagated environment, not the `MasterConfig`. Attribute construction is best-effort: a missing config key simply omits that attribute; it never raises. Plus auto-detected host / GPU / SLURM / Kubernetes attributes from lens's resource detection.

Shared `nv.dl.*` keys are taken from `nemo.lens.semconv` rather than written as strings, so a typo is an `ImportError` instead of silent data loss. Note the two spellings of the parallelism sizes: `nv.dl.topology.size.*` is the resource-scoped one and the `dl.tensor_parallel.*` family is the span and metric spelling of the same quantity. That split is a convention this repo keeps, not something lens checks — `normalize_resource_attributes` runs only over the attributes lens derives from `OTEL_RESOURCE_ATTRIBUTES`, and the `resource_attributes` RL passes in are merged as they are. Either spelling would arrive intact, so the wrong one is a silently misnamed series rather than a failure.

Lens also declares `nv.dl.topology.size.dp`, which NeMo-RL does not report. RL configures no data-parallel size, so it could only be derived by dividing the cluster's GPU count by the model-parallel sizes — and that assumes the policy owns every GPU in the cluster. A reward model with its own `resources` block, distillation teachers, expert parallelism and non-colocated generation each leave the policy fewer, and the division comes out too high rather than failing. Read the worker's device mesh if you need the real number.

## Typical configurations

Each example puts the NeMo-RL settings in the config and only the destination in the environment. The `++` form is a hydra-style CLI override: it is applied to the config and echoed into the run's log, so a one-off stays as traceable as an edit to the YAML.

### Console exporter (no backend)

```bash
uv run examples/run_grpo.py --config examples/configs/grpo_math_1B.yaml \
  ++telemetry.enabled=true ++telemetry.exporter=console
```

Spans and metrics print to stdout — a quick dry run with no backend to stand up.

### Direct to an OTLP backend (http/protobuf)

```bash
export OTEL_EXPORTER_OTLP_ENDPOINT=https://<your-otlp-endpoint>:443
export OTEL_EXPORTER_OTLP_PROTOCOL=http/protobuf
export OTEL_EXPORTER_OTLP_HEADERS="<header>=<value>"   # any auth headers your backend requires
uv run examples/run_grpo.py --config examples/configs/grpo_math_1B.yaml \
  ++telemetry.enabled=true
```

See [Observability Stack](observability-stack.md) for the full backend-export setup.

### Per-step granularity

```yaml
telemetry:
  enabled: true
  span_groups: per_step
```

```bash
export OTEL_EXPORTER_OTLP_ENDPOINT=http://localhost:4317
```

`per_step` adds the per-step phases (rollout, generation, reward, advantage, policy update) on top of the run-level `job` span, so the whole run is one trace. See [Span Groups](span-groups.md).
