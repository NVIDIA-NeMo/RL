---
title: "Dynamo serving for vLLM and Megatron generation"
---
SingleController runs (`examples/run_grpo_single_controller.py`) with non-colocated vLLM generation can serve their rollouts through [Dynamo](https://github.com/ai-dynamo/dynamo)'s OpenAI frontend and KV-aware router. Add one line:

```yaml
policy:
  generation:
    backend: vllm
    dynamo: true
```

The same NeMo RL vLLM workers run the same engines, with the same refit transports, pause and resume, quantization, speculative decoding and metrics.
Each engine also registers with a managed `dynamo.frontend`, and NeMo RL's own rollouts (`generate_async`) go through that frontend, so each request lands on the engine that already holds most of its prompt's KV cache. The few settings Dynamo cannot serve fail at startup; see [Not supported](#not-supported).

The Megatron backend can also serve its rollouts through the same frontend, split into prefill and decode engines; see [Run Megatron prefill/decode engines under the SingleController](#run-megatron-prefilldecode-engines-under-the-singlecontroller).

See the [Dynamo integration design](/design-docs/dynamo-integration) for how the engines are hosted and why Dynamo upgrades and vLLM bumps stay independent.

## What happens at startup

With `dynamo: true`:

- `vllm_cfg.async_engine` is turned on, because Dynamo drives the engine's `AsyncLLM`. Settings Dynamo does not serve are rejected at startup; see [Not supported](#not-supported).
- The driver starts etcd and NATS. Each `dynamo.frontend` runs on a generation node, from a small Ray actor, in the vLLM workers' own venv, so it is the same ai-dynamo release.
- Each engine turns on vLLM's KV-cache events for `router_mode: kv` and registers with the frontends from inside its own worker process. Setup waits until every frontend routes to every engine.
- With NeMo-Gym (`vllm_cfg.expose_http_server: true`), each frontend starts its render workers at launch and builds them while the engines load, from the settings one engine sends before it loads. Gym's first calls then do not wait for them. Other runs start none.
- vLLM publishes KV-cache events only for blocks its prefix cache stores. With `vllm_cfg.enable_prefix_caching: false`, the engines publish none, and the KV router routes on load alone.
- With `vllm_cfg.expert_parallel_size > tensor_parallel_size`, each vLLM data-parallel rank of an expert-parallel group is an engine of its own behind the frontends, as it is natively. Those engines publish their KV-cache events on a TCP port of their node's IP, which vLLM reads from `VLLM_HOST_IP` or, when that is unset, from the node's default route. If you set `VLLM_HOST_IP`, set it per node, in the environment that node's Ray workers start with: a value exported where the run is launched or set in `vllm_cfg.env_vars` reaches every node, and an engine cannot bind another node's address.
- Shutdown stops the services after the engines.

## Configure

`dynamo: true` is a complete configuration. `policy.generation.dynamo_cfg` only tunes the frontend and registration. Its fields and defaults live in `nemo_rl/models/generation/dynamo/config.py`, and [`examples/configs/grpo_math_1B_dynamo_single_controller.yaml`](https://github.com/NVIDIA-NeMo/RL/blob/main/examples/configs/grpo_math_1B_dynamo_single_controller.yaml) shows them all:

| Key | Default | Meaning |
|---|---|---|
| `startup_timeout_s` | 600 | Bounds service start-up and engine registration |
| `request_timeout_s` | null | Deadline for one NeMo RL rollout through the frontend. null waits as long as generation takes, as native does; on the SingleController, `async_rl.rollout_failure.native.generation_timeout_s` bounds both paths |
| `frontend_args.router_mode` | `kv` | Frontend routing policy |
| `frontend_args.session_affinity_ttl_secs` | 300 | Keeps a NeMo-Gym token-capture rollout on one engine while it is idle for up to this many seconds; null disables it |
| `frontend_args.session_affinity_max_entries` | 16,777,216 | Most sessions the frontends hold at once, across all of them; a new one past it gets HTTP 529. Entries are allocated as sessions start, so a high cap costs nothing until it is used |
| `frontend_args.num_frontends` | 1 | Frontends, each with its own router, spread round-robin over the generation nodes. More than one adds `--router-replica-sync`: with `router_mode: kv`, each router then sees the requests the others have in flight; the other router modes balance only the requests of their own frontend. NeMo-Gym keeps each session on one frontend, and NeMo RL's own rollouts pick one at random. With more than one, NeMo RL sets NeMo-Gym's `route_around_failing_endpoints` and `endpoint_connection_retry_timeout_s: 60` on the policy model, unless the recipe sets them: a frontend that stops answering loses its sessions to the others instead of holding their calls forever |
| `frontend_args.render_workers` | 8 | Processes in each frontend that render NeMo-Gym's chat calls and build their replies; every Gym call that frontend serves shares them. Each holds its own tokenizer and processor, about 1.7–2.3 GB. On one Grace core of a GB200, one serves about 640 single-turn calls/s, 45 for a 21K-token agentic history (22 with its prefix splice), or 200 with 1–4 images. Agentic NeMo-Gym runs with long histories need more: Gym renders each turn twice (the measure call and the call), and in a SWE run with 30-100K-token histories and 2,048 rollouts in flight on four engines, one frontend with 8 held calls 19 s on average before an engine got them, while `num_frontends: 4` with 16 each brought the time between turns back to the native endpoint's (under 2 s, tool time included) |
| `frontend_args.extra_cli_args` | `[]` | Extra `dynamo.frontend` flags. `--dyn-chat-processor`, `--dyn-chat-processor-config` and `--custom-jinja-template` are rejected: NeMo RL renders chat itself. A flag the managed runtime already sets is rejected too |
| `frontend_args.extra_env` | `{}` | Extra frontend environment, for settings Dynamo reads only from the environment, such as `DYN_TCP_LISTEN_BACKLOG` and `DYN_FRONTEND_FD_LIMIT_TARGET`. A frontend holds two sockets per call in flight, so it serves at most half its open-file limit at once. NeMo RL sets `DYN_FRONTEND_FD_LIMIT_TARGET` to 65,536 (about 32,000 calls); a higher value here raises the limit further, up to the hard limit. Variables the runtime manages are rejected |

With `vllm_cfg.enable_vllm_metrics_logger` on, the SingleController's telemetry also logs `rollout/throughput/dynamo_frontend_requests_queued` and `rollout/throughput/dynamo_frontend_requests_inflight`: the calls waiting in the frontends for their first response and the calls in flight, summed over the frontends. Each frontend's own counts are logged as `rollout/throughput/dynamo_frontend_<i>_requests_queued` and `..._inflight`, where `<i>` is the frontend's place in the `[Dynamo] frontends, by index` line of the driver log. A call that waits in a frontend is in no engine's vLLM metrics.

With `telemetry.vllm_native_tracing` on, NeMo RL also turns on Dynamo's trace export (`OTEL_EXPORT_ENABLED`) in the frontends and the vLLM workers. vLLM's request span then joins the trace of the frontend's request span, and Dynamo exports its own frontend and engine spans to the same collector, which it reads from the same `OTEL_EXPORTER_OTLP_*` variables. The frontend continues the caller's trace only when it accepts the call's `traceparent`: Dynamo 1.8.0.dev20261117 ignores one whose trace flags are `03`, which NeMo-Gym sends, and starts a new trace ([ai-dynamo/dynamo#19106](https://github.com/ai-dynamo/dynamo/issues/19106)).

The etcd and nats-server binaries are found in `NEMO_RL_DYNAMO_BIN_DIR` when it is set (the image sets it to `/opt/dynamo/bin`), and on `PATH` otherwise.

## Which requests go through the frontend

| Request | Path |
|---|---|
| `generate_async` on text token prompts, router replay (R3) included | Frontend (KV-aware); the engine samples and assembles it exactly as native `generate_async` does |
| NeMo RL's own multimodal rollouts | Native shard dispatch. Those rollouts send media to the engine directly rather than as OpenAI content |
| `generate_text_async`, which evaluation uses | Native shard dispatch |
| NeMo-Gym's chat calls | Frontend, rendered by NeMo RL's chat engine with the native server's code. See [NeMo-Gym](#nemo-gym) |

A rollout through the frontend has the same `GenerationOutputSpec` as the native path: token IDs, log probabilities, truncation, routed experts with their `r3_routed_experts_*` counts, and `gen_leader_worker_idx`. Both paths build it with `nemo_rl/models/generation/vllm/request_pipeline.py`.

## NeMo-Gym

NeMo-Gym's policy model calls the frontend. Setup turns on Gym's Dynamo dialect (`dynamo_frontend` in Gym's [`vllm_model`](https://github.com/NVIDIA-NeMo/Gym/tree/main/responses_api_models/vllm_model) config). The frontend takes only OpenAI fields plus `nvext`, so Gym sends the native request's extra fields (`ng_capture`, `required_prefix_token_ids`), vLLM's `priority` (`policy.generation.vllm_cfg.prioritize_later_turns`; the engine ages it with `turn_priority_aging_s` as the native endpoint does), and `ng_measure` for the measure call it makes in place of `/tokenize`, in one `nemo_rl:gym:` annotation, and reads the call's token fields (`prompt_token_ids`, `generation_token_ids`, `generation_log_probs`, `routed_experts`, `ng_commit_coords`) from `nvext.nemo_rl`.

The frontend serves chat with NeMo RL's chat engine instead of Dynamo's own renderer and parsers (it is the frontend's custom chat processor). Each call takes the native server's steps, with the native server's code:

1. In the frontend, a render-pool process renders the call with the engine's own tokenizer, template, processor and `vllm_cfg` chat settings (parser plugins included), which each engine publishes when it registers. It also decides how a token-capture call's prefix is served.
2. The chat engine checks on-policy sampling, reads a captured prefix from TQ, splices the prefix into the render, clamps the output budget to the context, and routes the final token IDs through the KV router.
3. On the engine, the adapter renders a call with media again to process its media, snapshots the media, begins the call's capture, generates with the `SamplingParams` the native server builds, and stages the call in one TQ write. Only the commit coordinates travel back.
4. A render-pool process builds the reply with vLLM's reasoning and tool parsers.

`tests/unit/models/generation/test_gym_chat_path.py` sends the same calls down both paths and checks they run the same prompt and `SamplingParams` (but for the output mode below), stage the same record and return the same reply.

Where the behavior differs from the native endpoint:

- The frontend refuses more than 32 `stop` strings or 32 `stop_token_ids`, and vLLM request fields its own request type lacks (for example `structured_outputs`, `return_token_ids`, `truncate_prompt_tokens`, `chat_template`, and a top-level `priority`, which NeMo-Gym sends in its annotation), with HTTP 400.
- gpt-oss (Harmony) chat calls are refused with HTTP 400.
- A call that streams (`stream: true`) or asks for more than one choice (`n`) is refused with HTTP 400. The native endpoint serves both, and fails the capture of a streamed token-capture call. NeMo-Gym sends neither.
- The engine answers the frontend in pieces: the call's first token when vLLM generates it, then its tokens every 256, then the rest when the call ends. The first piece tells the frontend's router that the call's prefill is over, and each piece renews the call in the router's books, which drop a call 300 to 600 seconds after its last piece (`DYN_ROUTER_ACTIVE_REQUEST_EXPIRY_SECS`). vLLM runs the call with `output_kind` `DELTA` and a `stream_interval` of 256, where the native endpoint asks for `FINAL_ONLY`, and the adapter joins the outputs with vLLM's `RequestOutput.add`. With `vllm_cfg.flat_logprobs` on, that join rebuilds every position's entries.
- A call refused with a status other than 400 (a full queue's 503, for example) is answered with that status and the status's standard text. The engine's own message is only in the frontend's log. A 400 keeps its message, and a refused token-capture call is acknowledged in the `x-ng-capture-refused` header, both as on the native endpoint.
- A call with media is rendered twice: in the frontend for the prompt's token layout, and on the engine, which processes the media. The engine fails a call whose two renders give different token IDs, with HTTP 500. Keep vLLM's processor cache off (`vllm_kwargs.mm_processor_cache_gb: 0`, as the shipped VLM recipes set it; vLLM's default is on): every render worker and every engine has its own cache, and for a processor that sizes an image by the other images of its call (the Nemotron VL and Omni family) a cached image can keep a size a fresh render does not give it.
- With `router_mode: kv` and prefix caching on, a call with media is routed by its media as well as its token IDs. Images of one size render to the same token IDs, so the request tells the KV router which media items each block of the prompt holds, and the engines' KV-cache events name the same items. For this, vLLM gets a 64-bit ID in place of each media item's hash on every NeMo-Gym call with media: its prefix cache and encoder cache then tell media items apart by those 64 bits, where the native endpoint uses the whole hash.
- A call NeMo-Gym marks as untrained, such as an LLM judge's on the policy model, keeps its own sampling on the native endpoint, which reads the mark from the `x-ng-sampling: null` header. Dynamo's frontend does not forward that header, so NeMo RL's chat engine reads the mark from the `nemo_rl:gym:` annotation (`ng_sampling`). The pinned NeMo-Gym does not send it there yet: until it does, such a call is refused with HTTP 400 unless it matches the training or validation sampling. Give a judge that samples differently a model server of its own.

### Rollout recovery

`rollout_recovery.target_level: turn` and `prefix` work through Dynamo with no extra setting. With `prefix`, NeMo-Gym asks the generation backend to cut its running calls at each checkpoint, and re-sends each cut call after a restore.
Two things differ from the native endpoint:

- **Where the cut goes.** Gym sends the cut beside the URL its calls go to, which is a frontend, but the calls run in the engines. Each frontend takes the cut on its own port, as a Dynamo route extension, and sends it to every engine over Dynamo's request plane; each engine cuts the calls it holds, up to that frontend's deadline (`token_capture.control_timeout_s` from the cut's arrival there). A frontend runs at most 64 cuts at once, Dynamo's limit for one route, and refuses a further one with HTTP 529. Every worker process of a Gym policy-model server (its `num_workers`, in every shard and replica) sends its own cut to each frontend that holds its calls, so a frontend gets that many cuts at one checkpoint, whatever `num_frontends` is; past 64, the calls of the refused workers regenerate after a restore.
- **What the router sees for a resumed call.** The engine replaces the prompt the frontend sent with the call's saved tokens and generates the rest, and the frontend puts the saved text back in front of the reply. So the KV router scores that one call on a prompt without the saved tokens. A cut the engine cannot use is dropped and the call regenerates, as natively.

## Not supported

Startup rejects these with `dynamo: true`:

- `colocated.enabled: true`: a colocated engine sleeps while the policy trains, and the frontend would keep routing to it.
- `async_rl.generation_fleet_health.enabled`: the frontend picks engines itself, and a restarted shard does not register with it yet.
- `async_rl.generation_router`: each frontend already routes to the whole fleet.
- `bad_words` in `extra_body` or `sampling_overrides` on the policy model (`env.nemo_gym.policy_model.responses_api_models.vllm_model`): the frontend answers every request carrying it with HTTP 400. Startup checks only this overlay, not Gym's own YAMLs.
- `vllm_cfg.skip_tokenizer_init: true` with NeMo-Gym: the engine detokenizes the replies Gym's calls get through the frontend.
- `vllm_cfg.http_server_api_key_required`: the frontend serves the same engines on 0.0.0.0 and checks no bearer token.
- `vllm_cfg.http_api_server_count` above 1: NeMo-Gym's calls go through the Dynamo frontend, so the extra vLLM HTTP frontends would serve none of them. `frontend_args.render_workers` sets how many processes render chat calls behind Dynamo.
- `frontend_args.router_mode: direct`: it needs a worker ID on every request, and NeMo RL's rollouts name none.
- `dynamo: true` on a backend other than vLLM or Megatron, and a `dynamo_cfg` block without `dynamo: true`. The Megatron backend has its own limits; see [Run Megatron prefill/decode engines under the SingleController](#run-megatron-prefilldecode-engines-under-the-singlecontroller).

Per-sample `max_new_tokens_for_sample` caps ([GRPO guide](/guides/grpo)) are not supported either. Processors set them per sample at run time, so a rollout that carries one raises an error instead of being sent to the frontend.

## Build the image

ai-dynamo is part of the `vllm` extra, so every vLLM worker venv carries it.
`BUILD_DYNAMO=1` adds only the etcd and nats-server binaries, under `/opt/dynamo/bin`:

```bash
docker buildx build \
  --build-context nemo-rl=. \
  --build-arg BUILD_DYNAMO=1 \
  --target release \
  --file docker/Dockerfile \
  --tag registry.example.com/nemo-rl:dynamo \
  .
```

For a local checkout, install the binaries and keep the variable set for the runs that follow. The runtime looks for etcd and nats-server there, or else on `PATH`:

```bash
export NEMO_RL_DYNAMO_BIN_DIR="$PWD/venvs/dynamo-bin"
bash docker/dynamo/install.sh
```

## Run

Use any non-colocated SingleController vLLM recipe and add the switch:

```bash
uv run examples/run_grpo_single_controller.py \
  --config examples/configs/grpo_math_1B_megatron_single_controller.yaml \
  ++policy.generation.dynamo=true
```

[`examples/configs/grpo_math_1B_dynamo_single_controller.yaml`](https://github.com/NVIDIA-NeMo/RL/blob/main/examples/configs/grpo_math_1B_dynamo_single_controller.yaml) is the same run with every `dynamo_cfg` default spelled out.

## Run Megatron prefill/decode engines under the SingleController

The SingleController can also put NeMo RL's own Megatron inference engines
behind the Dynamo frontend, split into a prefill pool and a decode pool. This
is the Megatron backend with the same `dynamo: true` switch as the vLLM path
above; the vLLM-only sections above do not apply to it. Start from
[`examples/configs/grpo_math_1B_dynamo_pd_megatron_single_controller.yaml`](https://github.com/NVIDIA-NeMo/RL/blob/main/examples/configs/grpo_math_1B_dynamo_pd_megatron_single_controller.yaml)
and launch it with `examples/run_grpo_single_controller.py`. The config
boundary is:

```yaml
async_rl:
  recompute_kv_cache_after_weight_updates: false   # the engines keep their caches
policy:
  megatron_cfg:
    enabled: true            # the engines receive logical weights from the Megatron trainer
  generation:
    backend: megatron
    dynamo: true             # serve the engines through a managed Dynamo frontend
    refit_transport: null    # packed collective; or mcore (see below)
    dynamo_cfg: {}           # frontend args, timeouts, per-role layouts; all defaulted
    disaggregation:
      enabled: true
      num_prefill_engines: 1
      num_decode_engines: 1
    mcore_generation_config:
      enable_prefix_caching: true
      kv_cache_management_mode: persist
      expose_http_server: false
    colocated:
      enabled: false
```

What runs:

- **Engines.** `disaggregation` tiles the inference GPUs into replicas of
  `num_prefill_engines` prefill engines followed by `num_decode_engines` decode
  engines. Each engine slot becomes one dedicated Megatron inference policy
  (its own worker group, data parallel one), the same object `backend:
  megatron` builds when `colocated.enabled` is false. Every engine has the
  layout of `policy.megatron_cfg` with `mcore_generation_config` applied, plus
  its role's `mcore_generation_config.prefill_engine` / `decode_engine`
  overrides (below).
- **Dynamo endpoint on rank zero.** Once an engine is built, its rank zero
  also hosts Megatron-LM's Dynamo adapter
  (`megatron.inference.integrations.dynamo`), an implementation of Dynamo's
  `LLMEngine`, driven by a Dynamo `Worker` task on the worker's inference loop,
  as the vLLM backend hosts its engines. The engine's role comes from its
  config. In external launch mode the adapter starts nothing: it waits for the
  engine's ready message, connects an `InferenceClient` to the coordinator,
  registers the engine with the frontend,
  forwards requests to the coordinator, and carries the KV handoff between
  prefill and decode over NIXL. The `mcore` extra carries `ai-dynamo` for this.
- **Frontend, etcd, NATS.** Driver-owned `ManagedDynamoRuntime`
  (`dynamo/managed_runtime.py`, the same runtime the vLLM path uses), started by
  `MegatronDynamoGeneration` once the engines' workers exist. The frontend runs from
  the Megatron workers' environment. Prefill
  engines register as the `prefill` component and decode engines as `backend`;
  the frontend's prefill router splits each request between them. Rollouts are
  posted to the frontend as token-ID completions; the sampled token IDs and
  log-probabilities come back as on the direct path.

Prefill and decode engines may use different layouts. `mcore_generation_config.prefill_engine`
and `mcore_generation_config.decode_engine` override `tensor_model_parallel_size` and
`pipeline_model_parallel_size` for one role (a `null` field keeps the shared
layout); Megatron reshards the KV cache during the handoff, so the two sides
need not match. They also take `max_requests`, the cap on requests one engine
holds at once: a prefill engine keeps each finished prompt in a request slot
until a decode engine claims it, so while decode is full a shared cap also
throttles prefill. For example, one prefill engine at TP 4 next to two decode
engines at TP 2 is an 8-GPU replica:

```yaml
policy:
  generation:
    disaggregation:
      enabled: true
      num_prefill_engines: 1
      num_decode_engines: 2
    mcore_generation_config:
      tensor_model_parallel_size: 2
      prefill_engine:
        tensor_model_parallel_size: 4
```

For hybrid (Mamba) models, `mcore_generation_config.prefix_caching_mamba_gb`
sets the Mamba prefix-cache budget of the prefill engines only. Decode engines
always run without one: they import each handoff straight into live SSM state.

With `T` trainer ranks, the refit collective places the trainer ranks first,
then the engines in launch order, each starting where the previous one ended:
the prefill engine at `T..T+3`, the decode engines at `T+4..T+5` and
`T+6..T+7`.

Refit and startup follow the Megatron weight synchronizer's sequence
(suspend, prepare the weights, transfer, prepare the KV cache, resume), with
the fleet standing in for one dedicated engine:

- The engines are built at the first weight update (they start without
  weights), so their Dynamo endpoints start and register right after that
  first refit, and the first resume waits for the frontend to list every
  engine and the model before rollouts start. `dynamo_cfg.startup_timeout_s`
  bounds the services' start-up and that registration.
- The suspend takes every engine down in one wave, within the caller's
  timeout (no deadline when none is given); if a step fails, every engine is
  resumed and the refit fails rather than leaving the fleet half stopped. It
  does not wait for decode to pull the KV blocks prefill still holds for
  handoffs (the "handoff pins"): the engines run the `persist` KV cache, so
  suspend and resume leave the KV memory and the pinned blocks untouched and
  the transfer writes only parameters, and a decode engine reads the same
  bytes whether it pulls a block before, during or after the refit. Waiting
  for the pins would tie the refit to decode capacity. Resume brings every
  engine back in one wave: the engines keep their KV on the GPU across suspend
  and resume, and a handoff that reaches a decode engine still waking is
  queued, so no role order is needed.
- The collective is one group over the trainers plus all engines.
  `refit_transport: null` broadcasts HF tensors from train rank zero and every
  engine rank imports them into Megatron. `refit_transport: mcore` with
  `mcore_generation_config.refit_backend: nccl` (or `gloo`) uses
  Megatron-Core's native refit instead, as the aggregated Megatron engines
  do: each training rank sends its own shards straight to the engine ranks
  that hold them. One transfer covers every engine even when prefill and
  decode use different tensor-parallel sizes, because each engine reports its
  layout at its own ranks in the group. Like the aggregated native refit, it
  needs `async_rl.generation_fleet_health.refit_timeout_s: null`.
- Shutdown stops every engine at once, then the frontend, NATS and etcd. No
  role order is needed: stopping a prefill engine releases the KV blocks it
  keeps for decode.

Limits:

- Prefill/decode only: aggregated Megatron engines behind Dynamo are rejected
  (leave `dynamo` false for that).
- NeMo-Gym calls the frontend, as on the vLLM path (see [NeMo-Gym](#nemo-gym)): with `mcore_generation_config.expose_http_server: true`, the frontend's chat engine renders each call and builds its reply with Megatron-LM's `ChatRenderer`, the render and reply half of Megatron-LM's own chat endpoint (chat template, the reasoning and tool parsers in `mcore_generation_config.parsers`), then sends the call's token ids across the prefill and decode engines. As that endpoint does, the model's earlier turns are spliced in by its EOS ids first and its BOS rule (the request's `add_BOS`, default off) is applied after the splice. No engine serves HTTP itself. The driver publishes the chat settings from the config when the frontend starts, so the render workers are built while the engines load.
- NeMo-Gym through the frontend needs a Megatron-LM with `ChatRenderer` (NVIDIA/Megatron-LM#9579). The Megatron-LM pinned through Megatron-Bridge does not have it yet; the render workers fail to start until that pin is bumped.
- Token capture (`token_capture.enabled`) reads each call's prefix from TQ in the frontend and stages the call on the decode engine that generated it, from that engine's rank zero. The decode engine's adapter submits a captured call with its capture admission as `offload_params`, and the engine's payload stager stages it when it finishes, as on an aggregated engine; the reply carries only the call's commit coordinates, so neither its tokens nor its routes come back to the adapter. No engine gets a prompt preparer: the frontend splices the prefix. Prefill engines open no TQ client unless router replay is on. Text capture only: no media, no sampler top-k (`top_logprobs`), and no generation cuts (`rollout_recovery.target_level: prefix`).
- A NeMo-Gym call's omitted `temperature`, `top_p` or `top_k` takes `policy.generation`'s, as Megatron-LM's endpoint does; a call that sets them keeps its own. Calls that ask for `top_logprobs` are refused.
- Router replay (`policy.router_replay.enabled`) needs NeMo-Gym with token capture and `pipeline_model_parallel_size: 1` for both engine roles. The KV handoff carries no routes: each engine records its own. A prefill engine's rank zero writes the prompt's routes to the token-capture staging partition as one extra row, keyed by the request's uid, while the request decodes. The decode engine's payload stager joins them with its own routes, which start at the prompt's end, and stages the call's routes for every token, as an aggregated engine does. A call whose prompt routes never arrive (60 s) fails its capture. Rollouts posted to the frontend directly return no routes, so router replay needs NeMo-Gym. It also needs a Megatron-LM whose engines report routing per engine (prefill handoffs passed to the payload stager, `routing_token_offset`, decode requests submitted with `offload_params`).
- Text prompts only (`policy.is_vlm` false); no `policy.quant_cfg`; no `policy.generation.ignore_eos`.
- `refit_transport` must be null or `mcore`
  (with `refit_backend` `nccl` or `gloo`);
  `recompute_kv_cache_after_weight_updates` must be false (the engines keep
  their caches, mode `persist`); setup rejects these otherwise.
- Data-plane storage units cannot be placed on the `inference` cluster
  (`storage_unit_placement: all` or `[inference]`): the engines reserve those
  GPUs through their own clusters. Place them on `train`.
- The Megatron environment needs the `nixl` package for the KV handoff and a
  Megatron-LM whose `InferenceConfig` has `disaggregation_role`. etcd and
  nats-server come from `NEMO_RL_DYNAMO_BIN_DIR` when it is set, else from
  `PATH`.

The functional test is
`tests/functional/grpo_dynamo_pd_megatron_single_controller.sh` (three GPUs:
trainer, prefill, decode). It is not in the L1 Dynamo suite until the pinned
Megatron-LM's `InferenceConfig` has `disaggregation_role`.

## Migrating from `backend: dynamo`

`backend: dynamo` launched Dynamo's own vLLM engine and was removed. Set `backend: vllm` and `dynamo: true`; `vllm_cfg` and `vllm_kwargs` keep their meaning. Startup rejects the old backend and each removed `dynamo_cfg` key (`engine`, `control_timeout_s`, `metrics_*_prefixes`, `worker_args`, `frontend_args.tokenizer*`) with what replaces it.

