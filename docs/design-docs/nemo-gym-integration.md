# NeMo Gym Integration

This document describes how NeMo RL integrates with [NeMo Gym](https://docs.nvidia.com/nemo/gym/v0.2.1/index.html) for multi-step and multi-turn rollout collection. NeMo Gym rollouts are supported by GRPO and on-policy distillation.

## Overview

NeMo Gym provides HTTP-based training environments for LLMs. **NeMo Gym is CPU-only**—it runs no inference engines and holds no GPU memory. NeMo RL exposes its vLLM generation engine as an OpenAI-compatible HTTP server, which NeMo Gym calls during rollouts, enabling:

- **Decoupled architecture**: Environments don't need direct access to model internals
- **Multi-step/multi-turn support**: Agents can orchestrate complex interactions with tools
- **Refit compatibility**: NeMo RL's weight synchronization works transparently

The same NeMo Gym rollout path is used by GRPO and on-policy distillation when `env.should_use_nemo_gym` is enabled. Distillation uses the generated NeMo Gym conversations as the student on-policy samples before computing teacher logits and the distillation loss.

For on-policy distillation, NeMo Gym controls the rollout turn count from its environment and agent configuration. The standard distillation `distillation.max_rollout_turns` setting is not used by the NeMo Gym rollout path.

## Configuration

To enable NeMo Gym integration, add the following to your NeMo RL config:

```yaml
policy:
  generation:
    backend: vllm
    vllm_cfg:
      async_engine: true          # Both required for HTTP server support:
      expose_http_server: true    # async_engine enables the async worker; expose_http_server starts the server

env:
  should_use_nemo_gym: true       # Enables NeMo Gym integration
  nemo_gym:
    truncate_noncontiguous_episodes: false
    # NeMo Gym config paths and settings
    config_paths:
      - resources_servers/math/configs/math.yaml
      - responses_api_agents/simple_agent/configs/simple_agent.yaml

logger:
  wandb:
    # Optional debugging aid. Keep disabled for normal training because complete
    # result payloads can produce many large W&B Table artifacts.
    log_nemo_gym_full_result_tables: false
```

`env.nemo_gym.truncate_noncontiguous_episodes` defaults to `false`, so a token-prefix discontinuity raises an error. When set to `true`, NeMo RL stops at the first trainable turn whose prompt does not preserve the tokens already seen, drops that turn and the remaining tail, and keeps the preceding contiguous prefix with the episode reward. This option cannot be used with `policy.router_replay.enabled: true` or `token_capture.enabled: true`. Truncation applies only to the legacy token-echo path; token-capture receipt mode bypasses that path and retains its own integrity checks. Every legacy result includes a boolean `noncontiguous_truncated` flag; its per-agent `{agent_name}/noncontiguous_truncated/mean` metric reports the fraction of episodes whose non-contiguous tail was dropped.

When `log_nemo_gym_full_result_tables` is `false`, NeMo RL does not construct the per-agent `full_result` Tables. This prevents those payloads from entering the async replay buffer and avoids uploading them to W&B. Numeric per-agent rollout metrics are unaffected. Set the flag to `true` only when the complete Gym result payloads are needed for a short debugging run.

The exposed vLLM HTTP server binds every interface of its node and, by default, checks no credential on its OpenAI routes; the NeMo Gym model server sends the placeholder key `dummy_key`. Set `policy.generation.vllm_cfg.http_server_api_key_required: true` to require a bearer token instead (the setting needs `expose_http_server: true` and is refused at setup without it): NeMo RL generates one random key per job, every vLLM worker refuses a `/v1/*` or `/tokenize` request without `Authorization: Bearer <key>` (HTTP 401), and the same key reaches the NeMo Gym model server as `policy_api_key`. The saved and logged job configuration never carries the key: the vLLM workers receive it in their own configuration copy, and the Gym servers receive it as an environment variable (`NEMO_RL_POLICY_API_KEY`) that each server resolves in its own process. Gym's private serialized config carries the environment reference; the head server's `/global_config_dict_yaml` endpoint masks credential strings by default, including this reference. The residual exposure is the server processes' environment and the Gym actor's constructor arguments, the same as for the token-capture secret. The setting covers the vLLM backend only: the Megatron, TRT-LLM and Dynamo exposed servers check no credential and their Gym actors keep `dummy_key` (Dynamo rejects the setting at configuration time rather than ignoring it).

For complete examples, see `examples/nemo_gym/run_grpo_nemo_gym.py`, `examples/nemo_gym/run_distillation_nemo_gym.py`, and their associated configs under `examples/nemo_gym/`. For single-answer and OpenCode multi/mixed visual-coding tasks on the existing Megatron/vLLM path, see [Multimodal coding](../guides/mm-coding.md).

### Multiple vLLM HTTP frontends

Set `policy.generation.vllm_cfg.http_api_server_count` to run several HTTP frontend processes for each model-owner worker. They share one vLLM engine, its model weights, and one listening socket, so NeMo Gym keeps using the same URL. The count includes the owning worker's frontend: a value of `8` starts seven additional frontend processes.

| Configuration key | Default | Purpose |
|---|---|---|
| `policy.generation.vllm_cfg.http_api_server_count` | `1` | Positive integer specifying the number of frontend processes per shared engine. |

```yaml
policy:
  generation:
    backend: vllm
    vllm_cfg:
      async_engine: true
      expose_http_server: true
      http_api_server_count: 8

async_rl:
  generation_fleet_health:
    enabled: false
```

Counts greater than one require:

- Async HTTP serving: both `async_engine` and `expose_http_server` must be `true`.
- Local vLLM internal data parallelism of size one, without the Ray data-parallel backend, and colocated frontend-to-engine IPC connections. Tensor parallelism and multiple NeMo RL generation replicas remain supported.
- A refit transport other than `vllm_s3_sparse` or `vllm_zmq_sparse`.
- `async_rl.generation_fleet_health.enabled: false` on the SingleController path.

Use multiple frontends when CPU-side HTTP handling, chat-template rendering, or tokenization limits throughput. Additional frontends consume CPU and host memory; they share GPU inference capacity. A count of one keeps the single-frontend construction path.

Prefix-level rollout recovery (`rollout_recovery.target_level: prefix`) works with multiple frontends. A model call's decoding state lives only in the frontend that accepted its request, so each frontend also listens on a loopback control port. Gym's generation-cut call reaches one frontend through the shared socket; that frontend asks every other one to cut the calls it serves and returns one merged receipt. A frontend that does not answer within `token_capture.control_timeout_s` leaves its calls uncut, and they restart from their last saved turn. On a TransferQueue data plane, each frontend also starts `rollout_recovery.prefix_writers` prefix-writer actors (default 1), each needing one free CPU on the generation node.

See the [TP2 SingleController example with token capture](../../examples/configs/recipes/llm/grpo-qwen3-0.6b-1n8g-megatron-vllm-tp2-single-controller-gym-api8.yaml).

### Schedule later turns first

Set `policy.generation.vllm_cfg.prioritize_later_turns: true` to schedule the later turns of rollouts already in flight before the first turns of new ones when the engine is saturated. NeMo RL runs vLLM with `vllm_kwargs.scheduling_policy: priority`, and turns on `priority_by_turn` in Gym's `policy_model` vLLM model server, which sends each model call's request `priority` as minus the number of assistant messages in its history. vLLM schedules a smaller priority first and preempts it last.

The engine's total work does not change, only its order: the first calls of new rollouts wait longer and are preempted first. The priority counts the assistant messages in each call's prompt, not the rollout's progress, so a harness that compacts its history, or a sub-agent with a fresh history, starts again from 0. Model servers that `_copy` `policy_model`, such as judges and user simulators, inherit `priority_by_turn`: a judge call with no assistant history goes out at 0, behind the later turns of other rollouts. Callers that reach the engine through `policy_base_url` directly, without Gym's vLLM model server, always send 0.

| Configuration key | Default | Purpose |
|---|---|---|
| `policy.generation.vllm_cfg.prioritize_later_turns` | `false` | Serve vLLM with priority scheduling and have Gym send each model call's turn priority. |
| `policy.generation.vllm_cfg.turn_priority_aging_s` | `null` | With `prioritize_later_turns`: a waiting call gains one turn of priority per this many seconds in the queue, so the first turns of new rollouts are not starved. `null` keeps strict turn priority. |

With `policy.generation.dynamo: true`, the Dynamo frontend refuses an unknown top-level `priority`, so Gym sends it in its `nemo_rl:gym:` annotation. NeMo RL's chat engine renders it as the request's `priority`, and the engine's adapter hands it to vLLM. Only the engine's vLLM queue is ordered by it. Dynamo's router, which queues requests before an engine only when its frontend gets `--router-queue-threshold` (through `policy.generation.dynamo_cfg.frontend_args.extra_cli_args`), does not read it.

The setting is refused at setup:

- without NeMo Gym rollouts, whose model server sends the priorities; to schedule by priorities another client sends, set `policy.generation.vllm_kwargs.scheduling_policy: priority` instead.
- with a `policy.generation.vllm_kwargs.scheduling_policy` other than `priority`.
- when `env.nemo_gym.policy_model` sets `vllm_model.priority_by_turn: false` or `vllm_model.extra_body.priority`.

### Dataset formats and routing

NeMo RL supports two Gym dataset formats. Both enter Gym through an Environment Server:

- **Flat rows** identify the Agent through `agent_ref.name` or `task_source`. Gym resolves the Environment Server associated with that Agent, including through `legacy_agent`.
- **Materialized task rows** contain `task_id` and `task_input`. Set `env.nemo_gym.environment_server_routes` to map each row's `task_id.taskset` to a configured Environment Server entry name.

The taskset mapping can also be supplied in a Gym YAML loaded through `config_paths`; RL reads it from Gym's merged configuration. RL sends each prompt group to an actor hosting the selected server. With the current Gym pin, materialized task rows can target `single_agent_turn`, `single_agent_turn_legacy`, or `harbor`.

See [Data Format Translation](#data-format-translation) for the field layout of each format.

#### Train on a taskset

`examples/nemo_gym/grpo_openmathreasoning_nemotron_nano_v2_9b_single_agent_turn.yaml` trains on OpenMathReasoning and validates on AIME24. It routes the `openmathreasoning` taskset to a `single_agent_turn` Environment Server that runs Simple Agent with the `math_with_judge` resources server, using local math verification without a judge model. The recipe uses Nemotron Nano 9B v2's default thinking mode and a 16K sequence limit. Its header shows how to prepare the train and validation splits as taskset rows, which have this shape:

```json
{
  "task_id": {"taskset": "openmathreasoning", "task_id": "0"},
  "task_input": {
    "responses_create_params": {"input": [{"role": "user", "content": "What is 2 + 2?"}]},
    "question": "What is 2 + 2?",
    "expected_answer": "4"
  }
}
```

NeMo RL passes `task_input` to the Environment Server unchanged and sends the policy's sampling values beside the task, as described under **Data flow**. The Environment Servers `single_agent_turn`, `single_agent_turn_legacy` and `harbor` apply the values, and `legacy_agent` passes the row on to its agent. Tasksets routed to `single_agent_turn` or `single_agent_turn_legacy` still need `responses_create_params` in `task_input`, because the Environment Server reads it. Gym refuses an episode at admission when its Environment Server does not apply the values.

Rollout metrics for these rows are named after the taskset instead of an agent, for example `openmathreasoning/truncation_rate`.

Taskset names are also the keys for per-environment settings. For materialized rows, use `task_id.taskset` as the key in `on_policy_distillation.teacher_model_by_agent_name`, `grpo.length_penalty.agent_overrides`, `grpo.agent_overrides`, and `rollout_recovery.task_source_target_level_overrides`. Length, GRPO and recovery overrides may be sparse: unmatched tasksets keep the configured defaults. Teacher selection uses `default_teacher_alias` when configured, unless `strict_agent_name_match` requires an explicit match. Recovery ignores agent overrides for materialized rows; flat rows retain agent-over-task-source precedence.

Set these keys in a YAML file, where a key such as `weather:train` needs no quoting. A Hydra command-line override cannot express a key that contains `:`: `++rollout_recovery.task_source_target_level_overrides.weather:train=prompt_group` fails to parse, and `{weather:train: prompt_group}` is read as the key `weather`.

An Environment Server can report a failed episode as terminal, meaning a retry cannot succeed. The single controller does not retry such a prompt, and under the default `async_rl.rollout_failure.max_skipped_prompts: 0` the run stops. Non-terminal failures, such as an unavailable model server, are retried as infrastructure failures.

#### Train a taskset on several harnesses

A taskset is routed by exactly one of two settings. The Gym Environment Servers are usually defined in a Gym config file listed in `config_paths`; they are shown inline here:

```yaml
env:
  nemo_gym:
    # Gym Environment Servers: one per taskset and harness.
    # Each pairs one agent (the harness) with the taskset's verifier.
    swe_rebench_opencode:
      environment_servers:
        single_agent_turn:
          agent_server: {type: responses_api_agents, name: opencode_agent}
          resources_server: {type: resources_servers, name: swe_rebench_resources_server}
    swe_rebench_pi:
      environment_servers:
        single_agent_turn:
          agent_server: {type: responses_api_agents, name: pi_agent}
          resources_server: {type: resources_servers, name: swe_rebench_resources_server}
    scale_swe_opencode:
      environment_servers:
        single_agent_turn:
          agent_server: {type: responses_api_agents, name: opencode_agent}
          resources_server: {type: resources_servers, name: scale_swe_resources_server}
    scale_swe_pi:
      environment_servers:
        single_agent_turn:
          agent_server: {type: responses_api_agents, name: pi_agent}
          resources_server: {type: resources_servers, name: scale_swe_resources_server}

    # One harness per taskset: every group of the taskset runs on this server.
    environment_server_routes:
      math: math_environment
    # Several harnesses per taskset: each group runs on one of the taskset's servers.
    multi_harness:
      routes:                  # taskset -> its servers, one per harness
        swe_rebench: [swe_rebench_opencode, swe_rebench_pi]
        scale_swe: [scale_swe_opencode, scale_swe_pi]
      weights:                 # optional; keyed by the servers' agent_server names
        opencode_agent: 2      # covers swe_rebench_opencode and scale_swe_opencode
        pi_agent: 1            # covers swe_rebench_pi and scale_swe_pi
```

`routes` lists server names. `weights` uses the servers' `agent_server` names, so one weight covers that agent in every taskset.

- A taskset goes in `environment_server_routes` or in `multi_harness.routes`, never both. Setup stops if a taskset is in both.
- The servers of one taskset must run different agents.
- Each prompt group runs on one of its taskset's servers, chosen at random in proportion to the weight of the server's agent. With the weights above, about two thirds of the groups run on OpenCode.
- Weights apply to the whole run. A set `weights` must list exactly the agents the servers run. A weight of 0 disables an agent, but its servers must still be listed and running; to drop a harness, remove its servers and its weight.

GRPO compares a group's generations with the group's mean reward, so a group that mixed harnesses would train on the differences between harnesses. The choice is a hash of the group's ID, so every generation of a group, including retries, runs on the same server. Changing `multi_harness` across a resume is not supported: a checkpoint that carries unfinished rollouts records the resolved routes (each taskset's servers, their agents and weights), and a resume whose routes differ stops before any of them is restored. Changes inside a listed server's Gym config, such as its agent's turn limit, are not checked.

Setup also checks that each listed server runs in exactly one shard (its replicas are fine) and that a taskset's servers share one Environment Server type and verifier: the same resources server for `single_agent_turn`, and the taskset in each server's `tasksets` for `harbor`. With `env.nemo_gym.shards`, every shard must use the shared `multi_harness` block.

Metrics for a multi-harness taskset are named after the taskset and the agent, such as `swe_rebench/opencode_agent/reward/mean`. There are no `swe_rebench/...` keys, so set `checkpointing.metric_name` to a run-wide key such as `train:total_reward/mean`. Each step also logs `<taskset>/<agent>/num_groups`, the number of groups each harness ran (0 for one that ran none), so the split can be checked against the weights. Validation draws a fresh harness for each prompt on every pass, so per-harness validation numbers cover different prompts each time. Settings keyed by taskset, such as teacher selection and length or recovery overrides, still use the taskset name.

### Shard NeMo Gym across nodes

NeMo RL normally starts one NeMo Gym actor for a job. That actor runs every configured Gym server on one node. Use `env.nemo_gym.shards` when the combined environments need more capacity than one node can provide.

Each shard defines a self-contained Gym configuration. NeMo RL starts one actor for each shard replica and routes every prompt group to the shard that hosts its agent or task source, or, for a materialized task, its selected Environment Server.

Put `environment_server_routes` at the top level of `env.nemo_gym`, where every shard inherits it, or in the configuration of the shard that hosts the Environment Server. Setup rejects a taskset that routes to different servers in different shards, or whose hosting shard lacks the route.

```yaml
env:
  nemo_gym:
    config_paths: null
    shards:
      - name: tools
        port_range_low: 5000
        port_range_high: 5499
        config_paths:
          - responses_api_models/vllm_model/configs/vllm_model_for_training.yaml
          - resources_servers/workplace_assistant/configs/workplace_assistant.yaml
      - name: math
        port_range_low: 5500
        port_range_high: 5999
        config_paths:
          - responses_api_models/vllm_model/configs/vllm_model_for_training.yaml
          - resources_servers/math_with_judge/configs/math_with_judge.yaml
    common_inherited_overlays:
      - policy_model
    allowed_duplicate_entries:
      - policy_model
```

Set the inherited top-level `config_paths` to `null` when the shard list replaces it. Each shard can also set `inherited_overlays` to claim inherited Gym entries, `overrides` to add shard-specific configuration, `replicas` to start identical actor instances, `actor_cpus` to reserve CPU capacity, and a non-overlapping port range.

Use `common_inherited_overlays` for inherited entries that every shard needs. List an entry in `allowed_duplicate_entries` when it may appear in more than one shard. NeMo RL rejects unclaimed inherited entries, duplicate routable entries, and overlapping port ranges during setup.

#### Choose actor placement

The default `placement_strategy` is `STRICT_SPREAD`, which requires Ray to place each actor on a different node. This provides the capacity isolation that sharding is designed for.

For a single-node test, set:

```yaml
env:
  nemo_gym:
    placement_strategy: PACK
```

`PACK` validates configuration, routing, and teardown on one machine, but it does not provide node-level capacity isolation. The other supported Ray strategies are `SPREAD` and `STRICT_PACK`. Shards with `replicas > 1` require the default `STRICT_SPREAD`; replicas share one merged configuration and port range, so any other strategy could place them on the same node.

See `examples/nemo_gym/grpo_sharded_gym_smoke.yaml` for a complete manual smoke configuration.

### Version Requirements

NeMo Gym runs as a Ray actor within NeMo RL's Ray cluster, so the same Ray and Python versions must be used in both environments.

## Architecture Overview

```mermaid
%%{init: {'theme': 'default', 'themeVariables': { 'lineColor': '#5c6bc0', 'primaryTextColor': '#333'}}}%%
flowchart LR
    subgraph RL["NeMo RL"]
        Loop["Training Loop<br/>(GRPO or Distillation)"]
        vLLM["vLLM + HTTP"]
        Bridge["NemoGym Actor"]
    end
    
    subgraph Gym["NeMo Gym"]
        Environment["Environment Server"]
        Agent["Agent"]
        Model["Model (Proxy)"]
        Resources["Resources"]
    end
    
    Loop -->|refit| vLLM
    Loop -->|run_rollouts| Bridge
    Bridge -->|spawns| Gym
    Bridge -->|via Gym collector| Environment
    Environment <--> Agent
    Environment <--> Resources
    Agent <--> Model
    Agent <--> Resources
    Model -->|HTTP| vLLM

    style RL fill:#e3f2fd,stroke:#1565c0,stroke-width:2px
    style Gym fill:#fff3e0,stroke:#ef6c00,stroke-width:2px
```

**Color coding**:
- Blue = NeMo RL code (`nemo_rl/`)
- Orange = NeMo Gym code (`3rdparty/Gym-workspace/Gym/nemo_gym/`)

## The NemoGym Actor

The integration is handled by the `NemoGym` Ray actor at `nemo_rl/environments/nemo_gym.py`:

1. **Created by NeMo RL** during training setup via `NemoGym.remote(config)`
2. **Joins the existing Ray cluster** that NeMo RL already initialized
3. **Spawns NeMo Gym servers** as OS subprocesses (Head, Environment, Agent, Model, Resources)
4. **Injects vLLM base URLs** so NeMo Gym's Model Server knows where to proxy requests
5. **Exposes `run_rollouts()`** as the entry point for the training loop to call

```mermaid
%%{init: {'theme': 'default', 'themeVariables': { 'lineColor': '#5c6bc0', 'primaryTextColor': '#333'}}}%%
flowchart LR
    subgraph RL["NeMo RL"]
        Loop["Training Loop<br/>(GRPO or Distillation)"]
        Actor["NemoGym Actor"]
    end
    
    subgraph Gym["NeMo Gym"]
        RCH["RolloutCollectionHelper"]
        Environment["Environment Server"]
        Agent["Agent Server"]
    end
    
    Loop --> Actor
    Actor -->|run_examples| RCH
    RCH -->|POST /run| Environment
    Environment <--> Agent
    Environment -->|completed result| RCH
    RCH --> Actor
    Actor --> Loop

    style RL fill:#e3f2fd,stroke:#1565c0,stroke-width:2px
    style Gym fill:#fff3e0,stroke:#ef6c00,stroke-width:2px
```

The flow is:
1. The GRPO or distillation rollout layer starts a streaming `run_rollouts` call on the NemoGym Actor
2. The actor calls Gym's `RolloutCollectionHelper.run_examples()` in its own process
3. The collector sends `POST /run` to each row's Environment Server, which executes or delegates the episode. For materialized tasks, NeMo RL selects the server using `environment_server_routes`, or `multi_harness.routes` for a multi-harness taskset, before calling the collector; for flat rows, the collector resolves the server associated with the Agent
4. Completed examples return through the collector to the actor
5. Actor post-processes and streams each completed example back with its original row index
6. The rollout layer emits a prompt group after all generations for that prompt are complete; synchronous callers drain the stream and retain full-batch behavior

With `single_agent_turn`, the Environment Server owns Resources and Agent session seeding, Agent invocation, verification, and cleanup. Simple Agent still owns the model/tool loop within that invocation, which can include multiple model and tool calls. The `legacy_agent` Environment Server instead relays the request to the existing Agent `/run`; that Agent retains its rollout lifecycle.

## vLLM HTTP Server

**NeMo Gym does not run its own vLLM engine.** The Model Server is purely an HTTP proxy:

| Aspect | NeMo RL vLLM Worker | NeMo Gym Model Server |
|--------|---------------------|----------------------|
| **Engine** | Runs actual vLLM `AsyncLLM` | No engine - HTTP proxy only |
| **GPU** | Holds model weights | No GPU required |
| **Endpoints** | `/v1/chat/completions`, `/tokenize` | `/v1/responses` |
| **Role** | Inference | API translation, forwards requests |

Data parallel vLLM workers each expose their own HTTP server. NeMo Gym's Model Server load-balances requests across them.

## Initialization Sequence

```mermaid
%%{init: {'theme': 'default', 'themeVariables': { 'lineColor': '#5c6bc0', 'primaryTextColor': '#333'}}}%%
sequenceDiagram
    autonumber
    box rgb(227, 242, 253) NeMo RL
        participant RL as Training Script
        participant Ray as Ray Cluster
        participant vLLM as vLLM Workers
        participant Bridge as NemoGym Actor
    end
    box rgb(255, 243, 224) NeMo Gym
        participant Servers as NeMo Gym Servers
    end
    
    RL->>Ray: Initialize Ray cluster
    RL->>vLLM: Create vLLM workers with HTTP servers
    vLLM-->>RL: Return base URLs (one per DP rank)
    RL->>Bridge: NemoGym.remote(config, base_urls)
    Note over Bridge: Reuses existing Ray cluster
    Bridge->>Servers: Spawn subprocess servers
    Servers-->>Bridge: Health check OK
    Bridge-->>RL: Ready for rollouts
```

## Training Loop Control Flow

The following sequence shows `single_agent_turn` with Simple Agent. For `legacy_agent`, the Environment Server delegates the episode to Agent `/run` instead.

```mermaid
%%{init: {'theme': 'default', 'themeVariables': { 'lineColor': '#5c6bc0', 'primaryTextColor': '#333'}}}%%
sequenceDiagram
    autonumber
    box rgb(227, 242, 253) NeMo RL
        participant Loop as Training Loop
        participant Policy as Policy Workers
        participant vLLM as vLLM HTTP
        participant Bridge as NemoGym Actor
    end
    box rgb(255, 243, 224) NeMo Gym
        participant Collector as RolloutCollectionHelper
        participant Environment as Environment Server
        participant Agent as Simple Agent Server
        participant Model as Model Server
        participant Resource as Resource Server
    end
    
    Loop->>Policy: Refit (trigger weight sync)
    Policy->>vLLM: Sync weights to vLLM
    Loop->>Bridge: streaming run_rollouts(batch)
    Bridge->>Collector: run_examples(batch)
    Collector->>Environment: POST /run (episode request)
    Environment->>Resource: POST /seed_session
    Resource-->>Environment: Resources session
    Environment->>Agent: POST /v1/agent_sessions
    Agent-->>Environment: Agent session
    Environment->>Agent: Invoke /v1/responses
    loop Model/tool loop
        Agent->>Model: POST /v1/responses
        Model->>vLLM: POST /v1/chat/completions
        vLLM-->>Model: Response
        Model-->>Agent: Responses API format
        opt Model requests tools
            Agent->>Resource: Execute tools
            Resource-->>Agent: Tool results
        end
    end
    Agent-->>Environment: Agent response
    Environment->>Agent: POST /v1/agent_sessions/close
    Agent-->>Environment: Session observations
    Environment->>Resource: POST /verify
    Resource-->>Environment: Verified result + reward
    Environment->>Resource: POST /close_session
    Environment-->>Collector: Episode response
    Collector-->>Bridge: Completed row + result
    Bridge-->>Loop: Stream row index, token IDs, logprobs, reward
    Note over Loop,Bridge: Async GRPO emits each complete prompt group;<br/>sync paths drain all rows before continuing
    Loop->>Policy: Compute loss and train
```

> **NeMo Gym server types** (see [Gym architecture](https://docs.nvidia.com/nemo/gym/main/about/architecture)):
> - **Environment Server**: Runs the episode lifecycle; `single_agent_turn` manages sessions and verification, while `legacy_agent` delegates to Agent `/run`
> - **Agent Server**: Implements agent behavior; Simple Agent runs the model/tool loop
> - **Model Server**: HTTP proxy to vLLM; translates Responses API ↔ Chat Completions
> - **Resource Server**: Provides tools and rewards

### Key Steps

| Step | Location | Description |
|------|----------|-------------|
| **Refit** | NeMo RL | Synchronizes policy weights to vLLM workers. For async RL, refit timing may differ—see {doc}`generation` for details. |
| **Streaming `run_rollouts()`** | NeMo RL | Ray generator call from the rollout layer to the NemoGym actor; rows can arrive out of input order |
| **POST /run** | NeMo Gym collector → Environment Server | The actor calls `RolloutCollectionHelper.run_examples()`; the collector dispatches each row to an Environment Server |
| **Episode orchestration** | NeMo Gym | `single_agent_turn` seeds sessions, invokes the Agent, verifies, and cleans up; `legacy_agent` delegates to Agent `/run` |
| **Model/tool loop** | NeMo Gym | Simple Agent calls Model Server and executes requested tools on Resources Server |
| **POST /v1/chat/completions** | NeMo Gym → NeMo RL | Model Server proxies to NeMo RL's vLLM HTTP endpoint |
| **Result processing** | NeMo RL | NemoGym actor extracts token IDs, logprobs, rewards |

### Async Result Processing

The NemoGym actor and NeMo RL rollout layer use an **as-completed** pattern to overlap waiting, post-processing, and downstream collection:

1. **Completed examples return out of order**: Full rollout examples complete at different times depending on conversation length and tool calls. The actor processes and streams each example as soon as it completes, tagged with its original row index.

2. **Immediate post-processing**: As each rollout completes, the actor immediately extracts token IDs and logprobs. This overlaps CPU work with network I/O from slower rollouts still in flight.

3. **Prompt-group buffering**: Async GRPO groups the streamed rows by prompt and emits a group as soon as all of that prompt's generations have arrived. A slow prompt therefore does not prevent already-complete prompt groups from entering the replay buffer. Synchronous GRPO, PPO, and distillation use the same stream but drain the complete batch before continuing.

4. **Stable ordering where required**: Each example carries a row index. Prompt groups preserve their input slices, and full-batch synchronous callers restore input order before returning.

This pattern maximizes throughput by keeping the CPU busy while waiting for network responses.

### Async GRPO Collector Invariants

The async GRPO collector uses the same prompt-group contract for Gym and native environments:

- One batch worker owns each reserved target weight until all expected prompt groups are buffered or the batch fails.
- Every yielded prompt (Gym and native) receives a monotonic `_ng_task_index` equal to its position in the dataloader stream. The counter is checkpointed, restored, and cross-checked against buffered trajectories. On a legacy resume, task identities are never reused after restart; on a frontier-aligned resume, the counter is deliberately rewound to the saved base ordinal so the covered window re-yields under its original indices (rows already trained or retained are dropped before dispatch, and per-batch uniqueness is still enforced).
- A partial Gym stream can be retried without duplicating groups that were already accepted by the replay buffer.
- Native rollouts still execute as one batch. Their per-sample metrics are aggregated separately for each prompt group before buffering, so batch-level metrics are not duplicated across groups.
- Gym rows are validated for range, uniqueness, completeness, and single-agent grouping. Results are restored to input order within a prompt group before post-processing.

## Data Format Translation

```mermaid
%%{init: {'theme': 'default', 'themeVariables': { 'lineColor': '#5c6bc0', 'primaryTextColor': '#333'}}}%%
flowchart LR
    subgraph RL1["NeMo RL Input"]
        Datum["DatumSpec"]
    end
    
    subgraph Gym["NeMo Gym"]
        Example["Flat Row or<br/>Materialized Task"]
        ReqResp["Responses API"]
        ReqChat["Chat Completions"]
        GymResult["Rollout Result"]
    end
    
    subgraph RL2["NeMo RL Output"]
        Result["Result"]
    end
    
    Datum --> Example
    Example --> ReqResp
    ReqResp --> ReqChat
    ReqChat --> ReqResp
    ReqResp --> GymResult
    GymResult --> Result

    style RL1 fill:#e3f2fd,stroke:#1565c0,stroke-width:2px
    style RL2 fill:#e3f2fd,stroke:#1565c0,stroke-width:2px
    style Gym fill:#fff3e0,stroke:#ef6c00,stroke-width:2px
```

**Formats**:
- **DatumSpec** (NeMo RL): Carries the Gym row in `extra_env_info`; Gym constructs the actual conversation during rollout
- **Flat row** (NeMo Gym): Contains top-level `responses_create_params`, task-specific fields, and `agent_ref` or `task_source` for routing
- **Materialized task** (NeMo Gym): Contains structured `task_id` (`taskset` and `task_id`) and `task_input`. For `single_agent_turn`, `task_input` holds `responses_create_params` at its top level; task-specific fields sit beside it or under `task_data`
- **Responses API** (NeMo Gym): OpenAI Responses API format with `input`, `tools`, and multi-turn conversation
- **Chat Completions** (vLLM): OpenAI Chat Completions format for the actual inference call

**Data flow**: NeMo RL reads the Gym row from `extra_env_info` and adds the policy's sampling values for the rollout's phase beside the task, as `_ng_model_sampling`: `temperature` and `top_p` (or `val_temperature` and `val_top_p` for validation), and `max_new_tokens` as `max_output_tokens`. Gym carries them to the trained agent's model calls that go through Gym's model servers, and Gym's model server applies them, keeping a smaller output limit the call asks for. On the vLLM backend, calls that Gym marks as untrained keep their own sampling, for example an LLM judge that a resources server calls through Gym's server client. The vLLM HTTP server checks the trained agent's calls against the train or validation values and skips the calls Gym marks with `x-ng-sampling: null`. Recipes cannot set `sampling_overrides` on `policy_model`; NeMo RL itself pins only `logprobs` and `top_logprobs` there, for score centering. Flat rows resolve to the Environment Server associated with their Agent. Materialized tasks route by `task_id.taskset` through `environment_server_routes`, or through `multi_harness.routes` by prompt group; the collector wraps each task in an episode request containing `episode_id`, `task` and `model_sampling`. Materialized tasks carry no Agent reference, so NeMo RL attributes their metrics, teacher selection, and per-key overrides to `task_id.taskset`; a multi-harness taskset's metrics are further split by agent.

The Agent sends Responses API requests to the Model Server, which translates Responses API ↔ Chat Completions (converting message formats, extracting reasoning content, attaching token IDs). NeMo RL validates materialized-task episode replies and extracts successful results before the usual result processing. Token IDs, logprobs, and rewards then populate the final Result.

### Agent-added multimodal observations

For a multi-turn multimodal agent, each trainable response output can include
the media introduced since the preceding policy call:

- `prompt_multimodal_content`: the Responses API image content parts consumed
  by that policy call. An explicitly empty list means that no new media was
  consumed for the turn.
- `prompt_mm_processor_kwargs`: the multimodal processor settings used for the
  call. When `video_as_images` is enabled, include
  `video_as_images_frame_counts` and `video_as_images_group_types` so NeMo RL
  can distinguish temporal video-frame groups from independent tool images.

NeMo RL keeps the generation backend's prompt token IDs unchanged and locally
reconstructs only the processor-owned tensors for those media items. This is
important for asynchronous GRPO: the completed conversation history alone does
not preserve which images or image groups were present at each policy call.
Agents that omit `prompt_multimodal_content` continue to use the legacy history
inference path.

## Tokenization and On-Policy Corrections

Token IDs are extracted at the NeMo RL vLLM layer via the `/tokenize` endpoint. This ensures:
- Tokenization matches the exact model and tokenizer used for generation
- No re-tokenization drift between generation and training

For details on on-policy token ID handling, see {doc}`../guides/environments` and the [NeMo Gym on-policy corrections documentation](https://docs.nvidia.com/nemo/gym/v0.2.1/contribute/rl-framework-integration/openai-compatible-http-server-on-policy-correction.html).
