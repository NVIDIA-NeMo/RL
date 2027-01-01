# OSWorld v1 on NeMo RL v2

OSWorld v1 here refers to the 361 tasks in the pinned OSWorld-Verified
`test_nogdrive` manifest (369 tasks minus the 8 that require Google Drive).
NeMo RL v2 refers to the training framework. The OpenSandbox recipe uses:

- NeMo RL v2 `SingleController` + `TransferQueue` data plane
- 4 nodes x 8 GPUs (`osworld_nano_omni_30ba3b_opensandbox_checkpoint.yaml`)
- B=8 prompt groups, N=8 generations per prompt, and K=8 groups in flight
- `reinforce_plus_plus` (`minus_baseline: true`) with rewards clipped to `[0, 1]`
- token-level importance sampling and `seq-mask-tis` `[0.99, 1.01]`
- router replay (`router_replay.enabled: true`) and context-compaction Forest trajectory splitting
- windowed sampling with maximum staleness 1
- full step-boundary policy, optimizer, dataloader, sampler, and TransferQueue checkpoint/resume

The earlier MOLT recipe supplied the batch layout, reward clipping,
importance-sampling window and router replay settings. The training and
checkpoint YAMLs select `grpo.adv_estimator.name: reinforce_plus_plus` with
`minus_baseline: true`; the smoke test uses `grpo`.

Mid-turn VM snapshots are not part of this recipe; recovery is at a completed
optimizer-step boundary.

### Agent settings

The recipe trains through Gym's
`benchmarks/osworld/configs/osworld_nemo_rl_opensandbox.yaml` profile, and
`osworld_nano_omni_30ba3b_opensandbox.yaml` pins the agent
settings below under `env.nemo_gym.osworld_nano_omni_agent`. Several of them
differ from the Gym profile's defaults, so a run that composes the recipe
(for example inside a multi-environment config) trains the same agent without
external wrapper scripts. Each value can still be overridden with its
environment variable.

| Setting | Value | Variable |
|---|---|---|
| `agent_kwargs.history_layout` | `cc_chat` | `OSWORLD_HISTORY_LAYOUT` |
| `agent_kwargs.cc_keep_last_groups` | `2` | `OSWORLD_CC_KEEP_LAST_GROUPS` |
| `agent_kwargs.cc_max_active_images` | `10` | `OSWORLD_CC_MAX_ACTIVE_IMAGES` |
| `agent_kwargs.cc_actions_per_chunk` | `100` | `OSWORLD_CC_ACTIONS_PER_CHUNK` |
| `agent_kwargs.cc_chunk_turns_as_generated` | `true` | `OSWORLD_CC_CHUNK_TURNS_AS_GENERATED` |
| `agent_kwargs.cc_prompt_token_guard` | `38000` | `OSWORLD_CC_PROMPT_TOKEN_GUARD` |
| `agent_kwargs.assistant_history_replay` | `raw_full` | `OSWORLD_ASSISTANT_HISTORY_REPLAY` |
| `agent_kwargs.legacy_response_parser` | `true` | `OSWORLD_LEGACY_RESPONSE_PARSER` |
| `agent_kwargs.parse_retries` | `1` | `OSWORLD_PARSE_RETRIES` |
| `agent_kwargs.validate_python_syntax` | `false` | `OSWORLD_VALIDATE_PYTHON_SYNTAX` |
| `agent_kwargs.require_clean_finish` | `false` | `OSWORLD_REQUIRE_CLEAN_FINISH` |
| `agent_kwargs.train_invalid_terminal_call` | `true` | `OSWORLD_TRAIN_INVALID_TERMINAL_CALL` |
| `agent_kwargs.unterminated_episode_policy` | `fail` | `OSWORLD_UNTERMINATED_EPISODE_POLICY` |
| `agent_kwargs.context_overflow_policy` | `stop` | `OSWORLD_CONTEXT_OVERFLOW_POLICY` |
| `reward_mode` | `raw` | `OSWORLD_REWARD_MODE` |
| `rollout_timeout_s` | `1200` | `OSWORLD_ROLLOUT_TIMEOUT_S` |

The Gym profile defaults to 150 agent steps and 8 concurrent rollouts
(`OSWORLD_MAX_PARALLEL_ROLLOUTS`). The validated run used 128 sandboxes with
16 prompt groups in flight.

For training, `policy.generation.temperature` and `policy.generation.top_p`
override the Gym agent's sampling settings. Both default to 1.0. Set
`OSWORLD_TEMPERATURE` and `OSWORLD_TOP_P` to change them.

For training with `returned_history` and the `fail` policy, keep
`OSWORLD_TRAIN_INVALID_TERMINAL_CALL=true`. If parsing exhausts all attempts,
the last call receives the score and must be present in the training history.
The evaluation recipes do not train on these calls.

## 1. Prerequisites and dependencies

- A NeMo RL environment with submodules initialized (`git submodule update --init --recursive`), including a Gym checkout containing `benchmarks/osworld/configs/osworld_nemo_rl_opensandbox.yaml` (included since [RL #5432](https://github.com/NVIDIA-NeMo/RL/pull/5432)).
- Four homogeneous 8-GPU nodes for full OpenSandbox training, two 8-GPU nodes for the smoke test, or one 8-GPU node for evaluation.
- A local Nemotron-Omni SFT checkpoint in Hugging Face layout, including `config.json` and `chat_template.jinja`.
- An OpenSandbox deployment with a warm KVM pool (`OSWORLD_POOL_REF`, default `osworld-kvm`) and capacity for at least 8 concurrent training VMs (32 for unsharded evaluation). Every compute node must reach the OpenSandbox API and the VM service endpoints through the sandbox network or gateway. In addition to the OSWorld control API (port 5000), Chrome tasks need the DevTools endpoint (port 9222), including WebSocket forwarding through the gateway.
- The pinned OSWorld task dependency (`JeffPengCoder/OSWorld@f32ab2b74e3ea66e6a8eb0d87876a12ce93904d5`) and NeMo Gym component environments (`osworld_agent`, `vllm_model`, `legacy_agent`) synced against the checked-out Gym lockfiles. Gym constrains Ray to its parent's version during setup. These recipes reuse complete prebuilt environments (`skip_venv_if_present: true`), so build those with the **same Ray version as the driver**.

Gym's base environment omits some desktop runtime dependencies. After `gym env prefetch` for the selected profile, point `NEMO_GYM_VENV_DIR` at the same server environment root on each node. Install the separately locked runtime in the **agent** environment before starting the job (once per environment):

```bash
gym_root=3rdparty/Gym-workspace/Gym
test -f "$gym_root/benchmarks/osworld/configs/osworld_nemo_rl_opensandbox.yaml"
agent_env="${NEMO_GYM_VENV_DIR:?set the prefetched server environment root}/responses_api_agents/osworld_agent/.venv"
bash "$gym_root/responses_api_agents/osworld_agent/install_optional_runtime_deps.sh" "$agent_env"
"$agent_env/bin/python" "$gym_root/responses_api_agents/osworld_agent/runtime_dependencies.py" check
```

## 2. Prepare the 361-task training and evaluation datasets

Generate the 361-task JSONL from Gym's pinned OSWorld dependency (the full
dataset is not checked in to the Gym submodule):

```bash
git clone https://github.com/JeffPengCoder/OSWorld.git /shared/data/OSWorld
git -C /shared/data/OSWorld checkout f32ab2b74e3ea66e6a8eb0d87876a12ce93904d5
python 3rdparty/Gym-workspace/Gym/benchmarks/osworld/tools/convert_osworld_tasks.py \
  --osworld-root /shared/data/OSWorld \
  --manifest test_nogdrive \
  --output /shared/data/osworld/test_nogdrive.jsonl
```

Build the 5-repeat, 1,805-row training file with the training recipe's
16,384-token output budget:

```bash
python examples/nemo_gym/prepare_osworld_context_compaction_data.py \
  --input /shared/data/osworld/test_nogdrive.jsonl \
  --output /shared/data/osworld/train-5x.jsonl \
  --num-repeats 5 \
  --max-output-tokens 16384
wc -l /shared/data/osworld/train-5x.jsonl
# expected: 1805
```

The preparation script removes runtime-owned rollout IDs and adds the
`osworld_nano_omni_agent` Gym route. SingleController creates fresh logical
owner and attempt IDs at runtime. If an older prepared dataset has
`context_compaction_*` identity fields, regenerate it from the original
manifest before evaluation; provenance is recorded under
`osworld_dataset_provenance`.

Prepare the corresponding one-copy, 361-task file for evaluation:

```bash
python examples/nemo_gym/prepare_osworld_context_compaction_data.py \
  --input /shared/data/osworld/test_nogdrive.jsonl \
  --output /shared/data/osworld/eval-361.jsonl \
  --temperature 0.6 --top-p 1.0 \
  --num-repeats 1 \
  --max-output-tokens 16384
wc -l /shared/data/osworld/eval-361.jsonl
# expected: 361
```

Regenerate files prepared without `--max-output-tokens`: the script's generic
default is 4,096 tokens per row, and the launcher cannot raise that row cap.

## 3. Required environment variables

Set these variables before launching a recipe:

- `NANO_OMNI_MODEL_NAME`: path to the local Nemotron-Omni SFT checkpoint
- `NANO_OMNI_CHAT_TEMPLATE`: path to `chat_template.jinja`
- `OSWORLD_GRPO_TRAIN_DATA`: path to prepared `train-5x.jsonl` (training)
- `OSWORLD_GRPO_VAL_DATA`: path to prepared `eval-361.jsonl` or a disjoint shard (evaluation)
- `OSWORLD_CACHE_ROOT`: writable directory visible to Gym for the shared `osworld-assets` cache
- `OSWORLD_CHECKPOINT_DIR`: shared checkpoint directory for checkpointed training, unless you override `checkpointing.checkpoint_dir` on the command line
- `OSWORLD_EVAL_CHECKPOINT_DIR`: checkpoint root containing `step_N` directories (checkpoint evaluation only)
- `OPENSANDBOX_BASE_URL` and `OPENSANDBOX_API_KEY`: Gym resolves both variables during startup. On a pool with authentication disabled, export an empty `OPENSANDBOX_API_KEY` instead of leaving it unset. `OSWORLD_POOL_REF` defaults to `osworld-kvm`.
- `OSWORLD_RESULTS_DIR`: set a nonblank results directory or leave it unset. Smoke defaults to `logs/osworld-v1-cc` and full training to `logs/osworld-v1-cc-b8k8`. Both search `<results>/checkpoints` even with saving disabled. A `logger.log_dir` override changes only the logs. For a fresh run, point `checkpointing.checkpoint_dir` at an empty directory.

## 4. Launch training

Select a recipe with the standard SingleController `--config` flag. The
driver applies Hydra overrides and validates the resolved configuration before
starting Ray. For example, to enable step-boundary checkpoints:

```bash
uv run --no-sync examples/run_single_controller.py \
  --config examples/nemo_gym/osworld_nano_omni_30ba3b_opensandbox_checkpoint.yaml \
  checkpointing.checkpoint_dir=/shared/results/osworld/checkpoints \
  logger.log_dir=/shared/results/osworld/logs
```

Use these files in `examples/nemo_gym/`:

- `osworld_nano_omni_30ba3b_opensandbox_smoke.yaml`: one prompt, two generations and one optimizer step. Gym can retry action parsing within each generation. If parsing fails on every attempt, the training profiles keep the final scored call; earlier rejected calls are not loss targets.
- `osworld_nano_omni_30ba3b_opensandbox.yaml`: four-node B=8/N=8/K=8 training without checkpoint writes or a save deadline. Allocate enough time to finish all steps.
- `osworld_nano_omni_30ba3b_opensandbox_checkpoint.yaml`: the same training with checkpointing and resume. Set `OSWORLD_CHECKPOINT_MUST_SAVE_BY` (`DD:HH:MM:SS`, default `00:03:40:00`) below the job time limit, leaving time for the current step and checkpoint write. For a second job, reuse the checkpoint directory and set `grpo.max_num_steps` above the saved step.

For multi-node runs, pass the command as `COMMAND` to `ray.sub` inside
the allocated cluster.

The recipes pass `OSWORLD_VLLM_ATTENTION_BACKEND`, `OSWORLD_VLLM_MM_ENCODER_ATTN_BACKEND` and `OSWORLD_VLLM_GDN_PREFILL_BACKEND` to the vLLM engine as `attention_backend`, `mm_encoder_attn_backend` and `gdn_prefill_backend`. The defaults are `TRITON_ATTN`, `TORCH_SDPA` and `triton`, respectively.

## 5. Evaluate the SFT model or a trained checkpoint

Evaluation uses the legacy validation runner (`examples/nemo_gym/run_grpo_nemo_gym.py`)
to colocate generation on the policy node. SingleController validation needs
non-colocated vLLM. Both
evaluation profiles run four independent rollouts per task with binary rewards
(`reward_mode: binary`) on one 8-GPU node.

The earlier SFT and step-64 scores reported in [RL #4581](https://github.com/NVIDIA-NeMo/RL/pull/4581)
used temperature 0.6, top-p 0.95, at most 4,096 output tokens per turn and
200 desktop steps. The checked-in evaluation recipes instead use temperature
0.6, top-p 1.0, 16,384 tokens per turn and 100 desktop steps. Both use four
rollouts per task. The 361 tasks (including 29 infeasible tasks) are also the
training source, not a held-out set. Accuracy averages binary rewards over
rollouts; pass@4 counts tasks solved at least once.

Both evaluators keep only the two most recent images in the prompt. When a
later prompt no longer extends the previous token sequence, the legacy runner
keeps only the contiguous prefix for token logging. Token lengths may therefore
undercount the episode. If Gym completes evaluation at the context limit without a token trace, its score still counts in the original group of four, including a score of zero. The evaluator omits average response length in that case. Accuracy and pass@4 use the full episode reward returned by Gym. Router replay stays enabled for training only.

The SFT evaluator uses `grpo.resume_mode: never` so a previous training run
in the same results directory cannot change the evaluated model. The checkpoint
evaluator uses `grpo.resume_mode: required`, `checkpointing.load_optimizer: false`
and `grpo.val_at_resume: true`. It loads the most recent published step and
fails if `OSWORLD_EVAL_CHECKPOINT_DIR` is empty, points to `step_N` itself,
or the selected step lacks a loadable Megatron policy under `policy/weights`.
It never substitutes the pretrained model for missing policy weights.
Legacy training retains automatic discovery by default.

For a cross-runner smoke test, point
`OSWORLD_GRPO_VAL_DATA` at a small shard and enable `logger.wandb_enabled=true`.
Check that the log reports the expected restored step, fresh validation at
that step and an early exit before the first optimizer update.

If OpenSandbox rejects `networkPolicy` alongside `poolRef`, confirm that the
pool already enforces the required network restrictions before using
`sandbox_provider_overrides.opensandbox.create.network_rule: inherit` under
`env.nemo_gym.osworld_nano_omni_agent.responses_api_agents.osworld_agent`.
This leaves the policy to the pool instead of requesting one per VM.

```bash
# SFT evaluation
uv run --no-sync examples/nemo_gym/run_grpo_nemo_gym.py \
  --config examples/nemo_gym/osworld_nano_omni_30ba3b_opensandbox_eval_sft.yaml \
  logger.log_dir=/shared/results/osworld/eval-sft

# Trained checkpoint evaluation (requires OSWORLD_EVAL_CHECKPOINT_DIR)
uv run --no-sync examples/nemo_gym/run_grpo_nemo_gym.py \
  --config examples/nemo_gym/osworld_nano_omni_30ba3b_opensandbox_eval_checkpoint.yaml \
  logger.log_dir=/shared/results/osworld/eval-ckpt
```

For parallel evaluation across multiple jobs, split `eval-361.jsonl` into
disjoint shards, set `OSWORLD_GRPO_VAL_DATA` to one shard per job, and
aggregate completed episodes with `reward == 1` over total completed episodes.
