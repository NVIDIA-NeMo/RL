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

The Gym profile supplies the rest: up to 150 agent steps, temperature 1.0,
top_p 1.0, and 8 concurrent rollouts (`OSWORLD_MAX_PARALLEL_ROLLOUTS`; the
validated run used 128 sandboxes with 16 prompt groups in flight).

## 1. Prerequisites and dependencies

- A NeMo RL environment with submodules initialized (`git submodule update --init --recursive`), including a Gym checkout containing `benchmarks/osworld/configs/osworld_nemo_rl_opensandbox.yaml` (included since [RL #5432](https://github.com/NVIDIA-NeMo/RL/pull/5432)).
- Four homogeneous 8-GPU nodes for full OpenSandbox or AgentENV training, two 8-GPU nodes for the OpenSandbox smoke test, or one 8-GPU node for evaluation.
- A local Nemotron-Omni SFT checkpoint in Hugging Face layout, including `config.json` and `chat_template.jinja`.
- An OpenSandbox deployment with `OPENSANDBOX_BASE_URL` and `OPENSANDBOX_API_KEY` set, a warm KVM pool (`OSWORLD_POOL_REF`, default `osworld-kvm`), and capacity for at least 8 concurrent training VMs (32 for unsharded evaluation). Every compute node must reach the OpenSandbox API, and each VM must expose the OSWorld control API on port 5000.
  - [OpenSandbox 1.2.1 on Kubernetes](https://github.com/alibaba/OpenSandbox/blob/db708c218771a8d311356f0e96552c15df6e097a/server/opensandbox_server/services/k8s/kubernetes_service.py#L661-L672) rejects `poolRef` with the per-VM network policy Gym sends by default. This combination is unsupported unless the pool operator verifies that every VM already enforces equivalent or stricter egress restrictions (deny by default, allow only the run's model hosts).
  - Only for such a pool, set `env.nemo_gym.osworld_nano_omni_agent.responses_api_agents.osworld_agent.sandbox_provider_overrides.opensandbox.create.network_rule` to `inherit` in the OSWorld profile. Gym then sends no per-VM policy; the pool must enforce isolation.
- The pinned OSWorld task dependency (`JeffPengCoder/OSWorld@f32ab2b74e3ea66e6a8eb0d87876a12ce93904d5`) and NeMo Gym component environments (`osworld_agent`, `vllm_model`, `legacy_agent`) synced against the checked-out Gym lockfiles with Ray `>=2.58`.

Verify the required Gym profile is present in the checkout:

```bash
test -f 3rdparty/Gym-workspace/Gym/benchmarks/osworld/configs/osworld_nemo_rl_opensandbox.yaml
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
- `OPENSANDBOX_BASE_URL` and `OPENSANDBOX_API_KEY`, plus `OSWORLD_POOL_REF` (default `osworld-kvm`) for OpenSandbox only. Gym resolves both connection variables when loading the profile. If authentication is disabled and your deployment accepts an empty key, run `export OPENSANDBOX_API_KEY=''` instead of leaving it unset.
- `OSWORLD_RESULTS_DIR`: output directory for logs (optional; defaults to recipe `logs/...`)

## 4. Launch training

This stack uses the pre-rename `examples/run_grpo_single_controller.py`.
On current `main`, the same driver is `examples/run_single_controller.py`.

Select a recipe with the standard SingleController `--config` flag. The
driver applies Hydra overrides and validates the resolved configuration before
starting Ray. For example, to enable step-boundary checkpoints:

```bash
uv run --no-sync examples/run_grpo_single_controller.py \
  --config examples/nemo_gym/osworld_nano_omni_30ba3b_opensandbox_checkpoint.yaml \
  checkpointing.checkpoint_dir=/shared/results/osworld/checkpoints \
  logger.log_dir=/shared/results/osworld/logs
```

Use these files in `examples/nemo_gym/`:

- `osworld_nano_omni_30ba3b_opensandbox_smoke.yaml`: one prompt, two generations and one optimizer step.
- `osworld_nano_omni_30ba3b_opensandbox.yaml`: four-node B=8/N=8/K=8 training without checkpointing.
- `osworld_nano_omni_30ba3b_opensandbox_checkpoint.yaml`: the same training with checkpointing and resume. For a second job, reuse the checkpoint directory and set `grpo.max_num_steps` above the saved step.

For multi-node runs, pass the command as `COMMAND` to `ray.sub` inside
the allocated cluster.

## 5. Evaluate the SFT model or a trained checkpoint

Evaluation uses the legacy validation runner (`examples/nemo_gym/run_grpo_nemo_gym.py`)
because SingleController does not own the standalone evaluation loop. Both
evaluation profiles run four independent rollouts per task with binary rewards
(`reward_mode: binary`) on one 8-GPU node.

The earlier SFT and step-64 scores reported in [RL #4581](https://github.com/NVIDIA-NeMo/RL/pull/4581)
used temperature 0.6, top-p 0.95, at most 4,096 output tokens per turn and
200 desktop steps. The checked-in evaluation recipes instead use temperature
0.6, top-p 1.0, 16,384 tokens per turn and 100 desktop steps. Both use four
rollouts per task. The 361 tasks (including 29 infeasible tasks) are also the
training source, not a held-out set. Accuracy averages binary rewards over
rollouts; pass@4 counts tasks solved at least once.

The checkpoint evaluator sets `checkpointing.load_optimizer: false` and
`grpo.val_at_resume: true`. For a cross-runner smoke test, point
`OSWORLD_GRPO_VAL_DATA` at a small shard and enable `logger.wandb_enabled=true`.
Check that the log reports the expected restored step, fresh validation at
that step and an early exit before the first optimizer update.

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

## 6. AgentENV same-state training

`osworld_nano_omni_30ba3b_agentenv_same_state.yaml` extends the
checkpointed OSWorld v1 recipe for AgentENV microVMs with same-state group
forks (`B=32` prompts × `N=4` siblings, `rollout_recovery.target_level:
prompt_group`), Dr.GRPO (`grpo.adv_estimator.normalize_rewards: false`,
`use_leave_one_out_baseline: false`), token-level IS correction capped at
`actor_importance_sampling_ratio_max: 10.0`, and per-segment binary-KL
`seq-mask-tis` gating (`0.01`).

The recipe uses FlashREINFORCE's binary-KL filtering and bounded actor
importance weights, **not** its `flash_reinforce` advantage estimator.
Set the model, chat template and training data paths, `OSWORLD_CACHE_ROOT` and `OSWORLD_CHECKPOINT_DIR` as in section 3.
The AgentENV variables below replace the OpenSandbox connection settings.

```bash
uv run --no-sync examples/run_grpo_single_controller.py \
  --config examples/nemo_gym/osworld_nano_omni_30ba3b_agentenv_same_state.yaml
```

The AgentENV template selects a VM image, not a benchmark version. The
input JSONL determines which tasks run.

AgentENV-specific environment variables:

- `AGENTENV_URL` and `AGENTENV_API_KEY`: endpoint and credential for your AgentENV deployment.
- `AGENTENV_TEMPLATE` (default `osworld-slim`): an untagged template name. For a tagged name or template ID, set `sandbox_spec.provider_options.template` on the OSWorld agent instead. A fixed provider template overrides image sampling.
- `AGENTENV_TEMPLATE_WEIGHTS` *(optional)*: weights for sampling untagged template names. Each sibling requests an image, but all siblings run from the snapshot prepared for the first claim. The optional task artifact `run.json` records the requested `sandbox_image` for each rollout, which may differ from the shared snapshot's template. Do not use this field to reconstruct the actual template mix.
- `OSWORLD_RLVR_FUNCTIONS_ROOT` *(optional)*: directory of frozen per-task evaluator modules (`<task_id>/getters/` and `<task_id>/metrics/`). Leave unset for standard OSWorld tasks.
- `OSWORLD_CANONICAL_HARNESS_ROOT`, `OSWORLD_CANONICAL_AGENT_SHA256`, `OSWORLD_CANONICAL_FEEDBACK_SHA256` *(optional)*: leave all three unset for Gym's bundled harness. For an external checkout, set the root to a directory readable by every worker and supply the lowercase SHA-256 hex digests of `mm_agents/nvidia/nemotron_agent.py` and `desktop_env/execution_feedback.py`, respectively.
- `OSWORLD_TOP_P` *(optional)*: overrides `policy.generation.top_p` (default `1.0`).

The pinned Gym revision includes the AgentENV fork registry ([Gym #6458](https://github.com/NVIDIA-NeMo/Gym/pull/6458)) and strict snapshot claims ([Gym #7686](https://github.com/NVIDIA-NeMo/Gym/pull/7686)).
This recipe enables `fork_rollout_groups` and the Gym profile sets `fork_require_snapshot: true`.
Keep the OSWorld agent at one worker (`num_workers: 1`) because Gym tracks claims in process-local memory.
If a sibling arrives after the claim timeout or cannot claim the shared snapshot, Gym fails `/run` with HTTP 500 (`infrastructure_error`) instead of starting a fresh desktop.
With `prompt_group` recovery, NeMo RL discards the entire attempt, including completed siblings, and retries all four with the same `_ng_group_id` and an incremented `_ng_group_attempt`.
Gym prepares one new shared snapshot for that attempt. The recipe allows up to eight infrastructure attempts per prompt, including the first.

Optional Slurm wrapper scripts for OSWorld v1 deployment are tracked separately
in [RL #5637](https://github.com/NVIDIA-NeMo/RL/pull/5637) and its AgentENV
deployment follow-up branch.
