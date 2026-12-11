# NeMo RL v2 + OSWorld

This directory documents the OSWorld training and evaluation recipes on NeMo RL:

- NeMo RL v2 `SingleController` + `TransferQueue` data plane
- 4 nodes x 8 GPUs (`grpo_nemotron_omni_30ba3b_osworld_v2_cc_molt_b8k8_checkpoint.yaml`)
- B=8 prompt groups, N=8 generations per prompt, and K=8 groups in flight
- Molt-aligned `reinforce_plus_plus` (`minus_baseline: true`) with rewards clipped to `[0, 1]`
- token-level importance sampling and `seq-mask-tis` `[0.99, 1.01]`
- router replay (`router_replay.enabled: true`) and context-compaction Forest trajectory splitting
- windowed sampling with maximum staleness 1
- full step-boundary policy, optimizer, dataloader, sampler, and TransferQueue checkpoint/resume

Mid-turn VM snapshots are not part of this recipe; recovery is at a completed
optimizer-step boundary.

### Agent settings

The recipe trains through Gym's
`benchmarks/osworld/configs/osworld_nemo_rl_opensandbox.yaml` profile, and
`grpo_nemotron_omni_30ba3b_osworld_v2_cc_molt_b8k8.yaml` pins the agent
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
- Four homogeneous 8-GPU nodes for the full `molt_b8k8` recipe (one 8-GPU node for the `osworld_v2_cc` smoke config or evaluation profiles).
- A local Nemotron-Omni SFT checkpoint in Hugging Face layout, including `config.json` and `chat_template.jinja`.
- An OpenSandbox deployment with a live API credential (`OPENSANDBOX_BASE_URL` and, when enabled, `OPENSANDBOX_API_KEY`), a warm KVM pool (`OSWORLD_POOL_REF`, default `osworld-kvm`), and capacity for at least 8 concurrent training VMs (32 for unsharded evaluation). Every compute node must reach the OpenSandbox API, and each VM must expose the OSWorld control API on port 5000.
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

Build the 5-repeat, 1,805-row training file with the Molt recipe's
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
  --num-repeats 1 \
  --max-output-tokens 16384
wc -l /shared/data/osworld/eval-361.jsonl
# expected: 361
```

Regenerate files prepared without `--max-output-tokens`: the script's generic
default is 4,096 tokens per row, and the launcher cannot raise that row cap.

## 3. Required environment variables

Set these variables before validating or launching a recipe:

- `NANO_OMNI_MODEL_NAME`: path to the local Nemotron-Omni SFT checkpoint
- `NANO_OMNI_CHAT_TEMPLATE`: path to `chat_template.jinja`
- `OSWORLD_GRPO_TRAIN_DATA`: path to prepared `train-5x.jsonl` (training)
- `OSWORLD_GRPO_VAL_DATA`: path to prepared `eval-361.jsonl` or a disjoint shard (evaluation)
- `OSWORLD_EVAL_CHECKPOINT_DIR`: checkpoint root containing `step_N` directories (checkpoint evaluation only)
- `OPENSANDBOX_BASE_URL` (and `OPENSANDBOX_API_KEY` if enabled), plus `OSWORLD_POOL_REF` (default `osworld-kvm`)
- `OSWORLD_RESULTS_DIR`: output directory for logs and checkpoints (optional; defaults to recipe `logs/...`)

## 4. Validate and launch training

Validate the resolved SingleController configuration without launching training:

```bash
uv run --no-sync examples/nemo_gym/launch_osworld_v2_cc.py \
  --molt-b8k8-checkpoint \
  --validate-only
```

Launch training with the SingleController entry point (directly inside an
allocated Ray cluster or via NeMo RL's existing `ray.sub` launcher as
`COMMAND`):

```bash
uv run --no-sync examples/nemo_gym/launch_osworld_v2_cc.py \
  --molt-b8k8-checkpoint \
  checkpointing.checkpoint_dir=/shared/results/osworld/checkpoints \
  logger.log_dir=/shared/results/osworld/logs
```

Available recipe presets in `launch_osworld_v2_cc.py`:

- default (`grpo_nemotron_omni_30ba3b_osworld_v2_cc.yaml`): 1-prompt, 2-generation SingleController smoke config
- `--molt-b8k8` (`grpo_nemotron_omni_30ba3b_osworld_v2_cc_molt_b8k8.yaml`): 4-node B=8/N=8/K=8 Molt-aligned recipe
- `--molt-b8k8-checkpoint` (`grpo_nemotron_omni_30ba3b_osworld_v2_cc_molt_b8k8_checkpoint.yaml`): adds step-boundary checkpointing and resume
- `--flashreinforce-b32n4` (`grpo_nemotron_omni_30ba3b_osworld_v2_flashreinforce_b32n4.yaml`): B=32/N=4 AgentENV same-state-fork recipe with binary-KL `seq-mask-tis` gating and bounded per-token IS weights

To launch across 4 Slurm nodes, pass the command above as `COMMAND` to NeMo RL's
top-level `ray.sub` script following `docs/cluster.md`.

## 5. Evaluate the SFT model or a trained checkpoint

Evaluation uses the legacy validation runner (`examples/nemo_gym/run_grpo_nemo_gym.py`)
because SingleController does not own the standalone evaluation loop. Both
evaluation profiles run four independent rollouts per task with binary rewards
(`OSWORLD_REWARD_MODE=binary`) on one 8-GPU node:

```bash
# SFT evaluation
uv run --no-sync examples/nemo_gym/run_grpo_nemo_gym.py \
  --config examples/nemo_gym/grpo_nemotron_omni_30ba3b_osworld_v2_inference_v1_parity.yaml \
  logger.log_dir=/shared/results/osworld/eval-sft

# Trained checkpoint evaluation (requires OSWORLD_EVAL_CHECKPOINT_DIR)
uv run --no-sync examples/nemo_gym/run_grpo_nemo_gym.py \
  --config examples/nemo_gym/grpo_nemotron_omni_30ba3b_osworld_v2_checkpoint_inference_v1_parity.yaml \
  logger.log_dir=/shared/results/osworld/eval-ckpt
```

For parallel evaluation across multiple jobs, split `eval-361.jsonl` into
disjoint shards, set `OSWORLD_GRPO_VAL_DATA` to one shard per job, and
aggregate completed episodes with `reward == 1` over total completed episodes.

## 6. FlashREINFORCE B32/N4 on AgentENV

`grpo_nemotron_omni_30ba3b_osworld_v2_flashreinforce_b32n4.yaml` extends the
checkpointed OSWorld v2 recipe for AgentENV microVMs with same-state group
forks (`B=32` prompts × `N=4` siblings, `rollout_recovery.target_level:
prompt_group`), Dr.GRPO (`grpo.adv_estimator.normalize_rewards: false`,
`use_leave_one_out_baseline: false`), token-level IS correction capped at
`actor_importance_sampling_ratio_max: 10.0`, and per-segment binary-KL
`seq-mask-tis` gating (`0.01`).

Validate and launch with `--flashreinforce-b32n4`:

```bash
uv run --no-sync examples/nemo_gym/launch_osworld_v2_cc.py \
  --flashreinforce-b32n4 \
  --validate-only
```

AgentENV-specific environment variables:

- `AGENTENV_URL`, `AGENTENV_API_KEY`, `AGENTENV_TEMPLATE`: endpoint, credential, and OSWorld template for your AgentENV deployment (optional `AGENTENV_TLS_CA` and `AGENTENV_TEMPLATE_WEIGHTS`).
- `OSWORLD_RLVR_FUNCTIONS_ROOT` *(optional)*: directory of frozen per-task evaluator modules (`<task_id>/getters/` and `<task_id>/metrics/`). Leave unset for standard OSWorld tasks.
- `OSWORLD_CANONICAL_HARNESS_ROOT`, `OSWORLD_CANONICAL_AGENT_SHA256`, `OSWORLD_CANONICAL_FEEDBACK_SHA256` *(optional)*: leave unset to use Gym's bundled canonical harness; set all three to override with a verified external checkout.
- `OSWORLD_TOP_P` *(optional)*: overrides `policy.generation.top_p` (default `1.0`).

Requires Gym's `benchmarks/osworld/configs/osworld_nemo_rl_agentenv_flashreinforce.yaml`
profile (tracked in [Gym #6458](https://github.com/NVIDIA-NeMo/Gym/pull/6458)).
Optional Slurm wrapper scripts for OSWorld v2 deployment are tracked separately
in [RL #5637](https://github.com/NVIDIA-NeMo/RL/pull/5637) and its AgentENV
deployment follow-up branch.
