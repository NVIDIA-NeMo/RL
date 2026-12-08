# NeMo RL v2 + OSWorld

This directory is the portable launcher for the validated OSWorld training path:

- NeMo RL v2 `SingleController`
- `TransferQueue` data plane
- 4 nodes x 8 GPUs
- B=8 prompt groups, N=8 generations per prompt, and K=8 groups in flight
- Molt-aligned REINFORCE group-mean baseline
- rewards clipped to `[0, 1]`
- token-level importance sampling and sequence-mask TIS `[0.99, 1.01]`
- R3/router replay and context-compaction trajectory splitting
- windowed sampling with maximum staleness 1
- full step-boundary policy, optimizer, dataloader, sampler, and TransferQueue
  checkpoint/resume

The exact recipe is
`examples/nemo_gym/grpo_nemotron_omni_30ba3b_osworld_v2_cc_molt_b8k8_checkpoint.yaml`.
Mid-turn VM snapshots are not part of this release; recovery is at a completed
optimizer-step boundary.

### Agent settings

The recipe trains through Gym's
`benchmarks/osworld/configs/osworld_nemo_rl_opensandbox.yaml` profile, and
`grpo_nemotron_omni_30ba3b_osworld_v2_cc_molt_b8k8.yaml` pins the agent
settings below under `env.nemo_gym.osworld_nano_omni_agent`. Several of them
differ from the Gym profile's defaults, so a run that composes the recipe
(for example inside a multi-environment config) trains the same agent without
these scripts or `env.example`. Each value can still be overridden with its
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
validated run used 128 sandboxes with 16 prompt groups in flight). The
sandbox side needs the OpenSandbox variables listed in section 5.

## 1. Prerequisites

The validated launcher requires:

- Linux x86_64, Slurm, and Pyxis/Enroot.
- Four homogeneous nodes with eight supported NVIDIA GPUs each.
- A filesystem visible at the same absolute path from the submit host and every
  compute node.
- The qualified immutable `.sqsh` image described below.
- A local Nemotron-Omni SFT checkpoint in Hugging Face layout, including
  `config.json` and `chat_template.jinja`.
- An OpenSandbox deployment with a live API credential, a warm KVM pool named
  `osworld-kvm` (or set `OSWORLD_POOL_REF`), and capacity for at least eight
  concurrent training VMs (32 for an unsharded evaluation). Every compute node
  must resolve and reach the protected OpenSandbox API; each VM must expose the
  OSWorld control API on port 5000.
- Access to GitHub/Python package indexes the first time NeMo Gym builds its
  shared component environment. The OSWorld dependency is pinned to
  `JeffPengCoder/OSWorld@f32ab2b74e3ea66e6a8eb0d87876a12ce93904d5`,
  Ray to a supported `>=2.58` release and the OpenSandbox SDK to the versions
  pinned by the checked-out RL/Gym lockfiles.

## 2. Clone the pinned code

```bash
git clone --recurse-submodules https://github.com/NVIDIA-NeMo/RL.git nemo-rl
cd nemo-rl
git submodule update --init --recursive
```

The checked-out Gym submodule must contain the OpenSandbox profile below.
RL's `9e2e5d0ad` Gym pin does not include it; the upstream
[Gym update](https://github.com/NVIDIA-NeMo/RL/pull/5432) at `91666f9`
does. If the file is missing, this checkout cannot launch the recipe as-is.
Check the prerequisite and record the exact source state with:

```bash
test -f 3rdparty/Gym-workspace/Gym/benchmarks/osworld/configs/osworld_nemo_rl_opensandbox.yaml
git rev-parse HEAD
git submodule status
```

## 3. Copy the qualified container

The 69.4 GB image is intentionally not stored in the git history. It is
published as verified split assets in the private
`jinglinglingling/nemo-rl-molt-osworld-backup` release
`osworld-v2-qualified-69764640`. On a destination cluster, authenticate `gh`
with access to that repository and reconstruct it directly into shared storage:

```bash
gh auth login
bash examples/nemo_gym/osworld_v2/download_container.sh /shared/containers
```

Alternatively, copy `rl-osworld-v2-qualified-69764640.sqsh` from an existing
cluster. In either case it must have this SHA-256 digest:

```text
1b4edcdeac017210e6abe25885372e025ac111c45aeb038bda334659436eb74e  rl-osworld-v2-qualified-69764640.sqsh
```

Verify it once:

```bash
sha256sum /shared/containers/rl-osworld-v2-qualified-69764640.sqsh
```

`submit.sh` verifies the digest again by default. Do not replace this image with
a moving nightly tag; that was the source of earlier environment drift.

## 4. Prepare the 361-task training dataset

Generate the 361-task JSONL from Gym's pinned OSWorld dependency. The full
dataset is not checked in to the Gym submodule.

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
manifest before evaluation. Provenance now lives under
`osworld_dataset_provenance`.

Prepare the corresponding one-copy, 361-task file for the OpenSandbox
evaluator:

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

## 5. Configure the cluster

Copy the template to a private location, fill in every required path and
credential, and restrict its permissions:

```bash
cp examples/nemo_gym/osworld_v2/env.example /shared/private/osworld-v2.env
chmod 600 /shared/private/osworld-v2.env
${EDITOR:-vi} /shared/private/osworld-v2.env
```

Required values are:

- `CONTAINER`
- `NANO_OMNI_MODEL_NAME`
- `NANO_OMNI_CHAT_TEMPLATE`
- `OSWORLD_GRPO_TRAIN_DATA`
- `OPENSANDBOX_BASE_URL` and, when enabled by the service,
  `OPENSANDBOX_API_KEY`
- `SLURM_ACCOUNT` and `SLURM_PARTITION`
- `OSWORLD_RESULTS_ROOT`

The default 4-hour segment saves a clean checkpoint by 3h40m. If the cluster
uses a different time limit, change both `OSWORLD_JOB_TIME` and
`OSWORLD_CHECKPOINT_MUST_SAVE_BY`, leaving enough time for the synchronous
full-model checkpoint.

## 6. Submit

An optional host-side dry run performs every check and builds the mount list
without calling `sbatch`:

```bash
OSWORLD_SUBMIT_DRY_RUN=1 \
  bash examples/nemo_gym/osworld_v2/submit.sh /shared/private/osworld-v2.env
```

Submit the training job:

```bash
bash examples/nemo_gym/osworld_v2/submit.sh \
  /shared/private/osworld-v2.env
```

Before calling `sbatch`, the launcher:

1. validates all required files and the container checksum;
2. prepares the four shared runtime libraries needed by the qualified image;
3. mounts the checkout at `/opt/nemo-rl` and mounts model, data, cache, and
   result paths at identical paths inside the container;
4. syntax-checks the shell launchers; and
5. configures the Ray head and workers to use the qualified driver venv.

Each node then checks Python 3.13.14, Ray >=2.58, RL/Gym import provenance, and
the fully resolved SingleController configuration before model loading begins.

The command prints `series_root`, `checkpoint_dir`, and the submitted Job ID.
Useful checks are:

```bash
squeue -j JOB_ID -o '%.18i %.12T %.30j %.10M %.20R'
sacct -j JOB_ID --format=JobID,State,ExitCode,Elapsed
cat SERIES_ROOT/submissions.tsv
less SERIES_ROOT/segments/segment-001/slurm-JOB_ID.out
less SERIES_ROOT/segments/segment-001/JOB_ID-logs/ray-driver.log
```

## 7. Continue or chain segments

Checkpoints are written to `SERIES_ROOT/checkpoints/step_N`. To continue an
existing series, set this in the private environment file and submit again:

```bash
OSWORLD_SERIES_ROOT=/shared/results/nemo-rl-v2-osworld/existing-series
```

The launcher chooses the next unused segment directory and the trainer restores
the latest complete `step_N` automatically. To queue several segments at once,
set `OSWORLD_CHAIN_LENGTH`. The default dependency is `afterok`; use
`OSWORLD_CHAIN_DEPENDENCY=afterany` only when the site's expected time-limit
termination is nonzero and the checkpoint has been independently verified.

## 8. Evaluate the SFT model or a NeMo RL checkpoint

Set `OSWORLD_GRPO_VAL_DATA` in the private environment file to the prepared
361-task file. The SFT evaluation runs four independent rollouts per task on
one 8-GPU node:

```bash
bash examples/nemo_gym/osworld_v2/submit_eval.sh sft \
  /shared/private/osworld-v2.env
```

To evaluate a trained policy, also set `OSWORLD_EVAL_CHECKPOINT_DIR` to the
directory containing complete `step_N` checkpoints, then run:

```bash
bash examples/nemo_gym/osworld_v2/submit_eval.sh checkpoint \
  /shared/private/osworld-v2.env
```

The launcher selects the matching evaluation recipe, requests one node, and
validates the resolved config on every node. It uses binary rewards so accuracy
and pass@4 count only fully solved tasks. Training still uses raw rewards by
default. The current evaluator uses 361 tasks and four rollouts per task, but
its default 100-step, top-p 1.0, 16,384-output-token OpenSandbox settings differ
from the [earlier comparison](https://github.com/NVIDIA-NeMo/RL/pull/4581),
which used up to 200 turns, top-p 0.95, and up to 4,096 output tokens per turn
on AgentENV.
Increase `OSWORLD_JOB_TIME` if 1,444 episodes exceed the default wall time.

For parallel evaluation, split `eval-361.jsonl` into disjoint shards and pass
one shard as the final argument to each submission:

```bash
bash examples/nemo_gym/osworld_v2/submit_eval.sh checkpoint \
  /shared/private/osworld-v2.env /shared/data/osworld/eval-q01.jsonl
```

Never overlap task rows across shards. Aggregate the total count of episodes
with `reward == 1` over the total number of completed episodes.

These intentionally use the legacy validation runner because SingleController
does not own the evaluation loop. Training itself remains entirely on
SingleController + TransferQueue.

## Troubleshooting

- A checksum mismatch means the container is not the validated image. Do not
  suppress it unless the image was copied through a system that independently
  verified content integrity.
- A failure in `osworld-v2-node-preflight-ok` is an image, mount, submodule, or
  Ray-version problem; training has not started.
- OpenSandbox setup failures should be diagnosed from the Gym server logs and
  guest control API before resubmitting. Confirm that the API key authorizes
  protected create/release operations, `OSWORLD_POOL_REF` exists with enough
  warm capacity, and all compute nodes can resolve `OPENSANDBOX_BASE_URL`.
- NeMo Gym environments are not relocatable. Keep `OSWORLD_GYM_VENV_DIR` on the
  shared destination cluster and let this image build it there.
