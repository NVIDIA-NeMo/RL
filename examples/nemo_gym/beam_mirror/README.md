# Beam LoRA on SWE Mirror Gym

Train Beam with asynchronous GRPO using NeMo RL’s SingleController and the `windowed` sampler.
This example ports the Miles Mirror recipe.
NeMo Gym’s SimpleAgent calls a single `bash` tool for up to 40 turns per attempt.
Each attempt has its own OpenEnv WebSocket session. Only the resources server can request a terminal grade.

## Use the tested NeMo RL runtime

The current `feat/beam-integration` branch predates the launcher and Gym integration used for this run.
Use the tested NeMo RL revision and its pinned submodules to run the recipe.
The older `run_grpo_single_controller.py` entry point on the integration branch cannot run this configuration as written.

From this repository root, set `NRL_RUNTIME` to a new absolute directory on the shared filesystem.
If your NeMo RL remote is named something other than `origin`, set `NRL_REMOTE` to its name.
The following commands create a separate checkout and copy only the recipe and its adapter into it.

```bash
mkdir "${NRL_RUNTIME:?Set NRL_RUNTIME to a new directory}"
git -C "$NRL_RUNTIME" init
git -C "$NRL_RUNTIME" fetch --depth=1 "$(git remote get-url "${NRL_REMOTE:-origin}")" e8558b9b6fac78c2479b8b423be991eabc18f1f9
git -C "$NRL_RUNTIME" checkout --detach FETCH_HEAD
git -C "$NRL_RUNTIME" submodule update --init --recursive
git archive HEAD examples/nemo_gym/beam_mirror examples/nemo_gym/resources_servers/openenv_exec | tar -x -C "$NRL_RUNTIME"
cd "$NRL_RUNTIME"
```

Use this checkout for the following steps, including the offline tests.
Use the same checkout on the Ray driver and workers.

## Prerequisites

- The original Beam checkpoint and tokenizer, vLLM with Beam tool and reasoning parsers, and the NeMo Gym and Megatron Bridge submodules pinned by NeMo RL.
- A Ray cluster with the pinned TransferQueue dependency on the driver and workers.
- A trusted Mirror task catalog, task images, verifier files and a compatible remote Terminal-Bench 2 (TB2) OpenEnv service. The service and images are external to this example.
- Shared paths for the prepared Gym datasets, logs and checkpoints. Keep the original catalog, verifier files, credentials and reference solutions outside agent sandboxes.

The default [configuration](grpo.yaml) uses six nodes with eight H200 GPUs each.

| Role | Nodes | GPUs | Configuration |
| --- | ---: | ---: | --- |
| Training and log probabilities | 2 | 16 | Megatron TP 8, EP 16, expert TP 1 |
| Rollouts and evaluation | 4 | 32 | Two vLLM engines with TP 16 each |

## Prepare the tasks

[The frozen Miles split](mirror-split.json) selects 53 training and 14 held-out tasks from 127 candidates.
The other 60 tasks are excluded. This selection was based on earlier solver results, so the score describes the selected subset.
Record the model revision, image digests and verifier hashes for each run. Historical catalogs can have different prompts, images and tests from the dataset revision recorded in the split.

Set `MIRROR_SOURCE` to the trusted runtime directory. Its `catalog.json` must contain a `tasks` array with one record for each candidate.
Each record supplies `task_id`, `split` (`train` or `test` for the selected tasks), `instruction`, `image` pinned by SHA-256, `base_commit` and `verifier_files`.
The last field maps file names, including `test.sh`, to SHA-256 digests for the files under `tasks/<task_id>/tests/`.

Set `RUNTIME` and `GYM_DATA` to fresh directories. From the NeMo RL root, run the following commands.

```bash
recipe="$PWD/examples/nemo_gym/beam_mirror"
python "$recipe/prepare_catalog.py" "$MIRROR_SOURCE" "$RUNTIME"
python "$recipe/prepare.py" "$RUNTIME/catalog.json" "$GYM_DATA"
```

Give the filtered catalog and verifier tree in `RUNTIME` to the trusted service. The trainer needs only the two JSONL files in `GYM_DATA`.
`prepare.py` checks the frozen split and writes the selected task ID to each row. Regenerate both files if your rows still use `mirror_id` instead of `task_id`.

## Connect to OpenEnv

Set `OPENENV_URL` to an OpenEnv endpoint reachable by the Gym workers. It must serve the filtered Mirror catalog and support 128 concurrent sessions for the default configuration.
Set `OPENENV_FORK` to the matching OpenEnv client checkout on each worker. The recipe imports the client from `src/` and `envs/tbench2_env/`.

The [OpenEnv adapter](../resources_servers/openenv_exec/app.py) extends NeMo Gym’s OpenEnv resources server for asynchronous clients.
It reads `task_id` from each row. The agent’s `bash` tool and Gym’s `/step` route both accept only a command. Only `/verify` requests an evaluation.
The recipe sets `required_grade_info` in [grpo.yaml](grpo.yaml) to match the Terminal-Bench 2 verifier.

Check that the endpoint supports these operations before training.

| Request | Expected response |
| --- | --- |
| `reset(task_id=...)` | A successful, nonterminal observation with the requested task ID. |
| `exec` | A successful, nonterminal observation with command output. A nonzero shell exit code is still a successful tool invocation. |
| `evaluate` | A successful terminal response with a binary reward, `info.evaluation_status="graded"` and `info.harness="tests/test.sh"`. The service should apply the agent’s diff to a clean checkout before running the verifier. |

Use the latest session cookie from each successful response, as SimpleAgent does.
The signed cookie identifies the attempt and the last acknowledged step. If Gym resends a command after losing the reply, the adapter rejects the stale cookie before executing the command again.
An interrupted command or an unacknowledged step makes the attempt ineligible for grading. Gym masks a missing or invalid grade and retains the first verdict for verification retries.

The adapter limits tool output to 20,000 characters and waits up to 2,100 seconds per message.
The environment server sets a 5,400-second episode deadline. The adapter uses that same duration for `session_ttl_s`, the lifetime of a seeded session in seconds.
If the agent exits before verification, the adapter closes the abandoned client when that lifetime expires and retries failed closes.

## Run training

Set `BEAM_CHECKPOINT` to the model directory and `BEAM_LOG_DIR` and `BEAM_CHECKPOINT_DIR` to fresh shared paths.
Authenticate the driver with W&B, set `WANDB_ENTITY` and a unique `WANDB_RUN_ID`, and propagate the environment to Ray workers.
Prepare the server virtual environments as described in the NeMo Gym documentation. Run from the NeMo RL root.

```bash
export WANDB_MODE=online
export MIRROR_TRAIN_JSONL="$GYM_DATA/train.jsonl"
export MIRROR_HELDOUT_JSONL="$GYM_DATA/heldout.jsonl"
export NEMO_GYM_EXTRA_ROOTS="$PWD/examples/nemo_gym"
export PYTHONPATH="$PWD:$PWD/examples/nemo_gym:$OPENENV_FORK/src:$OPENENV_FORK/envs:${PYTHONPATH:-}"
curl -fsS "$OPENENV_URL/health"
uv run --extra nemo_gym --extra vllm python examples/run_single_controller.py \
  --config "$NEMO_GYM_EXTRA_ROOTS/beam_mirror/grpo.yaml"
```

Each of the 100 updates uses eight groups of eight attempts. Up to 16 groups can run concurrently.
Dynamic sampling drops groups without reward variation. Masked attempts do not vote in that decision.
The `windowed` sampler accepts ready groups that started within four policy versions of the trainer.

Megatron trains rank-16 LoRA adapters with alpha 32 on attention and MLP projections. vLLM receives the merged weights.
The learning rate warms up for 10 updates on a 400-step cosine schedule. Each update saves the training state and data plane snapshot. The two most recent checkpoints are retained.

## Interpret results

Validation runs before training and every five updates. The controller waits for outstanding training rollouts before each validation pass.
Use W&B’s `validation/accuracy` for the fraction of the 112 requested attempts that pass and `validation/pass_k` for the fraction of the 14 tasks solved at least once in eight attempts.
Training rewards reflect the dynamic sampling filter. A failed verification is masked and excluded from training. A valid zero reward counts as an unsuccessful attempt.

For GPU utilization, map the Ray node indices to Megatron and vLLM workers for the current run.
Average `ray/node.<node>.gpu.<index>.util` across each pool at each timestamp, then average those samples over the same time window for both roles.
Use `ray/node.<node>.gpu.<index>.mem_gb` for memory per GPU. Node order can change between runs.

## Test without GPUs

With Gym dependencies installed, run the offline tests from the repository root.

```bash
export PYTHONPATH="$PWD/examples/nemo_gym:$PWD/3rdparty/Gym-workspace/Gym:$PWD:${PYTHONPATH:-}"
python -m pytest -q -c /dev/null examples/nemo_gym/beam_mirror/test_mirror.py
```

These tests mock OpenEnv. A live check requires an OpenEnv endpoint with access to the task images and verifier files.
