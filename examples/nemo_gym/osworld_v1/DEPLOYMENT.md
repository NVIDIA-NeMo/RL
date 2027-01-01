# Slurm deployment for OSWorld v1 on NeMo RL v2

Use a checkout that includes both the [OSWorld v1 recipes and evaluation support](https://github.com/NVIDIA-NeMo/RL/pull/4581) and the [shared Ray launcher](https://github.com/NVIDIA-NeMo/RL/pull/5837).
See `examples/nemo_gym/osworld_v1/README.md` for agent settings and dataset preparation. A submission dry run checks the image and mounts, but it does not start the container or validate the runtime.

## Files in this directory

- `download_container.sh`: imports a standard NeMo RL image with Enroot and prints the shared file path and SHA-256 for the launcher.
- `env.example`: template environment file for cluster paths, Slurm settings, and OpenSandbox credentials.
- `submit.sh` / `submit_eval.sh`: Slurm wrappers around top-level `ray.sub` with dry-run mount validation, segment directory management, and optional job chaining.
- `runtime_env.sh`: exports container paths and Python/uv locations, and checks the libraries staged by `submit.sh` from `runtime_libs.txt`.
- `node_setup.sh`: per-node preflight checks (Python, Ray, RL/Gym import provenance, training files or resolved evaluation config). `eval_gym.py` checks Gym settings for evaluation.
- `prepare_gym_agent.sh`: synchronizes and verifies cached NeMo Gym component venvs (`osworld_agent`, `vllm_model`, `legacy_agent`).
- `driver.sh` / `eval_driver.sh`: container driver entry points invoked by `ray.sub` for training and evaluation. Training uses `examples/run_single_controller.py --config examples/nemo_gym/osworld_nano_omni_30ba3b_opensandbox_checkpoint.yaml` so the standard driver validates the configuration once with all launch overrides.

## 1. Stage a standard NeMo RL image

Use the standard [NeMo RL release image](../../../fern/versions/nightly/pages/docker.md) with the
vLLM worker environments. No OSWorld-specific image or GitHub release access
is needed. Match the image's Python, Ray and vLLM versions to the checkout
mounted at `/opt/nemo-rl`.

**Use a cluster NeMo RL image.** If your site provides an immutable `.sqsh`,
use its shared path and the SHA-256 supplied by the maintainer. If it provides
a rolling nightly instead, take a snapshot so the image cannot change while
jobs are queued. Pin the trusted **source** before copying it:

```bash
(
  set -euo pipefail
  image=/shared/ci/rl.nightly.sqsh  # replace with your site's NeMo RL image
  dest="$(mktemp -d /shared/containers/nemo-rl.XXXXXXXX)"
  pin="$(sha256sum < "$image" | awk '{print $1}')"
  cp -- "$image" "$dest/nemo-rl.sqsh"
  printf 'CONTAINER=%q\nOSWORLD_CONTAINER_SHA256=%s\n' "$dest/nemo-rl.sqsh" "$pin"
)
```

If your cluster does not provide a compatible image, use **one** of the
following Enroot imports from the repository root. Choose a new output path
visible to every compute node.

**Build from this checkout** (including its submodules) when the published
images have different dependencies:

```bash
revision="$(git rev-parse --short HEAD)"
docker buildx build -f docker/Dockerfile --target release --build-context nemo-rl=. \
  --load -t "nemo-rl:$revision" .
bash examples/nemo_gym/osworld_v1/download_container.sh \
  "dockerd://nemo-rl:$revision" "/shared/containers/nemo-rl-$revision.sqsh"
```

**Import from [NGC](https://registry.ngc.nvidia.com/orgs/nvidia/containers/nemo-rl/tags)**
using a compatible tag available to your account. Sites with access to the
NeMo RL nightly can use `docker://nvcr.io#nvidian/nemo-rl:nightly`.
For an **access check only**, the example below imports the
[v0.8.0 release](https://github.com/NVIDIA-NeMo/RL/releases/tag/v0.8.0)
into a fresh directory. It ships vLLM 0.29.0; use the build above for
checkouts that require a different version.

```bash
dest="$(mktemp -d /shared/containers/nemo-rl.XXXXXXXX)"
bash examples/nemo_gym/osworld_v1/download_container.sh \
  'docker://nvcr.io#nvidia/nemo-rl:v0.8.0' "$dest/nemo-rl.sqsh"
```

Stage once and use the same file for training, resume and evaluation. Save
the printed `CONTAINER` and `OSWORLD_CONTAINER_SHA256` in the environment file
below. The checksum pins the **local SquashFS file**, not the registry manifest.
Separate Enroot imports can produce different bytes. Keep the pin outside the
image directory and do not regenerate it on each submission.

## 2. Configure the cluster environment file

Copy `env.example` outside the repository, fill in every required path and
credential, and restrict permissions:

```bash
cp examples/nemo_gym/osworld_v1/env.example /shared/private/osworld-v1.env
chmod 600 /shared/private/osworld-v1.env
${EDITOR:-vi} /shared/private/osworld-v1.env
```

Required values: `CONTAINER`, `OSWORLD_CONTAINER_SHA256`, `NANO_OMNI_MODEL_NAME`,
`NANO_OMNI_CHAT_TEMPLATE`, `OSWORLD_GRPO_TRAIN_DATA`, `OPENSANDBOX_BASE_URL`
(and `OPENSANDBOX_API_KEY` when enabled), `SLURM_ACCOUNT`, `SLURM_PARTITION`,
and `OSWORLD_RESULTS_ROOT`.

For optional Gym server tracing, set `NEMO_GYM_OTEL_ENABLED=1` in the environment file before submitting. Enabling telemetry only in the recipe is too late for the launcher to install tracing dependencies in the cached Gym environments.

Keep commas, colons and whitespace out of Pyxis paths, including the saved image path.
Use literal training and validation paths without `*`, `?` or `[`, including in symlink targets. The dataset loader treats those characters as patterns.
Avoid `%` and backslashes in the series directory, including the results root and
run name. Slurm interprets them in log paths. For training, leave
`OSWORLD_STORAGE_UNIT_PLACEMENT` unset or use `all`, `null` or a comma-separated
list of nonempty cluster names such as `train,inference`.

To verify access as a non-owner, stage the image from that account into a
fresh directory, or use a site-managed snapshot readable by that account.
Check the file against the saved pin using your own environment file. Do not
share API keys.

```bash
(
  source /shared/private/osworld-v1.env
  printf '%s  %s\n' "$OSWORLD_CONTAINER_SHA256" "$CONTAINER" | sha256sum --check -
)
```

Both launchers also verify the file before calling `sbatch`. If verification
fails, check the source and stage a fresh snapshot at a new path.

## 3. Dry run and submit training

Training requires four 8-GPU nodes. If you reserve a dedicated Ray head (`DEDICATED_RAY_HEAD=1`), set `OSWORLD_NUM_NODES` to at least `5`.

Both launchers resolve relative env files from your current directory. Set `OSWORLD_SBATCH_GRES` to an empty string if your partition does not use GRES. The default is `gpu:8`. The launchers ignore inherited `SBATCH_GRES`.

Ray steps need the OSWorld environment. Use a clean submission shell with only variables intended for the job. The launcher rejects restricted step exports: `SRUN_EXPORT_ENV` takes precedence over `SLURM_EXPORT_ENV`, and the effective setting must be unset or `ALL`.

For a one-step smoke test, start with a fresh series and an empty checkpoint directory. In the env file, set `OSWORLD_GRPO_MAX_STEPS=1` and `OSWORLD_CHAIN_LENGTH=1`. The file overrides inherited step settings. `OSWORLD_GRPO_MAX_STEPS` is the total optimizer step limit, not the number of extra steps after a resume. `OSWORLD_MAX_STEPS` limits agent actions per task.

```bash
OSWORLD_SUBMIT_DRY_RUN=1 \
  bash examples/nemo_gym/osworld_v1/submit.sh /shared/private/osworld-v1.env

bash examples/nemo_gym/osworld_v1/submit.sh /shared/private/osworld-v1.env
```

OSWorld opts into `RAY_STRICT_SETUP=1` so a failed preflight stops Ray startup.
Other `ray.sub` callers retain best-effort setup. Use a shared filesystem with
cross-node `flock` support for the run directories and Gym venv cache.

To continue an existing series, set `OSWORLD_SERIES_ROOT` and resubmit.
`submit.sh` reserves a new segment and records the Slurm job in `submissions.tsv`.
Submit all training jobs for a checkpoint directory on the same Slurm cluster, with `SBATCH_CLUSTERS` and `SLURM_CLUSTERS` unset. The writer file records job IDs, which can overlap across clusters.
Leave `SBATCH_ARRAY_INX` unset: each segment is for one job, not a job array. The wrapper clears `SBATCH_WAIT` so it can record the job ID immediately.
The launcher checks `squeue` for outstanding writers to the checkpoint directory without inheriting your job filters.
If a writer is still active, wait or set `OSWORLD_CHAIN_AFTER_JOB` to the indicated job ID. Set `OSWORLD_CHAIN_LENGTH` to queue chained segments (`afterok` by default). Keep the `.osworld-writers` file with the checkpoint directory.

If a training submission is interrupted before the launcher records the job ID, `.osworld-submitting` blocks another writer to the same checkpoint directory. After the submitter exits, use the segment path and job name in that file to check `squeue` and `sacct`. Remove only `.osworld-submitting` after confirming that Slurm rejected the job or that the job has finished. If the job's status is uncertain, do not retry against that directory.

To regenerate buffered prompts on resume, set `OSWORLD_DISCARD_REPLAY_ON_RESUME=1`.
This passes `checkpointing.load_replay_buffer=false` to SingleController and
leaves the original replay files intact. Training and evaluation inherit the
recipe's W&B setting. To log online, set both `OSWORLD_WANDB_ENABLED=true` and
`WANDB_MODE=online` and configure credentials in the job environment.

## 4. Dry run and submit evaluation

Evaluation needs one 8-GPU node. Leave `OSWORLD_NUM_NODES` unset in a shared env file so training requests four nodes and evaluation requests one. With `DEDICATED_RAY_HEAD=1`, set `OSWORLD_NUM_NODES=2` for evaluation and `OSWORLD_NUM_NODES=5` for training.

Leave training-only agent overrides such as `OSWORLD_LEGACY_RESPONSE_PARSER`, `OSWORLD_PARSE_RETRIES` and `OSWORLD_ROLLOUT_TIMEOUT_S` out of a shared env file so evaluation uses its own settings.

The mode selects the evaluation recipe. If you override `OSWORLD_EVAL_CONFIG`, use a path relative to the checkout or an absolute path readable inside the container. The wrapper does not mount a custom recipe automatically. Use `grpo.resume_mode=never` for `sft` and `grpo.resume_mode=required` for `checkpoint`.

Omit `env.nemo_gym.uv_venv_dir` so Gym uses the environments prepared with the OSWorld desktop dependencies. To change the root, set `OSWORLD_GYM_VENV_DIR` in the env file. An explicit recipe path must be absolute and resolve to the same directory.

The evaluator uses the GRPO training entrypoint. To stop before any training update, keep synchronous GRPO, `grpo.val_at_start=true` and, for checkpoint evaluation, `grpo.val_at_resume=true`. Use `grpo.stop_at_validation_metric=accuracy` (or `pass_k` with more than one generation per prompt) and a finite `grpo.stop_at_validation_threshold` at or below zero. Leave trajectory collection disabled.

Explicitly set `reward_mode: binary` on the OSWorld agent in the evaluation recipe, as the supplied recipes do. Otherwise Gym can inherit signed rewards from `OSWORLD_REWARD_MODE`. Disable `env.nemo_gym.effort_levels` by omitting it or setting `low_weight: 0`. Negative rewards can prevent the initial validation from stopping training.

If you use `env.nemo_gym.shards`, every shard must use the prepared venv root. Check that each OSWorld agent still has binary rewards after Gym loads its `config_paths` and applies the inherited settings and overrides. Shards that host only other servers do not need an OSWorld agent.

Node setup checks these settings and requires a single validation dataset. Its `data_path`, inherited from `data.default` if omitted, must point to the requested `OSWORLD_GRPO_VAL_DATA` shard. The agent's `asset_input_jsonl` may cover a larger set of tasks.

Keep `grpo.max_val_samples: null` in custom evaluation recipes. The Gym runner rejects a sample cap. To evaluate fewer tasks, prepare a smaller JSONL shard.

For checkpoint evaluation, point `OSWORLD_EVAL_CHECKPOINT_DIR` at the same parent directory as `checkpointing.checkpoint_dir`, not at `step_N` itself. A queued training dependency can still be writing when you submit. After dependencies finish, node setup checks the latest published step for `training_info.json`, nonempty `policy/weights` and a nonempty `train_dataloader.pt` before starting Ray.

Set `OSWORLD_GRPO_VAL_DATA` (and `OSWORLD_EVAL_CHECKPOINT_DIR` for checkpoint
evaluation) in the env file:

```bash
OSWORLD_SUBMIT_DRY_RUN=1 \
  bash examples/nemo_gym/osworld_v1/submit_eval.sh sft /shared/private/osworld-v1.env

bash examples/nemo_gym/osworld_v1/submit_eval.sh sft /shared/private/osworld-v1.env
bash examples/nemo_gym/osworld_v1/submit_eval.sh checkpoint /shared/private/osworld-v1.env
```

For parallel evaluation, pass a disjoint shard path as the optional third argument to `submit_eval.sh`.
Each submission gets a unique Slurm job name so `ray.sub`'s `singleton` dependency does not serialize the shards.
Shards get distinct series by default, even when launched in the same second. Explicitly sharing `OSWORLD_SERIES_ROOT` or `OSWORLD_RUN_NAME` gives each submission a distinct segment in that series.
