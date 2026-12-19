# Slurm deployment for OSWorld v1 on NeMo RL v2

This guide covers the optional Slurm/Pyxis cluster deployment scripts for the
OSWorld v1 training and evaluation recipes introduced in #4581 (see
`examples/nemo_gym/osworld_v1/README.md` for recipe details, agent settings,
and dataset preparation).

## Files in this directory

- `download_container.sh`: reconstructs and SHA-256-verifies the qualified `.sqsh` container image.
- `env.example`: template environment file for cluster paths, Slurm settings, and OpenSandbox credentials.
- `submit.sh` / `submit_eval.sh`: Slurm wrappers around top-level `ray.sub` with dry-run mount validation, segment directory management, and optional job chaining.
- `runtime_env.sh`: exports container paths, runtime libraries, and Python/uv locations inside the container.
- `node_setup.sh`: per-node preflight checks (Python, Ray, RL/Gym import provenance, training files or resolved evaluation config).
- `prepare_gym_agent.sh`: synchronizes and verifies cached NeMo Gym component venvs (`osworld_agent`, `vllm_model`, `legacy_agent`).
- `driver.sh` / `eval_driver.sh`: container driver entry points invoked by `ray.sub` for training and evaluation. Training uses `examples/run_single_controller.py --config examples/nemo_gym/osworld_nano_omni_30ba3b_opensandbox_checkpoint.yaml` so the standard driver validates the configuration once with all launch overrides.

## 1. Obtain the qualified container

The original GitHub release is **private**. A 404 can mean the signed-in
account lacks access. Obtain the qualified `.sqsh` from your cluster
administrator, or use a release mirror authorized for your team. A mirror
must contain the original `.parts.sha256` manifest and all split parts.
Do not substitute a nightly image.

To check access to a mirror, run the following as a non-owner, using a fresh
directory so the downloader cannot return an already cached image:

```bash
export CONTAINER_RELEASE_REPO=OWNER/REPOSITORY  # replace with your approved mirror
export CONTAINER_RELEASE_TAG=osworld-v2-qualified-69764640
gh release view "$CONTAINER_RELEASE_TAG" --repo "$CONTAINER_RELEASE_REPO"
dest="$(mktemp -d /shared/containers/osworld.XXXXXXXX)"
bash examples/nemo_gym/osworld_v1/download_container.sh "$dest"
sha256sum "$dest/rl-osworld-v2-qualified-69764640.sqsh"
```

The reconstructed file must have SHA-256
`1b4edcdeac017210e6abe25885372e025ac111c45aeb038bda334659436eb74e`.
Set `CONTAINER` to its absolute path. `submit.sh` verifies the digest again
by default. The `v2` in the image name and release tag identifies the NeMo RL
build, not the task set.

## 2. Configure the cluster environment file

Copy `env.example` outside the repository, fill in every required path and
credential, and restrict permissions:

```bash
cp examples/nemo_gym/osworld_v1/env.example /shared/private/osworld-v1.env
chmod 600 /shared/private/osworld-v1.env
${EDITOR:-vi} /shared/private/osworld-v1.env
```

Required values: `CONTAINER`, `NANO_OMNI_MODEL_NAME`,
`NANO_OMNI_CHAT_TEMPLATE`, `OSWORLD_GRPO_TRAIN_DATA`, `OPENSANDBOX_BASE_URL`
(and `OPENSANDBOX_API_KEY` when enabled), `SLURM_ACCOUNT`, `SLURM_PARTITION`,
and `OSWORLD_RESULTS_ROOT`.

## 3. Dry run and submit training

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
It checks `squeue` for outstanding writers to the checkpoint directory. If a
writer is still active, wait or set `OSWORLD_CHAIN_AFTER_JOB` to the indicated
job ID. Set `OSWORLD_CHAIN_LENGTH` to queue chained segments (`afterok` by
default). Keep the `.osworld-writers` file with the checkpoint directory.

To regenerate buffered prompts on resume, set `OSWORLD_DISCARD_REPLAY_ON_RESUME=1`.
This passes `checkpointing.load_replay_buffer=false` to SingleController and
leaves the original replay files intact. Training and evaluation inherit the
recipe's W&B setting. To log online, set both `OSWORLD_WANDB_ENABLED=true` and
`WANDB_MODE=online` and configure credentials in the job environment.

## 4. Submit evaluation

Set `OSWORLD_GRPO_VAL_DATA` (and `OSWORLD_EVAL_CHECKPOINT_DIR` for checkpoint
evaluation) in the env file:

```bash
bash examples/nemo_gym/osworld_v1/submit_eval.sh sft /shared/private/osworld-v1.env
bash examples/nemo_gym/osworld_v1/submit_eval.sh checkpoint /shared/private/osworld-v1.env
```

For parallel evaluation, pass a disjoint shard path as the optional third
argument to `submit_eval.sh`. Each shard gets a unique series by default, even
when launched in the same second. Explicitly sharing `OSWORLD_SERIES_ROOT` or
`OSWORLD_RUN_NAME` gives each submission a distinct segment in that series.
