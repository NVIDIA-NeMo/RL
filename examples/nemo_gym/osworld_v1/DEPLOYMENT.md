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

Verify the SHA-256 digest of the immutable `.sqsh` container image (or use
`download_container.sh` if pulling split release assets):

```bash
bash examples/nemo_gym/osworld_v1/download_container.sh /shared/containers
sha256sum /shared/containers/rl-osworld-v2-qualified-69764640.sqsh
```

The `v2` in the published image name and release tag identifies the NeMo RL
build, not the task set. `submit.sh` verifies the digest again by default.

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

To continue an existing run series, set `OSWORLD_SERIES_ROOT` in the env file
and resubmit; `submit.sh` allocates the next segment directory and restores the
latest complete `step_N` checkpoint. Set `OSWORLD_CHAIN_LENGTH` to queue
chained segments (`afterok` by default).

## 4. Submit evaluation

Set `OSWORLD_GRPO_VAL_DATA` (and `OSWORLD_EVAL_CHECKPOINT_DIR` for checkpoint
evaluation) in the env file:

```bash
bash examples/nemo_gym/osworld_v1/submit_eval.sh sft /shared/private/osworld-v1.env
bash examples/nemo_gym/osworld_v1/submit_eval.sh checkpoint /shared/private/osworld-v1.env
```

For parallel evaluation, pass a disjoint shard path as the optional third
argument to `submit_eval.sh`.
