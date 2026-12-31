#!/usr/bin/env bash
# Baseline Slurm submission using NeMo-RL's existing ray.sub (1 whole 8xH100 node, --exclusive)
# Runs the exact same 100-step GRPO single-controller benchmark (2 GPUs used: 1 trainer + 1 generator).
#
# Usage (from NeMo-RL repo root on Slurm login node):
#   CONTAINER=<NEMO_RL_SQUASHFS_IMAGE> \
#   MOUNTS="<SHARED_FS>:<SHARED_FS>,/home/<YOUR_USER>/script/export_env_vars.sh:/mnt/export_env_vars.sh:ro" \
#   GPUS_PER_NODE=8 \
#   COMMAND=infra/cluster_submit_poc/configs/slurm_raysub_single_job.sh \
#   sbatch --nodes=1 --gres=gpu:8 --account=<YOUR_SLURM_ACCOUNT> --partition=batch --time=02:30:00 --job-name=slurm-raysub-single ray.sub

set -euo pipefail
echo "=== SLURM-RAYSUB-SINGLE START: $(date -Is) ==="
echo "HOST=$(hostname) NPROC=$(nproc) SLURM_JOB_ID=${SLURM_JOB_ID:-unset}"
nvidia-smi -L

ORIG_UV_CACHE_DIR="${UV_CACHE_DIR:-/opt/nemo_rl_cache/uv}"
source /mnt/export_env_vars.sh
if [ -d "$ORIG_UV_CACHE_DIR" ]; then
  export UV_CACHE_DIR="$ORIG_UV_CACHE_DIR"
fi
export PATH="/opt/nemo_rl_venv/bin:$PATH"
export PYTHONPATH="$PWD:${PYTHONPATH:-}"
export RAY_USAGE_STATS_ENABLED=0

echo "=== Launching run_single_controller.py ($(date -Is)) ==="
/opt/nemo_rl_venv/bin/python -u examples/run_single_controller.py \
  --config examples/configs/grpo_math_1B_automodel_single_controller.yaml \
  grpo.max_num_steps=100 \
  logger.wandb_enabled=true \
  logger.wandb.project=a4-cluster-schedule \
  logger.wandb.name=slurm-raysub-single \
  logger.tensorboard_enabled=false

echo "=== SLURM-RAYSUB-SINGLE DONE: $(date -Is) ==="
