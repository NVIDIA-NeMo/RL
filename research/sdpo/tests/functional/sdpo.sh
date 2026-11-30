#!/usr/bin/env bash
# Functional test for SDPO: a 1-GPU, 2-step run of `sdpo_train` on GSM8K.
#
# Layers CLI overrides on configs/sdpo_gsm8k_1B.yaml to shrink the rollout
# batch, then checks that both training steps completed.
#
# Discovered by the shared research functional-test runner.
# Usage from the repository root:
#   bash research/sdpo/tests/functional/sdpo.sh
set -euo pipefail
PROJECT_ROOT=$(cd "$(dirname "$0")/../.." && pwd)
cd "$PROJECT_ROOT"
uv sync --locked --inexact --group test
PY=${NRL_PYTHON:-uv run --locked --no-sync python}

LOG_DIR="${LOG_DIR:-results/sdpo/$(date +%Y%m%d_%H%M%S)}"
RUN_LOG="$LOG_DIR/run.log"
mkdir -p "$LOG_DIR"
echo "Logging to: $LOG_DIR"

$PY run_sdpo.py \
  --config configs/sdpo_gsm8k_1B.yaml \
  sdpo.max_num_steps=2 \
  sdpo.num_prompts_per_step=2 \
  sdpo.num_generations_per_prompt=4 \
  sdpo.val_at_start=false \
  sdpo.val_at_end=false \
  sdpo.val_period=0 \
  policy.train_global_batch_size=8 \
  policy.train_micro_batch_size=1 \
  policy.max_total_sequence_length=512 \
  cluster.gpus_per_node=1 \
  cluster.num_nodes=1 \
  checkpointing.enabled=false \
  logger.wandb_enabled=false \
  logger.tensorboard_enabled=false \
  logger.monitor_gpus=false \
  logger.log_dir="$LOG_DIR/logs" \
  "$@" \
  2>&1 | tee "$RUN_LOG"

grep -q "Step 2 " "$RUN_LOG"
grep -q "SDPO training complete." "$RUN_LOG"
echo "Functional test passed: run_sdpo.py completed 2 steps"
