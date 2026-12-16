#!/usr/bin/env bash
# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# Functional test for SDPO: a 1-GPU, 2-step run of `sdpo_train` on GSM8K.
#
# Layers CLI overrides on configs/sdpo_gsm8k_1B.yaml to shrink the rollout
# batch and to run the LiveCodeBench setting: combined feedback, the
# trust-region teacher and the rollout importance-sampling clip. With combined
# feedback a rollout gets a teacher whether the step's rollouts all fail (the
# environment feedback) or all succeed (a peer's solution). Then checks the
# logged metrics.
#
# Discovered by the shared research functional-test runner.
# Usage from the repository root:
#   bash research/sdpo/tests/functional/sdpo.sh
set -euo pipefail
PROJECT_ROOT=$(cd "$(dirname "$0")/../.." && pwd)
NEMO_RL_ROOT=$(realpath "$PROJECT_ROOT/../..")
cd "$PROJECT_ROOT"
uv sync --locked --inexact --group test
PY=${NRL_PYTHON:-uv run --locked --no-sync python}

LOG_DIR="${LOG_DIR:-results/sdpo/$(date +%Y%m%d_%H%M%S)}"
RUN_LOG="$LOG_DIR/run.log"
JSON_METRICS="$LOG_DIR/metrics.json"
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
  sdpo.feedback_source=combined \
  sdpo.teacher_regularization=trust_region \
  +loss_fn.rollout_importance_sampling_clip=2.0 \
  policy.train_global_batch_size=8 \
  policy.train_micro_batch_size=1 \
  cluster.gpus_per_node=1 \
  cluster.num_nodes=1 \
  checkpointing.enabled=false \
  logger.wandb_enabled=false \
  logger.tensorboard_enabled=true \
  logger.monitor_gpus=false \
  logger.log_dir="$LOG_DIR/logs" \
  "$@" \
  2>&1 | tee "$RUN_LOG"

grep -q "SDPO training complete." "$RUN_LOG"

$PY "$NEMO_RL_ROOT/tests/json_dump_tb_logs.py" "$LOG_DIR/logs" --output_path "$JSON_METRICS"
$PY "$NEMO_RL_ROOT/tests/check_metrics.py" "$JSON_METRICS" \
  "all_finite(data['train/loss'])" \
  "max(data['train/loss']) > 0" \
  "all_finite(data['train/grad_norm'])" \
  "min(data['sdpo/frac_with_demo_pre_train']) > 0" \
  "max(data['sdpo/frac_teacher_too_long']) == 0"
echo "Functional test passed: run_sdpo.py completed 2 steps with an active SDPO loss"
