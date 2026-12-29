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

# Functional test of the shared-prompt update: two GRPO steps of Qwen3-0.6B on one
# GPU in exact mode, which must show the metric health of the ordinary update.
#
# Discovered by the shared research functional-test runner.
# Usage from the repository root:
#   bash research/prompt_side_gradient/tests/functional/grpo_shared_prompt.sh
set -euo pipefail
PROJECT_ROOT=$(cd "$(dirname "$0")/../.." && pwd)
NEMO_RL_ROOT=$(realpath "$PROJECT_ROOT/../..")
cd "$PROJECT_ROOT"
uv sync --locked --inexact --group test

EXP_DIR="$PROJECT_ROOT/tests/functional/$(basename "$0" .sh)"
LOG_DIR="$EXP_DIR/logs"
JSON_METRICS="$EXP_DIR/metrics.json"
rm -rf "$EXP_DIR"
mkdir -p "$LOG_DIR"

# Eight rollouts per step in one global batch of two microbatches, one per prompt.
uv run --locked --no-sync python run_grpo.py \
  --config configs/grpo_math_1B_shared_prompt.yaml \
  policy.model_name=Qwen/Qwen3-0.6B \
  grpo.num_prompts_per_step=2 \
  grpo.num_generations_per_prompt=4 \
  policy.train_global_batch_size=8 \
  cluster.gpus_per_node=1 \
  grpo.max_num_steps=2 \
  logger.tensorboard_enabled=true \
  logger.log_dir="$LOG_DIR" \
  logger.wandb_enabled=false \
  checkpointing.enabled=false \
  "$@" \
  2>&1 | tee "$EXP_DIR/run.log"

# No --frozen here: these are PEP 723 inline-metadata scripts and --frozen would
# demand a per-script lockfile.
uv run "$NEMO_RL_ROOT"/tests/json_dump_tb_logs.py "$LOG_DIR" --output_path "$JSON_METRICS"
uv run "$NEMO_RL_ROOT"/tests/check_metrics.py "$JSON_METRICS" \
  'max(data["train/gen_kl_error"]) < 0.002' \
  'min(data["train/probs_ratio_clamped_min"]) > 0.79' \
  'max(data["train/probs_ratio_clamped_max"]) < 1.21'

echo "Functional test OK: two GRPO steps with the shared-prompt update."
