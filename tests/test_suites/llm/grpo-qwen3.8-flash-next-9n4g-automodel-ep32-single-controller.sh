#!/bin/bash
# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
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

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
source "${SCRIPT_DIR%%/tests/test_suites/*}/tests/test_suites/common.env"

# ===== BEGIN CONFIG =====
NUM_NODES=9
GPUS_PER_NODE=4
STEPS_PER_RUN=40
MAX_STEPS=40
NUM_RUNS=$(( (MAX_STEPS + STEPS_PER_RUN - 1) / STEPS_PER_RUN ))
NUM_MINUTES=120
# ===== END CONFIG =====

exit_if_max_steps_reached
cd "$PROJECT_ROOT"
uv run examples/run_single_controller.py \
    --config "$CONFIG_PATH" \
    grpo.max_num_steps="$MAX_STEPS" \
    logger.log_dir="$LOG_DIR" \
    logger.wandb_enabled=true \
    logger.wandb.project=nemo-rl \
    logger.wandb.name="$EXP_NAME" \
    checkpointing.checkpoint_dir="$CKPT_DIR" \
    "$@" 2>&1 | tee "$RUN_LOG"

# WATCH reads the metric table for success. Retries use the final JSON file.
test -d "$CKPT_DIR/step_$MAX_STEPS/policy/weights"
test -d "$CKPT_DIR/step_$MAX_STEPS/policy/optimizer"
uv run tests/json_dump_tb_logs.py "$LOG_DIR" --output_path "$JSON_METRICS.pending"
# Thresholds calibrated from a 150-step GB200 9n4g run (steps 31-40 avg:
# reward +0.43, unfiltered_reward 0.73, gen_kl_error 0.00088, ~108s/step).
uv run tests/check_metrics.py "$JSON_METRICS.pending" \
    "set(data[\"train/loss\"]) == {str(i) for i in range(1, $MAX_STEPS + 1)}" \
    'all_finite(data["train/loss"])' \
    'all_finite(data["train/grad_norm"])' \
    'max(data["train/weight_version_lag_max"]) == 0' \
    'median(data["train/token_mult_prob_error"]) < 1.1' \
    "data['train/token_mult_prob_error']['$MAX_STEPS'] < 1.1" \
    'mean(data["train/gen_kl_error"]) < 0.005' \
    'max(data["train/reward"]) > 0.25'
mv "$JSON_METRICS.pending" "$JSON_METRICS"

# Clean up checkpoint directory after successful run to save space.
rm -rf "$CKPT_DIR"
