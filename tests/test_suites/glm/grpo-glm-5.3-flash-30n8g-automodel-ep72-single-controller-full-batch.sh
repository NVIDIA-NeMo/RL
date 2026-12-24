#!/bin/bash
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

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
source "${SCRIPT_DIR%%/tests/test_suites/*}/tests/test_suites/common.env"

# ===== BEGIN CONFIG =====
NUM_NODES=30
STEPS_PER_RUN=10
MAX_STEPS=10
NUM_RUNS=$(( (MAX_STEPS + STEPS_PER_RUN - 1) / STEPS_PER_RUN ))
NUM_MINUTES=150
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

test -d "$CKPT_DIR/step_$MAX_STEPS/policy/weights"
test -s "$CKPT_DIR/step_$MAX_STEPS/policy/optimizer/optim/.metadata"

# Retries use the published metrics file to skip completed runs.
uv run tests/json_dump_tb_logs.py "$LOG_DIR" --output_path "$JSON_METRICS.pending"
checks=()
for metric in loss grad_norm weight_version_lag_max gen_kl_error token_mult_prob_error reward; do
    checks+=("set(data['train/$metric']) == {str(i) for i in range(1, $MAX_STEPS + 1)}")
    checks+=("all_finite(data['train/$metric'])")
done
uv run tests/check_metrics.py "$JSON_METRICS.pending" "${checks[@]}" \
    'max(data["train/weight_version_lag_max"]) == 0' \
    'max(data["train/gen_kl_error"]) < 0.02' \
    'median(data["train/token_mult_prob_error"]) < 1.15' \
    'mean(data["train/reward"]) > 0.35'
mv "$JSON_METRICS.pending" "$JSON_METRICS"

# Clean up checkpoint directory after successful run to save space.
rm -rf "$CKPT_DIR"
