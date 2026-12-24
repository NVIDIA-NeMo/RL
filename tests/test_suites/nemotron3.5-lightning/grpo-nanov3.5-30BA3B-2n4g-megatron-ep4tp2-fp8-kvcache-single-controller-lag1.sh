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
NUM_NODES=2
GPUS_PER_NODE=4
STEPS_PER_RUN=10
MAX_STEPS=10
NUM_RUNS=$(( (MAX_STEPS + STEPS_PER_RUN - 1) / STEPS_PER_RUN ))
NUM_MINUTES=75
# ===== END CONFIG =====

exit_if_max_steps_reached
cd "$PROJECT_ROOT"
run_log_dir=$(mktemp -d "$LOG_DIR/run-XXXXXX")
uv run examples/run_single_controller.py \
    --config "$CONFIG_PATH" \
    grpo.max_num_steps="$MAX_STEPS" \
    logger.log_dir="$run_log_dir" \
    logger.wandb_enabled=true \
    logger.wandb.project=nemo-rl \
    logger.wandb.name="$EXP_NAME" \
    logger.monitor_gpus=true \
    logger.tensorboard_enabled=true \
    checkpointing.enabled=false \
    "$@" 2>&1 | tee "$RUN_LOG"

# Retries skip a completed run once the final metrics file exists.
uv run tests/json_dump_tb_logs.py "$run_log_dir" --output_path "$JSON_METRICS.pending"
# Legacy Nano runs averaged 0.0046 gen KL and 0.51 reward. Individual FP8 KV
# token ratios can spike even with router replay, so gate on gen KL.
uv run tests/check_metrics.py "$JSON_METRICS.pending" \
    "set(data['train/loss']) == {str(i) for i in range(1, $MAX_STEPS + 1)}" \
    'set(data["train/loss"]) == set(data["train/grad_norm"]) == set(data["train/weight_version_lag_max"])' \
    'set(data["train/loss"]) == set(data["train/gen_kl_error"]) == set(data["train/reward"])' \
    'all_finite(data["train/loss"])' \
    'all_finite(data["train/grad_norm"])' \
    'max(data["train/weight_version_lag_max"]) == 1' \
    'all_finite(data["train/gen_kl_error"])' \
    'mean(data["train/gen_kl_error"]) < 0.01' \
    'all_finite(data["train/reward"])' \
    'mean(data["train/reward"]) > 0.35'
mv "$JSON_METRICS.pending" "$JSON_METRICS"
