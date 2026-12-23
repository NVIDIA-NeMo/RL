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
source "$SCRIPT_DIR/common.env"

# ===== BEGIN CONFIG =====
NUM_NODES=8
GPUS_PER_NODE=4
SEGMENT_SIZE=8
STEPS_PER_RUN=3
MAX_STEPS=3
NUM_RUNS=$(( (MAX_STEPS + STEPS_PER_RUN - 1) / STEPS_PER_RUN ))
NUM_MINUTES=60
# ===== END CONFIG =====

exit_if_max_steps_reached
cd "$PROJECT_ROOT"
uv run examples/run_single_controller.py \
    --config "$CONFIG_PATH" \
    grpo.max_num_steps="$MAX_STEPS" \
    logger.log_dir="$LOG_DIR" \
    "$@" 2>&1 | tee "$RUN_LOG"

# Only publish metrics for the retry guard after all steps pass.
uv run tests/json_dump_tb_logs.py "$LOG_DIR" --output_path "$JSON_METRICS.pending"
uv run tests/check_metrics.py "$JSON_METRICS.pending" \
    "set(data['train/loss']) == {str(i) for i in range(1, $MAX_STEPS + 1)}" \
    'set(data["train/gen_kl_error"]) == set(data["train/loss"])' \
    'set(data["train/grad_norm"]) == set(data["train/loss"])' \
    'set(data["train/weight_version_lag_max"]) == set(data["train/loss"])' \
    'all_finite(data["train/gen_kl_error"])' \
    'all_finite(data["train/loss"])' \
    'all_finite(data["train/grad_norm"])' \
    'max(data["train/skipped_step"]) == 0' \
    'max(data["train/grad_norm"]) > 0'  \
    'max(data["train/weight_version_lag_max"]) <= 1' \
    'median(data["train/gen_kl_error"]) < 0.005'
mv "$JSON_METRICS.pending" "$JSON_METRICS"
