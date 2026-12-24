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

set -euo pipefail
SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
source "${SCRIPT_DIR%%/tests/test_suites/*}/tests/test_suites/common.env"

# ===== BEGIN CONFIG =====
NUM_NODES=1
GPUS_PER_NODE=8
STEPS_PER_RUN=20
MAX_STEPS=20
NUM_RUNS=$(( (MAX_STEPS + STEPS_PER_RUN - 1) / STEPS_PER_RUN ))
NUM_MINUTES=90
# ===== END CONFIG =====

exit_if_max_steps_reached
cd "$PROJECT_ROOT"
uv run examples/run_single_controller.py --config "$CONFIG_PATH" \
    grpo.max_num_steps="$MAX_STEPS" logger.log_dir="$LOG_DIR" logger.wandb.project=nemo-rl \
    checkpointing.checkpoint_dir="$CKPT_DIR" "$@" 2>&1 | tee "$RUN_LOG"
uv run tests/json_dump_tb_logs.py "$LOG_DIR" --output_path "$JSON_METRICS.pending"

# SC logs raw rewards before filtering and shaped rewards for accepted groups.
uv run tests/check_metrics.py "$JSON_METRICS.pending" \
    "set(data[\"train/loss\"]) == {str(i) for i in range(1, $MAX_STEPS + 1)}" \
    'all_finite(data["train/loss"])' \
    'all_finite(data["train/grad_norm"])' \
    'data["train/num_valid_samples"] == {step: 512 for step in data["train/loss"]}' \
    'max(data["train/skipped_step"]) == 0' \
    'max(data["train/zero_variance_prompt_groups"]) > 0' \
    'max(data["train/replaced_prompt_groups"]) > 0' \
    'all_finite(data["train/token_mult_prob_error"])' \
    'median(data["train/token_mult_prob_error"]) < 1.05' \
    'mean(data["train/gen_kl_error"]) < 0.001' \
    'mean(data["train/unfiltered_reward"]) > 0.20' \
    'mean(data["train/reward"]) > -0.85' \
    'data["validation/num_samples"] == {"15": 960}' \
    'set(data["validation/accuracy"]) == {"15"}' \
    'all_finite(data["validation/accuracy"])'
mv "$JSON_METRICS.pending" "$JSON_METRICS"
rm -rf -- "$CKPT_DIR"
