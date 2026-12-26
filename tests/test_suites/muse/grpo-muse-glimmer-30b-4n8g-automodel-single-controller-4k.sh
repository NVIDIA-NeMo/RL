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
NUM_NODES=4
STEPS_PER_RUN=3
MAX_STEPS=3
NUM_RUNS=1
NUM_MINUTES=20
# ===== END CONFIG =====

cd "$PROJECT_ROOT"
run_log_dir=$(mktemp -d "$LOG_DIR/run-XXXXXX")
uv run examples/run_single_controller.py \
    --config "$CONFIG_PATH" \
    grpo.max_num_steps="$MAX_STEPS" \
    grpo.num_prompts_per_step=8 \
    grpo.num_generations_per_prompt=4 \
    grpo.max_val_samples=2 \
    grpo.val_batch_size=2 \
    checkpointing.enabled=false \
    checkpointing.checkpoint_dir="$run_log_dir/ckpts" \
    logger.log_dir="$run_log_dir" \
    logger.wandb.name="$EXP_NAME" \
    "$@" 2>&1 | tee "$RUN_LOG"

uv run tests/json_dump_tb_logs.py "$run_log_dir" --output_path "$JSON_METRICS"
uv run tests/check_metrics.py "$JSON_METRICS" \
    "set(data[\"train/loss\"]) == {str(i) for i in range(1, $MAX_STEPS + 1)}" \
    "set(data[\"validation/accuracy\"]) == {\"$MAX_STEPS\"}" \
    'all_finite(data["validation/accuracy"])' \
    'all_finite(data["train/loss"])' \
    'all_finite(data["train/grad_norm"])' \
    'all_finite(data["train/kl_penalty"])' \
    'max(data["train/kl_penalty"]) > 0' \
    'mean(data["train/gen_kl_error"]) < 0.002'
