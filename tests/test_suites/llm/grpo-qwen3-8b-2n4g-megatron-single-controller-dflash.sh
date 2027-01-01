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

SCRIPT_DIR=$( cd -- "$( dirname -- "${BASH_SOURCE[0]}" )" &> /dev/null && pwd)
source "$SCRIPT_DIR/common.env"

# ===== BEGIN CONFIG =====
NUM_NODES=2
GPUS_PER_NODE=4
STEPS_PER_RUN=2
MAX_STEPS=2
NUM_RUNS=1
NUM_MINUTES=90
# ===== END CONFIG =====

cd "$PROJECT_ROOT" || exit 1
rm -rf "$CKPT_DIR"
LOG_DIR=$(mktemp -d "$LOG_DIR/run.XXXXXX")
uv run examples/run_single_controller.py \
    --config "$CONFIG_PATH" \
    +policy.draft.update_probe_enabled=true \
    grpo.max_num_steps=$MAX_STEPS \
    grpo.val_period=0 \
    logger.log_dir="$LOG_DIR" \
    logger.wandb_enabled=false \
    logger.monitor_gpus=true \
    logger.tensorboard_enabled=true \
    checkpointing.enabled=false \
    checkpointing.checkpoint_dir="$CKPT_DIR" \
    "$@" \
    2>&1 | tee "$RUN_LOG"

grep -q "draft_update_probe=complete" "$RUN_LOG"

uv run tests/json_dump_tb_logs.py "$LOG_DIR" --output_path "$JSON_METRICS"
uv run tests/check_metrics.py "$JSON_METRICS" \
    'set(data["train/draft_loss"]) == set(data["train/draft_grad_norm"]) == set(data["timing/train/weight_sync"]) == set(data["train/weight_version_lag_max"]) == {"1", "2"}' \
    'all_finite(data["train/draft_loss"])' \
    'min(data["train/draft_loss"]) > 0' \
    'all_finite(data["train/draft_grad_norm"])' \
    'max(data["train/draft_grad_norm"]) > 0' \
    'min(data["timing/train/weight_sync"]) > 0' \
    'max(data["train/weight_version_lag_max"]) == 0' | sed 's/Metric Checks/DFlash Checks/g'

# The suite watcher must see its first metric report only after DSpark finishes.
if ! env -u EXP_NAME bash "$SCRIPT_DIR/grpo-qwen3-8b-2n4g-megatron-single-controller-dspark.sh" "$@"; then
    echo "FAIL DSpark training or checkpoint checks"
    exit 1
fi
