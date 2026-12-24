#!/bin/bash
# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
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
GPUS_PER_NODE=8
STEPS_PER_RUN=${CLEVR_STEPS:-100}
MAX_STEPS=$STEPS_PER_RUN
NUM_RUNS=$(( (MAX_STEPS + STEPS_PER_RUN - 1) / STEPS_PER_RUN ))
NUM_MINUTES=240
# ===== END CONFIG =====

exit_if_max_steps_reached

cd "$PROJECT_ROOT"

uv run examples/run_single_controller.py \
    --config "$CONFIG_PATH" \
    grpo.max_num_steps="$MAX_STEPS" \
    logger.log_dir="$LOG_DIR" \
    logger.wandb_enabled=True \
    logger.wandb.project=nemo-rl \
    logger.wandb.name="$EXP_NAME" \
    logger.monitor_gpus=True \
    logger.tensorboard_enabled=True \
    checkpointing.checkpoint_dir="$CKPT_DIR" \
    "$@" \
    2>&1 | tee "$RUN_LOG"

metrics_tmp=$(mktemp "$EXP_DIR/metrics.XXXXXX.json")
trap 'rm -f "$metrics_tmp"' EXIT
uv run tests/json_dump_tb_logs.py "$LOG_DIR" --output_path "$metrics_tmp"

uv run tests/check_metrics.py "$metrics_tmp" \
    "'$MAX_STEPS' in data['train/loss']" \
    'all_finite(data["train/loss"])' \
    'all_finite(data["train/grad_norm"])' \
    'min(data["train/grad_norm"]) > 0' \
    'all_finite(data["train/gen_kl_error"])' \
    'mean(data["train/gen_kl_error"]) < 0.002' \
    'all_finite(data["train/token_mult_prob_error"])' \
    'median(data["train/token_mult_prob_error"]) < 1.05' \
    'mean(data["train/reward"], range_start=-10) > 0.6'

mv "$metrics_tmp" "$JSON_METRICS"
rm -rf "$CKPT_DIR"
