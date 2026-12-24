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
# SingleController variant of grpo-qwen3-30ba3b-4n4g-megatron-te-nvfp4-pertoken-quick.sh.
SCRIPT_DIR=$( cd -- "$( dirname -- "${BASH_SOURCE[0]}" )" &> /dev/null && pwd)
source "${SCRIPT_DIR%%/tests/test_suites/*}/tests/test_suites/common.env"

export NRL_ROUTER_REPLAY_VALIDATE=1

# ===== BEGIN CONFIG =====
NUM_NODES=4
GPUS_PER_NODE=4
SEGMENT_SIZE=2
STEPS_PER_RUN=20
MAX_STEPS=20
NUM_RUNS=$(( (MAX_STEPS + STEPS_PER_RUN - 1) / STEPS_PER_RUN ))
NUM_MINUTES=90
SNAPSHOT_MEGATRON_BRIDGE=1
# ===== END CONFIG =====

exit_if_max_steps_reached

cd "$PROJECT_ROOT"
uv run --no-sync examples/run_single_controller.py \
    --config "$CONFIG_PATH" \
    grpo.max_num_steps=$MAX_STEPS \
    logger.log_dir="$LOG_DIR" \
    logger.wandb_enabled=True \
    logger.wandb.project=nemo-rl \
    logger.wandb.name="$EXP_NAME" \
    logger.monitor_gpus=True \
    logger.tensorboard_enabled=True \
    checkpointing.enabled=False \
    checkpointing.checkpoint_dir="$CKPT_DIR" \
    "$@" \
    2>&1 | tee "$RUN_LOG"

uv run --no-sync tests/json_dump_tb_logs.py "$LOG_DIR" --output_path "$JSON_METRICS"

grep -F -q \
    "[fp4_cfg] Megatron FP4 training enabled: fp4=e2m1 recipe=nvfp4 fp4_param=False" \
    "$RUN_LOG"
grep -q "\[fp4_cfg\] TE per-module precision recipe loaded" "$RUN_LOG"
grep -q "\[fp4_cfg\] verified routed-expert NVFP4 coverage" "$RUN_LOG"
grep -q "\[nvfp4_pertoken\] inventory: selected [1-9]" "$RUN_LOG"
# vLLM 0.35 logs the chosen NVFP4 MoE backend only at debug level. The
# per-token marker below proves FLASHINFER_TRTLLM: the per-token method
# refuses every other backend.
grep -q "ordinary linears remain BF16" "$RUN_LOG"
grep -q "\[nvfp4_pertoken\] per-token NVFP4 activation scaling active" "$RUN_LOG"
REFIT_COUNT=$(grep -F -c "[nvfp4_pertoken] refit: quantized" "$RUN_LOG" || true)
if [[ $REFIT_COUNT -lt $MAX_STEPS ]]; then
    echo "[ERROR] Expected at least $MAX_STEPS quantized refits, found $REFIT_COUNT"
    exit 1
fi

mapfile -t QUANTIZED_COUNTS < <(
    grep -F "[nvfp4_pertoken] refit: quantized" "$RUN_LOG" \
        | sed -E 's/.*refit: quantized ([0-9]+) expert.*/\1/'
)
UNIQUE_QUANTIZED_COUNTS=$(printf '%s\n' "${QUANTIZED_COUNTS[@]}" | sort -nu | wc -l)
if [[ $UNIQUE_QUANTIZED_COUNTS -ne 1 ]]; then
    echo "[ERROR] Quantized expert-group count changed across refits: ${QUANTIZED_COUNTS[*]}"
    exit 1
fi

MAX_RECORDED_STEP=$(jq -r 'if has("train/loss") then (."train/loss" | keys | map(tonumber) | max // 0) else 0 end' "$JSON_METRICS")
if [[ $MAX_RECORDED_STEP -lt $MAX_STEPS ]]; then
    echo "[ERROR] Expected train/loss through step $MAX_STEPS, found step $MAX_RECORDED_STEP"
    exit 1
fi

uv run --no-sync tests/check_metrics.py "$JSON_METRICS" \
    'min(data["train/num_valid_samples"]) > 0' \
    'mean(data["train/gen_kl_error"]) < 0.02' \
    'median(data["train/token_mult_prob_error"]) < 1.5' \
    'max(data["train/reward"]) > 0.0' \
    'all_finite(data["train/loss"])' \
    'all_finite(data["train/grad_norm"])' \
    'mean(data["train/grad_norm"], 2, 0) > 0.0'

# The Parquet writer publishes one manifest per completed optimizer step.
mapfile -t TRAIN_DATA_STEPS < <(
    find "$LOG_DIR" -type f -path '*/train_data_parquet/step-*/_manifest.json' -print | sort -V
)
if [[ ${#TRAIN_DATA_STEPS[@]} -ne $MAX_STEPS ]]; then
    echo "[FAIL] Expected $MAX_STEPS published rollout dumps, found ${#TRAIN_DATA_STEPS[@]}"
    exit 1
fi
