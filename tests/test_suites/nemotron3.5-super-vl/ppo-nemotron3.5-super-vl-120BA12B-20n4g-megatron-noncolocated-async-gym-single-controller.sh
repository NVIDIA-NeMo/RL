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
source "${SCRIPT_DIR%%/tests/test_suites/*}/tests/test_suites/common.env"

# ===== BEGIN CONFIG =====
NUM_NODES=20
GPUS_PER_NODE=4
SEGMENT_SIZE=4
STEPS_PER_RUN=25
MAX_STEPS=25
NUM_RUNS=$(( (MAX_STEPS + STEPS_PER_RUN - 1) / STEPS_PER_RUN ))
NUM_MINUTES=240
# ===== END CONFIG =====

exit_if_max_steps_reached

cd "$PROJECT_ROOT/3rdparty/Gym-workspace/Gym"
if [[ -z "${HF_TOKEN:-}" ]]; then
    echo "[ERROR] HF_TOKEN is not set"
    exit 1
fi
uv run gym dataset collate \
    --config resources_servers/workplace_assistant/configs/workplace_assistant.yaml \
    --mode train_preparation \
    --output-dir data/workplace_assistant \
    --download \
    +data_source=huggingface \
    '+hf_token=${oc.env:HF_TOKEN}'
cd "$PROJECT_ROOT"

# Both Megatron roles need the initial conversion on shared checkpoint storage.
export NRL_MEGATRON_CHECKPOINT_DIR="${NRL_MEGATRON_CHECKPOINT_DIR:-$CKPT_DIR/initial-model}"

# Preserve all 20 critic-only steps and exercise five policy updates and refits.
# This smoke checks training health without retaining multi-terabyte checkpoints.
uv run examples/run_single_controller.py \
    --config "$CONFIG_PATH" \
    ppo.max_num_steps=$MAX_STEPS \
    logger.log_dir="$LOG_DIR" \
    logger.wandb_enabled=True \
    logger.wandb.project=nemo-rl \
    logger.wandb.name="$EXP_NAME" \
    logger.monitor_gpus=True \
    logger.tensorboard_enabled=True \
    checkpointing.enabled=False \
    +policy.megatron_cfg.env_vars.NRL_MEGATRON_CHECKPOINT_DIR="$NRL_MEGATRON_CHECKPOINT_DIR" \
    +value.megatron_cfg.env_vars.NRL_MEGATRON_CHECKPOINT_DIR="$NRL_MEGATRON_CHECKPOINT_DIR" \
    "$@" \
    2>&1 | tee "$RUN_LOG"

uv run tests/json_dump_tb_logs.py "$LOG_DIR" --output_path "$JSON_METRICS"

uv run tests/check_metrics.py "$JSON_METRICS" \
    'all_finite(data["train/loss"])' \
    'all_finite(data["train/critic/loss"])' \
    "'$MAX_STEPS' in data['train/loss']" \
    "'$MAX_STEPS' in data['train/critic/loss']" \
    'median(data["train/token_mult_prob_error"]) < 1.1' \
    "data['train/token_mult_prob_error']['$MAX_STEPS'] < 1.1" \
    'mean(data["train/gen_kl_error"]) < 0.005' \
    'max(data["train/reward"]) > 0.5' \
    "data['train/reward']['$MAX_STEPS'] > 0.4"
