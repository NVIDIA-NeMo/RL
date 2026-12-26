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
NUM_NODES=1
GPUS_PER_NODE=8
STEPS_PER_RUN=8
MAX_STEPS=8
NUM_RUNS=$(( (MAX_STEPS + STEPS_PER_RUN - 1) / STEPS_PER_RUN ))
NUM_MINUTES=60
# ===== END CONFIG =====

exit_if_max_steps_reached
cd "$PROJECT_ROOT"
DATA_DIR="$PROJECT_ROOT/3rdparty/Gym-workspace/Gym/data/workplace_assistant"
cd 3rdparty/Gym-workspace/Gym
if [[ ! -s "$DATA_DIR/train.jsonl" || ! -s "$DATA_DIR/validation.jsonl" ]]; then
    if [[ ! -f env.yaml ]]; then
        printf 'hf_token: %s\n' "${HF_TOKEN:?HF_TOKEN is not set}" > env.yaml
    fi
    uv run ng_prepare_data "+config_paths=[resources_servers/workplace_assistant/configs/workplace_assistant.yaml]" \
    +output_dirpath=data/workplace_assistant \
    +mode=train_preparation \
    +should_download=true \
    +data_source=huggingface
fi
cd "$PROJECT_ROOT"

uv run examples/run_single_controller.py \
    --config "$CONFIG_PATH" \
    ppo.max_num_steps=$MAX_STEPS \
    logger.log_dir="$LOG_DIR" \
    logger.tensorboard_enabled=True \
    logger.wandb.name="$EXP_NAME" \
    data.train.data_path="$DATA_DIR/train.jsonl" \
    data.validation.data_path="$DATA_DIR/validation.jsonl" \
    "$@" 2>&1 | tee "$RUN_LOG"

uv run tests/json_dump_tb_logs.py "$LOG_DIR" --output_path "$JSON_METRICS"
uv run tests/check_metrics.py "$JSON_METRICS" \
    'all_finite(data["train/loss"])' \
    'all_finite(data["train/critic/loss"])' \
    'all_finite(data["train/reward"])' \
    'all_finite(data["train/token_mult_prob_error"])' \
    'max(data["train/mask_rules/output_limit_count"]) > 0' \
    'max(data["train/masking/masked_rows"]) > 0' \
    'min(data["train/masking/trained_rows"]) > 0'
uv run tests/check_ppo_masked_whitening.py \
    --config "$CONFIG_PATH" --log-dir "$LOG_DIR" \
    ppo.max_num_steps=$MAX_STEPS "$@"
