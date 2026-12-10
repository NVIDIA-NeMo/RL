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

# SingleController sibling of grpo_multiturn.sh: multi-turn sliding puzzle GRPO
# through the standard SC entrypoint, with the dataset and environment built in
# code by data.custom_training_data_builder.
# SC trains one optimizer step per rollout batch, so the global batch is the
# full 2x4 rollout (set by the config) instead of the legacy 4.
#
# Unlike the legacy test's Qwen3-0.6B, which thinks past the 1024-token budget
# before acting and so never gets a second turn, a non-thinking instruct model
# answers with an action, and the test checks that some rollout takes more
# than one turn.

SCRIPT_DIR=$( cd -- "$( dirname -- "${BASH_SOURCE[0]}" )" &> /dev/null && pwd)
PROJECT_ROOT=$(realpath $SCRIPT_DIR/../..)
# Mark the current repo as safe, since wandb fetches metadata about the repo
git config --global --add safe.directory $PROJECT_ROOT

set -eou pipefail

EXP_NAME=$(basename $0 .sh)
EXP_DIR=$SCRIPT_DIR/$EXP_NAME
LOG_DIR=$EXP_DIR/logs
JSON_METRICS=$EXP_DIR/metrics.json
RUN_LOG=$EXP_DIR/run.log
export PYTHONPATH=${PROJECT_ROOT}:${PYTHONPATH:-}

rm -rf $EXP_DIR $LOG_DIR
mkdir -p $EXP_DIR $LOG_DIR

cd $PROJECT_ROOT
uv run coverage run -a --data-file=$PROJECT_ROOT/tests/.coverage --source=$PROJECT_ROOT/nemo_rl \
    $PROJECT_ROOT/examples/run_grpo_single_controller.py \
    --config examples/configs/grpo_sliding_puzzle_single_controller.yaml \
    policy.model_name=Qwen/Qwen2.5-0.5B-Instruct \
    cluster.gpus_per_node=2 \
    grpo.max_rollout_turns=5 \
    grpo.max_num_steps=3 \
    grpo.num_prompts_per_step=2 \
    grpo.num_generations_per_prompt=4 \
    policy.max_total_sequence_length=1024 \
    policy.train_micro_batch_size=1 \
    policy.generation.top_p=0.9 \
    policy.generation.top_k=8000 \
    logger.tensorboard_enabled=true \
    logger.log_dir=$LOG_DIR \
    logger.wandb_enabled=false \
    checkpointing.enabled=false \
    $@ \
    2>&1 | tee $RUN_LOG

uv run tests/json_dump_tb_logs.py $LOG_DIR --output_path $JSON_METRICS

uv run tests/check_metrics.py $JSON_METRICS \
    'len(data["train/token_mult_prob_error"]) == 3' \
    'median(data["train/token_mult_prob_error"]) < 1.1' \
    'max(data["train/turns_per_sample/max"]) > 1'
